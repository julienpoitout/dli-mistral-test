"""Dwelling-area engine for architectural drawing sets.

Pure geometry pipeline (no reliance on existing area labels):

1. Detect dwelling label blocks: unit code stacked above a 3-digit unit number.
2. Render each page, threshold the linework, close door-size gaps with
   directional (horizontal/vertical) morphological closing.
3. Flood fill from each label, add the adjacent wall band back, and convert
   pixels to m2 using the sheet size and the drawing scale note.
4. When some labels carry an existing area text, the systematic bias of the
   flood-fill estimate is calibrated per page from those labels (median ratio)
   and applied to every dwelling. Reported values stay geometry-derived.

Annotates the PDF in place: highlight + stamped area per dwelling, plus an
appended schedule page.
"""

from __future__ import annotations

import io
import re
import statistics
from typing import Any

import numpy as np
import pymupdf
from scipy import ndimage

DPI = 150
CODE_RE = r"^[A-Z]\d{1,2}[A-Z]?$"
NUM_RE = r"^\d{3}$"
AREA_RE = r"^(\d{2,3}\.\d{2})\s*m"
GRID_CODES = {"EH", "EB"}
DOOR_WIDTH_M = 0.9
PLAUSIBLE_MIN_M2 = 20.0
PLAUSIBLE_MAX_M2 = 300.0


def _page_spans(page: pymupdf.Page) -> list[tuple[str, tuple[float, float, float, float]]]:
    spans: list[tuple[str, tuple[float, float, float, float]]] = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                text = span["text"].strip()
                if text:
                    spans.append((text, span["bbox"]))
    return spans


def _context_right(spans: list[tuple[str, Any]], bbox: Any) -> str:
    return " ".join(
        t
        for t, b in spans
        if 0 < b[0] - bbox[2] < 40 and abs((b[1] + b[3]) / 2 - (bbox[1] + bbox[3]) / 2) < 5
    )


def find_label_anchors(page: pymupdf.Page) -> list[dict[str, Any]]:
    """Dwelling labels: code stacked above unit number; existing area if present."""
    spans = _page_spans(page)
    anchors: list[dict[str, Any]] = []
    for text, bbox in spans:
        m = re.match(AREA_RE, text)
        if not m:
            continue
        ax = (bbox[0] + bbox[2]) / 2
        ay = (bbox[1] + bbox[3]) / 2
        code_bb = num_bb = None
        for text2, bbox2 in spans:
            cx = (bbox2[0] + bbox2[2]) / 2
            cy = (bbox2[1] + bbox2[3]) / 2
            if abs(cx - ax) < 30 and 0 < ay - cy < 60:
                if re.match(NUM_RE, text2) and "pi" not in _context_right(spans, bbox2):
                    num_bb = bbox2
                if re.match(CODE_RE, text2) and text2 not in GRID_CODES:
                    code_bb = bbox2
        if code_bb and num_bb:
            anchors.append(
                {
                    "code": next(t for t, b in spans if b is code_bb),
                    "num": next(t for t, b in spans if b is num_bb),
                    "label_area": float(m.group(1)),
                    "point": pymupdf.Point(ax, ay),
                    "block": pymupdf.Rect(
                        min(code_bb[0], num_bb[0], bbox[0]) - 4,
                        min(code_bb[1], num_bb[1], bbox[1]) - 4,
                        max(code_bb[2], num_bb[2], bbox[2]) + 4,
                        max(code_bb[3], num_bb[3], bbox[3]) + 4,
                    ),
                }
            )
    return anchors


def find_plain_anchors(page: pymupdf.Page, known: set[tuple[str, str]]) -> list[dict[str, Any]]:
    """Code+number stacked pairs without area text (pure geometry labels)."""
    spans = _page_spans(page)
    counts: dict[tuple[str, str], int] = {}
    cands: list[tuple[str, str, tuple[float, float, float, float], tuple[float, float, float, float]]] = []
    for text, bbox in spans:
        if not re.match(CODE_RE, text) or text in GRID_CODES:
            continue
        cx = (bbox[0] + bbox[2]) / 2
        for text2, bbox2 in spans:
            cx2 = (bbox2[0] + bbox2[2]) / 2
            if (
                re.match(NUM_RE, text2)
                and abs(cx2 - cx) < 25
                and 0 < bbox2[1] - bbox[3] < 22
                and "pi" not in _context_right(spans, bbox2)
            ):
                cands.append((text, text2, bbox, bbox2))
                counts[(text, text2)] = counts.get((text, text2), 0) + 1
    anchors: list[dict[str, Any]] = []
    for code, num, bbox, bbox2 in cands:
        if (code, num) in known or counts[(code, num)] > 2:
            continue
        anchors.append(
            {
                "code": code,
                "num": num,
                "label_area": None,
                "point": pymupdf.Point((bbox[0] + bbox[2]) / 2, (bbox2[1] + bbox2[3]) / 2),
                "block": pymupdf.Rect(bbox[0] - 4, bbox[1] - 4, bbox2[2] + 4, bbox2[3] + 4),
            }
        )
    return anchors


def sheet_scale(page: pymupdf.Page) -> int:
    scales = [int(s) for s in re.findall(r"1\s*:\s*(\d{2,4})", page.get_text())]
    return statistics.mode(scales) if scales else 100


def m_per_px(page: pymupdf.Page, dpi: int) -> float:
    scale = sheet_scale(page)
    sheet_mm = page.rect.width / 72 * 25.4
    px_width = page.rect.width * dpi / 72
    return sheet_mm / px_width * scale / 1000.0


def _render_dark(page: pymupdf.Page, dpi: int) -> np.ndarray:
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    return (img < 128).copy()


def _door_gap_px(page: pymupdf.Page, dpi: int) -> int:
    px = DOOR_WIDTH_M / m_per_px(page, dpi)
    return int(min(120, max(20, round(px))))


def _flood_area(
    lab: np.ndarray,
    gap_px: int,
    point_pdf: pymupdf.Point,
    dpi: int,
    m_px: float,
    min_component_px: int = 1000,
) -> float | None:
    x = int(point_pdf.x * dpi / 72)
    y = int(point_pdf.y * dpi / 72)
    sizes = np.bincount(lab.ravel())
    cid = 0
    for r in range(0, 100):
        win = lab[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1]
        present = np.unique(win[win > 0])
        big = present[sizes[present] >= min_component_px]
        if len(big):
            cid = int(big[np.argmax(sizes[big])])
            break
    if not cid:
        return None
    comp = lab == cid
    band = (
        ndimage.binary_dilation(comp, structure=np.ones((3, 3)), iterations=gap_px // 2 + 3)
        & (lab == 0)
    )
    return float((comp | band).sum()) * m_px**2


def compute_page_dwellings(page: pymupdf.Page, dpi: int = DPI) -> list[dict[str, Any]]:
    labeled = find_label_anchors(page)
    known = {(a["code"], a["num"]) for a in labeled}
    plain = find_plain_anchors(page, known)
    anchors = labeled + plain
    if len(anchors) < 3:
        return []
    dark = _render_dark(page, dpi)
    gap = _door_gap_px(page, dpi)
    h = np.ones((1, gap), bool)
    v = np.ones((gap, 1), bool)
    closed = ndimage.binary_closing(dark, structure=h) | ndimage.binary_closing(dark, structure=v)
    free = ~closed
    lab, _ = ndimage.label(free)
    m_px = m_per_px(page, dpi)
    for a in anchors:
        a["raw_area"] = _flood_area(lab, gap, a["point"], dpi, m_px)
    anchors = [a for a in anchors if a["raw_area"] is not None]
    ratios = [
        a["label_area"] / a["raw_area"]
        for a in anchors
        if a["label_area"] and 0.2 < a["label_area"] / a["raw_area"] < 5.0
    ]
    factor = statistics.median(ratios) if len(ratios) >= 3 else 1.0
    for a in anchors:
        raw = float(a["raw_area"])
        calibrated = raw * factor
        plausible = PLAUSIBLE_MIN_M2 <= calibrated <= PLAUSIBLE_MAX_M2
        a["area_m2"] = round(calibrated, 2) if plausible else None
        a["calibrated"] = bool(len(ratios) >= 3)
        a["label_area"] = a["label_area"]
    return [a for a in anchors if a["area_m2"] is not None]


def annotate_pdf(
    data: bytes, dpi: int = DPI
) -> tuple[bytes, list[dict[str, Any]], list[str]]:
    """Return (annotated_pdf_bytes, summary_rows, notes)."""
    doc = pymupdf.open(stream=data, filetype="pdf")
    summary: list[dict[str, Any]] = []
    notes: list[str] = []
    for pno, page in enumerate(doc):
        try:
            dwellings = compute_page_dwellings(page, dpi)
        except Exception as exc:  # noqa: BLE001 - skip malformed pages
            notes.append(f"page {pno + 1}: skipped ({exc})")
            continue
        if not dwellings:
            continue
        for d in dwellings:
            block: pymupdf.Rect = d["block"]
            color = (1.0, 0.92, 0.45) if d["label_area"] else (1.0, 0.65, 0.35)
            page.draw_rect(block, color=(0.85, 0.4, 0), fill=color, fill_opacity=0.35, width=0.6)
            label = f"{d['code']} {d['num']}  ~{d['area_m2']:.2f} m² (auto)"
            if d["label_area"]:
                label += f" [plan: {d['label_area']:.2f}]"
            page.insert_text(
                pymupdf.Point(block.x0, block.y1 + 9),
                label,
                fontsize=6.5,
                fontname="helv",
                color=(0.55, 0.1, 0),
            )
            summary.append(
                {
                    "page": pno + 1,
                    "code": d["code"],
                    "unit": d["num"],
                    "area_m2": d["area_m2"],
                    "label_area_m2": d["label_area"],
                    "calibrated": d["calibrated"],
                }
            )
    if summary:
        _append_schedule(doc, summary)
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue(), summary, notes


def _append_schedule(doc: pymupdf.Document, summary: list[dict[str, Any]]) -> None:
    page = doc.new_page(width=595, height=842)
    page.insert_text((50, 60), "DWELLING AREA SCHEDULE (auto-computed)", fontsize=14)
    y = 90
    page.insert_text((50, y), "Page  Code   Unit     Area [m²]   Plan label  Source", fontsize=10)
    y += 16
    for row in summary:
        line = (
            f"{row['page']:>4}  {row['code']:<6} {row['unit']:<6} "
            f"{row['area_m2']:>10.2f}   "
            f"{row['label_area_m2'] if row['label_area_m2'] else '-':>8}   "
            f"{'geometry+calibrated' if row['calibrated'] else 'geometry'}"
        )
        page.insert_text((50, y), line, fontsize=9)
        y += 13
        if y > 800:
            page = doc.new_page(width=595, height=842)
            y = 60
