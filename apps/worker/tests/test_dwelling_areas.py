"""Tests for the dwelling-area engine and workflow wiring."""

from __future__ import annotations

import pymupdf
import pytest

from worker.workflows import dwelling_engine
from worker.workflows.dwelling_areas import DwellingAreasInput, DwellingAreaAnnotationWorkflow


SCALE_NOTE_PT = (100, 100)
ROOM_W_PT = 8000 / 100 / 25.4 * 72  # 8 m at 1:100 on paper
ROOM_H_PT = 10000 / 100 / 25.4 * 72  # 10 m at 1:100 on paper


def _synthetic_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=3370, height=2384)
    page.insert_text(SCALE_NOTE_PT, "1 : 100", fontsize=20)
    labels = [("A1", "101"), ("B2", "102"), ("C3", "103")]
    for i, (code, num) in enumerate(labels):
        x0 = 400 + i * (ROOM_W_PT + 60)
        y0 = 400
        page.draw_rect(
            pymupdf.Rect(x0, y0, x0 + ROOM_W_PT, y0 + ROOM_H_PT),
            color=(0, 0, 0),
            width=1.68,
        )
        page.insert_text((x0 + ROOM_W_PT / 2 - 8, y0 + ROOM_H_PT / 2 - 6), code, fontsize=8)
        page.insert_text((x0 + ROOM_W_PT / 2 - 10, y0 + ROOM_H_PT / 2 + 12), num, fontsize=8)
    out = doc.tobytes()
    doc.close()
    return out


def test_scale_detection() -> None:
    doc = pymupdf.open(stream=_synthetic_pdf(), filetype="pdf")
    assert dwelling_engine.sheet_scale(doc[0]) == 100


def test_anchor_detection_on_synthetic_plan() -> None:
    doc = pymupdf.open(stream=_synthetic_pdf(), filetype="pdf")
    plain = dwelling_engine.find_plain_anchors(doc[0], set())
    assert {(a["code"], a["num"]) for a in plain} == {
        ("A1", "101"),
        ("B2", "102"),
        ("C3", "103"),
    }


def test_geometry_areas_on_synthetic_plan() -> None:
    doc = pymupdf.open(stream=_synthetic_pdf(), filetype="pdf")
    dwellings = dwelling_engine.compute_page_dwellings(doc[0])
    assert len(dwellings) == 3
    for d in dwellings:
        assert 60.0 <= d["area_m2"] <= 100.0, d


def test_annotate_pdf_appends_schedule() -> None:
    annotated, summary, _notes = dwelling_engine.annotate_pdf(_synthetic_pdf())
    assert len(summary) == 3
    doc = pymupdf.open(stream=annotated, filetype="pdf")
    assert doc.page_count == 2
    assert "DWELLING AREA SCHEDULE" in doc[1].get_text()


def test_workflow_input_defaults() -> None:
    data = DwellingAreasInput()
    assert data.pdf_url is None
    assert data.dpi == 150
    assert data.upload_result is True


def test_workflow_class_instantiable() -> None:
    assert DwellingAreaAnnotationWorkflow() is not None


@pytest.mark.parametrize("page_size", [(3370, 2384), (1684, 1192)])
def test_scale_independent_of_sheet_size(page_size: tuple[int, int]) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=page_size[0], height=page_size[1])
    page.insert_text(SCALE_NOTE_PT, "1 : 100", fontsize=20)
    page.draw_rect(
        pymupdf.Rect(100, 100, 100 + ROOM_W_PT, 100 + ROOM_H_PT),
        color=(0, 0, 0),
        width=1.68,
    )
    out = doc.tobytes()
    doc.close()
    doc = pymupdf.open(stream=out, filetype="pdf")
    expected = 100 * (25.4 / 150) / 1000
    assert abs(dwelling_engine.m_per_px(doc[0], 150) - expected) < 1e-4
