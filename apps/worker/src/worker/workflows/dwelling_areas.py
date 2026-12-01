"""Annotate a PDF set of architectural drawings with dwelling areas.

Input: a URL to the drawing-set PDF. Output: the same PDF annotated with a
geometry-computed area per dwelling plus a schedule page, uploaded to the
Mistral files API; the execution result carries the summary and file id.
"""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any

import mistralai.workflows as workflows
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

DEFAULT_PDF_URL = (
    "https://raw.githubusercontent.com/julienpoitout/dli-mistral-test/"
    "{ref}/examples/example_9.pdf"
)


class DwellingAreasInput(BaseModel):
    pdf_url: str | None = Field(
        default=None,
        description="URL of the drawing-set PDF. Defaults to the bundled example.",
    )
    dpi: int = Field(default=150, ge=72, le=300)
    upload_result: bool = Field(
        default=True,
        description="Upload the annotated PDF to the Mistral files API.",
    )


class DwellingArea(BaseModel):
    page: int
    code: str
    unit: str
    area_m2: float
    label_area_m2: float | None = None
    calibrated: bool


class DwellingAreasOutput(BaseModel):
    dwellings: list[DwellingArea]
    total: int
    annotated_file_id: str | None = None
    annotated_file_name: str | None = None
    notes: list[str] = Field(default_factory=list)


class PdfProcessingResult(BaseModel):
    summary: list[dict[str, Any]]
    notes: list[str]
    annotated_file_id: str | None = None
    annotated_file_name: str | None = None


@workflows.activity(
    name="annotate_dwelling_areas",
    start_to_close_timeout=timedelta(minutes=15),
    retry_policy_max_attempts=2,
)
async def annotate_dwelling_areas_activity(pdf_url: str, dpi: int, upload: bool) -> dict[str, Any]:
    import httpx

    from mistralai_capabilities.workflows.client import get_client

    from worker.workflows import dwelling_engine

    async with httpx.AsyncClient(timeout=120, follow_redirects=True) as http:
        response = await http.get(pdf_url)
        response.raise_for_status()
        data = response.content

    annotated, summary, notes = dwelling_engine.annotate_pdf(data, dpi)
    result: dict[str, Any] = {"summary": summary, "notes": notes}

    if upload and annotated:
        try:
            client = await get_client()
            uploaded = client.files.upload(
                file={
                    "file_name": "annotated_dwellings.pdf",
                    "content": annotated,
                    "content_type": "application/pdf",
                },
            )
            result["annotated_file_id"] = uploaded.id
            result["annotated_file_name"] = "annotated_dwellings.pdf"
        except Exception as exc:  # noqa: BLE001 - upload is best-effort
            logger.warning("annotated PDF upload failed: %s", exc)
            notes.append(f"annotated PDF upload failed: {exc}")
    if not annotated:
        notes.append("no dwellings detected")
    return result


@workflows.workflow.define(name="dwelling_area_annotation")
class DwellingAreaAnnotationWorkflow:
    @workflows.workflow.entrypoint
    async def run(self, data: DwellingAreasInput) -> DwellingAreasOutput:
        pdf_url = data.pdf_url or DEFAULT_PDF_URL.format(ref="main")
        result = await annotate_dwelling_areas_activity(pdf_url, data.dpi, data.upload_result)
        dwellings = [
            DwellingArea(
                page=row["page"],
                code=row["code"],
                unit=row["unit"],
                area_m2=row["area_m2"],
                label_area_m2=row.get("label_area_m2"),
                calibrated=row.get("calibrated", False),
            )
            for row in result["summary"]
        ]
        return DwellingAreasOutput(
            dwellings=dwellings,
            total=len(dwellings),
            annotated_file_id=result.get("annotated_file_id"),
            annotated_file_name=result.get("annotated_file_name"),
            notes=result["notes"],
        )
