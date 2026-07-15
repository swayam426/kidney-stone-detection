"""
Phase 8 — PDF report generator.

Produces a one/two-page clinical-style PDF summarising a DeepStone analysis:
classification, the CT + stone-overlay image, quantitative measurements, and the
KSCI score with its component breakdown. Uses reportlab (pure-Python, no system
deps).
"""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, Image as RLImage)

GRADE_COLOURS = {"Low": colors.HexColor("#2e7d32"),
                 "Moderate": colors.HexColor("#f9a825"),
                 "High": colors.HexColor("#c62828"),
                 "None": colors.HexColor("#546e7a")}


def _img_to_stream(arr: np.ndarray) -> io.BytesIO:
    """Encode a BGR/gray numpy array to a PNG byte stream for reportlab."""
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    ok, buf = cv2.imencode(".png", arr)
    return io.BytesIO(buf.tobytes())


def generate_report(result: dict[str, Any], output_path: str | Path,
                    overlay: np.ndarray | None = None,
                    ct_image: np.ndarray | None = None,
                    case_id: str = "N/A",
                    patient_meta: dict | None = None) -> Path:
    """Render a PDF report to ``output_path`` and return it."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("t", parent=styles["Title"], fontSize=18,
                                 textColor=colors.HexColor("#0d47a1"))
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=12,
                        textColor=colors.HexColor("#0d47a1"), spaceBefore=10)
    small = ParagraphStyle("s", parent=styles["Normal"], fontSize=8,
                           textColor=colors.grey)

    doc = SimpleDocTemplate(str(output_path), pagesize=A4,
                            leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm)
    story: list = []

    story.append(Paragraph("DeepStone — Kidney Stone Assessment Report", title_style))
    meta = patient_meta or {}
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    story.append(Paragraph(
        f"Case: {case_id} &nbsp;|&nbsp; Generated: {ts} &nbsp;|&nbsp; "
        f"Patient: {meta.get('name', 'anonymised')}", small))
    story.append(Spacer(1, 6))

    cls = result.get("classification", {})
    ksci = result.get("ksci", {})
    meas = result.get("measurements", {})

    # ---- Summary banner ----
    grade = ksci.get("grade", "None")
    banner = Table([[
        Paragraph(f"<b>Finding:</b> {cls.get('label', 'unknown').replace('_', ' ').title()}",
                  styles["Normal"]),
        Paragraph(f"<b>KSCI:</b> {ksci.get('score', 0)} / 100", styles["Normal"]),
        Paragraph(f"<b>Complexity:</b> {grade}", styles["Normal"]),
    ]], colWidths=[70 * mm, 45 * mm, 45 * mm])
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#e3f2fd")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#90caf9")),
        ("BACKGROUND", (2, 0), (2, 0), GRADE_COLOURS.get(grade, colors.grey)),
        ("TEXTCOLOR", (2, 0), (2, 0), colors.white),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(banner)

    # ---- Images ----
    imgs_row = []
    if ct_image is not None:
        imgs_row.append(RLImage(_img_to_stream(ct_image), width=75 * mm, height=75 * mm))
    if overlay is not None:
        imgs_row.append(RLImage(_img_to_stream(overlay), width=75 * mm, height=75 * mm))
    if imgs_row:
        story.append(Paragraph("Imaging", h2))
        cap = Table([imgs_row,
                     [Paragraph("Input CT", small)] +
                     ([Paragraph("Stone segmentation overlay", small)] if overlay is not None else [])],
                    colWidths=[80 * mm] * len(imgs_row))
        story.append(cap)

    # ---- Classification probabilities ----
    if cls.get("probabilities"):
        story.append(Paragraph("Classification", h2))
        prob_rows = [["Class", "Probability"]]
        for c, p in cls["probabilities"].items():
            prob_rows.append([c.replace("_", " ").title(), f"{p*100:.1f}%"])
        story.append(_grid(prob_rows))

    # ---- Measurements ----
    if meas:
        story.append(Paragraph("Quantitative Measurements", h2))
        m_rows = [["Metric", "Value"],
                  ["Stone count", meas.get("stone_count", 0)],
                  ["Largest diameter", f"{meas.get('largest_diameter_mm', 0)} mm"],
                  ["Total stone area", f"{meas.get('total_area_mm2', 0)} mm²"],
                  ["Estimated volume", f"{meas.get('total_volume_mm3', 0)} mm³"]]
        story.append(_grid(m_rows))

        stones = meas.get("stones", [])
        if stones:
            s_rows = [["#", "Diam (mm)", "Area (mm²)", "Zone", "Circularity"]]
            for s in stones[:8]:
                s_rows.append([s["id"], s["max_diameter_mm"], s["area_mm2"],
                               s["zone"], s["circularity"]])
            story.append(Spacer(1, 4))
            story.append(_grid(s_rows))

    # ---- KSCI breakdown ----
    if ksci and ksci.get("score") is not None:
        story.append(Paragraph("Kidney Stone Complexity Index (KSCI)", h2))
        comp = [["Component", "Score (0-1)"],
                ["Size (largest diameter)", ksci.get("size_component", 0)],
                ["Area (total burden)", ksci.get("area_component", 0)],
                ["Count (number of stones)", ksci.get("count_component", 0)],
                ["Location (centrality)", ksci.get("location_component", 0)],
                ["Shape (irregularity)", ksci.get("shape_component", 0)],
                ["", ""],
                ["KSCI total", f"{ksci.get('score', 0)} / 100 ({grade})"]]
        story.append(_grid(comp))

    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "Research tool for quantitative assessment and education. Not a validated "
        "clinical decision instrument; findings must be confirmed by a qualified "
        "radiologist.", small))

    doc.build(story)
    return output_path


def _grid(rows: list[list[Any]]) -> Table:
    t = Table(rows, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0d47a1")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#bbbbbb")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f7fa")]),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t
