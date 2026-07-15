"""
Phase 8 — DeepStone FastAPI backend.

Endpoints:
    GET  /                 health + model availability
    POST /analyze          multipart image upload -> full analysis JSON (+ overlay b64)
    POST /report           multipart image upload -> PDF report (download)

Run:
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
(from the backend/ directory, with the repo `src/` on PYTHONPATH — see run.sh)
"""

from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

# Make the repo's src/ importable when running from backend/
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from deepstone.config import load_config
from deepstone.inference import DeepStonePipeline
from deepstone.report import generate_report

app = FastAPI(title="DeepStone API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

_cfg = load_config()
_pipeline = DeepStonePipeline(_cfg)


def _read_upload(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Unsupported or corrupt image")
    return img


def _png_b64(arr: np.ndarray) -> str:
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    ok, buf = cv2.imencode(".png", arr)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


@app.get("/")
def health():
    _pipeline.load_classifier()
    _pipeline.load_segmenter()
    return {
        "status": "ok",
        "project": _cfg["project"]["name"],
        "version": _cfg["project"]["version"],
        "models": {
            "classifier_loaded": _pipeline._clf is not None,
            "segmenter_loaded": _pipeline._seg is not None,
        },
    }


@app.post("/analyze")
async def analyze(file: UploadFile = File(...), force_segment: bool = Form(False)):
    try:
        img = _read_upload(await file.read())
    except ValueError as e:
        return {"error": str(e)}
    result = _pipeline.run(img, force_segment=force_segment)
    payload = result.to_dict()
    payload["ct_image"] = _png_b64(img)
    if result.overlay is not None:
        payload["overlay_image"] = _png_b64(result.overlay)
    return payload


@app.post("/report")
async def report(file: UploadFile = File(...), case_id: str = Form("web-case"),
                 force_segment: bool = Form(False)):
    try:
        img = _read_upload(await file.read())
    except ValueError as e:
        return {"error": str(e)}
    result = _pipeline.run(img, force_segment=force_segment)
    report_dir = REPO_ROOT / _cfg["deployment"]["report_dir"]
    pdf_path = report_dir / f"{case_id}_report.pdf"
    generate_report(result.to_dict(), pdf_path, overlay=result.overlay,
                    ct_image=img, case_id=case_id)
    data = pdf_path.read_bytes()
    return StreamingResponse(
        io.BytesIO(data), media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{case_id}_report.pdf"'})
