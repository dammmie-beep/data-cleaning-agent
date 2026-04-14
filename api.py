"""
api.py — FastAPI backend.

Endpoints:
  POST /upload  — accept a CSV/Excel file, return a file_id
  POST /clean   — run the cleaning pipeline on a previously uploaded file,
                  return JSON status + download URLs
  GET  /download/{file_id}/clean   — download cleaned CSV
  GET  /download/{file_id}/report  — download HTML audit report
"""

from __future__ import annotations

import io
import logging
import tempfile
import uuid
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from agent.loop import run_cleaning_loop
from agent.cleaner import normalize_columns
from llm.groq_client import GroqClient
from report.generator import generate_html_report

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Data Cleaning Agent", version="1.0.0")

# In-memory store: file_id → {"df": DataFrame, "clean_df": DataFrame, "report": str}
_store: dict[str, dict] = {}

# Temp dir for file downloads
_TMP = Path(tempfile.gettempdir()) / "data_cleaning_agent"
_TMP.mkdir(exist_ok=True)


def _read_upload(file: UploadFile) -> pd.DataFrame:
    content = file.file.read()
    fname = file.filename or ""
    if fname.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(content))
    elif fname.endswith((".xls", ".xlsx")):
        df = pd.read_excel(io.BytesIO(content))
    else:
        try:
            df = pd.read_csv(io.BytesIO(content))
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Could not parse file '{fname}': {exc}",
            ) from exc
    return normalize_columns(df)


@app.post("/upload")
async def upload(file: UploadFile = File(...)) -> JSONResponse:
    """Accept a CSV / Excel file and return a file_id for subsequent cleaning."""
    df = _read_upload(file)
    file_id = str(uuid.uuid4())
    _store[file_id] = {"df": df}
    return JSONResponse(
        {
            "file_id": file_id,
            "rows": len(df),
            "columns": list(df.columns),
            "message": "File uploaded. Call POST /clean with this file_id.",
        }
    )


@app.post("/clean")
async def clean(file_id: str, max_retries: int = 3) -> JSONResponse:
    """Run the cleaning pipeline on an uploaded file."""
    if file_id not in _store:
        raise HTTPException(status_code=404, detail="file_id not found. Upload first.")

    entry = _store[file_id]
    if "result" in entry:
        # Already cleaned — return cached result
        result = entry["result"]
        return _build_clean_response(file_id, result)

    df = entry["df"]
    original_shape = df.shape

    try:
        llm = GroqClient()
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    result = run_cleaning_loop(df, llm_client=llm, max_retries=max_retries)
    report_html = generate_html_report(result, original_df_shape=original_shape)

    # Persist cleaned CSV and report to temp files
    clean_path = _TMP / f"{file_id}_clean.csv"
    report_path = _TMP / f"{file_id}_report.html"

    if result.final_df is not None:
        result.final_df.to_csv(clean_path, index=False)
    report_path.write_text(report_html, encoding="utf-8")

    entry["result"] = result
    entry["clean_path"] = clean_path
    entry["report_path"] = report_path

    return _build_clean_response(file_id, result)


def _build_clean_response(file_id: str, result) -> JSONResponse:
    return JSONResponse(
        {
            "file_id": file_id,
            "success": result.success,
            "attempts": result.attempt_count,
            "message": result.message,
            "download_clean": f"/download/{file_id}/clean",
            "download_report": f"/download/{file_id}/report",
        }
    )


@app.get("/download/{file_id}/clean")
async def download_clean(file_id: str) -> FileResponse:
    entry = _store.get(file_id, {})
    path: Path | None = entry.get("clean_path")
    if not path or not path.exists():
        raise HTTPException(status_code=404, detail="Cleaned file not found.")
    return FileResponse(str(path), filename="cleaned_data.csv", media_type="text/csv")


@app.get("/download/{file_id}/report")
async def download_report(file_id: str) -> FileResponse:
    entry = _store.get(file_id, {})
    path: Path | None = entry.get("report_path")
    if not path or not path.exists():
        raise HTTPException(status_code=404, detail="Report not found.")
    return FileResponse(str(path), filename="audit_report.html", media_type="text/html")
