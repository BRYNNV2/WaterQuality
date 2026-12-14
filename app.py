"""FastAPI server untuk Website Dashboard Klasifikasi Kualitas Air BPNN.

Peta Endpoint untuk Presentasi (Backend Lokal -> inference.py):
- GET  /                       : Menyajikan halaman utama dashboard/index.html
- GET  /api/health             : Cek status server, engine aktif (keras/numpy), & arsitektur terbaik
- GET  /api/metadata           : Metadata 5 eksperimen BPNN, dataset, daftar layer, & 20 fitur
- GET  /api/eda-analytics      : Korelasi Pearson tiap fitur terhadap is_safe & distribusi kelas
- GET  /api/threshold-analysis : Kurva Precision/Recall/F1 pada 1.600 Testing Set (threshold 0,10–0,90)
- POST /api/predict            : Klasifikasi 1 sampel air (20 fitur + threshold) menggunakan BPNN
- POST /api/predict-batch      : Klasifikasi massal file CSV (20 fitur) & evaluasi metrik jika ada is_safe
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

from inference import WaterQualityBPNNService

BASE_DIR = Path(__file__).resolve().parent
DASHBOARD_DIR = BASE_DIR / "dashboard"
STATIC_DIR = DASHBOARD_DIR / "static"
FIGURES_DIR = BASE_DIR / "figures"

service = WaterQualityBPNNService()

app = FastAPI(
    title="HydroBPNN — Water Quality Classification Dashboard",
    description="Dashboard interaktif klasifikasi kelayakan air untuk konsumsi menggunakan Backpropagation Neural Network (BPNN) berdasarkan parameter kualitas air.",
    version="1.3.0",
)


@app.middleware("http")
async def disable_static_cache(request: Request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")


class PredictRequest(BaseModel):
    features: dict[str, float] = Field(..., description="Nilai 20 parameter kualitas air.")
    threshold: float = Field(0.5, ge=0.05, le=0.95, description="Ambang keputusan probabilitas Aman.")


class TreatmentRequest(BaseModel):
    features: dict[str, float] = Field(..., description="Nilai 20 parameter kualitas air.")
    threshold: float = Field(0.5, ge=0.05, le=0.95, description="Ambang keputusan probabilitas Aman.")
    max_changes: int = Field(5, ge=1, le=8, description="Maksimal jumlah parameter yang diubah.")


@app.get("/", include_in_schema=False)
def serve_dashboard() -> FileResponse:
    index_path = DASHBOARD_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Halaman dashboard/index.html tidak ditemukan.")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "engine": service.engine,
        "fallback_reason": service.fallback_reason,
        "best_model": service.metadata["best_model"]["name"],
        "architecture": service.metadata["best_model"]["architecture"],
    }


@app.get("/api/metadata")
def get_metadata() -> dict[str, Any]:
    payload = dict(service.metadata)
    payload["runtime"] = {
        "engine": service.engine,
        "fallback_reason": service.fallback_reason,
        "layers": service.get_architecture_layers(),
    }
    payload["figures"] = service.get_figures_catalog()
    return payload


@app.get("/api/eda-analytics")
def get_eda_analytics() -> dict[str, Any]:
    try:
        return service.get_eda_analytics()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# [ALGORITMA BPNN] Endpoint evaluasi sensitivitas threshold (Precision/Recall/F1) pada output BPNN
@app.get("/api/threshold-analysis")
def get_threshold_analysis() -> dict[str, Any]:
    try:
        return service.get_threshold_analysis()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# [ALGORITMA BPNN] Endpoint klasifikasi 1 sampel air dengan model BPNN
@app.post("/api/predict")
def predict_single(req: PredictRequest) -> dict[str, Any]:
    try:
        return service.predict_single(req.features, threshold=req.threshold)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


# [ALGORITMA BPNN] Endpoint klasifikasi massal file CSV dengan model BPNN
@app.post("/api/predict-batch")
async def predict_batch(
    file: UploadFile = File(...),
    threshold: float = Form(0.5),
) -> dict[str, Any]:
    try:
        raw_bytes = await file.read()
        return service.predict_batch_csv(raw_bytes, threshold=threshold)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


# [ALGORITMA BPNN + OPTIMASI] Endpoint Treatment Advisor (Counterfactual) berbasis BPNN
@app.post("/api/recommend-treatment")
def recommend_treatment(req: TreatmentRequest) -> dict[str, Any]:
    try:
        return service.recommend_treatment(req.features, threshold=req.threshold, max_changes=req.max_changes)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


# [ALGORITMA BPNN] Endpoint aliran monitoring sensor real-time (Live Telemetry) berbasis BPNN
@app.get("/api/telemetry-stream")
def get_telemetry_stream(
    count: int = 40,
    scenario: str = "mixed",
    threshold: float = 0.5,
) -> dict[str, Any]:
    try:
        return service.get_telemetry_stream(count=count, scenario=scenario, threshold=threshold)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


if __name__ == "__main__":
    print(f"HydroBPNN v1.3.0 siap di http://127.0.0.1:8000 (engine={service.engine})")
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
