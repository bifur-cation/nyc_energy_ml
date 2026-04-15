"""
serve.py — FastAPI endpoint for EUI prediction.

Start with:
    uvicorn api.serve:app --reload --port 8000

Or from the project root:
    uvicorn api.serve:app --reload --port 8000 --app-dir .

Endpoints:
    POST /predict       — predict Site EUI for a single building
    POST /predict/batch — predict for a list of buildings
    GET  /health        — liveness check
    GET  /model/info    — loaded model metadata
"""

import os
from pathlib import Path
from typing import Optional

import joblib
import mlflow.pyfunc
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="NYC Building EUI Predictor",
    description="Predicts Site Energy Use Intensity (kBtu/ft²/yr) for NYC buildings.",
    version="1.0.0",
)

# ── Model loading ─────────────────────────────────────────────────────────────
# Priority: env var RUN_ID → latest MLflow model → local joblib fallback

MODEL = None
MODEL_INFO = {}

def _load_model():
    global MODEL, MODEL_INFO

    run_id = os.getenv("MLFLOW_RUN_ID")
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "file://./mlflow_runs")

    if run_id:
        mlflow.set_tracking_uri(tracking_uri)
        uri = f"runs:/{run_id}/model"
        MODEL = mlflow.pyfunc.load_model(uri)
        MODEL_INFO = {"source": "mlflow", "run_id": run_id, "uri": uri}
        print(f"Loaded MLflow model: {uri}")
        return

    # Fallback: look for a joblib pipeline in common locations
    candidates = [
        Path("model_pipeline.joblib"),
        Path("api/model_pipeline.joblib"),
    ]
    for p in candidates:
        if p.exists():
            MODEL = joblib.load(p)
            MODEL_INFO = {"source": "joblib", "path": str(p)}
            print(f"Loaded joblib pipeline: {p}")
            return

    print("WARNING: No model loaded. Set MLFLOW_RUN_ID env var or place model_pipeline.joblib next to serve.py.")


_load_model()


# ── Request / response schemas ────────────────────────────────────────────────

class BuildingInput(BaseModel):
    property_type: str = Field(..., example="Office")
    year_built: int = Field(..., ge=1800, le=2024, example=1975)
    gross_floor_area: float = Field(..., gt=0, example=120000)
    primary_fuel_type: str = Field(..., example="Natural Gas")
    borough: str = Field(..., example="Manhattan")
    largest_property_use_type: Optional[str] = Field(None, example="Office")
    number_of_buildings: Optional[int] = Field(1, ge=1)
    energy_star_score: Optional[float] = Field(None, ge=1, le=100)

    class Config:
        json_schema_extra = {
            "example": {
                "property_type": "Office",
                "year_built": 1975,
                "gross_floor_area": 120000,
                "primary_fuel_type": "Natural Gas",
                "borough": "Manhattan",
            }
        }


class PredictionOutput(BaseModel):
    site_eui: float
    unit: str = "kBtu/ft²/yr"
    efficiency_band: str
    note: str


class BatchInput(BaseModel):
    buildings: list[BuildingInput]


class BatchOutput(BaseModel):
    predictions: list[PredictionOutput]
    count: int


# ── Helper ────────────────────────────────────────────────────────────────────

def _efficiency_band(eui: float) -> str:
    if eui < 60:   return "efficient"
    if eui < 100:  return "moderate"
    if eui < 150:  return "high"
    return "very_high"


def _predict_one(data: BuildingInput) -> PredictionOutput:
    if MODEL is None:
        raise HTTPException(status_code=503, detail="No model loaded. See startup logs.")

    row = data.model_dump()
    row["building_age"] = 2024 - row["year_built"]
    df = pd.DataFrame([row])

    try:
        pred = MODEL.predict(df)
        eui = float(np.clip(pred[0], 5, 2000))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

    band = _efficiency_band(eui)
    note = {
        "efficient": "Below NYC median (82). Top-quartile performance.",
        "moderate":  "Near NYC median. Moderate retrofit opportunity.",
        "high":      "Above median. LL97 penalty risk — audit recommended.",
        "very_high": "Significantly above median. Priority for deep retrofit.",
    }[band]

    return PredictionOutput(site_eui=round(eui, 1), efficiency_band=band, note=note)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL is not None}


@app.get("/model/info")
def model_info():
    return MODEL_INFO or {"status": "no model loaded"}


@app.post("/predict", response_model=PredictionOutput)
def predict(data: BuildingInput):
    return _predict_one(data)


@app.post("/predict/batch", response_model=BatchOutput)
def predict_batch(batch: BatchInput):
    if len(batch.buildings) > 500:
        raise HTTPException(status_code=400, detail="Batch size limit is 500.")
    results = [_predict_one(b) for b in batch.buildings]
    return BatchOutput(predictions=results, count=len(results))


# ── Dev entrypoint ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("serve:app", host="0.0.0.0", port=8000, reload=True)
