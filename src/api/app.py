"""
src/api/app.py — FastAPI REST API for demand forecasting.

Endpoints:
  GET  /health      — Health check
  POST /predict     — Single or batch prediction
  GET  /model/info  — Model metadata
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
from loguru import logger
import time

from src.models.predict import load_model, predict

# ── App setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Demand Forecast API",
    description="ML-powered weekly demand forecasting by SKU",
    version="1.0.0",
)

# Load model once at startup
_bundle: dict | None = None

@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _bundle
    # Keep injected bundle during tests; only load from disk when unset.
    if _bundle is None:
        try:
            _bundle = load_model()
            logger.info("Model loaded successfully at startup.")
        except FileNotFoundError as e:
            logger.error(str(e))
    yield


app.router.lifespan_context = lifespan


# ── Schemas ───────────────────────────────────────────────────────────────────

class ForecastInput(BaseModel):
    sku_id:          str   = Field(..., json_schema_extra={"example": "SKU-0001"})
    week_of_year:    int   = Field(..., ge=1, le=53, json_schema_extra={"example": 12})
    month:           int   = Field(..., ge=1, le=12, json_schema_extra={"example": 3})
    quarter:         int   = Field(..., ge=1, le=4, json_schema_extra={"example": 1})
    lag_1w:          float = Field(..., ge=0, json_schema_extra={"example": 320.5})
    lag_4w:          float = Field(..., ge=0, json_schema_extra={"example": 290.0})
    lag_8w:          float = Field(..., ge=0, json_schema_extra={"example": 275.0})
    lag_12w:         float = Field(..., ge=0, json_schema_extra={"example": 260.0})
    rolling_mean_4w: float = Field(..., ge=0, json_schema_extra={"example": 300.0})
    rolling_std_4w:  float = Field(..., ge=0, json_schema_extra={"example": 25.0})
    is_promotion:    int   = Field(0, ge=0, le=1, json_schema_extra={"example": 0})
    discount_pct:    float = Field(0.0, ge=0, le=100, json_schema_extra={"example": 0.0})
    temp_mean:       float = Field(22.0, json_schema_extra={"example": 22.0})
    is_holiday:      int   = Field(0, ge=0, le=1, json_schema_extra={"example": 0})


class ForecastOutput(BaseModel):
    sku_id:     str
    prediction: float
    ci_lower:   float
    ci_upper:   float
    unit:       str = "units"
    latency_ms: float


class BatchInput(BaseModel):
    items: list[ForecastInput]


class BatchOutput(BaseModel):
    results:    list[ForecastOutput]
    count:      int
    latency_ms: float


class HealthResponse(BaseModel):
    status:       str
    model_loaded: bool


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health():
    return {"status": "ok", "model_loaded": _bundle is not None}


@app.post("/predict", response_model=ForecastOutput, tags=["Forecast"])
async def forecast_single(payload: ForecastInput):
    if _bundle is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run training first.")

    t0 = time.perf_counter()
    df = pd.DataFrame([payload.model_dump()])

    try:
        result = predict(df, bundle=_bundle)
    except Exception as exc:
        logger.error(f"Prediction error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))

    latency = round((time.perf_counter() - t0) * 1000, 2)
    logger.info(f"Predicted SKU {payload.sku_id} in {latency}ms")

    row = result.iloc[0]
    return ForecastOutput(
        sku_id=payload.sku_id,
        prediction=round(float(row["prediction"]), 2),
        ci_lower=round(float(row["ci_lower"]), 2),
        ci_upper=round(float(row["ci_upper"]), 2),
        latency_ms=latency,
    )


@app.post("/predict/batch", response_model=BatchOutput, tags=["Forecast"])
async def forecast_batch(payload: BatchInput):
    if _bundle is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run training first.")

    t0 = time.perf_counter()
    df = pd.DataFrame([item.model_dump() for item in payload.items])

    try:
        results = predict(df, bundle=_bundle)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    latency = round((time.perf_counter() - t0) * 1000, 2)
    outputs = [
        ForecastOutput(
            sku_id=payload.items[i].sku_id,
            prediction=round(float(results.iloc[i]["prediction"]), 2),
            ci_lower=round(float(results.iloc[i]["ci_lower"]), 2),
            ci_upper=round(float(results.iloc[i]["ci_upper"]), 2),
            latency_ms=latency,
        )
        for i in range(len(payload.items))
    ]
    return BatchOutput(results=outputs, count=len(outputs), latency_ms=latency)


@app.get("/model/info", tags=["Model"])
async def model_info():
    if _bundle is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    model = _bundle["model"]
    return {
        "model_type":    type(model).__name__,
        "n_features":    len(_bundle["feature_cols"]),
        "feature_names": _bundle["feature_cols"],
        "n_estimators":  model.n_estimators_,
    }
