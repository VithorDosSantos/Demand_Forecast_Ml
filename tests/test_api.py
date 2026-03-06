"""
tests/test_api.py — Integration tests for the FastAPI endpoints.
"""

import pytest
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

# Mock model bundle before importing app
mock_bundle = {
    "model": MagicMock(),
    "feature_cols": [
        "week_of_year", "month", "quarter", "lag_1w", "lag_4w",
        "lag_8w", "lag_12w", "rolling_mean_4w", "rolling_std_4w",
        "is_promotion", "discount_pct", "temp_mean", "is_holiday",
    ],
}
mock_bundle["model"].predict.return_value = np.array([350.0])
mock_bundle["model"].n_estimators_        = 500
mock_bundle["model"].feature_importances_ = np.ones(len(mock_bundle["feature_cols"]))

SAMPLE_PAYLOAD = {
    "sku_id":          "SKU-0001",
    "week_of_year":    12,
    "month":           3,
    "quarter":         1,
    "lag_1w":          320.5,
    "lag_4w":          290.0,
    "lag_8w":          275.0,
    "lag_12w":         260.0,
    "rolling_mean_4w": 300.0,
    "rolling_std_4w":  25.0,
    "is_promotion":    0,
    "discount_pct":    0.0,
    "temp_mean":       22.0,
    "is_holiday":      0,
}


@pytest.fixture
def client():
    with patch("src.api.app._bundle", mock_bundle):
        from src.api.app import app
        with TestClient(app) as c:
            yield c


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_predict_single(client):
    resp = client.post("/predict", json=SAMPLE_PAYLOAD)
    assert resp.status_code == 200
    data = resp.json()
    assert "prediction" in data
    assert data["prediction"] > 0
    assert data["ci_lower"] <= data["prediction"] <= data["ci_upper"]
    assert "latency_ms" in data


def test_predict_batch(client):
    payload = {"items": [SAMPLE_PAYLOAD, {**SAMPLE_PAYLOAD, "sku_id": "SKU-0002"}]}
    resp = client.post("/predict/batch", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 2
    assert len(data["results"]) == 2


def test_model_info(client):
    resp = client.get("/model/info")
    assert resp.status_code == 200
    info = resp.json()
    assert "n_features" in info
    assert info["n_features"] == len(mock_bundle["feature_cols"])


def test_predict_missing_field(client):
    bad_payload = {k: v for k, v in SAMPLE_PAYLOAD.items() if k != "lag_1w"}
    resp = client.post("/predict", json=bad_payload)
    assert resp.status_code == 422  # Unprocessable Entity
