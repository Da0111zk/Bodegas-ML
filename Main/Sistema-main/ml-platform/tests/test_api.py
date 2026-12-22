import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from app.main import app
from scripts.train import build_training_frame, wape

client = TestClient(app)

def test_health_endpoint_is_available():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] in {"ok", "degraded"}

def test_wape_is_percentage():
    actual = np.array([100.0, 100.0])
    predicted = np.array([90.0, 110.0])
    assert wape(actual, predicted) == 10.0

def test_training_features_use_real_forecast_dates_and_targets():
    dates = pd.date_range("2025-01-01", periods=50, freq="D")
    df = pd.DataFrame({
        "fecha": list(dates),
        "producto_id": 1,
        "bodega_id": 1,
        "demanda": np.arange(50, dtype=float),
        "precio": 2.0,
        "snap": 0,
        "event_1": 0,
        "event_2": 0
    })
    frame = build_training_frame(df)
    first_valid = frame.dropna(subset=["target_7"]).iloc[0]
    assert first_valid["dow"] == (first_valid["fecha"] + pd.Timedelta(days=1)).dayofweek
    assert first_valid["month"] == (first_valid["fecha"] + pd.Timedelta(days=1)).month
    assert first_valid["target_7"] == sum(range(int(first_valid.name + 1), int(first_valid.name + 8)))

def test_catalog_endpoint_returns_expected_shape(monkeypatch, tmp_path):
    from app import main

    monkeypatch.setattr(main, "DATASET_PATH", tmp_path / "daily_demand.csv")

    response = client.get("/catalog")

    assert response.status_code == 200

    data = response.json()

    assert set(data.keys()) == {
        "productos",
        "bodegas",
        "producto_origen",
        "bodega_origen"
    }

    assert data["productos"] == []
    assert data["bodegas"] == []
    assert data["producto_origen"] == {}
    assert data["bodega_origen"] == {}


def test_temporal_training_embargo_keeps_training_targets_before_test():
    from scripts.train import train_one
    dates = pd.date_range("2024-01-01", periods=180, freq="D")
    df = pd.DataFrame({
        "fecha": dates,
        "producto_id": 1,
        "bodega_id": 1,
        "dow": dates.dayofweek,
        "month": dates.month,
        "dayofyear": dates.dayofyear,
        "precio": 1.0,
        "snap": 0,
        "event_1": 0,
        "event_2": 0,
        "lag_1": 2.0,
        "lag_7": 2.0,
        "lag_14": 2.0,
        "lag_28": 2.0,
        "rolling_7": 2.0,
        "rolling_30": 2.0,
        "target_7": 14.0,
        "target_30": 60.0,
        "target_1": 2.0
    })
    cutoff = dates[130]
    _, metrics = train_one(df, 30, cutoff)
    assert pd.Timestamp(metrics["train_last_origin"]) + pd.Timedelta(days=30) <= cutoff
    assert pd.Timestamp(metrics["test_first_origin"]) > cutoff


def test_assistant_explains_missing_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    response = client.post("/assistant/query", json={
        "question": "Consulta el stock del producto 1 en la bodega 1"
    })
    assert response.status_code == 503
    assert "LLM no configurado" in response.json()["detail"]
