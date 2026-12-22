import numpy as np
import pandas as pd
import pytest
from scripts.train import build_training_frame
from app.ml import history_features

def test_training_and_inference_features_match():
    rng = np.random.default_rng(7)
    n = 80
    df = pd.DataFrame({
        "fecha": pd.date_range("2015-01-01", periods=n),
        "producto_id": 1, "bodega_id": 1,
        "demanda": rng.integers(0, 50, n).astype(float),
    })
    frame = build_training_frame(df)
    for i in (40, 60, 79):
        expected = history_features(df["demanda"].iloc[: i + 1].tolist())
        for key, value in expected.items():
            assert frame.iloc[i][key] == pytest.approx(value)

def test_calendar_features_refer_to_forecast_day():
    rng = np.random.default_rng(11)
    n = 40
    df = pd.DataFrame({
        "fecha": pd.date_range("2015-01-01", periods=n),
        "producto_id": 1, "bodega_id": 1,
        "demanda": rng.integers(0, 50, n).astype(float),
        "snap": rng.integers(0, 2, n),
        "event_1": rng.integers(0, 4, n),
        "event_2": rng.integers(0, 3, n),
    })
    frame = build_training_frame(df)
    for i in (5, 20, 38):
        for col in ("snap", "event_1", "event_2"):
            assert frame.iloc[i][col] == df.iloc[i + 1][col]
        assert frame.iloc[i]["dow"] == df.iloc[i + 1]["fecha"].dayofweek

def test_resolve_start_date_rules():
    from app.ml import resolve_start_date, FechaInvalidaError
    bundle = {"last_date": "2016-05-22"}
    assert resolve_start_date(bundle) == pd.Timestamp("2016-05-23")
    assert resolve_start_date(bundle, "2016-05-23") == pd.Timestamp("2016-05-23")
    assert resolve_start_date(bundle, "2016-06-10") == pd.Timestamp("2016-06-10")
    for invalid in ("no-es-fecha", "2016-01-01", "2016-05-22"):
        with pytest.raises(FechaInvalidaError):
            resolve_start_date(bundle, invalid)

def test_invalid_fecha_inicio_returns_422(monkeypatch):
    from fastapi.testclient import TestClient
    import app.main as main_module
    monkeypatch.setattr(main_module, "load_models", lambda: {"last_date": "2016-05-22", "model_selection": {}})
    client = TestClient(main_module.app)
    for invalid in ("no-es-fecha", "2016-01-01"):
        response = client.post("/predict/demand", json={
            "producto_id": 1, "bodega_id": 1, "horizonte_dias": 7, "fecha_inicio": invalid,
        })
        assert response.status_code == 422

