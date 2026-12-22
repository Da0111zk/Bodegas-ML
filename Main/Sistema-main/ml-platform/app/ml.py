from pathlib import Path
from datetime import timedelta
import joblib
import numpy as np
import pandas as pd
from .settings import ARTIFACT_DIR, DATA_DIR, CALENDAR_PATH

DEMAND_PATH = ARTIFACT_DIR / "demand_model.joblib"
FEATURES = [
    "producto_id", "bodega_id", "dow", "month", "dayofyear",
    "precio", "snap", "event_1", "event_2",
    "lag_1", "lag_7", "lag_14", "lag_28", "rolling_7", "rolling_30"
]

class FechaInvalidaError(ValueError):
    pass

def resolve_start_date(bundle, fecha_inicio=None):
    first_valid = pd.Timestamp(bundle["last_date"]) + timedelta(days=1)
    if fecha_inicio is None:
        return first_valid
    try:
        start = pd.Timestamp(fecha_inicio)
    except (ValueError, TypeError):
        raise FechaInvalidaError("fecha_inicio debe tener formato AAAA-MM-DD.")
    if start < first_valid:
        raise FechaInvalidaError(
            f"fecha_inicio no puede ser anterior a {first_valid.date()}, el día siguiente al último dato histórico."
        )
    return start

def load_models():
    if not DEMAND_PATH.exists():
        raise RuntimeError("Modelo no entrenado. Ejecuta python scripts/prepare_m5.py y python scripts/train.py.")
    return joblib.load(DEMAND_PATH)

def _calendar_features(bundle, bodega_id, date):
    date = pd.Timestamp(date)
    result = {
        "dow": int(date.dayofweek),
        "month": int(date.month),
        "dayofyear": int(date.dayofyear),
        "snap": 0,
        "event_1": 0,
        "event_2": 0,
    }
    calendar = bundle.get("calendar")
    if calendar is not None and not calendar.empty:
        match = calendar[
            (calendar["bodega_id"] == bodega_id)
            & (calendar["fecha"] == date.strftime("%Y-%m-%d"))
        ]
        if not match.empty:
            r = match.iloc[0]
            for key in ("snap", "event_1", "event_2"):
                result[key] = int(r[key])
    return result

def build_features(producto_id, bodega_id, bundle, fecha_inicio=None):
    fecha_inicio = resolve_start_date(bundle, fecha_inicio)
    profile = bundle["profile"]
    row = profile[(profile.producto_id == producto_id) & (profile.bodega_id == bodega_id)]
    if row.empty:
        raise KeyError("No existe la combinación producto/bodega en la muestra M5.")
    r = row.iloc[0]
    date_features = _calendar_features(bundle, bodega_id, fecha_inicio)
    return {
        "producto_id": int(producto_id),
        "bodega_id": int(bodega_id),
        **date_features,
        "precio": float(r.precio),
        "lag_1": float(r.lag_1),
        "lag_28": float(r.lag_28),
        "lag_7": float(r.lag_7),
        "lag_14": float(r.lag_14),
        "rolling_7": float(r.rolling_7),
        "rolling_30": float(r.rolling_30),
    }

def predict_horizon(producto_id, bodega_id, bundle, horizon, fecha_inicio=None):
    feat = build_features(producto_id, bodega_id, bundle, fecha_inicio)
    selected = bundle.get("model_selection", {}).get(str(horizon), "random_forest")
    if selected == "moving_average_baseline":
        return max(0.0, float(feat["rolling_7"]) * horizon)
    model = bundle["models"][str(horizon)]
    X = pd.DataFrame([{key: feat[key] for key in FEATURES}])
    return max(0.0, float(model.predict(X)[0]))

def forecast_daily(producto_id, bodega_id, bundle, days, fecha_inicio=None):
    """Pronóstico recursivo diario para estimar demanda durante el lead time."""
    if not 1 <= int(days) <= 90:
        raise ValueError("El horizonte diario debe estar entre 1 y 90 días.")
    start = resolve_start_date(bundle, fecha_inicio)
    profile = bundle["profile"]
    row = profile[(profile.producto_id == producto_id) & (profile.bodega_id == bodega_id)]
    if row.empty:
        raise KeyError("No existe la combinación producto/bodega en la muestra M5.")
    r = row.iloc[0]
    history = list(bundle["series_history"][(int(producto_id), int(bodega_id))])
    price = float(r.precio)
    daily_model = bundle["models"]["1"]
    output = []
    for offset in range(days):
        target_date = start + timedelta(days=offset)
        cal = _calendar_features(bundle, bodega_id, target_date)
        values = {
            "producto_id": int(producto_id), "bodega_id": int(bodega_id),
            **cal, "precio": price, **history_features(history),
        }
        if bundle.get("model_selection", {}).get("1", "random_forest") == "moving_average_baseline":
            prediction = max(0.0, float(values["rolling_7"]))
        else:
            X = pd.DataFrame([{key: values[key] for key in FEATURES}])
            prediction = max(0.0, float(daily_model.predict(X)[0]))
        output.append({"fecha": target_date.strftime("%Y-%m-%d"), "demanda_estimada": round(prediction, 3)})
        history.append(prediction)
    return output

def history_features(history):
    h = np.asarray(history, dtype=float)
    def at(n):
        return float(h[-n]) if len(h) >= n else float(h.mean())
    return {
        "lag_1": at(1), "lag_7": at(7), "lag_14": at(14), "lag_28": at(28),
        "rolling_7": float(h[-7:].mean()), "rolling_30": float(h[-30:].mean()),
    }