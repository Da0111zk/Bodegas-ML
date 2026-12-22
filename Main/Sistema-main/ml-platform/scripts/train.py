from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from app.settings import DATASET_PATH, CALENDAR_PATH, ARTIFACT_DIR, RANDOM_STATE, M5_STORES
from app.ml import FEATURES

def wape(actual, predicted):
    denominator = float(np.abs(actual).sum())
    return float(np.abs(actual - predicted).sum() / denominator * 100) if denominator else 0.0

def build_training_frame(df):
    df = df.sort_values(["producto_id", "bodega_id", "fecha"]).copy()
    df["fecha"] = pd.to_datetime(df["fecha"])
    group = df.groupby(["producto_id", "bodega_id"], sort=False)["demanda"]
    df["lag_1"] = df["demanda"]
    df["lag_7"] = group.shift(6)
    df["lag_14"] = group.shift(13)
    df["lag_28"] = group.shift(27)
    df["rolling_7"] = group.transform(lambda s: s.rolling(7, min_periods=7).mean())
    df["rolling_30"] = group.transform(lambda s: s.rolling(30, min_periods=30).mean())
    forecast_date = df["fecha"] + pd.Timedelta(days=1)
    df["dow"] = forecast_date.dt.dayofweek
    df["month"] = forecast_date.dt.month
    df["dayofyear"] = forecast_date.dt.dayofyear
    for col in ("snap", "event_1", "event_2"):
        if col in df.columns:
            df[col] = df.groupby(["producto_id", "bodega_id"], sort=False)[col].shift(-1)
    for h in (1, 7, 30):
        df[f"target_{h}"] = group.transform(
            lambda s, horizon=h: s.shift(-1).rolling(horizon, min_periods=horizon).sum().shift(-(horizon - 1))
        )
    return df

def make_models():
    return {
        "random_forest": RandomForestRegressor(
            n_estimators=200, max_depth=12, min_samples_leaf=3,
            random_state=RANDOM_STATE, n_jobs=-1),
        "hist_gb": HistGradientBoostingRegressor(
            loss="poisson", categorical_features=[0, 1], max_iter=300,
            learning_rate=0.05, random_state=RANDOM_STATE),
    }

def train_one(model_df, horizon, cutoff):
    train_end = cutoff - pd.Timedelta(days=horizon)
    train = model_df[model_df["fecha"] <= train_end]
    test = model_df[
        (model_df["fecha"] > cutoff)
        & (model_df["fecha"] <= cutoff + pd.Timedelta(days=90))
    ]
    if train.empty or test.empty:
        raise ValueError(f"No hay suficientes observaciones para horizonte {horizon}.")
    actual = test[f"target_{horizon}"].to_numpy(dtype=float)
    baseline = test["rolling_7"].to_numpy(dtype=float) * horizon
    results = {}
    for name, candidate in make_models().items():
        candidate.fit(train[FEATURES], train[f"target_{horizon}"])
        predicted = candidate.predict(test[FEATURES])
        results[name] = (
            candidate,
            float(mean_absolute_error(actual, predicted)),
            wape(actual, predicted),
            predicted,
        )
    best = min(results, key=lambda n: results[n][1])
    model, mae, wape_pct, predicted_best = results[best]
    residuals = pd.DataFrame({
        "producto_id": test["producto_id"].to_numpy(),
        "bodega_id": test["bodega_id"].to_numpy(),
        "error": actual - predicted_best,
    })
    sigma = {
        f"{int(p)}|{int(b)}": float(v)
        for (p, b), v in residuals.groupby(["producto_id", "bodega_id"])["error"].std().items()
    }
    return model, {
        "mae": mae,
        "baseline_mae": float(mean_absolute_error(actual, baseline)),
        "wape_pct": wape_pct,
        "best_candidate": best,
        "candidates_mae": {n: r[1] for n, r in results.items()},
        "candidates_wape": {n: r[2] for n, r in results.items()},
        "sigma_error": sigma,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_last_origin": str(train.fecha.max().date()),
        "test_first_origin": str(test.fecha.min().date()),
        "cutoff": str(cutoff.date()),
        "embargo_days": int(horizon),
    }

def rolling_cutoffs(model_df, folds=3, start=0.6, end=0.9):
    dates = np.sort(model_df["fecha"].unique())
    return [pd.Timestamp(dates[int(len(dates) * p)]) for p in np.linspace(start, end, folds)]

def evaluate_horizon(model_df, horizon, cutoffs):
    folds = [train_one(model_df, horizon, c)[1] for c in cutoffs]
    candidates = {
        n: float(np.mean([f["candidates_mae"][n] for f in folds]))
        for n in folds[0]["candidates_mae"]
    }
    best = min(candidates, key=candidates.get)
    metrics = {
        **folds[-1],
        "mae": candidates[best],
        "baseline_mae": float(np.mean([f["baseline_mae"] for f in folds])),
        "wape_pct": float(np.mean([f["candidates_wape"][best] for f in folds])),
        "best_candidate": best,
        "candidates_mae": candidates,
        "folds": len(folds),
        "cutoffs": [str(c.date()) for c in cutoffs],
    }
    final = make_models()[best]
    final.fit(model_df[FEATURES], model_df[f"target_{horizon}"])
    return final, metrics

def main():
    if not DATASET_PATH.exists():
        raise SystemExit("Falta daily_demand.csv. Ejecuta primero: python scripts/prepare_m5.py")
    df = pd.read_csv(DATASET_PATH, parse_dates=["fecha"])
    required = {"fecha", "producto_id", "bodega_id", "demanda", "precio", "snap", "event_1", "event_2"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Columnas faltantes: {sorted(missing)}")
    frame = build_training_frame(df)
    model_df = frame.dropna(subset=FEATURES + ["target_1", "target_7", "target_30"]).copy()
    cutoffs = rolling_cutoffs(model_df)
    models, metrics = {}, {}
    model_selection = {}
    for horizon in (1, 7, 30):
        models[str(horizon)], metrics[str(horizon)] = evaluate_horizon(model_df, horizon, cutoffs)
        m = metrics[str(horizon)]
        m["model_beats_baseline"] = bool(m["mae"] < m["baseline_mae"])
        model_selection[str(horizon)] = (
            m["best_candidate"] if m["model_beats_baseline"] else "moving_average_baseline"
        )
        m["selected_model"] = model_selection[str(horizon)]
        print(f"Horizonte {horizon}d | MAE={m['mae']:.3f} | baseline MAE={m['baseline_mae']:.3f} "
              f"| WAPE={m['wape_pct']:.2f}% | mejor modelo={m['best_candidate']} "
              f"| seleccionado={m['selected_model']} | cortes={m['folds']}")

    sigma_diaria = {
        tuple(int(x) for x in key.split("|")): value
        for key, value in metrics["1"]["sigma_error"].items()
    }
    for m in metrics.values():
        m.pop("sigma_error", None)

    latest = frame.sort_values("fecha").groupby(["producto_id", "bodega_id"], as_index=False).tail(1)
    profile_cols = ["producto_id", "bodega_id", "precio", "lag_1", "lag_7", "lag_14", "lag_28", "rolling_7", "rolling_30"]
    profile = latest[profile_cols].copy()
    series_history = {}
    for (product, warehouse), group in df.sort_values("fecha").groupby(["producto_id", "bodega_id"]):
        series_history[(int(product), int(warehouse))] = group["demanda"].tail(60).astype(float).tolist()
    calendar = pd.read_csv(CALENDAR_PATH) if CALENDAR_PATH.exists() else pd.DataFrame()
    bundle = {
        "models": models,
        "model_selection": model_selection,
        "profile": profile,
        "series_history": series_history,
        "calendar": calendar,
        "metrics": metrics,
        "sigma_diaria": sigma_diaria,
        "last_date": str(df["fecha"].max().date()),
        "dataset": "M5 Forecasting - sales_train_evaluation.csv",
        "inventory_source": "synthetic",
        "stores_selected": sorted(df["bodega_id"].unique().astype(int).tolist()),
        "products_selected": sorted(df["producto_id"].unique().astype(int).tolist()),
    }
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = ARTIFACT_DIR / "demand_model.joblib"
    joblib.dump(bundle, model_path)
    reports_dir = Path(__file__).resolve().parents[1] / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    pd.Series(metrics).to_json(reports_dir / "m5_evaluation_metrics.json", orient="index", indent=2)
    print(f"Modelo y perfiles guardados en {model_path}")

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri:
        import mlflow
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("bodegas-m5-demand")
        with mlflow.start_run(run_name="m5-temporal-multi-model"):
            mlflow.log_params({
                "dataset": bundle["dataset"],
                "candidates": ",".join(make_models().keys()),
                "random_state": RANDOM_STATE,
                "series": len(series_history), "rows": len(df),
                "cutoffs": ",".join(str(c.date()) for c in cutoffs),
                "stores": ",".join(M5_STORES),
            })
            for h, values in metrics.items():
                mlflow.log_param(f"best_candidate_{h}d", values["best_candidate"])
                mlflow.log_param(f"selected_model_{h}d", values["selected_model"])
                mlflow.log_metric(f"mae_{h}d", values["mae"])
                mlflow.log_metric(f"baseline_mae_{h}d", values["baseline_mae"])
                mlflow.log_metric(f"wape_pct_{h}d", values["wape_pct"])
                mlflow.log_metric(f"train_rows_{h}d", values["train_rows"])
                mlflow.log_metric(f"test_rows_{h}d", values["test_rows"])
            mlflow.log_artifact(str(model_path), artifact_path="models")
            mlflow.log_dict(metrics, "evaluation/temporal_metrics.json")
        print("Experimento registrado en MLflow.")

if __name__ == "__main__":
    main()
