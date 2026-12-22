from fastapi import FastAPI, HTTPException
import pandas as pd
from .schemas import DemandRequest, ReplenishmentRequest, AssistantRequest
from .ml import load_models, predict_horizon, forecast_daily, FechaInvalidaError
from .inventory import get_inventory, recommend_replenishment
from .settings import DATA_MODE, DATASET_PATH, INVENTORY_PATH

app = FastAPI(
    title="Bodegas ML API",
    version="2.0.0",
    description="Pronóstico de ventas M5, inventario sintético y simulación de reposición."
)

@app.get("/health")
def health():
    try:
        bundle = load_models()
        return {
            "status": "ok",
            "models_loaded": True,
            "data_mode": DATA_MODE,
            "dataset": bundle.get("dataset"),
            "last_historical_date": bundle.get("last_date"),
            "inventory_source": "synthetic",
            "warning": "M5 contiene ventas históricas; las existencias usadas por esta demo son sintéticas."
        }
    except Exception as exc:
        return {"status": "degraded", "models_loaded": False, "detail": str(exc), "data_mode": DATA_MODE}

@app.get("/summary")
def summary():
    if not DATASET_PATH.exists():
        raise HTTPException(503, "Dataset M5 no preparado")
    df = pd.read_csv(DATASET_PATH)
    return {
        "data_mode": DATA_MODE,
        "dataset": "M5 Forecasting",
        "rows": int(len(df)),
        "products": int(df.producto_id.nunique()),
        "warehouses": int(df.bodega_id.nunique()),
        "date_from": str(df.fecha.min()),
        "date_to": str(df.fecha.max()),
        "total_sales_units": round(float(df.demanda.sum()), 2),
        "inventory_source": "synthetic"
    }

@app.get("/catalog")
def catalog():
    if not DATASET_PATH.exists():
        return {
        "productos": [],
        "bodegas": [],
        "producto_origen": {},
        "bodega_origen": {}
    }
    df = pd.read_csv(DATASET_PATH, usecols=["producto_id", "bodega_id"])
    product_map_path = DATASET_PATH.parent / "product_mapping.csv"
    warehouse_map_path = DATASET_PATH.parent / "warehouse_mapping.csv"
    product_mapping = {}
    warehouse_mapping = {}
    if product_map_path.exists():
        product_map = pd.read_csv(product_map_path)
        product_mapping = {str(int(r.producto_id)): r.item_id for r in product_map.itertuples()}
    if warehouse_map_path.exists():
        warehouse_map = pd.read_csv(warehouse_map_path)
        warehouse_mapping = {str(int(r.bodega_id)): r.store_id for r in warehouse_map.itertuples()}
    return {
        "productos": sorted(df.producto_id.unique().astype(int).tolist()),
        "bodegas": sorted(df.bodega_id.unique().astype(int).tolist()),
        "producto_origen": product_mapping,
        "bodega_origen": warehouse_mapping
    }

@app.get("/history")
def history(producto_id: int | None = None, bodega_id: int | None = None, limit: int = 180):
    if not DATASET_PATH.exists():
        raise HTTPException(503, "Dataset M5 no preparado")
    df = pd.read_csv(DATASET_PATH, parse_dates=["fecha"])
    if producto_id is not None:
        df = df[df.producto_id == producto_id]
    if bodega_id is not None:
        df = df[df.bodega_id == bodega_id]
    df = df.sort_values("fecha").tail(min(max(limit, 1), 1000))
    df["fecha"] = df["fecha"].dt.strftime("%Y-%m-%d")
    return df.to_dict(orient="records")

@app.get("/model-metrics")
def model_metrics():
    return load_models()["metrics"]

@app.post("/predict/demand")
def predict_demand(req: DemandRequest):
    try:
        bundle = load_models()
        estimate = predict_horizon(
            req.producto_id, req.bodega_id, bundle, req.horizonte_dias, req.fecha_inicio
        )
        return {
            "producto_id": req.producto_id,
            "bodega_id": req.bodega_id,
            "horizonte_dias": req.horizonte_dias,
            "demanda_estimada_unidades": round(estimate, 2),
            "modelo_seleccionado": bundle["model_selection"].get(str(req.horizonte_dias), "random_forest"),
            "fecha_inicio": req.fecha_inicio or "día siguiente al último dato histórico",
            "dataset": "M5 Forecasting",
            "is_inventory_synthetic": True
        }
    except FechaInvalidaError as exc:
        raise HTTPException(422, str(exc))
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    except Exception as exc:
        raise HTTPException(503, str(exc))

@app.get("/inventory/{producto_id}")
def inventory(producto_id: int, bodega_id: int):
    try:
        result = get_inventory(producto_id, bodega_id)
        result["producto_id"] = int(result["producto_id"])
        result["bodega_id"] = int(result["bodega_id"])
        result["fuente"] = "inventario sintético"
        return result
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    except Exception as exc:
        raise HTTPException(503, str(exc))

@app.post("/replenishment/recommend")
def replenishment(req: ReplenishmentRequest):
    try:
        bundle = load_models()
        return recommend_replenishment(req.producto_id, req.bodega_id, bundle, req.fecha_inicio)
    except FechaInvalidaError as exc:
        raise HTTPException(422, str(exc))
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    except Exception as exc:
        raise HTTPException(503, str(exc))

@app.post("/assistant/query")
def assistant(req: AssistantRequest):
    try:
        from .assistant import answer_question
        return answer_question(req.question)
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    except Exception as exc:
        raise HTTPException(503, str(exc))
