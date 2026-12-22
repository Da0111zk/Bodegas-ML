import pandas as pd
from math import erf, sqrt
from .settings import INVENTORY_PATH
from .ml import forecast_daily

def get_inventory(producto_id: int, bodega_id: int):
    if not INVENTORY_PATH.exists():
        raise RuntimeError("No existe el inventario sintético. Ejecuta la preparación M5.")
    df = pd.read_csv(INVENTORY_PATH)
    row = df[(df.producto_id == producto_id) & (df.bodega_id == bodega_id)]
    if row.empty:
        raise KeyError("No existe inventario para esa combinación producto/bodega.")
    return row.iloc[0].to_dict()

def stockout_probability(position, mean, sd):
    if sd <= 0:
        return float(position < mean)
    z = (position - mean) / sd
    return 1 - 0.5 * (1 + erf(z / sqrt(2)))

def recommend_replenishment(producto_id: int, bodega_id: int, bundle, fecha_inicio=None):
    inventory = get_inventory(producto_id, bodega_id)
    lead_time = int(inventory["lead_time_dias"])
    daily = forecast_daily(producto_id, bodega_id, bundle, lead_time, fecha_inicio)
    demand_during_lead_time = sum(x["demanda_estimada"] for x in daily)

    sigma_daily = bundle.get("sigma_diaria", {}).get((int(producto_id), int(bodega_id)))
    if sigma_daily is not None:
        sd_lead_time = sigma_daily * sqrt(lead_time)
        safety_stock = round(1.645 * sd_lead_time, 2)
        safety_source = "calculado con el error del modelo (nivel de servicio 95%)"
    else:
        sd_lead_time = None
        safety_stock = int(inventory["stock_seguridad"])
        safety_source = "sintético"

    reorder_point = demand_during_lead_time + safety_stock
    available = int(inventory["stock_disponible"])
    reserved = int(inventory["reservado"])
    pending = int(inventory["pedidos_pendientes"])
    inventory_position = available + pending - reserved
    target_level = int(inventory["nivel_objetivo"])
    requires_replenishment = inventory_position <= reorder_point
    quantity_to_target = max(0, int(round(target_level - inventory_position)))
    suggested_quantity = quantity_to_target if requires_replenishment else 0
    stockout_risk = (
        round(stockout_probability(inventory_position, demand_during_lead_time, sd_lead_time), 4)
        if sd_lead_time is not None else None
    )
    return {
        "producto_id": producto_id,
        "bodega_id": bodega_id,
        "fuente_demanda": "pronóstico diario recursivo M5",
        "fuente_inventario": "sintético",
        "fuente_stock_seguridad": safety_source,
        "lead_time_dias": lead_time,
        "pronostico_diario_lead_time": daily,
        "demanda_estimada_lead_time": round(demand_during_lead_time, 2),
        "stock_seguridad": safety_stock,
        "punto_pedido": round(reorder_point, 2),
        "stock_disponible": available,
        "reservado": reserved,
        "pedidos_pendientes": pending,
        "posicion_inventario": inventory_position,
        "nivel_objetivo": target_level,
        "riesgo_quiebre": stockout_risk,
        "cantidad_sugerida": suggested_quantity,
        "cantidad_hasta_nivel_objetivo_si_se_ordena": quantity_to_target,
        "requiere_reposicion": requires_replenishment,
        "nota": "Simulación académica: M5 aporta ventas históricas, no existencias reales de Walmart."
    }