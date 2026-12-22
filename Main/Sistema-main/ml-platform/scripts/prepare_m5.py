"""Prepara una muestra reproducible de M5 sin cargar todo el dataset en memoria."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import zipfile
import shutil
import numpy as np
import pandas as pd
from app.settings import (
    M5_ARCHIVE, M5_STORES, M5_TOP_ITEMS, DATA_DIR,
    DATASET_PATH, CALENDAR_PATH, INVENTORY_PATH, RANDOM_STATE
)

def extract_required_files():
    if not M5_ARCHIVE.exists():
        raise FileNotFoundError(
            f"No se encontró {M5_ARCHIVE}. Coloca m5-forecasting-accuracy.zip en data/raw/."
        )
    extract_dir = DATA_DIR / "m5_extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    required = ["sales_train_evaluation.csv", "calendar.csv", "sell_prices.csv"]
    with zipfile.ZipFile(M5_ARCHIVE) as archive:
        for name in required:
            matches = [n for n in archive.namelist() if n.endswith("/" + name) or n == name]
            if not matches:
                raise FileNotFoundError(f"El archivo {name} no está dentro del ZIP M5.")
            target = extract_dir / name
            if not target.exists() or target.stat().st_size == 0:
                with archive.open(matches[0]) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    return extract_dir

def main():
    source = extract_required_files()
    sales_path = source / "sales_train_evaluation.csv"
    calendar_path = source / "calendar.csv"
    prices_path = source / "sell_prices.csv"

    # Primera pasada: encontrar los productos más vendidos por tienda.
    metadata = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
    sample = pd.read_csv(sales_path, nrows=1)
    day_cols = [c for c in sample.columns if c.startswith("d_")]
    usecols = metadata + day_cols
    dtypes = {c: "uint16" for c in day_cols}
    totals = []
    for chunk in pd.read_csv(sales_path, usecols=usecols, dtype=dtypes, chunksize=400):
        chunk = chunk[chunk["store_id"].isin(M5_STORES)]
        if chunk.empty:
            continue
        chunk["_total"] = chunk[day_cols].sum(axis=1)
        totals.append(chunk[["item_id", "store_id", "state_id", "_total"]])
    if not totals:
        raise ValueError(f"No se encontraron tiendas {M5_STORES} en M5.")
    totals_df = pd.concat(totals, ignore_index=True)
    top_items = (totals_df.groupby("item_id")["_total"].sum()
                 .sort_values(ascending=False).head(M5_TOP_ITEMS).index.tolist())
    available = set(zip(totals_df["item_id"], totals_df["store_id"]))
    selected = {(item, store) for store in M5_STORES for item in top_items if (item, store) in available}
    print(f"Series seleccionadas: {len(selected)} ({len(top_items)} productos compartidos entre tiendas seleccionadas).")

    # Segunda pasada: cargar solo las series seleccionadas y convertirlas a formato largo.
    selected_frames = []
    for chunk in pd.read_csv(sales_path, usecols=usecols, dtype=dtypes, chunksize=400):
        mask = chunk.apply(lambda r: (r["item_id"], r["store_id"]) in selected, axis=1)
        if mask.any():
            selected_frames.append(chunk.loc[mask].copy())
    selected_df = pd.concat(selected_frames, ignore_index=True)
    selected_df = selected_df.drop_duplicates(["item_id", "store_id"])
    selected_df["producto_id"] = selected_df["item_id"].astype("category").cat.codes + 1
    selected_df["bodega_id"] = selected_df["store_id"].astype("category").cat.codes + 1
    selected_df[["producto_id", "item_id"]].drop_duplicates().sort_values("producto_id").to_csv(DATA_DIR / "product_mapping.csv", index=False)
    selected_df[["bodega_id", "store_id", "state_id"]].drop_duplicates().sort_values("bodega_id").to_csv(DATA_DIR / "warehouse_mapping.csv", index=False)
    state_by_store = selected_df[["store_id", "state_id", "bodega_id"]].drop_duplicates().set_index("store_id").to_dict("index")

    sales_long = selected_df.melt(
        id_vars=metadata + ["producto_id", "bodega_id"], value_vars=day_cols,
        var_name="d", value_name="demanda"
    )
    sales_long["demanda"] = sales_long["demanda"].astype("float32")

    calendar = pd.read_csv(calendar_path)
    calendar["date"] = pd.to_datetime(calendar["date"])
    cal_cols = ["d", "date", "wm_yr_wk", "event_name_1", "event_name_2"]
    calendar = calendar[cal_cols + [c for c in calendar.columns if c.startswith("snap_")]]
    sales_long = sales_long.merge(calendar, on="d", how="left", validate="many_to_one")

    # Precios solo para las combinaciones seleccionadas.
    price_chunks = []
    for chunk in pd.read_csv(prices_path, chunksize=250000):
        key_mask = pd.MultiIndex.from_frame(chunk[["item_id", "store_id"]]).isin(selected)
        chunk = chunk[chunk["store_id"].isin(M5_STORES) & key_mask]
        if not chunk.empty:
            price_chunks.append(chunk[["store_id", "item_id", "wm_yr_wk", "sell_price"]])
    prices = pd.concat(price_chunks, ignore_index=True) if price_chunks else pd.DataFrame(
        columns=["store_id", "item_id", "wm_yr_wk", "sell_price"]
    )
    sales_long = sales_long.merge(
        prices, on=["store_id", "item_id", "wm_yr_wk"], how="left", validate="many_to_one"
    )
    sales_long = sales_long.sort_values(["store_id", "item_id", "date"])
    sales_long["sell_price"] = sales_long.groupby(["store_id", "item_id"])["sell_price"].transform(
        lambda s: s.ffill().bfill()
    )
    sales_long["sell_price"] = sales_long["sell_price"].fillna(sales_long["sell_price"].median()).fillna(0)

    state_snap = {"CA": "snap_CA", "TX": "snap_TX", "WI": "snap_WI"}
    sales_long["snap"] = 0
    for state, snap_col in state_snap.items():
        if snap_col in sales_long.columns:
            mask = sales_long["state_id"] == state
            sales_long.loc[mask, "snap"] = sales_long.loc[mask, snap_col].fillna(0).astype(int)

    sales_long["event_1"] = sales_long["event_name_1"].notna().astype("int8")
    sales_long["event_2"] = sales_long["event_name_2"].notna().astype("int8")
    result = sales_long[["date", "producto_id", "bodega_id", "demanda", "sell_price", "snap", "event_1", "event_2"]].copy()
    result = result.rename(columns={"date": "fecha", "sell_price": "precio"})
    result["fecha"] = result["fecha"].dt.strftime("%Y-%m-%d")
    result = result.sort_values(["producto_id", "bodega_id", "fecha"])
    result.to_csv(DATASET_PATH, index=False)

    # Calendario por tienda: permite usar eventos y SNAP cuando el calendario M5 los conoce.
    cal_rows = []
    for store_id, store_info in state_by_store.items():
        state_id = store_info["state_id"]
        bodega_id = int(store_info["bodega_id"])
        snap_col = state_snap.get(state_id)
        tmp = calendar[["date", "event_name_1", "event_name_2"]].copy()
        tmp["bodega_id"] = bodega_id
        tmp["snap"] = calendar[snap_col].fillna(0).astype(int) if snap_col in calendar.columns else 0
        tmp["event_1"] = tmp["event_name_1"].notna().astype(int)
        tmp["event_2"] = tmp["event_name_2"].notna().astype(int)
        tmp["fecha"] = tmp["date"].dt.strftime("%Y-%m-%d")
        cal_rows.append(tmp[["fecha", "bodega_id", "snap", "event_1", "event_2"]])
    pd.concat(cal_rows, ignore_index=True).drop_duplicates().to_csv(CALENDAR_PATH, index=False)

    # Inventario SIMULADO. M5 no contiene existencias reales de Walmart.
    rng = np.random.default_rng(RANDOM_STATE)
    avg = result.groupby(["producto_id", "bodega_id"])["demanda"].mean().reset_index(name="demanda_diaria_media")
    inventory = avg.copy()
    inventory["lead_time_dias"] = rng.integers(2, 11, size=len(inventory))
    inventory["stock_disponible"] = np.maximum(
        0, np.ceil(inventory["demanda_diaria_media"] * rng.uniform(5, 24, size=len(inventory)))
    ).astype(int)
    inventory["reservado"] = np.minimum(
        inventory["stock_disponible"],
        np.floor(inventory["stock_disponible"] * rng.uniform(0, 0.15, size=len(inventory)))
    ).astype(int)
    inventory["pedidos_pendientes"] = np.ceil(
        inventory["demanda_diaria_media"] * rng.uniform(0, 8, size=len(inventory))
    ).astype(int)
    inventory["stock_seguridad"] = np.ceil(
        inventory["demanda_diaria_media"] * np.sqrt(inventory["lead_time_dias"]) * 1.65
    ).astype(int)
    inventory["nivel_objetivo"] = np.ceil(
        inventory["demanda_diaria_media"] * (inventory["lead_time_dias"] + 14)
        + inventory["stock_seguridad"]
    ).astype(int)
    inventory.to_csv(INVENTORY_PATH, index=False)

    print(f"Dataset M5 preparado: {len(result):,} filas, {result.producto_id.nunique()} productos, "
          f"{result.bodega_id.nunique()} tiendas/bodegas, fechas {result.fecha.min()} a {result.fecha.max()}.")
    print(f"Archivos: {DATASET_PATH}, {CALENDAR_PATH}, {INVENTORY_PATH}")
    print("Importante: ventas históricas M5; inventario sintético reproducible, no inventario real de Walmart.")

if __name__ == "__main__":
    main()
