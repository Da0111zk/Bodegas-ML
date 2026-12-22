import os
import requests
import pandas as pd
from dash import Dash, dcc, html, Input, Output, State
import plotly.express as px

API = os.getenv("ML_API_URL", "http://localhost:8000")
app = Dash(__name__, title="Bodegas ML | Pronóstico y reposición")
app.layout = html.Div([
    html.H1("Bodegas ML Platform"),
    html.P("Ventas históricas M5 · Pronóstico de demanda · Inventario sintético · Reposición simulada"),
    html.Div(id="notice", style={"padding": "12px", "background": "#fff3cd", "borderRadius": "8px"}),
    html.Div(id="summary", style={"display": "flex", "gap": "12px", "flexWrap": "wrap", "margin": "16px 0"}),
    html.H2("Pronóstico de demanda"),
    html.Div([
        html.Label("Producto"), dcc.Dropdown(id="product", options=[], value=None, clearable=False),
        html.Label("Bodega/tienda M5"), dcc.Dropdown(id="warehouse", options=[], value=None, clearable=False),
        html.Label("Horizonte"), dcc.Dropdown(
            id="horizon", options=[{"label": "7 días", "value": 7}, {"label": "30 días", "value": 30}],
            value=7, clearable=False
        ),
        html.Button("Calcular pronóstico y reposición", id="run", n_clicks=0)
    ], style={"display": "grid", "gridTemplateColumns": "repeat(4,minmax(150px,1fr))", "gap": "12px"}),
    html.Div(id="results", style={"marginTop": "18px"}),
    html.H2("Historial de ventas M5"),
    dcc.Graph(id="history"),
    html.H2("Métricas de evaluación temporal"),
    html.Pre(id="metrics", style={"background": "#f3f4f6", "padding": "12px", "overflowX": "auto"}),
    html.Footer("M5 no incluye existencias reales. Los valores de stock, reservas, pedidos pendientes y reposición son simulados.",
                style={"marginTop": "24px", "color": "#555"})
], style={"fontFamily": "Arial,sans-serif", "maxWidth": "1200px", "margin": "30px auto", "padding": "0 20px"})

@app.callback(
    Output("notice", "children"), Output("summary", "children"),
    Output("product", "options"), Output("product", "value"),
    Output("warehouse", "options"), Output("warehouse", "value"),
    Output("history", "figure"), Output("metrics", "children"),
    Input("run", "n_clicks"), State("product", "value"), State("warehouse", "value")
)
def load_dashboard(_clicks, current_product, current_warehouse):
    try:
        health = requests.get(API + "/health", timeout=10).json()
        summary = requests.get(API + "/summary", timeout=10).json()
        catalog = requests.get(API + "/catalog", timeout=10).json()
        metrics = requests.get(API + "/model-metrics", timeout=10).json()
        notice = ("Fuente de ventas: M5 Forecasting. Inventario: datos sintéticos para simulación; "
                  "no representa el stock real de Walmart.")
        cards = [
            html.Div([html.H3(f"{summary['rows']:,}"), html.P("Registros producto-tienda-día")],
                     style={"padding": "14px", "background": "#f3f4f6", "borderRadius": "8px"}),
            html.Div([html.H3(str(summary["products"])), html.P("Productos seleccionados")],
                     style={"padding": "14px", "background": "#f3f4f6", "borderRadius": "8px"}),
            html.Div([html.H3(str(summary["warehouses"])), html.P("Tiendas/bodegas seleccionadas")],
                     style={"padding": "14px", "background": "#f3f4f6", "borderRadius": "8px"}),
            html.Div([html.H3(f"{summary['total_sales_units']:,.0f}"), html.P("Unidades vendidas históricas")],
                     style={"padding": "14px", "background": "#f3f4f6", "borderRadius": "8px"})
        ]
        products = [{"label": f"{x} · {catalog.get('producto_origen', {}).get(str(x), 'Producto')}", "value": x} for x in catalog["productos"]]
        warehouses = [{"label": f"{x} · {catalog.get('bodega_origen', {}).get(str(x), 'Tienda')}", "value": x} for x in catalog["bodegas"]]
        product = current_product if current_product in catalog["productos"] else (catalog["productos"][0] if products else None)
        warehouse = current_warehouse if current_warehouse in catalog["bodegas"] else (catalog["bodegas"][0] if warehouses else None)
        records = requests.get(API + "/history", params={"producto_id": product, "bodega_id": warehouse, "limit": 365}, timeout=15).json()
        hist = pd.DataFrame(records)
        fig = px.line(hist, x="fecha", y="demanda", title="Ventas diarias históricas") if not hist.empty else px.line(title="Sin historial")
        return notice, cards, products, product, warehouses, warehouse, fig, str(metrics)
    except Exception as exc:
        return f"No se pudo conectar con la API: {exc}", [], [], None, [], None, px.line(title="API no disponible"), ""

@app.callback(
    Output("results", "children"), Input("run", "n_clicks"),
    State("product", "value"), State("warehouse", "value"), State("horizon", "value")
)
def predict(_clicks, product, warehouse, horizon):
    if not _clicks or product is None or warehouse is None:
        return "Selecciona un producto y una bodega."
    try:
        demand = requests.post(API + "/predict/demand", json={
            "producto_id": product, "bodega_id": warehouse, "horizonte_dias": horizon
        }, timeout=60).json()
        replenishment = requests.post(API + "/replenishment/recommend", json={
            "producto_id": product, "bodega_id": warehouse
        }, timeout=60).json()
        return html.Div([
            html.H3(f"Demanda estimada próximos {horizon} días: {demand['demanda_estimada_unidades']:.2f} unidades"),
            html.H3(f"Demanda durante lead time: {replenishment['demanda_estimada_lead_time']:.2f} unidades"),
            html.H3(f"Punto de pedido (ROP): {replenishment['punto_pedido']:.2f} unidades"),
            html.H3(f"Posición de inventario: {replenishment['posicion_inventario']} unidades"),
            html.H3(f"Cantidad sugerida: {replenishment['cantidad_sugerida']} unidades"),
            html.P(f"Lead time: {replenishment['lead_time_dias']} días · "
                   f"Stock de seguridad: {replenishment['stock_seguridad']} · "
                   f"¿Requiere reposición?: {'Sí' if replenishment['requiere_reposicion'] else 'No'}"),
            html.P(replenishment["nota"])
        ], style={"padding": "18px", "background": "#eef2ff", "borderRadius": "8px"})
    except Exception as exc:
        return f"Error al consultar API: {exc}"

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8050, debug=False)
