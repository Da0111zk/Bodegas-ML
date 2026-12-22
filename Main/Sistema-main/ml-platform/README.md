# Bodegas ML Platform

Plataforma académica de pronóstico de ventas/demanda y simulación de reposición integrada como módulo independiente del sistema de bodegas Java/Spring Boot.

## Qué datos utiliza

- **Ventas históricas:** dataset M5 Forecasting de Walmart (`sales_train_evaluation.csv`).
- **Calendario:** `calendar.csv`, con fechas, eventos y variables SNAP.
- **Precios:** `sell_prices.csv`.
- **Inventario:** generado sintéticamente para esta demostración. M5 no contiene existencias reales, reservas, órdenes pendientes ni quiebres de stock.

El archivo `data/raw/m5-forecasting-accuracy.zip` (competencia M5 de Kaggle) no se versiona en Git: descárgalo y colócalo en esa ruta antes de ejecutar `prepare_m5.py` o construir las imágenes Docker. La primera ejecución extrae solo los archivos requeridos y crea una muestra reproducible. Por defecto selecciona los 10 productos con más ventas agregadas entre las tiendas `CA_1`, `CA_2` y `CA_3`, manteniendo las combinaciones disponibles por tienda (hasta 30 series). Se puede cambiar mediante `M5_STORES` y `M5_TOP_ITEMS`. Este alcance acotado evita entrenar el ejemplo sobre las 30.490 series completas en cada inicio.

## Arquitectura

1. **M5 + Pandas:** extracción, selección reproducible, transformación de formato ancho a largo, unión con calendario y precios.
2. **Scikit-learn:** RandomForestRegressor y HistGradientBoostingRegressor (pérdida Poisson, producto y bodega como categorías) para objetivos de 1, 7 y 30 días. Los modelos de 7/30 días estiman ventas acumuladas del horizonte. Para cada horizonte se elige el candidato con menor MAE promedio y se reentrena con todos los datos disponibles.
3. **Evaluación temporal:** tres cortes cronológicos (60%, 75% y 90% del historial); cada test cubre los 90 días posteriores al corte. Las etiquetas de entrenamiento terminan antes del inicio del test, con un embargo igual al horizonte evaluado (1, 7 o 30 días). Las métricas son el promedio de los tres cortes.
4. **MLflow:** registra parámetros, métricas, artefacto del modelo y métricas de evaluación.
5. **FastAPI:** expone predicción, historial, métricas, consulta de inventario y recomendación de reposición.
6. **Motor de reposición:** reglas deterministas. El pronóstico diario recursivo estima la demanda durante el lead time; se calcula ROP, posición de inventario y cantidad sugerida. El stock de seguridad se calcula con el error diario del modelo (`1,645 × σ diaria × √lead time`, nivel de servicio de 95%) y se informa un riesgo de quiebre aproximado.
7. **Plotly Dash:** visualiza historial, pronósticos y recomendación.
8. **LLM opcional:** asistente con tool calling para consultar inventario o ejecutar el cálculo de reposición. Solo dispone de herramientas de lectura/cálculo; no crea órdenes ni modifica existencias.
9. **Pytest + GitHub Actions:** pruebas rápidas y CI al modificar el módulo.

Los cambios realizados dentro de `ml-platform/` activan automáticamente el workflow de CI mediante el evento `push`, siempre que se publiquen en la rama correspondiente.

## Ejecución con Docker Compose

Desde `Sistema-Bodegas-main`:

```bash
docker compose -f docker-compose.ml.yml up --build
```

Servicios:
- Dashboard: http://localhost:8050
- FastAPI / Swagger: http://localhost:8000/docs
- Salud: http://localhost:8000/health
- MLflow: http://localhost:5000

La primera ejecución procesa el ZIP M5, crea los CSV derivados, entrena los modelos para 1, 7 y 30 días y registra el experimento en MLflow. Si el contenedor se reinicia y el modelo ya existe, no vuelve a entrenar. El procesamiento inicial puede tardar algunos minutos.

## Ejecución local (Windows PowerShell)

```powershell
cd ml-platform
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/prepare_m5.py
python scripts/train.py
uvicorn app.main:app --reload --port 8000
```

En otra terminal:

```powershell
cd ml-platform
.\.venv\Scripts\Activate.ps1
python dashboard/app.py
```

## Variables configurables

| Variable | Predeterminado | Propósito |
|---|---|---|
| `M5_STORES` | `CA_1,CA_2,CA_3` | Tiendas incluidas en la muestra |
| `M5_TOP_ITEMS` | `10` | Cantidad de productos seleccionados en el conjunto de tiendas |
| `RANDOM_STATE` | `7202` | Semilla de inventario sintético y modelos |
| `OPENAI_API_KEY` | vacío | Habilita el asistente LLM |
| `OPENAI_MODEL` | `gpt-4o-mini` | Modelo del asistente |

Para habilitar el asistente, define `OPENAI_API_KEY` en el entorno del host antes de ejecutar Compose. Nunca escribas una clave real en el repositorio ni en el ZIP. Sin clave, los demás endpoints siguen funcionando y `/assistant/query` informa que el LLM no está configurado.

## Endpoints

- `GET /health`
- `GET /summary`
- `GET /catalog`
- `GET /history?producto_id=1&bodega_id=1`
- `GET /model-metrics`
- `POST /predict/demand`
- `GET /inventory/{producto_id}?bodega_id=1`
- `POST /replenishment/recommend`
- `POST /assistant/query`

Ejemplo de predicción:

```json
{
  "producto_id": 1,
  "bodega_id": 1,
  "horizonte_dias": 7
}
```

Ejemplo de recomendación:

```json
{
  "producto_id": 1,
  "bodega_id": 1
}
```

Ejemplo de consulta al asistente:

```json
{
  "question": "¿Qué cantidad debería reponer para el producto 1 en la bodega 1?"
}
```

## Lógica de reposición

- Demanda durante lead time: suma del pronóstico diario recursivo para los días que tarda el proveedor.
- Punto de pedido: `ROP = demanda durante lead time + stock de seguridad`.
- Posición de inventario: `IP = stock disponible + pedidos pendientes - reservas`.
- Si `IP <= ROP`, se recomienda pedir `Q = max(0, nivel objetivo - IP)`; si no se alcanza el punto de pedido, la cantidad sugerida es 0.

El inventario generado incluye stock disponible, reservas, pedidos pendientes, lead time, stock de seguridad y nivel objetivo. Los valores son sintéticos y reproducibles; no describen el inventario de Walmart ni el de una bodega real.

## Resultado de la última evaluación incluida

La ejecución reproducible sobre la muestra seleccionada (10 productos × 3 tiendas, fechas 2011-01-29 a 2016-05-22) produjo estos resultados, promediados sobre tres cortes temporales. MAE está expresado en unidades acumuladas del horizonte; WAPE es porcentaje.

| Horizonte | MAE Random Forest | MAE Gradient Boosting | MAE baseline | WAPE del modelo elegido | Modelo que usa la API |
|---|---:|---:|---:|---:|---|
| 1 día | 9.090 | 8.494 | 10.557 | 28.11% | Gradient Boosting |
| 7 días | 48.809 | 44.447 | 49.032 | 20.99% | Gradient Boosting |
| 30 días | 213.581 | 212.679 | 252.551 | 23.81% | Gradient Boosting |

El baseline es el promedio móvil de los últimos 7 días multiplicado por el horizonte. Estas cifras no son comparables con las de versiones anteriores del README, porque cambiaron las variables, los modelos y el esquema de evaluación. Si cambias tiendas, productos, dependencias o datos, vuelve a entrenar y revisa `reports/m5_evaluation_metrics.json`.

## Evaluación y limitaciones

- MAE se informa en unidades de venta; WAPE se informa como porcentaje.
- Los resultados reales de evaluación se generan al entrenar; no se incluyen métricas inventadas o heredadas del dataset sintético anterior. Si ningún modelo supera el baseline en MAE para un horizonte, la API selecciona el baseline para ese horizonte y conserva los modelos solo como evaluados.
- La validación usa tres cortes temporales con ventana de test de 90 días. El modelo final se reentrena con todos los datos, por lo que no tiene un conjunto de test propio.
- La muestra son los 10 productos más vendidos, que son más fáciles de pronosticar que el catálogo completo; los resultados no se deben extrapolar.
- Los 10 productos se eligen por ventas de todo el historial, incluidas fechas posteriores a los cortes de evaluación, lo que puede sesgar la muestra.
- Los precios faltantes anteriores al primer registro de cada producto se completan con el primer precio posterior (`bfill`).
- Las variables de calendario (SNAP y eventos) del entrenamiento corresponden al día que se pronostica, igual que en la predicción.
- `fecha_inicio` debe ser posterior al último dato histórico (2016-05-22); de lo contrario la API responde 422. Las variables de demanda siempre salen de los últimos datos disponibles, por lo que fechas muy lejanas pierden precisión.
- El riesgo de quiebre es una aproximación normal que asume errores independientes entre días y usa el error del modelo de 1 día; probablemente subestima el riesgo real del pronóstico recursivo. El inventario sigue siendo sintético.
- El pronóstico diario para lead time es recursivo: las predicciones previas se incorporan a los lags posteriores.
- Precios futuros se aproximan con el último precio conocido; eventos y SNAP se consultan en el calendario M5 cuando están disponibles.
- El asistente LLM es opcional, requiere clave de proveedor y no debe considerarse un componente autónomo de decisión.
- No hay conexión productiva a Oracle ni escritura en el sistema Java. La API Python es un módulo analítico independiente; la integración operacional debe realizarse y validarse mediante contratos REST y datos autorizados.
- No se implementa todavía un registro/promoción formal de modelos ni un detector automático de data drift. MLflow tracking y las métricas de evaluación sí se registran.

## Pruebas

Desde `ml-platform`:

```bash
python -m pytest -q
```

La CI de GitHub Actions instala dependencias y ejecuta pruebas rápidas. No descarga ni reentrena el dataset M5 completo en cada commit.

## Seguridad

- No se incluyen credenciales de Oracle, wallet ni claves de LLM.
- El asistente solo tiene herramientas de consulta y cálculo; no existe herramienta de escritura de inventario.
- Antes de un uso real se requiere autenticación/autorización, gestión de secretos, validación de datos operacionales, monitoreo, revisión de sesgo/error y pruebas de integración con el backend.
