# Actualización de Bodegas: Machine Learning

La plataforma analítica está en `ml-platform/`. Utiliza ventas históricas del dataset M5 Forecasting para entrenar pronósticos de demanda y genera un inventario sintético separado para demostrar cálculos de reposición.

Desde esta carpeta:

```bash
docker compose -f docker-compose.ml.yml up --build
```

Dashboard: http://localhost:8050 · FastAPI Swagger: http://localhost:8000/docs · MLflow: http://localhost:5000.

Lee `ml-platform/README.md` para conocer el alcance de la muestra M5, el proceso de evaluación temporal, los supuestos de inventario, los endpoints y las limitaciones. M5 no contiene existencias reales de Walmart. La API Python se mantiene separada del backend Java/Oracle; no se deben presentar como integrados productivamente hasta implementar y probar esa conexión.
