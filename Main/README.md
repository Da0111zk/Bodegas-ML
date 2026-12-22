# 🏭 Sistema de Gestión de Bodegas

<p align="center">
  <strong>Warehouse Management System</strong><br/>
  Plataforma de gestión de inventario con arquitectura de microservicios e integración de Machine Learning.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Java-Backend-orange?style=flat-square&logo=openjdk" />
  <img src="https://img.shields.io/badge/Python-Machine%20Learning-blue?style=flat-square&logo=python" />
  <img src="https://img.shields.io/badge/Spring%20Boot-Microservices-6DB33F?style=flat-square&logo=springboot" />
  <img src="https://img.shields.io/badge/FastAPI-API-009688?style=flat-square&logo=fastapi" />
  <img src="https://img.shields.io/badge/Docker-Containers-2496ED?style=flat-square&logo=docker" />
  <img src="https://img.shields.io/badge/MLflow-Experiment%20Tracking-0194E2?style=flat-square" />
</p>

---

## Overview

Sistema de gestión de bodegas desarrollado como proyecto personal de ingeniería de software, orientado a integrar operaciones de inventario con capacidades de análisis predictivo.

La solución combina una arquitectura backend distribuida en microservicios con una plataforma independiente de Machine Learning, permitiendo trabajar tanto con procesos operacionales como con información histórica para la estimación de demanda.

El proyecto explora la integración de distintas áreas de desarrollo: backend, bases de datos, procesamiento de datos, modelos predictivos, infraestructura y automatización.

## Contenido

- [Arquitectura](#arquitectura)
- [Componentes principales](#componentes-principales)
- [Machine Learning](#machine-learning)
- [Stack tecnológico](#stack-tecnológico)
- [Infraestructura y automatización](#infraestructura-y-automatización)
- [Estado del proyecto](#estado-del-proyecto)

---

## Arquitectura

La solución se organiza en dos dominios principales que mantienen responsabilidades independientes:

```mermaid
flowchart TB
    U["Usuarios / Clientes"]
    U --> B["Backend · Spring Boot"]

    subgraph CORE["Gestión operacional"]
        B --> MS["Microservicios"]
        MS --> DB[("Oracle Database")]
    end

    subgraph ML["Plataforma de Machine Learning"]
        DATA["Datos históricos"]
        DATA --> PRE["Procesamiento"]
        PRE --> TRAIN["Entrenamiento y evaluación"]
        TRAIN --> MLF["MLflow"]
        MLF --> API["FastAPI"]
        API --> DASH["Dashboard · Dash"]
    end

    MS -. "Integración de predicciones" .-> API
```

### Diseño de la solución

- **Separación de responsabilidades:** los procesos operacionales y predictivos se gestionan mediante componentes diferenciados.
- **Arquitectura modular:** los microservicios agrupan funcionalidades relacionadas con el dominio de inventario.
- **Servicios independientes:** la plataforma ML dispone de su propio flujo de procesamiento, entrenamiento e inferencia.
- **Contenerización:** Docker permite estructurar los entornos de ejecución.

---

## Componentes principales

### 01 — Gestión operacional

Backend desarrollado con Java y Spring Boot, organizado mediante microservicios.

| Dominio | Responsabilidad |
|---|---|
| Productos | Administración de productos |
| Bodegas | Gestión de ubicaciones de almacenamiento |
| Inventario | Consulta y control de existencias |
| Ingresos | Registro de entradas |
| Egresos | Registro de salidas |
| Kardex | Historial de movimientos |
| Ajustes | Regularización de existencias |
| Traslados | Operaciones entre bodegas |

### 02 — Plataforma predictiva

Componente desarrollado en Python para procesar información histórica y generar estimaciones de demanda.

| Componente | Función |
|---|---|
| Data Processing | Preparación y transformación de datos |
| Training | Entrenamiento de modelos |
| Evaluation | Evaluación del rendimiento |
| MLflow | Seguimiento de experimentos |
| FastAPI | Exposición de predicciones |
| Dash | Visualización de resultados |

---

## Machine Learning

La plataforma utiliza información histórica del dataset **M5 Forecasting**, basado en ventas de Walmart, para experimentar con modelos de predicción de demanda.

### Pipeline de procesamiento

```mermaid
flowchart LR
    A["M5 Forecasting"] --> B["Data Processing"]
    B --> C["Feature Engineering"]
    C --> D["Model Training"]
    D --> E["Model Evaluation"]
    E --> F["MLflow"]
    F --> G["Inference API"]
    G --> H["Dashboard"]
```

### Capacidades predictivas

- Análisis de series temporales.
- Preparación de variables temporales.
- Pronóstico de demanda.
- Evaluación mediante métricas de error.
- Estimación de necesidades de reposición.
- Integración de predicciones con información de inventario.

**Nota sobre los datos:** las ventas históricas proceden del dataset M5 Forecasting. Los datos de inventario utilizados en escenarios de demostración se gestionan de forma independiente y pueden ser sintéticos.

---

## Stack tecnológico

<p align="center">
  <img src="https://skillicons.dev/icons?i=java,spring,python,postgres,docker,git,github,aws" />
</p>

| Categoría | Tecnologías |
|---|---|
| Backend | Java · Spring Boot |
| Arquitectura | Microservicios |
| Base de datos | Oracle Database |
| Lenguaje de datos | Python |
| Procesamiento | Pandas · NumPy |
| Machine Learning | Scikit-learn |
| API predictiva | FastAPI |
| Dashboard | Dash |
| Experiment Tracking | MLflow |
| Contenedores | Docker · Docker Compose |
| CI | GitHub Actions |
| Control de versiones | Git |

---

## Infraestructura y automatización

La infraestructura de desarrollo se estructura mediante contenedores, permitiendo administrar los servicios y sus dependencias.

El proyecto incorpora prácticas de integración continua para automatizar verificaciones y pruebas durante el desarrollo.

**Áreas de trabajo:**

- Construcción y ejecución de servicios contenerizados.
- Organización de entornos de desarrollo.
- Automatización de pruebas.
- Validación de componentes backend y ML.
- Seguimiento de cambios mediante control de versiones.

---

## Estado del proyecto

<sub>PROYECTO PERSONAL · DESARROLLO CONTINUO</sub>

El sistema se encuentra en evolución, con trabajo orientado a fortalecer la consistencia de las operaciones de inventario, la integración entre componentes y la validación de los modelos predictivos.

Las funcionalidades y capacidades descritas están sujetas a implementación y validación dentro del desarrollo.

---

<p align="center">
  <strong>Sistema de Gestión de Bodegas</strong><br/>
  Software Engineering · Data Processing · Machine Learning · MLOps
</p>