# Documento técnico de despliegue — Parcial 2

**Proyecto:** Predicción de Customer Churn · AndesLink Servicios Digitales S.A.
**Materia:** Laboratorio de Minería de Datos · ISTEA · Prof. Diego Mosquera
**Alumno:** Tiago Prelato

---

## 1. Objetivo de la entrega

Convertir el modelo entrenado y serializado en el Parcial 1 (`models/model.joblib`)
en un **servicio utilizable**: una API de inferencia, una GUI que la consume y un
empaquetado reproducible con Docker + Docker Compose.

## 2. Diagrama de arquitectura local

```
┌────────────────────────────────────────────────────────────────────┐
│                      docker-compose (red interna)                    │
│                                                                      │
│   ┌─────────────────────┐        HTTP POST          ┌──────────────┐ │
│   │   GUI (Streamlit)    │   /predict {cliente,      │  API         │ │
│   │   contenedor churn-  │ ─────  threshold} ──────► │  (FastAPI +  │ │
│   │   gui  ·  :8501      │                           │  Uvicorn)    │ │
│   │                      │ ◄──── JSON {churn,        │  churn-api   │ │
│   │   API_URL=           │       probability,        │  :8000       │ │
│   │   http://api:8000    │       risk_band}          │              │ │
│   └─────────────────────┘                           └──────┬───────┘ │
│            ▲                                                │         │
│            │                                       carga 1 vez        │
│            │ navegador                                      ▼         │
│            │ localhost:8501                        ┌──────────────┐   │
│            │                                       │ model.joblib │   │
│            │                                       │ (Pipeline:   │   │
│            │                                       │  Column-     │   │
│            │                                       │  Transformer │   │
│            │                                       │  + modelo)   │   │
│            │                                       └──────────────┘   │
└────────────┼─────────────────────────────────────────────────────────┘
             │
        Usuario (host Windows)
```

- **Puertos publicados al host:** API en `localhost:8000`, GUI en `localhost:8501`.
- **Comunicación interna:** la GUI llama a la API por el nombre de servicio
  `http://api:8000` (DNS interno de la red de Compose), no por `localhost`.
- **Arranque ordenado:** la GUI tiene `depends_on: api (service_healthy)`, así no
  intenta consumir la API antes de que el modelo esté cargado.

## 3. Componentes

| Componente | Tecnología | Responsabilidad |
|---|---|---|
| `api/schemas.py` | Pydantic | Contrato de entrada/salida + validación de tipos (Literals de las categóricas) |
| `api/model_loader.py` | joblib + pandas | Carga el pipeline una vez, arma la fila en el orden correcto, predice probabilidad |
| `api/main.py` | FastAPI + Uvicorn | Endpoints `GET /health`, `POST /predict`; manejo de errores; carga del modelo en el `lifespan` |
| `gui/app.py` | Streamlit | Formulario de 15 campos, llamada HTTP, visualización de probabilidad + banda de riesgo |
| `Dockerfile.api` / `Dockerfile.gui` | Docker | Imágenes reproducibles independientes |
| `docker-compose.yml` | Docker Compose | Orquesta ambos servicios, red, healthcheck, dependencias |

## 4. Contrato de la API

### `GET /health`
```json
{ "status": "ok", "model_loaded": true, "model_version": "1" }
```

### `POST /predict`
**Request:**
```json
{
  "cliente": {
    "tenure_months": 5, "monthly_charge": 70.5, "total_charges": 352.5,
    "support_tickets": 4, "late_payments": 2, "avg_monthly_usage_gb": 90.0,
    "num_products": 1, "customer_age": 28,
    "contract_type": "mensual", "payment_method": "efectivo",
    "internet_service": "fibra", "region": "centro",
    "has_streaming": 1, "has_security_pack": 0, "is_promo": 1
  },
  "threshold": 0.5
}
```
**Response (200):**
```json
{ "churn": 1, "probability": 0.8993, "threshold": 0.5,
  "risk_band": "alto", "model_version": "1" }
```
**Errores:** `422` (validación de tipos/dominio), `503` (modelo no cargado),
`500` (error de inferencia).

## 5. Decisiones técnicas y justificación

1. **Pipeline serializado completo como única unidad.** La API no reimplementa
   preprocesamiento: carga `model.joblib` (que incluye el `ColumnTransformer`).
   Evita *train/serve skew*.

2. **`scikit-learn` fijado a 1.5.2 en `requirements-api.txt`.** Debe coincidir con
   la versión de entrenamiento para des-serializar el artefacto sin advertencias ni
   errores de incompatibilidad de versión. Es la causa #1 de fallos al servir modelos.

3. **Validación de dominio con `Literal` de Pydantic.** Las categóricas solo aceptan
   los valores reales del dataset (`mensual/anual/bianual`, etc.); un valor inválido
   se rechaza con `422` antes de tocar el modelo. Las binarias solo aceptan `0/1`.

4. **Umbral de decisión configurable por request.** Coherente con la elección de
   ROC-AUC del Parcial 1: el modelo rankea por probabilidad y el negocio decide el
   umbral según su presupuesto de campaña, sin reentrenar.

5. **Modelo copiado dentro de la imagen (no montado por volumen).** El proyecto vive
   en una carpeta de OneDrive; montar volúmenes sincronizados en Windows puede dar
   problemas de lock/permisos. La imagen autocontenida es más reproducible.

6. **Carga del modelo una sola vez en el `lifespan`.** No se reentrena ni recarga por
   request (requisito de la consigna).

7. **GUI desacoplada vía `API_URL`.** Apunta a `http://api:8000` dentro de Compose y
   a `http://127.0.0.1:8000` fuera de Docker. La GUI no importa scikit-learn ni el
   modelo: solo arma el formulario y consume la API por HTTP (separación de
   responsabilidades).

## 6. Pruebas (pytest)

- `tests/test_api.py` — health 200; `/predict` devuelve el schema completo;
  coherencia de negocio (churner > leal); umbral configurable cambia la decisión;
  categoría inválida / campo faltante / binaria fuera de dominio / negativo → `422`.
- `tests/test_schemas.py` — construcción válida y rechazo de valores fuera de dominio
  a nivel de contrato Pydantic.

Ejecución: `python -m pytest tests/ -q` → **16 passed**.

## 7. Limitaciones actuales

- El modelo es el del Parcial 1 (Logistic Regression, ROC-AUC test ≈ 0.758); no se
  reentrenó en esta etapa.
- No hay autenticación ni rate-limiting (fuera del alcance del Parcial 2).
- El monitoreo técnico (Prometheus/Grafana) y de drift (Evidently) corresponden al
  Examen Final.
