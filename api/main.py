"""API de inferencia de churn (FastAPI).

Endpoints:
  GET  /health   → liveness + estado del modelo
  POST /predict  → predicción de churn para un cliente
  GET  /metrics  → métricas Prometheus (Final: observabilidad)

El modelo se carga una única vez en el arranque (lifespan), no por request.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Histogram
from prometheus_fastapi_instrumentator import Instrumentator

from .model_loader import model_service, risk_band
from .schemas import HealthOut, PrediccionOut, PredictRequest


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: cargar el pipeline serializado una sola vez.
    try:
        model_service.load()
    except FileNotFoundError as exc:
        # No abortamos el arranque: /health reportará model_loaded=False
        # para que el problema sea observable en vez de tumbar el contenedor.
        print(f"[WARN] {exc}")
    yield
    # Shutdown: nada que liberar (joblib en memoria).


app = FastAPI(
    title="AndesLink · API de Predicción de Churn",
    description=(
        "Servicio de inferencia que carga el pipeline serializado "
        "(ColumnTransformer + modelo) y estima la probabilidad de abandono "
        "de un cliente. Parcial 2 — Laboratorio de Minería de Datos, ISTEA."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# --- Observabilidad (Final) -------------------------------------------------
# Métricas técnicas HTTP (requests, latencia, errores) expuestas en /metrics
# para que Prometheus las scrapee. `should_group_status_codes=False` conserva
# el código exacto (422 vs 503 vs 500) y permite calcular tasa de error real.
Instrumentator(
    should_group_status_codes=False,
    excluded_handlers=["/metrics"],
).instrument(app).expose(app, include_in_schema=False)

# Métricas de negocio del modelo: volumen de predicciones por resultado/banda
# y distribución de probabilidades. Un corrimiento sostenido de estas señales
# (p. ej. de golpe todo es "alto") es un indicio temprano de drift o de un
# problema aguas arriba, aun con la API técnicamente sana.
PREDICTIONS_TOTAL = Counter(
    "churn_predictions_total",
    "Predicciones servidas, por resultado (0/1) y banda de riesgo",
    labelnames=["result", "risk_band"],
)
PREDICTION_PROBABILITY = Histogram(
    "churn_prediction_probability",
    "Distribución de probabilidades de churn predichas",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)


@app.get("/health", response_model=HealthOut, tags=["infra"])
def health() -> HealthOut:
    """Liveness + estado del modelo (para Docker healthcheck y la GUI)."""
    loaded = model_service.is_loaded
    return HealthOut(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        model_version=model_service.model_version if loaded else None,
    )


@app.post("/predict", response_model=PrediccionOut, tags=["inferencia"])
def predict(req: PredictRequest) -> PrediccionOut:
    """Predice churn para un cliente y devuelve probabilidad + banda de riesgo."""
    if not model_service.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Modelo no disponible. Verificá que models/model.joblib exista.",
        )
    try:
        proba = model_service.predict_proba(req.cliente.model_dump())
    except Exception as exc:  # error inesperado de inferencia
        raise HTTPException(status_code=500, detail=f"Error de inferencia: {exc}")

    churn = int(proba >= req.threshold)
    band = risk_band(proba)
    PREDICTIONS_TOTAL.labels(result=str(churn), risk_band=band).inc()
    PREDICTION_PROBABILITY.observe(proba)

    return PrediccionOut(
        churn=churn,
        probability=round(proba, 4),
        threshold=req.threshold,
        risk_band=band,
        model_version=model_service.model_version,
    )


@app.get("/", tags=["infra"])
def root() -> JSONResponse:
    return JSONResponse(
        {
            "service": "churn-predictor-api",
            "docs": "/docs",
            "health": "/health",
            "predict": "POST /predict",
        }
    )
