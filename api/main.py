"""API de inferencia de churn (FastAPI).

Endpoints:
  GET  /health   → liveness + estado del modelo
  POST /predict  → predicción de churn para un cliente

El modelo se carga una única vez en el arranque (lifespan), no por request.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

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

    return PrediccionOut(
        churn=int(proba >= req.threshold),
        probability=round(proba, 4),
        threshold=req.threshold,
        risk_band=risk_band(proba),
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
