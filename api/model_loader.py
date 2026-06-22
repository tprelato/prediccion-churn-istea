"""Carga del pipeline serializado una sola vez (singleton de proceso).

Cumple el requisito de la consigna: "El modelo entrenado debe poder cargarse
para inferencia sin necesidad de reentrenar en cada ejecución". El pipeline
(`ColumnTransformer + modelo`) viene completo dentro de `model.joblib`, así que
la API no reimplementa preprocesamiento (evita train/serve skew).

La ruta del modelo se resuelve, en orden de prioridad:
  1. variable de entorno MODEL_PATH (la usa la imagen Docker),
  2. models/model.joblib relativo al root del proyecto.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd

# Orden de columnas que el pipeline espera (mismo del dataset, sin el target).
FEATURE_ORDER = [
    "tenure_months",
    "monthly_charge",
    "total_charges",
    "support_tickets",
    "late_payments",
    "avg_monthly_usage_gb",
    "num_products",
    "customer_age",
    "contract_type",
    "payment_method",
    "internet_service",
    "region",
    "has_streaming",
    "has_security_pack",
    "is_promo",
]

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ModelService:
    """Encapsula el pipeline cargado y la lógica de inferencia."""

    def __init__(self) -> None:
        self._pipeline = None
        self.model_version: Optional[str] = os.getenv("MODEL_VERSION", "1")
        self.model_path = Path(
            os.getenv("MODEL_PATH", str(PROJECT_ROOT / "models" / "model.joblib"))
        )

    def load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"No se encontró el modelo en {self.model_path}. "
                "Ejecutá 'python -m scripts.train' primero."
            )
        self._pipeline = joblib.load(self.model_path)

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    def predict_proba(self, cliente: dict) -> float:
        """Devuelve la probabilidad de churn (clase 1) para un cliente."""
        if self._pipeline is None:
            raise RuntimeError("El modelo no está cargado.")
        # Una fila, columnas en el orden que el pipeline aprendió.
        row = pd.DataFrame([cliente])[FEATURE_ORDER]
        proba = self._pipeline.predict_proba(row)[0, 1]
        return float(proba)


def risk_band(probability: float) -> str:
    """Traduce una probabilidad a banda de riesgo para lectura de negocio."""
    if probability >= 0.66:
        return "alto"
    if probability >= 0.33:
        return "medio"
    return "bajo"


# Instancia compartida a nivel de módulo (se carga en el startup de la app).
model_service = ModelService()
