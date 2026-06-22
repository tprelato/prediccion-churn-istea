"""Contratos de entrada/salida de la API (validación con Pydantic).

El esquema replica exactamente las 15 features que espera el pipeline
serializado en `models/model.joblib`. Los `Literal` de las categóricas se
derivan de los valores reales presentes en `churn_sintetico.csv`, de modo que
un valor fuera de dominio se rechaza con HTTP 422 antes de llegar al modelo.
"""
from typing import Literal, Optional

from pydantic import BaseModel, Field


# Dominios reales de las variables categóricas (extraídos del dataset).
ContractType = Literal["mensual", "anual", "bianual"]
PaymentMethod = Literal["transferencia", "debito", "credito", "efectivo"]
InternetService = Literal["cable", "fibra", "movil", "ninguno"]
Region = Literal["centro", "norte", "sur", "oeste"]
Binario = Literal[0, 1]


class ClienteIn(BaseModel):
    """Un cliente a evaluar. Refleja 1:1 las columnas de entrada del modelo."""

    # --- Numéricas ---
    tenure_months: int = Field(..., ge=0, description="Meses de antigüedad como cliente")
    monthly_charge: float = Field(..., ge=0, description="Cargo mensual ($)")
    total_charges: float = Field(..., ge=0, description="Total facturado histórico ($)")
    support_tickets: int = Field(..., ge=0, description="Tickets de soporte abiertos")
    late_payments: int = Field(..., ge=0, description="Cantidad de pagos atrasados")
    avg_monthly_usage_gb: float = Field(..., ge=0, description="Consumo mensual promedio (GB)")
    num_products: int = Field(..., ge=0, description="Cantidad de productos contratados")
    customer_age: int = Field(..., ge=0, le=120, description="Edad del cliente")

    # --- Categóricas ---
    contract_type: ContractType
    payment_method: PaymentMethod
    internet_service: InternetService
    region: Region

    # --- Binarias (0/1) ---
    has_streaming: Binario
    has_security_pack: Binario
    is_promo: Binario

    model_config = {
        # Rechaza campos no declarados (contrato estricto → 422 ante basura).
        "extra": "forbid",
        "json_schema_extra": {
            "examples": [
                {
                    "tenure_months": 5,
                    "monthly_charge": 70.5,
                    "total_charges": 352.5,
                    "support_tickets": 4,
                    "late_payments": 2,
                    "avg_monthly_usage_gb": 90.0,
                    "num_products": 1,
                    "customer_age": 28,
                    "contract_type": "mensual",
                    "payment_method": "efectivo",
                    "internet_service": "fibra",
                    "region": "centro",
                    "has_streaming": 1,
                    "has_security_pack": 0,
                    "is_promo": 1,
                }
            ]
        }
    }


class PredictRequest(BaseModel):
    """Request de predicción: un cliente y, opcionalmente, un umbral de decisión.

    El umbral es configurable porque el criterio de negocio del Parcial 1 fue
    rankear por probabilidad (ROC-AUC): marketing decide a partir de qué
    probabilidad considerar a un cliente 'en riesgo' según su presupuesto de
    campaña, sin reentrenar el modelo.
    """

    cliente: ClienteIn
    threshold: float = Field(0.5, ge=0.0, le=1.0, description="Umbral de decisión churn")


class PrediccionOut(BaseModel):
    """Respuesta de la predicción."""

    churn: int = Field(..., description="1 si la prob. supera el umbral, 0 si no")
    probability: float = Field(..., description="Probabilidad estimada de churn [0,1]")
    threshold: float = Field(..., description="Umbral aplicado para la decisión")
    risk_band: Literal["bajo", "medio", "alto"] = Field(..., description="Banda de riesgo")
    model_version: Optional[str] = Field(None, description="Versión del modelo servido")


class HealthOut(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: Optional[str] = None
