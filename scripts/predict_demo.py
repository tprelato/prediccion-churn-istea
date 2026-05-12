"""Demuestra que el artefacto serializado puede cargarse y predecir sin reentrenar.

Cumple el criterio 8.3: 'el modelo debe poder cargarse sin errores desde un script independiente'.

Uso:
    python scripts/predict_demo.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd

from src.config import load_params, resolve


def main() -> None:
    params = load_params()
    model_path = resolve(params["artifacts"]["model_path"])
    if not model_path.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo en {model_path}. Ejecutá primero scripts/train.py."
        )

    pipeline = joblib.load(model_path)
    print(f"Modelo cargado desde {model_path}")

    sample = pd.DataFrame(
        [
            {
                "tenure_months": 5,
                "monthly_charge": 70.5,
                "total_charges": 352.5,
                "support_tickets": 4,
                "late_payments": 2,
                "avg_monthly_usage_gb": 90.0,
                "contract_type": "mensual",
                "payment_method": "efectivo",
                "internet_service": "fibra",
                "has_streaming": 1,
                "has_security_pack": 0,
                "num_products": 1,
                "region": "centro",
                "customer_age": 28,
                "is_promo": 1,
            },
            {
                "tenure_months": 60,
                "monthly_charge": 45.0,
                "total_charges": 2700.0,
                "support_tickets": 0,
                "late_payments": 0,
                "avg_monthly_usage_gb": 50.0,
                "contract_type": "bianual",
                "payment_method": "debito",
                "internet_service": "cable",
                "has_streaming": 0,
                "has_security_pack": 1,
                "num_products": 3,
                "region": "norte",
                "customer_age": 55,
                "is_promo": 0,
            },
        ]
    )

    preds = pipeline.predict(sample)
    probas = pipeline.predict_proba(sample)[:, 1]
    for i, (p, pr) in enumerate(zip(preds, probas)):
        print(f"  cliente {i}: pred={int(p)} prob_churn={pr:.3f}")


if __name__ == "__main__":
    main()
