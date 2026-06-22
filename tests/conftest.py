"""Fixtures compartidas para los tests de la API."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    # El context manager dispara el lifespan (carga el modelo una vez).
    with TestClient(app) as c:
        yield c


@pytest.fixture
def cliente_churner():
    """Cliente de alto riesgo (mensual, efectivo, baja antigüedad)."""
    return {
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


@pytest.fixture
def cliente_leal():
    """Cliente de bajo riesgo (bianual, alta antigüedad, sin incidencias)."""
    return {
        "tenure_months": 60,
        "monthly_charge": 45.0,
        "total_charges": 2700.0,
        "support_tickets": 0,
        "late_payments": 0,
        "avg_monthly_usage_gb": 50.0,
        "num_products": 3,
        "customer_age": 55,
        "contract_type": "bianual",
        "payment_method": "debito",
        "internet_service": "cable",
        "region": "norte",
        "has_streaming": 0,
        "has_security_pack": 1,
        "is_promo": 0,
    }
