"""Pruebas de los contratos Pydantic (validación de tipos a nivel schema)."""
import pytest
from pydantic import ValidationError

from api.schemas import ClienteIn


def _cliente_valido():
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


def test_cliente_valido_se_construye():
    c = ClienteIn(**_cliente_valido())
    assert c.contract_type == "mensual"
    assert c.has_streaming == 1


@pytest.mark.parametrize(
    "campo,valor",
    [
        ("contract_type", "semanal"),
        ("payment_method", "bitcoin"),
        ("internet_service", "satelital"),
        ("region", "este"),
        ("has_security_pack", 5),
        ("customer_age", -3),
        ("monthly_charge", -1),
    ],
)
def test_valores_fuera_de_dominio_rechazados(campo, valor):
    data = _cliente_valido()
    data[campo] = valor
    with pytest.raises(ValidationError):
        ClienteIn(**data)
