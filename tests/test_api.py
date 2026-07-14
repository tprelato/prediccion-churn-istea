"""Pruebas de la API de inferencia (paridad con rúbrica §9.4 'API' y 'Pruebas').

Cubre: endpoint funcional, validación de tipos (422), respuesta consistente
con el contrato, manejo de errores y coherencia del modelo servido.
"""


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_churner_devuelve_schema_completo(client, cliente_churner):
    r = client.post("/predict", json={"cliente": cliente_churner})
    assert r.status_code == 200
    body = r.json()
    # El contrato de salida está completo y bien tipado.
    assert set(body) == {
        "churn", "probability", "threshold", "risk_band", "model_version"
    }
    assert body["churn"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0
    assert body["risk_band"] in ("bajo", "medio", "alto")


def test_predict_coherencia_negocio(client, cliente_churner, cliente_leal):
    """El churner debe tener mayor probabilidad que el cliente leal."""
    p_churner = client.post("/predict", json={"cliente": cliente_churner}).json()
    p_leal = client.post("/predict", json={"cliente": cliente_leal}).json()
    assert p_churner["probability"] > p_leal["probability"]
    assert p_churner["churn"] == 1
    assert p_leal["churn"] == 0


def test_threshold_configurable_cambia_decision(client, cliente_leal):
    """Con umbral muy bajo, hasta un cliente leal se marca como churn."""
    base = client.post("/predict", json={"cliente": cliente_leal}).json()
    assert base["churn"] == 0
    forzado = client.post(
        "/predict", json={"cliente": cliente_leal, "threshold": 0.01}
    ).json()
    assert forzado["churn"] == 1
    assert forzado["threshold"] == 0.01


def test_predict_categoria_invalida_devuelve_422(client, cliente_churner):
    bad = dict(cliente_churner)
    bad["contract_type"] = "semanal"  # fuera del dominio Literal
    r = client.post("/predict", json={"cliente": bad})
    assert r.status_code == 422


def test_predict_falta_campo_devuelve_422(client, cliente_churner):
    incompleto = dict(cliente_churner)
    del incompleto["tenure_months"]
    r = client.post("/predict", json={"cliente": incompleto})
    assert r.status_code == 422


def test_predict_binaria_fuera_de_dominio_devuelve_422(client, cliente_churner):
    bad = dict(cliente_churner)
    bad["has_streaming"] = 2  # solo se aceptan 0/1
    r = client.post("/predict", json={"cliente": bad})
    assert r.status_code == 422


def test_predict_campo_extra_devuelve_422(client, cliente_churner):
    """El contrato es estricto: campos no declarados se rechazan."""
    bad = dict(cliente_churner)
    bad["campo_basura"] = 999
    r = client.post("/predict", json={"cliente": bad})
    assert r.status_code == 422


def test_predict_valor_negativo_devuelve_422(client, cliente_churner):
    bad = dict(cliente_churner)
    bad["monthly_charge"] = -10  # viola ge=0
    r = client.post("/predict", json={"cliente": bad})
    assert r.status_code == 422


def test_metrics_expone_prometheus(client, cliente_churner):
    """/metrics expone métricas técnicas y de negocio para Prometheus (Final)."""
    client.post("/predict", json={"cliente": cliente_churner})
    r = client.get("/metrics")
    assert r.status_code == 200
    body = r.text
    # Métricas HTTP del instrumentator.
    assert "http_requests_total" in body
    assert "http_request_duration_seconds" in body
    # Métricas de negocio del modelo.
    assert "churn_predictions_total" in body
    assert "churn_prediction_probability" in body
