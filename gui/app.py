"""GUI Streamlit para consumir la API de predicción de churn.

Formulario con las 15 features del contrato → POST /predict → visualización
del resultado (probabilidad, banda de riesgo y decisión según umbral).

La URL de la API se toma de la env var API_URL (la setea docker-compose);
por defecto apunta a localhost para uso fuera de Docker.
"""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="AndesLink · Predicción de Churn", page_icon="📉")

st.title("📉 Predicción de Churn — AndesLink")
st.caption("Parcial 2 · Laboratorio de Minería de Datos · ISTEA")

# --- Estado de la API (sidebar) ---
with st.sidebar:
    st.subheader("Estado del servicio")
    try:
        h = requests.get(f"{API_URL}/health", timeout=5).json()
        if h.get("model_loaded"):
            st.success(f"API OK · modelo v{h.get('model_version')}")
        else:
            st.warning("API arriba pero modelo no cargado")
    except requests.exceptions.RequestException:
        st.error(f"No se pudo contactar la API en {API_URL}")
    st.caption(f"API_URL = {API_URL}")
    threshold = st.slider(
        "Umbral de decisión", 0.0, 1.0, 0.5, 0.05,
        help="A partir de qué probabilidad se considera al cliente en riesgo.",
    )

st.markdown("Completá los datos del cliente y presioná **Predecir churn**.")

# --- Formulario ---
with st.form("cliente"):
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Comportamiento y antigüedad**")
        tenure_months = st.number_input("Meses de antigüedad", 0, 200, 5)
        monthly_charge = st.number_input("Cargo mensual ($)", 0.0, 1000.0, 70.5)
        total_charges = st.number_input("Total facturado ($)", 0.0, 100000.0, 352.5)
        support_tickets = st.number_input("Tickets de soporte", 0, 50, 4)
        late_payments = st.number_input("Pagos atrasados", 0, 50, 2)
        avg_monthly_usage_gb = st.number_input("Consumo mensual (GB)", 0.0, 5000.0, 90.0)
        num_products = st.number_input("Productos contratados", 0, 20, 1)
        customer_age = st.number_input("Edad", 0, 120, 28)
    with c2:
        st.markdown("**Plan y servicio**")
        contract_type = st.selectbox("Tipo de contrato", ["mensual", "anual", "bianual"])
        payment_method = st.selectbox(
            "Método de pago", ["transferencia", "debito", "credito", "efectivo"]
        )
        internet_service = st.selectbox(
            "Servicio de internet", ["cable", "fibra", "movil", "ninguno"]
        )
        region = st.selectbox("Región", ["centro", "norte", "sur", "oeste"])
        has_streaming = 1 if st.checkbox("Tiene streaming", value=True) else 0
        has_security_pack = 1 if st.checkbox("Tiene paquete de seguridad") else 0
        is_promo = 1 if st.checkbox("Está en promoción", value=True) else 0

    enviar = st.form_submit_button("Predecir churn", type="primary")

if enviar:
    cliente = {
        "tenure_months": int(tenure_months),
        "monthly_charge": float(monthly_charge),
        "total_charges": float(total_charges),
        "support_tickets": int(support_tickets),
        "late_payments": int(late_payments),
        "avg_monthly_usage_gb": float(avg_monthly_usage_gb),
        "num_products": int(num_products),
        "customer_age": int(customer_age),
        "contract_type": contract_type,
        "payment_method": payment_method,
        "internet_service": internet_service,
        "region": region,
        "has_streaming": has_streaming,
        "has_security_pack": has_security_pack,
        "is_promo": is_promo,
    }
    try:
        resp = requests.post(
            f"{API_URL}/predict",
            json={"cliente": cliente, "threshold": threshold},
            timeout=10,
        )
        if resp.status_code == 200:
            data = resp.json()
            prob = data["probability"]
            colores = {"alto": "🔴", "medio": "🟡", "bajo": "🟢"}
            m1, m2 = st.columns(2)
            m1.metric("Probabilidad de churn", f"{prob:.1%}")
            m2.metric(
                "Decisión (umbral {:.0%})".format(data["threshold"]),
                "SE VA" if data["churn"] == 1 else "SE QUEDA",
            )
            st.progress(prob)
            st.info(
                f"{colores.get(data['risk_band'], '')} Banda de riesgo: "
                f"**{data['risk_band'].upper()}** · modelo v{data.get('model_version')}"
            )
            if data["churn"] == 1:
                st.warning("Cliente candidato a campaña de retención.")
        elif resp.status_code == 422:
            st.error("Datos inválidos. Revisá los valores ingresados.")
            st.json(resp.json())
        else:
            st.error(f"La API respondió {resp.status_code}: {resp.text}")
    except requests.exceptions.RequestException as exc:
        st.error(f"No se pudo conectar con la API ({API_URL}): {exc}")
