# Documento Técnico Final — Monitoreo y Observabilidad

**Proyecto:** Predicción de Customer Churn — AndesLink Servicios Digitales S.A.
**Materia:** Laboratorio de Minería de Datos · ISTEA · Prof. Diego Mosquera
**Alumno:** Tiago Prelato
**Instancia:** Examen Final (Entrega 3)

---

## 1. Resumen ejecutivo

La solución completa el ciclo MLOps local iniciado en los parciales 1 (entrenamiento) y 2 (despliegue), incorporando la **capa de observabilidad**: métricas técnicas del servicio con **Prometheus + Grafana** y monitoreo de datos/drift con **Evidently**. El sistema no solo predice churn: ahora puede **observarse** (¿está sano el servicio? ¿cómo se comporta el modelo en vivo?) y **mantenerse** (¿cuándo hay que reentrenar? ¿qué señal lo dispara?).

Todo el stack se levanta localmente con un comando (`docker compose up --build`) y quedó verificado end-to-end con tráfico real: 4 contenedores sanos, dashboard con datos vivos y reportes de drift generados e interpretados.

## 2. Arquitectura final

```
                        ┌─────────────────────── red interna de Docker Compose ───────────────────────┐
                        │                                                                              │
 Usuario ──navegador──► │  GUI · Streamlit ────POST /predict───► API · FastAPI ──► model.joblib        │
 (localhost:8501)       │     (churn-gui)                          (churn-api)     (pipeline sklearn)  │
                        │                                             │                                │
                        │                                             │ expone GET /metrics            │
                        │                                             ▼                                │
 Usuario ──navegador──► │  Grafana ◄──consulta PromQL── Prometheus ──scrape cada 10s──┘                │
 (localhost:3300)       │  (churn-grafana)              (churn-prometheus, :9090)                      │
                        └──────────────────────────────────────────────────────────────────────────────┘

 Monitoreo de datos (offline, fuera de Compose):
 data/raw (referencia) ──► scripts/drift_report.py ──► Evidently ──► reports/drift/*.html + JSON
```

| Servicio | Imagen | Puerto host | Rol |
|---|---|---|---|
| `churn-api` | build propio (`Dockerfile.api`) | 8000 | Inferencia + `/metrics` |
| `churn-gui` | build propio (`Dockerfile.gui`) | 8501 | Formulario que consume la API |
| `churn-prometheus` | `prom/prometheus:v2.53.0` | 9090 | Recolección de métricas (scrape 10s, retención 7 días) |
| `churn-grafana` | `grafana/grafana:11.1.0` | **3300** | Visualización (dashboard provisionado) |

Decisiones de esta capa:

- **Grafana en el puerto host 3300** (no 3000): en entornos de desarrollo el 3000 suele estar ocupado por dev servers (fue el caso durante las pruebas). El puerto interno sigue siendo 3000.
- **Provisioning declarativo de Grafana**: el datasource (Prometheus) y el dashboard viven como archivos en `monitoring/grafana/` y se montan al contenedor. Grafana arranca *ya configurado* — no hay pasos manuales, coherente con el requisito de despliegue reproducible.
- **Prometheus scrapea por nombre de servicio** (`api:8000`) dentro de la red de Compose, igual que la GUI: sin IPs ni rutas frágiles.
- **El monitoreo no rompe lo existente**: la API solo suma el endpoint `/metrics` y dos métricas de negocio; la GUI, los tests y el flujo de predicción quedan intactos (verificado: 18/18 tests, stack completo funcionando).

## 3. Flujo de observabilidad

### 3.1 Métricas técnicas (Prometheus + Grafana)

La API se instrumenta con `prometheus-fastapi-instrumentator`, que expone en `GET /metrics`:

- `http_requests_total{handler, method, status}` — volumen de requests por endpoint y código HTTP (con código exacto: 200, 422, 500, 503).
- `http_request_duration_seconds` (histograma) — latencia por endpoint, de donde se derivan p50 y p95.

Además se agregaron **dos métricas de negocio propias**:

- `churn_predictions_total{result, risk_band}` — cuántas predicciones se sirvieron, abiertas por decisión (0/1) y banda de riesgo (bajo/medio/alto).
- `churn_prediction_probability` (histograma) — distribución de las probabilidades predichas.

La justificación de las métricas de negocio: un servicio puede estar **técnicamente sano y estadísticamente enfermo**. Si de un día para otro el 90% de las predicciones cae en banda "alto", la API sigue devolviendo 200 OK, pero algo cambió en los datos de entrada o en el mundo — es una señal temprana de drift visible en el dashboard, sin esperar al reporte batch de Evidently.

El dashboard de Grafana ("Churn API · Monitoreo Técnico", provisionado automáticamente) tiene 10 paneles: disponibilidad (up), requests totales, tasa de error, probabilidad media, donut por banda de riesgo, requests/s por endpoint, latencia p50/p95 de `/predict`, respuestas por código HTTP, churn=1 vs churn=0 por minuto y tendencia de probabilidad media.

### 3.2 Monitoreo de datos/drift (Evidently)

`scripts/drift_report.py` compara el **dataset de referencia** (el usado para entrenar) contra un **lote de producción**. Como el proyecto es local y no hay tráfico productivo real, el lote se **simula** en dos escenarios — decisión documentada y deliberada:

1. **Baseline (control):** una muestra aleatoria del mismo dataset. Esperado: *sin drift*. Valida que la herramienta no marca falsos positivos.
2. **Simulado (drift):** la misma muestra con perturbaciones que imitan un cambio de mercado real: suba de tarifas del 25% (`monthly_charge`, `total_charges`), base de clientes más nueva (`tenure_months` × 0.6), más reclamos (`support_tickets` +1 en la mitad de los casos) y migración comercial hacia contratos mensuales (40% de los no-mensuales).

Evidently aplica por columna el test acorde a su tipo (distancia de Wasserstein normalizada para numéricas, Jensen-Shannon para categóricas) con umbral 0.1 por columna y 0.5 de share para declarar drift de dataset.

## 4. Hallazgos del monitoreo (evidencia real)

### 4.1 Métricas técnicas — corrida de prueba con tráfico sintético

Se generaron ~520 requests con `scripts/generate_traffic.py` (incluyendo un 10% de requests deliberadamente inválidos). Observado en Grafana/Prometheus:

| Señal | Valor observado | Lectura |
|---|---|---|
| Disponibilidad (`up`) | 1 (UP) sostenido | Servicio estable durante toda la corrida |
| Requests totales | 764 | Tráfico registrado correctamente end-to-end |
| Tasa de error | 9.09% | Coincide con el 10% de 422 inducidos → la métrica mide bien; en producción real este valor debería ser ≈0 |
| Latencia p50/p95 de `/predict` | ~50 ms estables (pico inicial de ~500 ms en frío) | Holgado para uso interactivo; el pico de arranque es el warm-up del proceso |
| Probabilidad media | 46.4% | Consistente con muestras aleatorias del dataset (34% churners reales, el modelo con `class_weight=balanced` corre la media hacia arriba) |
| Mix por banda | medio 43% / bajo 32% / alto 26% | Distribución razonable; es la línea de base contra la cual comparar corridas futuras |

### 4.2 Drift — resultados de los dos escenarios

| Escenario | Columnas con drift | Share | Drift de dataset (umbral 0.5) |
|---|---|---|---|
| Baseline (control) | **0 / 15** | 0.00 | No |
| Simulado | **5 / 15** | 0.33 | No (0.33 < 0.5) |

Las 5 columnas detectadas en el escenario simulado son **exactamente las perturbadas**: `monthly_charge` (score 0.91), `tenure_months` (0.71), `total_charges` (0.37), `support_tickets` (0.13) y `contract_type` (0.12). Ninguna columna no-perturbada dio falso positivo.

**Interpretación técnica (el hallazgo central):** Evidently declara "Dataset Drift NOT detected" porque el share (0.33) no llega al umbral global de 0.5 — y sin embargo el lote simulado está claramente corrido. La lección operativa es que **el umbral global es insuficiente por sí solo**: dos de las columnas drifteadas (`tenure_months` y `contract_type_mensual`) son precisamente los predictores más importantes del modelo según el feature importance del Parcial 1. Drift concentrado en features de alta importancia degrada el modelo aunque el share global sea bajo. Por eso el criterio de operación (sección 5) pondera *qué* columnas driftean, no solo *cuántas*.

## 5. Criterio de operación: señales → acciones correctivas

| Señal | Fuente | Umbral orientativo | Acción correctiva |
|---|---|---|---|
| Share de columnas con drift | Evidently | > 0.3 sostenido en 2+ lotes | Planificar retraining con datos recientes |
| Drift en features top de importancia (`tenure_months`, `contract_type`) | Evidently + feature importance | detectado (score > 0.1) | **Priorizar retraining aunque el share global sea bajo**; revisar con negocio si hubo cambio comercial (tarifas, promos) |
| Corrimiento de probabilidad media / mix de bandas | Grafana (métricas de negocio) | desvío sostenido vs. línea de base (46% ± ~10 pts) | Investigar aguas arriba: ¿cambió el perfil de clientes que consulta? ¿hay un bug en el productor de datos? |
| Tasa de error HTTP | Grafana | > 5% sostenido | Si domina 422: cambió el contrato del cliente que consume (coordinar versionado del esquema). Si 5xx: revisar logs del contenedor |
| Latencia p95 de `/predict` | Grafana | > 1 s sostenido | Revisar recursos del contenedor, concurrencia, tamaño del modelo |
| `up == 0` | Prometheus | inmediato | Reiniciar el servicio (`restart: unless-stopped` ya lo intenta solo); revisar logs |
| Métricas de performance real (cuando haya ground truth) | pipeline de evaluación futuro | AUC < 0.70 en ventana móvil | Retraining obligatorio; revisar si el problema cambió estructuralmente |

**Política de retraining propuesta:** ante señal de drift relevante, correr `dvc repro` con el dataset actualizado (el pipeline del Parcial 1 es reproducible end-to-end), comparar el candidato contra el modelo vigente en MLflow (mismo protocolo: CV 5-fold + test holdout), y si lo supera, registrar la nueva versión en el Model Registry y actualizar `MODEL_VERSION` en el despliegue. La arquitectura ya lo soporta sin cambios de código.

## 6. Evidencia

Capturas en `reports/figures/final/` (tomadas sobre el stack corriendo):

| Archivo | Qué muestra |
|---|---|
| `gui_prediccion.png` | GUI prediciendo (91% / SE VA / banda ALTO) con API OK en sidebar |
| `api_swagger.png` | Documentación interactiva de la API |
| `prometheus_targets.png` | Targets `churn-api` y `prometheus` en estado UP |
| `grafana_dashboard.png` | Dashboard completo con tráfico real |
| `evidently_drift_simulado.png` | Reporte de drift: 5/15 columnas, scores por columna |
| `evidently_drift_baseline.png` | Reporte control: 0/15 columnas |

Reportes fuente: `reports/drift/drift_report_baseline.html`, `reports/drift/drift_report_simulado.html`, `reports/drift/drift_summary.json`.

## 7. Cómo reproducir todo

```powershell
# 1. Levantar el stack completo (API + GUI + Prometheus + Grafana)
docker compose up --build

# 2. Generar tráfico para poblar el dashboard
python -m scripts.generate_traffic --n 300 --sleep 0.1

# 3. Ver
#    GUI:        http://localhost:8501
#    API docs:   http://localhost:8000/docs
#    Prometheus: http://localhost:9090  (Status → Targets)
#    Grafana:    http://localhost:3300  (admin/admin → dashboard "Churn API · Monitoreo Técnico")

# 4. Generar los reportes de drift
python -m scripts.drift_report        # salidas en reports/drift/

# 5. Tests
python -m pytest tests/ -q            # 18 passed
```

## 8. Limitaciones actuales

- **El lote de producción es simulado.** No hay tráfico real; el drift se demuestra con perturbaciones controladas. En un despliegue real, el lote actual debería construirse logueando los requests de la API (p. ej. a una tabla o archivo) y el reporte correría calendarizado.
- **No hay ground truth en producción**: la performance real del modelo (¿acertó?) solo puede medirse cuando se conoce el churn efectivo, semanas después. El monitoreo actual cubre proxies (drift de entrada, distribución de salidas).
- **El retraining es manual** (dvc repro + comparación en MLflow). Automatizarlo (componente 6 de MLOps: CI/CD) queda fuera del alcance de la materia.
- **Grafana sin alerting configurado**: los umbrales de la sección 5 están documentados pero no disparan notificaciones automáticas. Sería el paso siguiente natural.
