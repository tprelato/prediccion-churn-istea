# Informe técnico — Primer Parcial

**Materia:** Laboratorio de Minería de Datos (ISTEA)
**Proyecto:** MLOps local para predicción de Customer Churn — AndesLink Servicios Digitales S.A.
**Etapa:** Entrenamiento

---

## 0. Marco metodológico

El proyecto sigue el ciclo **CRISP-DM** (Cross-Industry Standard Process for Data Mining) trabajado en la primera clase de la materia. Este parcial cubre las primeras cinco fases; el despliegue queda para el Parcial 2 y el monitoreo para el examen final.

| Fase CRISP-DM | En este parcial corresponde a… | Sección del informe |
| --- | --- | --- |
| Business Understanding | Definición del problema de churn y objetivo analítico | §1 |
| Data Understanding | Descripción del dataset, EDA, calidad de datos | §2-§3 |
| Data Preparation | Limpieza, encoding, escalado, split estratificado | §4 |
| Modeling | Comparación de tres modelos supervisados | §5.1-§5.3 |
| Evaluation | Métricas, interpretación y selección del modelo | §5.4-§5.5 |
| Deployment | (Parcial 2 — API + GUI + Docker) | — |

Además, el proyecto se ubica en los **seis componentes de MLOps** que se vieron en clase. Este parcial trabaja explícitamente los primeros tres:

| Componente MLOps (clase) | Herramienta usada en este parcial |
| --- | --- |
| 1. Ingesta y preparación de datos | `pandas`, `ColumnTransformer`, **DVC** para versionar el dataset y el pipeline |
| 2. Entrenamiento y experimentación | `scikit-learn` (CV estratificada) + **MLflow** (tracking de runs) |
| 3. Versionamiento y registro de modelos | **MLflow** (artefactos del pipeline) + Git (código) + DVC (datos/outputs) |
| 4. Despliegue y serving | *(Parcial 2 — FastAPI + Docker)* |
| 5. Monitoreo y mantenimiento | *(Final — Prometheus, Grafana, Evidently)* |
| 6. CI/CD y orquestación | *(Fuera del alcance del proyecto académico)* |

El esquema de **comparación de modelos → tuning → finalize → save** que aplicamos en `src/train.py` está inspirado en el flujo de **PyCaret** visto en clase (notebook `autoML_pycaret.ipynb`), pero implementado a mano con scikit-learn — lo que la consigna pide y lo que permite mostrar comprensión del flujo en lugar de delegarlo a un AutoML caja-negra.

> **Nota terminológica (también de la clase).** *Despliegue* ≠ *Producción*. Este parcial deja el modelo **listo para desplegar** (serializado, reproducible, trazable); el Parcial 2 lo lleva a despliegue (API + contenedor); el examen final lo lleva a **producción MLOps** completa (con monitoreo, drift y observabilidad).

---

## 1. Problema de negocio y variable objetivo

AndesLink comercializa planes de suscripción mensual a servicios digitales. La empresa observa una tasa creciente de **cancelación voluntaria** que erosiona ingresos recurrentes y eleva el costo unitario de adquisición. El área comercial requiere identificar a los clientes con mayor riesgo de abandono **antes** de que se den de baja, para focalizar campañas de retención (descuentos, contacto proactivo, upgrade de plan).

**Objetivo analítico.** Clasificación binaria supervisada: dada una fila de cliente, estimar la probabilidad de que `churn = 1` (abandono) frente a `churn = 0` (permanencia).

**Variable target.** `churn` ∈ {0, 1}, ya presente en el dataset.

**Cómo se usará el modelo.** En producción (Parcial 2) el modelo se expondrá como API; un sistema de campaña tomará la probabilidad y aplicará un umbral configurable según presupuesto de retención. Por eso interesa una métrica **basada en probabilidades** (ROC-AUC) y un seguimiento explícito de **recall** sobre la clase positiva.

## 2. Dataset

- **Archivo:** `data/raw/churn_sintetico.csv` (provisto por la cátedra).
- **Procedencia:** sintético, construido como caso académico equivalente a IBM Telco Customer Churn.
- **Tamaño:** 5000 filas × 16 columnas (15 features + target).
- **Sin faltantes ni duplicados** detectados.

### Columnas

| Columna | Tipo | Descripción |
| --- | --- | --- |
| `tenure_months` | numérico | Antigüedad del cliente en meses |
| `monthly_charge` | numérico | Cargo mensual ($) |
| `total_charges` | numérico | Facturación acumulada ($) |
| `support_tickets` | numérico | Tickets de soporte abiertos |
| `late_payments` | numérico | Pagos tardíos registrados |
| `avg_monthly_usage_gb` | numérico | Consumo promedio mensual (GB) |
| `contract_type` | categórico | mensual / anual / bianual |
| `payment_method` | categórico | transferencia / debito / credito / efectivo |
| `internet_service` | categórico | cable / fibra / movil / ninguno |
| `region` | categórico | centro / norte / sur / oeste |
| `has_streaming` | binario | 1 si tiene streaming contratado |
| `has_security_pack` | binario | 1 si tiene paquete de seguridad |
| `num_products` | numérico | Cantidad de productos contratados |
| `customer_age` | numérico | Edad del cliente |
| `is_promo` | binario | 1 si está en promoción |
| `churn` | binario (target) | 1 = abandona, 0 = permanece |

### Limitaciones del dataset

1. **Sintético** → los patrones reflejan correlaciones programadas por quien generó el dataset; un modelo que aprende muy bien acá no garantiza performance equivalente sobre datos reales de churn.
2. **Sin variables temporales** (no hay fecha de alta, ni cohorte) → no podemos analizar deriva temporal hasta que en producción acumulemos histórico.
3. **`total_charges` ≈ `tenure_months × monthly_charge`** → colinealidad explícita; abordada con regularización (logística) y modelos basados en árboles, que la toleran.

## 3. Análisis exploratorio (resumen)

El detalle visual está en `notebooks/01_eda.ipynb` y las figuras exportadas en `reports/figures/eda_*.png`. Resumen de hallazgos relevantes:

- **Balance del target:** moderado (no es necesario SMOTE; alcanza con `class_weight='balanced'` y elegir la métrica adecuada).
- **`tenure_months` y `total_charges`** son las numéricas con mayor poder discriminativo: clientes con menos de ~12 meses concentran la mayor proporción de churn.
- **`support_tickets` y `late_payments`** muestran el patrón monotónico esperado: más tickets / más atrasos → más probabilidad de baja.
- **`contract_type`** es la categórica más informativa. Los contratos `mensual` tienen una tasa de churn sensiblemente superior a `anual` y `bianual`.
- **`payment_method = efectivo`** se asocia a perfiles de mayor rotación; las categóricas restantes (region, internet_service) muestran señal más débil pero consistente.
- **`customer_age`, `num_products`, `is_promo`** aportan información marginal — se las deja en el modelo (los árboles las usarán solo si suman).

## 4. Preparación de datos y feature engineering

Pipeline implementado en `src/preprocessing.py` como **único `ColumnTransformer`** que viaja serializado junto al modelo:

| Tipo de columna | Imputación | Encoding/Escala |
| --- | --- | --- |
| Numéricas | `SimpleImputer(strategy='median')` | `StandardScaler()` |
| Categóricas | `SimpleImputer(strategy='most_frequent')` | `OneHotEncoder(handle_unknown='ignore')` |
| Binarias (0/1) | `SimpleImputer(strategy='most_frequent')` | passthrough |

**Decisiones y justificaciones:**

- **Imputación incluida aunque el dataset no tenga faltantes:** la API del Parcial 2 va a recibir clientes nuevos por HTTP y no podemos garantizar que vengan completos. El pipeline tiene que tolerarlos.
- **`OneHotEncoder` con `handle_unknown='ignore'`:** evita romper inferencia si la API recibe una categoría no vista durante entrenamiento (p. ej. una región nueva).
- **No se aplica feature engineering manual agresivo:** el dataset es sintético y crear interacciones inventadas tiende a sobreajustar. Los modelos no lineales (RF, GBM) capturan interacciones por sí solos.
- **Separación train/test (80/20) estratificada por `churn`** con `random_state=42` para reproducibilidad. Cualquier decisión (CV, ajuste de hiperparámetros) se toma **solo sobre train**; test se usa exclusivamente para reporte final.

## 5. Modelado y evaluación

### 5.1 Modelos comparados

| Modelo | Por qué |
| --- | --- |
| **Logistic Regression** | Baseline lineal, interpretable, rápido. Permite saber cuánto aporta la no-linealidad. |
| **Random Forest** | Maneja interacciones y outliers sin tuning fino; baseline fuerte de árboles. |
| **Gradient Boosting** | Suele ser el mejor on-the-shelf para datos tabulares de tamaño medio. |

Hiperparámetros base en `params.yaml`. No se hace búsqueda exhaustiva en el Parcial 1 (se prioriza pipeline reproducible); el tuning queda como mejora abierta.

### 5.2 Métrica principal y secundarias

- **Principal:** **ROC-AUC**. Es independiente del umbral, robusta a desbalance leve y refleja la calidad del *ranking* probabilístico — que es lo que la futura campaña de retención necesita para priorizar.
- **Secundarias:** **F1** y **recall** sobre la clase positiva (queremos no perder clientes que se iban a ir), más precision para acotar el desperdicio de campaña.
- **Auditoría visual:** matriz de confusión y curva ROC por modelo, guardadas en `reports/figures/`.

### 5.3 Procedimiento

1. `cross_val_score` con `StratifiedKFold(n_splits=5)` y `scoring='roc_auc'` sobre **train**.
2. Refit con todo train.
3. Evaluación final sobre test holdout.
4. **Cada modelo es un MLflow run** dentro del experimento `churn-andeslink`: parámetros, métricas, figuras y el pipeline `.joblib` quedan logueados.
5. Selección del mejor por **ROC-AUC en test** y serialización a `models/model.joblib`.

### 5.3.1 Evidencia de MLflow

Captura del experimento `churn-andeslink` con los 3 modelos comparados como runs independientes:

![Experimento churn-andeslink en MLflow UI](figures/mlflow_ui_runs.png)

Detalle del run ganador (`logistic_regression`), con parámetros, métricas y el modelo `sklearn` registrado como artefacto:

![Detalle del run logistic_regression](figures/mlflow_run_detail.png)

### 5.4 Resultados

Valores efectivos obtenidos con `random_state=42` (también disponibles en `reports/metrics.json`):

| Modelo | ROC-AUC CV | ROC-AUC test | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| **Logistic Regression** | **0.766 ± 0.011** | **0.758** | 0.673 | 0.513 | **0.732** | **0.604** |
| Random Forest | 0.746 ± 0.011 | 0.738 | 0.687 | 0.533 | 0.644 | 0.583 |
| Gradient Boosting | 0.746 ± 0.009 | 0.744 | **0.711** | **0.592** | 0.482 | 0.532 |

→ **Modelo seleccionado: Logistic Regression** por el criterio definido (ROC-AUC en validación cruzada). La logística también gana en CV (0.766) y en recall (0.732), criterio que privilegiamos por el costo asimétrico del problema.

> **Nota metodológica.** La selección se hace por **CV mean** (no por test) para no usar el holdout en la selección. El valor de test del ganador se reporta una sola vez al final como estimación de performance fuera de muestra.

Curva ROC y matriz de confusión del modelo ganador:

![ROC Logistic Regression](figures/roc_logistic_regression.png)

![Matriz de confusión Logistic Regression](figures/cm_logistic_regression.png)

### 5.6 Interpretabilidad: ¿qué pesa más en la decisión?

Los coeficientes del modelo ganador (en el espacio escalado/one-hot) **confirman cuantitativamente las hipótesis del EDA**:

![Feature importance del modelo ganador](figures/feature_importance.png)

| Top features | Coeficiente | Lectura de negocio |
| --- | ---: | --- |
| `contract_type_mensual` | +1.10 | El predictor más fuerte de churn. Los contratos mes-a-mes concentran fuga. |
| `contract_type_bianual` | −1.00 | Protección casi simétrica: el compromiso a 2 años retiene. |
| `internet_service_movil` | +0.67 | El servicio móvil eleva el riesgo de baja. |
| `internet_service_fibra` | −0.55 | La fibra fideliza (mayor sticky-ness técnica). |
| `tenure_months` | −0.36 | Más antigüedad → menos churn (lifecycle clásico). |
| `support_tickets` | +0.26 | Cada ticket adicional aumenta el riesgo. |
| `payment_method_efectivo` | +0.23 | El cliente que paga en efectivo rota más. |
| `late_payments` | +0.20 | Atrasos como señal temprana de fuga. |

**Implicancia para la campaña de retención:** los segmentos a priorizar son **clientes mes-a-mes + pocos meses + 1 ticket reciente + paga en efectivo** — perfectamente accionable desde marketing sin esperar al Parcial 2.

El listado completo con coeficientes está en `reports/feature_importance.json`.

### 5.5 Interpretación

- **La logística gana en AUC y recall** sobre los modelos no-lineales. Para este dataset sintético, la señal parece ser mayormente lineal una vez aplicado el one-hot a las categóricas y el escalado a las numéricas; los árboles no encuentran interacciones que justifiquen su mayor capacidad.
- **Gradient Boosting tiene la mejor accuracy y precision** pero el peor recall (0.482). Eso significa que es más conservador prediciendo churn — predice menos positivos, falla más en detectar a los clientes que efectivamente se irían. Como el costo de un falso negativo (cliente perdido) es superior al de un falso positivo (campaña sobre alguien que no se iba), **la logística es preferible aun con menor accuracy**: convierte ese exceso de capacidad en *recall*, que es lo que la campaña de retención necesita.
- **Random Forest queda en el medio** y no se justifica frente a la logística (peor en todo excepto precision marginal).
- **CV vs. test:** las diferencias son pequeñas (~1 punto) en los tres modelos → no hay overfitting evidente.
- **`class_weight='balanced'`** está jugando a favor de la logística: combinado con la regularización L2, mejora la separación de la frontera lineal en presencia del leve desbalance del target.
- **Implicancia para producción:** el modelo seleccionado expone probabilidades bien rankeadas (AUC ≈ 0.76); el equipo de marketing puede recorrer el ranking de mayor a menor y cortar según presupuesto. Si en el Parcial 2 se decide priorizar precision (campañas más caras), bastará con elevar el umbral por encima de 0.5 — el modelo no necesita reentrenarse.

## 6. Reproducibilidad y trazabilidad

| Herramienta | Cómo se usa en este parcial |
| --- | --- |
| **conda** | `environment.yml` versionado con versiones fijas de Python y librerías. |
| **Git** | Repositorio con `.gitignore` que excluye `mlruns/`, `models/*.joblib` y datasets crudos. |
| **DVC** | `dvc.yaml` define una etapa `train` con dependencias (código + dataset + params), salidas (`models/model.joblib`), métricas (`reports/metrics.json`) y plots. `dvc repro` regenera la salida si y solo si cambió algo upstream. |
| **MLflow** | Tracking local en `mlruns/`. Cada modelo comparado es un run con parámetros, métricas, figuras y el pipeline serializado loggeado. `mlflow ui` permite comparar experimentos. |
| **params.yaml** | Única fuente de verdad para hiperparámetros y rutas — modificable sin tocar código. |

### 6.1 De los cuatro verbos de MLflow vistos en clase, este parcial cubre dos

En la teoría se presentó MLflow como una herramienta para **Experimentar / Versionar / Desplegar / Monitorear**. En este parcial usamos los dos primeros:

- **Experimentar** ✓ — comparar los tres modelos como runs separados dentro del experimento `churn-andeslink`, con sus parámetros, métricas y figuras logueados.
- **Versionar** ✓ — cada run guarda el pipeline completo como artefacto (`mlflow.sklearn.log_model`) **con `signature` e `input_example`** para validación de tipos al servir. El ganador se registra adicionalmente en **MLflow Model Registry** como `churn_predictor` (componente 3 de MLOps explícitamente).
- **Desplegar** → Parcial 2 (FastAPI cargará el `.joblib` o invocará el modelo desde el tracking de MLflow).
- **Monitorear** → Examen final (Prometheus + Grafana + Evidently).

### 6.2 Beneficios concretos de la combinación DVC + MLflow en este parcial

Siguiendo los cuatro beneficios de MLflow que vimos en la clase:

- **Reproducibilidad:** `dvc repro` + `environment.yml` permiten regenerar el modelo exactamente con los mismos datos, código y parámetros.
- **Eficiencia:** una sola línea (`python -m scripts.train`) entrena los tres modelos y deja todo logueado; no se manipulan notebooks a mano.
- **Colaboración:** otro alumno del equipo puede levantar el entorno y ver los experimentos en MLflow UI sin pedir capturas.
- **Reducción de riesgos:** si cambia algo (`params.yaml`, dataset, código), DVC detecta el cambio y obliga a reentrenar — evita el clásico "el modelo en disco no coincide con el código actual".

## 7. Artefactos entregados

- `models/model.joblib` — pipeline completo (preprocesamiento + modelo) listo para inferencia.
- `reports/metrics.json` — métricas del mejor modelo y de la comparativa.
- `reports/figures/` — figuras de EDA, matrices de confusión y curvas ROC.
- `notebooks/01_eda.ipynb` — evidencia del análisis exploratorio.
- `mlruns/` — historial de experimentos MLflow (no versionado en Git).
- Código fuente modular bajo `src/` y entry points bajo `scripts/`.

## 8. Conclusiones

1. El flujo cumple el alcance del Primer Parcial: dataset comprendido → preparado → tres modelos entrenados → seleccionado → serializado, todo **reproducible desde un único comando**.
2. La métrica principal (ROC-AUC) y las secundarias (F1, recall) están elegidas según el costo asimétrico del problema, no por costumbre.
3. El pipeline `ColumnTransformer + modelo` se serializa como **una sola unidad**, eliminando el riesgo de train/serve skew cuando la API lo consuma en el Parcial 2.
4. La trazabilidad cubre las tres dimensiones esperadas: código (Git + estructura), datos/pipeline (DVC) y experimentos (MLflow).

## 9. Limitaciones y trabajo futuro

- **Sin búsqueda de hiperparámetros**. Una iteración con `GridSearchCV` o `RandomizedSearchCV` sobre Gradient Boosting probablemente arañe 1-2 puntos extra de AUC.
- **Dataset sintético**: cuando exista un dataset real de AndesLink, hay que reevaluar el modelo desde cero — esta versión es una prueba metodológica.
- **Umbral de decisión** fijo en 0.5 para reportar precision/recall/F1. En producción debería elegirse por **curva precision-recall** según el costo de campaña.
- **Estabilidad por seed**: la evaluación se hizo con un único `random_state=42`. Una corrida con 5 seeds y reporte de media±desvío daría más solidez.
- **Sin pruebas pytest aún** — se incorporarán en el Parcial 2 junto a la API.
- **Calibración de probabilidades**: la logística suele estar bien calibrada; si en el futuro gana un modelo basado en árboles, conviene aplicar `CalibratedClassifierCV` antes de usar la probabilidad como entrada de decisiones de negocio.
