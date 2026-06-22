# AndesLink · Predicción de Customer Churn — Parcial 1 (Entrenamiento)

Proyecto académico del Laboratorio de Minería de Datos (ISTEA). Implementa el ciclo de **entrenamiento de un modelo de clasificación binaria** para predecir el abandono voluntario de clientes de AndesLink Servicios Digitales S.A., con prácticas de MLOps locales (entornos reproducibles, tracking de experimentos con MLflow, versionado de pipeline con DVC, artefacto serializado listo para servir).

> El **Primer Parcial** (entrenamiento) y el **Segundo Parcial** (despliegue: API + GUI + Docker) ya están implementados. El monitoreo (Final) se construirá sobre estos artefactos.

> **Parcial 2 — atajo:** `docker compose up --build` y abrir la GUI en http://localhost:8501 y la API en http://localhost:8000/docs. Detalle en la [sección 10](#10-parcial-2--despliegue-api--gui--docker).

---

## 1. Estructura del proyecto

```
proyecto_churn/
├── data/
│   ├── raw/                  # churn_sintetico.csv (entrada)
│   └── processed/            # (reservado para outputs de pipeline)
├── models/                   # model.joblib (artefacto final serializado)
├── notebooks/
│   └── 01_eda.ipynb          # Análisis exploratorio
├── src/                      # Código fuente reutilizable
│   ├── config.py             #   Carga de params.yaml
│   ├── data.py               #   Lectura y split
│   ├── preprocessing.py      #   ColumnTransformer (numéricas/categóricas/binarias)
│   ├── models.py             #   Factory de modelos
│   ├── evaluate.py           #   Métricas y figuras
│   └── train.py              #   Orquestación: CV + fit + MLflow + serialización
├── scripts/
│   ├── train.py              # Entry point: entrenamiento
│   └── predict_demo.py       # Entry point: carga el modelo y predice (criterio 8.3)
├── reports/
│   ├── figures/              # PNGs (EDA, confusion matrix, ROC)
│   ├── metrics.json          # Métricas del mejor modelo + comparativa
│   └── informe_tecnico.md    # Informe técnico del parcial
├── tests/                    # Reservado para Parcial 2 (pytest)
├── dvc.yaml                  # Pipeline DVC reproducible
├── params.yaml               # Hiperparámetros y configuración
├── environment.yml           # Entorno conda reproducible
├── .gitignore
├── .dvcignore
└── README.md
```

## 2. Requisitos

- Windows 10/11 (o Linux/macOS), Anaconda o Miniconda.
- Visual Studio Code (recomendado).
- Espacio en disco: ~500 MB para el entorno conda.

## 3. Instalación

```powershell
# 1. Crear y activar el entorno
conda env create -f environment.yml
conda activate churn-mlops

# 2. (Opcional) Verificar que el dataset está en su lugar
ls data/raw/churn_sintetico.csv
```

Si ya tenías el entorno y querés actualizarlo:

```powershell
conda env update -f environment.yml --prune
```

## 4. Ejecución

### 4.a Entrenamiento completo (camino principal)

```powershell
python -m scripts.train
```

Esto:

1. Carga `data/raw/churn_sintetico.csv`.
2. Hace split train/test estratificado (80/20, seed 42).
3. Construye el pipeline `ColumnTransformer + modelo`.
4. Entrena **tres modelos** comparándolos por ROC-AUC en CV 5-fold: `LogisticRegression`, `RandomForestClassifier`, `GradientBoostingClassifier`.
5. Loggea **parámetros, métricas, figuras y el pipeline completo** en MLflow (carpeta `mlruns/`).
6. Selecciona el mejor por ROC-AUC en test y lo serializa en `models/model.joblib`.
7. Guarda métricas en `reports/metrics.json` y figuras en `reports/figures/`.

### 4.b Reproducción vía DVC

```powershell
dvc init --no-scm                   # inicializar (una sola vez; --no-scm si no usás Git)
dvc repro                           # ejecuta la etapa 'train' si cambiaron deps/params
dvc metrics show                    # tabla de métricas finales
dvc params diff                     # cambios de hiperparámetros desde la última corrida
```

### 4.c Verificar que el modelo serializado funciona (criterio de aceptación 8.3)

```powershell
python scripts/predict_demo.py
```

Carga `models/model.joblib` desde un proceso independiente y predice sobre dos clientes de ejemplo.

### 4.d Explorar experimentos en MLflow UI

```powershell
mlflow ui --backend-store-uri file:./mlruns
# abrir http://127.0.0.1:5000
```

### 4.e Notebook de EDA

```powershell
jupyter lab notebooks/01_eda.ipynb
```

## 5. Configuración

Todos los hiperparámetros y rutas viven en `params.yaml`. Cambios en ese archivo son detectados automáticamente por DVC en la próxima `dvc repro`. **No hay rutas absolutas en el código** — todo se resuelve relativo al root del proyecto vía `src/config.py`.

## 6. Decisiones técnicas clave

- **Métrica principal: ROC-AUC.** En churn el costo de un falso negativo (cliente que se va sin retención) supera el de un falso positivo (campaña sobre alguien que no se iba). ROC-AUC es robusto a desbalance leve y permite elegir el umbral de decisión a posteriori según el costo de campaña.
- **Validación cruzada estratificada 5-fold como criterio de selección.** El test holdout se reporta una sola vez al final como estimación honesta de performance fuera de muestra (no se usa para elegir el modelo).
- `**class_weight='balanced'`** en logística y random forest para mitigar el desbalance del target.
- **Pipeline integrado (`ColumnTransformer + modelo`)** serializado como una sola unidad → cualquier preprocesamiento queda atado al modelo, evitando skew train/serve cuando la API consuma el artefacto en el Parcial 2.
- **MLflow + DVC** complementarios: MLflow trackea experimentos individuales y compara métricas/parámetros; DVC versiona el pipeline reproducible end-to-end (datos → modelo → métricas).
- **MLflow Model Registry** activo: el ganador se registra como `churn_predictor v1` (componente 3 de MLOps del temario).
- **Signature e input_example** registrados con cada modelo → la API del Parcial 2 obtiene validación de tipos automáticamente.
- **Feature importance** del ganador exportado a `reports/figures/feature_importance.png` y `reports/feature_importance.json` para uso del equipo de marketing.

## 7. Resultados obtenidos

Tras ejecutar `python -m scripts.train` con `random_state=42`:

```
Dataset: 5000 filas × 16 columnas · duplicados=0 · target_balance={0: 0.66, 1: 0.34}
[logistic_regression]  cv_auc=0.7660±0.0114  test_auc=0.7580  f1=0.6036  recall=0.732
[random_forest]        cv_auc=0.7465±0.0106  test_auc=0.7380  f1=0.5832  recall=0.644
[gradient_boosting]    cv_auc=0.7456±0.0087  test_auc=0.7445  f1=0.5316  recall=0.482
Modelo registrado: churn_predictor v1 (run_id=...)

Mejor modelo: logistic_regression (CV ROC-AUC=0.7660, test ROC-AUC=0.7580)
Pipeline serializado en: models/model.joblib
```

El detalle por modelo vive en `reports/metrics.json`; la interpretación y por qué la logística ganó están en `reports/informe_tecnico.md` (sección 5.5).

## 8. Próximos pasos (fuera del Parcial 2)

- **Final:** instrumentar métricas técnicas con Prometheus/Grafana y drift con Evidently.

## 9. Equipo y créditos

Alumno: Tiago Prelato  
Materia: Laboratorio de Minería de Datos · ISTEA · Prof. Diego Mosquera.

---

## 10. Parcial 2 — Despliegue (API + GUI + Docker)

Convierte el modelo serializado en un servicio: **API FastAPI** + **GUI Streamlit**,
empaquetados con **Docker Compose**. Diagrama y decisiones técnicas en
[`reports/arquitectura_parcial2.md`](reports/arquitectura_parcial2.md).

### 10.a Estructura agregada

```
api/
├── schemas.py        # Contrato Pydantic (15 features, Literals, validación)
├── model_loader.py   # Carga model.joblib una vez + inferencia
└── main.py           # FastAPI: GET /health, POST /predict
gui/
└── app.py            # Streamlit: formulario → API → resultado
tests/
├── conftest.py       # Fixtures (TestClient + clientes de ejemplo)
├── test_api.py       # Pruebas de endpoints y validación
└── test_schemas.py   # Pruebas de contratos Pydantic
Dockerfile.api · Dockerfile.gui · docker-compose.yml
requirements-api.txt · requirements-gui.txt
```

### 10.b Levantar todo con Docker (camino recomendado)

```powershell
docker compose up --build        # construye y levanta API + GUI
```

- **GUI:** http://localhost:8501
- **API (Swagger):** http://localhost:8000/docs
- **Health:** http://localhost:8000/health

Para detener: `docker compose down`.

### 10.c Levantar sin Docker (desarrollo local)

```powershell
# Terminal 1 — API
uvicorn api.main:app --reload --port 8000

# Terminal 2 — GUI (apunta a la API local por defecto)
streamlit run gui/app.py
```

### 10.d Probar la API con curl / Postman

```powershell
curl -X POST http://localhost:8000/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"cliente\":{\"tenure_months\":5,\"monthly_charge\":70.5,\"total_charges\":352.5,\"support_tickets\":4,\"late_payments\":2,\"avg_monthly_usage_gb\":90.0,\"num_products\":1,\"customer_age\":28,\"contract_type\":\"mensual\",\"payment_method\":\"efectivo\",\"internet_service\":\"fibra\",\"region\":\"centro\",\"has_streaming\":1,\"has_security_pack\":0,\"is_promo\":1}}"
# → {"churn":1,"probability":0.8993,"threshold":0.5,"risk_band":"alto","model_version":"1"}
```

### 10.e Ejecutar las pruebas

```powershell
python -m pytest tests/ -q        # 16 passed
```