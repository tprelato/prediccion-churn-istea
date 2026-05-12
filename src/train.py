"""Entrenamiento, comparación de modelos y serialización del mejor."""
from pathlib import Path
import json
import time

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
from mlflow.models.signature import infer_signature
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from .config import load_params, resolve
from .data import (
    basic_quality_report,
    load_raw,
    split_features_target,
    train_test_split_stratified,
)
from .evaluate import (
    compute_metrics,
    save_confusion_matrix,
    save_feature_importance,
    save_roc_curve,
    write_metrics_json,
)
from .models import build_model
from .preprocessing import build_preprocessor


REGISTRY_MODEL_NAME = "churn_predictor"


def run_training() -> dict:
    params = load_params()

    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment_name"])

    df = load_raw()
    quality = basic_quality_report(df)
    print(
        f"Dataset: {quality['n_rows']} filas × {quality['n_cols']} columnas · "
        f"duplicados={quality['duplicates']} · target_balance={quality['target_balance']}"
    )

    X, y = split_features_target(df, target=params["data"]["target"])
    X_train, X_test, y_train, y_test = train_test_split_stratified(
        X, y, params["data"]["test_size"], params["data"]["random_state"]
    )

    preprocessor = build_preprocessor(
        params["preprocessing"]["numeric_features"],
        params["preprocessing"]["categorical_features"],
        params["preprocessing"]["binary_features"],
    )

    results = []
    best = {"name": None, "cv_score": -np.inf, "pipeline": None,
            "metrics": None, "run_id": None}

    for model_name in params["training"]["models_to_compare"]:
        with mlflow.start_run(run_name=model_name) as run:
            # Tags y contexto del dataset (cumple lo aprendido en clase:
            # trazabilidad de qué datos alimentaron qué experimento).
            mlflow.set_tag("model_family", model_name)
            mlflow.set_tag("dataset_rows", quality["n_rows"])
            mlflow.set_tag("dataset_duplicates", quality["duplicates"])
            mlflow.set_tag(
                "target_balance",
                json.dumps(quality["target_balance"]),
            )

            model = build_model(model_name, params)
            pipeline = Pipeline(
                steps=[("preprocessor", preprocessor), ("model", model)]
            )

            t0 = time.time()
            cv_scores = cross_val_score(
                pipeline,
                X_train,
                y_train,
                cv=params["training"]["cv_folds"],
                scoring=params["training"]["scoring"],
                n_jobs=-1,
            )
            cv_mean = float(cv_scores.mean())
            cv_std = float(cv_scores.std())

            pipeline.fit(X_train, y_train)
            train_time = time.time() - t0

            y_pred = pipeline.predict(X_test)
            y_proba = pipeline.predict_proba(X_test)[:, 1]
            metrics = compute_metrics(y_test, y_pred, y_proba)
            metrics["cv_roc_auc_mean"] = cv_mean
            metrics["cv_roc_auc_std"] = cv_std

            mlflow.log_param("model_name", model_name)
            for k, v in params["training"].get(model_name, {}).items():
                mlflow.log_param(k, v)
            mlflow.log_metrics(
                {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
            )
            mlflow.set_tag("train_time_sec", f"{train_time:.2f}")

            figures_dir = resolve("reports/figures")
            cm_path = figures_dir / f"cm_{model_name}.png"
            roc_path = figures_dir / f"roc_{model_name}.png"
            save_confusion_matrix(y_test, y_pred, cm_path, title=f"Matriz - {model_name}")
            save_roc_curve(y_test, y_proba, roc_path, title=f"ROC - {model_name}")
            mlflow.log_artifact(str(cm_path), artifact_path="figures")
            mlflow.log_artifact(str(roc_path), artifact_path="figures")

            # Signature + input_example para que la API del Parcial 2 valide
            # tipos automáticamente.
            signature = infer_signature(X_train, pipeline.predict(X_train.head(5)))
            mlflow.sklearn.log_model(
                pipeline,
                artifact_path="model",
                signature=signature,
                input_example=X_train.head(2),
            )

            print(
                f"[{model_name}] cv_auc={cv_mean:.4f}±{cv_std:.4f} "
                f"test_auc={metrics['roc_auc']:.4f} f1={metrics['f1']:.4f}"
            )

            results.append({"model": model_name, **metrics})

            # Selección por CV (no por test) → metodológicamente correcto.
            if cv_mean > best["cv_score"]:
                best = {
                    "name": model_name,
                    "cv_score": cv_mean,
                    "pipeline": pipeline,
                    "metrics": metrics,
                    "run_id": run.info.run_id,
                }

    # Registro del ganador en MLflow Model Registry (componente 3 de MLOps).
    model_uri = f"runs:/{best['run_id']}/model"
    try:
        registered = mlflow.register_model(model_uri, REGISTRY_MODEL_NAME)
        print(
            f"Modelo registrado: {REGISTRY_MODEL_NAME} v{registered.version} "
            f"(run_id={best['run_id']})"
        )
    except Exception as exc:
        # Registry necesita backend con DB; con file store funciona en local pero
        # puede fallar si MLflow está reconfigurado. No bloquea el entrenamiento.
        print(f"Aviso: no se pudo registrar en Model Registry ({exc}).")

    # Feature importance del ganador.
    fi_path = resolve("reports/figures/feature_importance.png")
    fi_table = save_feature_importance(best["pipeline"], fi_path)
    if fi_table:
        fi_json_path = resolve("reports/feature_importance.json")
        fi_json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(fi_json_path, "w", encoding="utf-8") as f:
            json.dump(fi_table, f, indent=2)
        # Loggear como artefacto del run ganador.
        with mlflow.start_run(run_id=best["run_id"]):
            mlflow.log_artifact(str(fi_path), artifact_path="figures")
            mlflow.log_artifact(str(fi_json_path), artifact_path="figures")

    # Serializar el pipeline ganador para inferencia local sin MLflow.
    model_path = resolve(params["artifacts"]["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best["pipeline"], model_path)

    print(
        f"\nMejor modelo: {best['name']} "
        f"(CV ROC-AUC={best['cv_score']:.4f}, "
        f"test ROC-AUC={best['metrics']['roc_auc']:.4f})"
    )
    print(f"Pipeline serializado en: {model_path}")

    metrics_payload = {
        "best_model": best["name"],
        "selection_criterion": "cv_roc_auc_mean",
        "best_metrics": best["metrics"],
        "all_results": results,
        "dataset_quality": quality,
    }
    write_metrics_json(metrics_payload, resolve(params["artifacts"]["metrics_path"]))

    return metrics_payload


if __name__ == "__main__":
    run_training()
