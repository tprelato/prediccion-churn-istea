"""Entrenamiento, comparación de modelos y serialización del mejor."""
from pathlib import Path
import json
import time

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from .config import load_params, resolve
from .data import load_raw, split_features_target, train_test_split_stratified
from .evaluate import (
    compute_metrics,
    save_confusion_matrix,
    save_roc_curve,
    write_metrics_json,
)
from .models import build_model
from .preprocessing import build_preprocessor


def run_training() -> dict:
    params = load_params()

    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment_name"])

    df = load_raw()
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
    best = {"name": None, "score": -np.inf, "pipeline": None, "metrics": None}

    for model_name in params["training"]["models_to_compare"]:
        with mlflow.start_run(run_name=model_name):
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
            metrics["train_time_sec"] = train_time

            mlflow.log_param("model_name", model_name)
            for k, v in params["training"].get(model_name, {}).items():
                mlflow.log_param(k, v)
            mlflow.log_metrics(
                {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
            )

            figures_dir = resolve("reports/figures")
            cm_path = figures_dir / f"cm_{model_name}.png"
            roc_path = figures_dir / f"roc_{model_name}.png"
            save_confusion_matrix(y_test, y_pred, cm_path, title=f"Matriz - {model_name}")
            save_roc_curve(y_test, y_proba, roc_path, title=f"ROC - {model_name}")
            mlflow.log_artifact(str(cm_path), artifact_path="figures")
            mlflow.log_artifact(str(roc_path), artifact_path="figures")

            mlflow.sklearn.log_model(pipeline, artifact_path="model")

            print(
                f"[{model_name}] cv_auc={cv_mean:.4f}±{cv_std:.4f} "
                f"test_auc={metrics['roc_auc']:.4f} f1={metrics['f1']:.4f}"
            )

            results.append({"model": model_name, **metrics})

            score = metrics["roc_auc"]
            if score > best["score"]:
                best = {
                    "name": model_name,
                    "score": score,
                    "pipeline": pipeline,
                    "metrics": metrics,
                }

    model_path = resolve(params["artifacts"]["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best["pipeline"], model_path)
    print(f"\nMejor modelo: {best['name']} (ROC-AUC={best['score']:.4f})")
    print(f"Pipeline serializado en: {model_path}")

    metrics_payload = {
        "best_model": best["name"],
        "best_metrics": best["metrics"],
        "all_results": results,
    }
    write_metrics_json(metrics_payload, resolve(params["artifacts"]["metrics_path"]))

    return metrics_payload


if __name__ == "__main__":
    run_training()
