"""Cálculo de métricas y artefactos visuales."""
from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_metrics(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def save_confusion_matrix(y_true, y_pred, out_path: Path, title: str = "Matriz de confusión") -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=["No churn", "Churn"])
    ax.set_yticks([0, 1], labels=["No churn", "Churn"])
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Real")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def save_roc_curve(y_true, y_proba, out_path: Path, title: str = "Curva ROC") -> None:
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
    ax.set_xlabel("Tasa de falsos positivos")
    ax.set_ylabel("Tasa de verdaderos positivos")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def write_metrics_json(metrics: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def save_feature_importance(pipeline, out_path: Path, top_k: int = 15) -> list[dict]:
    """Extrae importancia de features del Pipeline ganador.

    Soporta dos casos:
    - Modelos lineales (LogisticRegression): usa los coeficientes.
    - Modelos basados en árboles (RandomForest, GradientBoosting): usa feature_importances_.

    Devuelve la lista ordenada de (feature, importance) para loggear como artefacto
    y dibuja un bar plot horizontal con los top_k.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    feature_names = preprocessor.get_feature_names_out()

    if hasattr(model, "coef_"):
        importances = model.coef_[0]
        kind = "coefficient"
    elif hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        kind = "importance"
    else:
        return []

    pairs = sorted(
        zip(feature_names, importances),
        key=lambda p: abs(p[1]),
        reverse=True,
    )
    top = pairs[:top_k]

    names = [p[0] for p in top][::-1]
    values = [p[1] for p in top][::-1]
    colors = ["#2a9d8f" if v >= 0 else "#e76f51" for v in values]

    fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(top))))
    ax.barh(names, values, color=colors)
    ax.axvline(0, color="black", linewidth=0.6)
    ax.set_xlabel(kind.capitalize())
    ax.set_title(f"Top {len(top)} features by |{kind}|")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)

    return [{"feature": n, kind: float(v)} for n, v in pairs]
