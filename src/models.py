"""Factory de modelos candidatos."""
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def build_model(name: str, params: dict):
    name = name.lower()
    if name == "logistic_regression":
        cfg = params["training"]["logistic_regression"]
        return LogisticRegression(
            C=cfg["C"],
            max_iter=cfg["max_iter"],
            class_weight=cfg.get("class_weight"),
            random_state=params["data"]["random_state"],
        )
    if name == "random_forest":
        cfg = params["training"]["random_forest"]
        return RandomForestClassifier(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            min_samples_split=cfg["min_samples_split"],
            class_weight=cfg.get("class_weight"),
            random_state=params["data"]["random_state"],
            n_jobs=-1,
        )
    if name == "gradient_boosting":
        cfg = params["training"]["gradient_boosting"]
        return GradientBoostingClassifier(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            learning_rate=cfg["learning_rate"],
            random_state=params["data"]["random_state"],
        )
    raise ValueError(f"Modelo desconocido: {name}")
