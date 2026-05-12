"""Carga, validación y preparación de datos."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import load_params, resolve


def load_raw(path: Path | None = None) -> pd.DataFrame:
    params = load_params()
    csv_path = path or resolve(params["data"]["raw_path"])
    df = pd.read_csv(csv_path)
    return df


def basic_quality_report(df: pd.DataFrame) -> dict:
    """Devuelve un resumen mínimo de calidad de datos."""
    return {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "missing_per_column": df.isna().sum().to_dict(),
        "duplicates": int(df.duplicated().sum()),
        "target_balance": df["churn"].value_counts(normalize=True).round(3).to_dict()
        if "churn" in df.columns
        else None,
    }


def split_features_target(df: pd.DataFrame, target: str = "churn"):
    X = df.drop(columns=[target])
    y = df[target].astype(int)
    return X, y


def train_test_split_stratified(X, y, test_size: float, random_state: int):
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
