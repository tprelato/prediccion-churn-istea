"""Construcción del pipeline de preprocesamiento."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(numeric_features, categorical_features, binary_features):
    """Pipeline de transformación de columnas.

    - Numéricas: imputación por mediana + StandardScaler.
    - Categóricas: imputación por valor más frecuente + OneHotEncoder.
    - Binarias (0/1): se pasan tal cual (passthrough con imputación de seguridad).
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    binary_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="most_frequent"))]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
            ("bin", binary_pipeline, binary_features),
        ],
        remainder="drop",
    )
    return preprocessor
