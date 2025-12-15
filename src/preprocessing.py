from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass(frozen=True)
class PreprocessSpec:
    categorical_features: list[str]
    numeric_features: list[str]


def build_preprocessor(X: pd.DataFrame) -> tuple[ColumnTransformer, PreprocessSpec]:
    """
    Leakage-safe preprocessing:
    - numeric: median impute + z-score
    - categorical: most_frequent impute + one-hot
    """
    categorical = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
    numeric = [c for c in X.columns if c not in categorical]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    pre = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric),
            ("cat", categorical_pipe, categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return pre, PreprocessSpec(categorical_features=categorical, numeric_features=numeric)


