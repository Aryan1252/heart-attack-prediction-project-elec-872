from __future__ import annotations

from dataclasses import dataclass

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover
    XGBClassifier = None  # type: ignore


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: object


def build_models(seed: int = 42) -> list[ModelSpec]:
    """
    Reasonable defaults for course-level experiments; tune if needed.
    """
    lr = LogisticRegression(
        max_iter=2000,
        solver="lbfgs",
        penalty="l2",
        class_weight="balanced",
        random_state=seed,
    )

    rf = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )

    if XGBClassifier is None:
        raise RuntimeError(
            "xgboost is not installed or failed to import. Install requirements.txt."
        )

    xgb = XGBClassifier(
        n_estimators=600,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        reg_alpha=0.0,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=seed,
        n_jobs=-1,
    )

    return [
        ModelSpec(name="Logistic Regression", estimator=lr),
        ModelSpec(name="Random Forest", estimator=rf),
        ModelSpec(name="XGBoost", estimator=xgb),
    ]


