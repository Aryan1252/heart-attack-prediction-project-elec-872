from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.data import subgroup_labels
from src.models import ModelSpec
from src.preprocessing import build_preprocessor


@dataclass(frozen=True)
class CVResults:
    metrics_long: pd.DataFrame
    oof_pred: pd.DataFrame
    subgroup_auc_long: pd.DataFrame


def _predict_proba_positive(estimator: Any, X: Any) -> np.ndarray:
    # Work around occasional incompatibilities between some 3rd-party estimators
    # (notably XGBoost's sklearn wrapper) and scikit-learn's fitted-check/tag logic
    # inside Pipeline.predict_proba(). We compute the pipeline steps manually.
    if isinstance(estimator, Pipeline):
        pre = estimator.named_steps.get("pre")
        model = estimator.named_steps.get("model")
        if pre is None or model is None:
            proba = estimator.predict_proba(X)
        else:
            Xt = pre.transform(X)
            proba = model.predict_proba(Xt)
    else:
        proba = estimator.predict_proba(X)
    if proba.ndim != 2 or proba.shape[1] < 2:
        raise ValueError("predict_proba must return shape (n,2) for binary classification.")
    return proba[:, 1]


def run_stratified_cv(
    X: pd.DataFrame,
    y: pd.Series,
    models: list[ModelSpec],
    cv: int = 5,
    seed: int = 42,
) -> CVResults:
    """
    Stratified K-fold CV with leakage-safe preprocessing inside each fold.

    Produces:
    - long-form per-fold metrics per model
    - out-of-fold predictions per model (for calibration curves + patient selection)
    - subgroup AUCs per fold
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
    pre_template, _ = build_preprocessor(X)

    metrics_rows: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []
    subgroup_rows: list[dict[str, Any]] = []

    subgroups = subgroup_labels(X)

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        for spec in models:
            pre = clone(pre_template)
            pipe = Pipeline(
                steps=[
                    ("pre", pre),
                    ("model", spec.estimator),
                ]
            )

            pipe.fit(X_train, y_train)
            p = _predict_proba_positive(pipe, X_test)
            pred = (p >= 0.5).astype(int)

            row = {
                "fold": fold_idx,
                "model": spec.name,
                "auc_roc": roc_auc_score(y_test, p),
                "f1": f1_score(y_test, pred),
                "accuracy": accuracy_score(y_test, pred),
                "brier": brier_score_loss(y_test, p),
                "n_test": len(test_idx),
            }
            metrics_rows.append(row)

            for i, idx in enumerate(test_idx):
                oof_rows.append(
                    {
                        "index": int(X.index[idx]),
                        "fold": fold_idx,
                        "model": spec.name,
                        "y_true": int(y.iloc[idx]),
                        "y_proba": float(p[i]),
                    }
                )

            # Subgroup AUC on this fold test split
            sg_fold = subgroups.iloc[test_idx].copy()
            sg_fold["y_true"] = y_test.to_numpy()
            sg_fold["y_proba"] = p

            for sg_col in ["sex_group", "age_group"]:
                for sg_name, g in sg_fold.groupby(sg_col):
                    # AUC only defined if both classes present
                    if g["y_true"].nunique() < 2:
                        auc = np.nan
                    else:
                        auc = roc_auc_score(g["y_true"], g["y_proba"])
                    subgroup_rows.append(
                        {
                            "fold": fold_idx,
                            "model": spec.name,
                            "subgroup_type": sg_col,
                            "subgroup": str(sg_name),
                            "auc_roc": auc,
                            "n": int(len(g)),
                        }
                    )

    metrics_long = pd.DataFrame(metrics_rows)
    oof_pred = pd.DataFrame(oof_rows)
    subgroup_auc_long = pd.DataFrame(subgroup_rows)

    return CVResults(
        metrics_long=metrics_long,
        oof_pred=oof_pred,
        subgroup_auc_long=subgroup_auc_long,
    )


def summarize_table1(metrics_long: pd.DataFrame) -> pd.DataFrame:
    agg = (
        metrics_long.groupby("model")[["auc_roc", "f1", "accuracy", "brier"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    # Flatten columns for CSV friendliness
    agg.columns = ["model"] + [f"{m}_{s}" for m, s in agg.columns[1:]]
    return agg


def calibration_points_from_oof(
    oof_pred: pd.DataFrame, n_bins: int = 10
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model, g in oof_pred.groupby("model"):
        frac_pos, mean_pred = calibration_curve(
            g["y_true"].to_numpy(),
            g["y_proba"].to_numpy(),
            n_bins=n_bins,
            strategy="uniform",
        )
        for i in range(len(frac_pos)):
            rows.append(
                {
                    "model": model,
                    "bin": i,
                    "mean_pred": float(mean_pred[i]),
                    "frac_pos": float(frac_pos[i]),
                }
            )
    return pd.DataFrame(rows)


