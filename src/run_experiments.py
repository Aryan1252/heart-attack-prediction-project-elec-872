from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline

from src.data import load_uci_cleveland
from src.evaluation import (
    calibration_points_from_oof,
    run_stratified_cv,
    summarize_table1,
)
from src.models import build_models
from src.plots import ensure_dir, save_calibration_plot
from src.preprocessing import build_preprocessor
from src.xai import compute_shap_and_lime


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run CV experiments + calibration + SHAP/LIME outputs.")
    p.add_argument("--cv", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--outputs_dir", type=str, default="outputs")
    p.add_argument("--shap_patients", type=int, default=3)
    p.add_argument("--lime_patients", type=int, default=3)
    p.add_argument("--lime_num_samples", type=int, default=2500)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.outputs_dir)

    # Keep console output focused; xgboost/sklearn emit a FutureWarning about tags that
    # doesn't affect this project (we pin scikit-learn 1.6.x in requirements.txt).
    warnings.filterwarnings(
        "ignore",
        message=r".*__sklearn_tags__.*",
        category=FutureWarning,
    )

    ds = load_uci_cleveland()
    X, y = ds.X, ds.y

    models = build_models(seed=args.seed)

    # --- Cross-validation evaluation ---
    t0 = time.perf_counter()
    cv_res = run_stratified_cv(X, y, models=models, cv=args.cv, seed=args.seed)
    cv_seconds = time.perf_counter() - t0

    cv_res.metrics_long.to_csv(out_dir / "metrics_cv.csv", index=False)
    table1 = summarize_table1(cv_res.metrics_long)
    table1.to_csv(out_dir / "table1_performance.csv", index=False)

    # --- Subgroup AUC (Table 2) ---
    # Average across folds for a single summary table
    subgroup_mean = (
        cv_res.subgroup_auc_long.groupby(["model", "subgroup_type", "subgroup"], as_index=False)[["auc_roc", "n"]]
        .agg({"auc_roc": "mean", "n": "sum"})
        .sort_values(["subgroup_type", "subgroup", "model"])
    )
    subgroup_mean.to_csv(out_dir / "table2_subgroup_auc.csv", index=False)

    # --- Calibration curve plot (from OOF predictions) ---
    calib_points = calibration_points_from_oof(cv_res.oof_pred, n_bins=10)
    calib_points.to_csv(out_dir / "calibration_points.csv", index=False)
    save_calibration_plot(calib_points, out_dir / "calibration_curves.png")

    # --- Fit final models on full data for SHAP/LIME artifacts ---
    pre, _ = build_preprocessor(X)
    fitted_pipes: dict[str, Pipeline] = {}
    runtime_rows: list[dict[str, object]] = []

    for spec in models:
        pipe = Pipeline(steps=[("pre", pre), ("model", spec.estimator)])
        t1 = time.perf_counter()
        pipe.fit(X, y)
        runtime_rows.append(
            {"model": spec.name, "stage": "train_full", "seconds": time.perf_counter() - t1}
        )
        fitted_pipes[spec.name] = pipe

    # Explainability + overhead
    xai_artifacts = compute_shap_and_lime(
        X=X,
        y=y,
        fitted_pipelines=fitted_pipes,
        oof_pred=cv_res.oof_pred,
        out_dir=out_dir,
        shap_patients=args.shap_patients,
        lime_patients=args.lime_patients,
        lime_num_samples=args.lime_num_samples,
        seed=args.seed,
    )

    runtime_rows.append({"model": "ALL", "stage": "cv_total", "seconds": cv_seconds})
    runtime_rows.extend(xai_artifacts.runtime_rows)
    pd.DataFrame(runtime_rows).to_csv(out_dir / "runtime_overhead.csv", index=False)

    # Optional: consolidated global feature importance table
    if xai_artifacts.global_importance_rows:
        pd.DataFrame(xai_artifacts.global_importance_rows).to_csv(
            out_dir / "shap_global_importance_top10_long.csv", index=False
        )

    print(f"Done. Artifacts written to: {Path(out_dir).resolve()}")


if __name__ == "__main__":
    main()


