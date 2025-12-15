from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


@dataclass(frozen=True)
class XAIArtifacts:
    runtime_rows: list[dict[str, Any]]
    global_importance_rows: list[dict[str, Any]]


def _get_feature_names(preprocessor) -> list[str]:
    if hasattr(preprocessor, "get_feature_names_out"):
        return list(preprocessor.get_feature_names_out())
    # Fallback: generic names
    return [f"f{i}" for i in range(getattr(preprocessor, "n_features_in_", 0))]


def _base_feature_name(transformed_name: str) -> str:
    # Example transformed names: age, chol, cp_3, thal_7, etc.
    if "_" in transformed_name:
        return transformed_name.split("_", 1)[0]
    return transformed_name


def _select_positive_class_shap(shap_values: Any) -> np.ndarray:
    """
    SHAP libraries can return:
    - ndarray (n_samples, n_features) for binary
    - list of ndarrays per class
    - ndarray (n_classes, n_samples, n_features)
    We normalize to (n_samples, n_features) for the positive class where possible.
    """
    sv = shap_values
    if isinstance(sv, (list, tuple)):
        if len(sv) >= 2 and isinstance(sv[1], np.ndarray):
            sv = sv[1]  # positive class
        else:
            sv = sv[0]

    arr = np.asarray(sv)
    if arr.ndim == 3:
        # Common layouts:
        # - (classes, samples, features)
        # - (samples, features, classes)
        if arr.shape[0] in (2,):
            arr = arr[1]  # positive class, layout (classes, samples, features)
        elif arr.shape[-1] in (2,):
            arr = arr[:, :, 1]  # positive class, layout (samples, features, classes)
        else:
            # Fallback: take the last slice along the last axis
            arr = arr[:, :, -1]
    if arr.ndim != 2:
        raise ValueError(f"Unexpected SHAP value shape: {arr.shape}")
    return arr


def _align_shap_with_features(shap_2d: np.ndarray, feature_names: list[str]) -> np.ndarray:
    """
    Some tree SHAP implementations include an extra last column for the bias term.
    If present, drop it so lengths match feature_names and transformed X.
    """
    if shap_2d.shape[1] == len(feature_names) + 1:
        return shap_2d[:, :-1]
    return shap_2d


def _select_positive_class_expected_value(expected_value: Any) -> float:
    ev = expected_value
    if isinstance(ev, (list, tuple, np.ndarray)):
        arr = np.asarray(ev).reshape(-1)
        if arr.size >= 2:
            return float(arr[1])
        if arr.size == 1:
            return float(arr[0])
        return 0.0
    try:
        return float(ev)
    except Exception:
        return 0.0


def _select_patient_indices(oof_pred: pd.DataFrame, n: int) -> list[int]:
    """
    Pick diverse patients from out-of-fold predictions:
    - highest risk
    - lowest risk
    - closest to 0.5
    then fill with remaining highest-risk.
    """
    g = oof_pred.copy()
    g = g.sort_values("y_proba", ascending=False)
    if len(g) == 0:
        return []
    idxs: list[int] = []
    idxs.append(int(g.iloc[0]["index"]))
    idxs.append(int(g.iloc[-1]["index"]))
    mid = (g["y_proba"] - 0.5).abs().idxmin()
    idxs.append(int(g.loc[mid, "index"]))
    for v in g["index"].tolist():
        if len(idxs) >= n:
            break
        if int(v) not in idxs:
            idxs.append(int(v))
    return idxs[:n]


def compute_shap_and_lime(
    *,
    X: pd.DataFrame,
    y: pd.Series,
    fitted_pipelines: dict[str, Pipeline],
    oof_pred: pd.DataFrame,
    out_dir: str | Path,
    shap_patients: int = 3,
    lime_patients: int = 3,
    lime_num_samples: int = 2500,
    seed: int = 42,
) -> XAIArtifacts:
    """
    Generate explainability artifacts (SHAP global + local, LIME local) and runtime rows.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runtime_rows: list[dict[str, Any]] = []
    global_rows: list[dict[str, Any]] = []

    # Lazy imports (these are heavier)
    import shap
    from lime.lime_tabular import LimeTabularExplainer
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)

    for model_name, pipe in fitted_pipelines.items():
        pre = pipe.named_steps["pre"]
        model = pipe.named_steps["model"]

        # Transform full dataset once for XAI tools that operate on matrices
        t0 = time.perf_counter()
        X_trans = pre.transform(X)
        runtime_rows.append(
            {"model": model_name, "stage": "preprocess_full_transform", "seconds": time.perf_counter() - t0}
        )

        feature_names = _get_feature_names(pre)

        # ---- SHAP (prefer fast explainers) ----
        # Global importance on a manageable subset
        n_bg = min(200, X_trans.shape[0])
        bg_idx = rng.choice(X_trans.shape[0], size=n_bg, replace=False)
        X_bg = X_trans[bg_idx]

        t1 = time.perf_counter()
        if model_name in ["Random Forest", "XGBoost"]:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_bg)
            sv_arr = _select_positive_class_shap(shap_values)
        else:
            explainer = shap.LinearExplainer(model, X_bg, feature_names=feature_names)
            sv_arr = _select_positive_class_shap(explainer.shap_values(X_bg))

        runtime_rows.append({"model": model_name, "stage": "shap_global_subset", "seconds": time.perf_counter() - t1})

        sv_arr = _align_shap_with_features(sv_arr, feature_names)

        mean_abs = np.mean(np.abs(sv_arr), axis=0)
        if mean_abs.shape[0] == len(feature_names) + 1:
            mean_abs = mean_abs[:-1]
        df_imp = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
        df_imp["base_feature"] = df_imp["feature"].map(_base_feature_name)
        df_base = (
            df_imp.groupby("base_feature", as_index=False)["mean_abs_shap"]
            .sum()
            .sort_values("mean_abs_shap", ascending=False)
        )
        df_base.head(10).to_csv(out_dir / f"shap_global_top10_{model_name.replace(' ', '_')}.csv", index=False)

        for _, r in df_base.head(10).iterrows():
            global_rows.append(
                {"model": model_name, "feature": str(r["base_feature"]), "mean_abs_shap": float(r["mean_abs_shap"])}
            )

        # SHAP summary plot (subset)
        t2 = time.perf_counter()
        try:
            shap.summary_plot(
                sv_arr,
                features=X_bg,
                feature_names=feature_names,
                show=False,
                plot_size=(10, 6),
            )
            plt.tight_layout()
            plt.savefig(out_dir / f"shap_summary_{model_name.replace(' ', '_')}.png", dpi=200)
            plt.close()
        finally:
            runtime_rows.append({"model": model_name, "stage": "shap_summary_plot", "seconds": time.perf_counter() - t2})

        # SHAP local (selected patients based on this model's OOF)
        patient_idxs = _select_patient_indices(oof_pred[oof_pred["model"] == model_name], shap_patients)
        for pid in patient_idxs:
            if pid not in X.index:
                continue
            x_row = X.loc[[pid]]
            x_t = pre.transform(x_row)
            t3 = time.perf_counter()
            sv_local_arr2d = _select_positive_class_shap(explainer.shap_values(x_t))
            sv_local_arr2d = _align_shap_with_features(sv_local_arr2d, feature_names)
            runtime_rows.append({"model": model_name, "stage": "shap_local_one_patient", "seconds": time.perf_counter() - t3})

            sv_local_arr = sv_local_arr2d.reshape(-1)
            # Waterfall plot
            t4 = time.perf_counter()
            try:
                exp = shap.Explanation(
                    values=sv_local_arr,
                    base_values=_select_positive_class_expected_value(getattr(explainer, "expected_value", 0.0)),
                    data=np.asarray(x_t).reshape(-1),
                    feature_names=feature_names,
                )
                shap.plots.waterfall(exp, show=False, max_display=12)
                plt.tight_layout()
                plt.savefig(
                    out_dir / f"shap_local_patient_{model_name.replace(' ', '_')}_{pid}.png",
                    dpi=200,
                )
                plt.close()
            finally:
                runtime_rows.append({"model": model_name, "stage": "shap_local_plot", "seconds": time.perf_counter() - t4})

        # ---- LIME (local) ----
        if lime_patients > 0:
            # Use transformed space for a stable interface to the model
            lime_explainer = LimeTabularExplainer(
                training_data=np.asarray(X_trans),
                feature_names=feature_names,
                class_names=["No disease", "Disease"],
                mode="classification",
                random_state=seed,
                discretize_continuous=True,
            )

            def predict_fn(x_np: np.ndarray) -> np.ndarray:
                return model.predict_proba(x_np)

            patient_idxs = _select_patient_indices(oof_pred[oof_pred["model"] == model_name], lime_patients)
            for pid in patient_idxs:
                if pid not in X.index:
                    continue
                x_row = pre.transform(X.loc[[pid]])
                t5 = time.perf_counter()
                exp = lime_explainer.explain_instance(
                    data_row=np.asarray(x_row).reshape(-1),
                    predict_fn=predict_fn,
                    num_features=12,
                    num_samples=lime_num_samples,
                )
                runtime_rows.append({"model": model_name, "stage": "lime_one_patient", "seconds": time.perf_counter() - t5})
                html_path = out_dir / f"lime_local_patient_{model_name.replace(' ', '_')}_{pid}.html"
                html_path.write_text(exp.as_html(), encoding="utf-8")

    return XAIArtifacts(runtime_rows=runtime_rows, global_importance_rows=global_rows)


