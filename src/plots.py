from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_calibration_plot(calib_points: pd.DataFrame, out_path: str | Path) -> None:
    out_path = Path(out_path)
    ensure_dir(out_path.parent)

    sns.set_style("whitegrid")
    plt.figure(figsize=(7.5, 6))

    # Perfect calibration
    plt.plot([0, 1], [0, 1], "--", color="black", linewidth=1, label="Perfectly calibrated")

    for model, g in calib_points.groupby("model"):
        g = g.sort_values("mean_pred")
        plt.plot(g["mean_pred"], g["frac_pos"], marker="o", linewidth=2, label=model)

    plt.title("Calibration Curves (Out-of-Fold Predictions)")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Fraction of positives")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


