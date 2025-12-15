from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


UCI_CLEVELAND_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"
    "processed.cleveland.data"
)


@dataclass(frozen=True)
class HeartDataset:
    X: pd.DataFrame
    y: pd.Series
    raw: pd.DataFrame


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def download_uci_cleveland(dest_path: str | Path = "data/processed.cleveland.data") -> Path:
    """
    Download the UCI Heart Disease (Cleveland) processed dataset.

    The file contains missing values denoted by '?'.
    """
    dest = Path(dest_path)
    _ensure_dir(dest.parent)
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    tmp = dest.with_suffix(dest.suffix + ".tmp")
    urllib.request.urlretrieve(UCI_CLEVELAND_URL, tmp)  # nosec - fixed known URL
    os.replace(tmp, dest)
    return dest


def load_uci_cleveland(path: str | Path = "data/processed.cleveland.data") -> HeartDataset:
    """
    Load UCI Cleveland heart disease data and return (X, y).

    Columns (UCI Heart Disease dataset documentation):
      - age: age in years
      - sex: 1=male, 0=female
      - cp: chest pain type (0-3 in this file)
      - trestbps: resting blood pressure (mm Hg)
      - chol: serum cholesterol (mg/dl)
      - fbs: fasting blood sugar > 120 mg/dl (1=true, 0=false)
      - restecg: resting ECG results (0-2)
      - thalach: max heart rate achieved
      - exang: exercise induced angina (1=yes, 0=no)
      - oldpeak: ST depression induced by exercise relative to rest
      - slope: slope of peak exercise ST segment (0-2)
      - ca: number of major vessels colored by fluoroscopy (0-3)
      - thal: thalassemia (3=normal; 6=fixed defect; 7=reversible defect)
      - num: diagnosis of heart disease (0-4). We binarize: num>0 => 1.
    """
    path = Path(path)
    if not path.exists():
        path = download_uci_cleveland(path)

    cols = [
        "age",
        "sex",
        "cp",
        "trestbps",
        "chol",
        "fbs",
        "restecg",
        "thalach",
        "exang",
        "oldpeak",
        "slope",
        "ca",
        "thal",
        "num",
    ]
    df = pd.read_csv(
        path,
        header=None,
        names=cols,
        na_values=["?"],
    )

    # Drop any blank last line if present (some mirrors include it)
    df = df.dropna(how="all")

    # Cast numeric columns
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Binary target: presence of disease => higher risk proxy
    y = (df["num"].fillna(0) > 0).astype(int)
    X = df.drop(columns=["num"]).copy()

    # Treat these as categorical (even if numeric codes)
    categorical = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
    for c in categorical:
        X[c] = X[c].astype("Int64")  # keep NaNs but mark as integer categories

    # The 'ca' column is integer-ish but contains missing in some rows; keep numeric
    # Ensure float for numeric pipeline
    for c in X.columns:
        if c not in categorical:
            X[c] = X[c].astype(float)

    return HeartDataset(X=X, y=y, raw=df)


def subgroup_labels(X: pd.DataFrame) -> pd.DataFrame:
    """
    Create subgroup labels used in the report.

    - sex: Female / Male based on 0/1
    - age_group: <50, 50-60, >60
    """
    out = pd.DataFrame(index=X.index)
    sex = X["sex"].astype("float")
    out["sex_group"] = np.where(sex == 0, "Female", np.where(sex == 1, "Male", "Unknown"))

    age = X["age"].astype(float)
    out["age_group"] = pd.cut(
        age,
        bins=[-np.inf, 50, 60, np.inf],
        labels=["Age < 50", "Age 50–60", "Age > 60"],
        right=False,
    ).astype(str)
    out.loc[age.isna(), "age_group"] = "Unknown"
    return out


