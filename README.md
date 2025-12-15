# Heart Attack Risk Prediction Using Explainable AI

This repo is a complete, runnable coding project that matches your report:
- Models: **Logistic Regression (LR)**, **Random Forest (RF)**, **XGBoost (XGB)**
- Evaluation: **Stratified 5-fold CV**, **AUC-ROC**, **F1**, **Accuracy**, **Brier score**
- Trustworthiness: **Calibration curves**, **subgroup AUC** (sex + age bins)
- Explainability: **SHAP** (global + patient-level), **LIME** (patient-level)
- Practicality: **runtime/overhead measurement** for training + SHAP/LIME

## Quickstart (Windows PowerShell)

```bash
# From the repo root (d:\cursor projects\)
python --version
# Recommended: create venv with Python 3.11+ via the Windows Python Launcher
# (If you already created .venv with the wrong Python, delete it first.)
Remove-Item -Recurse -Force .\.venv

py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Run the full experiment pipeline and write artifacts into outputs/
.\.venv\Scripts\python.exe -m src.run_experiments --cv 5 --seed 42
```

## Python version requirement

You need **Python 3.10+** (recommended **3.11+**). If your terminal shows something like `Python 3.6.x`, install a newer Python and use it to create the venv.

On Windows, you can often use the Python Launcher:

```bash
Remove-Item -Recurse -Force .\.venv
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.run_experiments --cv 5 --seed 42
```

If `py -3.11` is not found, install Python 3.11+ from `python.org` (Windows installer) and re-open PowerShell.

## If PowerShell blocks activation

If you see an execution policy error when running `Activate.ps1`, run:

```bash
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then re-run:

```bash
.\.venv\Scripts\Activate.ps1
```

## Alternative: run without activating the venv

If you don’t want to change PowerShell execution policy, you can always run the venv’s Python directly:

```bash
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.run_experiments --cv 5 --seed 42
```

## Outputs

After running, you’ll get:
- `outputs/metrics_cv.csv`: fold metrics per model + summary
- `outputs/table1_performance.csv`: Table 1 (mean±std) for AUC/F1/Acc/Brier
- `outputs/table2_subgroup_auc.csv`: Table 2 template filled (AUC by subgroup)
- `outputs/calibration_curves.png`: calibration curves for each model
- `outputs/shap_global_top10_*.csv`: top-10 SHAP global importances (RF/XGB; LR optional)
- `outputs/shap_summary_*.png`: global SHAP summary plots
- `outputs/shap_local_patient_*.png`: local SHAP waterfall plot(s)
- `outputs/lime_local_patient_*.html`: local LIME explanation(s)
- `outputs/runtime_overhead.csv`: training + SHAP + LIME timing

## Notes on the dataset

This project uses the **UCI Heart Disease (Cleveland)** “processed.cleveland.data” file.
The target in this dataset is `num` (0–4). We convert it to binary:
- `target = 1` if `num > 0`
- `target = 0` if `num == 0`


## One-command rerun

```bash
python -m src.run_experiments --cv 5 --seed 42 --lime_patients 3 --shap_patients 3
```

## Project structure

- `src/`: implementation (data loading, pipelines, evaluation, explainability)
- `data/`: downloaded raw data (auto-created)
- `outputs/`: generated tables/plots (auto-created)


