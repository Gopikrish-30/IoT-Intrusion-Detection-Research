# IoT Intrusion Detection and Explainability Research

End-to-end machine learning and explainable AI workflow for multi-class IoT attack detection using the RT_IOT2022 dataset.

## Overview

This project builds and evaluates multiple classifiers for IoT intrusion detection, then analyzes why classes are confused using SHAP-based feature signatures and Feature Overlap Index (FOI) comparisons.

Main goals:
- train and benchmark multiple models on the same preprocessing pipeline
- compare performance using Accuracy and Macro-F1
- generate explainability signals with SHAP
- study class-to-class similarity and confusion relationships
- export publication-ready plots and benchmark tables

## Dataset

- Source file: `Data/RT_IOT2022.csv`
- Target column: `Attack_type`
- Typical preprocessing in notebook:
  - drop `no` column
  - one-hot encode `proto` and `service`
  - stratified train/test split
  - feature scaling with `StandardScaler`

## Repository Structure

```text
.
├── iot-research.ipynb                 # Primary research notebook
├── PROJECT_FULL_DOCUMENTATION.md      # Detailed technical walkthrough
├── requirements.txt
├── Data/
│   └── RT_IOT2022.csv
├── scripts/
│   └── export_plots.py                # Re-generates key plots from dataset + metrics
├── plots/                             # Notebook/script-generated figures
├── paper_outputs/
│   ├── plots/                         # Paper-ready benchmark figures
│   └── tables/                        # CSV benchmark summaries
└── catboost_info/                     # CatBoost training artifacts
```

## Environment Setup

### 1) Create and activate a virtual environment (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2) Install dependencies

```powershell
pip install -r requirements.txt
```

## How To Run

### Option A: Run the full notebook workflow

Open and execute:
- `iot-research.ipynb`

This notebook contains:
- EDA and class imbalance inspection
- model benchmarking across classical ML and boosting models
- confusion analysis
- SHAP explainability and class-level feature signatures
- FOI and weighted similarity analysis
- baseline confusion-tracking benchmark and permutation significance test

### Option B: Re-export core figures from script

```powershell
python scripts/export_plots.py
```

Exports PNG files to:
- `plots/`

## Current Output Artifacts

### Plot exports (`plots/`)
- class distribution (linear + log)
- top-variance feature correlation heatmap
- log-transformed feature distributions
- class-wise boxplots
- PCA class projection
- model comparison plots (Accuracy, Macro-F1, scatter, heatmap)

### Paper outputs (`paper_outputs/`)
- benchmark plots for method correlation and significance
- top-model bootstrap confidence-interval plots
- CSV tables for multi-seed metrics and FOI baseline top-k benchmarks

## Benchmark Snapshot

From `paper_outputs/tables/multi_seed_metrics_summary.csv`:
- strongest macro-F1 cluster: XGBoost, RandomForest, CatBoost
- best mean macro-F1 in this summary: XGBoost (about 0.968)
- highest mean accuracy in this summary: ExtraTrees (about 0.9986)

From `paper_outputs/tables/foi_baseline_topk_benchmark.csv`:
- SHAP rank-Spearman improves ranking quality at larger K
- at K=10, SHAP rank-Spearman has strongest recall/precision among compared methods in this table

## Reproducibility Notes

- Keep random seeds fixed when comparing methods across runs.
- Use stratified splits because the dataset is strongly imbalanced.
- Macro-F1 is the most informative primary metric under class imbalance.
- If notebook paths are absolute in your local copy, replace them with relative paths from repository root.

## Documentation

For full technical details (cell-by-cell notebook mapping, class labels, and analysis steps), see:
- `PROJECT_FULL_DOCUMENTATION.md`

## Requirements

Core libraries used:
- numpy, pandas, scipy, statsmodels
- scikit-learn, imbalanced-learn
- xgboost, lightgbm, catboost
- shap, lime
- matplotlib, seaborn, plotly
- tqdm

## License

No license file is currently included. Add one if you plan to distribute or publish this repository.
