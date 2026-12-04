# Retail Demand Forecasting & Sales Prediction System

This system forecasts **daily unit sales for each item in each store, 28 days ahead**, so the retailer can plan inventory and purchasing. It uses the M5 (Walmart) dataset, limited to **California stores (CA_1–CA_4) × FOODS departments (FOODS_1–FOODS_3)**. A single **direct, global** regression model covers all 5,748 item-store series.

**Selected model:** Tuned Ridge Regression (alpha = 1000). It was trained once in notebook 3 and is reused everywhere else without retraining.

| Final 28-day holdout test (d_1886–d_1913) | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| **Tuned Ridge Regression** | **1.4155** | **2.6965** | **69.93%** |
| Baseline: rolling mean, 28 days | 1.4450 | 2.8071 | 71.39% |

**28-day future forecast:**
- **Window:** Mon 2016-04-25 → Sun 2016-05-22 (d_1914–d_1941), starting the day after the last day of data.
- **Coverage:** every one of the 5,748 series, 160,944 daily values.
- **Total:** 314,615 units, −3.4% vs the last 28 days.
- **Where to look:** you can browse it in the Streamlit dashboard.
- **Accuracy:** the actual sales for this window are now available, and the forecast was scored on them. See [Evaluation on actual sales](#evaluation-on-actual-sales-d_1914-d_1941-2016-04-25-to-2016-05-22).

| Read more | |
|---|---|
| [evaluation_report.md](evaluation_report.md) | method, model comparison, holdout evaluation, residual analysis |
| [forecast_insights.md](forecast_insights.md) | future forecast analysis: trends, peak and dip days, business takeaways, caveats |

---

## Project structure

```
.
├── M5_CA_Foods_Preprocessing.ipynb       # 1. cleaning + exploratory analysis
├── M5_Feature_Engineering.ipynb          # 2. feature-engineering pipeline
├── M5_Modeling_and_Evaluation_New.ipynb  # 3. models, comparison, holdout evaluation, MLflow
├── forecast_pipeline.py                  # 4. 28-day future forecast (reuses the saved model)
├── M5_Forecast_Analysis.ipynb            # 5. forecast analysis and charts
├── dashboard_data.py                     # 6. data helpers for the dashboard (no UI code)
├── app.py                                # 6. Streamlit dashboard (UI only)
├── tests/test_project.py                 # end-to-end checks (pytest)
├── m5_ca_foods_2013_2016.parquet         # cleaned dataset (output of 1)
├── m5_features.parquet                   # feature table (output of 2)
├── feature_config.json                   # feature lists, folds, horizon (output of 2)
├── modeling_outputs/                     # outputs of 3
│   ├── best_model.joblib                 # selected model: Tuned Ridge pipeline (alpha=1000)
│   ├── fold_model_comparison.csv         # metrics per model and validation fold
│   ├── model_comparison_summary.csv      # mean metrics per model
│   ├── final_holdout_comparison.csv      # Tuned Ridge vs baseline on the holdout test
│   ├── final_holdout_metrics.csv
│   ├── final_holdout_predictions.parquet # row-level holdout predictions and residuals
│   ├── modeling_run_config.json          # selected model, alpha, features, folds, metrics
│   ├── figures/                          # holdout actual-vs-predicted plots
│   ├── mlflow.db                         # MLflow tracking store (SQLite)
│   └── mlartifacts/                      # MLflow artifacts
├── forecast_outputs/                     # outputs of 4 and 5
│   ├── future_forecast_daily.parquet     # 160,944 rows: series x 28 days, predicted_sales + flags
│   ├── future_forecast_totals.csv        # 5,748 rows: 28-day total per series, last-28-day actual, flags
│   ├── forecast_metadata.json            # window, assumptions, parity check, backtest, holdout metrics
│   └── figures/                          # 4 forecast-analysis charts
├── evaluation_report.md                  # final evaluation report (holdout test)
├── forecast_insights.md                  # forecast analysis & business insights
├── requirements.txt                      # pinned package versions
├── Project Assignment Statement.docx
└── README.md
```

---

## Repository layout and upload guide

GitHub repo: **NHA-5-169**. Upload everything in this layout (same names, same folders).

```
NHA-5-169/
├── .gitignore
├── README.md
├── requirements.txt
├── TEAM_CONTRIBUTIONS.md
├── notebooks (root)
│   ├── M5_CA_Foods_Preprocessing.ipynb
│   ├── M5_Feature_Engineering.ipynb
│   ├── M5_Modeling_and_Evaluation_New.ipynb
│   └── M5_Forecast_Analysis.ipynb
├── forecast_pipeline.py
├── dashboard_data.py
├── app.py
├── feature_config.json
├── m5_ca_foods_2013_2016.parquet      (big: see size note)
├── m5_features.parquet                (big: see size note)
├── modeling_outputs/                  (no mlflow.db, no mlartifacts/)
├── forecast_outputs/
├── tests/test_project.py
├── evaluation_report.md
├── forecast_insights.md
└── Project Assignment Statement.docx
```

| Folder / file | Purpose |
|---|---|
| `M5_CA_Foods_Preprocessing.ipynb` | Stage 1: data cleaning and exploratory analysis |
| `M5_Feature_Engineering.ipynb` | Stage 2: feature-engineering pipeline |
| `M5_Modeling_and_Evaluation_New.ipynb` | Stage 3: training, model comparison, holdout evaluation, MLflow |
| `forecast_pipeline.py` | Stage 4: 28-day forecast using the saved model |
| `M5_Forecast_Analysis.ipynb` | Stage 5: forecast analysis and charts |
| `dashboard_data.py` | Data helpers for the dashboard (no UI code) |
| `app.py` | Streamlit dashboard (UI only) |
| `tests/test_project.py` | End-to-end checks, run with pytest |
| `modeling_outputs/best_model.joblib` | Saved model (Tuned Ridge pipeline) |
| `modeling_outputs/*.csv`, `*.json`, `figures/` | Evaluation tables, run config and plots |
| `forecast_outputs/future_forecast_totals.csv` | 28-day forecast CSV (one total per series) |
| `forecast_outputs/future_forecast_daily.parquet` | Daily forecast, series x 28 days |
| `forecast_outputs/forecast_metadata.json`, `figures/` | Forecast assumptions, checks and charts |
| `m5_ca_foods_2013_2016.parquet`, `m5_features.parquet` | Cleaned data and feature table |
| `feature_config.json` | Feature lists, folds, horizon |
| `requirements.txt` | Pinned package versions |
| `README.md` | Project overview and run steps |
| `TEAM_CONTRIBUTIONS.md` | Who did what (copy of the "Team contributions" section below) |
| `evaluation_report.md`, `forecast_insights.md` | Stage documents |
| `Project Assignment Statement.docx` | The assignment brief |
| `.gitignore` | Keeps local and generated files out of the repo |

### Upload order

1. **Code and notebooks:** the 4 notebooks, `forecast_pipeline.py`, `dashboard_data.py`, `app.py`, `feature_config.json`.
2. **Requirements and README:** `.gitignore`, `requirements.txt`, `README.md`, `TEAM_CONTRIBUTIONS.md`, stage documents.
3. **Model and forecast outputs:** `modeling_outputs/` and `forecast_outputs/` (including `best_model.joblib` and the forecast CSV).
4. **Dashboard and tests:** `tests/` and any dashboard assets, then check that `streamlit run app.py` and `pytest` work from a fresh clone.

### File size limit

GitHub blocks any single file over **100 MB** (the web upload page stops at 25 MB per file). Check the big parquet files first (`m5_ca_foods_2013_2016.parquet`, `m5_features.parquet`, `final_holdout_predictions.parquet`, `future_forecast_daily.parquet`). If one is over the limit:

- **Option A (simplest):** upload it to Google Drive, set sharing to "anyone with the link", and add the link and the target path in a `Data` note in this README.
- **Option B:** use Git LFS: `git lfs install`, then `git lfs track "*.parquet"`, commit `.gitattributes`, then add and push. LFS free storage is limited (about 1 GB), so Drive is safer for very large files.

Do not commit `modeling_outputs/mlartifacts/` or `modeling_outputs/mlflow.db`. They are in `.gitignore` and can be recreated by running the modeling notebook.

---

## Setup (local)

The project runs in a virtual environment `.venv` with **Python 3.12**. The versions are pinned in `requirements.txt`.

> **Why these versions:** `best_model.joblib` was saved with **scikit-learn 1.6.1**, and newer scikit-learn versions cannot load it. scikit-learn 1.6.1 needs Python 3.13 or older.

Using [uv](https://docs.astral.sh/uv/), from the project folder:

```bash
uv venv --python 3.12 .venv
```

```bash
uv pip install --python .venv/bin/python -r requirements.txt
```

Alternatively, with any Python 3.10–3.13 that has pip: `python3.12 -m venv .venv`, then `.venv/bin/pip install -r requirements.txt`.

To rerun the LightGBM section (§8) of the modeling notebook, also install `lightgbm==4.6.0`. If it's missing, the notebook skips that section.

---

## Quick start

All commands run from the project folder.

| Goal | Command |
|---|---|
| Open the dashboard | `.venv/bin/streamlit run app.py`, then open <http://localhost:8501> |
| Run all checks | `.venv/bin/python -m pytest -q tests` (about 30 s) |
| Regenerate the 28-day forecast | `.venv/bin/python forecast_pipeline.py` (about 1 min) |
| Open the notebooks | `.venv/bin/jupyter lab` |
| Browse MLflow runs | `.venv/bin/mlflow ui --backend-store-uri sqlite:///modeling_outputs/mlflow.db`, then open <http://127.0.0.1:5000> |

Regenerating the forecast does not retrain the model. It loads `best_model.joblib` and rewrites `forecast_outputs/` with identical results.

---

## Data

The raw data is the Kaggle competition [M5 Forecasting – Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy). Only notebook 1 needs the raw files: `calendar.csv`, `sell_prices.csv` and `sales_train_validation.csv`. The evaluation on actual sales also uses `sales_train_evaluation.csv`, which adds d_1914–d_1941. Put them next to the notebook. Everything they produce is already in this folder, so every other step runs without the raw data.

---

## Workflow and run order

| # | Step | Input | Output |
|---|---|---|---|
| 1 | `M5_CA_Foods_Preprocessing.ipynb` | Kaggle CSVs | `m5_ca_foods_2013_2016.parquet` |
| 2 | `M5_Feature_Engineering.ipynb` | cleaned dataset | `m5_features.parquet`, `feature_config.json` |
| 3 | `M5_Modeling_and_Evaluation_New.ipynb` | feature table, config | `modeling_outputs/` |
| 4 | `forecast_pipeline.py` | cleaned dataset, config, `best_model.joblib` | `forecast_outputs/` (forecast files) |
| 5 | `M5_Forecast_Analysis.ipynb` | `forecast_outputs/`, history | `forecast_outputs/figures/`, used by `forecast_insights.md` |
| 6 | `app.py` + `dashboard_data.py` | `forecast_outputs/`, history, `modeling_outputs/` | interactive dashboard |

**1. Preprocessing**
- **Scope:** filters to CA × FOODS × 2013-01-01 to 2016-04-24.
- **Reshape and merge:** converts the data to one row per item × store × day, and merges the calendar (events, SNAP) and weekly prices.
- **Missing prices:** drops rows with no price (the item was not on sale yet).
- **Exploration:** includes the time-oriented exploratory analysis.
- **Output:** §10 saves the Parquet file. Set `SAVE_CSV = True` there to also write an optional CSV copy, which is large.

**2. Feature engineering**
- **Features:** lags (28/35/42/56), rolling statistics, weekday averages, price, calendar/event and product/store features.
- **Leakage rule:** every sales-based feature is at least 28 days old, so it is available for the whole 28-day horizon.
- **Outliers:** capped per series at the 99.9th percentile, in the features only. The target is not changed.
- **Leakage tests:** two tests check that no feature uses future data.

**3. Modeling and evaluation**
- **Models:** baselines, Ridge (linear), Polynomial Ridge and LightGBM.
- **Validation:** time-based folds A and B.
- **Selected model:** Ridge alpha tuned on Fold A and selected on Fold B.
- **Evaluation and tracking:** residual analysis (§11), a one-time final holdout test (§13), holdout plots (§13b), saved outputs (§14) and MLflow (§15).

> **Rerun note:** running notebook 3 from top to bottom **retrains every model and overwrites `modeling_outputs/`**. To review without retraining, run only cell [1] and cell [3] (setup). Then run §13b, the Tuned Ridge update cell in §14, and §15. These cells work from the saved files.

**4. 28-day future forecast (`forecast_pipeline.py`)**
- **How it works:** it appends 28 future rows per series, then builds their features with the **exact functions of notebook 2** (copied unchanged), and predicts with the saved model. Predictions are clipped at 0.
- **No leakage:** every sales feature for d_1914–d_1941 uses sales from **d_1913 or earlier**. Outlier caps and series profiles use data up to d_1829 only.
- **Future inputs, using only what is known on the last data day:**
  - **Price:** the last known price, carried forward.
  - **SNAP:** day of month 1–10, checked against every historical day.
  - **Events:** recurring events only: Cinco De Mayo (May 5), Mother's Day (2nd Sunday of May), Memorial Day (last Monday of May).
  - **Date features:** calendar arithmetic.
- **Built-in checks**, recorded in `forecast_metadata.json`:
  - **Feature parity:** the copied code rebuilds all 5,907,461 rows of `m5_features.parquet` (largest difference 3.9e-07).
  - **Backtest of the future-input assumptions:** run on the holdout, it gives WAPE 70.02% vs the official 69.93%. The assumptions cost almost nothing.

**5. Forecast analysis (`M5_Forecast_Analysis.ipynb` → `forecast_insights.md`)**
- **Trends:** history vs forecast overall, by store and by department, with last year for context.
- **Calendar effects:** peak and dip days, the weekly profile, and SNAP and event effects, including the Ridge coefficients.
- **Items and caveats:** item-level examples and a caveat inventory.

**6. Dashboard (`app.py` + `dashboard_data.py`)**: see below.

### Paths: local vs Google Colab

Notebooks 1–3 were first developed in Colab with data in Google Drive (`/content/drive/MyDrive`).

| Notebook | Where it looks for its data |
|---|---|
| Notebook 1 | The current working directory. |
| Notebook 2 and the analysis notebook | The `M5_DATA_DIR` environment variable, or the notebook's own folder. |
| Notebook 3 | `/content/drive/MyDrive` when running in Colab (it mounts Drive automatically). Otherwise `M5_DATA_DIR` or the notebook's own folder. |

The `.py` files find their data relative to their own folder. Locally, everything works from this folder without changes.

---

## Streamlit dashboard

```bash
.venv/bin/streamlit run app.py
```

**Filters, in the sidebar:**
- **Store → Department → Product:** the product list only shows items of the chosen store and department (216 / 398 / 823 per department).
- **Sort:** products can be sorted by item ID or by forecast volume.
- **History window:** last 3 months, last 12 months, or all available.

**What it shows for the selected product:**
- **Summary:** 28-day forecast total, average per day, actual units over the last 28 days, and % change. The change shows "n/a" when the last 28 days had fewer than 10 units.
- **Historical sales:** daily units plus a 7-day average, from the product's first available day.
- **28-day forecast:**
  - **Chart:** the last 8 weeks of actual sales and the forecast.
  - **Daily table:** 28 rows with weekday, event, SNAP, assumed price and forecast units.
  - **Totals and export:** total predicted units, and a CSV download.
- **Model performance: holdout test evaluation:**
  - **The numbers:** MAE / RMSE / WAPE for all series, the selected store and the selected product.
  - **The labelling:** these are clearly marked as **holdout test metrics, not future forecast accuracy**, with a note that forecasts are estimates, not guaranteed sales.
  - **The baseline:** shown for reference.

**How it is built:**
- **No retraining:** the saved forecast, history, holdout results and `best_model.joblib` are loaded **once and cached**. Changing a filter only filters data that is already loaded.
- **Separation:** all data logic is in `dashboard_data.py`, and `app.py` contains only the layout.

**Warnings shown on the product page:**

| Flag | Rule | Example |
|---|---|---|
| Sales stopped recently | 0 units in the last 14 days after ≥ 1 unit/day in the 28 days before (possible stock-out or delisting). The model only sees sales ≥ 28 days old, so its forecast may be too high. | FOODS_3_541 @ CA_3: 777 units forecast after 0 sales in the last 2+ weeks |
| No sales in the last 28 days | the forecast comes from older history and the item's long-run profile | FOODS_1_004 @ CA_1: 161 units forecast after 0 sales (holdout WAPE also n/a) |
| Limited history | launched after the statistics cut-off (d_1829), so its long-run profile is filled with typical values | FOODS_3_595 @ CA_1 and CA_3 |
| Insufficient history | fewer than 84 days of sales (the features look back 84 days) | FOODS_3_595 (72 days) |
| Missing product or forecast | a clear message, no crash | no product currently triggers it |

---

## Direct vs recursive

The model is **direct**, not recursive. Every sales-based feature is at least 28 days old, so for any day in d_1914–d_1941 the features only use sales from d_1913 or earlier. No actual holdout values and no earlier forecasts are fed back into the model. This means **no leakage and no error accumulation** across the 28 days.

---

## Evaluation on actual sales (d_1914-d_1941, 2016-04-25 to 2016-05-22)

The future forecast window is the one the competition later released. It was scored against the actual sales in `sales_train_evaluation.csv`. **The saved model was not retrained**: `forecast_outputs/future_forecast_daily.parquet` was compared with the actual values. All 5,748 series matched.

| Model | MAE | RMSE | WAPE | Bias |
|---|---:|---:|---:|---:|
| Tuned Ridge Regression (selected) | 1.457 | 2.733 | 69.05% | −7.35% |
| Baseline: rolling mean, 28 days | **1.439** | **2.698** | **68.19%** | −4.05% |
| Baseline: weekday mean, 4 weeks | 1.480 | 2.727 | 70.14% | n/a |
| Baseline: seasonal naive (same weekday last week, repeated) | 1.689 | 3.116 | 80.05% | n/a |
| Baseline: lag_28 | 1.749 | 3.340 | 82.89% | n/a |

- **Totals:** Ridge forecast 314,615 units against 339,561 actual units (bias −7.35%).
- **Daily totals:** WAPE 7.9% when the forecast is summed over all series for each day.
- **Zeros:** 41.9% of the actual rows are zero, which keeps item-level WAPE high for every model.
- **Honest reading:** Ridge beat seasonal naive and lag_28 clearly, but it **did not beat the 28-day rolling mean on this window**. The gap is under 1 WAPE point (69.05% vs 68.19%).
- **LightGBM and Polynomial Ridge** are not scored on this window, because they were not retrained.

**Bias by store (forecast vs actual):**

| CA_1 | CA_2 | CA_3 | CA_4 |
|---:|---:|---:|---:|
| −8.2% | −19.1% | +4.1% | −10.4% |

**Bias by department:**

| FOODS_1 | FOODS_2 | FOODS_3 |
|---:|---:|---:|
| −16.3% | −10.8% | −4.7% |

**WAPE by demand pattern, Ridge vs seasonal naive:**

| Demand pattern | Ridge | Seasonal naive |
|---|---:|---:|
| Smooth | 46.8% | 56.6% |
| Erratic | 70.0% | 83.2% |
| Intermittent | 97.6% | 108.1% |
| Lumpy | 94.1% | 112.1% |

Ridge is better than seasonal naive in every demand pattern.

**Limits of this evaluation:**
- **Prices** were carried forward from the last known week, so real price changes in the window are not captured.
- **SNAP and events** were rule-based (SNAP on days 1–10 of the month, recurring events only), not read from the real calendar.
- **Under-forecast:** the store and department bias above confirms the under-forecast already seen on the holdout, mostly in CA_2 and FOODS_1.

---

## Key caveats

These are covered in detail in `forecast_insights.md` §5.

- **Estimates, not guarantees:**
  - **Item level:** at item × store × day level the holdout WAPE is about 70%, because 44.5% of days have zero sales.
  - **Daily totals:** the error is about 6%.
  - **Future accuracy:** the 28-day future window was scored against its actual sales: WAPE 69.05%, bias −7.35%. See [Evaluation on actual sales](#evaluation-on-actual-sales-d_1914-d_1941-2016-04-25-to-2016-05-22).
- **Systematic under-forecast:**
  - **On the holdout:** −6.1% overall, **−18.7% for CA_2** and −10.7% for FOODS_2.
  - **Growth:** sales are up about 19% year-on-year, which 28-day-old features trail.
  - **Reading the forecast:** the −13.7% forecast drop for CA_2 is most likely model bias, not a real decline.
- **Inactive and stopped items:**
  - **No recent sales:** 250 series had no sales in the last 28 days. They are still forecast at 4,442 units in total.
  - **Sales stopped:** 34 series stopped selling in the last 14 days. They are forecast at 5,758 units that may not materialise.
  - **Tiny bases:** % change on tiny prior bases is meaningless (up to +27,764%), so the dashboard hides it below 10 units.
- **Future-input assumptions:** prices are held constant (no planned promotions), and moving holidays (Orthodox Easter, Pesach End) are not included.

---

## Using the saved model

`best_model.joblib` is a full scikit-learn pipeline (imputation, scaling, encoding and Ridge). It takes the feature columns listed in `feature_config.json`:

```python
import json, joblib, numpy as np, pandas as pd

cfg = json.load(open("feature_config.json"))
features = cfg["numeric_features"] + cfg["categorical_features"]
model = joblib.load("modeling_outputs/best_model.joblib")

df = pd.read_parquet("m5_features.parquet", filters=[("d_num", ">=", 1886)])  # final holdout rows
pred = np.clip(model.predict(df[features]), 0, None)  # demand cannot be negative
```

For future dates, use `forecast_pipeline.forecast()`, which builds the future features first.

---

## MLflow experiment tracking

Notebook 3, §15 logs every result **from the saved files, without retraining**, to experiment `M5_CA_FOODS_Modeling`:
- **Validation runs:** 13, one per model and fold. The Tuned Ridge run records `alpha = 1000`.
- **Final holdout runs:** 2, for Tuned Ridge and the baseline.
- **Tuned Ridge holdout run:** also stores its parameters plus `best_model.joblib`, the result files and the figures as artifacts.

```bash
.venv/bin/mlflow ui --backend-store-uri sqlite:///modeling_outputs/mlflow.db
```

**Portability:**
- **Storage:** MLflow 3.x no longer accepts the old `mlruns/` folder store, so tracking uses a SQLite file.
- **The problem:** MLflow stores artifact locations as **absolute paths**. After you unzip or move the project, metrics and parameters still show in the UI, but the artifact links (model, files, figures) point to the old location.
- **The fix:** run cell [1], cell [3] and §15 of notebook 3 once. §15 detects the move and rebuilds the tracking store in place from the saved files, in a few seconds and without retraining.

---

## Testing

```bash
.venv/bin/python -m pytest -q tests
```

`tests/test_project.py` runs 47 checks, which take about 30 seconds. None of them retrain a model or modify a saved file.
- **Forecast window:** 28 consecutive days starting the day after the data, d_1914–d_1941.
- **Forecast values:** exactly 28 valid, non-negative values for each of the 5,748 series, and totals that match the daily rows and the history.
- **Reproducibility:**
  - `forecast_pipeline.forecast()` reproduces the saved forecast exactly.
  - The saved model reproduces the saved holdout predictions exactly.
  - The holdout metrics come out as 1.4155 / 2.6965 / 69.93%.
- **Data layer:**
  - **Cascading filters:** checked for all 4 stores × 3 departments.
  - **Product helpers:** checked on sample items in every store × department.
  - **Edge cases:** the items listed above, plus a missing product.
- **Dashboard, run headless with Streamlit's test runner:**
  - **Pages:** every store × department page, with no errors.
  - **Charts and table:** both charts present, and the forecast table has exactly 28 rows.
  - **Labels:** the holdout metrics are labelled as holdout test, not future accuracy.
  - **Warnings:** each edge-case warning appears on the right item.
  - **Other controls:** the "n/a" handling, sorting and history-window options.

---

## Deliverables (assignment checklist)

| Deliverable | Where |
|---|---|
| Cleaned dataset | `m5_ca_foods_2013_2016.parquet` |
| Feature-engineering pipeline | `M5_Feature_Engineering.ipynb` (+ `m5_features.parquet`, `feature_config.json`) |
| Regression models | `M5_Modeling_and_Evaluation_New.ipynb`; selected model `modeling_outputs/best_model.joblib` |
| Model comparison | notebook 3 §9; `modeling_outputs/fold_model_comparison.csv`, `model_comparison_summary.csv` |
| Evaluation report | `evaluation_report.md` |
| Prediction visualizations | notebook 3 §11, §13b; `modeling_outputs/figures/`; `forecast_outputs/figures/`; dashboard |
| MLflow tracking | notebook 3 §15; `modeling_outputs/mlflow.db`, `mlartifacts/` |
| README | this file |
| 28-day future forecast | `forecast_pipeline.py` → `forecast_outputs/` |
| Forecast analysis & business insights | `M5_Forecast_Analysis.ipynb`, `forecast_insights.md` |
| Interactive dashboard | `app.py` + `dashboard_data.py` (`streamlit run app.py`) |
| Tests | `tests/test_project.py` |

Limitations and next steps are in `evaluation_report.md` §11–§12 and `forecast_insights.md` §5–§6.
