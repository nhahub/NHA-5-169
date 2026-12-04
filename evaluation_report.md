# Evaluation Report — Retail Demand Forecasting & Sales Prediction System

**Dataset:** M5 Forecasting – Accuracy (Walmart), California stores (CA_1–CA_4) × FOODS departments (FOODS_1–FOODS_3)
**Task:** predict daily unit sales per item × store, **28 days ahead**, using one direct global model
**Selected model:** Tuned Ridge Regression (alpha = 1000)

---

## 1. Summary

| | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| **Tuned Ridge Regression** (final holdout, d_1886–d_1913) | **1.4155** | **2.6965** | **69.93%** |
| Rolling-mean-28 baseline (same holdout) | 1.4450 | 2.8071 | 71.39% |
| Improvement over baseline | −2.0% | −3.9% | −1.46 pp |

- On the untouched 28-day holdout, Tuned Ridge beats the strongest simple baseline on all three metrics.
- LightGBM scored slightly better than Tuned Ridge on validation Fold B. We kept Ridge because it is simpler and easier to interpret.
- Item × store × day demand is very sparse: 44.5% of holdout rows are zero sales. That is why row-level WAPE is around 70%.
- Summed over all series per day, the error is much smaller: **6.1% WAPE on daily totals**. Almost all of it is one consistent under-forecast of about −6%.

---

## 2. Data and preprocessing (cleaned dataset)

Notebook: `M5_CA_Foods_Preprocessing.ipynb`. Output: `m5_ca_foods_2013_2016.parquet`

| Step | Decision | Result |
|---|---|---|
| Scope | CA stores × FOODS × 2013-01-01 to 2016-04-24 (d_704–d_1913) | 5,748 of 30,490 series (18.9%) |
| Reshape | wide → long (one row per item × store × day) | 6,955,080 rows |
| Merge | calendar (events, `snap_CA`) and weekly sell prices | — |
| Missing prices | A missing price means the item was not on sale yet, and no such row has sales > 0. These rows are dropped rather than imputed. | −826,399 rows (11.9%) → **6,128,681 rows** |
| Missing events | NaN → explicit `"None"` category | — |
| Validation | no duplicates, no negative sales, no missing values | passed |

Exploratory analysis (§9 of the notebook) showed four things:
- **Trend and seasonality:** an upward trend, a strong weekly pattern (weekends are highest) and a stable yearly pattern.
- **Store closures:** sales drop to zero every Dec 25 because the stores are closed.
- **Demand drivers:** SNAP days raise food sales, and price changes move demand.
- **Store and department mix:** store volumes differ a lot, and FOODS_3 dominates sales.

---

## 3. Feature-engineering pipeline

Notebook: `M5_Feature_Engineering.ipynb`. Outputs: `m5_features.parquet` (5,907,461 rows × 51 columns) and `feature_config.json`

**Key rule:** every feature built from past sales is **at least 28 days old**, so it is available for every day of a 28-day direct forecast. This prevents data leakage.

| Group | Features |
|---|---|
| Lags | `lag_28`, `lag_35`, `lag_42`, `lag_56`. Multiples of 7 keep the same weekday, which the autocorrelation analysis supports. |
| Rolling statistics | mean over 7, 28 and 56 days; std, max and zero-share over 28 days; computed on data shifted by 28 days |
| Weekday averages and momentum | `wd_mean_4`, `wd_mean_8`, `momentum_7_28` |
| Price | price, change vs 1 and 4 weeks ago, vs the 28-day average, vs the highest price so far, discount flag |
| Calendar and events | date parts, weekend, `is_christmas`, SNAP, days to/since an event, sin/cos for weekday and month |
| Product and store characteristics | `item_id`, `dept_id`, `store_id`, plus a series profile (`s_mean`, `s_std`, `s_zero_rate`, `s_mean_price`, `age_days`) computed only on days ≤ d_1829 |

**Outliers:** sales are capped per series at the 99.9th percentile, with a minimum cap of 5 units. The cap is computed on days up to d_1829 only, and the capped values feed the features only. 4,291 values (0.07%) were changed. The target `sales` is never altered. Dec 25 is masked inside the lag and rolling features.

**Missing values:**
- **Linear models:** the pipeline fills gaps with the median and adds "was missing" flags.
- **LightGBM:** gaps are left as NaN, which LightGBM handles natively.
- **Warm-up rows:** the first 56 days have no lag history, so these 221,220 rows were dropped.

**Scaling and encoding:** these are scikit-learn pipelines fitted on training rows only.
- **Linear and polynomial models:** `StandardScaler` on numeric features, and one-hot encoding for store, department, event type and weekday.
- **LightGBM:** no scaling, with native categorical features.

**Leakage tests:** two checks both pass. The first scrambles future sales and confirms no earlier feature changes. The second rebuilds `lag_28` independently and gets the same values. The step-by-step features are also reproduced exactly by the single function `build_features`.

---

## 4. Evaluation methodology

- **Time-based validation** with no random splits. Each fold trains on all days before its window and validates on the next 28 days:

| Fold | Validation window | Train rows | Validation rows | Use |
|---|---|---:|---:|---|
| A | d_1830–d_1857 | 5,424,653 | 160,920 | model comparison, Ridge alpha tuning |
| B | d_1858–d_1885 | 5,585,573 | 160,944 | model comparison, model selection, residual analysis |
| Final holdout | d_1886–d_1913 (2016-03-28 to 2016-04-24) | 5,746,517 | 160,944 | one-time final evaluation |

- **Metrics:**
  - **MAE:** the average error in units.
  - **RMSE:** like MAE, but large errors count more.
  - **WAPE:** total absolute error ÷ total actual sales.
  - MAPE is not used because the data contains many zero-sales days.
- **Non-negative predictions:** all predictions are clipped at 0.

---

## 5. Models compared

Notebook: `M5_Modeling_and_Evaluation_New.ipynb` §5–§9

| Approach | Model | Setup |
|---|---|---|
| Baselines | `lag_28`, weekday mean (4 weeks), rolling mean (28 days) | the feature value is used directly as the forecast |
| Linear regression | Ridge (alpha = 10) | 38 numeric + 4 one-hot categorical inputs, trained on a 300,000-row random sample |
| Polynomial regression | Ridge on degree-2 terms of 6 key features + one-hot categoricals | 100,000-row training sample |
| Gradient boosting | LightGBM (learning rate 0.05, 63 leaves, early stopping) | full training set, best iteration 232 (fold A) and 279 (fold B) |
| Tuned linear regression | Ridge, alpha ∈ {0.1, 1, 10, 100, 1000} chosen on Fold A by lowest WAPE → **alpha = 1000** | same 300,000-row sample |

Ridge with a small alpha is effectively plain Linear Regression. The feature-engineering smoke test fit an unregularised `LinearRegression` on Fold A and got the same accuracy: MAE 1.379, RMSE 2.694.

---

## 6. Model comparison (validation folds)

Source: `modeling_outputs/fold_model_comparison.csv`, `model_comparison_summary.csv`

| Model | MAE A | MAE B | RMSE A | RMSE B | WAPE A | WAPE B | mean WAPE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ridge Regression (alpha = 10) | 1.3794 | 1.4168 | 2.6939 | 2.8336 | 0.6980 | 0.7057 | 0.7018 |
| LightGBM | 1.3921 | **1.4139** | 2.7492 | **2.7769** | 0.7044 | **0.7043** | 0.7043 |
| Polynomial Ridge (degree 2) | 1.4166 | 1.4466 | 2.6980 | 2.8778 | 0.7168 | 0.7206 | 0.7187 |
| Baseline — rolling mean 28 | 1.4200 | 1.4560 | 2.9867 | 3.0136 | 0.7185 | 0.7253 | 0.7219 |
| Baseline — weekday mean 4 | 1.4574 | 1.4843 | 2.9563 | 3.0140 | 0.7374 | 0.7394 | 0.7384 |
| Baseline — lag_28 | 1.6486 | 1.7101 | 3.3281 | 3.5452 | 0.8342 | 0.8519 | 0.8430 |
| **Tuned Ridge (alpha = 1000)** | — | 1.4157 | — | 2.8321 | — | 0.7052 | (Fold B only) |

Tuned Ridge is reported on Fold B only, because Fold A was used to choose its alpha.

**Observations:**
- All three regression approaches beat every baseline. Polynomial Ridge was the weakest of the three; the extra non-linear terms did not help.
- Linear models and LightGBM are almost tied. On Fold B the three candidates are within 0.003 MAE and 0.15 pp WAPE, with LightGBM ahead on all three metrics.
- Tuning alpha changed almost nothing (Fold A WAPE went from 0.6980 to 0.6975). The large alpha mainly stabilises a model whose sales-history inputs are strongly correlated.

**Model selection:** we chose Tuned Ridge for the final evaluation because it performs about the same as LightGBM while being simpler and easier to interpret. This was a deliberate trade-off. It does **not** show that Ridge is more accurate than LightGBM.

---

## 7. Final holdout evaluation

Source: `modeling_outputs/final_holdout_comparison.csv`, `final_holdout_predictions.parquet`

The model was trained on a 300,000-row sample of all data before d_1886, then evaluated **once** on the 160,944 holdout rows.

| Model | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| **Tuned Ridge Regression** | **1.4155** | **2.6965** | **0.6993** |
| Baseline — rolling mean 28 | 1.4450 | 2.8071 | 0.7139 |

The holdout scores are in line with the Fold B scores (MAE 1.4157 vs 1.4155), so the model generalises consistently. LightGBM was not evaluated on the holdout, so the two cannot be compared on this period.

---

## 8. Residual analysis (Tuned Ridge, Fold B)

Notebook §11 shows three plots: actual vs predicted, the residual distribution, and residual vs predicted. Residual = actual − predicted.

| Error by store | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| CA_1 | 1.4741 | 2.7748 | 0.7105 |
| CA_2 | 1.4026 | 2.6469 | 0.7418 |
| CA_3 | 1.7966 | 3.8059 | 0.6265 |
| CA_4 | 0.9895 | 1.7006 | 0.8267 |

| Error by department | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| FOODS_1 | 1.4184 | 2.5454 | 0.8467 |
| FOODS_2 | 1.0556 | 1.7653 | 0.8230 |
| FOODS_3 | 1.5891 | 3.2859 | 0.6499 |

| Actual sales on the day | 0 | 1 | 2–5 | 6–20 | 20+ |
|---|---:|---:|---:|---:|---:|
| MAE | 0.88 | 0.71 | 1.57 | 4.32 | 13.36 |
| WAPE | — | 0.71 | 0.54 | 0.46 | 0.38 |

**Findings:**
- **Error grows with volume.** Absolute error rises with sales volume and residual spread widens as predictions grow (heteroscedasticity). The model under-predicts high-demand days.
- **Relative error is worst on slow sellers.** WAPE falls as volume grows, so low-volume rows are hardest relative to their size. This is why CA_4 (the smallest store) and FOODS_1/FOODS_2 have the highest WAPE.
- **Absolute error is highest for the biggest store and department.** CA_3 and FOODS_3 have the highest MAE and RMSE simply because they sell the most.
- **Slight overall under-prediction:** the mean residual is +0.12 units per row (+0.124 on the holdout).

---

## 9. Holdout prediction visualizations

Notebook §13b. Figures saved in `modeling_outputs/figures/`. Both use the saved holdout predictions, so nothing was retrained.

![Total daily actual vs predicted sales](modeling_outputs/figures/holdout_daily_total_actual_vs_pred.png)

![Per-store daily actual vs predicted sales](modeling_outputs/figures/holdout_store_actual_vs_pred.png)

| Store | Actual units | Predicted units | Bias | WAPE |
|---|---:|---:|---:|---:|
| CA_1 | 84,668 | 80,967 | −4.4% | 69.1% |
| CA_2 | 81,730 | 66,440 | **−18.7%** | 70.1% |
| CA_3 | 111,045 | 113,816 | +2.5% | 64.5% |
| CA_4 | 48,351 | 44,609 | −7.7% | 83.4% |
| **All** | 325,794 | 305,833 | **−6.1%** | 69.9% |

**Insights:**
- **Weekly pattern:** the model follows the weekly cycle closely, and predicted peaks and troughs line up with the actual weekends.
- **Constant under-forecast:** total predictions were below actual on **27 of 28 days**. The daily-total WAPE (6.1%) is almost the same as the total bias (−6.1%), so the aggregate error is a level shift, not a timing problem.
- **Same relative gap all week:** the gap is about the same on weekends (−6.3%) and weekdays (−6.0%). It only looks bigger at weekend peaks because volumes are higher there.
- **CA_2 accounts for most of the shortfall:** it was under-predicted every day, by −18.7% overall (15,290 of the 19,961 missing units). A likely cause is a recent jump in CA_2's sales that the 28-day-old lag features had not yet captured. We have not confirmed this.
- **CA_3 is slightly over-predicted,** mainly on weekdays.
- **CA_4 has the highest relative error,** consistent with its low volumes in the residual analysis.
- **FOODS_2 is the most under-predicted department** (−10.7%), then FOODS_3 (−6.2%). FOODS_1 is close to unbiased (+2.0%).

**Business reading:**
- **Planning totals:** daily totals are forecast within about 6%, which is usable for store-level replenishment.
- **Stock risk:** the consistent under-forecast (CA_2 above all) is a stock-out risk. A simple per-store bias correction or a more recent level feature would address it.
- **Single-item forecasts:** individual item-day forecasts are rough (WAPE about 70%) because demand is sparse. They are better used for aggregate planning than for single-item, single-day decisions.

---

## 10. Experiment tracking (MLflow)

Notebook §15. Store: `modeling_outputs/mlflow.db` (SQLite). Artifacts: `modeling_outputs/mlartifacts/`

Experiment `M5_CA_FOODS_Modeling` holds 15 runs, logged from the saved results without retraining:
- **13 validation runs:** one per model and fold, each with model, fold and horizon parameters and MAE, RMSE and WAPE metrics. The Tuned Ridge run is tagged `alpha = 1000`.
- **2 final holdout runs:** Tuned Ridge and the rolling-mean baseline.
- **The selected Tuned Ridge run** also records:
  - **Parameters:** alpha, solver, alpha grid, selection rule, training sample size and feature count.
  - **Artifacts:** `best_model.joblib`, all result CSVs, the predictions, the run config and the holdout figures.

To view the runs:
`mlflow ui --backend-store-uri sqlite:///modeling_outputs/mlflow.db`

---

## 11. Limitations

- **Sparse demand:** row-level WAPE is high (about 70%) because 44.5% of holdout rows are zero.
- **High-demand days:** these are under-predicted, and errors grow with volume.
- **Persistent store bias:** a level change (CA_2) is not picked up quickly, because every sales feature must be at least 28 days old.
- **Training sample:** linear and polynomial models were trained on a 300,000 / 100,000-row random sample to limit runtime and memory.
- **LightGBM early stopping:** LightGBM used each validation fold for early stopping, so its fold scores may be slightly optimistic.
- **Exact Tuned Ridge scores:** the Fold B metrics for Tuned Ridge are kept to 4 decimals.
- **Metric choice:** we report row-level MAE, RMSE and WAPE, not the official hierarchical M5 metric (WRMSSE).
- **Price assumption:** the price features assume the retailer's planned prices for the next 28 days are known.

---

## 12. Conclusion

We built a leakage-safe pipeline for 28-day direct forecasting on the M5 CA FOODS subset, covering cleaning, feature engineering and validation. We compared linear, polynomial and gradient-boosting regression against three simple baselines.

- **Best performers:** linear Ridge and LightGBM performed almost the same, and both clearly beat the baselines. Polynomial terms did not help.
- **Final model:** Tuned Ridge (alpha = 1000) was evaluated once on the final 28-day holdout. It reached MAE 1.4155, RMSE 2.6965 and WAPE 69.93%, beating the rolling-mean baseline on every metric.
- **Aggregate accuracy:** daily totals are forecast within about 6%. The main remaining error is a consistent under-forecast, concentrated in CA_2 and on high-demand days.
- **Future work:** the most useful next steps are a bias or level correction per store, and better handling of high-volume items.

---

### Deliverable map

| Deliverable | Location |
|---|---|
| Cleaned dataset | `m5_ca_foods_2013_2016.parquet` |
| Feature-engineering pipeline | `M5_Feature_Engineering.ipynb`, `m5_features.parquet`, `feature_config.json` |
| Regression models and comparison | `M5_Modeling_and_Evaluation_New.ipynb`, `modeling_outputs/*.csv` |
| Selected model | `modeling_outputs/best_model.joblib` |
| Prediction visualizations | `modeling_outputs/figures/` |
| MLflow tracking | `modeling_outputs/mlflow.db`, `modeling_outputs/mlartifacts/` |
| Evaluation report | `evaluation_report.md` (this file) |
