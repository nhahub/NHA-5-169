"""Data helpers for the Streamlit dashboard (no UI code here).

Everything is read from files that already exist; nothing is trained or re-forecast:
- forecast_outputs/  : 28-day forecast made by forecast_pipeline.py
- m5_ca_foods_2013_2016.parquet : sales history
- modeling_outputs/  : saved model and holdout test results
"""
import json

import joblib
import numpy as np
import pandas as pd

from forecast_pipeline import FORECAST_DIR, MODEL_PATH, RAW_PATH, ROOT, SERIES_KEY

HOLDOUT_PRED_PATH = ROOT / "modeling_outputs" / "final_holdout_predictions.parquet"
HOLDOUT_METRICS_PATH = ROOT / "modeling_outputs" / "final_holdout_comparison.csv"

# Edge-case rules (same definitions as M5_Forecast_Analysis.ipynb)
STOP_RECENT_DAYS = 14          # "sales stopped": zero units in the last 14 days ...
STOP_PRIOR_DAYS = 28           # ... after selling >= 1 unit/day in the 28 days before
MIN_HISTORY_DAYS = 84          # the features of the last forecast day look back 84 days
MIN_BASE_FOR_PCT = 10          # below this many units in the last 28 days, % change is not meaningful


# ---------------------------------------------------------------------------
# Loading (the app wraps these in st.cache_data / st.cache_resource)
# ---------------------------------------------------------------------------
def load_forecast_daily():
    df = pd.read_parquet(FORECAST_DIR / "future_forecast_daily.parquet")
    df["event_name_1"] = df["event_name_1"].astype(str)
    return df


def load_forecast_totals():
    return pd.read_csv(FORECAST_DIR / "future_forecast_totals.csv")


def load_metadata():
    return json.loads((FORECAST_DIR / "forecast_metadata.json").read_text())


def load_history():
    cols = SERIES_KEY + ["date", "sales", "sell_price"]
    return pd.read_parquet(RAW_PATH, columns=cols)


def load_holdout_predictions():
    return pd.read_parquet(HOLDOUT_PRED_PATH)


def load_holdout_metrics():
    return pd.read_csv(HOLDOUT_METRICS_PATH)


def load_model():
    return joblib.load(MODEL_PATH)


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------
def store_options(totals):
    return sorted(totals["store_id"].unique())


def dept_options(totals, store):
    return sorted(totals.loc[totals["store_id"] == store, "dept_id"].unique())


def product_options(totals, store, dept):
    sel = totals[(totals["store_id"] == store) & (totals["dept_id"] == dept)]
    return sorted(sel["item_id"].unique())


# ---------------------------------------------------------------------------
# One product
# ---------------------------------------------------------------------------
def _select(df, store, item):
    # works for both string and categorical id columns (no conversion of the large history table)
    return df[(df["store_id"] == store) & (df["item_id"] == item)]


def product_history(history, store, item):
    """Daily history for one item-store series, from its first available day, sorted by date."""
    h = _select(history, store, item)[["date", "sales", "sell_price"]]
    return h.sort_values("date").reset_index(drop=True)


def product_forecast(daily, store, item):
    cols = ["date", "weekday", "horizon_day", "event_name_1", "snap", "sell_price", "predicted_sales"]
    return _select(daily, store, item)[cols].sort_values("date").reset_index(drop=True)


def product_totals(totals, store, item):
    row = _select(totals, store, item)
    return None if row.empty else row.iloc[0]


def product_status(hist, totals_row, last_date):
    """Flags and plain-language messages for one product. Returns a dict."""
    status = {"n_history_days": len(hist), "first_date": None, "messages": []}
    if hist.empty:
        status["messages"].append(("error", "No sales history is available for this product in this store."))
        return status
    status["first_date"] = hist["date"].min()

    s = hist.set_index("date")["sales"]
    recent = s[s.index > last_date - pd.Timedelta(days=STOP_RECENT_DAYS)].sum()
    prior_start = last_date - pd.Timedelta(days=STOP_RECENT_DAYS + STOP_PRIOR_DAYS - 1)
    prior = s[(s.index >= prior_start) & (s.index <= last_date - pd.Timedelta(days=STOP_RECENT_DAYS))].sum()
    status["sales_stopped"] = bool(recent == 0 and prior >= STOP_PRIOR_DAYS)
    status["limited_history"] = bool(totals_row is not None and totals_row["limited_history"])
    status["no_sales_last_28d"] = bool(totals_row is not None and totals_row["no_sales_last_28d"])
    status["short_history"] = len(hist) < MIN_HISTORY_DAYS

    if status["short_history"]:
        status["messages"].append(("warning",
            f"Insufficient history: only {len(hist)} days of sales (the model's features look back "
            f"{MIN_HISTORY_DAYS} days). Treat this forecast with extra caution."))
    if status["limited_history"]:
        status["messages"].append(("warning",
            "Limited history: this product launched after the model's statistics cut-off (d_1829), so its "
            "long-run sales profile is unknown and was filled with typical values. The forecast is less reliable."))
    if status["no_sales_last_28d"]:
        status["messages"].append(("warning",
            "No sales in the last 28 days. The forecast comes from older history and the item's long-run "
            "profile; check whether the product is still stocked or listed."))
    elif status["sales_stopped"]:
        status["messages"].append(("warning",
            f"Sales stopped recently: zero units in the last {STOP_RECENT_DAYS} days after selling "
            f"{int(prior)} units in the {STOP_PRIOR_DAYS} days before (possible stock-out or delisting). "
            "The model only sees sales at least 28 days old, so its forecast may be too high."))
    return status


def change_vs_last_28d(totals_row):
    """% change of the 28-day forecast vs the last 28 days, or None when the base is too small."""
    if totals_row is None or totals_row["last_28d_actual_units"] < MIN_BASE_FOR_PCT:
        return None
    return float(totals_row["change_vs_last_28d_pct"])


# ---------------------------------------------------------------------------
# Holdout test metrics (accuracy of the model on known data, d_1886-d_1913)
# ---------------------------------------------------------------------------
def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if len(y_true) == 0:
        return {"MAE": None, "RMSE": None, "WAPE": None}
    err = y_true - y_pred
    total = y_true.sum()
    return {"MAE": float(np.abs(err).mean()), "RMSE": float(np.sqrt((err ** 2).mean())),
            "WAPE": float(np.abs(err).sum() / total) if total > 0 else None}


def holdout_metrics(holdout, store=None, item=None):
    h = holdout
    if store is not None:
        h = h[h["store_id"] == store]
    if item is not None:
        h = h[h["item_id"] == item]
    return {**metrics(h["sales"], h["prediction"]), "n_rows": len(h)}
