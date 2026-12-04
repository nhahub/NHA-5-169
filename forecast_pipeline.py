"""28-day future forecast for M5 CA FOODS, using the saved Tuned Ridge model (no retraining).

Data and forecast logic only (no UI); the Streamlit app imports from here.

How a forecast is made
----------------------
1. Take the cleaned history (m5_ca_foods_2013_2016.parquet) up to a cutoff day (default: the last day).
2. Append 28 future rows per item-store series (sales unknown). Future inputs use only information
   available at the cutoff ("Option A"):
     - price: each series' last known price, carried forward;
     - SNAP: CA rule, day of month 1-10 (holds for every historical day);
     - events: recurring events seen every year in the history (Cinco De Mayo, Mother's day, MemorialDay);
     - date parts: pure calendar arithmetic.
3. Build features with the exact functions of M5_Feature_Engineering.ipynb (copied below unchanged,
   except an optional extra_event_days argument). Every sales-based feature of a target day t uses
   sales from day t-28 or earlier, so all 28 future days only need sales up to the cutoff.
4. Predict with modeling_outputs/best_model.joblib and clip at 0.

Run `python forecast_pipeline.py` to check feature parity, backtest the Option A assumptions
on the final holdout, and write the forecast files to forecast_outputs/.
"""
import json
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW_PATH = ROOT / "m5_ca_foods_2013_2016.parquet"
FEATURES_PATH = ROOT / "m5_features.parquet"
CONFIG_PATH = ROOT / "feature_config.json"
MODEL_PATH = ROOT / "modeling_outputs" / "best_model.joblib"
HOLDOUT_METRICS_PATH = ROOT / "modeling_outputs" / "final_holdout_comparison.csv"
FORECAST_DIR = ROOT / "forecast_outputs"

# Expected and harmless, as in the notebook: NaN-aware means over windows with no data yet
# (new items, warm-up days), and the all-empty sales column of the future rows.
warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="Degrees of freedom <= 0")
warnings.filterwarnings("ignore", message="All-NaN slice encountered")
warnings.filterwarnings("ignore", message="invalid value encountered in divide")   # 0/0 in momentum, set to NaN
warnings.filterwarnings("ignore", category=FutureWarning, message=".*concatenation with empty or all-NA entries.*")

CONFIG = json.loads(CONFIG_PATH.read_text())
FEATURES = CONFIG["numeric_features"] + CONFIG["categorical_features"]
SERIES_KEY = ["store_id", "dept_id", "item_id"]

# ---------------------------------------------------------------------------
# Settings of M5_Feature_Engineering.ipynb (cell 4). Values stored in feature_config.json
# are read from it; the others are copied unchanged from the notebook.
# ---------------------------------------------------------------------------
HORIZON = int(CONFIG["horizon"])
LAGS = list(CONFIG["lags"])
STATS_END_D = int(CONFIG["stats_end_d"])
WARMUP_DAYS = int(CONFIG["warmup_days"])
CLIP_QUANTILE = 0.999
MIN_CAP = 5
MASK_CHRISTMAS = True
DISCOUNT_THRESHOLD = 0.97
EVENT_CAP = 30
assert min(LAGS) >= HORIZON, "A lag shorter than the horizon would leak future information"


# ---------------------------------------------------------------------------
# Feature functions copied from M5_Feature_Engineering.ipynb (cells 8, 13, 20, 23, 26, 29, 56).
# Only change: calendar_features/build_features accept extra_event_days (known event days
# outside the table, e.g. an event just after the forecast window).
# ---------------------------------------------------------------------------
def make_index(df, d_min=None):
    # Sort, give each (store, item) series an integer id and each date a day index starting at 0.
    df = df.sort_values(["store_id", "item_id", "date"]).reset_index(drop=True)
    df["sid"] = df.groupby(["store_id", "item_id"], observed=True).ngroup().astype("int32")
    if d_min is None:
        d_min = int(df["d_num"].min())
    df["day"] = (df["d_num"].astype("int32") - d_min).astype("int32")
    return df, d_min


def to_matrix(df, col, n_series, n_days):
    M = np.full((n_series, n_days), np.nan, dtype=np.float32)
    M[df["sid"].to_numpy(), df["day"].to_numpy()] = df[col].to_numpy(dtype=np.float32)
    return M


def shift_days(M, k):
    # value of day t-k placed at day t (k >= 0). Early days become NaN.
    out = np.full_like(M, np.nan)
    if k == 0:
        return M.copy()
    out[:, k:] = M[:, :-k]
    return out


def roll(M, window, stat, min_periods):
    # rolling statistic along the day axis (NaN-aware).
    r = pd.DataFrame(M.T).rolling(window, min_periods=min_periods)
    return getattr(r, stat)().to_numpy(dtype=np.float32).T


def compute_caps(S, n_stats_days, q=CLIP_QUANTILE, min_cap=MIN_CAP):
    cap = np.nanquantile(S[:, :n_stats_days], q, axis=1)
    cap = np.where(np.isnan(cap), np.nanmedian(cap), cap)         # series with no history before the cutoff
    return np.maximum(np.ceil(cap), min_cap).astype(np.float32)


def sales_feature_matrices(F):
    # Returns {feature_name: matrix}. Uses only values at least HORIZON days old.
    out = {}
    for k in LAGS:
        out[f"lag_{k}"] = shift_days(F, k)

    base = shift_days(F, HORIZON)                         # history as known 28 days earlier
    out["roll_mean_7"] = roll(base, 7, "mean", 3)
    out["roll_mean_28"] = roll(base, 28, "mean", 7)
    out["roll_mean_56"] = roll(base, 56, "mean", 14)
    out["roll_std_28"] = roll(base, 28, "std", 7)
    out["roll_max_28"] = roll(base, 28, "max", 7)
    zero = np.where(np.isnan(base), np.nan, (base == 0).astype(np.float32))
    out["roll_zero_frac_28"] = roll(zero, 28, "mean", 7)

    # same weekday, last 4 and last 8 weeks (lags 28,35,... are all weekday-aligned)
    out["wd_mean_4"] = np.nanmean(np.stack([shift_days(F, k) for k in (28, 35, 42, 49)]), axis=0).astype(np.float32)
    out["wd_mean_8"] = np.nanmean(np.stack([shift_days(F, k) for k in range(28, 85, 7)]), axis=0).astype(np.float32)

    m7, m28 = out["roll_mean_7"], out["roll_mean_28"]
    out["momentum_7_28"] = np.where(m28 > 0, m7 / m28, np.nan).astype(np.float32)
    return out


def add_matrix_features(df, mats):
    sid, day = df["sid"].to_numpy(), df["day"].to_numpy()
    for name, M in mats.items():
        df[name] = M[sid, day].astype("float32")
    return df


def price_feature_matrices(P):
    out = {}
    out["price_chg_7"] = (P / shift_days(P, 7) - 1).astype(np.float32)
    out["price_chg_28"] = (P / shift_days(P, 28) - 1).astype(np.float32)
    out["price_vs_avg28"] = (P / roll(shift_days(P, 1), 28, "mean", 7) - 1).astype(np.float32)
    running_max = pd.DataFrame(P.T).cummax().to_numpy(dtype=np.float32).T
    out["price_vs_max"] = (P / running_max).astype(np.float32)
    return out


def calendar_features(df, dates, extra_event_days=None):
    n_days = len(dates)
    arange = np.arange(n_days)
    cal = pd.DataFrame(index=arange)
    cal["dom"] = dates.day.astype("int8")
    cal["woy"] = dates.isocalendar().week.to_numpy().astype("int8")
    cal["doy"] = dates.dayofyear.astype("int16")
    cal["is_weekend"] = (dates.dayofweek >= 5).astype("int8")
    cal["is_month_start"] = dates.is_month_start.astype("int8")
    cal["is_month_end"] = dates.is_month_end.astype("int8")
    cal["is_christmas"] = ((dates.month == 12) & (dates.day == 25)).astype("int8")

    ev_days = np.sort(df.loc[df["event_type_1"].astype(str) != "None", "day"].unique())
    if extra_event_days is not None and len(extra_event_days):
        ev_days = np.union1d(ev_days, np.asarray(extra_event_days))
    if len(ev_days):
        nxt = np.searchsorted(ev_days, arange, side="left")
        to_next = np.where(nxt < len(ev_days), ev_days[np.minimum(nxt, len(ev_days) - 1)] - arange, EVENT_CAP)
        prv = np.searchsorted(ev_days, arange, side="right") - 1
        since = np.where(prv >= 0, arange - ev_days[np.maximum(prv, 0)], EVENT_CAP)
    else:
        to_next = since = np.full(n_days, EVENT_CAP)
    cal["days_to_next_event"] = np.minimum(to_next, EVENT_CAP).astype("int8")
    cal["days_since_event"] = np.minimum(since, EVENT_CAP).astype("int8")

    day = df["day"].to_numpy()
    for c in cal.columns:
        df[c] = cal[c].to_numpy()[day]

    # cyclical encodings (wday is the M5 weekday number 1..7, month is 1..12)
    df["wday_sin"] = np.sin(2 * np.pi * df["wday"].astype("float32") / 7).astype("float32")
    df["wday_cos"] = np.cos(2 * np.pi * df["wday"].astype("float32") / 7).astype("float32")
    df["month_sin"] = np.sin(2 * np.pi * df["month"].astype("float32") / 12).astype("float32")
    df["month_cos"] = np.cos(2 * np.pi * df["month"].astype("float32") / 12).astype("float32")
    return df


def static_features(df, F, P, n_stats_days):
    Fk, Pk = F[:, :n_stats_days], P[:, :n_stats_days]
    zero = np.where(np.isnan(Fk), np.nan, (Fk == 0).astype(np.float32))
    prof = {
        "s_mean": np.nanmean(Fk, axis=1),
        "s_std": np.nanstd(Fk, axis=1),
        "s_zero_rate": np.nanmean(zero, axis=1),
        "s_mean_price": np.nanmean(Pk, axis=1),
    }
    sid = df["sid"].to_numpy()
    for name, v in prof.items():
        df[name] = v.astype("float32")[sid]
    first_day = np.argmax(np.isfinite(P), axis=1)                 # first day with a price
    df["age_days"] = (df["day"].to_numpy() - first_day[sid]).astype("int16")
    return df


def build_features(raw_df, d_min=None, stats_end_d=STATS_END_D, extra_event_days=None):
    d, d0 = make_index(raw_df, d_min)
    ns, nd = int(d["sid"].nunique()), int(d["day"].max()) + 1
    dts = pd.date_range(d["date"].min(), periods=nd)
    S_ = to_matrix(d, "sales", ns, nd); P_ = to_matrix(d, "sell_price", ns, nd)
    k = stats_end_d - d0 + 1
    cap_ = compute_caps(S_, k)
    F_ = np.minimum(S_, cap_[:, None])
    if MASK_CHRISTMAS:
        F_[:, np.where((dts.month == 12) & (dts.day == 25))[0]] = np.nan
    d = add_matrix_features(d, sales_feature_matrices(F_))
    pm = price_feature_matrices(P_)
    d = add_matrix_features(d, pm)
    d["on_discount"] = (d["price_vs_max"] < DISCOUNT_THRESHOLD).astype("int8")
    extra = None if extra_event_days is None else np.asarray(extra_event_days) - d0
    d = calendar_features(d, dts, extra)
    d = static_features(d, F_, P_, k)
    return d[d["day"] >= WARMUP_DAYS].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Future inputs (Option A: only information known at the cutoff)
# ---------------------------------------------------------------------------
def m5_wday(dates):
    """M5 weekday number: Saturday=1, Sunday=2, ..., Friday=7 (checked against the data)."""
    return ((dates.dayofweek + 2) % 7 + 1).astype("int8")


def recurring_events(dates):
    """Events that occur on the same rule every year in the history (event_name_1, event_type_1)."""
    names, types = [], []
    for d in dates:
        if d.month == 5 and d.day == 5:
            names.append("Cinco De Mayo"); types.append("Cultural")
        elif d.month == 5 and d.dayofweek == 6 and 8 <= d.day <= 14:      # 2nd Sunday of May
            names.append("Mother's day"); types.append("Cultural")
        elif d.month == 5 and d.dayofweek == 0 and d.day >= 25:           # last Monday of May
            names.append("MemorialDay"); types.append("National")
        else:
            names.append("None"); types.append("None")
    return names, types


def load_history(cutoff_d=None):
    raw = pd.read_parquet(RAW_PATH)
    if cutoff_d is not None:
        raw = raw[raw["d_num"] <= cutoff_d].reset_index(drop=True)
    return raw


def make_future_rows(hist, horizon=HORIZON):
    """28 future rows for every series that is on sale on the last historical day."""
    last_d = int(hist["d_num"].max())
    last_date = hist.loc[hist["d_num"] == last_d, "date"].iloc[0]
    dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon)
    d_nums = np.arange(last_d + 1, last_d + horizon + 1, dtype="int16")

    last_rows = hist[hist["d_num"] == last_d][SERIES_KEY + ["sell_price"]].reset_index(drop=True)
    n_s = len(last_rows)
    ev_name, ev_type = recurring_events(dates)

    fut = pd.DataFrame({
        "item_id": np.repeat(last_rows["item_id"].astype(str).to_numpy(), horizon),
        "dept_id": np.repeat(last_rows["dept_id"].astype(str).to_numpy(), horizon),
        "store_id": np.repeat(last_rows["store_id"].astype(str).to_numpy(), horizon),
        "date": np.tile(dates.to_numpy(), n_s),
        "d_num": np.tile(d_nums, n_s),
        "wday": np.tile(m5_wday(dates).to_numpy(), n_s),
        "month": np.tile(dates.month.to_numpy().astype("int8"), n_s),
        "year": np.tile(dates.year.to_numpy().astype("int16"), n_s),
        "event_name_1": np.tile(ev_name, n_s),
        "event_type_1": np.tile(ev_type, n_s),
        "snap": np.tile((dates.day <= 10).astype("int8"), n_s),
        "sell_price": np.repeat(last_rows["sell_price"].to_numpy(dtype="float32"), horizon),  # carried forward
        "sales": np.nan,
        "revenue": np.nan,
    })
    for col in ["item_id", "dept_id", "store_id", "event_name_1", "event_type_1"]:
        fut[col] = pd.Categorical(fut[col], categories=hist[col].cat.categories)
    return fut, dates


def known_event_days_after(last_date, horizon=HORIZON):
    """d_num of recurring events after the forecast window, within EVENT_CAP days (for days_to_next_event)."""
    start = last_date + pd.Timedelta(days=horizon + 1)
    dates = pd.date_range(start, periods=EVENT_CAP)
    _, types = recurring_events(dates)
    first_d = (start - last_date).days
    return [first_d + i for i, t in enumerate(types) if t != "None"]


def forecast(cutoff_d=None, model=None):
    """Forecast the HORIZON days after cutoff_d (default: last day in the data). Returns (rows, features)."""
    hist = load_history(cutoff_d)
    last_d = int(hist["d_num"].max())
    last_date = hist.loc[hist["d_num"] == last_d, "date"].iloc[0]
    fut, dates = make_future_rows(hist)
    extra = [last_d + k for k in known_event_days_after(last_date)]

    combined = pd.concat([hist, fut], ignore_index=True)
    for col in ["item_id", "dept_id", "store_id", "event_name_1", "event_type_1"]:
        combined[col] = pd.Categorical(combined[col].astype(str), categories=hist[col].cat.categories)
    feats = build_features(combined, extra_event_days=extra)
    feats = feats[feats["d_num"] > last_d].reset_index(drop=True)

    model = model or joblib.load(MODEL_PATH)
    pred = np.clip(model.predict(feats[FEATURES]), 0, None)

    out = feats[["store_id", "dept_id", "item_id", "date", "d_num", "wday", "event_name_1", "snap", "sell_price"]].copy()
    out["horizon_day"] = (out["d_num"] - last_d).astype("int8")
    out["weekday"] = out["date"].dt.day_name()
    out["predicted_sales"] = pred
    return out, feats


def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.clip(np.asarray(y_pred, float), 0, None)
    err = y_true - y_pred
    return {"MAE": float(np.abs(err).mean()), "RMSE": float(np.sqrt((err ** 2).mean())),
            "WAPE": float(np.abs(err).sum() / y_true.sum())}


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def check_feature_parity():
    """Rebuild the full feature table from the cleaned data and compare with m5_features.parquet."""
    rebuilt = build_features(load_history())
    saved = pd.read_parquet(FEATURES_PATH)
    key = ["store_id", "item_id", "d_num"]
    a = rebuilt.sort_values(key).reset_index(drop=True)
    b = saved.sort_values(key).reset_index(drop=True)
    assert len(a) == len(b), f"row count differs: {len(a)} vs {len(b)}"
    assert (a[key].astype(str).to_numpy() == b[key].astype(str).to_numpy()).all(), "row keys differ"
    worst = {}
    for col in CONFIG["numeric_features"]:
        x, y = a[col].to_numpy(np.float64), b[col].to_numpy(np.float64)
        same_nan = np.array_equal(np.isnan(x), np.isnan(y))
        diff = float(np.nanmax(np.abs(x - y))) if np.isfinite(x).any() else 0.0
        worst[col] = diff if same_nan else float("inf")
    for col in CONFIG["categorical_features"]:
        worst[col] = 0.0 if (a[col].astype(str).to_numpy() == b[col].astype(str).to_numpy()).all() else float("inf")
    return len(a), worst


def backtest_holdout(model):
    """Option A forecast from cutoff d_1885 (data the saved model was trained on) vs actual d_1886-d_1913."""
    start, end = CONFIG["folds"]["final"]
    pred, _ = forecast(cutoff_d=start - 1, model=model)
    actual = pd.read_parquet(RAW_PATH, columns=["store_id", "item_id", "d_num", "sales"],
                             filters=[("d_num", ">=", start), ("d_num", "<=", end)])
    key = ["store_id", "item_id", "d_num"]
    pred = pred.assign(store_id=pred["store_id"].astype(str), item_id=pred["item_id"].astype(str))
    actual = actual.assign(store_id=actual["store_id"].astype(str), item_id=actual["item_id"].astype(str))
    m = pred.merge(actual, on=key, how="inner")
    return len(pred), len(m), metrics(m["sales"], m["predicted_sales"])


def main():
    FORECAST_DIR.mkdir(exist_ok=True)
    model = joblib.load(MODEL_PATH)

    print("1) Feature parity with m5_features.parquet ...")
    n_rows, worst = check_feature_parity()
    bad = {k: v for k, v in worst.items() if v > 1e-4}
    print(f"   {n_rows:,} rows, {len(worst)} features compared; max abs difference = {max(worst.values()):.2e}")
    assert not bad, f"feature parity FAILED: {bad}"

    print("2) Backtest of the Option A assumptions on the final holdout (cutoff d_1885) ...")
    n_pred, n_match, bt = backtest_holdout(model)
    official = pd.read_csv(HOLDOUT_METRICS_PATH).iloc[0][["MAE", "RMSE", "WAPE"]].astype(float).to_dict()
    print(f"   {n_pred:,} predictions, {n_match:,} matched to actuals")
    print("   Option A backtest :", {k: round(v, 4) for k, v in bt.items()})
    print("   official holdout  :", {k: round(v, 4) for k, v in official.items()})

    print("3) Future forecast ...")
    hist_last = pd.read_parquet(RAW_PATH, columns=["store_id", "dept_id", "item_id", "date", "d_num", "sales"])
    last_d = int(hist_last["d_num"].max())
    out, feats = forecast(model=model)

    # flags for the dashboard
    recent = hist_last[hist_last["d_num"] > last_d - HORIZON].groupby(SERIES_KEY, observed=True)["sales"].sum()
    first_d = hist_last.groupby(SERIES_KEY, observed=True)["d_num"].min()
    flags = pd.DataFrame({"last_28d_actual_units": recent, "first_d_num": first_d}).reset_index()
    flags["limited_history"] = flags["first_d_num"] > STATS_END_D
    flags["no_sales_last_28d"] = flags["last_28d_actual_units"] == 0
    for c in SERIES_KEY:
        flags[c] = flags[c].astype(str)
        out[c] = out[c].astype(str)
    out = out.merge(flags[SERIES_KEY + ["limited_history", "no_sales_last_28d"]], on=SERIES_KEY, how="left")
    out = out.sort_values(SERIES_KEY + ["d_num"]).reset_index(drop=True)

    totals = (out.groupby(SERIES_KEY)["predicted_sales"].sum().rename("forecast_28d_units").reset_index()
              .merge(flags.drop(columns="first_d_num"), on=SERIES_KEY, how="left"))
    totals["forecast_avg_daily"] = totals["forecast_28d_units"] / HORIZON
    totals["change_vs_last_28d_pct"] = np.where(
        totals["last_28d_actual_units"] > 0,
        100 * (totals["forecast_28d_units"] / totals["last_28d_actual_units"] - 1), np.nan)
    totals = totals[SERIES_KEY + ["forecast_28d_units", "forecast_avg_daily", "last_28d_actual_units",
                                  "change_vs_last_28d_pct", "limited_history", "no_sales_last_28d"]]

    # output checks
    dates = np.sort(out["date"].unique())
    last_date = hist_last.loc[hist_last["d_num"] == last_d, "date"].iloc[0]
    assert len(dates) == HORIZON and pd.Timestamp(dates[0]) == last_date + pd.Timedelta(days=1)
    assert (np.diff(dates).astype("timedelta64[D]").astype(int) == 1).all(), "dates are not consecutive"
    assert out.groupby(SERIES_KEY).size().eq(HORIZON).all(), "a series does not have exactly 28 days"
    assert out["predicted_sales"].notna().all() and (out["predicted_sales"] >= 0).all()
    assert len(totals) == flags.shape[0], "not every series was forecast"

    out.to_parquet(FORECAST_DIR / "future_forecast_daily.parquet", index=False)
    totals.to_csv(FORECAST_DIR / "future_forecast_totals.csv", index=False)
    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "model": "Tuned Ridge Regression (alpha=1000), modeling_outputs/best_model.joblib (not retrained)",
        "last_history_date": str(last_date.date()), "last_history_d_num": last_d,
        "forecast_start": str(pd.Timestamp(dates[0]).date()), "forecast_end": str(pd.Timestamp(dates[-1]).date()),
        "forecast_d_nums": [last_d + 1, last_d + HORIZON], "horizon_days": HORIZON,
        "n_series": int(len(totals)), "n_rows": int(len(out)),
        "future_input_assumptions": {
            "sell_price": "last known price on the last history day, carried forward",
            "snap": "CA SNAP rule: day of month 1-10",
            "events": "recurring events from history only: Cinco De Mayo (May 5), Mother's day (2nd Sunday of May), "
                      "MemorialDay (last Monday of May); moving holidays not included",
            "sales_features": "computed from sales up to the last history day only (all lags >= 28 days)",
        },
        "feature_parity": {"rows_compared": n_rows, "max_abs_difference": max(worst.values())},
        "option_a_backtest_on_holdout": {"cutoff_d_num": CONFIG["folds"]["final"][0] - 1, **bt},
        "official_holdout_metrics": official,
        "flags": {"limited_history": int(totals["limited_history"].sum()),
                  "no_sales_last_28d": int(totals["no_sales_last_28d"].sum())},
    }
    (FORECAST_DIR / "forecast_metadata.json").write_text(json.dumps(meta, indent=2))

    print(f"   {len(out):,} rows = {len(totals):,} series x {HORIZON} days, "
          f"{meta['forecast_start']} -> {meta['forecast_end']} (d_{last_d + 1}-d_{last_d + HORIZON})")
    print(f"   total forecast units: {out['predicted_sales'].sum():,.0f} "
          f"(last 28 days actual: {flags['last_28d_actual_units'].sum():,.0f})")
    print("   saved:", ", ".join(p.name for p in sorted(FORECAST_DIR.iterdir())))


if __name__ == "__main__":
    main()
