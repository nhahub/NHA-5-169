"""End-to-end checks for the forecast outputs, the dashboard data layer and the Streamlit app.

Nothing here retrains a model or rewrites a saved file. Run from the project folder:
    .venv/bin/python -m pytest -q tests
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import dashboard_data as dd          # noqa: E402
import forecast_pipeline as fp       # noqa: E402

# Same expected NumPy warnings that forecast_pipeline.py silences (pytest resets warning filters)
pytestmark = [
    pytest.mark.filterwarnings("ignore:Mean of empty slice"),
    pytest.mark.filterwarnings("ignore:Degrees of freedom <= 0"),
    pytest.mark.filterwarnings("ignore:invalid value encountered in divide"),
    pytest.mark.filterwarnings("ignore:All-NaN slice encountered"),
    pytest.mark.filterwarnings("ignore:.*concatenation with empty or all-NA entries:FutureWarning"),
]

STORES = ["CA_1", "CA_2", "CA_3", "CA_4"]
DEPTS = ["FOODS_1", "FOODS_2", "FOODS_3"]
ITEMS_PER_DEPT = {"FOODS_1": 216, "FOODS_2": 398, "FOODS_3": 823}
KEY = ["store_id", "dept_id", "item_id"]


@pytest.fixture(scope="module")
def data():
    return {
        "daily": dd.load_forecast_daily(),
        "totals": dd.load_forecast_totals(),
        "meta": dd.load_metadata(),
        "history": dd.load_history(),
        "holdout": dd.load_holdout_predictions(),
        "holdout_metrics": dd.load_holdout_metrics().set_index("model"),
    }


# ---------------------------------------------------------------------------
# Forecast outputs
# ---------------------------------------------------------------------------
def test_forecast_window_is_the_28_days_after_the_data(data):
    meta, daily, hist = data["meta"], data["daily"], data["history"]
    last = hist["date"].max()
    dates = pd.DatetimeIndex(sorted(daily["date"].unique()))
    assert str(last.date()) == meta["last_history_date"] == "2016-04-24"
    assert len(dates) == 28 == meta["horizon_days"]
    assert dates[0] == last + pd.Timedelta(days=1) and str(dates[0].date()) == meta["forecast_start"]
    assert (np.diff(dates.values).astype("timedelta64[D]").astype(int) == 1).all()
    assert sorted(daily["d_num"].unique()) == list(range(1914, 1942))
    assert sorted(daily["horizon_day"].unique()) == list(range(1, 29))


def test_every_series_has_exactly_28_valid_forecasts(data):
    daily, hist = data["daily"], data["history"]
    sizes = daily.groupby(KEY).size()
    assert len(sizes) == 5748 and (sizes == 28).all() and len(daily) == 5748 * 28
    on_sale_last_day = hist[hist["date"] == hist["date"].max()][KEY].astype(str).drop_duplicates()
    assert len(on_sale_last_day) == 5748
    assert daily["predicted_sales"].notna().all() and np.isfinite(daily["predicted_sales"]).all()
    assert (daily["predicted_sales"] >= 0).all()


def test_totals_match_daily_forecast_and_history(data):
    daily, totals, hist = data["daily"], data["totals"], data["history"]
    sums = daily.groupby(KEY)["predicted_sales"].sum().reset_index()
    m = totals.merge(sums, on=KEY, validate="one_to_one")
    assert len(m) == 5748
    assert np.allclose(m["forecast_28d_units"], m["predicted_sales"])
    recent = (hist[hist["date"] > hist["date"].max() - pd.Timedelta(days=28)]
              .groupby(KEY, observed=True)["sales"].sum().rename("hist28").reset_index())
    for c in KEY:
        recent[c] = recent[c].astype(str)
    m = totals.merge(recent, on=KEY)
    assert (m["last_28d_actual_units"] == m["hist28"]).all()


def test_metadata_records_assumptions_and_checks(data):
    meta = data["meta"]
    assert meta["n_series"] == 5748 and meta["n_rows"] == 160944
    assert meta["feature_parity"]["max_abs_difference"] < 1e-4
    assert set(meta["future_input_assumptions"]) == {"sell_price", "snap", "events", "sales_features"}
    assert meta["flags"] == {"limited_history": 2, "no_sales_last_28d": 250}


def test_forecast_pipeline_reproduces_saved_forecast(data):
    """Re-running the forecast with the saved model gives exactly the saved file (no retraining)."""
    out, _ = fp.forecast()
    for c in KEY:
        out[c] = out[c].astype(str)
    m = out.merge(data["daily"], on=KEY + ["d_num"], suffixes=("_new", "_saved"))
    assert len(m) == 160944
    assert np.allclose(m["predicted_sales_new"], m["predicted_sales_saved"])


# ---------------------------------------------------------------------------
# Saved model and holdout metrics
# ---------------------------------------------------------------------------
def test_saved_model_reproduces_holdout_predictions(data):
    model = joblib.load(fp.MODEL_PATH)
    assert model.named_steps["model"].alpha == 1000
    feats = pd.read_parquet(fp.FEATURES_PATH, filters=[("d_num", ">=", 1886)])
    pred = np.clip(model.predict(feats[fp.FEATURES]), 0, None)
    got = feats[["store_id", "item_id", "d_num"]].assign(p=pred)
    m = got.merge(data["holdout"], on=["store_id", "item_id", "d_num"])
    assert len(m) == 160944 and np.abs(m["p"] - m["prediction"]).max() < 1e-9


def test_dashboard_holdout_metrics_equal_saved_results(data):
    m = dd.holdout_metrics(data["holdout"])
    saved = data["holdout_metrics"].loc["Tuned Ridge Regression"]
    for k in ("MAE", "RMSE", "WAPE"):
        assert m[k] == pytest.approx(saved[k], abs=1e-9)
    assert (round(m["MAE"], 4), round(m["RMSE"], 4), round(m["WAPE"], 4)) == (1.4155, 2.6965, 0.6993)


# ---------------------------------------------------------------------------
# Dashboard data layer
# ---------------------------------------------------------------------------
def test_cascading_filter_options(data):
    totals, daily = data["totals"], data["daily"]
    assert dd.store_options(totals) == STORES
    for s in STORES:
        assert dd.dept_options(totals, s) == DEPTS
        for d in DEPTS:
            items = dd.product_options(totals, s, d)
            assert len(items) == ITEMS_PER_DEPT[d]
            assert all(i.startswith(d + "_") for i in items)
    assert set(daily["item_id"]) == set(totals["item_id"])


@pytest.mark.parametrize("store", STORES)
@pytest.mark.parametrize("dept", DEPTS)
def test_product_helpers_for_sample_items(data, store, dept):
    items = dd.product_options(data["totals"], store, dept)
    last = pd.Timestamp(data["meta"]["last_history_date"])
    for item in (items[0], items[len(items) // 2], items[-1]):
        fc = dd.product_forecast(data["daily"], store, item)
        row = dd.product_totals(data["totals"], store, item)
        hist = dd.product_history(data["history"], store, item)
        assert len(fc) == 28 and fc["date"].is_monotonic_increasing
        assert fc["predicted_sales"].sum() == pytest.approx(row["forecast_28d_units"])
        assert not hist.empty and hist["date"].max() == last and hist["date"].is_monotonic_increasing
        assert dd.holdout_metrics(data["holdout"], store=store, item=item)["n_rows"] == 28


def _status(data, store, item):
    hist = dd.product_history(data["history"], store, item)
    row = dd.product_totals(data["totals"], store, item)
    return dd.product_status(hist, row, pd.Timestamp(data["meta"]["last_history_date"])), row


def test_edge_case_sales_stopped(data):
    st, row = _status(data, "CA_3", "FOODS_3_541")
    assert st["sales_stopped"] and not st["no_sales_last_28d"]
    assert any("Sales stopped recently" in m for _, m in st["messages"])


@pytest.mark.parametrize("store", ["CA_1", "CA_3"])
def test_edge_case_limited_and_short_history(data, store):
    st, row = _status(data, store, "FOODS_3_595")
    assert st["limited_history"] and st["short_history"] and st["n_history_days"] == 72
    texts = " ".join(m for _, m in st["messages"])
    assert "Limited history" in texts and "Insufficient history" in texts


def test_edge_case_no_sales_last_28d_and_tiny_base(data):
    st, row = _status(data, "CA_1", "FOODS_1_004")
    assert st["no_sales_last_28d"] and any("No sales in the last 28 days" in m for _, m in st["messages"])
    assert dd.change_vs_last_28d(row) is None                       # % change hidden for a tiny base
    assert dd.holdout_metrics(data["holdout"], store="CA_1", item="FOODS_1_004")["WAPE"] is None


def test_normal_item_has_no_warnings(data):
    st, row = _status(data, "CA_3", "FOODS_3_090")
    assert st["messages"] == [] and dd.change_vs_last_28d(row) == pytest.approx(9.6, abs=0.05)


def test_missing_product_is_handled(data):
    st, row = _status(data, "CA_1", "FOODS_9_999")
    assert row is None
    assert dd.product_forecast(data["daily"], "CA_1", "FOODS_9_999").empty
    assert st["messages"][0][0] == "error"
    assert dd.holdout_metrics(data["holdout"], store="CA_1", item="FOODS_9_999") == \
        {"MAE": None, "RMSE": None, "WAPE": None, "n_rows": 0}


# ---------------------------------------------------------------------------
# Streamlit app (headless)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()


def _select(at, store, dept, item=None):
    at.selectbox(key="store").set_value(store).run()
    at.selectbox(key="dept").set_value(dept).run()
    if item:
        at.selectbox(key="item").set_value(item).run()
    return at


def _check_page(at):
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.get("vega_lite_chart")) >= 2                     # history chart + forecast chart
    table = at.dataframe[0].value
    assert len(table) == 28 and list(table["Day"]) == list(range(1, 29))
    labels = [m.label for m in at.metric]
    for lbl in ("Forecast, next 28 days", "Total predicted units (28 days)",
                "Holdout MAE", "Holdout RMSE", "Holdout WAPE"):
        assert lbl in labels
    info = " ".join(i.value for i in at.info)
    assert "past holdout test" in info and "**not** the accuracy of the future forecast" in info
    assert "statistical estimates, not guaranteed sales" in info
    perf = at.dataframe[1].value
    assert list(perf.columns) == ["Holdout test scope", "MAE", "RMSE", "WAPE"]
    assert perf.iloc[0][["MAE", "RMSE", "WAPE"]].tolist() == ["1.4155", "2.6965", "69.93%"]


@pytest.mark.parametrize("store", STORES)
@pytest.mark.parametrize("dept", DEPTS)
def test_app_every_store_and_department(app, store, dept):
    at = _select(app, store, dept)
    assert at.selectbox(key="item").options == dd.product_options(dd.load_forecast_totals(), store, dept)
    assert at.selectbox(key="item").value in at.selectbox(key="item").options
    _check_page(at)
    assert at.subheader[0].value == f"{at.selectbox(key='item').value} · {store} · {dept}"


@pytest.mark.parametrize("store,dept,item,expected", [
    ("CA_3", "FOODS_3", "FOODS_3_541", ["Sales stopped recently"]),
    ("CA_3", "FOODS_3", "FOODS_3_595", ["Insufficient history", "Limited history"]),
    ("CA_1", "FOODS_3", "FOODS_3_595", ["Insufficient history", "Limited history"]),
    ("CA_1", "FOODS_1", "FOODS_1_004", ["No sales in the last 28 days"]),
    ("CA_3", "FOODS_3", "FOODS_3_090", []),
    ("CA_2", "FOODS_2", "FOODS_2_347", []),
    ("CA_4", "FOODS_1", "FOODS_1_099", []),
])
def test_app_edge_case_warnings(app, store, dept, item, expected):
    at = _select(app, store, dept, item)
    _check_page(at)
    warnings = [w.value for w in at.warning]
    assert len(warnings) == len(expected)
    for text, w in zip(expected, warnings):
        assert w.startswith(text)


def test_app_tiny_base_shows_na_change_and_wape(app):
    at = _select(app, "CA_1", "FOODS_1", "FOODS_1_004")
    change = [m for m in at.metric if m.label == "Change vs last 28 days"][0]
    assert change.value == "n/a"
    assert at.dataframe[1].value.iloc[2]["WAPE"] == "n/a"


def test_app_sorting_and_history_window(app):
    at = _select(app, "CA_3", "FOODS_3")
    at.radio[0].set_value("Forecast units (high to low)").run()
    assert at.selectbox(key="item").options[0] == "FOODS_3_090"
    for window in ("Last 3 months", "Last 12 months", "All available"):
        at.radio[1].set_value(window).run()
        assert not at.exception
    at.radio[0].set_value("Item ID").run()
