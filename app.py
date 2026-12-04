"""Smart Stock — 28-day demand forecast dashboard (M5, California FOODS).

UI only. Data logic lives in dashboard_data.py; the forecast itself was made by forecast_pipeline.py.
Nothing is retrained or re-forecast when filters change: the app reads the saved files once (cached).

Run from the project folder:  .venv/bin/streamlit run app.py
"""
import altair as alt
import pandas as pd
import streamlit as st

import dashboard_data as dd

HIST_C, HIST_LIGHT, FC_C = "#2a78d6", "#9ec5f4", "#eb6834"

st.set_page_config(page_title="Smart Stock Forecast", page_icon="📦", layout="wide")


# ---------------------------------------------------------------------------
# Cached data (loaded once per server; read-only)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading saved forecast and history ...")
def get_data():
    return {
        "daily": dd.load_forecast_daily(),
        "totals": dd.load_forecast_totals(),
        "meta": dd.load_metadata(),
        "history": dd.load_history(),
        "holdout": dd.load_holdout_predictions(),
        "holdout_metrics": dd.load_holdout_metrics(),
    }


@st.cache_resource(show_spinner=False)
def get_model():
    return dd.load_model()


data = get_data()
meta, totals = data["meta"], data["totals"]
LAST_DATE = pd.Timestamp(meta["last_history_date"])
FC_START, FC_END = pd.Timestamp(meta["forecast_start"]), pd.Timestamp(meta["forecast_end"])


# ---------------------------------------------------------------------------
# Sidebar: cascading filters
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Filters")
    store = st.selectbox("Store", dd.store_options(totals), key="store")
    dept = st.selectbox("Department", dd.dept_options(totals, store), key="dept")
    products = dd.product_options(totals, store, dept)
    sort_by = st.radio("Sort products by", ["Item ID", "Forecast units (high to low)"], horizontal=True)
    if sort_by != "Item ID":
        units = totals[(totals.store_id == store) & (totals.dept_id == dept)].set_index("item_id")["forecast_28d_units"]
        products = sorted(products, key=lambda i: -units.get(i, 0))
    item = st.selectbox(f"Product ({len(products)} in {store} / {dept})", products, key="item",
                        placeholder="No products available") if products else None

    st.divider()
    hist_window = st.radio("History shown", ["Last 3 months", "Last 12 months", "All available"], index=1)

    st.divider()
    model = get_model()
    ridge = model.named_steps["model"]
    st.caption(f"**Forecast window:** {FC_START:%a %d %b %Y} → {FC_END:%a %d %b %Y} "
               f"({meta['horizon_days']} days after the last data day, {LAST_DATE:%d %b %Y})")
    st.caption(f"**Model:** Tuned Ridge Regression (alpha = {ridge.alpha:g}), loaded from "
               "`best_model.joblib`, not retrained.")
    with st.expander("Future-input assumptions"):
        for k, v in meta["future_input_assumptions"].items():
            st.markdown(f"- **{k}**: {v}")


# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------
st.title("📦 Smart Stock: 28-Day Demand Forecast")
st.caption("M5 Walmart data · California stores × FOODS departments · item-level daily forecast")

if item is None:
    st.warning(f"No products are available for {store} / {dept}. Choose another store or department.")
    st.stop()

hist = dd.product_history(data["history"], store, item)
fc = dd.product_forecast(data["daily"], store, item)
row = dd.product_totals(totals, store, item)
status = dd.product_status(hist, row, LAST_DATE)

st.subheader(f"{item} · {store} · {dept}")
for level, msg in status["messages"]:
    getattr(st, level)(msg)

if fc.empty or row is None:
    st.error("No forecast is available for this product. It may not have been on sale on the last data day.")
    st.stop()

# KPI row
total_fc = float(fc["predicted_sales"].sum())
chg = dd.change_vs_last_28d(row)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Forecast, next 28 days", f"{total_fc:,.1f} units")
k2.metric("Forecast average per day", f"{total_fc / len(fc):,.2f} units")
k3.metric("Actual, last 28 days", f"{int(row['last_28d_actual_units']):,} units")
k4.metric("Change vs last 28 days", "n/a" if chg is None else f"{chg:+.1f}%",
          help=f"Not shown when the last 28 days had fewer than {dd.MIN_BASE_FOR_PCT} units (tiny base).")

# --- 1. Historical sales --------------------------------------------------
st.markdown("### 1. Historical sales")
if hist.empty:
    st.info("No history to show.")
else:
    start = {"Last 3 months": LAST_DATE - pd.Timedelta(days=90),
             "Last 12 months": LAST_DATE - pd.Timedelta(days=365),
             "All available": hist["date"].min()}[hist_window]
    h = hist[hist["date"] >= max(start, hist["date"].min())].copy()
    h["7-day average"] = h["sales"].rolling(7, min_periods=1).mean()
    long = h.rename(columns={"sales": "Daily sales"}).melt("date", ["Daily sales", "7-day average"],
                                                           var_name="series", value_name="units")
    chart = alt.Chart(long).mark_line().encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("units:Q", title="Units sold per day"),
        color=alt.Color("series:N", scale=alt.Scale(domain=["Daily sales", "7-day average"], range=[HIST_LIGHT, HIST_C]),
                        legend=alt.Legend(title=None, orient="top-left")),
        strokeWidth=alt.condition(alt.datum.series == "7-day average", alt.value(2.5), alt.value(1.2)),
        tooltip=[alt.Tooltip("date:T", format="%a %d %b %Y"), "series:N", alt.Tooltip("units:Q", format=",.1f")],
    ).properties(height=300).interactive(bind_y=False)
    st.altair_chart(chart, width="stretch")
    st.caption(f"History available from {status['first_date']:%d %b %Y} to {hist['date'].max():%d %b %Y} "
               f"({status['n_history_days']:,} days with the product on sale).")

# --- 2. 28-day forecast ---------------------------------------------------
st.markdown("### 2. 28-day sales forecast")
recent = hist[hist["date"] > LAST_DATE - pd.Timedelta(days=56)][["date", "sales"]].rename(columns={"sales": "units"})
recent["series"] = "Actual (last 8 weeks)"
fut = fc[["date", "predicted_sales"]].rename(columns={"predicted_sales": "units"})
fut["series"] = "Forecast"
both = pd.concat([recent, fut], ignore_index=True)
color = alt.Color("series:N", scale=alt.Scale(domain=["Actual (last 8 weeks)", "Forecast"], range=[HIST_C, FC_C]),
                  legend=alt.Legend(title=None, orient="top-left"))
tooltip = [alt.Tooltip("date:T", format="%a %d %b %Y"), "series:N", alt.Tooltip("units:Q", format=",.2f")]
lines = alt.Chart(both).mark_line(point=alt.OverlayMarkDef(size=28)).encode(
    x=alt.X("date:T", title=None), y=alt.Y("units:Q", title="Units per day"), color=color,
    strokeDash=alt.condition(alt.datum.series == "Forecast", alt.value([6, 3]), alt.value([1, 0])), tooltip=tooltip)
rule = alt.Chart(pd.DataFrame({"date": [LAST_DATE + pd.Timedelta(hours=12)]})).mark_rule(color="gray", strokeDash=[2, 2]).encode(x="date:T")
st.altair_chart((lines + rule).properties(height=320), width="stretch")
st.caption(f"The dotted vertical line marks the last day of actual data ({LAST_DATE:%d %b %Y}). "
           f"The forecast covers {FC_START:%d %b} to {FC_END:%d %b %Y}.")

c_table, c_total = st.columns([3, 1])
with c_table:
    table = fc.assign(
        Date=fc["date"].dt.strftime("%Y-%m-%d"),
        Event=fc["event_name_1"].replace("None", ""),
        SNAP=fc["snap"].map({1: "yes", 0: ""}),
    ).rename(columns={"horizon_day": "Day", "weekday": "Weekday", "sell_price": "Assumed price ($)",
                      "predicted_sales": "Forecast units"})
    st.dataframe(table[["Day", "Date", "Weekday", "Event", "SNAP", "Assumed price ($)", "Forecast units"]],
                 hide_index=True, width="stretch", height=280,
                 column_config={"Forecast units": st.column_config.NumberColumn(format="%.2f"),
                                "Assumed price ($)": st.column_config.NumberColumn(format="%.2f")})
with c_total:
    st.metric("Total predicted units (28 days)", f"{total_fc:,.1f}")
    peak = fc.loc[fc["predicted_sales"].idxmax()]
    st.caption(f"Highest forecast day: {peak['date']:%a %d %b} ({peak['predicted_sales']:.2f} units)")
    st.download_button("Download this forecast (CSV)", table.to_csv(index=False).encode(),
                       file_name=f"forecast_{store}_{item}.csv", mime="text/csv")

# --- 3. Model performance (holdout test) ----------------------------------
st.markdown("### 3. Model performance: holdout test evaluation")
st.info("These numbers measure the model on a **past holdout test**: it was trained on data before 2016-03-28 and "
        "scored on the 28 days **2016-03-28 to 2016-04-24**, where actual sales are known. "
        "They are **not** the accuracy of the future forecast above, whose actual sales are unknown. "
        "Forecasts are statistical estimates, not guaranteed sales.")

overall = data["holdout_metrics"].set_index("model")
store_m = dd.holdout_metrics(data["holdout"], store=store)
item_m = dd.holdout_metrics(data["holdout"], store=store, item=item)


def fmt(v, pct=False):
    if v is None or pd.isna(v):
        return "n/a"
    return f"{v:.2%}" if pct else f"{v:.4f}"


tuned = overall.loc["Tuned Ridge Regression"].to_dict()
st.markdown("**Tuned Ridge, selected model: whole holdout test (all 5,748 series)**")
a, b, c = st.columns(3)
a.metric("Holdout MAE", fmt(tuned["MAE"]), help="Mean absolute error, units per item-store-day (holdout test)")
b.metric("Holdout RMSE", fmt(tuned["RMSE"]), help="Root mean squared error, units per item-store-day (holdout test)")
c.metric("Holdout WAPE", fmt(tuned["WAPE"], pct=True), help="Total absolute error / total actual sales (holdout test)")

perf = pd.DataFrame([
    {"Holdout test scope": "All 5,748 series", **{k: tuned[k] for k in ("MAE", "RMSE", "WAPE")}},
    {"Holdout test scope": f"Store {store}", **{k: store_m[k] for k in ("MAE", "RMSE", "WAPE")}},
    {"Holdout test scope": f"This product ({item} @ {store})", **{k: item_m[k] for k in ("MAE", "RMSE", "WAPE")}},
])
perf["MAE"] = perf["MAE"].map(fmt)
perf["RMSE"] = perf["RMSE"].map(fmt)
perf["WAPE"] = perf["WAPE"].map(lambda v: fmt(v, pct=True))
st.dataframe(perf, hide_index=True, width="stretch")
if item_m["WAPE"] is None and item_m["n_rows"]:
    st.caption("WAPE is n/a for this product because it sold nothing during the holdout test (division by zero).")
base = overall.loc["Baseline — rolling mean 28"]
st.caption(f"For reference, the rolling-mean-28 baseline on the same holdout: MAE {base['MAE']:.4f}, "
           f"RMSE {base['RMSE']:.4f}, WAPE {base['WAPE']:.2%}.")

h_item = data["holdout"]
h_item = h_item[(h_item["store_id"] == store) & (h_item["item_id"] == item)]
if not h_item.empty:
    with st.expander("Show this product's holdout test: actual vs predicted"):
        hl = h_item[["date", "sales", "prediction"]].rename(columns={"sales": "Actual", "prediction": "Predicted"}) \
            .melt("date", var_name="series", value_name="units")
        st.altair_chart(alt.Chart(hl).mark_line(point=True).encode(
            x=alt.X("date:T", title=None), y=alt.Y("units:Q", title="Units per day"),
            color=alt.Color("series:N", scale=alt.Scale(domain=["Actual", "Predicted"], range=[HIST_C, FC_C]),
                            legend=alt.Legend(title=None, orient="top-left")),
            tooltip=[alt.Tooltip("date:T", format="%a %d %b"), "series:N", alt.Tooltip("units:Q", format=",.2f")],
        ).properties(height=250), width="stretch")
