# Forecast Analysis & Business Insights — next 28 days

**Forecast window:** Mon 2016-04-25 to Sun 2016-05-22 (d_1914–d_1941). This is the 28 days right after the last day of data.
**Scope:** 5,748 item × store series (1,437 FOODS items × 4 CA stores), 160,944 daily forecasts.
**Model:** Tuned Ridge Regression (alpha = 1000), `modeling_outputs/best_model.joblib`, not retrained.

**Sources:**
- Forecast: `forecast_pipeline.py` → `forecast_outputs/`
- Analysis and charts: `M5_Forecast_Analysis.ipynb` → `forecast_outputs/figures/`

> **These are statistical estimates, not guaranteed sales.** Their accuracy cannot be measured until the real sales are known. The best guide is the holdout test (d_1886–d_1913):
> - **Per item-store-day:** MAE 1.4155, RMSE 2.6965, WAPE 69.93%.
> - **Daily totals across all series:** about 6% error, with the model under-forecasting by 6.1%.

---

## 1. Overall: history vs forecast

![History vs forecast](forecast_outputs/figures/fc_overall_history_vs_forecast.png)

| Period | Units | Change |
|---|---:|---:|
| Last 28 days actual (Mar 28 – Apr 24, 2016) | 325,794 | |
| **Forecast, next 28 days (Apr 25 – May 22, 2016)** | **314,615** | **−3.4%** vs last 28 days |
| Same 28 days last year (Apr 27 – May 24, 2015) | 271,714 | −0.7% vs the 28 days before it (seasonal step last year) |
| Year-on-year, last 28 days vs same period 2015 | | **+19.0%** |

- **Overall level:** the forecast averages **11,236 units per day**, against 11,636 actual over the last 28 days.
- **Seasonal comparison:** last year, demand was almost flat from April to May (−0.7%). The forecast drop of −3.4% is therefore a bit steeper than the season suggests.
- **Growth:** sales are growing fast, +19% year-on-year. Every sales feature is at least 28 days old, so the model trails that growth.
- **Conclusion:** together with the holdout under-forecast of −6.1%, the total forecast is most likely **conservative (on the low side)**. If the holdout bias repeats, true demand would be about 335,000 units, not 314,615. That figure is an illustration, not a second forecast.

---

## 2. By store and department

![Store and department](forecast_outputs/figures/fc_store_dept_vs_recent.png)

| | Last 28 days | Forecast 28 days | Forecast change | Same step last year | Holdout bias* |
|---|---:|---:|---:|---:|---:|
| CA_1 | 84,668 | 83,394 | −1.5% | −0.6% | −4.4% |
| CA_2 | 81,730 | 70,561 | **−13.7%** | +0.8% | **−18.7%** |
| CA_3 | 111,045 | 114,395 | +3.0% | −1.9% | +2.5% |
| CA_4 | 48,351 | 46,265 | −4.3% | +0.8% | −7.7% |
| FOODS_1 | 36,643 | 37,519 | +2.4% | +0.4% | +2.0% |
| FOODS_2 | 58,859 | 54,264 | −7.8% | −0.1% | −10.7% |
| FOODS_3 | 230,292 | 222,833 | −3.2% | −1.1% | −6.2% |

*Holdout bias = the model's total vs actual sales on the holdout test. Negative means it under-forecast.

**Key reading:** where the model under-forecast on the holdout, it now forecasts a drop. Last year's seasonal step shows no such drop, so these forecast drops reflect model bias rather than real declines.
- **CA_2:** the −13.7% drop is almost certainly not a real decline. CA_2 was under-forecast by 18.7% on the holdout, and its sales did not fall at this time last year. If that bias repeats, CA_2 would sell about **23% more than its forecast (about 86,800 units)**.
- **FOODS_2:** −7.8% forecast, −10.7% holdout bias. It is likely under-forecast too.
- **CA_3 and FOODS_1:** these had small positive holdout bias and are forecast slightly up. Treat them as roughly flat.

---

## 3. Peak and dip days

![Peaks and dips](forecast_outputs/figures/fc_peaks_dips.png)

| Expected peaks | Units | vs 28-day avg | Why |
|---|---:|---:|---|
| **Sun May 1** | 14,767 | +31% | Sunday + first SNAP day |
| **Sat May 7** | 14,459 | +29% | Saturday + SNAP |
| **Sun May 8 (Mother's Day)** | 14,213 | +26% | Sunday + SNAP + Mother's Day |

| Expected dips | Units | vs 28-day avg |
|---|---:|---:|
| Wed Apr 27 | 9,109 | −19% |
| Thu Apr 28 | 9,187 | −18% |
| Thu May 19 | 9,211 | −18% |

**Weekly pattern.** Weekends dominate. The forecast's weekday shares match the last 8 weeks of history almost exactly:

| Day | Mon | Tue | Wed | Thu | Fri | Sat | Sun |
|---|---:|---:|---:|---:|---:|---:|---:|
| History, last 8 weeks (% of week) | 13.6 | 12.7 | 12.1 | 12.1 | 13.8 | 17.4 | 18.2 |
| Forecast (% of week) | 14.0 | 12.8 | 12.2 | 12.0 | 13.7 | 17.3 | 18.1 |

**SNAP (food-stamp days, May 1–10).** Comparing each day with the average for the same weekday:
- SNAP days are forecast **+5.5%** above average.
- Non-SNAP days are forecast −3.0% below average.

The Ridge coefficient gives the same picture: +0.082 units per item-store-day on a SNAP day, or **about +470 units per day** across all series.

**Events.** The model holds a small negative coefficient for Cultural event days: −0.116 units per item-store-day, about −660 units per day, compared with a normal day. Here it only trims the two event days, because SNAP and the weekday weigh more:
- **Cinco De Mayo (Thu May 5):** 9,773 units, still the **highest Thursday** (others: 9,187 / 9,497 / 9,211), because it falls in the SNAP window.
- **Mother's Day (Sun May 8):** 14,213 units, a peak. It sits above the two non-SNAP Sundays (13,974 / 13,884) but below Sun May 1 (14,767), which has SNAP and no event.

---

## 4. Item level

![Sample items](forecast_outputs/figures/fc_sample_items.png)

- **Top series:** the largest is **FOODS_3_090 @ CA_3**, with 3,386 units forecast (+9.6% vs the last 28 days). FOODS_3_090, FOODS_3_586, FOODS_3_120 and FOODS_3_252 lead in several stores. These are the items where stock-outs would cost the most.
- **Direction:** among the 1,532 series selling at least 2 units a day, **73% are forecast below their last 28 days**. That matches the model's overall under-forecast, not a real market-wide decline.
- **Sample items** (chart above):
  - **Regular sellers:** FOODS_1_170 and FOODS_3_090 @ CA_3 are forecast near their recent level, with the weekly rhythm kept.
  - **FOODS_2_197 @ CA_3:** forecast at 424 units, which is above every recent 28-day total (319, 340, 293). Treat it with caution. It is an example of the item-level noise described in 5a.
- **Largest increases:** these are **artefacts, not real demand signals** (see 5c).

---

## 5. Caveats and limitations

**a. Estimates, not guarantees.**
- **No accuracy score yet:** these forecasts can't be scored until the actual sales are known.
- **Expected error:** at item-store-day level the holdout error is large (WAPE about 70%, 44.5% of days are zero sales). Use the forecasts for **totals and planning**, not as exact daily quantities for one item.

**b. Known under-forecast.**
- The model under-forecast the holdout by 6.1% overall, **18.7% for CA_2** and 10.7% for FOODS_2.
- Sales are growing about 19% a year, which features at least 28 days old can't keep up with.
- Treat the forecast as a **floor** for those segments.

**c. Sales that stopped recently.**
- **The problem:** 34 series sold at least 1 unit a day, then **nothing for the last 14 days**. This looks like a stock-out or delisting.
- **Example:** FOODS_3_541, FOODS_3_635 and FOODS_3_319 at CA_3, which sold 100–250 units a week until early April.
- **Why the model misses it:** it can't see sales from the last 27 days, so it still forecasts their old level, **5,758 units in total**.
- **What to do:** check product availability before acting on these forecasts.
- **Effect on % change:** these series also produce the largest increases in "% change" (up to +1,174%).

**d. Inactive and tiny items.**
- **Inactive:** 250 series had zero sales in the last 28 days but still get a small forecast (median 6.3 units over 28 days, 4,442 units in total), based on their long-run profile.
- **Tiny bases:** 604 series sold only 1–9 units in the last 28 days, and 195 of them show a % change above ±100%.
- **How to read them:** use units, not % change, for small items.

**e. Limited history.**
- **FOODS_3_595** in CA_1 and CA_3 launched in March 2016 (d_1842). It has no long-run profile, so the model fills it with a median value.
- Its forecasts (about 30 units over 28 days, vs 38–43 actual in the last 28 days) are less reliable.

**f. Future-input assumptions (Option A).**
- **Prices:** held at each item's last price, so planned promotions are unknown.
- **Events:** only recurring events are included (Cinco De Mayo, Mother's Day, Memorial Day). Moving holidays such as Orthodox Easter and Pesach End are left out.
- **SNAP:** follows the CA rule (day of month 1–10).
- **Impact:** backtested on the holdout, these assumptions changed the error only slightly (WAPE 70.02% vs 69.93%).

---

## 6. Practical takeaways

1. **Plan stock and staff around weekends,** above all **Sun May 1** (SNAP starts) and **Sat–Sun May 7–8** (SNAP + Mother's Day). These are 26–31% above an average day. Midweek days (Wed–Thu) are about 18–19% below average.
2. **Expect the SNAP window (May 1–10) to lift demand** by about 5% over normal days for the same weekday.
3. **Adjust upward for CA_2 and FOODS_2** (and slightly overall). The holdout shows the model systematically under-forecasts them, and last year shows no seasonal drop.
4. **Prioritise the top sellers** (FOODS_3_090, _586, _120, _252 …). They carry the most volume and the highest stock-out cost.
5. **Review the 34 "sales-stopped" series and the 250 inactive series** before ordering. Check whether they are still stocked or listed.
6. **Use the forecast as a baseline** and combine it with planner knowledge (promotions, new listings, supply issues) that the model does not have.
