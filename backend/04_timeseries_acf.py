"""
04 - Time series and autocorrelation.

What this notebook does:
  1. Builds the daily series of orders and revenue.
  2. Trims it where the real volume starts.
  3. Looks for the weekly cycle directly, by weekday.
  4. Asks the autocorrelation whether that cycle is really there.
  5. Fits a trend and compares 2017 against 2018.

Input:   data/final/orders.csv
Tables:  backend/results/04_timeseries_acf/ and data/final/tables/
Figures: backend/figures/04_timeseries_acf/
"""

# %% setup
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from statsmodels.tsa.stattools import acf, pacf

from style import GRID, INK, PALETTE

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "data" / "final"
RESULTS = ROOT / "backend" / "results" / "04_timeseries_acf"
TABLES = ROOT / "data" / "final" / "tables"
FIGURES = ROOT / "backend" / "figures" / "04_timeseries_acf"
RESULTS.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

# %% 1.1 build the daily series
# payment_value is an order amount repeated on its lines, so collapse to one
# row per order before adding anything up
orders = pd.read_csv(FINAL / "orders.csv",
                     usecols=["order_id", "order_purchase_timestamp", "payment_value"],
                     parse_dates=["order_purchase_timestamp"])
orders = orders.groupby("order_id").first()
orders["day"] = orders.order_purchase_timestamp.dt.normalize()

daily = orders.groupby("day").agg(n_orders=("payment_value", "size"),
                                  revenue=("payment_value", "sum"))

# asfreq fills the calendar gaps with NaN, a day with no orders is a zero and
# the series has to be regular for the ACF to mean anything
daily = daily.asfreq("D").fillna(0)
print(daily.shape)
print(daily.head())

# %% 1.2 coverage
# how many orders fall in each month, to see where the series really starts
monthly = daily.n_orders.resample("ME").sum()
print(monthly.head(8))
print("...")
print(monthly.tail(3))

# conclusion: Olist records from October 2016 but with 1 order in September,
# 0 in November and 1 in December. The real volume only starts in January 2017,
# so the series is trimmed there.

# %% 1.3 trim the series
# the 2016 gap would make the ACF measure the jump in scale instead of the
# weekly seasonality. the cut is the first day that actually has orders, which
# lands on 5 January: Olist recorded nothing over new year
first_day = daily.loc["2017":].n_orders.gt(0).idxmax()
daily = daily.loc[first_day:]
print(daily.index.min().date(), "->", daily.index.max().date(), len(daily), "days")
print("days with no orders:", int((daily.n_orders == 0).sum()))

# %% 1.4 describe each series
print(daily.describe().T[["mean", "50%", "std", "min", "max"]])

# %% 1.5 extreme days
print("most orders:")
print(daily.n_orders.nlargest(5))
print("\nhighest revenue:")
print(daily.revenue.nlargest(5).round(2))

# conclusion: 24 November 2017 is Black Friday and reaches 1,140 orders, 7.3
# times the daily average, with the following days still high. The series picks
# up a real commercial event and not noise.

# %% 1.6 plot the two series
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

axes[0].plot(daily.index, daily.n_orders, color=PALETTE[0], linewidth=0.9)
axes[0].set_title("Orders per day")
axes[0].set_ylabel("Orders")

axes[1].plot(daily.index, daily.revenue, color=PALETTE[2], linewidth=0.9)
axes[1].set_title("Revenue per day")
axes[1].set_ylabel("Reais")
axes[1].set_xlabel("Purchase date")

fig.tight_layout()
fig.savefig(FIGURES / "daily_series.png", dpi=150, bbox_inches="tight")
plt.close(fig)

daily.to_csv(RESULTS / "daily_series.csv")

# %% 2.1 orders by day of the week
# looking for the weekly pattern directly, before asking the ACF to find it
by_dow = daily.copy()
by_dow["dow"] = by_dow.index.day_name()
order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

weekday = by_dow.groupby("dow")[["n_orders", "revenue"]].mean().reindex(order)
weekday["pct_vs_monday"] = weekday.n_orders / weekday.n_orders.iloc[0] * 100
print(weekday)

# conclusion: the week decays from Monday to Saturday, which falls 32.98%
# below Monday, then recovers on Sunday. The weekly cycle is real and the ACF
# should pick it up at lag 7.

# %% 2.2 monthly series
# the same data at a coarser grain, where the daily noise disappears and only
# the trend is left
monthly = daily.resample("ME").agg(n_orders=("n_orders", "sum"),
                                   revenue=("revenue", "sum"))
print(monthly)

# %% 2.3 plot the seasonality and the trend
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

axes[0].bar(weekday.index, weekday.n_orders, color=PALETTE[0])
axes[0].set_title("Average orders by weekday")
axes[0].set_ylabel("Orders")
axes[0].tick_params(axis="x", rotation=45)
axes[0].grid(axis="x", visible=False)

axes[1].plot(monthly.index, monthly.n_orders, color=PALETTE[0],
             marker="o", markersize=4, linewidth=1.4)
axes[1].set_title("Orders per month")
axes[1].set_ylabel("Orders")

fig.tight_layout()
fig.savefig(FIGURES / "seasonality.png", dpi=150, bbox_inches="tight")
plt.close(fig)

weekday.to_csv(RESULTS / "weekday_means.csv")
monthly.to_csv(RESULTS / "monthly_series.csv")


# %% 3.1 autocorrelation of both series
# correlation of the series with a copy of itself shifted k days
NLAGS = 40

acf_table = pd.DataFrame({
    "n_orders": acf(daily.n_orders, nlags=NLAGS),
    "revenue": acf(daily.revenue, nlags=NLAGS),
})
acf_table.index.name = "lag"
print(acf_table.head(15))

# conclusion: the ACF falls to its minimum at lag 5 and climbs back at lags 6
# and 7, then again at 14. That bump is the weekly cycle. It never reaches
# zero, which says the series is not stationary: the mean is rising.

# %% 3.2 correlogram
# with the confidence band: a bar reaching past it is a real autocorrelation
# and not an artefact of the sample
values, confint = acf(daily.n_orders, nlags=NLAGS, alpha=0.05)
band = confint[:, 1] - values

fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

axes[0].bar(range(NLAGS + 1), values, color=PALETTE[0], width=0.6)
axes[0].fill_between(range(NLAGS + 1), -band, band, color=GRID, alpha=0.7)
axes[0].axhline(0, color=INK, linewidth=0.8)
axes[0].set_title("ACF of orders per day")
axes[0].set_ylabel("Autocorrelation")

pvalues, pconfint = pacf(daily.n_orders, nlags=NLAGS, alpha=0.05)
pband = pconfint[:, 1] - pvalues

axes[1].bar(range(NLAGS + 1), pvalues, color=PALETTE[2], width=0.6)
axes[1].fill_between(range(NLAGS + 1), -pband, pband, color=GRID, alpha=0.7)
axes[1].axhline(0, color=INK, linewidth=0.8)
axes[1].set_title("PACF of orders per day")
axes[1].set_ylabel("Partial autocorrelation")
axes[1].set_xlabel("Lag in days")

fig.tight_layout()
fig.savefig(FIGURES / "correlogram.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# %% 3.3 partial autocorrelation
# the ACF at lag 2 carries an echo of lag 1, the PACF removes it and leaves
# only the direct effect
pacf_table = pd.DataFrame({
    "acf": values,
    "pacf": pvalues,
    "significant": abs(values) > band,
})
pacf_table.index.name = "lag"
print(pacf_table.head(15))

acf_table.to_csv(RESULTS / "acf_values.csv")
pacf_table.to_csv(RESULTS / "acf_pacf_orders.csv")

# %% 3.4 trend of each series
# fitting a straight line against time to put a number on what the plot shows
t = np.arange(len(daily))

trend = pd.DataFrame([
    (col, *np.polyfit(t, daily[col], 1)[:2], np.corrcoef(t, daily[col])[0, 1])
    for col in ["n_orders", "revenue"]
], columns=["series", "slope_per_day", "intercept", "corr_with_time"])
print(trend)

# conclusion: both series grow at the same relative rate, 0.33 more orders and
# 53 more reais each day, and correlate 0.65 with time. Not stationary, which
# is why the ACF never decays to zero.

# %% 3.5 average ticket over time
# revenue only grows because there are more orders, or also because each order
# is worth more
monthly["ticket"] = monthly.revenue / monthly.n_orders
print(monthly[["n_orders", "revenue", "ticket"]])

first, last = daily.loc[:"2017-08-29"], daily.loc["2018-01-01":]
comparison = pd.DataFrame({
    "orders_per_day": [first.n_orders.mean(), last.n_orders.mean()],
    "revenue_per_day": [first.revenue.mean(), last.revenue.mean()],
    "ticket": [first.revenue.sum() / first.n_orders.sum(),
               last.revenue.sum() / last.n_orders.sum()],
}, index=["2017 Jan-Aug", "2018 Jan-Aug"])
comparison.loc["ratio"] = comparison.iloc[1] / comparison.iloc[0]
print(comparison)

# conclusion: orders and revenue both multiply by about 2.4 between the two
# periods while the average ticket moves 1.5%, from 157.95 to 160.38 reais.
# Olist grew by selling more often, not by selling dearer.

trend.to_csv(RESULTS / "trend.csv", index=False)
comparison.to_csv(RESULTS / "year_comparison.csv")
monthly.to_csv(RESULTS / "monthly_series.csv")

# %% tables for the dashboard
# the three grains stacked on one column, so the front end filters instead of
# reading three files
d = daily.rename_axis("period").reset_index(); d.insert(0, "grain", "daily")
m = monthly.rename_axis("period").reset_index(); m.insert(0, "grain", "monthly")
w = weekday.rename_axis("period").reset_index(); w.insert(0, "grain", "weekday")
pd.concat([d, m, w], ignore_index=True).to_csv(
    TABLES / "timeseries.csv", index=False, float_format="%.4f")

# both series on one table, long
a = pacf_table.rename_axis("lag").reset_index()
a.insert(0, "series", "n_orders")
b = acf_table[["revenue"]].rename(columns={"revenue": "acf"})
b = b.rename_axis("lag").reset_index()
b.insert(0, "series", "revenue"); b["pacf"] = np.nan; b["significant"] = np.nan
pd.concat([a, b], ignore_index=True).to_csv(
    TABLES / "acf.csv", index=False, float_format="%.4f")

# the trend fit and the year comparison, long
g1 = trend.melt(id_vars="series", var_name="measure", value_name="value")
g1 = g1.rename(columns={"series": "item"}); g1.insert(0, "block", "trend")
g2 = comparison.rename_axis("item").reset_index().melt(
    id_vars="item", var_name="measure", value_name="value")
g2.insert(0, "block", "year_comparison")
pd.concat([g1, g2], ignore_index=True).to_csv(
    TABLES / "growth.csv", index=False, float_format="%.4f")
