"""
04 - Time series and autocorrelation.

  1. Build the daily orders and revenue series.
  2. Trim the empty start.
  3. Look for the weekly cycle.
  4. Check it with the ACF.
  5. Fit a trend and compare 2017 with 2018.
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
# one row per order before summing
orders = pd.read_csv(FINAL / "orders.csv",
                     usecols=["order_id", "order_purchase_timestamp", "payment_value"],
                     parse_dates=["order_purchase_timestamp"])
orders = orders.groupby("order_id").first()
orders["day"] = orders.order_purchase_timestamp.dt.normalize()

daily = orders.groupby("day").agg(n_orders=("payment_value", "size"),
                                  revenue=("payment_value", "sum"))

daily = daily.asfreq("D").fillna(0)
print(daily.shape)
print(daily.head())

# %% 1.2 coverage
# orders per month, to see where the series starts
monthly = daily.n_orders.resample("ME").sum()
print(monthly.head(8))
print("...")
print(monthly.tail(3))

# conclusion: real volume starts in January 2017, so we cut the series there.

# %% 1.3 trim the series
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

# conclusion: Black Friday (24 Nov 2017) has 1,140 orders, 7.3 times the average.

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
# look for the weekly pattern
by_dow = daily.copy()
by_dow["dow"] = by_dow.index.day_name()
order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

weekday = by_dow.groupby("dow")[["n_orders", "revenue"]].mean().reindex(order)
weekday["pct_vs_monday"] = weekday.n_orders / weekday.n_orders.iloc[0] * 100
print(weekday)

# conclusion: orders fall from Monday to Saturday (32.98% lower) and recover
# on Sunday, a weekly cycle.

# %% 2.2 monthly series
# group by month to see the trend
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
# autocorrelation up to 40 days
NLAGS = 40

acf_table = pd.DataFrame({
    "n_orders": acf(daily.n_orders, nlags=NLAGS),
    "revenue": acf(daily.revenue, nlags=NLAGS),
})
acf_table.index.name = "lag"
print(acf_table.head(15))

# conclusion: the ACF bumps at lags 7 and 14 (weekly cycle) and never
# reaches zero, so the series is not stationary.

# %% 3.2 correlogram
# bars past the band are significant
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
# the PACF keeps only the direct effect of each lag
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
# fit a straight line against time
t = np.arange(len(daily))

trend = pd.DataFrame([
    (col, *np.polyfit(t, daily[col], 1)[:2], np.corrcoef(t, daily[col])[0, 1])
    for col in ["n_orders", "revenue"]
], columns=["series", "slope_per_day", "intercept", "corr_with_time"])
print(trend)

# conclusion: +0.33 orders and +53 reais per day, both correlate 0.65 with time.

# %% 3.5 average ticket over time
# does each order get more expensive over time?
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

# conclusion: orders and revenue grow about 2.4 times, the ticket only 1.5%.
# Olist grew by selling more, not by charging more.

trend.to_csv(RESULTS / "trend.csv", index=False)
comparison.to_csv(RESULTS / "year_comparison.csv")
monthly.to_csv(RESULTS / "monthly_series.csv")

# %% tables for the dashboard
d = daily.rename_axis("period").reset_index(); d.insert(0, "grain", "daily")
m = monthly.rename_axis("period").reset_index(); m.insert(0, "grain", "monthly")
w = weekday.rename_axis("period").reset_index(); w.insert(0, "grain", "weekday")
pd.concat([d, m, w], ignore_index=True).to_csv(
    TABLES / "timeseries.csv", index=False, float_format="%.4f")

a = pacf_table.rename_axis("lag").reset_index()
a.insert(0, "series", "n_orders")
b = acf_table[["revenue"]].rename(columns={"revenue": "acf"})
b = b.rename_axis("lag").reset_index()
b.insert(0, "series", "revenue"); b["pacf"] = np.nan; b["significant"] = np.nan
pd.concat([a, b], ignore_index=True).to_csv(
    TABLES / "acf.csv", index=False, float_format="%.4f")

g1 = trend.melt(id_vars="series", var_name="measure", value_name="value")
g1 = g1.rename(columns={"series": "item"}); g1.insert(0, "block", "trend")
g2 = comparison.rename_axis("item").reset_index().melt(
    id_vars="item", var_name="measure", value_name="value")
g2.insert(0, "block", "year_comparison")
pd.concat([g1, g2], ignore_index=True).to_csv(
    TABLES / "growth.csv", index=False, float_format="%.4f")
