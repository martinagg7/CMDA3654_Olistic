"""
05 - Hypothesis testing and normality.

- t-tests: freight outside SP, order value at the weekend.
- Shapiro-Wilk and KS normality checks, raw and after log1p.
- Q-Q plots.
"""

# %% setup
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from style import INK, PALETTE

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "data" / "final"
RESULTS = ROOT / "backend" / "results" / "05_hypothesis_tests"
TABLES = FINAL / "tables"
FIGURES = ROOT / "backend" / "figures" / "05_hypothesis_tests"
RESULTS.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

SAMPLE = 5_000
QQ_POINTS = 2_000
SEED = 42

# %% load
orders = pd.read_csv(FINAL / "orders.csv", parse_dates=["order_purchase_timestamp"])
customers = pd.read_csv(FINAL / "customers.csv")
print(orders.shape, customers.shape)


# %% 1.1 the statistic and the effect size
def welch(a, b):
    t, p = stats.ttest_ind(a, b, equal_var=False)
    d = (a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return t, p, d


# conclusion: with this many rows p is almost always 0, so we judge by Cohen's d.

# %% 1.2 test one: shipping cost outside Sao Paulo
# H0: same average freight inside and outside SP.
outside = orders.loc[orders.customer_state != "SP", "freight_value"]
inside = orders.loc[orders.customer_state == "SP", "freight_value"]
t1, p1, d1 = welch(outside, inside)

print(f"outside SP {outside.mean():.2f}   SP {inside.mean():.2f}")
print(f"t = {t1:.4f}   p = {p1:.4f}   d = {d1:.4f}")

# conclusion: 23.51 vs 15.14 reais (55% more), medium effect (d 0.571).
# we reject H0: shipping costs more outside SP.

# %% 1.3 test two: order value at the weekend
# H0: same average order value on weekends and weekdays.
by_order = orders.groupby("order_id").agg(
    payment=("payment_value", "first"),
    purchase=("order_purchase_timestamp", "first"),
)
weekend = by_order.purchase.dt.dayofweek >= 5
t2, p2, d2 = welch(by_order.payment[weekend], by_order.payment[~weekend])

print(f"weekend {by_order.payment[weekend].mean():.2f}   "
      f"weekday {by_order.payment[~weekend].mean():.2f}")
print(f"t = {t2:.4f}   p = {p2:.4f}   d = {d2:.4f}")

# conclusion: 158.57 vs 160.50, p 0.2484, so we keep H0.
# weekends have fewer orders, but each one is worth the same.

tests_t = pd.DataFrame([
    {"test": "freight outside SP vs SP",
     "mean_group_1": outside.mean(), "mean_group_2": inside.mean(),
     "t": t1, "p_value": p1, "cohen_d": d1, "reject_H0": p1 < 0.05},
    {"test": "order value weekend vs weekday",
     "mean_group_1": by_order.payment[weekend].mean(),
     "mean_group_2": by_order.payment[~weekend].mean(),
     "t": t2, "p_value": p2, "cohen_d": d2, "reject_H0": p2 < 0.05},
])
print(tests_t)
tests_t.to_csv(RESULTS / "t_tests.csv", index=False)

# %% 2.1 which variables are checked for normality
# payment_value once per order, so big orders aren't counted twice.
order_view = {"price": orders.price,
              "freight_value": orders.freight_value,
              "payment_value": by_order.payment,
              "product_weight_g": orders.product_weight_g}
customer_view = {col: customers[col] for col in
                 ["Recency", "Monetary", "AvgPrice", "AvgFreight", "AvgWeight",
                  "AvgInstallments", "AvgDeliveryDays", "AvgDelayDays"]}

CHECKS = [("order", order_view), ("customer", customer_view)]

# conclusion: 12 variables, 4 from the order view and 8 from the customer view.

# %% 2.2 normality tests, raw and log1p
def normality(series):
    s = series.dropna().sample(SAMPLE, random_state=SEED)
    z = (s - s.mean()) / s.std()
    return stats.shapiro(s).statistic, stats.kstest(z, "norm").statistic


rows = []
for view, columns in CHECKS:
    for col, raw in columns.items():
        w, ks = normality(raw)
        loggable = raw.min() >= 0
        if loggable:
            logged = np.log1p(raw)
            w_log, ks_log = normality(logged)
            skew_log = logged.skew()
            better = abs(skew_log) < abs(raw.skew())
            transform = "log1p" if better else "leave"
        else:
            w_log = ks_log = skew_log = np.nan
            transform = "cannot log (negatives)"
        rows.append({"view": view, "variable": col,
                     "shapiro_W": w, "shapiro_W_log": w_log,
                     "ks_D": ks, "ks_D_log": ks_log,
                     "skewness": raw.skew(), "skewness_log": skew_log,
                     "transform": transform})

normality_tests = pd.DataFrame(rows)
print(normality_tests.round(4).to_string(index=False))
normality_tests.to_csv(RESULTS / "normality_tests.csv", index=False)

# conclusion: no money or size variable is normal raw; log1p fixes them.
# Recency stays raw, and AvgDelayDays can't be logged (it has negatives).

# %% 2.3 the Q-Q points
def qq(series):
    s = series.dropna().sample(QQ_POINTS, random_state=SEED)
    theoretical, ordered = stats.probplot(s, dist="norm", fit=False)
    return theoretical, ordered


points = []
for view, columns in CHECKS:
    for col, raw in columns.items():
        versions = [("raw", raw)]
        if raw.min() >= 0:
            versions.append(("log1p", np.log1p(raw)))
        for state, series in versions:
            theoretical, ordered = qq(series)
            points.append(pd.DataFrame({"view": view, "variable": col, "state": state,
                                        "theoretical": theoretical, "ordered": ordered}))

qq_points = pd.concat(points, ignore_index=True)
print(qq_points.shape, "|", qq_points.groupby(["view", "variable", "state"]).ngroups, "series")
qq_points.to_csv(RESULTS / "qq_points.csv", index=False, float_format="%.4f")

# conclusion: 23 series of 2,000 points, saved for the dashboard.


# %% 2.4 the Q-Q plots
def draw_qq(view, cols, filename, title):
    fig, axes = plt.subplots(2, len(cols), figsize=(2.6 * len(cols), 7.2))
    for j, col in enumerate(cols):
        sub = qq_points[(qq_points.view == view) & (qq_points.variable == col)]
        states = sub.state.unique()
        for i in range(2):
            ax = axes[i, j]
            state = states[i] if i < len(states) else states[0]
            s = sub[sub.state == state]
            ax.scatter(s.theoretical, s.ordered, s=4, color=PALETTE[0], alpha=0.75)
            slope, intercept = np.polyfit(s.theoretical, s.ordered, 1)
            line = np.array([s.theoretical.min(), s.theoretical.max()])
            ax.plot(line, slope * line + intercept, color="#6B7670", linewidth=1)
            ax.set_title(f"{col}\n{state}")
            if j == 0:
                ax.set_ylabel("Ordered values")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


draw_qq("order", list(order_view), "qq_order_view.png", "Q-Q plots, order view")
draw_qq("customer", list(customer_view), "qq_customer_view.png", "Q-Q plots, customer view")

# conclusion: raw data curves up on the right (long tail of big orders).
# after log1p the points straighten out, except Recency.

# %% tables for the dashboard
tests_t.to_csv(TABLES / "tests_t.csv", index=False, float_format="%.4f")
normality_tests.to_csv(TABLES / "tests_normality.csv", index=False, float_format="%.4f")
qq_points.to_csv(TABLES / "qq_points.csv", index=False, float_format="%.4f")
