"""
05 - Hypothesis testing and normality.

What this notebook does:
  1. Tests whether freight costs more outside Sao Paulo.
  2. Tests whether orders are worth more at the weekend.
  3. Runs Shapiro-Wilk and Kolmogorov-Smirnov on both views.
  4. Repeats them after log1p and says which transform to use.
  5. Draws the Q-Q plots and writes their points out.


Input:   data/final/orders.csv and data/final/customers.csv
Tables:  backend/results/05_hypothesis_tests/ and data/final/tables/
Figures: backend/figures/05_hypothesis_tests/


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

SAMPLE = 5_000      # scipy warns that Shapiro is unreliable past this
QQ_POINTS = 2_000   # enough to draw the tail without a million markers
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


# conclusion: the t says whether a difference exists, Cohen d says whether it is
# big enough to care about. With n in the hundreds of thousands the p-value goes
# to zero on its own, so d is what carries the conclusion.

# %% 1.2 test one: freight outside Sao Paulo
# H0: the mean freight is the same inside and outside SP.
outside = orders.loc[orders.customer_state != "SP", "freight_value"]
inside = orders.loc[orders.customer_state == "SP", "freight_value"]
t1, p1, d1 = welch(outside, inside)

print(f"outside SP {outside.mean():.2f}   SP {inside.mean():.2f}")
print(f"t = {t1:.4f}   p = {p1:.4f}   d = {d1:.4f}")

# conclusion: 23.51 against 15.14 reais, 55% more, and H0 is rejected. d = 0.571
# is a medium effect, which is what holds the claim up: Olist's sellers sit in
# Sao Paulo, so a parcel to anywhere else travels much further. The test runs at
# product-line level, where lines inside one order are not independent, so n is
# inflated and the effect size matters more than the p.

# %% 1.3 test two: order value at the weekend
# H0: the mean order value is the same at the weekend and on weekdays.
by_order = orders.groupby("order_id").agg(
    payment=("payment_value", "first"),
    purchase=("order_purchase_timestamp", "first"),
)
weekend = by_order.purchase.dt.dayofweek >= 5
t2, p2, d2 = welch(by_order.payment[weekend], by_order.payment[~weekend])

print(f"weekend {by_order.payment[weekend].mean():.2f}   "
      f"weekday {by_order.payment[~weekend].mean():.2f}")
print(f"t = {t2:.4f}   p = {p2:.4f}   d = {d2:.4f}")

# conclusion: 158.57 against 160.50, p = 0.2484, so H0 is not rejected. Read
# with the weekday series of notebook 04 it gives the cleanest finding of the
# project: Saturday has a third fewer orders but each one is worth the same.
# The weekend changes how often Brazilians buy, not how much they spend. This
# one is collapsed to one row per order, because the claim is about orders.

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
# payment_value is read once per order, not once per line, because it describes
# the order and repeating it would count the big ones several times.
order_view = {"price": orders.price,
              "freight_value": orders.freight_value,
              "payment_value": by_order.payment,
              "product_weight_g": orders.product_weight_g}
customer_view = {col: customers[col] for col in
                 ["Recency", "Monetary", "AvgPrice", "AvgFreight", "AvgWeight",
                  "AvgInstallments", "AvgDeliveryDays", "AvgDelayDays"]}

CHECKS = [("order", order_view), ("customer", customer_view)]

# conclusion: the four money and size variables of the order view, and the eight
# the customer view is built from. Twelve in all.

# %% 2.2 Shapiro-Wilk and Kolmogorov-Smirnov, before and after log1p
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

# conclusion: Shapiro returns a W between 0 and 1 where 1 is the perfect normal;
# KS returns the largest gap from the theoretical normal, so there 0 is the good
# end. No money or size variable is normal raw, W between 0.41 and 0.62, and
# log1p fixes all of them: Monetary goes 0.47 to 0.99.
# Recency is the documented exception. It is already almost symmetric raw
# (skew 0.45) and the log makes it worse (-1.28), so it is left alone.
# AvgDelayDays cannot be logged at all: it is negative when an order arrives
# early, which is most of the time.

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

# conclusion: 23 series of 2,000 points. They are written out so the dashboard
# redraws the plot without recomputing the theoretical quantiles.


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

# conclusion: a straight diagonal means normality. Raw, every panel bends up at
# the right: the long tail of large orders. After log1p they straighten, except
# Recency, which was straight to begin with and bends after the transform.

# %% tables for the dashboard
tests_t.to_csv(TABLES / "tests_t.csv", index=False, float_format="%.4f")
normality_tests.to_csv(TABLES / "tests_normality.csv", index=False, float_format="%.4f")
qq_points.to_csv(TABLES / "qq_points.csv", index=False, float_format="%.4f")
