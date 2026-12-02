"""
02 - Exploratory data analysis.

What this notebook does:
  1. Describes the three categorical variables and their commonest levels.
  2. Describes the nine numeric ones: statistics, skew, ranges and outliers.
  3. Measures how the variables relate: covariance and correlation.
  4. Measures how the 27 states relate, with three distance metrics.

The decisions taken here feed the feature engineering in 03.

Input:   data/processed/orders_clean.csv
Tables:  backend/results/02_eda/ and data/final/tables/
Figures: backend/figures/02_eda/
"""

# %% setup
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from style import GRID, INK, PALETTE

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "backend" / "results" / "02_eda"
TABLES = ROOT / "data" / "final" / "tables"
FIGURES = ROOT / "backend" / "figures" / "02_eda"
RESULTS.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

# %% load the clean table
date_cols = ["order_purchase_timestamp", "order_approved_at",
             "order_delivered_carrier_date", "order_delivered_customer_date",
             "order_estimated_delivery_date", "shipping_limit_date"]

df = pd.read_csv(PROCESSED / "orders_clean.csv", parse_dates=date_cols)
print(df.shape)

# %% 1.1 which columns are categorical
categorical_cols = ["product_category_name", "customer_state", "payment_type"]

overview = pd.DataFrame({
    "n_levels": df[categorical_cols].nunique(),
    "mode": [df[c].mode().iat[0] for c in categorical_cols],
    "mode_pct": [df[c].value_counts(normalize=True).iat[0] * 100
                 for c in categorical_cols],
})
print(overview)

# conclusion: one level dominates two of the three. SP alone is 42% of orders
# and credit_card 76% of payments, both worth reporting as sampling bias.

# %% 1.2 distinct values of the low-cardinality ones
print(df.payment_type.value_counts())
print()
print(df.customer_state.value_counts())

# %% 1.3 do the values make sense
print("states:", sorted(df.customer_state.unique()))


print("\npayment types:", sorted(df.payment_type.unique()))

# %% 1.4 top 10 of each
for col in categorical_cols:
    counts = df[col].value_counts().head(10)
    pct = counts / len(df) * 100
    print(f"\n{col}")
    print(pd.DataFrame({"n_rows": counts, "pct": pct}))

# %% 1.5 plot the categorical variables
fig, axes = plt.subplots(1, 3, figsize=(17, 5))

for ax, col, color in zip(axes.flat, categorical_cols, PALETTE):
    counts = df[col].value_counts().head(10).sort_values()
    ax.barh(counts.index.astype(str), counts.values, color=color)
    ax.set_title(col)
    ax.set_xlabel("Rows")
    ax.set_ylabel("")
    ax.grid(axis="y", visible=False)
    # headroom so the percentage labels do not run off the axis
    ax.set_xlim(0, counts.max() * 1.22)
    for y, v in enumerate(counts.values):
        ax.text(v, y, f" {v / len(df) * 100:.2f}%", va="center", fontsize=8)

fig.suptitle("Categorical variables, top 10 levels")
fig.tight_layout()
fig.savefig(FIGURES / "categorical_top10.png", dpi=150, bbox_inches="tight")
plt.close(fig)

overview.to_csv(RESULTS / "categorical_overview.csv")

# %% 2.1 numeric variables only
# order_item_id is an integer but it counts lines, it is not a measurement
numeric_cols = ["price", "freight_value", "payment_value", "payment_installments",
                "product_weight_g", "product_length_cm", "product_height_cm",
                "product_width_cm", "product_description_lenght"]

num = df[numeric_cols]
print(num.shape)

# %% 2.2 descriptive statistics and skewness
# skew gives the shape, range gives the scale
stats = num.describe().T
stats["skew"] = num.skew()
stats["range"] = stats["max"] - stats["min"]
print(stats[["mean", "50%", "std", "min", "max", "range", "skew"]])

# conclusion: payment_value, price and freight_value are heavily skewed and
# their mean sits well above their median, so a log transform will be needed
# before the PCA. The product dimensions are mild enough to leave alone.

# %% 2.3 logical ranges
# what is impossible for each variable, which is not the same as what is extreme
ranges = pd.DataFrame([
    ("price", "> 0", int((num.price <= 0).sum())),
    ("freight_value", ">= 0, free shipping is valid", int((num.freight_value < 0).sum())),
    ("payment_value", "> 0", int((num.payment_value <= 0).sum())),
    ("payment_installments", ">= 1", int((num.payment_installments < 1).sum())),
    ("product_weight_g", "> 0", int((num.product_weight_g <= 0).sum())),
    ("product_length_cm", "> 0", int((num.product_length_cm <= 0).sum())),
    ("product_height_cm", "> 0", int((num.product_height_cm <= 0).sum())),
    ("product_width_cm", "> 0", int((num.product_width_cm <= 0).sum())),
    ("product_description_lenght", "> 0", int((num.product_description_lenght <= 0).sum())),
], columns=["variable", "expected", "n_invalid"])
print(ranges)

# %% 2.4 histograms
fig, axes = plt.subplots(3, 3, figsize=(15, 11))

for ax, col in zip(axes.flat, numeric_cols):
    ax.hist(num[col], bins=60, color=PALETTE[0])
    ax.set_title(col)
    ax.set_xlabel("")
    ax.set_ylabel("Frequency")
    ax.grid(axis="x", visible=False)

fig.suptitle("Numerical distributions")
fig.tight_layout()
fig.savefig(FIGURES / "numeric_histograms.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# %% 2.5 boxplots
# one panel each, the scales are too far apart to share an axis
fig, axes = plt.subplots(3, 3, figsize=(15, 11))

for ax, col in zip(axes.flat, numeric_cols):
    ax.boxplot(num[col], orientation="vertical", widths=0.5,
               patch_artist=True,
               boxprops={"facecolor": PALETTE[0], "edgecolor": INK},
               medianprops={"color": "white", "linewidth": 1.5},
               flierprops={"marker": ".", "markersize": 2,
                           "markerfacecolor": GRID, "markeredgecolor": GRID})
    ax.set_title(col)
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.grid(axis="x", visible=False)

fig.suptitle("Numerical boxplots")
fig.tight_layout()
fig.savefig(FIGURES / "numeric_boxplots.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# %% 2.6 outliers by the IQR rule
# counting the dots past the whiskers. these are extreme but possible values,
# so none of them is deleted here
q1, q3 = num.quantile(0.25), num.quantile(0.75)
iqr = q3 - q1
low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr

outliers = pd.DataFrame({
    "lower_bound": low,
    "upper_bound": high,
    "n_below": (num < low).sum(),
    "n_above": (num > high).sum(),
})
outliers["n_outliers"] = outliers.n_below + outliers.n_above
outliers["pct"] = outliers.n_outliers / len(num) * 100
print(outliers.sort_values("pct", ascending=False))


# %% 2.7 scales
# PCA maximises variance, so a variable in grams would take over the components
scales = pd.DataFrame({"std": num.std(), "range": num.max() - num.min()})
scales["std_vs_smallest"] = (scales["std"] / scales["std"].min()).round(1)
print(scales.sort_values("std", ascending=False))
print("\nlargest std / smallest std:", round(num.std().max() / num.std().min(), 1))

# conclusion: the spread of product_weight_g is thousands of times that of
# payment_installments, so every variable has to be standardised before the
# PCA, not only centred.

# %% 2.8 covariance matrix

cov = num.cov()
print(cov)

# %% 2.9 correlation matrix
# the same thing scaled, so every cell now sits between -1 and 1
corr = num.corr()
print(corr)

print("\nstrongest pairs:")
pairs = corr.unstack().sort_values(ascending=False)
pairs = pairs[pairs < 1].drop_duplicates()
print(pairs.head(8))

# conclusion: two groups stand out. price with payment_value at 0.76, which is
# the order total being made of the prices of its own lines, and weight with
# the three dimensions between 0.46 and 0.61.
fig, ax = plt.subplots(figsize=(10, 8.5))

im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr)), corr.columns)
ax.grid(visible=False)

for i in range(len(corr)):
    for j in range(len(corr)):
        v = corr.iat[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                color="white" if abs(v) > 0.55 else INK)

cbar = fig.colorbar(im, ax=ax, shrink=0.8)
cbar.set_label("Pearson correlation")
ax.set_title("Pearson correlation")
fig.tight_layout()
fig.savefig(FIGURES / "correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# %% 2.11 scatter plots of the strongly correlated pairs
THRESHOLD = 0.50

strong = corr.unstack()
strong = strong[(strong.abs() >= THRESHOLD) & (strong.abs() < 1)]
strong = strong.sort_values(ascending=False).drop_duplicates()
print(strong)

sample = num.sample(5000, random_state=42)
fig, axes = plt.subplots(1, len(strong), figsize=(4.2 * len(strong), 4.2))

for ax, ((xcol, ycol), r) in zip(np.atleast_1d(axes), strong.items()):
    ax.scatter(sample[xcol], sample[ycol], s=7, alpha=0.2,
               color=PALETTE[0], edgecolors="none")

    slope, intercept = np.polyfit(sample[xcol], sample[ycol], 1)
    xs = np.linspace(sample[xcol].min(), sample[xcol].max(), 100)
    ax.plot(xs, slope * xs + intercept, color=INK, alpha=0.55, linewidth=1.2)


    fmt = f"{slope:.2e}" if abs(slope) < 0.01 else f"{slope:.2f}"
    ax.text(0.03, 0.96, f"y = {fmt}x + {intercept:.2f}", transform=ax.transAxes,
            fontsize=8, color=INK, alpha=0.65, va="top")

    ax.set_title(f"r = {r:.2f}")
    ax.set_xlabel(xcol)
    ax.set_ylabel(ycol)

fig.suptitle(f"Correlated pairs, |r| >= {THRESHOLD:.2f}")
fig.tight_layout()
fig.savefig(FIGURES / "correlated_pairs_scatter.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# conclusion: price and payment_value fall on a straight line, so predicting
# the order total from the price of its own products would be circular.

# %% 2.12 save
stats.to_csv(RESULTS / "numeric_stats.csv")
outliers.to_csv(RESULTS / "numeric_outliers.csv")
cov.to_csv(RESULTS / "covariance_matrix.csv")
corr.to_csv(RESULTS / "correlation_matrix.csv")

# %% 3.1 distance metrics: a profile for each state
# covariance and correlation measure similarity between VARIABLES, down the
# columns. distance measures it between ENTITIES, across the rows, which is the
# question those two cannot answer: which states buy alike.
# on standardised data the Euclidean distance between two variables is just
# sqrt(2n(1-r)), so a distance matrix over the columns would be the correlation
# matrix in disguise. Over the rows it is new information
by_order = df.groupby("order_id").first()
by_order["delivery_days"] = (
    by_order.order_delivered_customer_date
    - by_order.order_purchase_timestamp).dt.total_seconds() / 86400

PROFILE = ["payment_value", "price", "freight_value", "product_weight_g",
           "payment_installments", "delivery_days"]

states = by_order.groupby("customer_state").agg(
    n_orders=("payment_value", "size"),
    **{v: (v, "mean") for v in PROFILE})
states = states.sort_values("n_orders", ascending=False)
print(states.round(2))

# standardised so a variable in grams does not swamp one counted in units
P = (states[PROFILE] - states[PROFILE].mean()) / states[PROFILE].std()

# %% 3.2 three metrics
# Euclidean is the straight line, Manhattan adds the differences up one
# variable at a time, and cosine ignores magnitude and compares only the shape
# of the profile
from sklearn.metrics import pairwise_distances  # noqa: E402

METRICS = ["euclidean", "manhattan", "cosine"]
distances = {m: pd.DataFrame(pairwise_distances(P, metric=m),
                             index=states.index, columns=states.index)
             for m in METRICS}

long = []
for m, D in distances.items():
    block = D.stack().rename("distance").rename_axis(["state_a", "state_b"]).reset_index()
    block.insert(0, "metric", m)
    long.append(block[block.state_a < block.state_b])
state_distances = pd.concat(long, ignore_index=True)

for m in METRICS:
    block = state_distances[state_distances.metric == m]
    closest = block.nsmallest(3, "distance")
    farthest = block.nlargest(3, "distance")
    print(f"\n{m}:")
    print("  most alike: " + ", ".join(
        f"{r.state_a}-{r.state_b} ({r.distance:.2f})" for r in closest.itertuples()))
    print("  most apart: " + ", ".join(
        f"{r.state_a}-{r.state_b} ({r.distance:.2f})" for r in farthest.itertuples()))

# do the three metrics agree on the ordering of the pairs?
wide = state_distances.pivot_table(index=["state_a", "state_b"],
                                   columns="metric", values="distance")
print("\nrank correlation between the metrics:")
print(wide.corr(method="spearman").round(3))

# conclusion: Brazil splits in two. The closest states to Sao Paulo are PR at
# 1.30 and MG at 1.64; the furthest are PB at 7.42 and AL at 6.74. Euclidean
# and Manhattan rank them almost identically (Spearman 0.98) but cosine does
# not (0.82), because it ignores magnitude and compares only the shape of the
# profile. Which metric is used has to be stated.

# %% 3.3 how far is each state from Sao Paulo
# SP is 42% of the orders, so everything else is read against it
vs_sp = pd.DataFrame({m: distances[m]["SP"] for m in METRICS})
vs_sp.insert(0, "n_orders", states.n_orders)
vs_sp = vs_sp.sort_values("euclidean")
print(vs_sp.round(2))

# %% 3.4 the distance matrix as a heatmap
# the states keep the order of the table, commonest first
D = distances["euclidean"]

fig, ax = plt.subplots(figsize=(9.5, 8.5))
im = ax.imshow(D, cmap="YlGnBu", vmin=0)
ax.set_xticks(range(len(D)), D.columns, rotation=90, fontsize=8)
ax.set_yticks(range(len(D)), D.index, fontsize=8)
ax.grid(visible=False)

cbar = fig.colorbar(im, ax=ax, shrink=0.8)
cbar.set_label("Euclidean distance between state profiles")
ax.set_title("How differently each state buys")
ax.set_xlabel("State")
ax.set_ylabel("State")

fig.tight_layout()
fig.savefig(FIGURES / "state_distances.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# %% 3.6 save
states.to_csv(RESULTS / "state_profiles.csv")
state_distances.to_csv(RESULTS / "state_distances.csv", index=False,
                       float_format="%.4f")
vs_sp.to_csv(RESULTS / "state_distance_to_sp.csv")

# %% tables for the dashboard
# describe and the IQR bounds share an index, so they go out as one table
numeric_summary = stats.join(outliers).rename_axis("variable").reset_index()
numeric_summary = numeric_summary.rename(
    columns={"25%": "q1", "50%": "median", "75%": "q3", "pct": "pct_outliers"})
numeric_summary.to_csv(TABLES / "numeric_summary.csv", index=False,
                       float_format="%.4f")

# every level of every categorical, long, so one file covers the three
levels = []
for col in categorical_cols:
    block = df[col].value_counts().rename("n").rename_axis("level").reset_index()
    block.insert(0, "variable", col)
    block["pct"] = block.n / len(df) * 100
    block["rank"] = np.arange(1, len(block) + 1)
    block["n_levels"] = df[col].nunique()
    levels.append(block)
pd.concat(levels, ignore_index=True).to_csv(
    TABLES / "categorical_levels.csv", index=False, float_format="%.4f")

# correlation and covariance per pair, long
similarity = (corr.stack().rename("pearson")
              .rename_axis(["var_a", "var_b"]).reset_index()
              .merge(cov.stack().rename("covariance")
                     .rename_axis(["var_a", "var_b"]).reset_index(),
                     on=["var_a", "var_b"]))
similarity.to_csv(TABLES / "similarity.csv", index=False, float_format="%.4f")

states.rename_axis("state").reset_index().to_csv(
    TABLES / "state_profiles.csv", index=False, float_format="%.4f")
state_distances.to_csv(TABLES / "state_distances.csv", index=False,
                       float_format="%.4f")
vs_sp.rename_axis("state").reset_index().to_csv(
    TABLES / "state_distance_to_sp.csv", index=False, float_format="%.4f")
