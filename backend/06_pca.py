"""
06 - PCA: seven customer variables down to two.

- Pick the variables and check correlations.
- Log-transform and standardise.
- Eigenvalues, and choose how many components to keep.
- Eigenvectors, contributions and loadings.
- Project the customers onto the plane.

Input:   data/final/customers.csv
Tables:  backend/results/06_pca/
Figures: backend/figures/06_pca/
Scores:  data/processed/customers_pca.csv
"""

# %% setup
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from style import GRID, INK, PALETTE

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "data" / "final"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "backend" / "results" / "06_pca"
TABLES = ROOT / "data" / "final" / "tables"
FIGURES = ROOT / "backend" / "figures" / "06_pca"
RESULTS.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

# %% load
customers = pd.read_csv(FINAL / "customers.csv")
print(customers.shape)

# %% 1.1 which variables go in
pca_cols = ["Monetary", "AvgPrice", "AvgFreight", "AvgWeight", "AvgInstallments",
            "AvgDeliveryDays", "AvgDelayDays"]

X = customers[pca_cols].copy()
print(X.shape)
print(X.describe().T[["mean", "50%", "std", "min", "max"]])

# conclusion: seven variables, five about the purchase and two about delivery.

# %% 1.2 correlation matrix of the inputs
corr_raw = X.corr()
print(corr_raw.round(2))

pairs = corr_raw.unstack()
pairs = pairs[pairs < 1].drop_duplicates().sort_values(ascending=False)
print("\nstrongest pairs:")
print(pairs.head(5).round(2))

fig, ax = plt.subplots(figsize=(8, 7))

im = ax.imshow(corr_raw, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr_raw)), corr_raw.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr_raw)), corr_raw.columns)
ax.grid(visible=False)

for i in range(len(corr_raw)):
    for j in range(len(corr_raw)):
        v = corr_raw.iat[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                color="white" if abs(v) > 0.55 else INK)

cbar = fig.colorbar(im, ax=ax, shrink=0.8)
cbar.set_label("Pearson correlation")
ax.set_title("Correlation of the PCA inputs, before the transform")
ax.set_xlabel("Variable")
ax.set_ylabel("Variable")

fig.tight_layout()
fig.savefig(FIGURES / "correlation_inputs.png", dpi=150, bbox_inches="tight")
plt.close(fig)

corr_raw.to_csv(RESULTS / "correlation_inputs.csv")

# conclusion: two groups, purchase (0.20 to 0.90) and delivery (0.61).
# we expect one component per group.

# %% 1.3 transformations
# no log for AvgDelayDays, it can be negative.
log_cols = ["Monetary", "AvgPrice", "AvgFreight", "AvgWeight", "AvgInstallments",
            "AvgDeliveryDays"]
X[log_cols] = np.log1p(X[log_cols])

print(pd.DataFrame({"skew_before": customers[pca_cols].skew(),
                    "skew_after": X.skew()}).round(2))

# conclusion: after the log every skew is below 0.80.

# %% 1.4 standardising
scaler = StandardScaler().fit(X)
Z = pd.DataFrame(scaler.transform(X), columns=pca_cols)

print("column means of Z:", Z.mean().abs().max().round(10))
print("column sds of Z:  ", Z.std().round(2).unique())

# conclusion: every column has mean 0 and sd 1, so units don't matter.

# %% 1.5 covariance matrix C
pca = PCA().fit(Z)
C = pd.DataFrame(pca.get_covariance(), index=pca_cols, columns=pca_cols)
print(C.round(2))
print("\ntrace of C:", round(np.trace(C), 2), " variables:", len(pca_cols))

# conclusion: C is the correlation matrix; total variance is 7.00.

# %% 1.6 eigenvalues
eigvals = pca.explained_variance_
comp_names = [f"PC{i + 1}" for i in range(len(pca_cols))]
print("eigenvalues:", eigvals.round(2))

# check: eigenvalues add up to the trace.
print("sum of eigenvalues:", round(eigvals.sum(), 2),
      " trace of C:", round(np.trace(C), 2))

condition_number = pca.singular_values_[0] / pca.singular_values_[-1]
print("smallest eigenvalue:", round(eigvals[-1], 2))
print("condition number of Z:", round(condition_number, 2))

# conclusion: eigenvalues add up to 7.00, no variance lost.
# condition number 6.36, so collinearity is not a concern.

# %% 1.7 explained variance
variance = pd.DataFrame({
    "eigenvalue": eigvals,
    "explained_pct": pca.explained_variance_ratio_ * 100,
}, index=comp_names)
variance["cumulative_pct"] = variance.explained_pct.cumsum()
print(variance.round(2))

k = 2
print(f"\nkeeping k = {k}  ({variance.cumulative_pct.iloc[k - 1]:.2f}% of the variance)")

# conclusion: PC1 42.81% and PC2 20.09%, together 62.89%.

# %% 1.8 variance of each component
fig, ax = plt.subplots(figsize=(8, 4.8))

bars = ax.bar(comp_names, variance.explained_pct, color=PALETTE[0], width=0.62)
for bar, value in zip(bars, variance.explained_pct):
    ax.annotate(f"{value:.2f}", (bar.get_x() + bar.get_width() / 2, value),
                textcoords="offset points", xytext=(0, 4), ha="center",
                fontsize=9, color=INK)

ax.set_title("Variance explained by each component")
ax.set_xlabel("Component")
ax.set_ylabel("Variance explained (%)")
ax.set_ylim(0, variance.explained_pct.max() * 1.15)
ax.grid(axis="x", visible=False)

fig.tight_layout()
fig.savefig(FIGURES / "scree_plot.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# conclusion: clear elbow after PC2 (42.81, 20.09, then 12.46).

# %% 1.9 cumulative variance and k
fig, ax = plt.subplots(figsize=(8, 4.8))
comps = range(1, len(eigvals) + 1)

ax.plot(comps, variance.cumulative_pct, marker="o", color=PALETTE[0],
        linewidth=1.6, label="Cumulative variance")
for x, value in zip(comps, variance.cumulative_pct):
    ax.annotate(f"{value:.2f}", (x, value), textcoords="offset points",
                xytext=(0, 9), ha="center", fontsize=9, color=INK)

ax.axvline(k, color=PALETTE[1], linewidth=1.3, linestyle="--",
           label=f"k = {k}  ({variance.cumulative_pct.iloc[k - 1]:.2f}%)")
ax.scatter([k], [variance.cumulative_pct.iloc[k - 1]], s=130, zorder=5,
           facecolor="white", edgecolor=PALETTE[1], linewidth=2)

ax.set_title("Cumulative variance and the number of components kept")
ax.set_xlabel("Number of components")
ax.set_ylabel("Cumulative variance explained (%)")
ax.set_ylim(0, 112)
ax.legend(loc="lower right")

fig.tight_layout()
fig.savefig(FIGURES / "cumulative_variance.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# conclusion: k = 2 keeps 62.89%, backed by the elbow.

# %% 1.10 eigenvectors
# flip signs so PC1 grows with purchase size and PC2 with late delivery.
vectors = pca.components_.T
flip = np.where(vectors[np.abs(vectors).argmax(axis=0), range(len(pca_cols))] < 0, -1, 1)
vectors = vectors * flip

V = pd.DataFrame(vectors, index=pca_cols, columns=comp_names)
print(V.round(2))
print("\nV.T @ V is the identity:",
      np.allclose(V.to_numpy().T @ V.to_numpy(), np.eye(len(pca_cols))))

# conclusion: the new axes are perpendicular and have length one.

# %% 1.11 contribution of each variable to each component
# squared weights as %, each column adds up to 100.
contribution = (V ** 2) * 100
print(contribution.round(2))
print("\ncolumns add up to:", contribution.sum().round(2).unique())

fig, ax = plt.subplots(figsize=(10.5, 5))
width = 0.8 / k
pos = np.arange(len(pca_cols))

for i in range(k):
    name = comp_names[i]
    offset = (i - (k - 1) / 2) * width
    bars = ax.bar(pos + offset, contribution[name], width, color=PALETTE[i],
                  label=f"{name} ({variance.explained_pct.iloc[i]:.2f}%)")
    for bar, value in zip(bars, contribution[name]):
        ax.annotate(f"{value:.2f}", (bar.get_x() + bar.get_width() / 2, value),
                    textcoords="offset points", xytext=(0, 3), ha="center",
                    fontsize=7.5, color=INK)

ax.set_xticks(pos, pca_cols, rotation=20, ha="right")
ax.set_title("Contribution of each variable to each component  ($v_{ij}^2$)")
ax.set_xlabel("Variable")
ax.set_ylabel("Share of the component (%)")
ax.set_ylim(0, contribution.iloc[:, :k].to_numpy().max() * 1.22)
ax.grid(axis="x", visible=False)
ax.legend()

fig.tight_layout()
fig.savefig(FIGURES / "variable_contribution.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# conclusion: PC1 mixes five variables (none above 27.30%).
# PC2 is AvgDeliveryDays 47.41% and AvgDelayDays 46.36%.

# %% 1.12 variance of each variable held by the first k components
# share of each variable's variance held by each component (rows add to 100).
held = pd.DataFrame(
    (V.to_numpy() ** 2) * eigvals / np.diag(C.to_numpy())[:, None] * 100,
    index=pca_cols, columns=comp_names)
print(held.round(2))
print("\nrows add up to:", held.sum(axis=1).round(2).unique())

held_cum = held.cumsum(axis=1).iloc[:, :k]
print(f"\nvariance of each variable kept with {k} components:")
print(held_cum.iloc[:, -1].round(2))

fig, ax = plt.subplots(figsize=(10.5, 5))

for i in range(k):
    offset = (i - (k - 1) / 2) * width
    label = "k = 1 (PC1)" if i == 0 else f"k = {i + 1} (PC1..PC{i + 1})"
    bars = ax.bar(pos + offset, held_cum.iloc[:, i], width, color=PALETTE[2],
                  alpha=1.0 if i == 0 else 0.45, label=label)
    for bar, value in zip(bars, held_cum.iloc[:, i]):
        ax.annotate(f"{value:.2f}", (bar.get_x() + bar.get_width() / 2, value),
                    textcoords="offset points", xytext=(0, 3), ha="center",
                    fontsize=7.5, color=INK)

ax.set_xticks(pos, pca_cols, rotation=20, ha="right")
ax.set_title("Variance of each variable captured by the first k components")
ax.set_xlabel("Variable")
ax.set_ylabel("Variance of the variable explained (%)")
ax.set_ylim(0, 112)
ax.grid(axis="x", visible=False)
ax.legend()

fig.tight_layout()
fig.savefig(FIGURES / "variance_held.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# conclusion: with k = 2, Monetary keeps 83.53% but AvgInstallments only 30.89%.

# %% 1.13 scores
Y = pd.DataFrame(pca.transform(Z) * flip, columns=comp_names)
print(Y.head().round(2))

print("\nvariance of the scores:", Y.var().round(2).to_numpy())
print("eigenvalues:          ", eigvals.round(2))

# conclusion: score variances match the eigenvalues; each customer is now 2 numbers.

# %% 1.14 the loadings
# correlation between each variable and each component.
loadings = V.iloc[:, :k] * np.sqrt(eigvals[:k])
print(loadings.round(2))

xlabel = f"PC1 ({variance.explained_pct.iloc[0]:.2f}%)  -  size of the purchase"
ylabel = f"PC2 ({variance.explained_pct.iloc[1]:.2f}%)  -  slow and late delivery"

loadings.to_csv(RESULTS / "loadings.csv")

# conclusion: purchase variables load on PC1 (0.53 to 0.90), delivery ones on PC2.

# %% 1.15 the customers on the plane
fig, ax = plt.subplots(figsize=(8.5, 7))

sc = ax.scatter(Y.PC1, Y.PC2, s=2, alpha=0.3,
                c=np.log1p(customers.Monetary), cmap="viridis", edgecolors="none")
cbar = fig.colorbar(sc, ax=ax, shrink=0.85)
cbar.set_label("log(1 + Monetary)")
cbar.solids.set_alpha(1)

ax.axhline(0, color=GRID, linewidth=0.8)
ax.axvline(0, color=GRID, linewidth=0.8)
ax.set_title(f"The customers, coloured by how much they spent  (n = {len(Y):,})")
ax.set_xlabel(xlabel)
ax.set_ylabel(ylabel)

fig.tight_layout()
fig.savefig(FIGURES / "customers_plane.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# conclusion: colour grows left to right, so PC1 is purchase size.
# the tail only goes up: orders can be very late, never very early.

# %% 1.16 save
scores = Y.iloc[:, :k].copy()
scores.insert(0, "customer_unique_id", customers.customer_unique_id)
scores.to_csv(PROCESSED / "customers_pca.csv", index=False, float_format="%.4f")

variance.to_csv(RESULTS / "explained_variance.csv")
V.to_csv(RESULTS / "eigenvectors.csv")
contribution.to_csv(RESULTS / "variable_contribution.csv")
held.to_csv(RESULTS / "variance_held.csv")

summary = pd.DataFrame([
    ("variables in", len(pca_cols)),
    ("trace of C", round(np.trace(C), 2)),
    ("sum of eigenvalues", round(eigvals.sum(), 2)),
    ("smallest eigenvalue", round(eigvals[-1], 2)),
    ("largest singular value", round(pca.singular_values_[0], 2)),
    ("smallest singular value", round(pca.singular_values_[-1], 2)),
    ("condition number of Z", round(condition_number, 2)),
    ("k kept", k),
    ("variance kept (%)", round(variance.cumulative_pct.iloc[k - 1], 2)),
], columns=["check", "value"])
summary.to_csv(RESULTS / "pca_summary.csv", index=False)
print(summary)

# %% tables for the dashboard
variance.rename_axis("component").reset_index().to_csv(
    TABLES / "pca_components.csv", index=False, float_format="%.4f")

pca_variables = pd.DataFrame({
    "eigvec_PC1": V.PC1, "eigvec_PC2": V.PC2,
    "loading_PC1": loadings.PC1, "loading_PC2": loadings.PC2,
    "contrib_PC1": contribution.PC1, "contrib_PC2": contribution.PC2,
    "held_PC1": held.PC1, "held_PC2": held.PC2,
    "held_cumulative_k2": held.PC1 + held.PC2,
})
pca_variables.rename_axis("variable").reset_index().to_csv(
    TABLES / "pca_variables.csv", index=False, float_format="%.4f")

scores.to_csv(TABLES / "pca_scores.csv", index=False, float_format="%.4f")
