"""
07 - Clustering: what kinds of buyer Olist has.

- k-means on the PCA plane for k from 1 to 10.
- Choose k with the elbow and the silhouette.
- Profile each segment.
- Flag customers far from their centroid.

Input:   data/processed/customers_pca.csv and data/final/customers.csv
Tables:  backend/results/07_clustering/ and data/final/tables/
Figures: backend/figures/07_clustering/
"""

# %% setup
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, silhouette_score

from style import GRID, INK, PALETTE

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "data" / "final"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "backend" / "results" / "07_clustering"
TABLES = ROOT / "data" / "final" / "tables"
FIGURES = ROOT / "backend" / "figures" / "07_clustering"
RESULTS.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
K_RANGE = range(1, 11)        # k from 1 to 10
SILHOUETTE_SAMPLE = 10000

# %% 1.1 the data
# cluster on the PCA scores, so no variable dominates the distance.
scores = pd.read_csv(PROCESSED / "customers_pca.csv")
customers = pd.read_csv(FINAL / "customers.csv")
Y = scores[["PC1", "PC2"]].to_numpy()
print(scores.shape)
print(scores[["PC1", "PC2"]].describe().T[["mean", "std", "min", "max"]].round(2))

# %% 1.2 k-means for k = 1 to 10
# k-means++ start, 10 runs per k, keep the best one.
rows = []
for k in K_RANGE:
    km = KMeans(n_clusters=k, init="k-means++", n_init=10,
                random_state=RANDOM_STATE).fit(Y)
    sil = (silhouette_score(Y, km.labels_, sample_size=SILHOUETTE_SAMPLE,
                            random_state=RANDOM_STATE) if k > 1 else np.nan)
    rows.append((k, km.inertia_, sil))

selection = pd.DataFrame(rows, columns=["k", "wss", "silhouette"])
selection["wss_drop_pct"] = -selection.wss.pct_change() * 100
print(selection.round(4).to_string(index=False))

# conclusion: silhouette is highest at k = 2 (0.3893), still 0.3537 at k = 4.
# WSS is still dropping 25.08% at k = 4.

# %% 1.3 the elbow
# the elbow is where WSS stops falling fast.
K = 4

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.plot(selection.k, selection.wss, marker="o", color=PALETTE[0], linewidth=1.6,
        label="Within-cluster sum of squares")
for x, value in zip(selection.k, selection.wss):
    ax.annotate(f"{value/1000:.1f}k", (x, value), textcoords="offset points",
                xytext=(0, 9), ha="center", fontsize=8.5, color=INK)

ax.axvline(K, color=PALETTE[1], linewidth=1.3, linestyle="--", label=f"k = {K}")
ax.scatter([K], [selection.wss[selection.k == K]], s=130, zorder=5,
           facecolor="white", edgecolor=PALETTE[1], linewidth=2)

ax.set_title("The elbow: within-cluster sum of squares against k")
ax.set_xlabel("Number of clusters k")
ax.set_ylabel("WSS")
ax.set_xticks(list(K_RANGE))
ax.set_ylim(0, selection.wss.max() * 1.12)
ax.legend()

fig.tight_layout()
fig.savefig(FIGURES / "elbow.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# %% 1.4 the silhouette
# silhouette goes from -1 to 1; near 0 means the clusters overlap.
sil = selection.dropna(subset=["silhouette"])

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.plot(sil.k, sil.silhouette, marker="o", color=PALETTE[0], linewidth=1.6,
        label="Average silhouette")
for x, value in zip(sil.k, sil.silhouette):
    ax.annotate(f"{value:.4f}", (x, value), textcoords="offset points",
                xytext=(0, 9), ha="center", fontsize=8.5, color=INK)

best = int(sil.loc[sil.silhouette.idxmax(), "k"])
ax.axvline(best, color=GRID, linewidth=1.3, linestyle=":",
           label=f"highest silhouette (k = {best})")
ax.axvline(K, color=PALETTE[1], linewidth=1.3, linestyle="--", label=f"k chosen = {K}")

ax.set_title(f"The silhouette, averaged over a sample of {SILHOUETTE_SAMPLE:,}")
ax.set_xlabel("Number of clusters k")
ax.set_ylabel("Average silhouette")
ax.set_xticks(list(sil.k))
ax.set_ylim(0, sil.silhouette.max() * 1.25)
ax.legend()

fig.tight_layout()
fig.savefig(FIGURES / "silhouette_k.png", dpi=150, bbox_inches="tight")
plt.close(fig)

selection.to_csv(RESULTS / "k_selection.csv", index=False)

# %% 1.5 the decision
# k = 4: silhouette barely drops, and it keeps the delivery axis (PC2).
# k = 2 would only split on PC1.
print(f"\nhighest silhouette at k = {best} ({sil.silhouette.max():.4f})")
print(f"k chosen = {K} (silhouette {selection.silhouette[selection.k == K].iat[0]:.4f}, "
      f"WSS still dropping {selection.wss_drop_pct[selection.k == K].iat[0]:.2f}%)")

# %% 1.6 fit at the chosen k
km = KMeans(n_clusters=K, init="k-means++", n_init=10,
            random_state=RANDOM_STATE).fit(Y)
labels = km.labels_
centroids = pd.DataFrame(km.cluster_centers_, columns=["PC1", "PC2"])
centroids.index.name = "cluster"
print(centroids.round(3))
print("\niterations to converge:", km.n_iter_)
print("sizes:", np.bincount(labels))

# conclusion: four segments of 16.73%, 31.33%, 36.89% and 15.05%.

# %% 1.7 silhouette per point and per cluster
# silhouette per customer; negative means closer to another cluster.
rng = np.random.default_rng(RANDOM_STATE)
idx = rng.choice(len(Y), SILHOUETTE_SAMPLE, replace=False)
sample_sil = silhouette_samples(Y[idx], labels[idx])
sample_lab = labels[idx]

per_cluster = pd.DataFrame({
    "silhouette_mean": [sample_sil[sample_lab == c].mean() for c in range(K)],
    "pct_negative": [(sample_sil[sample_lab == c] < 0).mean() * 100 for c in range(K)],
}, index=pd.Index(range(K), name="cluster"))
print(per_cluster.round(4))

# conclusion: clusters 1 and 2 are solid (0.39 and 0.38).
# clusters 0 and 3 are looser; 10.77% of cluster 3 is negative.

fig, ax = plt.subplots(figsize=(8, 6))
lower = 10
for c in range(K):
    vals = np.sort(sample_sil[sample_lab == c])
    upper = lower + len(vals)
    ax.fill_betweenx(np.arange(lower, upper), 0, vals,
                     facecolor=PALETTE[c], alpha=0.85, linewidth=0)
    ax.text(-0.06, lower + len(vals) / 2, f"cluster {c}", fontsize=9,
            color=INK, ha="right", va="center")
    lower = upper + 10

overall = sample_sil.mean()
ax.axvline(overall, color=INK, linewidth=1.4, linestyle="--",
           label=f"Average = {overall:.4f}")
ax.axvline(0, color=GRID, linewidth=1)
ax.set_title(f"Silhouette of each customer, k = {K}  (sample of {SILHOUETTE_SAMPLE:,})")
ax.set_xlabel("Silhouette coefficient")
ax.set_ylabel("Customers, grouped by cluster")
ax.set_yticks([])
ax.set_xlim(-0.35, 1)
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right")

fig.tight_layout()
fig.savefig(FIGURES / "silhouette_plot.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# %% 1.8 the clusters on the plane
fig, ax = plt.subplots(figsize=(8.5, 7))
for c in range(K):
    m = labels == c
    ax.scatter(Y[m, 0], Y[m, 1], s=2, alpha=0.3, color=PALETTE[c],
               edgecolors="none", label=f"Cluster {c}  ({m.mean()*100:.2f}%)")

ax.scatter(centroids.PC1, centroids.PC2, s=110, marker="x",
           color=INK, linewidth=1.6, zorder=5, label="Centroid")

ax.axhline(0, color=GRID, linewidth=0.8)
ax.axvline(0, color=GRID, linewidth=0.8)
ax.set_title(f"The {K} segments on the PCA plane  (n = {len(Y):,})")
ax.set_xlabel("PC1 (42.81%)  -  size of the purchase")
ax.set_ylabel("PC2 (20.09%)  -  slow and late delivery")
legend = ax.legend(loc="upper right", framealpha=0.95)
for handle in legend.legend_handles:
    handle.set_alpha(1)
    handle.set_sizes([45])

fig.tight_layout()
fig.savefig(FIGURES / "cluster_scatter.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# %% 1.9 who they are, in real units
# describe each segment by its averages on the original variables.
PROFILE = ["Monetary", "AvgPrice", "AvgFreight", "AvgWeight", "AvgInstallments",
           "AvgDeliveryDays", "AvgDelayDays", "Recency", "Frequency"]

joined = customers.merge(scores, on="customer_unique_id")
joined["cluster"] = labels

profiles = joined.groupby("cluster").agg(
    n=("customer_unique_id", "size"),
    PC1=("PC1", "mean"), PC2=("PC2", "mean"),
    **{v: (v, "mean") for v in PROFILE})
profiles.insert(1, "pct", profiles.n / len(joined) * 100)
profiles = profiles.join(per_cluster)
print(profiles.round(2).to_string())

# conclusion: cluster 3 (13,860 customers) gets orders 1.34 days late.
# every other segment gets them 12 to 15 days early.

# standardised profile for the heatmap.
overall_mean, overall_sd = joined[PROFILE].mean(), joined[PROFILE].std()
heat = (profiles[PROFILE] - overall_mean) / overall_sd

fig, ax = plt.subplots(figsize=(10, 4.2))
im = ax.imshow(heat, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
ax.set_xticks(range(len(PROFILE)), PROFILE, rotation=25, ha="right")
ax.set_yticks(range(K), [f"Cluster {c}\n{profiles.pct[c]:.2f}%" for c in range(K)])
ax.grid(visible=False)
for i in range(K):
    for j, v in enumerate(PROFILE):
        ax.text(j, i, f"{profiles[v].iat[i]:.2f}", ha="center", va="center",
                fontsize=8.5, color="white" if abs(heat.iat[i, j]) > 1.0 else INK)
cbar = fig.colorbar(im, ax=ax, shrink=0.85)
cbar.set_label("Standard deviations from the overall mean")
ax.set_title("What each segment is, in the original units")
ax.set_xlabel("Variable")
ax.set_ylabel("Segment")

fig.tight_layout()
fig.savefig(FIGURES / "cluster_profiles.png", dpi=150, bbox_inches="tight")
plt.close(fig)

profiles.to_csv(RESULTS / "cluster_profiles.csv")

# %% 1.10 what they buy, where, how they pay
# compare on variables that were kept out of the PCA.
orders = pd.read_csv(FINAL / "orders.csv",
                     usecols=["customer_unique_id", "product_category_name",
                              "customer_state", "payment_type"])
orders = orders.merge(joined[["customer_unique_id", "cluster"]],
                      on="customer_unique_id")

blocks = []
for col in ["product_category_name", "customer_state", "payment_type"]:
    tab = orders.groupby(["cluster", col]).size().rename("n").reset_index()
    tab["pct_of_cluster"] = tab.n / tab.groupby("cluster").n.transform("sum") * 100
    tab = tab.rename(columns={col: "level"})
    tab.insert(1, "variable", col)
    blocks.append(tab)

crosstab = pd.concat(blocks, ignore_index=True)
print("\ntop category in each segment:")
cats = crosstab[crosstab.variable == "product_category_name"]
print(cats.loc[cats.groupby("cluster").pct_of_cluster.idxmax()]
      [["cluster", "level", "pct_of_cluster"]].round(2).to_string(index=False))

print("\nshare of each segment in Sao Paulo:")
sp = crosstab[(crosstab.variable == "customer_state") & (crosstab.level == "SP")]
print(sp[["cluster", "pct_of_cluster"]].round(2).to_string(index=False))

# conclusion: the late segment has the fewest SP customers, 20.94% vs 57.03%
# for cluster 1.

crosstab.to_csv(RESULTS / "cluster_crosstab.csv", index=False)

# %% 1.11 save
scores["cluster"] = labels
scores.to_csv(PROCESSED / "customers_pca.csv", index=False, float_format="%.4f")

summary = pd.DataFrame([
    ("customers", len(Y)),
    ("k chosen", K),
    ("highest silhouette at k", best),
    ("silhouette at k chosen", round(selection.silhouette[selection.k == K].iat[0], 4)),
    ("WSS at k chosen", round(km.inertia_, 2)),
    ("WSS drop at k chosen (%)", round(selection.wss_drop_pct[selection.k == K].iat[0], 2)),
    ("iterations to converge", int(km.n_iter_)),
    ("silhouette sample size", SILHOUETTE_SAMPLE),
], columns=["measure", "value"])
summary.to_csv(RESULTS / "clustering_summary.csv", index=False)
print(summary)


# %% 2.1 distance from each customer to its own centroid
# customers far from their centroid don't fit any segment well.
distance = np.linalg.norm(Y - km.cluster_centers_[labels], axis=1)
print(pd.Series(distance).describe().round(2).to_string())

by_cluster = pd.DataFrame({
    "mean": [distance[labels == c].mean() for c in range(K)],
    "p99": [np.percentile(distance[labels == c], 99) for c in range(K)],
    "max": [distance[labels == c].max() for c in range(K)],
}, index=pd.Index(range(K), name="cluster"))
print("\ndistance to the centroid, by cluster:")
print(by_cluster.round(2))

# %% 2.2 the threshold and who falls outside
# one cutoff for everyone: the 99th percentile.
THRESHOLD = np.percentile(distance, 99)
is_outlier = distance > THRESHOLD
print("\nthreshold = %.2f  ->  %d customers (%.2f%%)"
      % (THRESHOLD, is_outlier.sum(), is_outlier.mean() * 100))

# conclusion: 921 customers (1.00%) are outliers, mostly in clusters 0 and 3.
print("\nwhere they sit:")
print(pd.Series(labels[is_outlier]).value_counts().sort_index()
      .rename("outliers").to_frame()
      .assign(pct_of_cluster=lambda d: d.outliers / np.bincount(labels) * 100)
      .round(2))

fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True)
bins = np.linspace(0, distance.max(), 70)

for c, ax in enumerate(axes.flat):
    d = distance[labels == c]
    n_out = int((d > THRESHOLD).sum())
    ax.hist(d, bins=bins, color=PALETTE[c], alpha=0.85)
    ax.axvline(THRESHOLD, color=INK, linewidth=1.4, linestyle="--")
    ax.axvline(d.mean(), color=INK, linewidth=1, alpha=0.4)

    ax.set_title(f"Cluster {c}   -   {n_out:,} outliers "
                 f"({n_out / len(d) * 100:.2f}% of the segment)", fontsize=10.5)
    ax.annotate(f"mean {d.mean():.2f}\nmax  {d.max():.2f}",
                (0.97, 0.88), xycoords="axes fraction", ha="right", va="top",
                fontsize=8.5, color=INK)
    if c >= 2:
        ax.set_xlabel("Euclidean distance to its own centroid")
    if c % 2 == 0:
        ax.set_ylabel("Customers (log scale)")

axes[0, 0].set_yscale("log")

handles = [plt.Line2D([], [], color=INK, linewidth=1.4, linestyle="--"),
           plt.Line2D([], [], color=INK, linewidth=1, alpha=0.4)]
fig.legend(handles,
           [f"Threshold, 99th percentile = {THRESHOLD:.2f}", "Cluster mean"],
           loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=2, fontsize=9,
           frameon=False)

fig.suptitle("How far each customer sits from the centre of its own segment")
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(FIGURES / "centroid_distance.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# %% 2.3 what those customers look like
# compare the outliers with everyone else.
flagged = joined.assign(distance=distance, is_outlier=is_outlier)
comparison = pd.DataFrame({
    "outliers": flagged[is_outlier][PROFILE].mean(),
    "everyone else": flagged[~is_outlier][PROFILE].mean(),
})
comparison["times"] = comparison.outliers / comparison["everyone else"]
print("\nwhat the outliers look like:")
print(comparison.round(2))

print("\nthe five furthest from their own centroid:")
print(flagged.nlargest(5, "distance")[
    ["cluster", "distance"] + PROFILE[:6]].round(2).to_string(index=False))

# conclusion: outliers spend 5.23 times more and wait 3.76 times longer.
# their delay is +15.86 days vs -11.43 for everyone else.

anomalies = flagged[["customer_unique_id", "cluster", "PC1", "PC2",
                     "distance", "is_outlier"]]
anomalies.to_csv(RESULTS / "anomalies.csv", index=False, float_format="%.4f")
by_cluster.to_csv(RESULTS / "centroid_distance_by_cluster.csv")
comparison.to_csv(RESULTS / "outlier_profile.csv")

# %% tables for the dashboard
selection.to_csv(TABLES / "clusters.csv", index=False, float_format="%.4f")
profiles.rename_axis("cluster").reset_index().to_csv(
    TABLES / "cluster_profiles.csv", index=False, float_format="%.4f")
crosstab.to_csv(TABLES / "cluster_crosstab.csv", index=False, float_format="%.4f")
anomalies.to_csv(TABLES / "anomalies.csv", index=False, float_format="%.4f")
comparison.rename_axis("variable").reset_index().to_csv(
    TABLES / "outlier_profile.csv", index=False, float_format="%.4f")

scores.to_csv(TABLES / "pca_scores.csv", index=False, float_format="%.4f")
