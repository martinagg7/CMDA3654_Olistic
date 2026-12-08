"""
09 - KNN, compared with the LDA.

  1. reuse the LDA setup
  2. try k from 1 to 30
  3. compare plain and distance-weighted votes
  4. evaluate the chosen model
  5. compare KNN with LDA

Input:   data/final/orders.csv
Tables:  backend/results/09_knn/ and data/final/tables/
Figures: backend/figures/09_knn/

"""

# %% setup
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from style import INK, PALETTE

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "data" / "final"
RESULTS = ROOT / "backend" / "results" / "09_knn"
TABLES = ROOT / "data" / "final" / "tables"
FIGURES = ROOT / "backend" / "figures" / "09_knn"
RESULTS.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.25
N_CATEGORIES = 10
K_RANGE = range(1, 31)      # k from 1 to 30
SEARCH_SAMPLE = 20000

# %% 1.1 the same setup as the LDA
# same variables, split and scaling as the LDA
df = pd.read_csv(FINAL / "orders.csv")
orders = df.groupby("order_id").first()
orders = orders.assign(
    volume=orders.product_length_cm * orders.product_height_cm * orders.product_width_cm)

numeric_cols = ["product_weight_g", "volume", "product_description_lenght",
                "payment_installments"]
log_cols = ["product_weight_g", "volume", "product_description_lenght"]

X = orders[numeric_cols].copy()
X[log_cols] = np.log1p(X[log_cols])
X["category"] = orders.product_category_name
y = orders.high_value
X, y = X.dropna(), y.loc[X.dropna().index]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True, stratify=y)

top = X_train.category.value_counts().head(N_CATEGORIES).index
for part in (X_train, X_test):
    part["category"] = part.category.where(part.category.isin(top), "other")

prep = ColumnTransformer([
    ("num", StandardScaler(), numeric_cols),
    ("cat", OneHotEncoder(drop=["other"], handle_unknown="ignore",
                          sparse_output=False), ["category"]),
])

base_rate = max(y_test.mean(), 1 - y_test.mean())
print("train: %6d   test: %6d   base rate: %.4f" % (len(y_train), len(y_test), base_rate))

# conclusion: 81,468 train, 27,157 test. base rate to beat is 54.15%.

# %% 2.1 finding the best k
# search k on a training sample to save time
rng = np.random.default_rng(RANDOM_STATE)
idx = rng.choice(len(X_train), SEARCH_SAMPLE, replace=False)
X_search, y_search = X_train.iloc[idx], y_train.iloc[idx]

# use cross-validation, not the test half, to pick k
rows = []
for k in K_RANGE:
    model = Pipeline([("prep", prep),
                      ("knn", KNeighborsClassifier(n_neighbors=k))])
    accuracy = cross_val_score(model, X_search, y_search, cv=5,
                               scoring="accuracy").mean()
    rows.append((k, accuracy, 1 - accuracy))

search = pd.DataFrame(rows, columns=["k", "accuracy", "error_rate"])
best_k = int(search.loc[search.accuracy.idxmax(), "k"])
print(search.round(4).to_string(index=False))
print("\nbest k = %d  (cross-validated accuracy %.4f)" % (best_k, search.accuracy.max()))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

for ax, column, label in [(axes[0], "accuracy", "Accuracy"),
                          (axes[1], "error_rate", "Error rate")]:
    ax.plot(search.k, search[column], marker="o", markersize=4,
            color=PALETTE[0], linewidth=1.3, linestyle="--")
    best = search.loc[search.accuracy.idxmax(), column]
    ax.axhline(best, color=PALETTE[1], linewidth=1.1, linestyle=":")
    ax.axvline(best_k, color=INK, linewidth=1.1, linestyle="--",
               label=f"k = {best_k}")
    ax.set_title(f"{label} against the value of k, cross-validated")
    ax.set_xlabel("Number of neighbours k")
    ax.set_ylabel(label)
    ax.set_xticks(range(0, 31, 5))
    ax.legend()

fig.tight_layout()
fig.savefig(FIGURES / "knn_k_search.png", dpi=150, bbox_inches="tight")
plt.close(fig)

search.to_csv(RESULTS / "knn_k_search.csv", index=False)

# conclusion: accuracy rises up to k = 7, then levels off.

# %% 2.2 plain vote vs distance-weighted vote
# closer neighbours count more in the weighted vote
votes = []
for weights in ["uniform", "distance"]:
    model = Pipeline([("prep", prep),
                      ("knn", KNeighborsClassifier(n_neighbors=best_k,
                                                   weights=weights))])
    votes.append((weights, cross_val_score(model, X_search, y_search, cv=5,
                                           scoring="accuracy").mean()))

votes = pd.DataFrame(votes, columns=["weights", "accuracy"])
print(votes.round(4).to_string(index=False))
best_weights = votes.loc[votes.accuracy.idxmax(), "weights"]
print("keeping weights =", best_weights)

# conclusion: the distance-weighted vote beats the plain vote.

# %% 2.3 the chosen model, fitted on the whole training half
knn = Pipeline([("prep", prep),
                ("knn", KNeighborsClassifier(n_neighbors=best_k,
                                             weights=best_weights))]).fit(X_train, y_train)
pred = knn.predict(X_test)
score = knn.predict_proba(X_test)[:, 1]

# %% 3.1 accuracy against the base rate
accuracy = accuracy_score(y_test, pred)
print("accuracy on the test half : %.4f" % accuracy)
print("base rate (majority class): %.4f" % base_rate)
print("lift                      : %+.4f" % (accuracy - base_rate))

# conclusion: the full training half beats the search score (more neighbours
# to choose from).

# %% 3.2 confusion matrix
cm = confusion_matrix(y_test, pred)
confusion = pd.DataFrame(cm, index=["real low", "real high"],
                         columns=["pred low", "pred high"])
print(confusion)

# conclusion: KNN catches 80.39% of high-value orders vs 70.50% for LDA
# (1,078 more).

report = pd.DataFrame(classification_report(
    y_test, pred, target_names=["low value", "high value"],
    output_dict=True)).T.loc[["low value", "high value"]]
print("\n", report.round(3))

fig, ax = plt.subplots(figsize=(5.8, 5))
im = ax.imshow(cm / cm.sum(axis=1, keepdims=True) * 100, cmap="Greens", vmin=0, vmax=100)
for i in range(2):
    for j in range(2):
        pct = cm[i, j] / cm[i].sum() * 100
        ax.text(j, i, f"{cm[i, j]:,}\n{pct:.2f}%", ha="center", va="center",
                fontsize=11, color="white" if pct > 55 else INK)
ax.set_xticks([0, 1], ["pred low", "pred high"])
ax.set_yticks([0, 1], ["real low", "real high"])
ax.grid(visible=False)
cbar = fig.colorbar(im, ax=ax, shrink=0.8)
cbar.set_label("Share of the real class (%)")
ax.set_title(f"Confusion matrix, KNN (k = {best_k}) on the test half")
ax.set_xlabel("Predicted")
ax.set_ylabel("Real")
fig.tight_layout()
fig.savefig(FIGURES / "confusion_knn.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# %% 3.3 ROC curve and AUC
fpr, tpr, _ = roc_curve(y_test, score)
auc = roc_auc_score(y_test, score)
print("AUC = %.4f" % auc)

# conclusion: the share of high-value neighbours works as the ROC score.

# %% 3.4 cross-validation
scores = cross_val_score(
    Pipeline([("prep", prep),
              ("knn", KNeighborsClassifier(n_neighbors=best_k, weights=best_weights))]),
    X_search, y_search, cv=5, scoring="accuracy")
cv = pd.Series(scores, index=[f"fold {i + 1}" for i in range(5)])
print(cv.round(4))
print("mean %.4f   sd %.4f" % (cv.mean(), cv.std()))

# %% 4.1 KNN against LDA
lda_models = pd.read_csv(TABLES / "models.csv")
lda = lda_models[lda_models.model == "LDA"].iloc[0]

models = pd.concat([lda_models[~lda_models.model.str.startswith("KNN")],
                    pd.DataFrame([{
    "model": f"KNN (k={best_k}, {best_weights})",
    "accuracy": accuracy, "auc": auc, "base_rate": base_rate,
    "lift": accuracy - base_rate, "cv_mean": cv.mean(), "cv_sd": cv.std(),
    "precision_low": report.loc["low value", "precision"],
    "recall_low": report.loc["low value", "recall"],
    "f1_low": report.loc["low value", "f1-score"],
    "precision_high": report.loc["high value", "precision"],
    "recall_high": report.loc["high value", "recall"],
    "f1_high": report.loc["high value", "f1-score"],
}])], ignore_index=True)
print(models[["model", "accuracy", "auc", "recall_high", "cv_mean"]].round(4).to_string(index=False))

# conclusion: KNN wins on every measure. the data is skewed, so a straight
# LDA line fits worse than KNN's flexible boundary.

lda_roc = pd.read_csv(TABLES / "roc.csv")
lda_roc = lda_roc[lda_roc.model == "LDA"]

fig, ax = plt.subplots(figsize=(6.4, 6))
ax.plot(lda_roc.fpr, lda_roc.tpr, color=PALETTE[2], linewidth=2,
        label=f"LDA (AUC = {lda.auc:.4f})")
ax.plot(fpr, tpr, color=PALETTE[0], linewidth=2,
        label=f"KNN k={best_k} (AUC = {auc:.4f})")
ax.plot([0, 1], [0, 1], color=INK, linewidth=1, linestyle="--",
        label="Chance (AUC = 0.50)")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_aspect("equal")
ax.set_title("ROC curves, the two classifiers on the test half")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(FIGURES / "roc_comparison.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# %% 4.2 save
confusion.to_csv(RESULTS / "confusion_knn.csv")
report.to_csv(RESULTS / "classification_report_knn.csv")
models.to_csv(RESULTS / "model_comparison.csv", index=False)

# %% tables for the dashboard
models.to_csv(TABLES / "models.csv", index=False, float_format="%.4f")
search.to_csv(TABLES / "knn_k_search.csv", index=False, float_format="%.4f")

step = max(1, len(fpr) // 2000)
knn_roc = pd.DataFrame({"model": f"KNN (k={best_k}, {best_weights})",
                        "fpr": fpr[::step], "tpr": tpr[::step]})
pd.concat([lda_roc, knn_roc], ignore_index=True).to_csv(
    TABLES / "roc.csv", index=False, float_format="%.5f")

cm_long = confusion.stack().rename("n").rename_axis(["real", "predicted"]).reset_index()
cm_long.insert(0, "model", f"KNN (k={best_k}, {best_weights})")
cm_long["pct_of_real"] = cm_long.n / cm_long.groupby("real").n.transform("sum") * 100
old = pd.read_csv(TABLES / "confusion.csv")
pd.concat([old[~old.model.str.startswith("KNN")], cm_long], ignore_index=True).to_csv(
    TABLES / "confusion.csv", index=False, float_format="%.4f")
print("\nsaved")
