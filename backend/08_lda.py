"""
08 - Classification: separating high-value orders with LDA.

What this notebook does:
  1. Takes high_value as the class, and says which variables may see it.
  2. Transforms them and splits the data, shuffled and stratified.
  3. Fits the LDA and reads the pieces the formulary asks for.
  4. Projects the orders on the discriminant axis.
  5. Evaluates it: accuracy, confusion matrix, ROC and cross-validation.


Input:   data/final/orders.csv
Tables:  backend/results/08_lda/ and data/final/tables/
Figures: backend/figures/08_lda/

"""

# %% setup
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from style import INK, PALETTE

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "data" / "final"
RESULTS = ROOT / "backend" / "results" / "08_lda"
TABLES = ROOT / "data" / "final" / "tables"
FIGURES = ROOT / "backend" / "figures" / "08_lda"
RESULTS.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.25
N_CATEGORIES = 10

# %% load
# one row per order: payment_value is an order amount repeated on its lines
df = pd.read_csv(FINAL / "orders.csv")
orders = df.groupby("order_id").first()
print(orders.shape)

# %% 1.1 the class to separate
balance = orders.high_value.value_counts().sort_index().to_frame("orders")
balance["pct"] = balance.orders / len(orders) * 100
balance.index = ["0 - low value", "1 - high value"]
print(balance.round(2))

base_rate = balance.pct.max() / 100
print("\nbase rate to beat (majority class): %.4f" % base_rate)

# conclusion: 54.15% low value against 45.85% high. Any model has to beat
# 54.15% to be worth anything.

fig, ax = plt.subplots(figsize=(6, 4.2))
bars = ax.bar(balance.index, balance.pct, color=[PALETTE[2], PALETTE[1]], width=0.55)
for bar, value, n in zip(bars, balance.pct, balance.orders):
    ax.annotate(f"{value:.2f}%\n({n:,})", (bar.get_x() + bar.get_width() / 2, value),
                textcoords="offset points", xytext=(0, 4), ha="center",
                fontsize=9, color=INK)
ax.set_title("Balance of the class to separate")
ax.set_xlabel("high_value")
ax.set_ylabel("Share of orders (%)")
ax.set_ylim(0, 68)
ax.grid(axis="x", visible=False)
fig.tight_layout()
fig.savefig(FIGURES / "class_balance.png", dpi=150, bbox_inches="tight")
plt.close(fig)

balance.to_csv(RESULTS / "class_balance.csv")

# %% 1.2 which variables go in
# price and freight_value are NOT included: both are summands of payment_value,
# which is what defines the class
numeric_cols = ["product_weight_g", "volume", "product_description_lenght",
                "payment_installments"]

orders = orders.assign(
    volume=orders.product_length_cm * orders.product_height_cm * orders.product_width_cm)
print(orders[numeric_cols].describe().T[["mean", "50%", "std", "min", "max"]])

# conclusion: price and freight_value are deliberately excluded. Both are
# summands of payment_value, which is what defines the class, so a model using
# them would be answering its own question. The rule price + freight > 114.26
# alone classifies 95.42% of orders with no model at all.

# %% 1.3 transformations: log and category
# log1p on the three skewed ones, same criterion as notebook 05
log_cols = ["product_weight_g", "volume", "product_description_lenght"]

X = orders[numeric_cols].copy()
X[log_cols] = np.log1p(X[log_cols])
y = orders.high_value
print(pd.DataFrame({"skew_before": orders[numeric_cols].skew(),
                    "skew_after": X.skew()}).round(2))

# %% 1.4 shuffle and stratified split
# shuffled and stratified so both halves keep the 54/46 balance
X["category"] = orders.product_category_name
X, y = X.dropna(), y.loc[X.dropna().index]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True, stratify=y)

print("train: %6d orders  (%.2f%% high value)" % (len(y_train), y_train.mean() * 100))
print("test:  %6d orders  (%.2f%% high value)" % (len(y_test), y_test.mean() * 100))

# the ten commonest categories are picked on the TRAINING half only, so nothing
# about the test half leaks into the design of the variables
top = X_train.category.value_counts().head(N_CATEGORIES)
grouping = top.to_frame("orders_in_train")
grouping["pct_of_train"] = grouping.orders_in_train / len(X_train) * 100
print(grouping.round(2))
print("these %d categories cover %.2f%% of the training orders, the other %d go to 'other'"
      % (N_CATEGORIES, grouping.pct_of_train.sum(),
         X.category.nunique() - N_CATEGORIES))

# conclusion: the ten commonest categories cover 63.80% of the training
# orders. They are picked on the training half only, so nothing about the test
# half leaks into the design of the variables.

for part in (X_train, X_test):
    part["category"] = part.category.where(part.category.isin(top.index), "other")

grouping.to_csv(RESULTS / "category_grouping.csv")

# the numeric columns are standardised so the weights of w are comparable; the
# category becomes ten dummies with 'other' dropped as the reference level, so
# the columns do not add up to 1 on every row and S_W stays invertible
prep = ColumnTransformer([
    ("num", StandardScaler(), numeric_cols),
    ("cat", OneHotEncoder(drop=["other"], handle_unknown="ignore",
                          sparse_output=False), ["category"]),
])

model = Pipeline([("prep", prep),
                  ("lda", LinearDiscriminantAnalysis(solver="eigen",
                                                     store_covariance=True))])
model.fit(X_train, y_train)

lda = model.named_steps["lda"]
feature_names = [c for c in numeric_cols] + [
    f"cat_{c}" for c in model.named_steps["prep"]
    .named_transformers_["cat"].categories_[0] if c != "other"]
print("design matrix:", model.named_steps["prep"].transform(X_train).shape)

# %% 2.1 mean of each class
# L1 and L2. means_ holds the centre of each class; their difference says in
# which direction the classes differ
mu0, mu1 = lda.means_
means = pd.DataFrame({"class_0": mu0, "class_1": mu1}, index=feature_names)
means["difference"] = means.class_1 - means.class_0
print(means.round(3).sort_values("difference", key=abs, ascending=False).head(8))
means.to_csv(RESULTS / "class_means.csv")

# %% 2.2 within-class scatter S_W
# L3. with store_covariance the estimator keeps the pooled within-class
# covariance; the scatter is that covariance times the degrees of freedom
n_train = len(y_train)
S_W = lda.covariance_ * (n_train - 2)
print("S_W is %d x %d, trace = %.2f" % (*S_W.shape, np.trace(S_W)))

# %% 2.3 between-class scatter S_B
# L4. how far the class centres sit from the overall centre
priors = lda.priors_
mu = priors @ lda.means_
diff = lda.means_ - mu
S_B = (priors * n_train) * diff.T @ diff
print("S_B is %d x %d, trace = %.2f" % (*S_B.shape, np.trace(S_B)))

# the check from the formulary: with two classes S_B has rank 1, so det = 0
print("det(S_B) = %.2e   rank(S_B) = %d  (1 with two classes)"
      % (np.linalg.det(S_B), np.linalg.matrix_rank(S_B)))

# conclusion: det(S_B) is zero and its rank is 1, as it has to be with two
# classes. There is only one useful direction to project onto.

# %% 2.4 the direction w
# L6, L7 and L8. scalings_ is the eigenvector of S_W^-1 S_B, the line the
# points get projected onto
w = lda.scalings_[:, 0]

# the check from the formulary: w has to be proportional to S_W^-1 (mu1 - mu0)
w_check = np.linalg.solve(S_W, mu1 - mu0)
ratio = w / w_check
print("w is proportional to S_W^-1 (mu1 - mu0):",
      np.allclose(ratio, ratio[0], rtol=1e-6))

# pointed so that class 1, the high-value orders, falls on the positive side
if (mu1 - mu0) @ w < 0:
    w = -w

# the Fisher criterion: the separation the best direction achieves, which is
# the one non-zero eigenvalue of S_W^-1 S_B
fisher = (w @ S_B @ w) / (w @ S_W @ w)
print("Fisher criterion J(w) = largest eigenvalue = %.4f" % fisher)

# conclusion: w comes out proportional to S_W^-1 (mu1 - mu0), which is the
# check the formulary gives. J(w) = 0.4367 is the separation that direction
# achieves, signal divided by noise.

direction = pd.Series(w, index=feature_names).sort_values()
print("\nthe weights that push hardest:")
print(pd.concat([direction.head(3), direction.tail(3)]).round(4))

fig, ax = plt.subplots(figsize=(9, 6))
colours = [PALETTE[1] if v > 0 else PALETTE[2] for v in direction]
bars = ax.barh(range(len(direction)), direction, color=colours, height=0.7)
for bar, value in zip(bars, direction):
    ax.annotate(f"{value:.3f}", (value, bar.get_y() + bar.get_height() / 2),
                textcoords="offset points", xytext=(5 if value > 0 else -5, 0),
                ha="left" if value > 0 else "right", va="center",
                fontsize=8, color=INK)
ax.axvline(0, color=INK, linewidth=0.9)
ax.set_yticks(range(len(direction)), direction.index, fontsize=9)
ax.set_title("The LDA direction w: what pushes an order towards high value")
ax.set_xlabel("Weight in w  (positive pushes towards high value)")
ax.set_ylabel("Variable")
ax.set_xlim(direction.min() * 1.45, direction.max() * 1.45)
ax.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig(FIGURES / "lda_direction.png", dpi=150, bbox_inches="tight")
plt.close(fig)

direction.to_frame("weight").to_csv(RESULTS / "lda_direction.csv")

# %% 2.5 projecting the points
# L9. every order, however many variables it had, becomes one number
Z_train = model.named_steps["prep"].transform(X_train)
Z_test = model.named_steps["prep"].transform(X_test)
proj_train, proj_test = Z_train @ w, Z_test @ w
print("training projections: min %.2f  max %.2f" % (proj_train.min(), proj_train.max()))

# %% 2.6 projected means and threshold
# L10. where each class centre lands on the line, and the midpoint between them
m0, m1 = mu0 @ w, mu1 @ w
threshold = (m0 + m1) / 2
print("m0 = %.4f   m1 = %.4f   threshold = %.4f" % (m0, m1, threshold))
print("the check: m_j equals the mean of the projected points of class j:",
      np.allclose([m0, m1], [proj_train[y_train == 0].mean(),
                             proj_train[y_train == 1].mean()]))

# %% 2.7 classify
# L11. which side of the threshold the order falls on. the estimator's own
# predict uses the priors as well, so both are reported
pred = (proj_test > threshold).astype(int)
print("midpoint rule agrees with the estimator on %.2f%% of the test orders"
      % ((pred == model.predict(X_test)).mean() * 100))

# conclusion: the midpoint rule and the estimator agree on 95.61% of the test
# orders. They differ because sklearn also uses the class priors, which shifts
# the threshold slightly away from the midpoint.
print("first ten test orders predicted:", pred[:10])

# %% 3.1 accuracy against the base rate
accuracy = accuracy_score(y_test, pred)
print("accuracy on the test half : %.4f" % accuracy)
print("base rate (majority class): %.4f" % base_rate)
print("lift                      : %+.4f" % (accuracy - base_rate))
print("accuracy on the train half: %.4f" % accuracy_score(y_train, (proj_train > threshold).astype(int)))

# %% 3.2 the two classes on the LDA axis
# the figure that answers whether the LDA separates: one hump per class
d0, d1 = proj_test[y_test == 0], proj_test[y_test == 1]
cohen_d = (d1.mean() - d0.mean()) / np.sqrt((d0.var() + d1.var()) / 2)
overlap = (d1 < np.median(d0)).mean() * 100
print("Cohen d between the two projections: %.3f" % cohen_d)
print("high-value orders below the median of the low ones: %.2f%%" % overlap)

# conclusion: Cohen d = 1.27 between the two projections, where 0.8 already
# counts as large, and only 11.41% of high-value orders fall below the median
# of the low-value ones. The axis separates them well.

fig, ax = plt.subplots(figsize=(9.5, 5))
bins = np.linspace(min(d0.min(), d1.min()), max(d0.max(), d1.max()), 70)
ax.hist(d0, bins=bins, color=PALETTE[2], alpha=0.65, label="0 - low value")
ax.hist(d1, bins=bins, color=PALETTE[1], alpha=0.65, label="1 - high value")
ax.axvline(threshold, color=INK, linewidth=1.5, linestyle="--",
           label=f"Threshold ({threshold:.2f})")
ax.axvline(m0, color=PALETTE[2], linewidth=1.2)
ax.axvline(m1, color=PALETTE[1], linewidth=1.2)
ax.set_title(f"The two classes projected on the LDA axis  (Cohen d = {cohen_d:.2f})")
ax.set_xlabel("Projection on w")
ax.set_ylabel("Orders")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES / "lda_separation.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# %% 3.3 confusion matrix
cm = confusion_matrix(y_test, pred)
confusion = pd.DataFrame(cm, index=["real low", "real high"],
                         columns=["pred low", "pred high"])
print(confusion)

report = pd.DataFrame(classification_report(
    y_test, pred, target_names=["low value", "high value"],
    output_dict=True)).T.loc[["low value", "high value"]]
print("\n", report.round(3))

# conclusion: the accuracy hides where it fails. 77.37% of cheap orders are
# caught but only 70.50% of expensive ones, so 3,216 high-value orders are
# missed. If the use is finding valuable orders, that is the number that
# matters.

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
ax.set_title("Confusion matrix, LDA on the test half")
ax.set_xlabel("Predicted")
ax.set_ylabel("Real")
fig.tight_layout()
fig.savefig(FIGURES / "confusion_lda.png", dpi=150, bbox_inches="tight")
plt.close(fig)

confusion.to_csv(RESULTS / "confusion_lda.csv")
report.to_csv(RESULTS / "classification_report.csv")

# %% 3.4 ROC curve and AUC
# the projection is the score: sliding the threshold along it traces the curve
fpr, tpr, _ = roc_curve(y_test, proj_test)
auc = roc_auc_score(y_test, proj_test)
print("AUC = %.4f   (0.50 is chance, 1.00 is perfect)" % auc)

fig, ax = plt.subplots(figsize=(6.2, 6))
ax.plot(fpr, tpr, color=PALETTE[0], linewidth=2, label=f"LDA (AUC = {auc:.4f})")
ax.plot([0, 1], [0, 1], color=INK, linewidth=1, linestyle="--", label="Chance (AUC = 0.50)")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_aspect("equal")
ax.set_title("ROC curve, LDA on the test half")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(FIGURES / "roc_lda.png", dpi=150, bbox_inches="tight")
plt.close(fig)

step = max(1, len(fpr) // 2000)
pd.DataFrame({"fpr": fpr[::step], "tpr": tpr[::step]}).to_csv(
    RESULTS / "roc_points.csv", index=False, float_format="%.5f")

# %% 3.5 cross-validation
# the whole pipeline refitted on five different splits: is the result stable
scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
cv = pd.Series(scores, index=[f"fold {i + 1}" for i in range(5)])
print(cv.round(4))
print("\nmean %.4f   sd %.4f   test half %.4f" % (cv.mean(), cv.std(), accuracy))

# conclusion: cross-validation gives 74.73% with a standard deviation of 0.36
# points, matching the 74.22% on the test half. The result is stable and not a
# lucky split.

summary = pd.DataFrame([
    ("orders", len(orders)),
    ("variables", len(feature_names)),
    ("base rate", round(base_rate, 4)),
    ("Fisher criterion J(w)", round(fisher, 4)),
    ("accuracy (test)", round(accuracy, 4)),
    ("lift over base", round(accuracy - base_rate, 4)),
    ("AUC", round(auc, 4)),
    ("Cohen d of the projections", round(cohen_d, 4)),
    ("cross-validation mean", round(cv.mean(), 4)),
    ("cross-validation sd", round(cv.std(), 4)),
], columns=["measure", "value"])
summary.to_csv(RESULTS / "lda_summary.csv", index=False)
cv.to_frame("accuracy").to_csv(RESULTS / "cross_validation.csv")
print(summary)

# %% tables for the dashboard
# one row per model, so adding KNN later appends a row instead of a file
models = pd.DataFrame([{
    "model": "LDA", "accuracy": accuracy, "auc": auc, "base_rate": base_rate,
    "lift": accuracy - base_rate, "cohen_d": cohen_d,
    "fisher": fisher, "cv_mean": cv.mean(), "cv_sd": cv.std(),
    "precision_low": report.loc["low value", "precision"],
    "recall_low": report.loc["low value", "recall"],
    "f1_low": report.loc["low value", "f1-score"],
    "precision_high": report.loc["high value", "precision"],
    "recall_high": report.loc["high value", "recall"],
    "f1_high": report.loc["high value", "f1-score"],
}])
models.to_csv(TABLES / "models.csv", index=False, float_format="%.4f")

roc_out = pd.DataFrame({"fpr": fpr[::step], "tpr": tpr[::step]})
roc_out.insert(0, "model", "LDA")
roc_out.to_csv(TABLES / "roc.csv", index=False, float_format="%.5f")

cm_long = confusion.stack().rename("n").rename_axis(["real", "predicted"]).reset_index()
cm_long.insert(0, "model", "LDA")
cm_long["pct_of_real"] = cm_long.n / cm_long.groupby("real").n.transform("sum") * 100
cm_long.to_csv(TABLES / "confusion.csv", index=False, float_format="%.4f")

# the weight of every variable on the discriminant axis, sorted so the front end
# draws the bars without sorting them again
lda_weights = (direction.rename_axis("variable").rename("weight").reset_index()
               .sort_values("weight", ascending=False))
lda_weights["pushes_towards"] = np.where(lda_weights.weight > 0, "high value", "low value")
lda_weights.to_csv(TABLES / "lda_weights.csv", index=False, float_format="%.4f")

# every test order on the axis, with its real class, so the separation
# histogram is a filter and a redraw rather than a recomputation
lda_axis = pd.DataFrame({
    "projection": proj_test,
    "real": np.where(y_test == 1, "high value", "low value"),
    "predicted": np.where(pred == 1, "high value", "low value"),
})
lda_axis.to_csv(TABLES / "lda_axis.csv", index=False, float_format="%.4f")

# the three vertical lines that go on top of that histogram
lda_cuts = pd.DataFrame([
    {"line": "m0 - centre of low value", "value": m0},
    {"line": "m1 - centre of high value", "value": m1},
    {"line": "threshold - the midpoint", "value": threshold},
])
lda_cuts.to_csv(TABLES / "lda_cuts.csv", index=False, float_format="%.4f")

# the class split, for the base-rate badge
balance.rename_axis("class").reset_index().to_csv(
    TABLES / "class_balance.csv", index=False, float_format="%.4f")

print(lda_weights.head(3))
print(lda_axis.shape, "projections |", lda_cuts.value.round(4).tolist())
