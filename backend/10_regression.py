"""
10 - Regression: what drives the cost of shipping.

What this notebook does:
  1. Takes freight_value as the response and says why it is not circular.
  2. Fits ordinary least squares and reads the summary.
  3. Checks multicollinearity with VIF and with the condition number.
  4. Shows the two ways out of it: dropping a column, and shrinking.
  5. Compares least squares, Ridge, Lasso and Elastic Net on the test half.

Input:   data/final/orders.csv
Tables:  backend/results/10_regression/ and data/final/tables/
Figures: backend/figures/10_regression/

"""

# %% setup
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from sklearn.linear_model import ElasticNetCV, LassoCV, Ridge, RidgeCV, lasso_path
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

from style import GRID, INK, PALETTE

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "data" / "final"
RESULTS = ROOT / "backend" / "results" / "10_regression"
TABLES = ROOT / "data" / "final" / "tables"
FIGURES = ROOT / "backend" / "figures" / "10_regression"
RESULTS.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.25
CV_FOLDS = 10        # L11: "typically 10-fold CV"

# %% load
df = pd.read_csv(FINAL / "orders.csv")
print(df.shape)

# %% 1.1 the response and the predictors
# freight_value is the response. payment_value and Monetary were ruled out
# because price is part of both, so predicting them from price is circular
df["volume"] = df.product_length_cm * df.product_height_cm * df.product_width_cm
df["is_sp"] = (df.customer_state == "SP").astype(int)

predictors = ["product_weight_g", "volume", "product_length_cm",
              "product_height_cm", "product_width_cm", "is_sp"]
response = "freight_value"

data = df[predictors + [response]].dropna()
print(data.describe().T[["mean", "50%", "std", "min", "max"]])

# conclusion: shipping cost is predicted from the physical properties of the
# parcel and from whether the customer is in Sao Paulo. None of those is part
# of the freight, so nothing here is circular.

# %% 1.2 transformations and the split
# log1p on the skewed ones, the same criterion as everywhere else. is_sp is
# already 0/1
log_cols = ["product_weight_g", "volume", "product_length_cm",
            "product_height_cm", "product_width_cm"]

X = data[predictors].copy()
X[log_cols] = np.log1p(X[log_cols])
y = np.log1p(data[response])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True)

# standardised so the coefficients are comparable and the penalties in
# section 4 treat every variable alike
scaler = StandardScaler().fit(X_train)
Z_train = pd.DataFrame(scaler.transform(X_train), columns=predictors,
                       index=X_train.index)
Z_test = pd.DataFrame(scaler.transform(X_test), columns=predictors,
                      index=X_test.index)

print("train:", Z_train.shape, " test:", Z_test.shape)
print(pd.DataFrame({"skew_before": data[predictors].skew(),
                    "skew_after": X.skew()}).round(2))

# conclusion: 108,625 orders split 75/25. The response is logged too, so the
# coefficients read as a percentage change in the freight.

# %% 2.1 ordinary least squares
# statsmodels rather than sklearn here, because what is needed is the
# inference: standard errors, t-tests and the overall F
ols = sm.OLS(y_train, sm.add_constant(Z_train)).fit()
print(ols.summary())

# %% 2.2 the coefficients and their t-tests
# L11. each t asks whether that one variable helps, given all the others.
# H0: beta_j = 0,  t = beta_j / SE(beta_j)
coefficients = pd.DataFrame({
    "coefficient": ols.params,
    "std_error": ols.bse,
    "t": ols.tvalues,
    "p_value": ols.pvalues,
    "ci_low": ols.conf_int()[0],
    "ci_high": ols.conf_int()[1],
}).drop(index="const")
print(coefficients.round(4))

# conclusion: every p-value is below 0.001, but that is not the good news it
# looks like. volume comes out NEGATIVE at -1.31, which would mean a bigger
# parcel ships cheaper. That is the signature of multicollinearity, and
# section 3 measures it.

# %% 2.3 the overall F-test
# L11. the t-tests check one coefficient at a time, the F checks all of them
# at once against the intercept-only model.
# H0: beta_1 = ... = beta_p = 0
f_test = pd.DataFrame([
    ("F statistic", ols.fvalue),
    ("p value", ols.f_pvalue),
    ("df model", ols.df_model),
    ("df residuals", ols.df_resid),
], columns=["measure", "value"])
print(f_test.to_string(index=False))

# conclusion: F is huge and its p-value is 0, so at least one predictor helps
# and the model beats predicting the mean. With six predictors about 5% of the
# individual t-tests would clear 0.05 by chance alone; the F-test does not have
# that problem, which is why it is reported.

# %% 2.4 how well it fits
fit = pd.DataFrame([
    ("observations", int(ols.nobs)),
    ("R squared", ols.rsquared),
    ("adjusted R squared", ols.rsquared_adj),
    ("residual standard error", np.sqrt(ols.mse_resid)),
    ("AIC", ols.aic),
    ("BIC", ols.bic),
], columns=["measure", "value"])
print(fit.round(4).to_string(index=False))

# conclusion: the model explains about a third of the variation in the logged
# freight. Low is not the same as wrong: shipping also depends on the distance
# and the carrier, neither of which is in the data.

# %% 2.5 residual plot
# L11. residuals against fitted values. a U shape would mean a missing
# nonlinear term; random noise is what we want
fitted = ols.fittedvalues
residuals = ols.resid
sample = np.random.default_rng(RANDOM_STATE).choice(len(fitted), 6000, replace=False)

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(fitted.iloc[sample], residuals.iloc[sample], s=5, alpha=0.2,
           color=PALETTE[0], edgecolors="none")
ax.axhline(0, color=INK, linewidth=1.2)
ax.set_title("Residuals against fitted values")
ax.set_xlabel("Fitted log(1 + freight)")
ax.set_ylabel("Residual")

fig.tight_layout()
fig.savefig(FIGURES / "residuals.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print("mean residual: %.6f   skew: %.4f" % (residuals.mean(), residuals.skew()))

# conclusion: the residuals sit flat around zero with no U shape, so the model
# is not missing a nonlinear term.

# %% 3.1 multicollinearity: VIF
# the refresher assigns VIF to this week. VIF_j = 1 / (1 - R2_j), where R2_j
# comes from regressing predictor j on all the others. Above 5 or 10 the
# variable is close to a copy of the rest
vif = pd.DataFrame({
    "variable": predictors,
    "vif": [variance_inflation_factor(Z_train.to_numpy(), i)
            for i in range(len(predictors))],
})
vif["flag"] = np.where(vif.vif > 10, "severe",
                       np.where(vif.vif > 5, "moderate", "fine"))
print(vif.round(2).to_string(index=False))

# conclusion: volume reaches 1012.24 and the three dimensions sit between 126
# and 384. That is not a surprise, it is arithmetic: volume IS length times
# height times width. Only weight at 2.64 and is_sp at 1.00 are clean.

fig, ax = plt.subplots(figsize=(8.5, 4.8))
order = vif.sort_values("vif")
colours = [PALETTE[1] if v > 10 else PALETTE[0] for v in order.vif]
bars = ax.barh(range(len(order)), order.vif, color=colours, height=0.65)
for bar, value in zip(bars, order.vif):
    ax.annotate(f"{value:.2f}", (value, bar.get_y() + bar.get_height() / 2),
                textcoords="offset points", xytext=(5, 0), ha="left",
                va="center", fontsize=9, color=INK)
ax.axvline(5, color=GRID, linewidth=1.2, linestyle=":", label="moderate (5)")
ax.axvline(10, color=INK, linewidth=1.2, linestyle="--", label="severe (10)")
ax.set_xscale("log")
ax.set_yticks(range(len(order)), order.variable)
ax.set_title("Variance inflation factor of each predictor")
ax.set_xlabel("VIF (log scale)")
ax.set_ylabel("Predictor")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right")

fig.tight_layout()
fig.savefig(FIGURES / "vif.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# conclusion: volume reaches 1017.77 and the three dimensions sit between 126
# and 386. That is not a surprise, it is arithmetic: volume IS length times
# height times width, so the five of them carry four variables' worth of
# information. Only weight (2.66) and is_sp (1.00) are clean.

# %% 3.2 multicollinearity: condition number
# L11 measures the same thing on the whole system instead of variable by
# variable: kappa = sigma_max / sigma_min of the standardised design
kappa = np.linalg.cond(Z_train.to_numpy())
level = ("severe" if kappa > 1000 else
         "moderate to strong" if kappa > 100 else "weak")
print("condition number = %.2f  ->  %s collinearity" % (kappa, level))

# conclusion: the condition number says 75.37, which Lecture 11 reads as weak
# collinearity, while the VIF says severe. They disagree because they ask
# different questions: the condition number looks at the design as a whole,
# the VIF at one variable against the rest. With a single near-duplicate among
# six predictors the VIF is the one to trust here.

# %% 3.3 the other fix: drop the redundant columns
# the refresher gives two ways out of collinearity, dropping the duplicate
# column or shrinking with lambda I. this is the first one, so section 4 can
# be compared against it
REDUCED = ["product_weight_g", "volume", "is_sp"]
reduced = sm.OLS(y_train, sm.add_constant(Z_train[REDUCED])).fit()
reduced_vif = [variance_inflation_factor(Z_train[REDUCED].to_numpy(), i)
               for i in range(len(REDUCED))]

print(pd.DataFrame({"coefficient": reduced.params.drop("const"),
                    "t": reduced.tvalues.drop("const"),
                    "vif": reduced_vif}, index=REDUCED).round(4))
print("\nR2 %.4f -> %.4f   condition number %.2f -> %.2f"
      % (ols.rsquared, reduced.rsquared, kappa,
         np.linalg.cond(Z_train[REDUCED].to_numpy())))

# conclusion: dropping the three dimensions costs 0.0067 of R squared and
# fixes the sign. volume goes from -1.30 to +0.04, positive, which is what a
# bigger parcel costing more to ship should look like. The VIF falls from
# 1012.24 to 2.41 and the condition number from 75.14 to 2.70. The
# collinearity was never hurting the prediction, only the reading of it.

# %% 4.1 the regularization path
# L11. minimise RSS + lambda * penalty(beta). the path shows how each
# coefficient shrinks as lambda grows
# the grid and the number of folds are the ones L11 uses in its Python slide
alphas = np.logspace(-3, 3, 100)

ridge_path = np.array([Ridge(alpha=a).fit(Z_train, y_train).coef_ for a in alphas])
lasso_alphas, lasso_coefs, _ = lasso_path(Z_train, y_train, alphas=alphas)

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

for ax, (title, xs, coefs) in zip(axes, [
        ("Ridge (L2): coefficients shrink but never reach zero", alphas, ridge_path.T),
        ("Lasso (L1): coefficients are set to exactly zero", lasso_alphas, lasso_coefs)]):
    for i, name in enumerate(predictors):
        ax.plot(xs, coefs[i], color=PALETTE[i % len(PALETTE)], linewidth=1.6,
                label=name)
    ax.axhline(0, color=INK, linewidth=0.9)
    ax.set_xscale("log")
    ax.set_title(title, fontsize=10.5)
    ax.set_xlabel("lambda (log scale)")

axes[0].set_ylabel("Coefficient")
axes[1].legend(fontsize=8.5, loc="upper right")

fig.tight_layout()
fig.savefig(FIGURES / "regularization_path.png", dpi=150, bbox_inches="tight")
plt.close(fig)

path = []
for name, xs, coefs in [("ridge", alphas, ridge_path.T),
                        ("lasso", lasso_alphas, lasso_coefs)]:
    for i, variable in enumerate(predictors):
        path.append(pd.DataFrame({"model": name, "alpha": xs,
                                  "variable": variable, "coefficient": coefs[i]}))
path = pd.concat(path, ignore_index=True)

# conclusion: the two panels show the difference. Ridge pulls every
# coefficient towards zero together and none of them ever arrives. Lasso drops
# them one at a time to exactly zero, which is why it also selects variables.

# %% 4.2 Ridge, choosing lambda by cross-validation
ridge = RidgeCV(alphas=alphas, cv=CV_FOLDS).fit(Z_train, y_train)
print("Ridge lambda = %.4f" % ridge.alpha_)

# %% 4.3 Lasso, and what it sets to zero
lasso = LassoCV(alphas=alphas, cv=CV_FOLDS, random_state=RANDOM_STATE,
                max_iter=5000).fit(Z_train, y_train)
dropped = [n for n, c in zip(predictors, lasso.coef_) if abs(c) < 1e-10]
print("Lasso lambda = %.4f   variables set to zero: %s"
      % (lasso.alpha_, dropped if dropped else "none"))

# conclusion: Lasso drops volume, which is exactly the variable VIF flagged at
# 1012.24 and the one whose OLS coefficient came out at a nonsensical -1.30.
# It reaches by cross-validation the same answer section 3.3 reached by hand.
# L11 predicts this: with groups of correlated predictors Lasso "keeps one and
# drops the rest".

# %% 4.4 Elastic Net
elastic = ElasticNetCV(alphas=alphas, l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95, 1.0],
                       cv=CV_FOLDS, random_state=RANDOM_STATE, max_iter=5000).fit(Z_train, y_train)
print("Elastic Net lambda = %.4f   l1_ratio = %.2f"
      % (elastic.alpha_, elastic.l1_ratio_))

# %% 5.1 the four models on the test half
models = {"OLS": None, "Ridge": ridge, "Lasso": lasso, "Elastic Net": elastic}
rows, coef_table = [], {"OLS": ols.params.drop("const")}

for name, model in models.items():
    if model is None:
        pred_tr = ols.predict(sm.add_constant(Z_train))
        pred_te = ols.predict(sm.add_constant(Z_test))
        alpha = np.nan
    else:
        pred_tr, pred_te = model.predict(Z_train), model.predict(Z_test)
        alpha = model.alpha_
        coef_table[name] = pd.Series(model.coef_, index=predictors)
    rows.append((name, alpha,
                 r2_score(y_train, pred_tr), r2_score(y_test, pred_te),
                 mean_squared_error(y_test, pred_te),
                 int(sum(abs(coef_table[name]) > 1e-10))))

comparison = pd.DataFrame(rows, columns=["model", "lambda", "train_r2",
                                         "test_r2", "test_mse", "n_nonzero"])
print(comparison.round(4).to_string(index=False))

coef_table = pd.DataFrame(coef_table)
print("\ncoefficients side by side:")
print(coef_table.round(4).to_string())

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))

ax = axes[0]
width = 0.2
pos = np.arange(len(predictors))
for i, name in enumerate(coef_table.columns):
    ax.bar(pos + (i - 1.5) * width, coef_table[name], width,
           color=PALETTE[i], label=name)
ax.axhline(0, color=INK, linewidth=0.9)
ax.set_xticks(pos, predictors, rotation=20, ha="right")
ax.set_title("What each penalty does to the coefficients")
ax.set_xlabel("Predictor")
ax.set_ylabel("Coefficient on standardised data")
ax.grid(axis="x", visible=False)
ax.legend(fontsize=9)

ax = axes[1]
bars = ax.bar(comparison.model, comparison.test_r2, color=PALETTE[:4], width=0.6)
for bar, value in zip(bars, comparison.test_r2):
    ax.annotate(f"{value:.4f}", (bar.get_x() + bar.get_width() / 2, value),
                textcoords="offset points", xytext=(0, 4), ha="center",
                fontsize=9.5, color=INK)
ax.set_title("Test R squared, the four models")
ax.set_xlabel("Model")
ax.set_ylabel("R squared on the test half")
ax.set_ylim(0, comparison.test_r2.max() * 1.2)
ax.grid(axis="x", visible=False)

fig.tight_layout()
fig.savefig(FIGURES / "model_comparison.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# conclusion: the four models predict the same to two decimals, so at 81,468
# rows the penalty buys no accuracy. What it buys is a model that can be read:
# Lasso reaches 5 predictors instead of 6 and loses nothing doing it. Ridge
# and Elastic Net keep all six, which is also what L11 predicts, since Ridge
# shares the weight among correlated predictors rather than choosing between
# them.

# %% 5.2 save
summary = pd.concat([fit, f_test], ignore_index=True)
summary.loc[len(summary)] = ["condition number", kappa]
summary.to_csv(RESULTS / "regression_summary.csv", index=False)

full = coefficients.join(vif.set_index("variable")[["vif", "flag"]]).join(coef_table)
full.rename_axis("variable").reset_index().to_csv(
    RESULTS / "regression_coefficients.csv", index=False, float_format="%.6f")
comparison.to_csv(RESULTS / "regression_models.csv", index=False)
path.to_csv(RESULTS / "regularization_path.csv", index=False, float_format="%.6f")

# %% tables for the dashboard
summary.to_csv(TABLES / "regression.csv", index=False, float_format="%.6f")
full.rename_axis("variable").reset_index().to_csv(
    TABLES / "regression_coefficients.csv", index=False, float_format="%.6f")
comparison.to_csv(TABLES / "regression_models.csv", index=False, float_format="%.6f")
path.to_csv(TABLES / "regularization_path.csv", index=False, float_format="%.6f")
print("\n", summary.round(4).to_string(index=False))
