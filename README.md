# Olist — Brazilian e-commerce

CS/STAT 3654 term project, Fall 2026
Kate Pierce (front end), Martina Garcia (back end)

## What this is

Olist connects small Brazilian sellers to the big marketplaces, handling
logistics, payments and customer relations for them. The public dataset covers
**around 100,000 orders placed between 2016 and 2018**, with product details,
prices, payment method, customer location and shipping status.

Dataset: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

Five raw tables are joined into one, cleaned, and reshaped into two views: one
row per product inside a delivered order, and one row per unique customer. Every
analysis runs on one of those two.

## The analyses

| # | Analysis | Notebook | What it answers |
|---|---|---|---|
| 1 | Data cleaning | `01` | joins, nulls, duplicates, impossible values |
| 2 | Bias and randomization | `02`, `08` | who is over-represented, and the train/test split |
| 3 | Statistics and similarity | `02` | covariance, correlation, distance between states |
| 4 | Time series and ACF | `04` | how orders grow, the weekly cycle, autocorrelation |
| 5 | Hypothesis testing | `05`, `10` | two t-tests, and the regression's overall F-test |
| 6 | Regression and regularization | `10` | OLS, Ridge, Lasso, Elastic Net, VIF |
| 7 | PCA and outlier detection | `06`, `07` | seven variables reduced to two, and who fits no type |
| 8 | Classification | `08`, `09` | LDA against KNN on `high_value` |
| 9 | Model evaluation | `08`, `09` | cross-validation, ROC/AUC, confusion matrices |
| 10 | Clustering | `07` | what kinds of buyer there are |

SVD, decision trees, Naive Bayes and GMM were waived by the instructor by email
on 1 December 2026.

## Folder structure

```
CMDA3654_Olistic/
│
├── backend/                  all the analysis, one numbered file per step
│   ├── style.py              shared palette and matplotlib settings
│   ├── 01 … 10_*.py          the ten notebooks, run in order
│   ├── results/              detailed output, one folder per notebook
│   │   ├── 01_prepare_innertable/
│   │   ├── 02_eda/
│   │   └── …                 for the written report, not for the dashboard
│   └── figures/              every figure, one folder per notebook
│       ├── 02_eda/
│       └── …                 35 PNGs, reference for what each chart shows
│
├── data/
│   ├── raw/                  the five CSVs from Kaggle, never modified
│   ├── processed/            intermediate steps, NOT for the front end
│   └── final/                ← what the dashboard reads
│       ├── orders.csv        the order view, raw
│       ├── customers.csv     the customer view, raw
│       └── tables/           31 result tables, see below
│
├── docs/
│   └── findings.md           running record of every result
│
├── frontend/                 the Dash app
└── README.md
```

### How to run it

The notebooks run in order and each reads what the previous ones wrote.

```bash
./.venv/bin/python backend/01_prepare_innertable.py
./.venv/bin/python backend/02_eda.py
…
./.venv/bin/python backend/10_regression.py
```

Each one ends with a cell called `# %% tables for the dashboard` that writes its
own result tables into `data/final/tables/`. There is no separate export step.

### What each notebook does

| File | What it does |
|---|---|
| `01_prepare_innertable.py` | joins the five raw tables, drops nulls, duplicates and impossible values |
| `02_eda.py` | describes every variable, the correlation matrix, and the distance between states |
| `03_feature_engineering.py` | builds `high_value` and the customer view |
| `04_timeseries_acf.py` | the daily series, the weekly cycle, the ACF and PACF |
| `05_hypothesis_tests.py` | the two t-tests and the normality tests |
| `06_pca.py` | the PCA on seven behavioural variables |
| `07_clustering.py` | k-means on the PCA plane, and the outliers |
| `08_lda.py` | the LDA on `high_value`, with its evaluation |
| `09_knn.py` | KNN, and the comparison against the LDA |
| `10_regression.py` | regression, regularization, VIF and the F-test |

---

# Tables for the front end

Everything the dashboard reads is in **`data/final/tables/`**. Each notebook
writes its own, so re-running a notebook refreshes its tables and nothing else.
Do not edit them by hand.

The **Dashboard** column says which tab and card of the mockup uses each one.

## Base tables — raw, read directly

These two are not results. They are the data itself, and the front end reads
them for the charts that simply draw it: histograms, box plots, scatter.

| Table | Notebook | Contains | Dashboard |
|---|---|---|---|
| `../orders.csv` | `03` | the whole order-level dataset, 108,625 rows × 23 cols. One row = one product inside a delivered order | Explore, histograms, box plots, scatter |
| `../customers.csv` | `03` | the whole customer-level dataset, 92,069 rows × 12 cols. One row = one unique customer | Segments, joins to the PCA scores |

## Tab 1, Overview

| Table | Notebook | Contains | Dashboard |
|---|---|---|---|
| `columns.csv` | `03` | 35 rows: every column of both base tables with its dtype, its role (numeric / categorical / date / identifier) and a one-line meaning | 1.3, the column dictionary |
| `cleaning.csv` | `01` | 4 rows: the row count after each cleaning step, how many were removed and the percentage | 1.1, the cleaning funnel |
| `missing.csv` | `01` | 9 rows: the columns that had nulls, with the count and the percentage | 1.2, bar of missing % |

## Tab 2, Explore

| Table | Notebook | Contains | Dashboard |
|---|---|---|---|
| `numeric_summary.csv` | `02` | 9 rows: per numeric variable, the full `describe` plus skew, the IQR bounds and the outlier count. Everything the box plots and the summary table need | 2.2, box and violin plots |
| `categorical_levels.csv` | `02` | 104 rows, long: every level of the three categorical variables with its count, share and rank. Filter on `variable` | 2.1, bar chart and pie chart |
| `similarity.csv` | `02` | 81 rows, long: Pearson correlation and covariance for every pair of numeric variables. Pivot it to get the matrix for the heatmap | 2.4, correlation heatmap |
| `state_profiles.csv` | `02` | 27 rows: the average order of each Brazilian state — payment, price, freight, weight, instalments, delivery days | 2.6, the state profile table |
| `state_distances.csv` | `02` | 1,053 rows, long: the distance between every pair of states under three metrics. Filter on `metric` | 2.6, the distance heatmap |
| `state_distance_to_sp.csv` | `02` | 27 rows: how far each state is from São Paulo under each metric, plus its order count | 2.6, the ranking bar chart |

## Tab 3, Over time

| Table | Notebook | Contains | Dashboard |
|---|---|---|---|
| `timeseries.csv` | `04` | 629 rows, long: orders and revenue by day (602), by month (20) and by weekday (7). Filter on `grain` | 3.1, the two daily series with the RangeSlider, and 3.2, seasonality |
| `acf.csv` | `04` | 82 rows: ACF, PACF and a significance flag for lags 0–40, for both series. Filter on `series` | 3.3, the correlogram |
| `growth.csv` | `04` | 15 rows, long: the linear trend of both series, and 2017 against 2018 with the ratio | 3.4, the growth table |

## Tab 4, Tests

| Table | Notebook | Contains | Dashboard |
|---|---|---|---|
| `tests_t.csv` | `05` | 2 rows: the two t-tests with both group means, t, p-value, Cohen d and the conclusion | 4.1, the results table |
| `tests_normality.csv` | `05` | 12 rows: Shapiro W and Kolmogorov–Smirnov D before and after `log1p`, per variable, with the recommended transform | 4.2 and 4.3, the badges beside the Q-Q plot |
| `qq_points.csv` | `05` | 46,000 rows, long: the Q-Q points already computed. Filter on `view`, `variable` and `state` and redraw — do not recompute the quantiles | 4.2, the Q-Q plot |

## Tab 5, Models

| Table | Notebook | Contains | Dashboard |
|---|---|---|---|
| `models.csv` | `08`, `09` | 2 rows, one per model: accuracy, AUC, base rate, lift, precision, recall, F1 and cross-validation | 5.6, the comparison table and the KPI tiles |
| `roc.csv` | `08`, `09` | 5,389 rows, long: the ROC points of both models. Filter on `model` to draw both curves on one axis | 5.5, the ROC curves |
| `confusion.csv` | `08`, `09` | 8 rows, long: the confusion matrix of both models, with the share of each real class | 5.3 and 5.4, the confusion matrices |
| `knn_k_search.csv` | `09` | 30 rows: cross-validated accuracy and error rate for k from 1 to 30 | 5.2, the two k-selection charts |
| `regression.csv` | `10` | 11 rows: R², adjusted R², RSE, AIC, BIC, the **overall F statistic and its p-value**, and the condition number | 5.7, the regression summary |
| `regression_coefficients.csv` | `10` | 6 rows: per predictor, the OLS coefficient with its standard error, t, p-value and confidence interval, its VIF, and its coefficient under Ridge, Lasso and Elastic Net | 5.7 and 5.8, the coefficient table and the VIF chart |
| `regression_models.csv` | `10` | 4 rows: the four models with their lambda, train and test R², test MSE and how many coefficients survived | 5.8, the model comparison |
| `regularization_path.csv` | `10` | 1,200 rows, long: the coefficient of every variable at every lambda, for Ridge and for Lasso | 5.8, the regularization paths |

## Tab 6, Segments

| Table | Notebook | Contains | Dashboard |
|---|---|---|---|
| `pca_components.csv` | `06` | 7 rows: the eigenvalue, the variance explained and the cumulative variance of each component | 6.1, scree plot and cumulative curve |
| `pca_variables.csv` | `06` | 7 rows: per variable, its eigenvector entry, its loading, its contribution to PC1 and PC2, and the variance of it held by each | 6.2, the contribution and variance-held charts |
| `pca_scores.csv` | `06`, `07` | 92,069 rows: every customer on PC1 and PC2, **plus its cluster**. Joins `customers.csv` on `customer_unique_id`. This is the whole point cloud for the plane | 6.4, the customer plane and the cluster scatter |
| `clusters.csv` | `07` | 10 rows: the WSS, its drop and the average silhouette for k from 1 to 10 | 6.3, the elbow and the silhouette charts |
| `cluster_profiles.csv` | `07` | 4 rows: each segment in the original units — spend, price, weight, delivery days, delay, recency — with its size and its silhouette | 6.5, the segment table and the profile heatmap |
| `cluster_crosstab.csv` | `07` | 400 rows, long: each segment crossed against product category, state and payment type, with the share of the segment. Filter on `variable` | 6.6, the stacked bars |
| `anomalies.csv` | `07` | 92,069 rows: the distance from each customer to its own centroid and the outlier flag, with its cluster and coordinates | 6.7, the distance histograms |
| `outlier_profile.csv` | `07` | 9 rows: the flagged customers against everyone else in the original units, with the ratio | 6.7, the comparison table |

---

## Figures

`backend/figures/` holds 35 PNGs, one folder per notebook. They are the
reference for what each chart should show, and they are what the written report
uses. The front end rebuilds them in Plotly from the tables above.

Every figure already follows the brief's formatting rules: title, axis labels,
grid, legend where one applies, and all floating-point numbers at 2 decimals.
