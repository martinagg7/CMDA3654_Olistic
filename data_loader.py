#%% Imports [FE]
import pandas as pd

#%% Cleaned Datasets [FE]
orders = pd.read_csv("data/final/orders.csv")
customers = pd.read_csv("data/final/customers.csv")

#%% Overview Data [FE]
cleaning = pd.read_csv("data/final/tables/cleaning.csv")
missing = pd.read_csv("data/final/tables/missing.csv")
columns = pd.read_csv("data/final/tables/columns.csv")
categorical_levels = pd.read_csv("data/final/tables/categorical_levels.csv")

#%% Explore Data [FE]
numeric_summary = pd.read_csv("data/final/tables/numeric_summary.csv")
similarity = pd.read_csv("data/final/tables/similarity.csv")
state_distances = pd.read_csv("data/final/tables/state_distances.csv")

#%% Over Time Data [FE]
timeseries = pd.read_csv("data/final/tables/timeseries.csv")
acf = pd.read_csv("data/final/tables/acf.csv")
growth = pd.read_csv("data/final/tables/growth.csv")

#%% Hypothesis Testing Data [FE]
tests_t = pd.read_csv("data/final/tables/tests_t.csv")
tests_normality = pd.read_csv("data/final/tables/tests_normality.csv")
qq_points = pd.read_csv("data/final/tables/qq_points.csv")

#%% Predictive Models Data [FE]
models = pd.read_csv("data/final/tables/models.csv")
roc = pd.read_csv("data/final/tables/roc.csv")
confusion = pd.read_csv("data/final/tables/confusion.csv")
lda_axis = pd.read_csv("data/final/tables/lda_axis.csv")
lda_cuts = pd.read_csv("data/final/tables/lda_cuts.csv")
lda_weights = pd.read_csv("data/final/tables/lda_weights.csv")
class_balance = pd.read_csv("data/final/tables/class_balance.csv")
knn_k_search = pd.read_csv("data/final/tables/knn_k_search.csv")
regression = pd.read_csv("data/final/tables/regression.csv")
regression_coefficients = pd.read_csv("data/final/tables/regression_coefficients.csv")
regression_models = pd.read_csv("data/final/tables/regression_models.csv")
regularization_path = pd.read_csv("data/final/tables/regularization_path.csv")

#%% Customer Segmentation Data [FE]
pca_components = pd.read_csv("data/final/tables/pca_components.csv")
pca_variables = pd.read_csv("data/final/tables/pca_variables.csv")
pca_scores = pd.read_csv("data/final/tables/pca_scores.csv")
clusters = pd.read_csv("data/final/tables/clusters.csv")
cluster_profiles = pd.read_csv("data/final/tables/cluster_profiles.csv")
cluster_crosstab = pd.read_csv("data/final/tables/cluster_crosstab.csv")
anomalies = pd.read_csv("data/final/tables/anomalies.csv")
outlier_profile = pd.read_csv("data/final/tables/outlier_profile.csv")