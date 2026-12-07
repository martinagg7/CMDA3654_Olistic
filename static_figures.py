#%% Imports [FE]
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from matplotlib.ticker import StrMethodFormatter
from tabulate import tabulate

from data_loader import orders, customers
from data_loader import cleaning, missing, categorical_levels
from data_loader import numeric_summary, similarity, state_distances
from data_loader import timeseries, acf, growth
from data_loader import tests_t, tests_normality, qq_points
from data_loader import models, roc, confusion
from data_loader import lda_axis, lda_cuts, lda_weights
from data_loader import class_balance, knn_k_search
from data_loader import regression, regression_coefficients
from data_loader import regression_models, regularization_path
from data_loader import pca_components, pca_variables, pca_scores
from data_loader import clusters, cluster_profiles, cluster_crosstab
from data_loader import anomalies, outlier_profile


#%% Figure Setup [FE]

sns.set_theme(style="whitegrid")

# Dashboard colors
teal = "#277c6a"
light_teal = "#8ab9ac"
dark_teal = "#174c41"
orange = "#d97706"
blue = "#2563a6"
red = "#b34c42"

colors = [teal, light_teal, blue, orange, red]

plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 11
plt.rcParams["legend.fontsize"] = 10
plt.rcParams["xtick.labelsize"] = 10
plt.rcParams["ytick.labelsize"] = 10

# Store written observations
observations = []

# Store formatted tables
tables = []


#%% Helper Functions [FE]

# Save each figure and its observation
def save_figure(filename, observation):

    plt.tight_layout()

    plt.savefig(
        "figures/" + filename + ".png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    observations.append(
        filename + "\nObservation: " + observation
    )

    print("Saved:", filename)


# Format the current graph
def format_graph(title, xlabel, ylabel):

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.25)


# Add labels to bar charts
def label_bars(ax, number_format="%.2f"):

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt=number_format,
            padding=3,
            fontsize=9
        )

    ax.margins(y=0.18)


# Format statistical p-values
# Very small exported p-values may be rounded to zero.
def format_pvalue(value):

    if pd.isna(value):
        return "N/A"
    elif value < 0.0001:
        return "< 0.0001"
    elif value < 0.01:
        return f"{value:.2e}"
    else:
        return f"{value:.2f}"


# Save a formatted summary table
def save_table(title, data, observation):

    table_data = data.copy()
    text_columns = []

    # Preserve small p-values in hypothesis and coefficient tables
    if "p_value" in table_data.columns:
        table_data["p_value"] = table_data["p_value"].apply(
            format_pvalue
        )
        text_columns.append(table_data.columns.get_loc("p_value"))

    # Format the overall regression p-value separately
    if "measure" in table_data.columns and "value" in table_data.columns:

        table_data["value"] = table_data["value"].astype(object)

        for index, row in table_data.iterrows():

            if row["measure"] == "p value":
                value = format_pvalue(row["value"])
            else:
                value = f"{row['value']:.2f}"

            table_data.at[index, "value"] = value

        text_columns.append(table_data.columns.get_loc("value"))

    table_text = tabulate(
        table_data,
        headers="keys",
        tablefmt="grid",
        showindex=False,
        floatfmt=".2f",
        disable_numparse=text_columns
    )

    tables.append(
        title + "\n" + table_text +
        "\nObservation: " + observation
    )


#%% 1.1 Data Cleaning [FE]

plt.figure()

ax = sns.barplot(
    data=cleaning,
    x="n_rows",
    y="step",
    color=teal
)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%d",
        padding=3
    )

plt.xlim(0, cleaning["n_rows"].max() * 1.2)

format_graph(
    "Data Cleaning Process",
    "Number of Rows Remaining",
    "Cleaning Step"
)

save_figure(
    "01_data_cleaning",
    "Most observations were retained during data cleaning. "
    "Missing values accounted for most removed rows, while "
    "only eight rows contained impossible values."
)


#%% 1.2 Missing Values [FE]

data = missing.sort_values(
    "pct_missing",
    ascending=False
)

plt.figure(figsize=(10, 7))

sns.barplot(
    data=data,
    x="pct_missing",
    y="column",
    color=teal
)

plt.axvline(
    x=5,
    color=red,
    linestyle="--",
    label="5% Reference Threshold"
)

plt.xlim(0, 5.5)

plt.legend()

format_graph(
    "Missing Values Before Cleaning",
    "Missing Values (%)",
    "Feature"
)

plt.gca().xaxis.set_major_formatter(
    StrMethodFormatter("{x:.2f}")
)

save_figure(
    "02_missing_values",
    "All features have missing-value percentages below "
    "the 5% reference threshold. Product category and "
    "description length have the highest percentages "
    "of missing values."
)


#%% 1.3 Sources of Bias [FE]

state_data = categorical_levels[
    categorical_levels["variable"] == "customer_state"
].sort_values(
    "n",
    ascending=False
).head(10)

plt.figure()

ax = sns.barplot(
    data=state_data,
    x="level",
    y="pct",
    color=teal
)

label_bars(ax, "%.2f%%")

format_graph(
    "Most Common Customer States",
    "Customer State",
    "Percentage of Order Lines (%)"
)

save_figure(
    "03_customer_state_bias",
    "Sao Paulo represents approximately 42.17% of order "
    "lines. This geographic imbalance may influence "
    "the analytical results."
)


#%% 2.1 Categorical Count Plot [FE]

category_data = categorical_levels[
    categorical_levels["variable"] == "product_category_name"
].sort_values(
    "n",
    ascending=False
).head(10)

top_categories = category_data["level"].tolist()

plt.figure(figsize=(12, 7))

ax = sns.countplot(
    data=orders[
        orders["product_category_name"].isin(top_categories)
    ],
    x="product_category_name",
    order=top_categories,
    color=teal
)

label_bars(ax, "%d")

format_graph(
    "Ten Most Common Product Categories",
    "Product Category",
    "Number of Order Lines"
)

plt.xticks(rotation=35, ha="right")

save_figure(
    "04_product_category_count",
    f"The most common product category is "
    f"{category_data.iloc[0]['level']}, containing "
    f"{category_data.iloc[0]['n']:,} order lines. "
    "Product categories are not equally represented."
)


#%% 2.2 Grouped Bar Plot [FE]

top_states = state_data["level"].head(5).tolist()

grouped_data = orders[
    orders["customer_state"].isin(top_states)
].groupby(
    ["customer_state", "payment_type"]
).size().unstack(fill_value=0)

grouped_data = grouped_data.loc[top_states]

ax = grouped_data.plot(
    kind="bar",
    figsize=(12, 7),
    color=colors
)

label_bars(ax, "%d")

format_graph(
    "Payment Methods by Customer State",
    "Customer State",
    "Number of Order Lines"
)

plt.xticks(rotation=0)
plt.legend(title="Payment Method")

save_figure(
    "05_grouped_bar",
    "Credit card payments dominate across the leading "
    "customer states. Sao Paulo has the largest number "
    "of order lines among the displayed states."
)


#%% 2.3 Stacked Bar Plot [FE]

percentage_data = grouped_data.div(
    grouped_data.sum(axis=1),
    axis=0
) * 100

percentage_data.plot(
    kind="bar",
    stacked=True,
    figsize=(12, 7),
    color=colors
)

format_graph(
    "Payment Method Composition by State",
    "Customer State",
    "Percentage of Order Lines (%)"
)

plt.xticks(rotation=0)
plt.legend(
    title="Payment Method",
    loc="upper left",
    bbox_to_anchor=(1, 1)
)

plt.ylim(0, 105)

save_figure(
    "06_stacked_bar",
    "The payment-method composition is dominated by "
    "credit cards across the leading states. Comparing "
    "percentages reduces the effect of different "
    "state sample sizes."
)


#%% 2.4 Pie Chart [FE]

payment_data = categorical_levels[
    categorical_levels["variable"] == "payment_type"
].sort_values(
    "n",
    ascending=False
)

# Create readable payment method names
payment_labels = payment_data["level"].str.replace(
    "_", " "
).str.title()

# Calculate percentages
percentages = (
    payment_data["n"] / payment_data["n"].sum()
) * 100

# Create legend labels with percentages
legend_labels = []

for name, percentage in zip(payment_labels, percentages):

    legend_labels.append(
        f"{name}: {percentage:.2f}%"
    )

plt.figure(figsize=(11, 7))

plt.pie(
    payment_data["n"],
    autopct=lambda pct: f"{pct:.2f}%" if pct >= 5 else "",
    colors=colors,
    startangle=90,
    pctdistance=0.65,
    textprops={"fontsize": 12},
    wedgeprops={
        "edgecolor": "white",
        "linewidth": 1.5
    }
)

plt.legend(
    legend_labels,
    title="Payment Methods",
    loc="center left",
    bbox_to_anchor=(1, 0.5),
    fontsize=11,
    title_fontsize=12
)

plt.title(
    "Distribution of Payment Methods",
    fontsize=16,
    pad=20
)

plt.axis("equal")

save_figure(
    "07_payment_pie",
    "Credit cards account for approximately 76.37% "
    "of order lines, making them the dominant payment "
    "method in the dataset."
)

#%% 2.5 Histogram with KDE [FE]

# Use the full price distribution
price_data = orders["price"].dropna()

plt.figure()

sns.histplot(
    price_data,
    bins=60,
    kde=True,
    color=teal
)

plt.axvline(
    price_data.mean(),
    color=orange,
    linestyle="--",
    label=f"Mean: {price_data.mean():.2f}"
)

plt.axvline(
    price_data.median(),
    color=blue,
    linestyle=":",
    label=f"Median: {price_data.median():.2f}"
)

format_graph(
    "Distribution of Product Prices",
    "Product Price (BRL)",
    "Count"
)

plt.legend()

save_figure(
    "08_histogram_kde",
    "Product prices are right-skewed. The mean exceeds "
    "the median because a smaller number of expensive "
    "products influence the average."
)


#%% 2.6 Density Plot [FE]

plt.figure()

sns.kdeplot(
    orders["freight_value"],
    fill=True,
    color=teal,
    cut=0
)

format_graph(
    "Density of Freight Values",
    "Freight Value (BRL)",
    "Probability Density"
)

save_figure(
    "09_density_plot",
    "Freight values are concentrated toward lower costs, "
    "with a right tail representing less common "
    "expensive deliveries."
)


#%% 2.7 Boxplot [FE]

plt.figure()

sns.boxplot(
    data=orders,
    x="freight_value",
    color=light_teal
)

format_graph(
    "Freight Value Boxplot",
    "Freight Value (BRL)",
    "Freight Distribution"
)

save_figure(
    "10_boxplot",
    "The freight distribution contains observations "
    "above the upper whisker. These observations "
    "are potential outliers under the IQR rule."
)


#%% 2.8 Violin Plot [FE]

violin_data = orders[
    orders["customer_state"].isin(
        ["SP", "RJ", "MG"]
    )
]

plt.figure()

sns.violinplot(
    data=violin_data,
    x="customer_state",
    y="freight_value",
    hue="customer_state",
    palette=[teal, light_teal, blue],
    legend=False,
    cut=0
)

format_graph(
    "Freight Distribution by Customer State",
    "Customer State",
    "Freight Value (BRL)"
)

save_figure(
    "11_violin_plot",
    "Freight distributions differ across customer states. "
    "The violin shapes reveal distributional differences "
    "that are not visible from averages alone."
)


#%% 2.9 Four-Panel Subplot Figure [FE]

# Focus on the central 98% for readability
subplot_data = orders[
    orders["price"] <= orders["price"].quantile(0.98)
].copy()

fig, axes = plt.subplots(
    2,
    2,
    figsize=(14, 10)
)

# Panel 1: Price distribution
sns.histplot(
    subplot_data["price"],
    kde=True,
    bins=40,
    color=teal,
    ax=axes[0, 0]
)

axes[0, 0].set_title("Product Price Distribution")
axes[0, 0].set_xlabel("Price (BRL)")
axes[0, 0].set_ylabel("Count")

# Panel 2: Freight distribution
sns.histplot(
    subplot_data["freight_value"],
    bins=40,
    color=light_teal,
    ax=axes[0, 1]
)

axes[0, 1].set_title("Freight Distribution")
axes[0, 1].set_xlabel("Freight (BRL)")
axes[0, 1].set_ylabel("Count")

# Panel 3: Price and freight relationship
sample = subplot_data.sample(
    min(len(subplot_data), 3000),
    random_state=42
)

sns.scatterplot(
    data=sample,
    x="price",
    y="freight_value",
    hue="payment_type",
    alpha=0.5,
    s=15,
    ax=axes[1, 0]
)

axes[1, 0].set_title("Price and Freight by Payment Method")
axes[1, 0].set_xlabel("Price (BRL)")
axes[1, 0].set_ylabel("Freight (BRL)")
axes[1, 0].legend(
    title="Payment Method",
    fontsize=8
)

# Panel 4: Price by payment type
sns.boxplot(
    data=subplot_data,
    x="payment_type",
    y="price",
    color=light_teal,
    ax=axes[1, 1]
)

axes[1, 1].set_title("Price by Payment Method")
axes[1, 1].set_xlabel("Payment Method")
axes[1, 1].set_ylabel("Price (BRL)")
axes[1, 1].tick_params(axis="x", rotation=20)

for ax in axes.flat:

    ax.grid(True, alpha=0.25)

fig.suptitle(
    "Exploring Product Prices and Purchasing Behavior",
    fontsize=17
)

save_figure(
    "12_four_panel_eda",
    "The four panels summarize price and freight "
    "distributions and purchasing behavior. Both "
    "monetary distributions are right-skewed, and "
    "payment groups show differences in product prices. "
    "The highest 2% of product prices are excluded "
    "from this figure for readability only."
)


#%% 2.10 Pair Plot [FE]

pair_features = [
    "price",
    "freight_value",
    "product_weight_g"
]

pair_data = orders[
    pair_features + ["payment_type"]
].dropna()

pair_data = pair_data.sample(
    min(len(pair_data), 1500),
    random_state=42
)

pair_data = pair_data.rename(columns={
    "price": "Price (BRL)",
    "freight_value": "Freight (BRL)",
    "product_weight_g": "Weight (g)",
    "payment_type": "Payment Method"
})

pair_grid = sns.pairplot(
    pair_data,
    hue="Payment Method",
    diag_kind="hist",
    corner=True,
    plot_kws={
        "alpha": 0.5,
        "s": 15
    }
)

pair_grid.fig.suptitle(
    "Pair Plot of Numerical Features",
    y=1.02
)

save_figure(
    "13_pair_plot",
    "The pair plot compares product price, freight "
    "and product weight. The distributions are skewed, "
    "and the scatter panels reveal relationships "
    "between numerical features."
)


#%% 2.11 Correlation Heatmap [FE]

correlation_matrix = similarity.pivot(
    index="var_a",
    columns="var_b",
    values="pearson"
)

plt.figure(figsize=(12, 9))

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    cbar_kws={
        "label": "Pearson Correlation"
    }
)

plt.title("Pearson Correlation Matrix")
plt.xlabel("Feature")
plt.ylabel("Feature")

plt.xticks(rotation=40, ha="right")

save_figure(
    "14_correlation_heatmap",
    "The heatmap identifies positive and negative "
    "linear relationships among numerical features. "
    "Correlation describes association but does "
    "not establish causation."
)


#%% 2.12 Covariance Heatmap [FE]

covariance_matrix = similarity.pivot(
    index="var_a",
    columns="var_b",
    values="covariance"
)

plt.figure(figsize=(13, 9))

sns.heatmap(
    covariance_matrix,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    annot_kws={"fontsize": 8},
    cbar_kws={
        "label": "Covariance"
    }
)

plt.title("Covariance Matrix")
plt.xlabel("Feature")
plt.ylabel("Feature")

plt.xticks(rotation=40, ha="right")

save_figure(
    "15_covariance_heatmap",
    "Covariance describes how numerical variables "
    "vary together. Unlike correlation, its magnitude "
    "depends on the original measurement units."
)


#%% 2.13 State Distance Heatmap [FE]

metric = state_distances["metric"].iloc[0]

distance_data = state_distances[
    state_distances["metric"] == metric
]

states = sorted(
    set(distance_data["state_a"]) |
    set(distance_data["state_b"])
)

distance_matrix = pd.DataFrame(
    np.nan,
    index=states,
    columns=states
)

for state in states:

    distance_matrix.loc[state, state] = 0

for _, row in distance_data.iterrows():

    distance_matrix.loc[
        row["state_a"], row["state_b"]
    ] = row["distance"]

    distance_matrix.loc[
        row["state_b"], row["state_a"]
    ] = row["distance"]

plt.figure(figsize=(12, 10))

sns.heatmap(
    distance_matrix,
    cmap="Greens",
    cbar_kws={"label": "Distance"}
)

plt.title(
    f"{metric.title()} Distances Between State Profiles"
)

plt.xlabel("Customer State")
plt.ylabel("Customer State")

save_figure(
    "16_state_distance_heatmap",
    "Smaller distances indicate more similar numerical "
    "state profiles. These distances describe customer "
    "and order characteristics rather than geography."
)


#%% 2.14 Joint Scatter Plot [FE]

relationship_data = orders[
    ["price", "freight_value"]
].dropna()

relationship_sample = relationship_data.sample(
    min(len(relationship_data), 3000),
    random_state=42
)

joint_scatter = sns.jointplot(
    data=relationship_sample,
    x="price",
    y="freight_value",
    kind="scatter",
    color=teal,
    height=8,
    alpha=0.45
)

joint_scatter.set_axis_labels(
    "Product Price (BRL)",
    "Freight Value (BRL)"
)

joint_scatter.fig.suptitle(
    "Joint Scatter of Product Price and Freight",
    y=1.02
)

save_figure(
    "17_joint_scatter",
    "The scatter plot shows the relationship between "
    "product price and freight cost. Marginal "
    "histograms describe each feature independently."
)


#%% 2.15 Joint KDE Plot [FE]

joint_kde = sns.jointplot(
    data=relationship_sample,
    x="price",
    y="freight_value",
    kind="kde",
    fill=True,
    color=teal,
    height=8
)

joint_kde.set_axis_labels(
    "Product Price (BRL)",
    "Freight Value (BRL)"
)

joint_kde.fig.suptitle(
    "Joint KDE of Product Price and Freight",
    y=1.02
)

save_figure(
    "18_joint_kde",
    "The highest-density regions identify common "
    "combinations of product price and freight cost. "
    "Lower-density regions represent less common "
    "combinations."
)


#%% 2.16 Regression Fit [FE]

plt.figure()

# Calculate a visual simple linear fit
slope, intercept = np.polyfit(
    relationship_data["price"],
    relationship_data["freight_value"],
    1
)

sns.scatterplot(
    data=relationship_sample,
    x="price",
    y="freight_value",
    color=teal,
    alpha=0.35,
    s=18,
    label="Sampled Order Lines"
)

x_line = np.linspace(
    relationship_data["price"].min(),
    relationship_data["price"].max(),
    200
)

plt.plot(
    x_line,
    slope * x_line + intercept,
    color=orange,
    linewidth=2,
    label="Linear Fit"
)

format_graph(
    "Linear Fit Between Product Price and Freight",
    "Product Price (BRL)",
    "Freight Value (BRL)"
)

plt.legend()

correlation = relationship_data["price"].corr(
    relationship_data["freight_value"]
)

save_figure(
    "19_simple_regression_fit",
    f"The Pearson correlation is {correlation:.2f}, "
    f"and the fitted slope is {slope:.2f}. "
    "The fitted line summarizes the linear relationship "
    "between price and freight. This is an exploratory "
    "simple linear fit, not the backend multiple "
    "regression model."
)


#%% 3.1 Time Series Line Plot [FE]

daily_data = timeseries[
    timeseries["grain"] == "daily"
].copy()

daily_data["period"] = pd.to_datetime(
    daily_data["period"]
)

daily_data = daily_data.sort_values("period")

plt.figure(figsize=(12, 6))

plt.plot(
    daily_data["period"],
    daily_data["n_orders"],
    color=teal,
    linewidth=1.2,
    label="Daily Orders"
)

format_graph(
    "Daily Order Activity",
    "Date",
    "Number of Orders"
)

plt.legend()

plt.gcf().autofmt_xdate()

peak = daily_data.loc[
    daily_data["n_orders"].idxmax()
]

save_figure(
    "20_daily_order_trends",
    f"The largest daily order count occurred on "
    f"{peak['period'].strftime('%B %d, %Y')}, "
    f"with {peak['n_orders']:,.0f} orders. "
    "Order activity generally increased during "
    "the observed period."
)


#%% 3.2 Revenue Area Plot [FE]

monthly_data = timeseries[
    timeseries["grain"] == "monthly"
].copy()

monthly_data["period"] = pd.to_datetime(
    monthly_data["period"]
)

monthly_data = monthly_data.sort_values("period")

plt.figure(figsize=(12, 6))

plt.fill_between(
    monthly_data["period"],
    monthly_data["revenue"],
    color=light_teal,
    alpha=0.7,
    label="Monthly Revenue"
)

plt.plot(
    monthly_data["period"],
    monthly_data["revenue"],
    color=teal
)

format_graph(
    "Monthly Revenue",
    "Month",
    "Revenue (BRL)"
)

plt.gca().yaxis.set_major_formatter(
    StrMethodFormatter("{x:,.2f}")
)

plt.legend()
plt.gcf().autofmt_xdate()

save_figure(
    "21_revenue_area_plot",
    "Monthly revenue generally increased during the "
    "observed period, alongside an increase in order "
    "activity. Comparisons involving partial months "
    "should be interpreted carefully."
)


#%% 3.3 Weekday Seasonality [FE]

weekday_data = timeseries[
    timeseries["grain"] == "weekday"
].copy()

weekday_order = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]

plt.figure()

ax = sns.barplot(
    data=weekday_data,
    x="period",
    y="n_orders",
    order=weekday_order,
    color=teal
)

label_bars(ax)

format_graph(
    "Average Order Activity by Weekday",
    "Day of the Week",
    "Average Daily Orders"
)

save_figure(
    "22_weekday_seasonality",
    "Average order activity is highest on Monday "
    "and lowest on Saturday, indicating differences "
    "between weekday and weekend purchasing behavior."
)


#%% 3.4 Autocorrelation and Correlogram [FE]

acf_data = acf[
    acf["series"] == "n_orders"
].copy()

plt.figure(figsize=(12, 6))

bar_colors = []

for significant in acf_data["significant"]:

    if significant == 1:
        bar_colors.append(teal)
    else:
        bar_colors.append(light_teal)

plt.bar(
    acf_data["lag"],
    acf_data["acf"],
    color=bar_colors,
    width=0.5
)

plt.axhline(
    0,
    color="black",
    linewidth=1
)

format_graph(
    "Autocorrelation of Daily Order Counts",
    "Lag (Days)",
    "Autocorrelation"
)

plt.ylim(-1.05, 1.05)

save_figure(
    "23_acf_correlogram",
    "Positive autocorrelation indicates that daily "
    "order counts are related to previous observations. "
    "The underlying upward trend may contribute "
    "to the observed autocorrelation."
)


#%% 3.5 Growth Comparison [FE]

growth_data = growth[
    (growth["block"] == "year_comparison") &
    (growth["measure"] == "orders_per_day") &
    (growth["item"] != "ratio")
]

plt.figure()

ax = sns.barplot(
    data=growth_data,
    x="item",
    y="value",
    color=teal
)

label_bars(ax)

format_graph(
    "Growth in Average Daily Orders",
    "Comparison Period",
    "Average Orders per Day"
)

save_figure(
    "24_order_growth",
    "Average daily orders increased from approximately "
    "89.72 in January-August 2017 to 216.57 during "
    "the comparable period in 2018, representing "
    "a 141.38% increase in average daily order activity."
)


#%% 4.1 Hypothesis Test Comparisons [FE]

fig, axes = plt.subplots(
    1,
    2,
    figsize=(13, 6)
)

test_group_labels = [
    ["Outside SP", "Sao Paulo"],
    ["Weekend", "Weekday"]
]

test_titles = [
    "Freight Value Comparison",
    "Order Value Comparison"
]

for i in range(2):

    row = tests_t.iloc[i]

    axes[i].bar(
        test_group_labels[i],
        [
            row["mean_group_1"],
            row["mean_group_2"]
        ],
        color=[teal, light_teal]
    )

    label_bars(axes[i])

    axes[i].set_title(test_titles[i])
    axes[i].set_xlabel("Group")
    axes[i].set_ylabel("Mean Value (BRL)")
    axes[i].grid(True, alpha=0.25)

fig.suptitle(
    "Two-Sample Hypothesis Test Comparisons"
)

save_figure(
    "25_hypothesis_tests",
    "Freight outside Sao Paulo is significantly more "
    "expensive than freight within Sao Paulo. "
    "The weekend and weekday order-value test "
    "does not provide sufficient evidence "
    "of different group means."
)


#%% 4.2 Q-Q Plots [FE]

fig, axes = plt.subplots(
    1,
    2,
    figsize=(13, 6)
)

states = ["raw", "log1p"]

titles = [
    "Original Product Prices",
    "Log-Transformed Product Prices"
]

for i in range(2):

    data = qq_points[
        (qq_points["view"] == "order") &
        (qq_points["variable"] == "price") &
        (qq_points["state"] == states[i])
    ]

    axes[i].scatter(
        data["theoretical"],
        data["ordered"],
        color=teal,
        s=10,
        alpha=0.65,
        label="Observed Quantiles"
    )

    slope, intercept = np.polyfit(
        data["theoretical"],
        data["ordered"],
        1
    )

    x_line = np.array([
        data["theoretical"].min(),
        data["theoretical"].max()
    ])

    axes[i].plot(
        x_line,
        slope * x_line + intercept,
        color=orange,
        linestyle="--",
        label="Reference Line"
    )

    axes[i].set_title(titles[i])
    axes[i].set_xlabel("Theoretical Normal Quantiles")
    axes[i].set_ylabel("Observed Quantiles")
    axes[i].legend()
    axes[i].grid(True, alpha=0.25)

fig.suptitle(
    "Q-Q Plots Before and After Log Transformation"
)

save_figure(
    "26_qq_plots",
    "Original product prices depart substantially "
    "from the normal reference line. Log transformation "
    "improves agreement with normality, although it "
    "does not prove that the data are normally distributed."
)


#%% 4.3 Normality Statistics [FE]

normality_data = tests_normality[
    tests_normality["view"] == "order"
]

normality_plot = normality_data.set_index(
    "variable"
)[
    ["shapiro_W", "shapiro_W_log"]
]

normality_plot.columns = [
    "Original",
    "Log-Transformed"
]

ax = normality_plot.plot(
    kind="bar",
    color=[teal, light_teal],
    figsize=(12, 6)
)

label_bars(ax)

plt.axhline(
    y=1,
    color=orange,
    linestyle="--",
    label="Normality Reference"
)

format_graph(
    "Shapiro-Wilk Statistics Before and After Transformation",
    "Numerical Feature",
    "Shapiro-Wilk W"
)

plt.xticks(rotation=25, ha="right")
plt.ylim(0, 1.18)
plt.legend()

save_figure(
    "27_normality_comparison",
    "All four tested order-level features improve "
    "according to the Shapiro-Wilk statistic after "
    "log transformation. The backend does not provide "
    "normality-test p-values."
)


#%% 5.1 LDA Class Balance [FE]

data = class_balance.sort_values(
    "orders",
    ascending=False
)

plt.figure()

ax = sns.barplot(
    data=data,
    x="class",
    y="orders",
    color=teal
)

label_bars(ax, "%d")

format_graph(
    "Classification Class Balance",
    "Order Class",
    "Number of Orders"
)

save_figure(
    "28_class_balance",
    "Low-value orders represent approximately 54.15% "
    "of observations. This provides a majority-class "
    "baseline for evaluating classification models."
)


#%% 5.2 LDA Separation [FE]

plt.figure()

sns.histplot(
    data=lda_axis,
    x="projection",
    hue="real",
    bins=75,
    stat="density",
    common_norm=False,
    element="step",
    alpha=0.45,
    palette=[light_teal, teal]
)

threshold = lda_cuts.loc[
    lda_cuts["line"] == "threshold - the midpoint",
    "value"
].iloc[0]

plt.axvline(
    threshold,
    color=orange,
    linestyle="--"
)

plt.text(
    threshold,
    plt.ylim()[1] * 0.9,
    f"Threshold: {threshold:.2f}",
    color=dark_teal
)

format_graph(
    "LDA Projection by Actual Class",
    "LDA Projection",
    "Probability Density"
)

save_figure(
    "29_lda_separation",
    "The LDA projection separates low-value and "
    "high-value orders to some extent. Overlapping "
    "distributions prevent perfect classification."
)


#%% 5.3 KNN Search [FE]

plt.figure()

plt.plot(
    knn_k_search["k"],
    knn_k_search["accuracy"] * 100,
    marker="o",
    color=teal,
    label="Search Accuracy"
)

best_k = knn_k_search.loc[
    knn_k_search["accuracy"].idxmax(),
    "k"
]

plt.axvline(
    best_k,
    color=orange,
    linestyle="--",
    label=f"Best k = {int(best_k)}"
)

format_graph(
    "KNN Accuracy by Number of Neighbors",
    "Number of Neighbors (k)",
    "Cross-Validation Accuracy (%)"
)

plt.legend()

save_figure(
    "30_knn_search",
    f"The highest reported k-search accuracy occurs "
    f"at k = {int(best_k)}. The search accuracy "
    "and final distance-weighted model test "
    "accuracy are different evaluation results."
)


#%% 5.4 Confusion Matrices [FE]

fig, axes = plt.subplots(
    1,
    2,
    figsize=(13, 6)
)

model_names = [
    "LDA",
    "KNN (k=7, distance)"
]

for i in range(2):

    data = confusion[
        confusion["model"] == model_names[i]
    ]

    matrix = data.pivot(
        index="real",
        columns="predicted",
        values="n"
    )

    matrix = matrix.reindex(
        index=["real low", "real high"],
        columns=["pred low", "pred high"]
    )

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".0f",
        cmap="Greens",
        cbar=True,
        ax=axes[i]
    )

    axes[i].set_title(model_names[i])
    axes[i].set_xlabel("Predicted Class")
    axes[i].set_ylabel("Actual Class")

fig.suptitle(
    "Classification Confusion Matrices"
)

save_figure(
    "31_confusion_matrices",
    "KNN makes fewer classification errors than LDA "
    "for both low-value and high-value orders. "
    "The diagonal cells represent correct predictions."
)


#%% 5.5 ROC Curves [FE]

plt.figure()

for i in range(len(model_names)):

    name = model_names[i]

    data = roc[
        roc["model"] == name
    ]

    auc_value = models.loc[
        models["model"] == name,
        "auc"
    ].iloc[0]

    plt.plot(
        data["fpr"],
        data["tpr"],
        linewidth=2,
        color=colors[i],
        label=f"{name}: AUC = {auc_value:.2f}"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Chance"
)

format_graph(
    "Receiver Operating Characteristic Curves",
    "False Positive Rate",
    "True Positive Rate"
)

plt.xlim(0, 1)
plt.ylim(0, 1.02)
plt.legend()

save_figure(
    "32_roc_curves",
    "KNN has a higher reported AUC than LDA, "
    "indicating better discrimination between "
    "low-value and high-value orders."
)


#%% 5.6 Classification Model Comparison [FE]

comparison = models.set_index("model")[
    [
        "accuracy",
        "auc",
        "cv_mean"
    ]
] * 100

comparison.columns = [
    "Test Accuracy",
    "AUC",
    "CV Accuracy"
]

ax = comparison.plot(
    kind="bar",
    figsize=(11, 6),
    color=[teal, light_teal, blue]
)

label_bars(ax, "%.2f")

format_graph(
    "Classification Model Performance",
    "Model",
    "Metric (%)"
)

plt.xticks(rotation=0)
plt.legend()

save_figure(
    "33_classification_comparison",
    "KNN achieves higher test accuracy, AUC and "
    "mean cross-validation accuracy than LDA. "
    "AUC is expressed as a percentage in this figure."
)


#%% 5.7 Regression Coefficients [FE]

data = regression_coefficients.copy()

plt.figure(figsize=(11, 6))

lower_error = (
    data["coefficient"] - data["ci_low"]
)

upper_error = (
    data["ci_high"] - data["coefficient"]
)

plt.errorbar(
    data["coefficient"],
    data["variable"],
    xerr=[lower_error, upper_error],
    fmt="o",
    color=teal,
    capsize=4,
    label="Coefficient and Confidence Interval"
)

plt.axvline(
    x=0,
    color="gray",
    linestyle="--"
)

format_graph(
    "OLS Regression Coefficients",
    "Regression Coefficient",
    "Predictor"
)

plt.legend()

save_figure(
    "34_regression_coefficients",
    "The coefficient estimates summarize fitted "
    "relationships with log-transformed freight cost. "
    "Individual coefficients must be interpreted "
    "carefully because of substantial multicollinearity."
)


#%% 5.8 Variance Inflation Factors [FE]

data = regression_coefficients.sort_values(
    "vif",
    ascending=True
)

plt.figure()

plt.barh(
    data["variable"],
    data["vif"],
    color=[
        red if value > 10 else teal
        for value in data["vif"]
    ]
)

plt.xscale("log")

plt.axvline(
    5,
    color=orange,
    linestyle="--",
    label="VIF = 5"
)

plt.axvline(
    10,
    color=red,
    linestyle=":",
    label="VIF = 10"
)

format_graph(
    "Variance Inflation Factors",
    "VIF (Logarithmic Scale)",
    "Predictor"
)

plt.legend()

save_figure(
    "35_vif",
    "Four predictors have VIF values above 10, "
    "indicating substantial multicollinearity. "
    "Product volume is strongly related to the "
    "product dimensions used to calculate it."
)


#%% 5.9 Regularization Model Comparison [FE]

data = regression_models.set_index("model")[
    ["train_r2", "test_r2"]
]

data.columns = [
    "Training R Squared",
    "Testing R Squared"
]

ax = data.plot(
    kind="bar",
    figsize=(11, 6),
    color=[teal, light_teal]
)

label_bars(ax)

format_graph(
    "Regression Model Performance",
    "Regression Model",
    "R Squared"
)

plt.xticks(rotation=0)
plt.legend()

save_figure(
    "36_regression_model_comparison",
    "OLS, Ridge, Lasso and Elastic Net have similar "
    "reported predictive performance. Regularization "
    "may improve model stability or simplicity "
    "without substantially changing testing R squared."
)


#%% 5.10 Regularization Paths [FE]

fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 6)
)

regularization_names = [
    "ridge",
    "lasso"
]

for i in range(2):

    data = regularization_path[
        regularization_path["model"] ==
        regularization_names[i]
    ]

    for feature in data["variable"].unique():

        feature_data = data[
            data["variable"] == feature
        ].sort_values("alpha")

        axes[i].plot(
            feature_data["alpha"],
            feature_data["coefficient"],
            label=feature
        )

    axes[i].set_xscale("log")

    axes[i].set_title(
        regularization_names[i].title()
    )

    axes[i].set_xlabel("Regularization Strength")
    axes[i].set_ylabel("Coefficient")
    axes[i].axhline(0, color="gray")
    axes[i].legend(fontsize=8)
    axes[i].grid(True, alpha=0.25)

fig.suptitle(
    "Ridge and Lasso Regularization Paths"
)

save_figure(
    "37_regularization_paths",
    "Increasing regularization strength shrinks "
    "coefficient magnitudes. Lasso can set coefficients "
    "exactly to zero, whereas Ridge generally "
    "shrinks coefficients without eliminating them."
)


#%% 6.1 PCA Scree Plot [FE]

plt.figure()

plt.bar(
    pca_components["component"],
    pca_components["explained_pct"],
    color=teal,
    label="Individual Variance"
)

plt.plot(
    pca_components["component"],
    pca_components["cumulative_pct"],
    marker="o",
    color=orange,
    linewidth=2,
    label="Cumulative Variance"
)

format_graph(
    "PCA Explained and Cumulative Variance",
    "Principal Component",
    "Explained Variance (%)"
)

plt.ylim(0, 110)
plt.legend()

save_figure(
    "38_pca_scree",
    "The first two principal components retain "
    "approximately 62.89% of the original variance. "
    "This allows seven original PCA features to "
    "be represented in a two-dimensional visualization."
)


#%% 6.2 PCA Variable Contributions [FE]

data = pca_variables.set_index("variable")[
    ["contrib_PC1", "contrib_PC2"]
]

data.columns = [
    "PC1",
    "PC2"
]

ax = data.plot(
    kind="bar",
    figsize=(12, 6),
    color=[teal, light_teal]
)

label_bars(ax)

format_graph(
    "Variable Contributions to PC1 and PC2",
    "Customer Feature",
    "Contribution (%)"
)

plt.xticks(rotation=30, ha="right")
plt.legend()

save_figure(
    "39_pca_contributions",
    "PC1 primarily represents purchasing behavior, "
    "including spending, price and freight. PC2 "
    "primarily represents delivery and delay behavior."
)


#%% 6.3 K-Means Elbow and Silhouette Plots [FE]

fig, axes = plt.subplots(
    1,
    2,
    figsize=(13, 6)
)

axes[0].plot(
    clusters["k"],
    clusters["wss"],
    marker="o",
    color=teal
)

axes[0].axvline(
    4,
    color=orange,
    linestyle="--",
    label="Selected k = 4"
)

axes[0].set_title("Elbow Method")
axes[0].set_xlabel("Number of Clusters (k)")
axes[0].set_ylabel("Within-Cluster Sum of Squares")
axes[0].legend()

silhouette_data = clusters.dropna(
    subset=["silhouette"]
)

axes[1].plot(
    silhouette_data["k"],
    silhouette_data["silhouette"],
    marker="o",
    color=teal
)

axes[1].axvline(
    4,
    color=orange,
    linestyle="--",
    label="Selected k = 4"
)

axes[1].set_title("Silhouette Scores")
axes[1].set_xlabel("Number of Clusters (k)")
axes[1].set_ylabel("Silhouette Score")
axes[1].legend()

for ax in axes:

    ax.grid(True, alpha=0.25)

fig.suptitle(
    "K-Means Cluster Selection"
)

save_figure(
    "40_cluster_selection",
    "Within-cluster sum of squares decreases as k "
    "increases. Although k = 2 has the highest "
    "reported silhouette score, the backend selected "
    "four clusters for more detailed segmentation."
)


#%% 6.4 Cluster Scatter Plot [FE]

segment_data = pca_scores.merge(
    customers,
    on="customer_unique_id",
    how="inner"
)

segment_sample = segment_data.sample(
    min(len(segment_data), 5000),
    random_state=42
)

plt.figure(figsize=(11, 7))

sns.scatterplot(
    data=segment_sample,
    x="PC1",
    y="PC2",
    hue="cluster",
    palette=[teal, light_teal, blue, orange],
    alpha=0.6,
    s=15
)

plt.scatter(
    cluster_profiles["PC1"],
    cluster_profiles["PC2"],
    color="black",
    marker="x",
    s=100,
    label="Cluster Centers"
)

format_graph(
    "Customer Segmentation in PCA Space",
    "Principal Component 1",
    "Principal Component 2"
)

plt.legend(title="Customer Cluster")

save_figure(
    "41_cluster_scatter",
    "The four customer clusters occupy different "
    "regions of the first two principal components. "
    "The scatter plot displays a reproducible "
    "sample of 5,000 customers."
)


#%% 6.5 Three-Dimensional Scatter Plot [FE]

fig = plt.figure(figsize=(11, 9))

ax = fig.add_subplot(
    111,
    projection="3d"
)

cluster_palette = [
    teal,
    light_teal,
    blue,
    orange
]

for cluster in sorted(
    segment_sample["cluster"].unique()
):

    data = segment_sample[
        segment_sample["cluster"] == cluster
    ]

    ax.scatter(
        data["PC1"],
        data["PC2"],
        data["Monetary"],
        color=cluster_palette[int(cluster)],
        alpha=0.6,
        s=8,
        label=f"Cluster {cluster}"
    )

ax.set_title(
    "3D Customer Segmentation"
)

ax.set_xlabel("Principal Component 1")
ax.set_ylabel("Principal Component 2")
ax.set_zlabel("Total Spending (BRL)")

ax.view_init(
    elev=25,
    azim=45
)

ax.legend()
ax.grid(True)

save_figure(
    "42_3d_scatter",
    "Adding total customer spending as a third axis "
    "provides another view of the differences "
    "between customer segments. The third axis "
    "is an original feature rather than PC3."
)


#%% 6.6 Contour Plot [FE]

plt.figure(figsize=(11, 7))

plt.hist2d(
    segment_data["PC1"],
    segment_data["PC2"],
    bins=60,
    cmap="Greens"
)

plt.colorbar(
    label="Number of Customers"
)

# Calculate bin counts for contour lines
counts, x_edges, y_edges = np.histogram2d(
    segment_data["PC1"],
    segment_data["PC2"],
    bins=60
)

x_centers = (
    x_edges[:-1] + x_edges[1:]
) / 2

y_centers = (
    y_edges[:-1] + y_edges[1:]
) / 2

plt.contour(
    x_centers,
    y_centers,
    counts.T,
    levels=7,
    colors=dark_teal,
    linewidths=0.8
)

plt.scatter(
    cluster_profiles["PC1"],
    cluster_profiles["PC2"],
    marker="x",
    color="black",
    s=80,
    label="Cluster Centers"
)

format_graph(
    "Customer Concentration in PCA Space",
    "Principal Component 1",
    "Principal Component 2"
)

plt.legend()

save_figure(
    "43_contour_plot",
    "The contour lines and color scale identify "
    "regions of PCA space containing larger "
    "numbers of customers. Most customers occupy "
    "a relatively concentrated region."
)


#%% 6.7 Cluster Profiles [FE]

plt.figure()

ax = sns.barplot(
    data=cluster_profiles,
    x="cluster",
    y="Monetary",
    color=teal
)

label_bars(ax)

format_graph(
    "Average Customer Spending by Cluster",
    "Customer Cluster",
    "Average Total Spending (BRL)"
)

save_figure(
    "44_cluster_spending",
    "Cluster 0 has the highest average customer "
    "spending, while Cluster 1 has the lowest. "
    "The segmentation therefore identifies "
    "customers with different purchasing behavior."
)


#%% 6.8 Anomaly Detection [FE]

data = anomalies.copy()

data["Status"] = "Other Customers"

data.loc[
    data["is_outlier"] == True,
    "Status"
] = "Flagged Outliers"

plt.figure(figsize=(11, 6))

sns.histplot(
    data=data,
    x="distance",
    hue="Status",
    bins=70,
    palette={
        "Other Customers": light_teal,
        "Flagged Outliers": red
    },
    element="step",
    alpha=0.65
)

plt.yscale("log")

format_graph(
    "Customer Distances from Cluster Centers",
    "Centroid Distance",
    "Number of Customers (Log Scale)"
)

save_figure(
    "45_anomaly_detection",
    "Approximately 1% of customers were flagged "
    "as potential anomalies based on centroid distance. "
    "Flagged customers are unusual observations "
    "and are not necessarily incorrect data."
)


#%% 6.9 Outlier Profile Comparison [FE]

data = outlier_profile[
    outlier_profile["variable"] == "Monetary"
].iloc[0]

plt.figure()

plt.bar(
    ["Flagged Outliers", "Other Customers"],
    [
        data["outliers"],
        data["everyone else"]
    ],
    color=[red, light_teal]
)

label_bars(plt.gca())

format_graph(
    "Average Spending of Flagged Customers",
    "Customer Status",
    "Average Total Spending (BRL)"
)

save_figure(
    "46_outlier_spending",
    "Flagged customers spend substantially more "
    "than other customers on average. Some unusual "
    "customers may therefore represent especially "
    "valuable customers rather than errors."
)


#%% Formatted Summary Tables [FE]

save_table(
    "Table 1: Data Cleaning",
    cleaning,
    "Most observations were retained, with missing "
    "values accounting for most removed rows."
)

save_table(
    "Table 2: Numerical Summary Statistics",
    numeric_summary,
    "Numerical features differ in scale, center "
    "and variability. Mean-median differences "
    "indicate asymmetric distributions."
)

save_table(
    "Table 3: Hypothesis Test Results",
    tests_t,
    "The freight comparison provides evidence "
    "of different group means. The weekend-weekday "
    "comparison does not."
)

save_table(
    "Table 4: Normality Statistics",
    tests_normality,
    "Log transformation improves several "
    "measures of agreement with normality."
)

save_table(
    "Table 5: Classification Model Results",
    models,
    "KNN has higher reported classification accuracy "
    "and AUC than LDA."
)

save_table(
    "Table 6: Overall Regression Results",
    regression,
    "The overall regression F-test provides "
    "evidence that at least one slope coefficient "
    "differs from zero."
)

save_table(
    "Table 7: Regression Coefficients",
    regression_coefficients,
    "Several predictors have substantial "
    "multicollinearity, which affects interpretation "
    "of individual coefficient estimates."
)

save_table(
    "Table 8: Regularization Results",
    regression_models,
    "The regression models achieve similar "
    "predictive performance, while Lasso "
    "provides feature selection."
)

save_table(
    "Table 9: PCA Explained Variance",
    pca_components,
    "PC1 and PC2 retain approximately 62.89% "
    "of the original variance."
)

save_table(
    "Table 10: Customer Cluster Profiles",
    cluster_profiles,
    "The four clusters differ in purchasing "
    "and delivery behavior."
)

save_table(
    "Table 11: Outlier Profile Comparison",
    outlier_profile,
    "Flagged customers have substantially higher "
    "average spending than other customers."
)


#%% Save Observations and Tables [FE]

with open(
    "figures/observations.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "\n\n".join(observations)
    )

with open(
    "figures/summary_tables.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "\n\n".join(tables)
    )


#%% Completion Message [FE]

print()
print("Static figure generation complete!")
print("Figures saved:", len(observations))
print("Tables saved:", len(tables))
print("All files are located in the figures folder.")