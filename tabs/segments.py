#%% Imports [FE]
from dash import html, dcc, Input, Output, callback
import dash_bootstrap_components as dbc
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from data_loader import customers
from data_loader import pca_components, pca_variables, pca_scores
from data_loader import clusters, cluster_profiles, cluster_crosstab
from data_loader import anomalies, outlier_profile


#%% Segments Setup

# Readable customer feature labels
customer_labels = {
    "Monetary": "Total Spending (BRL)",
    "AvgPrice": "Average Product Price (BRL)",
    "AvgFreight": "Average Freight (BRL)",
    "AvgWeight": "Average Product Weight (g)",
    "AvgInstallments": "Average Installments",
    "AvgDeliveryDays": "Average Delivery Days",
    "AvgDelayDays": "Average Delay Days",
    "Recency": "Recency (Days)",
    "Frequency": "Purchase Frequency"
}

profile_labels = {
    "n": "Number of Customers",
    "pct": "Percentage of Customers (%)",
    "silhouette_mean": "Mean Silhouette Score",
    "pct_negative": "Negative Silhouette Scores (%)"
}

profile_labels.update(customer_labels)

category_labels = {
    "product_category_name": "Product Category",
    "customer_state": "Customer State",
    "payment_type": "Payment Type"
}

# Consistent colors for the four clusters
cluster_colors = {
    "Cluster 0": "#277c6a",
    "Cluster 1": "#8ab9ac",
    "Cluster 2": "#2563a6",
    "Cluster 3": "#d97706"
}

cluster_names = [
    "Cluster 0",
    "Cluster 1",
    "Cluster 2",
    "Cluster 3"
]

# Customer feature dropdown options
customer_options = []

for feature in customer_labels:

    customer_options.append({
        "label": customer_labels[feature],
        "value": feature
    })

# PCA coloring options
pca_color_options = [
    {"label": "Customer Cluster", "value": "cluster"}
]

pca_color_options = pca_color_options + customer_options

# Cluster profile dropdown options
profile_options = []

for feature in profile_labels:

    profile_options.append({
        "label": profile_labels[feature],
        "value": feature
    })

# Category dropdown options
segment_category_options = []

for feature in category_labels:

    segment_category_options.append({
        "label": category_labels[feature],
        "value": feature
    })

# Cluster selection options
cluster_options = []

for cluster in sorted(cluster_profiles["cluster"].unique()):

    cluster_options.append({
        "label": f"Cluster {cluster}",
        "value": int(cluster)
    })

anomaly_cluster_options = [
    {"label": "All Clusters", "value": "all"}
]

for cluster in sorted(cluster_profiles["cluster"].unique()):

    anomaly_cluster_options.append({
        "label": f"Cluster {cluster}",
        "value": str(cluster)
    })

# Merge PCA scores with customer characteristics
segment_data = pca_scores.merge(
    customers,
    on="customer_unique_id",
    how="inner"
)

# Add readable cluster names
segment_data["Cluster"] = (
    "Cluster " + segment_data["cluster"].astype(str)
)

# Prepare the anomaly data
anomaly_data = anomalies.copy()

anomaly_data["Status"] = "Other Customers"

anomaly_data.loc[
    anomaly_data["is_outlier"] == True,
    "Status"
] = "Flagged Outliers"

anomaly_data["Cluster"] = (
    "Cluster " + anomaly_data["cluster"].astype(str)
)

# The backend uses four clusters
selected_cluster_count = cluster_profiles["cluster"].nunique()


#%% Graph Formatting

def format_segment_graph(fig, height=450):

    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=40, r=40, t=65, b=65)
    )

    fig.update_xaxes(showgrid=True)
    fig.update_yaxes(showgrid=True)

    return fig


#%% Number Formatting

def format_segment_number(value):

    if pd.isna(value):
        return "N/A"

    return f"{value:,.2f}"


#%% Segments Layout

segments_layout = html.Div([
    html.H2("Customer Segmentation"),

    html.P("Investigate customer purchasing behavior through "
           "principal component analysis, K-means clustering, "
           "customer profiles, and anomaly detection."),

    html.P("Each observation in the PCA and clustering analysis "
           "represents a unique customer."),

    # 6.1 PCA Explained Variance
    dbc.Card([
        dbc.CardHeader(
            html.H5("6.1 PCA Explained Variance",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            html.P("Principal component analysis reduces the "
                   "number of variables while preserving as "
                   "much variation in the data as possible."),

            html.Label("Select a PCA measure:"),

            dbc.RadioItems(
                id="pca-variance-view",
                options=[
                    {"label": "Explained variance",
                     "value": "explained_pct"},
                    {"label": "Eigenvalues",
                     "value": "eigenvalue"},
                    {"label": "Cumulative variance",
                     "value": "cumulative_pct"},
                    {"label": "Combined scree plot",
                     "value": "combined"}
                ],
                value="combined",
                inline=True
            ),

            html.Label(
                "Select the number of retained components:",
                className="mt-3"
            ),

            dcc.Slider(
                id="pca-component-count",
                min=1,
                max=len(pca_components),
                step=1,
                value=2,
                marks={
                    i: str(i)
                    for i in range(1, len(pca_components) + 1)
                }
            ),

            # PCA KPI Cards
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="pca-total-customers",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Customers Analyzed")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="pca-original-features",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Original PCA Features")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="pca-retained-components",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Selected Components")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            dbc.Badge(
                                id="pca-retained-variance",
                                color="success",
                                className="fs-5"
                            ),
                            html.P(
                                "Cumulative Explained Variance",
                                className="mt-2"
                            )
                        ])
                    ], className="h-100")
                ], xs=6, lg=3)

            ], className="g-3 mt-2"),

            dbc.Spinner(
                dcc.Graph(id="pca-variance-graph")
            ),

            html.H5("PCA Summary Table"),
            html.Div(id="pca-variance-table"),

            html.H5("Observation"),
            html.P(id="pca-variance-observation"),

            html.Small("The slider explores the variance retained "
                       "by different numbers of components. "
                       "The backend customer visualization uses "
                       "the first two principal components.")
        ])
    ], className="mt-3"),

    # 6.2 PCA Variable Contributions
    dbc.Card([
        dbc.CardHeader(
            html.H5("6.2 PCA Variable Contributions",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            html.P("Examine how the original customer features "
                   "contribute to the first two principal components."),

            html.Label("Select a PCA statistic:"),

            dbc.RadioItems(
                id="pca-variable-view",
                options=[
                    {"label": "Contribution (%)",
                     "value": "contrib"},
                    {"label": "Variance retained (%)",
                     "value": "held"},
                    {"label": "Loadings",
                     "value": "loading"},
                    {"label": "Eigenvector weights",
                     "value": "eigvec"},
                    {"label": "Combined variance retained",
                     "value": "combined"}
                ],
                value="contrib",
                inline=True
            ),

            dbc.Checklist(
                id="pca-variable-components",
                options=[
                    {"label": "PC1", "value": "PC1"},
                    {"label": "PC2", "value": "PC2"}
                ],
                value=["PC1", "PC2"],
                inline=True,
                className="mt-3"
            ),

            dcc.Graph(id="pca-variable-graph"),

            html.H5("PCA Variable Summary"),
            html.Div(id="pca-variable-table"),

            html.H5("Observation"),
            html.P(id="pca-variable-observation"),

            html.Small("Contribution describes a variable's share "
                       "of a component. Variance retained describes "
                       "how much of the original variable's variance "
                       "is represented by the component.")
        ])
    ], className="mt-3"),

    # 6.3 K-Means Cluster Selection
    dbc.Card([
        dbc.CardHeader(
            html.H5("6.3 K-Means Cluster Selection",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            html.P("K-means groups customers into clusters "
                   "based on similarity. The elbow method "
                   "and silhouette score help evaluate "
                   "different numbers of clusters."),

            html.Label("Select a clustering measure:"),

            dbc.RadioItems(
                id="cluster-selection-view",
                options=[
                    {"label": "Elbow plot (WSS)",
                     "value": "wss"},
                    {"label": "Silhouette score",
                     "value": "silhouette"},
                    {"label": "WSS reduction (%)",
                     "value": "wss_drop_pct"}
                ],
                value="wss",
                inline=True
            ),

            html.Label(
                "Explore the number of clusters (k):",
                className="mt-3"
            ),

            dcc.Slider(
                id="cluster-selected-k",
                min=1,
                max=10,
                step=1,
                value=4,
                marks={
                    i: str(i)
                    for i in range(1, 11)
                }
            ),

            # Clustering KPI Cards
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="cluster-k-value",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Selected k")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="cluster-wss",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Within-Cluster Sum of Squares")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            dbc.Badge(
                                id="cluster-silhouette",
                                color="secondary",
                                className="fs-5"
                            ),
                            html.P(
                                "Silhouette Score",
                                className="mt-2"
                            )
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="cluster-wss-drop",
                                style={"color": "#277c6a"}
                            ),
                            html.P("WSS Reduction")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3)

            ], className="g-3 mt-2"),

            dcc.Graph(id="cluster-selection-graph"),

            html.H5("Cluster Selection Results"),
            html.Div(id="cluster-selection-table"),

            html.H5("Observation"),
            html.P(id="cluster-selection-observation"),

            html.Small("The backend selected four clusters. "
                       "Changing the slider explores the stored "
                       "evaluation results without retraining "
                       "or changing the final cluster assignments.")
        ])
    ], className="mt-3"),

    # 6.4 Customer Segmentation
    dbc.Card([
        dbc.CardHeader(
            html.H5("6.4 Customer Segmentation",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            html.P("Visualize customer positions on the first "
                   "two principal components and explore "
                   "their cluster assignments."),

            dbc.Row([
                dbc.Col([
                    html.Label("Select a visualization:"),

                    dbc.RadioItems(
                        id="segment-chart-type",
                        options=[
                            {"label": "2D scatter",
                             "value": "scatter"},
                            {"label": "3D scatter",
                             "value": "3d"},
                            {"label": "Count contour",
                             "value": "contour"}
                        ],
                        value="scatter",
                        inline=True
                    )
                ], xs=12, md=6),

                dbc.Col([
                    html.Label("Color scatter points by:"),

                    dbc.Select(
                        id="segment-color-feature",
                        options=pca_color_options,
                        value="cluster"
                    )
                ], xs=12, md=6)

            ], className="g-3"),

            html.Label(
                "Third axis (used for the 3D plot):",
                className="mt-3"
            ),

            dbc.Select(
                id="segment-third-axis",
                options=customer_options,
                value="Monetary"
            ),

            html.Label(
                "Select customer clusters:",
                className="mt-3"
            ),

            dbc.Checklist(
                id="segment-selected-clusters",
                options=cluster_options,
                value=[0, 1, 2, 3],
                inline=True
            ),

            html.Label(
                "Maximum number of scatter points:",
                className="mt-3"
            ),

            dcc.Slider(
                id="segment-sample-size",
                min=1000,
                max=10000,
                step=1000,
                value=5000,
                marks={
                    1000: "1,000",
                    3000: "3,000",
                    5000: "5,000",
                    7000: "7,000",
                    10000: "10,000"
                }
            ),

            dbc.Checklist(
                id="segment-centers",
                options=[
                    {"label": "Show cluster centers",
                     "value": "centers"}
                ],
                value=["centers"],
                className="mt-3"
            ),

            html.P(
                id="segment-sample-description",
                className="mt-2"
            ),

            dbc.Spinner(
                dcc.Graph(id="segment-scatter-graph")
            ),

            html.H5("Observation"),
            html.P(id="segment-scatter-observation"),

            html.Small("Scatter plots use reproducible samples "
                       "to improve performance. The contour plot "
                       "uses all customers in the selected clusters. "
                       "The third axis of the 3D scatter is an "
                       "original customer feature, not PC3. "
                       "Color selection applies to scatter plots, "
                       "and cluster centers are shown on 2D views.")
        ])
    ], className="mt-3"),

    # 6.5 Cluster Profiles
    dbc.Card([
        dbc.CardHeader(
            html.H5("6.5 Cluster Profiles",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            html.P("Compare the characteristics of the four "
                   "customer segments identified by K-means."),

            # Cluster Profile KPI Cards
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="profile-customer-count",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Total Customers")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="profile-cluster-count",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Number of Clusters")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="profile-largest-cluster",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Largest Cluster")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="profile-highest-spending",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Highest Average Spending")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3)

            ], className="g-3"),

            html.Label(
                "Select a customer characteristic:",
                className="mt-3"
            ),

            dbc.Select(
                id="profile-selected-feature",
                options=profile_options,
                value="Monetary"
            ),

            dcc.Graph(id="profile-comparison-graph"),

            html.H5("Observation"),
            html.P(id="profile-comparison-observation"),

            html.Hr(),

            html.H5("Cluster Profile Heatmap"),

            dbc.Checklist(
                id="profile-heatmap-features",
                options=customer_options,
                value=[
                    "Monetary",
                    "AvgPrice",
                    "AvgFreight",
                    "AvgWeight",
                    "AvgInstallments",
                    "AvgDeliveryDays",
                    "AvgDelayDays"
                ],
                inline=True
            ),

            dcc.Graph(id="profile-heatmap"),

            html.H5("Observation"),
            html.P(id="profile-heatmap-observation"),

            html.Small("The heatmap standardizes each "
                       "characteristic across the four cluster "
                       "means to allow comparisons between "
                       "features measured in different units. "
                       "Positive values are above the unweighted "
                       "average of the four cluster means."),

            html.Hr(),

            html.H5("Cluster Profile Summary"),

            dbc.RadioItems(
                id="profile-table-view",
                options=[
                    {"label": "All characteristics",
                     "value": "all"},
                    {"label": "Purchasing behavior",
                     "value": "purchase"},
                    {"label": "Delivery behavior",
                     "value": "delivery"},
                    {"label": "Cluster quality",
                     "value": "quality"}
                ],
                value="all",
                inline=True
            ),

            html.Div(
                id="profile-summary-table",
                className="mt-3"
            ),

            html.H5("Observation"),
            html.P(id="profile-table-observation")
        ])
    ], className="mt-3"),

    # 6.6 Categorical Cluster Comparisons
    dbc.Card([
        dbc.CardHeader(
            html.H5("6.6 Categorical Cluster Comparisons",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            html.P("Investigate how product categories, "
                   "customer locations, and payment methods "
                   "differ across customer segments."),

            dbc.Row([
                dbc.Col([
                    html.Label("Select a categorical feature:"),

                    dbc.Select(
                        id="segment-category",
                        options=segment_category_options,
                        value="payment_type"
                    )
                ], xs=12, md=4),

                dbc.Col([
                    html.Label("Select a measure:"),

                    dbc.RadioItems(
                        id="segment-category-measure",
                        options=[
                            {"label": "Count",
                             "value": "n"},
                            {"label": "Percentage",
                             "value": "pct_of_cluster"}
                        ],
                        value="pct_of_cluster",
                        inline=True
                    )
                ], xs=12, md=4),

                dbc.Col([
                    html.Label("Select a visualization:"),

                    dbc.RadioItems(
                        id="segment-category-chart",
                        options=[
                            {"label": "Stacked bar",
                             "value": "stack"},
                            {"label": "Grouped bar",
                             "value": "group"}
                        ],
                        value="stack",
                        inline=True
                    )
                ], xs=12, md=4)

            ], className="g-3"),

            html.Label(
                "Number of leading categories to display:",
                className="mt-3"
            ),

            dcc.Slider(
                id="segment-category-limit",
                min=3,
                max=10,
                step=1,
                value=5,
                marks={
                    i: str(i)
                    for i in range(3, 11)
                }
            ),

            dbc.Spinner(
                dcc.Graph(id="segment-category-graph")
            ),

            html.H5("Dominant Category by Cluster"),
            html.Div(id="segment-category-table"),

            html.H5("Observation"),
            html.P(id="segment-category-observation"),

            html.Small("The categorical comparisons use order "
                       "lines associated with customers in each "
                       "cluster, rather than unique customer "
                       "counts. Remaining categories are combined "
                       "into Other.")
        ])
    ], className="mt-3"),

    # 6.7 Anomaly Detection
    dbc.Card([
        dbc.CardHeader(
            html.H5("6.7 Anomaly Detection",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            html.P("Identify customers flagged by the backend "
                   "as unusual based on their distance from "
                   "their assigned cluster center."),

            dbc.Row([
                dbc.Col([
                    html.Label("Select a cluster:"),

                    dbc.Select(
                        id="anomaly-selected-cluster",
                        options=anomaly_cluster_options,
                        value="all"
                    )
                ], xs=12, md=4),

                dbc.Col([
                    html.Label("Select a visualization:"),

                    dbc.RadioItems(
                        id="anomaly-chart-type",
                        options=[
                            {"label": "Distance histogram",
                             "value": "hist"},
                            {"label": "PCA scatter",
                             "value": "scatter"}
                        ],
                        value="hist",
                        inline=True
                    )
                ], xs=12, md=4),

                dbc.Col([
                    html.Label("Histogram count axis:"),

                    dbc.RadioItems(
                        id="anomaly-axis-scale",
                        options=[
                            {"label": "Logarithmic",
                             "value": "log"},
                            {"label": "Linear",
                             "value": "linear"}
                        ],
                        value="log",
                        inline=True
                    )
                ], xs=12, md=4)

            ], className="g-3"),

            # Anomaly KPI Cards
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="anomaly-customer-count",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Customers Analyzed")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="anomaly-outlier-count",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Flagged Outliers")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            dbc.Badge(
                                id="anomaly-outlier-percent",
                                color="secondary",
                                className="fs-5"
                            ),
                            html.P(
                                "Percentage Flagged",
                                className="mt-2"
                            )
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="anomaly-average-distance",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Average Centroid Distance")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3)

            ], className="g-3 mt-2"),

            dbc.Spinner(
                dcc.Graph(id="anomaly-graph")
            ),

            html.H5("Observation"),
            html.P(id="anomaly-observation"),

            html.Small("The scatter view includes all flagged "
                       "customers in the selected cluster and "
                       "a reproducible sample of up to 5,000 "
                       "other customers. Histogram counts "
                       "use all selected observations."),

            html.Hr(),

            # Outlier profile comparison
            html.H5("Outlier Profile Comparison"),

            html.P("Compare average characteristics of flagged "
                   "customers with all other customers. "
                   "This comparison uses the full customer "
                   "dataset, independently of the cluster filter."),

            html.Label("Select a customer characteristic:"),

            dbc.Select(
                id="outlier-selected-feature",
                options=customer_options,
                value="Monetary"
            ),

            dcc.Graph(id="outlier-profile-graph"),

            html.H5("Outlier Profile Summary"),
            html.Div(id="outlier-profile-table"),

            html.H5("Observation"),
            html.P(id="outlier-profile-observation"),

            html.Small("Flagged customers are potential anomalies. "
                       "They are not necessarily errors or invalid "
                       "observations. The backend retains these "
                       "customers for comparison.")
        ])
    ], className="mt-3")

], className="pt-3")


#%% 6.1 PCA Explained Variance Callback

@callback(
    Output("pca-variance-graph", "figure"),
    Output("pca-total-customers", "children"),
    Output("pca-original-features", "children"),
    Output("pca-retained-components", "children"),
    Output("pca-retained-variance", "children"),
    Output("pca-variance-table", "children"),
    Output("pca-variance-observation", "children"),
    Input("pca-variance-view", "value"),
    Input("pca-component-count", "value")
)
def update_pca_variance(view, component_count):

    data = pca_components.copy()

    retained = data.iloc[component_count - 1]

    cumulative = retained["cumulative_pct"]

    # Highlight the selected principal components
    data["Selection"] = "Remaining Components"

    data.loc[
        data.index[:component_count],
        "Selection"
    ] = "Retained Components"

    colors = {
        "Retained Components": "#277c6a",
        "Remaining Components": "#b5d5ca"
    }

    # Combined scree and cumulative variance plot
    if view == "combined":

        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                x=data["component"],
                y=data["explained_pct"],
                name="Explained Variance",
                marker_color=[
                    colors[value]
                    for value in data["Selection"]
                ],
                text=data["explained_pct"],
                texttemplate="%{y:.2f}%",
                textposition="outside"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=data["component"],
                y=data["cumulative_pct"],
                mode="lines+markers",
                name="Cumulative Variance",
                line=dict(
                    color="#d97706",
                    width=3
                ),
                hovertemplate="%{x}<br>"
                              "Cumulative: "
                              "%{y:.2f}%<extra></extra>"
            )
        )

        fig.update_layout(
            title="PCA Scree Plot and Cumulative Variance",
            xaxis_title="Principal Component",
            yaxis_title="Explained Variance (%)"
        )

        fig.update_yaxes(range=[0, 110])

    # Cumulative variance line plot
    elif view == "cumulative_pct":

        fig = px.line(
            data,
            x="component",
            y="cumulative_pct",
            markers=True,
            title="Cumulative Explained Variance",
            labels={
                "component": "Principal Component",
                "cumulative_pct": "Cumulative Variance (%)"
            },
            color_discrete_sequence=["#277c6a"]
        )

        fig.add_hline(
            y=cumulative,
            line_dash="dash",
            line_color="#d97706",
            annotation_text=f"Retained: {cumulative:.2f}%"
        )

        fig.update_yaxes(range=[0, 110])

    # Eigenvalue and explained variance bar plots
    else:

        if view == "eigenvalue":

            label = "Eigenvalue"
            title = "PCA Eigenvalue Scree Plot"
            text_format = "%{y:.2f}"

        else:

            label = "Explained Variance (%)"
            title = "Variance Explained by Each Component"
            text_format = "%{y:.2f}%"

        fig = px.bar(
            data,
            x="component",
            y=view,
            color="Selection",
            text=view,
            title=title,
            labels={
                "component": "Principal Component",
                view: label
            },
            color_discrete_map=colors
        )

        fig.update_traces(
            texttemplate=text_format,
            textposition="outside"
        )

        fig.update_yaxes(
            range=[0, data[view].max() * 1.25]
        )

        if view == "eigenvalue":

            fig.add_hline(
                y=1,
                line_dash="dash",
                line_color="#d97706",
                annotation_text="Eigenvalue = 1"
            )

    fig.update_yaxes(tickformat=".2f")

    # Highlight the selected component
    fig.add_vline(
        x=component_count - 1,
        line_dash="dot",
        line_color="#2563a6"
    )

    # Create the PCA summary table
    table_data = data[
        [
            "component",
            "eigenvalue",
            "explained_pct",
            "cumulative_pct",
            "Selection"
        ]
    ].copy()

    table_data["eigenvalue"] = table_data[
        "eigenvalue"
    ].apply(format_segment_number)

    for column in [
        "explained_pct",
        "cumulative_pct"
    ]:

        table_data[column] = table_data[column].apply(
            lambda x: f"{x:.2f}%"
        )

    table_data.columns = [
        "Component",
        "Eigenvalue",
        "Explained Variance",
        "Cumulative Variance",
        "Selection"
    ]

    table = dbc.Table.from_dataframe(
        table_data,
        striped=True,
        bordered=True,
        hover=True,
        index=False,
        responsive=True
    )

    first_two = data.iloc[1]["cumulative_pct"]

    observation = (
        f"The selected {component_count} principal "
        f"component(s) retain {cumulative:.2f}% "
        f"of the original variance. "
        f"The first two components retain "
        f"{first_two:.2f}% of the variance, "
        f"allowing customer behavior to be "
        f"visualized in two dimensions. "
        f"Some information is lost when fewer "
        f"than all seven components are retained."
    )

    return (
        format_segment_graph(fig, 500),
        f"{len(pca_scores):,}",
        str(len(pca_components)),
        str(component_count),
        f"{cumulative:.2f}%",
        table,
        observation
    )


#%% 6.2 PCA Variable Contributions Callback

@callback(
    Output("pca-variable-graph", "figure"),
    Output("pca-variable-table", "children"),
    Output("pca-variable-observation", "children"),
    Input("pca-variable-view", "value"),
    Input("pca-variable-components", "value")
)
def update_pca_variables(view, selected_components):

    data = pca_variables.copy()

    data["Feature"] = data["variable"].map(
        customer_labels
    )

    fig = go.Figure()

    statistic_labels = {
        "contrib": "Contribution (%)",
        "held": "Variance Retained (%)",
        "loading": "PCA Loading",
        "eigvec": "Eigenvector Weight",
        "combined": "Combined Variance Retained (%)"
    }

    label = statistic_labels[view]

    # Combined variance retained by PC1 and PC2
    if view == "combined":

        fig.add_trace(
            go.Bar(
                x=data["Feature"],
                y=data["held_cumulative_k2"],
                name="PC1 and PC2 Combined",
                marker_color="#277c6a",
                text=data["held_cumulative_k2"],
                texttemplate="%{y:.2f}%",
                textposition="outside"
            )
        )

        highest = data.loc[
            data["held_cumulative_k2"].idxmax()
        ]

        observation = (
            f"PC1 and PC2 together retain "
            f"{highest['held_cumulative_k2']:.2f}% "
            f"of the variance in "
            f"{highest['Feature']}, the largest "
            f"percentage among the displayed features."
        )

    # Handle an empty component selection
    elif not selected_components:

        fig.add_annotation(
            text="Select at least one principal component.",
            showarrow=False
        )

        observation = (
            "Select PC1, PC2, or both components "
            "to compare the PCA statistics."
        )

    else:

        colors = {
            "PC1": "#277c6a",
            "PC2": "#8ab9ac"
        }

        observation = ""

        # Add a bar for each selected component
        for component in selected_components:

            column = view + "_" + component

            fig.add_trace(
                go.Bar(
                    x=data["Feature"],
                    y=data[column],
                    name=component,
                    marker_color=colors[component],
                    text=data[column],
                    texttemplate="%{y:.2f}",
                    textposition="outside",
                    cliponaxis=False
                )
            )

            highest = data.loc[
                data[column].abs().idxmax()
            ]

            observation += (
                f"For {component}, "
                f"{highest['Feature']} has the "
                f"largest absolute displayed "
                f"{label.lower()} "
                f"({highest[column]:.2f}). "
            )

    fig.update_layout(
        title=f"PCA Variable Comparison: {label}",
        xaxis_title="Customer Feature",
        yaxis_title=label,
        barmode="group"
    )

    fig.update_xaxes(
        tickangle=-25,
        automargin=True
    )

    fig.update_yaxes(tickformat=".2f")

    if view in ["loading", "eigvec"]:

        fig.add_hline(
            y=0,
            line_color="gray"
        )

    # Prepare the PCA variable summary table
    table_data = data[
        [
            "Feature",
            "eigvec_PC1",
            "eigvec_PC2",
            "loading_PC1",
            "loading_PC2",
            "contrib_PC1",
            "contrib_PC2",
            "held_PC1",
            "held_PC2",
            "held_cumulative_k2"
        ]
    ].copy()

    for column in table_data.columns[1:]:

        table_data[column] = table_data[column].apply(
            format_segment_number
        )

    table_data.columns = [
        "Feature",
        "PC1 Weight",
        "PC2 Weight",
        "PC1 Loading",
        "PC2 Loading",
        "PC1 Contribution (%)",
        "PC2 Contribution (%)",
        "PC1 Retained (%)",
        "PC2 Retained (%)",
        "Combined Retained (%)"
    ]

    table = dbc.Table.from_dataframe(
        table_data,
        striped=True,
        bordered=True,
        hover=True,
        index=False,
        responsive=True
    )

    observation += (
        " Spending and pricing features contribute "
        "strongly to PC1, while delivery and delay "
        "features contribute strongly to PC2."
    )

    return format_segment_graph(fig, 500), table, observation


#%% 6.3 K-Means Cluster Selection Callback

@callback(
    Output("cluster-selection-graph", "figure"),
    Output("cluster-k-value", "children"),
    Output("cluster-wss", "children"),
    Output("cluster-silhouette", "children"),
    Output("cluster-wss-drop", "children"),
    Output("cluster-selection-table", "children"),
    Output("cluster-selection-observation", "children"),
    Input("cluster-selection-view", "value"),
    Input("cluster-selected-k", "value")
)
def update_cluster_selection(view, selected_k):

    data = clusters.copy()

    selected = data[
        data["k"] == selected_k
    ].iloc[0]

    labels = {
        "wss": "Within-Cluster Sum of Squares",
        "silhouette": "Silhouette Score",
        "wss_drop_pct": "WSS Reduction (%)"
    }

    label = labels[view]

    # Remove unavailable statistics
    plot_data = data.dropna(subset=[view])

    fig = px.line(
        plot_data,
        x="k",
        y=view,
        markers=True,
        title=f"K-Means Evaluation: {label}",
        labels={
            "k": "Number of Clusters (k)",
            view: label
        },
        color_discrete_sequence=["#277c6a"]
    )

    # Highlight the selected k if its value exists
    if pd.notna(selected[view]):

        fig.add_trace(
            go.Scatter(
                x=[selected_k],
                y=[selected[view]],
                mode="markers",
                name="Selected k",
                marker=dict(
                    color="#d97706",
                    size=12
                )
            )
        )

    # Mark the backend's selected number of clusters
    fig.add_vline(
        x=selected_cluster_count,
        line_dash="dash",
        line_color="#2563a6",
        annotation_text="Backend selection: k = 4"
    )

    fig.update_xaxes(dtick=1)
    fig.update_yaxes(tickformat=",.2f")

    # Create the clustering evaluation table
    table_data = data[
        ["k", "wss", "silhouette", "wss_drop_pct"]
    ].copy()

    table_data["wss"] = table_data[
        "wss"
    ].apply(format_segment_number)

    table_data["silhouette"] = table_data[
        "silhouette"
    ].apply(format_segment_number)

    table_data["wss_drop_pct"] = table_data[
        "wss_drop_pct"
    ].apply(
        lambda x: f"{x:.2f}%" if pd.notna(x) else "N/A"
    )

    table_data.columns = [
        "k",
        "Within-Cluster Sum of Squares",
        "Silhouette Score",
        "WSS Reduction"
    ]

    table = dbc.Table.from_dataframe(
        table_data,
        striped=True,
        bordered=True,
        hover=True,
        index=False,
        responsive=True
    )

    # Find the highest reported silhouette score
    best = data.loc[
        data["silhouette"].idxmax()
    ]

    final = data[
        data["k"] == selected_cluster_count
    ].iloc[0]

    observation = (
        f"The backend selected k = 4, which has "
        f"a silhouette score of "
        f"{final['silhouette']:.2f}. "
        f"The highest reported silhouette score is "
        f"{best['silhouette']:.2f} at "
        f"k = {int(best['k'])}. "
        f"Although k = 2 has a higher silhouette "
        f"score, four clusters provide a more "
        f"detailed customer segmentation."
    )

    if selected_k == 1:

        observation += (
            " The silhouette score and percentage "
            "reduction in WSS are unavailable for "
            "k = 1."
        )

    else:

        observation += (
            f" At the selected k = {selected_k}, "
            f"the silhouette score is "
            f"{selected['silhouette']:.2f}, and "
            f"WSS decreased by "
            f"{selected['wss_drop_pct']:.2f}% "
            f"relative to the preceding k."
        )

    if pd.notna(selected["wss_drop_pct"]):

        drop_text = f"{selected['wss_drop_pct']:.2f}%"

    else:

        drop_text = "N/A"

    return (
        format_segment_graph(fig),
        str(selected_k),
        f"{selected['wss']:,.2f}",
        format_segment_number(selected["silhouette"]),
        drop_text,
        table,
        observation
    )


#%% 6.4 Customer Segmentation Callback

@callback(
    Output("segment-scatter-graph", "figure"),
    Output("segment-sample-description", "children"),
    Output("segment-scatter-observation", "children"),
    Input("segment-chart-type", "value"),
    Input("segment-color-feature", "value"),
    Input("segment-third-axis", "value"),
    Input("segment-selected-clusters", "value"),
    Input("segment-sample-size", "value"),
    Input("segment-centers", "value")
)
def update_segment_scatter(chart_type, color_feature,
                           third_axis, selected_clusters,
                           sample_size, reference_lines):

    # Filter the selected customer clusters
    data = segment_data[
        segment_data["cluster"].isin(selected_clusters)
    ].copy()

    # Handle an empty selection
    if data.empty:

        fig = go.Figure()

        fig.add_annotation(
            text="Select at least one customer cluster.",
            showarrow=False
        )

        return (
            format_segment_graph(fig),
            "No customers selected.",
            "Choose a cluster to display its customers."
        )

    # Use a reproducible sample for scatter plots
    sample = data.sample(
        min(len(data), sample_size),
        random_state=42
    )

    labels = {
        "PC1": "Principal Component 1",
        "PC2": "Principal Component 2"
    }

    labels.update(customer_labels)

    # Select the coloring variable
    if color_feature == "cluster":

        color_column = "Cluster"

    else:

        color_column = color_feature

    # 2D scatter
    if chart_type == "scatter":

        fig = px.scatter(
            sample,
            x="PC1",
            y="PC2",
            color=color_column,
            title="Customer PCA Scatter Plot",
            labels=labels,
            color_discrete_map=cluster_colors,
            color_continuous_scale="Teal",
            category_orders={
                "Cluster": cluster_names
            },
            opacity=0.75
        )

        fig.update_traces(
            marker=dict(size=5)
        )

        description = (
            f"Displaying {len(sample):,} sampled "
            f"customers from {len(data):,} selected customers."
        )

    # 3D scatter
    elif chart_type == "3d":

        fig = px.scatter_3d(
            sample,
            x="PC1",
            y="PC2",
            z=third_axis,
            color=color_column,
            title="3D Customer Segmentation",
            labels=labels,
            color_discrete_map=cluster_colors,
            color_continuous_scale="Teal",
            category_orders={
                "Cluster": cluster_names
            },
            opacity=0.65
        )

        fig.update_traces(
            marker=dict(size=3)
        )

        fig.update_scenes(
            xaxis_tickformat=".2f",
            yaxis_tickformat=".2f",
            zaxis_tickformat=",.2f",
            xaxis_showgrid=True,
            yaxis_showgrid=True,
            zaxis_showgrid=True
        )

        description = (
            f"Displaying {len(sample):,} sampled "
            f"customers from {len(data):,} selected customers. "
            f"The third axis is "
            f"{customer_labels[third_axis]}."
        )

    # Contour plot
    else:

        fig = go.Figure(
            go.Histogram2dContour(
                x=data["PC1"],
                y=data["PC2"],
                nbinsx=50,
                nbinsy=50,
                colorscale="Teal",
                colorbar=dict(
                    title=dict(
                        text="Customers",
                        side="right"
                    ),
                    thickness=18,
                    len=0.85,
                    x=1.02,
                    y=0.45,
                    tickformat=",d"
                ),
                hovertemplate="PC1: %{x:.2f}<br>"
                              "PC2: %{y:.2f}<br>"
                              "Count: %{z:,}<extra></extra>"
            )
        )

        fig.update_layout(
            title="Customer Concentration in PCA Space",
            xaxis_title="Principal Component 1",
            yaxis_title="Principal Component 2"
        )

        description = (
            f"The contour uses all {len(data):,} "
            f"customers in the selected clusters."
        )

    # Display cluster centers on the 2D plots
    if chart_type != "3d" and "centers" in reference_lines:

        centers = cluster_profiles[
            cluster_profiles["cluster"].isin(selected_clusters)
        ]

        fig.add_trace(
            go.Scatter(
                x=centers["PC1"],
                y=centers["PC2"],
                mode="markers+text",
                name="Cluster Centers",
                text=[
                    f"C{cluster}"
                    for cluster in centers["cluster"]
                ],
                textposition="top center",
                marker=dict(
                    color="black",
                    symbol="x",
                    size=12
                ),
                hovertemplate="%{text}<br>"
                              "PC1: %{x:.2f}<br>"
                              "PC2: %{y:.2f}<extra></extra>"
            )
        )

    # Format the axes
    fig.update_xaxes(tickformat=".2f")
    fig.update_yaxes(tickformat=".2f")

    # Format the numerical color scale
    fig.update_coloraxes(
        colorbar=dict(
            tickformat=",.2f",
            thickness=18,
            len=0.85,
            x=1.02,
            y=0.45,
            title=dict(
                side="right"
            )
        )
    )

    # Describe the selected customers
    observation = (
        f"The selected {len(selected_clusters)} "
        f"cluster(s) contain {len(data):,} customers. "
        f"PC1 and PC2 retain 62.89% of the original "
        f"PCA feature variance."
    )

    if chart_type == "scatter":

        observation += (
            " The scatter plot helps visualize "
            "similarities and separation between "
            "customer segments."
        )

    elif chart_type == "3d":

        observation += (
            f" Adding {customer_labels[third_axis]} "
            f"provides another view of differences "
            f"between customers."
        )

    else:

        observation += (
            " Higher contour levels indicate "
            "regions containing more customers."
        )

    # Apply the standard graph formatting
    fig = format_segment_graph(fig, 650)

    # Format the legend and graph spacing
    fig.update_layout(
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=15),
            itemsizing="constant"
        ),
        margin=dict(
            l=60,
            r=140,
            t=100,
            b=65
        )
    )

    # Additional formatting for the 3D scatter plot
    if chart_type == "3d":

        fig.update_layout(
            height=850,
            margin=dict(
                l=40,
                r=100,
                t=100,
                b=40
            ),
            scene=dict(
                aspectmode="cube",
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.2)
                ),
                xaxis=dict(
                    title_font=dict(size=15),
                    tickfont=dict(size=12)
                ),
                yaxis=dict(
                    title_font=dict(size=15),
                    tickfont=dict(size=12)
                ),
                zaxis=dict(
                    title_font=dict(size=15),
                    tickfont=dict(size=12)
                )
            )
        )

    return fig, description, observation

#%% 6.5 Cluster Profile Comparison Callback

@callback(
    Output("profile-comparison-graph", "figure"),
    Output("profile-customer-count", "children"),
    Output("profile-cluster-count", "children"),
    Output("profile-largest-cluster", "children"),
    Output("profile-highest-spending", "children"),
    Output("profile-comparison-observation", "children"),
    Input("profile-selected-feature", "value")
)
def update_cluster_profiles(feature):

    data = cluster_profiles.copy()

    data["Cluster"] = (
        "Cluster " + data["cluster"].astype(str)
    )

    label = profile_labels[feature]

    fig = px.bar(
        data,
        x="Cluster",
        y=feature,
        color="Cluster",
        text=feature,
        title=f"Customer Cluster Comparison: {label}",
        labels={
            "Cluster": "Customer Segment",
            feature: label
        },
        color_discrete_map=cluster_colors,
        category_orders={
            "Cluster": cluster_names
        }
    )

    if feature == "n":

        text_format = "%{y:,}"
        tick_format = ",d"

    elif feature in ["pct", "pct_negative"]:

        text_format = "%{y:.2f}%"
        tick_format = ".2f"

    else:

        text_format = "%{y:,.2f}"
        tick_format = ",.2f"

    fig.update_traces(
        texttemplate=text_format,
        textposition="outside",
        cliponaxis=False
    )

    fig.update_yaxes(
        tickformat=tick_format,
        range=[
            min(0, data[feature].min() * 1.25),
            max(0, data[feature].max() * 1.25)
        ]
    )

    fig.update_layout(showlegend=False)

    # Retrieve the overall cluster KPIs
    largest = data.loc[data["n"].idxmax()]

    spending = data.loc[
        data["Monetary"].idxmax()
    ]

    highest = data.loc[data[feature].idxmax()]

    lowest = data.loc[data[feature].idxmin()]

    observation = (
        f"Cluster {int(highest['cluster'])} has "
        f"the highest {label.lower()} at "
        f"{highest[feature]:,.2f}, while "
        f"Cluster {int(lowest['cluster'])} has "
        f"the lowest value at "
        f"{lowest[feature]:,.2f}."
    )

    if feature == "AvgDelayDays":

        observation += (
            " Negative delay values indicate delivery "
            "before the estimated delivery date, "
            "while positive values indicate late delivery."
        )

    elif feature == "silhouette_mean":

        observation += (
            " Higher silhouette scores indicate "
            "better separation and cohesion."
        )

    elif feature == "pct_negative":

        observation += (
            " Negative silhouette scores may indicate "
            "customers that fit another cluster better."
        )

    return (
        format_segment_graph(fig),
        f"{data['n'].sum():,}",
        str(len(data)),
        f"Cluster {int(largest['cluster'])}",
        f"Cluster {int(spending['cluster'])}",
        observation
    )


#%% 6.5 Cluster Profile Heatmap Callback

@callback(
    Output("profile-heatmap", "figure"),
    Output("profile-heatmap-observation", "children"),
    Input("profile-heatmap-features", "value")
)
def update_profile_heatmap(selected_features):

    # Handle an empty feature selection
    if not selected_features:

        fig = go.Figure()

        fig.add_annotation(
            text="Select at least one customer feature.",
            showarrow=False
        )

        return (
            format_segment_graph(fig),
            "Select features to compare their cluster profiles."
        )

    data = cluster_profiles.copy()

    data["Cluster"] = (
        "Cluster " + data["cluster"].astype(str)
    )

    # Create a matrix of the selected cluster means
    matrix = data.set_index("Cluster")[
        selected_features
    ]

    # Standardize each characteristic across clusters
    standardized = pd.DataFrame(
        index=matrix.index
    )

    for column in selected_features:

        mean = matrix[column].mean()
        std = matrix[column].std(ddof=0)

        if std > 0:

            standardized[column] = (
                matrix[column] - mean
            ) / std

        else:

            standardized[column] = 0.0

    # Replace column names with readable labels
    standardized = standardized.rename(
        columns=customer_labels
    )

    fig = px.imshow(
        standardized,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        color_continuous_midpoint=0,
        title="Standardized Customer Cluster Profiles",
        labels={
            "x": "Customer Feature",
            "y": "Customer Cluster",
            "color": "Standardized Mean"
        }
    )

    fig.update_xaxes(
        tickangle=-30,
        automargin=True
    )

    fig.update_coloraxes(
        colorbar_tickformat=".2f"
    )

    # Identify the strongest positive standardized value
    values = standardized.stack()

    largest = values.idxmax()

    observation = (
        f"{largest[0]} has the highest standardized "
        f"value for {largest[1]} "
        f"({values.max():.2f}) among the selected "
        f"features. Red cells represent relatively "
        f"high cluster means, while blue cells "
        f"represent relatively low cluster means."
    )

    return format_segment_graph(fig, 450), observation


#%% 6.5 Cluster Profile Summary Table Callback

@callback(
    Output("profile-summary-table", "children"),
    Output("profile-table-observation", "children"),
    Input("profile-table-view", "value")
)
def update_profile_table(view):

    data = cluster_profiles.copy()

    data["Cluster"] = (
        "Cluster " + data["cluster"].astype(str)
    )

    # Select the requested profile statistics
    if view == "purchase":

        selected_columns = [
            "n",
            "pct",
            "Monetary",
            "AvgPrice",
            "AvgInstallments",
            "Frequency",
            "Recency"
        ]

        observation = (
            "Cluster 0 has the highest average total "
            "spending, while Cluster 1 has the lowest. "
            "This indicates substantial differences "
            "in purchasing behavior across segments."
        )

    elif view == "delivery":

        selected_columns = [
            "n",
            "AvgFreight",
            "AvgWeight",
            "AvgDeliveryDays",
            "AvgDelayDays"
        ]

        observation = (
            "Cluster 3 has the longest average "
            "delivery time and a positive average "
            "delay. The other clusters have negative "
            "average delays, indicating delivery "
            "before the estimated date on average."
        )

    elif view == "quality":

        selected_columns = [
            "n",
            "pct",
            "PC1",
            "PC2",
            "silhouette_mean",
            "pct_negative"
        ]

        observation = (
            "Cluster 1 has the highest mean "
            "silhouette score. Cluster 3 has "
            "the lowest mean silhouette score, "
            "suggesting weaker separation "
            "or cohesion for that segment."
        )

    else:

        selected_columns = [
            "n",
            "pct",
            "PC1",
            "PC2",
            "Monetary",
            "AvgPrice",
            "AvgFreight",
            "AvgWeight",
            "AvgInstallments",
            "AvgDeliveryDays",
            "AvgDelayDays",
            "Recency",
            "Frequency",
            "silhouette_mean",
            "pct_negative"
        ]

        observation = (
            "The four clusters represent different "
            "customer purchasing and delivery profiles. "
            "Cluster 0 represents higher-spending "
            "customers, Cluster 1 lower-spending "
            "customers, Cluster 2 the largest segment, "
            "and Cluster 3 customers with longer "
            "delivery times on average."
        )

    table_data = data[
        ["Cluster"] + selected_columns
    ].copy()

    # Format the summary table
    for column in selected_columns:

        if column == "n":

            table_data[column] = table_data[column].apply(
                lambda x: f"{x:,}"
            )

        elif column in ["pct", "pct_negative"]:

            table_data[column] = table_data[column].apply(
                lambda x: f"{x:.2f}%"
            )

        else:

            table_data[column] = table_data[column].apply(
                format_segment_number
            )

    table_data = table_data.rename(
        columns=profile_labels
    )

    table = dbc.Table.from_dataframe(
        table_data,
        striped=True,
        bordered=True,
        hover=True,
        index=False,
        responsive=True
    )

    return table, observation


#%% 6.6 Categorical Cluster Comparisons Callback

@callback(
    Output("segment-category-graph", "figure"),
    Output("segment-category-table", "children"),
    Output("segment-category-observation", "children"),
    Input("segment-category", "value"),
    Input("segment-category-measure", "value"),
    Input("segment-category-chart", "value"),
    Input("segment-category-limit", "value")
)
def update_segment_categories(feature, measure,
                              chart_type, category_limit):

    data = cluster_crosstab[
        cluster_crosstab["variable"] == feature
    ].copy()

    # Find the most common categories across clusters
    totals = data.groupby("level")["n"].sum()

    totals = totals.sort_values(
        ascending=False
    )

    top_categories = totals.head(
        category_limit
    ).index.tolist()

    # Combine remaining categories into Other
    data["Category"] = data["level"]

    data.loc[
        ~data["level"].isin(top_categories),
        "Category"
    ] = "Other"

    # Combine the category counts and percentages
    plot_data = data.groupby(
        ["cluster", "Category"]
    )[
        ["n", "pct_of_cluster"]
    ].sum().reset_index()

    plot_data["Cluster"] = (
        "Cluster " + plot_data["cluster"].astype(str)
    )

    if measure == "n":

        label = "Number of Order Lines"
        tick_format = ",d"
        hover_format = "%{y:,}"

    else:

        label = "Percentage of Cluster Order Lines (%)"
        tick_format = ".2f"
        hover_format = "%{y:.2f}%"

    fig = px.bar(
        plot_data,
        x="Cluster",
        y=measure,
        color="Category",
        barmode=chart_type,
        title=f"{category_labels[feature]} by Customer Cluster",
        labels={
            "Cluster": "Customer Segment",
            measure: label,
            "Category": category_labels[feature]
        },
        category_orders={
            "Cluster": cluster_names,
            "Category": top_categories + ["Other"]
        },
        color_discrete_sequence=px.colors.qualitative.Safe
    )

    fig.update_traces(
        hovertemplate="%{x}<br>" +
                      hover_format +
                      "<extra>%{fullData.name}</extra>"
    )

    fig.update_yaxes(
        tickformat=tick_format
    )

    if measure == "pct_of_cluster" and chart_type == "stack":

        fig.update_yaxes(range=[0, 105])

    # Find the dominant original category in each cluster
    dominant = data.sort_values(
        "n",
        ascending=False
    ).groupby("cluster").first().reset_index()

    table_data = dominant[
        ["cluster", "level", "n", "pct_of_cluster"]
    ].copy()

    table_data["cluster"] = (
        "Cluster " + table_data["cluster"].astype(str)
    )

    table_data["n"] = table_data["n"].apply(
        lambda x: f"{x:,}"
    )

    table_data["pct_of_cluster"] = table_data[
        "pct_of_cluster"
    ].apply(lambda x: f"{x:.2f}%")

    table_data.columns = [
        "Cluster",
        "Dominant Category",
        "Order Lines",
        "Percentage"
    ]

    table = dbc.Table.from_dataframe(
        table_data,
        striped=True,
        bordered=True,
        hover=True,
        index=False,
        responsive=True
    )

    largest = dominant.loc[
        dominant["pct_of_cluster"].idxmax()
    ]

    observation = (
        f"The most concentrated dominant "
        f"{category_labels[feature].lower()} "
        f"is {largest['level']} in "
        f"Cluster {int(largest['cluster'])}, "
        f"representing "
        f"{largest['pct_of_cluster']:.2f}% "
        f"of that cluster's order lines. "
        f"The graph compares the leading categories "
        f"across customer segments."
    )

    if len(totals) > category_limit:

        observation += (
            " Less common categories are "
            "combined into Other."
        )

    return format_segment_graph(fig, 500), table, observation


#%% 6.7 Anomaly Detection Callback

@callback(
    Output("anomaly-graph", "figure"),
    Output("anomaly-customer-count", "children"),
    Output("anomaly-outlier-count", "children"),
    Output("anomaly-outlier-percent", "children"),
    Output("anomaly-average-distance", "children"),
    Output("anomaly-observation", "children"),
    Input("anomaly-selected-cluster", "value"),
    Input("anomaly-chart-type", "value"),
    Input("anomaly-axis-scale", "value")
)
def update_anomaly_graph(selected_cluster, chart_type, scale):

    data = anomaly_data.copy()

    # Filter the selected cluster
    if selected_cluster != "all":

        data = data[
            data["cluster"] == int(selected_cluster)
        ]

        cluster_label = f"Cluster {selected_cluster}"

    else:

        cluster_label = "All Clusters"

    # Separate flagged customers
    flagged = data[
        data["is_outlier"] == True
    ]

    regular = data[
        data["is_outlier"] == False
    ]

    total = len(data)

    outlier_count = len(flagged)

    outlier_pct = outlier_count / total * 100

    average_distance = data["distance"].mean()

    anomaly_colors = {
        "Other Customers": "#8ab9ac",
        "Flagged Outliers": "#b34c42"
    }

    # Centroid distance histogram
    if chart_type == "hist":

        fig = px.histogram(
            data,
            x="distance",
            color="Status",
            nbins=70,
            barmode="overlay",
            opacity=0.75,
            title=f"Centroid Distances: {cluster_label}",
            labels={
                "distance": "Distance from Cluster Center",
                "Status": "Customer Status"
            },
            color_discrete_map=anomaly_colors,
            log_y=(scale == "log")
        )

        fig.update_layout(
            yaxis_title="Number of Customers"
        )

    # PCA scatter with flagged customers
    else:

        sample = regular.sample(
            min(len(regular), 5000),
            random_state=42
        )

        plot_data = pd.concat(
            [sample, flagged],
            ignore_index=True
        )

        fig = px.scatter(
            plot_data,
            x="PC1",
            y="PC2",
            color="Status",
            title=f"Flagged Customers in PCA Space: {cluster_label}",
            labels={
                "PC1": "Principal Component 1",
                "PC2": "Principal Component 2",
                "Status": "Customer Status"
            },
            color_discrete_map=anomaly_colors,
            opacity=0.65
        )

        fig.update_traces(
            marker=dict(size=5)
        )

    fig.update_xaxes(tickformat=".2f")

    if chart_type == "scatter":
        fig.update_yaxes(tickformat=".2f")

    else:
        fig.update_yaxes(tickformat=",d")

    observation = (
        f"{cluster_label} contains "
        f"{total:,} customers, of whom "
        f"{outlier_count:,} ({outlier_pct:.2f}%) "
        f"were flagged as potential outliers. "
        f"The average centroid distance is "
        f"{average_distance:.2f}."
    )

    if not flagged.empty and not regular.empty:

        flagged_mean = flagged["distance"].mean()
        regular_mean = regular["distance"].mean()

        observation += (
            f" Flagged customers have an average "
            f"distance of {flagged_mean:.2f}, "
            f"compared with {regular_mean:.2f} "
            f"for other customers."
        )

    observation += (
        " Flagged observations may represent unusual "
        "purchasing or delivery behavior rather "
        "than incorrect data."
    )

    return (
        format_segment_graph(fig, 500),
        f"{total:,}",
        f"{outlier_count:,}",
        f"{outlier_pct:.2f}%",
        f"{average_distance:.2f}",
        observation
    )


#%% 6.7 Outlier Profile Comparison Callback

@callback(
    Output("outlier-profile-graph", "figure"),
    Output("outlier-profile-table", "children"),
    Output("outlier-profile-observation", "children"),
    Input("outlier-selected-feature", "value")
)
def update_outlier_profile(feature):

    data = outlier_profile.copy()

    selected = data[
        data["variable"] == feature
    ].iloc[0]

    label = customer_labels[feature]

    # Create the selected feature comparison
    plot_data = pd.DataFrame({
        "Customer Status": [
            "Flagged Outliers",
            "Other Customers"
        ],
        "Average": [
            selected["outliers"],
            selected["everyone else"]
        ]
    })

    fig = px.bar(
        plot_data,
        x="Customer Status",
        y="Average",
        text="Average",
        color="Customer Status",
        title=f"Outlier Comparison: {label}",
        labels={
            "Average": label
        },
        color_discrete_map={
            "Flagged Outliers": "#b34c42",
            "Other Customers": "#8ab9ac"
        }
    )

    fig.update_traces(
        texttemplate="%{y:,.2f}",
        textposition="outside",
        cliponaxis=False
    )

    fig.update_yaxes(
        tickformat=",.2f",
        range=[
            min(0, plot_data["Average"].min() * 1.25),
            max(0, plot_data["Average"].max() * 1.25)
        ]
    )

    fig.update_layout(showlegend=False)

    # Create the complete outlier profile table
    table_data = data[
        [
            "variable",
            "outliers",
            "everyone else",
            "times"
        ]
    ].copy()

    # Avoid displaying misleading ratios for negative means
    for index, row in table_data.iterrows():

        if row["everyone else"] <= 0 or row["outliers"] < 0:

            table_data.loc[index, "times"] = float("nan")

    table_data["variable"] = table_data[
        "variable"
    ].map(customer_labels)

    for column in [
        "outliers",
        "everyone else",
        "times"
    ]:

        table_data[column] = table_data[column].apply(
            format_segment_number
        )

    table_data.columns = [
        "Feature",
        "Flagged Outliers",
        "Other Customers",
        "Ratio"
    ]

    table = dbc.Table.from_dataframe(
        table_data,
        striped=True,
        bordered=True,
        hover=True,
        index=False,
        responsive=True
    )

    observation = (
        f"Flagged customers have an average "
        f"{label.lower()} of "
        f"{selected['outliers']:,.2f}, compared with "
        f"{selected['everyone else']:,.2f} "
        f"for other customers."
    )

    if selected["everyone else"] > 0 and selected["outliers"] >= 0:

        observation += (
            f" The flagged customer average is "
            f"{selected['times']:.2f} times "
            f"the average for other customers."
        )

    elif feature == "AvgDelayDays":

        observation += (
            " Flagged customers are delivered late "
            "on average, while other customers "
            "are delivered early on average. "
            "A ratio is not meaningful when comparing "
            "these opposite-signed averages."
        )

    return format_segment_graph(fig), table, observation