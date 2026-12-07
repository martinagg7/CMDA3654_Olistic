#%% Imports
from dash import html, dcc, Input, Output, callback
import dash_bootstrap_components as dbc
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import gaussian_kde
from plotly.subplots import make_subplots

from data_loader import orders, categorical_levels
from data_loader import numeric_summary, similarity, state_distances


#%% Explore Setup

# Numerical features and labels
numeric_labels = {
    "price": "Product Price (BRL)",
    "freight_value": "Freight Value (BRL)",
    "payment_value": "Payment Value (BRL)",
    "payment_installments": "Payment Installments",
    "product_weight_g": "Product Weight (g)",
    "product_length_cm": "Product Length (cm)",
    "product_height_cm": "Product Height (cm)",
    "product_width_cm": "Product Width (cm)",
    "product_description_lenght": "Product Description Length"
}

# Categorical features and labels
category_labels = {
    "product_category_name": "Product Category",
    "customer_state": "Customer State",
    "payment_type": "Payment Type"
}

# Numerical dropdown options
numeric_options = []

for column in numeric_labels:
    numeric_options.append({
        "label": numeric_labels[column],
        "value": column
    })

# Categorical dropdown options
category_options = []

for column in category_labels:
    category_options.append({
        "label": category_labels[column],
        "value": column
    })

# Distance metric dropdown options
distance_options = []

for metric in state_distances["metric"].unique():
    distance_options.append({
        "label": metric.title(),
        "value": metric
    })

# Group numerical features with comparable units
summary_groups = {
    "money": ["price", "freight_value", "payment_value"],
    "dimensions": ["product_length_cm",
                   "product_height_cm",
                   "product_width_cm"],
    "weight": ["product_weight_g"],
    "installments": ["payment_installments"],
    "description": ["product_description_lenght"]
}

summary_units = {
    "money": "BRL",
    "dimensions": "cm",
    "weight": "g",
    "installments": "Installments",
    "description": "Characters"
}


#%% Graph Formatting

def format_explore_graph(fig, height=450):

    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=40, r=40, t=65, b=65)
    )

    return fig


#%% Explore Layout

explore_layout = html.Div([
    html.H2("Explore the Data"),

    html.P("Investigate categorical and numerical features, distributions, "
           "summary statistics, and relationships in the cleaned Olist data."),

    html.P("Unless otherwise stated, each observation represents "
           "an order line rather than a unique order."),

    # 2.1 Categorical Feature Exploration
    dbc.Card([
        dbc.CardHeader(
            html.H5("2.1 Categorical Feature Exploration",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    html.Label("Select a categorical feature:"),

                    dbc.Select(
                        id="explore-category",
                        options=category_options,
                        value="product_category_name"
                    )
                ], xs=12, md=5),

                dbc.Col([
                    html.Label("Select a visualization:"),

                    dbc.RadioItems(
                        id="category-chart-type",
                        options=[
                            {"label": "Percentage bar", "value": "bar"},
                            {"label": "Count plot", "value": "count"},
                            {"label": "Pie chart", "value": "pie"},
                            {"label": "Grouped bar", "value": "group"},
                            {"label": "Stacked bar", "value": "stack"}
                        ],
                        value="bar",
                        inline=True
                    )
                ], xs=12, md=7)

            ], className="g-3"),

            dbc.Spinner(
                dcc.Graph(id="explore-category-graph")
            ),

            html.H5("Observation"),
            html.P(id="category-observation")
        ])
    ], className="mt-3"),

    # 2.2 Numerical Feature Exploration
    dbc.Card([
        dbc.CardHeader(
            html.H5("2.2 Numerical Feature Exploration",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    html.Label("Select a numerical feature:"),

                    dbc.Select(
                        id="explore-number",
                        options=numeric_options,
                        value="price"
                    )
                ], xs=12, md=5),

                dbc.Col([
                    html.Label("Select a visualization:"),

                    dbc.RadioItems(
                        id="numeric-chart-type",
                        options=[
                            {"label": "Histogram + KDE", "value": "hist"},
                            {"label": "Density", "value": "density"},
                            {"label": "Boxplot", "value": "box"},
                            {"label": "Violin plot", "value": "violin"}
                        ],
                        value="hist",
                        inline=True
                    )
                ], xs=12, md=7)

            ], className="g-3"),

            # Interactive range slider
            html.Label(
                "Filter observations by percentile of the selected feature:",
                className="mt-3"
            ),

            dcc.RangeSlider(
                id="numeric-range",
                min=0,
                max=100,
                step=5,
                value=[0, 100],
                marks={i: f"{i}%" for i in range(0, 101, 20)},
                allowCross=False
            ),

            html.P(id="numeric-range-description", className="mt-2"),

            # Mean and median reference lines
            dbc.Checklist(
                id="numeric-mean-median",
                options=[
                    {"label": "Show mean", "value": "mean"},
                    {"label": "Show median", "value": "median"}
                ],
                value=["mean", "median"],
                inline=True
            ),

            # Numerical KPI cards
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="numeric-mean",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Mean")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="numeric-median",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Median")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="numeric-std",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Standard deviation")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            dbc.Badge(
                                id="numeric-outliers",
                                color="secondary",
                                className="fs-5"
                            ),
                            html.P("IQR outliers", className="mt-2")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3)

            ], className="g-3 mt-2"),

            dbc.Spinner(
                dcc.Graph(id="numeric-graph")
            ),

            html.H5("Observation"),
            html.P(id="numeric-observation"),

            html.Small("KDE curves use a reproducible sample of at most "
                       "3,000 rows. Outlier percentages use the 1.5 times "
                       "IQR rule. Outliers are identified, not removed.")
        ])
    ], className="mt-3"),

    # 2.3 Summary Statistics Comparison
    dbc.Card([
        dbc.CardHeader(
            html.H5("2.3 Summary Statistics Comparison",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            html.P("Summary statistics for the full cleaned order-line "
                   "dataset, independent of the slider in Section 2.2."),

            dbc.Row([
                dbc.Col([
                    html.Label("Select comparable features:"),

                    dbc.Select(
                        id="summary-group",
                        options=[
                            {"label": "Monetary values (BRL)",
                             "value": "money"},
                            {"label": "Product dimensions (cm)",
                             "value": "dimensions"},
                            {"label": "Product weight (g)",
                             "value": "weight"},
                            {"label": "Payment installments",
                             "value": "installments"},
                            {"label": "Description length",
                             "value": "description"}
                        ],
                        value="money"
                    )
                ], xs=12, md=6),

                dbc.Col([
                    html.Label("Select statistics:"),

                    dbc.RadioItems(
                        id="summary-measures",
                        options=[
                            {"label": "Mean / Median", "value": "center"},
                            {"label": "Standard deviation", "value": "spread"},
                            {"label": "Quartiles", "value": "quartiles"},
                            {"label": "Minimum / Maximum", "value": "range"}
                        ],
                        value="center",
                        inline=True
                    )
                ], xs=12, md=6)

            ], className="g-3"),

            dcc.Graph(id="summary-comparison-graph"),

            html.H5("Numerical Summary Table"),
            html.Div(id="explore-summary-table"),

            html.H5("Observation"),
            html.P(id="explore-summary-observation"),

            html.Small("Payment value represents the whole-order payment "
                       "and may repeat across multiple order lines.")
        ])
    ], className="mt-3"),

    # 2.4 Relationships Between Features
    dbc.Card([
        dbc.CardHeader(
            html.H5("2.4 Relationships Between Features",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    html.Label("X feature:"),

                    dbc.Select(
                        id="relationship-x",
                        options=numeric_options,
                        value="price"
                    )
                ], xs=12, md=4),

                dbc.Col([
                    html.Label("Y feature:"),

                    dbc.Select(
                        id="relationship-y",
                        options=numeric_options,
                        value="freight_value"
                    )
                ], xs=12, md=4),

                dbc.Col([
                    html.Label("Select a visualization:"),

                    dbc.Select(
                        id="relationship-chart",
                        options=[
                            {"label": "Scatter plot", "value": "scatter"},
                            {"label": "Joint scatter", "value": "joint"},
                            {"label": "Joint KDE", "value": "kde"},
                            {"label": "Scatter with linear fit", "value": "fit"}
                        ],
                        value="scatter"
                    )
                ], xs=12, md=4)

            ], className="g-3"),

            dbc.Spinner(
                dcc.Graph(id="relationship-graph")
            ),

            html.H5("Observation"),
            html.P(id="relationship-observation"),

            html.Small("Scatter and KDE views use a reproducible sample "
                       "of at most 3,000 order lines. The linear fit and "
                       "Pearson correlation use the full dataset.")
        ])
    ], className="mt-3"),

    # 2.5 Feature Similarity
    dbc.Card([
        dbc.CardHeader(
            html.H5("2.5 Feature Similarity",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            html.Label("Select a similarity measure:"),

            dbc.RadioItems(
                id="similarity-measure",
                options=[
                    {"label": "Pearson correlation", "value": "pearson"},
                    {"label": "Covariance", "value": "covariance"}
                ],
                value="pearson",
                inline=True
            ),

            dcc.Graph(id="similarity-graph"),

            html.H5("Observation"),
            html.P(id="similarity-observation"),

            html.Hr(),

            html.H5("Distances Between State Profiles"),

            html.Label("Select a distance metric:"),

            dbc.Select(
                id="distance-metric",
                options=distance_options,
                value=distance_options[0]["value"]
            ),

            dcc.Graph(id="distance-graph"),

            html.H5("Observation"),
            html.P(id="distance-observation"),

            html.Small("These distances compare numerical state "
                       "profiles rather than geographical locations.")
        ])
    ], className="mt-3"),

    # 2.6 Multivariate Exploration
    dbc.Card([
        dbc.CardHeader(
            html.H5("2.6 Multivariate Exploration",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    html.Label("X feature:"),

                    dbc.Select(
                        id="multi-x",
                        options=numeric_options,
                        value="price"
                    )
                ], xs=12, md=4),

                dbc.Col([
                    html.Label("Y feature:"),

                    dbc.Select(
                        id="multi-y",
                        options=numeric_options,
                        value="freight_value"
                    )
                ], xs=12, md=4),

                dbc.Col([
                    html.Label("Z feature:"),

                    dbc.Select(
                        id="multi-z",
                        options=numeric_options,
                        value="product_weight_g"
                    )
                ], xs=12, md=4)

            ], className="g-3"),

            dbc.RadioItems(
                id="multi-chart",
                options=[
                    {"label": "Pair plot", "value": "pair"},
                    {"label": "3D scatter", "value": "3d"},
                    {"label": "Count contour (X / Y)", "value": "contour"}
                ],
                value="pair",
                inline=True,
                className="mt-3"
            ),

            dbc.Spinner(
                dcc.Graph(id="multi-graph")
            ),

            html.H5("Observation"),
            html.P(id="multi-observation"),

            html.Small("The pair plot and 3D scatter use a reproducible "
                       "sample of 1,000 order lines. The contour plot "
                       "uses the full dataset and the X and Y features.")
        ])
    ], className="mt-3")

], className="pt-3")


#%% 2.1 Categorical Feature Exploration Callback

@callback(
    Output("explore-category-graph", "figure"),
    Output("category-observation", "children"),
    Input("explore-category", "value"),
    Input("category-chart-type", "value")
)
def update_category_graph(selected_feature, chart_type):

    # Filter the selected categorical feature
    data = categorical_levels[
        categorical_levels["variable"] == selected_feature
    ].copy()

    data = data.sort_values("n", ascending=False)

    feature_name = category_labels[selected_feature]

    top = data.iloc[0]
    plot_data = data.head(10).copy()

    observation = (
        f"The most common {feature_name.lower()} is {top['level']}, "
        f"with {top['n']:,} order lines ({top['pct']:.2f}%)."
    )

    # Pie chart
    if chart_type == "pie":

        plot_data = plot_data[["level", "n"]].copy()

        # Combine remaining categories into Other
        if len(data) > 10:

            other = pd.DataFrame({
                "level": ["Other"],
                "n": [data.iloc[10:]["n"].sum()]
            })

            plot_data = pd.concat(
                [plot_data, other],
                ignore_index=True
            )

            observation += (
                " The Other slice combines categories "
                "outside the ten most common categories."
            )

        fig = px.pie(
            plot_data,
            names="level",
            values="n",
            title=f"{feature_name} Proportions",
            color_discrete_sequence=px.colors.qualitative.Safe
        )

        fig.update_traces(
            texttemplate="%{percent:.2%}",
            hovertemplate="%{label}<br>Count: %{value:,}"
                          "<br>Share: %{percent:.2%}<extra></extra>"
        )

    # Grouped and stacked bar charts
    elif chart_type in ["group", "stack"]:

        if selected_feature == "payment_type":
            second = "customer_state"
        else:
            second = "payment_type"

        selected_levels = plot_data["level"].tolist()

        cross_data = orders[
            orders[selected_feature].isin(selected_levels)
        ]

        cross_data = cross_data.groupby(
            [selected_feature, second]
        ).size().reset_index(name="Count")

        fig = px.bar(
            cross_data,
            x=selected_feature,
            y="Count",
            color=second,
            barmode=chart_type,
            title=f"{feature_name} by {category_labels[second]}",
            labels=category_labels,
            category_orders={
                selected_feature: selected_levels
            }
        )

        fig.update_traces(
            hovertemplate="%{x}<br>Count: %{y:,}"
                          "<extra>%{fullData.name}</extra>"
        )

        fig.update_yaxes(
            title="Number of Order Lines",
            tickformat=",d",
            showgrid=True
        )

        largest = cross_data.loc[
            cross_data["Count"].idxmax()
        ]

        observation += (
            f" The largest combination shown is "
            f"{largest[selected_feature]} / {largest[second]} "
            f"with {largest['Count']:,} order lines."
        )

    # Percentage bar chart and count plot
    else:

        if chart_type == "bar":
            measure = "pct"
            axis_label = "Percentage (%)"
            number_format = "%{y:.2f}%"
            tick_format = ".2f"

        else:
            measure = "n"
            axis_label = "Number of Order Lines"
            number_format = "%{y:,}"
            tick_format = ",d"

        fig = px.bar(
            plot_data,
            x="level",
            y=measure,
            text=measure,
            title=f"{feature_name}: {axis_label}",
            labels={
                "level": feature_name,
                measure: axis_label
            },
            color_discrete_sequence=["#277c6a"]
        )

        fig.update_traces(
            texttemplate=number_format,
            textposition="outside",
            hovertemplate="%{x}<br>" + number_format + "<extra></extra>"
        )

        fig.update_yaxes(
            range=[0, plot_data[measure].max() * 1.2],
            showgrid=True,
            tickformat=tick_format
        )

        fig.update_xaxes(
            categoryorder="array",
            categoryarray=plot_data["level"].tolist()
        )

    # Format bar chart labels
    if chart_type != "pie":

        fig.update_xaxes(
            tickangle=-30,
            automargin=True
        )

        observation += (
            " The chart displays up to ten of the most "
            "common categories."
        )

    return format_explore_graph(fig, 500), observation


#%% 2.2 Numerical Feature Exploration Callback

@callback(
    Output("numeric-graph", "figure"),
    Output("numeric-mean", "children"),
    Output("numeric-median", "children"),
    Output("numeric-std", "children"),
    Output("numeric-outliers", "children"),
    Output("numeric-range-description", "children"),
    Output("numeric-observation", "children"),
    Input("explore-number", "value"),
    Input("numeric-chart-type", "value"),
    Input("numeric-range", "value"),
    Input("numeric-mean-median", "value")
)
def update_numeric_graph(feature, chart_type,
                         percentile_range, reference_lines):

    # Select the numerical feature
    full_data = orders[feature].dropna()

    # Find the selected percentile boundaries
    low = full_data.quantile(percentile_range[0] / 100)
    high = full_data.quantile(percentile_range[1] / 100)

    # Filter the selected feature
    data = full_data[
        (full_data >= low) & (full_data <= high)
    ]

    label = numeric_labels[feature]

    range_text = (
        f"Selected values: {low:,.2f} to {high:,.2f}. "
        f"Showing {len(data):,} of {len(full_data):,} "
        f"non-missing order lines."
    )

    # Handle an empty selection
    if data.empty:

        fig = go.Figure()

        fig.add_annotation(
            text="No observations in this range. Widen the slider.",
            showarrow=False
        )

        return (
            format_explore_graph(fig),
            "N/A",
            "N/A",
            "N/A",
            "N/A",
            range_text,
            "No observations are available in this range."
        )

    # Use backend statistics for the full dataset
    if percentile_range == [0, 100]:

        row = numeric_summary[
            numeric_summary["variable"] == feature
        ].iloc[0]

        mean = row["mean"]
        median = row["median"]
        std = row["std"]
        outliers = row["pct_outliers"]

    # Calculate statistics for the filtered dataset
    else:

        mean = data.mean()
        median = data.median()
        std = data.std()

        q1 = data.quantile(0.25)
        q3 = data.quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = (
            (data < lower_bound) |
            (data > upper_bound)
        ).mean() * 100

    fig = go.Figure()

    # Histogram and density plots
    if chart_type in ["hist", "density"]:

        if chart_type == "hist":

            fig.add_trace(
                go.Histogram(
                    x=data,
                    histnorm="probability density",
                    nbinsx=60,
                    name="Histogram",
                    marker_color="#277c6a",
                    opacity=0.65,
                    hovertemplate="%{x:,.2f}<br>"
                                  "Density: %{y:.2f}<extra></extra>"
                )
            )

        # Sample the data for the KDE curve
        sample = data.sample(
            min(len(data), 3000),
            random_state=42
        )

        if len(sample) > 1 and sample.nunique() > 1:

            x_values = np.linspace(
                data.min(),
                data.max(),
                300
            )

            density = gaussian_kde(
                sample.to_numpy()
            )(x_values)

            fig.add_trace(
                go.Scatter(
                    x=x_values,
                    y=density,
                    mode="lines",
                    name="KDE",
                    line=dict(
                        color="#174c41",
                        width=3
                    ),
                    hovertemplate="%{x:,.2f}<br>"
                                  "Density: %{y:.2f}<extra></extra>"
                )
            )

        else:

            fig.add_annotation(
                text="KDE is unavailable for constant data.",
                showarrow=False
            )

        fig.update_layout(
            yaxis_title="Probability Density"
        )

        if chart_type == "hist":
            title = "Histogram with KDE"
        else:
            title = "Density Plot"

    # Boxplot
    elif chart_type == "box":

        fig.add_trace(
            go.Box(
                x=data,
                name=label,
                boxpoints="outliers",
                marker_color="#277c6a"
            )
        )

        title = "Boxplot"

        fig.update_layout(
            yaxis_title="Feature"
        )

    # Violin plot
    else:

        fig.add_trace(
            go.Violin(
                x=data,
                name=label,
                box_visible=True,
                points=False,
                line_color="#277c6a",
                fillcolor="#b5d5ca"
            )
        )

        title = "Violin Plot"

        fig.update_layout(
            yaxis_title="Feature"
        )

    # Add the mean reference line
    if "mean" in reference_lines:

        fig.add_vline(
            x=mean,
            line_dash="dash",
            line_color="#d97706",
            annotation_text=f"Mean: {mean:,.2f}",
            annotation_position="top right"
        )

    # Add the median reference line
    if "median" in reference_lines:

        fig.add_vline(
            x=median,
            line_dash="dot",
            line_color="#2563a6",
            annotation_text=f"Median: {median:,.2f}",
            annotation_position="bottom right"
        )

    # Format the graph
    fig.update_layout(
        title=f"{label}: {title}",
        xaxis_title=label
    )

    fig.update_xaxes(
        tickformat=",.2f",
        hoverformat=",.2f",
        showgrid=True
    )

    fig.update_yaxes(showgrid=True)

    if chart_type in ["hist", "density"]:
        fig.update_yaxes(tickformat=".2f")

    # Generate an observation
    if mean > median:

        comparison = (
            "The mean exceeds the median, suggesting that larger "
            "observations influence the average."
        )

    elif mean < median:

        comparison = (
            "The mean is below the median, suggesting that smaller "
            "observations influence the average."
        )

    else:

        comparison = (
            "The mean and median are equal."
        )

    observation = (
        f"{comparison} {outliers:.2f}% of the selected "
        f"observations are potential outliers under the IQR rule."
    )

    if pd.notna(std):
        std_text = f"{std:,.2f}"
    else:
        std_text = "N/A"

    return (
        format_explore_graph(fig),
        f"{mean:,.2f}",
        f"{median:,.2f}",
        std_text,
        f"{outliers:.2f}%",
        range_text,
        observation
    )


#%% 2.3 Summary Statistics Comparison Callback

@callback(
    Output("summary-comparison-graph", "figure"),
    Output("explore-summary-table", "children"),
    Output("explore-summary-observation", "children"),
    Input("summary-group", "value"),
    Input("summary-measures", "value")
)
def update_summary_comparison(group, measures):

    # Filter comparable numerical features
    data = numeric_summary[
        numeric_summary["variable"].isin(summary_groups[group])
    ].copy()

    data["Feature"] = data["variable"].map(numeric_labels)

    # Select the statistics to display
    stat_choices = {
        "center": ["mean", "median"],
        "spread": ["std"],
        "quartiles": ["q1", "median", "q3"],
        "range": ["min", "max"]
    }

    stat_names = {
        "mean": "Mean",
        "median": "Median",
        "std": "Std. Dev.",
        "q1": "Q1",
        "q3": "Q3",
        "min": "Min",
        "max": "Max"
    }

    fig = go.Figure()

    colors = ["#277c6a", "#8ab9ac", "#d97706"]

    # Add a bar for each selected statistic
    for i, stat in enumerate(stat_choices[measures]):

        fig.add_trace(
            go.Bar(
                x=data["Feature"],
                y=data[stat],
                name=stat_names[stat],
                marker_color=colors[i],
                text=data[stat],
                texttemplate="%{y:,.2f}",
                textposition="outside",
                hovertemplate="%{x}<br>%{y:,.2f}"
                              "<extra>%{fullData.name}</extra>"
            )
        )

    largest = data[stat_choices[measures]].max().max()

    fig.update_layout(
        title="Descriptive Statistics by Feature",
        barmode="group",
        xaxis_title="Feature",
        yaxis_title=summary_units[group]
    )

    fig.update_yaxes(
        range=[0, max(largest * 1.22, 1)],
        tickformat=",.2f",
        showgrid=True
    )

    fig.update_xaxes(automargin=True)

    # Create the numerical summary table
    table_data = data[
        ["Feature", "count", "mean", "std", "min",
         "q1", "median", "q3", "max", "pct_outliers"]
    ].copy()

    # Format count as a whole number
    table_data["count"] = table_data["count"].apply(
        lambda x: f"{x:,.0f}"
    )

    # Format statistics to two decimal places
    for column in ["mean", "std", "min", "q1",
                   "median", "q3", "max"]:

        table_data[column] = table_data[column].apply(
            lambda x: f"{x:,.2f}"
        )

    table_data["pct_outliers"] = table_data[
        "pct_outliers"
    ].apply(lambda x: f"{x:.2f}%")

    table_data.columns = [
        "Feature", "Count", "Mean", "Std. Dev.",
        "Min", "Q1", "Median", "Q3", "Max", "Outliers"
    ]

    table = dbc.Table.from_dataframe(
        table_data,
        striped=True,
        bordered=True,
        hover=True,
        index=False,
        responsive=True
    )

    # Generate an observation
    if measures == "center":

        row = data.loc[
            (data["mean"] - data["median"]).abs().idxmax()
        ]

        observation = (
            f"{row['Feature']} has a mean of "
            f"{row['mean']:,.2f} and a median of "
            f"{row['median']:,.2f}. Comparing these values "
            f"helps describe the center of the distribution."
        )

    else:

        selected_stat = {
            "spread": "std",
            "quartiles": "q3",
            "range": "max"
        }

        stat = selected_stat[measures]

        row = data.loc[data[stat].idxmax()]

        observation = (
            f"{row['Feature']} has the largest "
            f"{stat_names[stat]} in this group, "
            f"at {row[stat]:,.2f}."
        )

    return format_explore_graph(fig), table, observation


#%% 2.4 Relationships Between Features Callback

@callback(
    Output("relationship-graph", "figure"),
    Output("relationship-observation", "children"),
    Input("relationship-x", "value"),
    Input("relationship-y", "value"),
    Input("relationship-chart", "value")
)
def update_relationship_graph(x, y, chart_type):

    # Require two different features
    if x == y:

        fig = go.Figure()

        fig.add_annotation(
            text="Select two different features.",
            showarrow=False
        )

        return (
            format_explore_graph(fig),
            "Choose different X and Y features for comparison."
        )

    # Select the features
    data = orders[[x, y]].dropna()

    sample = data.sample(
        min(len(data), 3000),
        random_state=42
    )

    # Retrieve Pearson correlation from backend results
    r = similarity.loc[
        (similarity["var_a"] == x) &
        (similarity["var_b"] == y),
        "pearson"
    ].iloc[0]

    if r > 0:
        direction = "positive"

    elif r < 0:
        direction = "negative"

    else:
        direction = "zero"

    observation = (
        f"The full-data Pearson correlation is {r:.2f}, "
        f"indicating a {direction} linear association. "
        f"Correlation does not establish causation."
    )

    # Joint KDE plot
    if chart_type == "kde":

        fig = make_subplots(
            rows=2,
            cols=2,
            row_heights=[0.22, 0.78],
            column_widths=[0.78, 0.22],
            shared_xaxes=True,
            shared_yaxes=True,
            horizontal_spacing=0.03,
            vertical_spacing=0.03,
            specs=[[{}, None], [{}, {}]]
        )

        values = sample[[x, y]].to_numpy().T

        try:

            kde = gaussian_kde(values)

            gx = np.linspace(
                sample[x].min(),
                sample[x].max(),
                65
            )

            gy = np.linspace(
                sample[y].min(),
                sample[y].max(),
                65
            )

            xx, yy = np.meshgrid(gx, gy)

            z = kde(
                np.vstack([xx.ravel(), yy.ravel()])
            ).reshape(xx.shape)

            fig.add_trace(
                go.Contour(
                    x=gx,
                    y=gy,
                    z=z,
                    colorscale="Teal",
                    colorbar=dict(
                        title="Density",
                        tickformat=".2f"
                    ),
                    hovertemplate="X: %{x:,.2f}<br>"
                                  "Y: %{y:,.2f}<br>"
                                  "Density: %{z:.2f}<extra></extra>"
                ),
                row=2,
                col=1
            )

        except (ValueError, np.linalg.LinAlgError):

            fig.add_annotation(
                text="KDE unavailable for this feature combination.",
                row=2,
                col=1,
                showarrow=False
            )

        # X marginal histogram
        fig.add_trace(
            go.Histogram(
                x=sample[x],
                marker_color="#277c6a",
                showlegend=False
            ),
            row=1,
            col=1
        )

        # Y marginal histogram
        fig.add_trace(
            go.Histogram(
                y=sample[y],
                marker_color="#277c6a",
                showlegend=False
            ),
            row=2,
            col=2
        )

        fig.update_xaxes(
            title_text=numeric_labels[x],
            row=2,
            col=1
        )

        fig.update_yaxes(
            title_text=numeric_labels[y],
            row=2,
            col=1
        )

        fig.update_layout(
            title="Joint KDE with Marginal Histograms"
        )

        observation += (
            " Higher density regions show more common "
            "combinations of the selected features."
        )

    else:

        # Joint scatter plot
        if chart_type == "joint":

            fig = px.scatter(
                sample,
                x=x,
                y=y,
                marginal_x="histogram",
                marginal_y="histogram",
                labels=numeric_labels,
                title="Joint Scatter Plot",
                color_discrete_sequence=["#277c6a"],
                opacity=0.5
            )

        # Standard scatter plot
        else:

            fig = px.scatter(
                sample,
                x=x,
                y=y,
                labels=numeric_labels,
                title="Scatter Plot",
                color_discrete_sequence=["#277c6a"],
                opacity=0.5
            )

        fig.update_traces(
            hovertemplate="%{x:,.2f}<br>%{y:,.2f}<extra></extra>",
            selector=dict(type="scatter")
        )

        # Linear regression fit
        if chart_type == "fit":

            if data[x].nunique() > 1:

                slope, intercept = np.polyfit(
                    data[x],
                    data[y],
                    1
                )

                x_line = np.array([
                    data[x].min(),
                    data[x].max()
                ])

                y_line = slope * x_line + intercept

                fig.add_trace(
                    go.Scatter(
                        x=x_line,
                        y=y_line,
                        mode="lines",
                        name="Linear fit",
                        line=dict(
                            color="#d97706",
                            width=3
                        ),
                        hovertemplate="%{x:,.2f}<br>"
                                      "Fitted: %{y:,.2f}<extra></extra>"
                    )
                )

                observation += (
                    f" The fitted slope is {slope:.2f} "
                    f"Y-units per X-unit."
                )

            else:

                observation += (
                    " A linear fit is unavailable because "
                    "the X feature is constant."
                )

            fig.update_layout(
                title="Scatter Plot with Linear Fit"
            )

    # Format the graph
    fig.update_xaxes(
        showgrid=True,
        tickformat=",.2f",
        automargin=True
    )

    fig.update_yaxes(
        showgrid=True,
        tickformat=",.2f",
        automargin=True
    )

    return format_explore_graph(fig, 520), observation


#%% 2.5a Pearson Correlation and Covariance Callback

@callback(
    Output("similarity-graph", "figure"),
    Output("similarity-observation", "children"),
    Input("similarity-measure", "value")
)
def update_similarity_graph(measure):

    # Reshape the backend results into a matrix
    matrix = similarity.pivot(
        index="var_a",
        columns="var_b",
        values=measure
    )

    # Arrange features consistently
    matrix = matrix.reindex(
        index=list(numeric_labels),
        columns=list(numeric_labels)
    )

    # Replace variable names with readable labels
    matrix = matrix.rename(
        index=numeric_labels,
        columns=numeric_labels
    )

    # Pearson correlation heatmap
    if measure == "pearson":

        fig = px.imshow(
            matrix,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdBu_r",
            color_continuous_midpoint=0,
            zmin=-1,
            zmax=1,
            labels={
                "x": "Feature",
                "y": "Feature",
                "color": "Pearson"
            },
            title="Pearson Correlation Matrix"
        )

    # Covariance heatmap
    else:

        fig = px.imshow(
            matrix,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdBu_r",
            color_continuous_midpoint=0,
            labels={
                "x": "Feature",
                "y": "Feature",
                "color": "Covariance"
            },
            title="Covariance Matrix"
        )

    fig.update_traces(
        hovertemplate="%{y} / %{x}<br>"
                      "Value: %{z:,.2f}<extra></extra>"
    )

    fig.update_xaxes(
        tickangle=-35,
        automargin=True
    )

    fig.update_yaxes(automargin=True)

    fig.update_coloraxes(
        colorbar_tickformat=",.2f"
    )

    # Exclude comparisons of features with themselves
    pairs = similarity[
        similarity["var_a"] != similarity["var_b"]
    ]

    # Find the largest absolute off-diagonal value
    row = pairs.loc[
        pairs[measure].abs().idxmax()
    ]

    observation = (
        f"The largest absolute off-diagonal {measure} is "
        f"between {numeric_labels[row['var_a']]} and "
        f"{numeric_labels[row['var_b']]} "
        f"({row[measure]:,.2f})."
    )

    if measure == "covariance":

        observation += (
            " Covariance depends on the units of measurement, "
            "so magnitudes are not directly comparable "
            "across different features."
        )

    return format_explore_graph(fig, 650), observation


#%% 2.5b Distance Metrics Callback

@callback(
    Output("distance-graph", "figure"),
    Output("distance-observation", "children"),
    Input("distance-metric", "value")
)
def update_distance_graph(metric):

    # Filter the selected distance metric
    data = state_distances[
        state_distances["metric"] == metric
    ].copy()

    # Find all states
    states = sorted(
        set(data["state_a"]) |
        set(data["state_b"])
    )

    # Create an empty distance matrix
    matrix = pd.DataFrame(
        np.nan,
        index=states,
        columns=states
    )

    # Each state has zero distance from itself
    for state in states:
        matrix.loc[state, state] = 0.0

    # Fill both sides of the symmetric matrix
    for _, row in data.iterrows():

        matrix.loc[
            row["state_a"], row["state_b"]
        ] = row["distance"]

        matrix.loc[
            row["state_b"], row["state_a"]
        ] = row["distance"]

    # Create the heatmap
    fig = px.imshow(
        matrix,
        aspect="equal",
        color_continuous_scale="Teal",
        labels={
            "x": "State",
            "y": "State",
            "color": "Distance"
        },
        title=f"{metric.title()} State Profile Distances"
    )

    fig.update_traces(
        hovertemplate="%{y} / %{x}<br>"
                      "Distance: %{z:.2f}<extra></extra>"
    )

    fig.update_coloraxes(
        colorbar_tickformat=".2f"
    )

    # Exclude self-comparisons
    comparisons = data[
        data["state_a"] != data["state_b"]
    ]

    # Find the closest and farthest profiles
    closest = comparisons.loc[
        comparisons["distance"].idxmin()
    ]

    farthest = comparisons.loc[
        comparisons["distance"].idxmax()
    ]

    observation = (
        f"Under {metric} distance, "
        f"{closest['state_a']} and {closest['state_b']} "
        f"are closest ({closest['distance']:.2f}), while "
        f"{farthest['state_a']} and {farthest['state_b']} "
        f"are farthest ({farthest['distance']:.2f}). "
        f"Smaller distances indicate more similar profiles."
    )

    return format_explore_graph(fig, 650), observation


#%% 2.6 Multivariate Exploration Callback

@callback(
    Output("multi-graph", "figure"),
    Output("multi-observation", "children"),
    Input("multi-x", "value"),
    Input("multi-y", "value"),
    Input("multi-z", "value"),
    Input("multi-chart", "value")
)
def update_multivariate_graph(x, y, z, chart_type):

    # Contour plots only require X and Y
    if chart_type == "contour":
        features = [x, y]
    else:
        features = [x, y, z]

    # Require distinct numerical features
    if len(set(features)) != len(features):

        fig = go.Figure()

        fig.add_annotation(
            text="Select distinct features.",
            showarrow=False
        )

        return (
            format_explore_graph(fig),
            "Choose different numerical features to compare."
        )

    # Select numerical features
    data = orders[features].dropna()

    sample = data.sample(
        min(len(data), 1000),
        random_state=42
    )

    # Pair plot
    if chart_type == "pair":

        fig = px.scatter_matrix(
            sample,
            dimensions=features,
            labels=numeric_labels,
            title="Pair Plot of Numerical Features",
            color_discrete_sequence=["#277c6a"],
            opacity=0.45
        )

        fig.update_traces(
            diagonal_visible=False,
            showupperhalf=False,
            marker=dict(size=4)
        )

        fig.update_xaxes(
            tickformat=",.2f",
            showgrid=True
        )

        fig.update_yaxes(
            tickformat=",.2f",
            showgrid=True
        )

    # 3D scatter plot
    elif chart_type == "3d":

        fig = px.scatter_3d(
            sample,
            x=x,
            y=y,
            z=z,
            labels=numeric_labels,
            title="3D Scatter Plot",
            color_discrete_sequence=["#277c6a"],
            opacity=0.65
        )

        fig.update_traces(
            marker=dict(size=3),
            hovertemplate="X: %{x:,.2f}<br>"
                          "Y: %{y:,.2f}<br>"
                          "Z: %{z:,.2f}<extra></extra>"
        )

        fig.update_scenes(
            xaxis_tickformat=",.2f",
            yaxis_tickformat=",.2f",
            zaxis_tickformat=",.2f",
            xaxis_showgrid=True,
            yaxis_showgrid=True,
            zaxis_showgrid=True
        )

    # Contour plot
    else:

        fig = go.Figure(
            go.Histogram2dContour(
                x=data[x],
                y=data[y],
                nbinsx=40,
                nbinsy=40,
                colorscale="Teal",
                colorbar=dict(title="Count"),
                hovertemplate="X: %{x:,.2f}<br>"
                              "Y: %{y:,.2f}<br>"
                              "Count: %{z:,}<extra></extra>"
            )
        )

        fig.update_layout(
            title="Bivariate Count Contour",
            xaxis_title=numeric_labels[x],
            yaxis_title=numeric_labels[y]
        )

        fig.update_xaxes(
            showgrid=True,
            tickformat=",.2f"
        )

        fig.update_yaxes(
            showgrid=True,
            tickformat=",.2f"
        )

    # Retrieve correlation between X and Y
    r = similarity.loc[
        (similarity["var_a"] == x) &
        (similarity["var_b"] == y),
        "pearson"
    ].iloc[0]

    observation = (
        f"The full-data correlation between "
        f"{numeric_labels[x]} and {numeric_labels[y]} "
        f"is {r:.2f}."
    )

    # Include the third feature for pair and 3D plots
    if chart_type != "contour":

        r_z = similarity.loc[
            (similarity["var_a"] == x) &
            (similarity["var_b"] == z),
            "pearson"
        ].iloc[0]

        r_yz = similarity.loc[
            (similarity["var_a"] == y) &
            (similarity["var_b"] == z),
            "pearson"
        ].iloc[0]

        observation += (
            f" The correlation between {numeric_labels[x]} "
            f"and {numeric_labels[z]} is {r_z:.2f}. "
            f"The correlation between {numeric_labels[y]} "
            f"and {numeric_labels[z]} is {r_yz:.2f}.")

    else:

        observation += (
            " Higher contour levels represent bins "
            "containing more observations.")

    return format_explore_graph(fig, 650), observation