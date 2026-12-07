#%% Imports [FE]
from dash import html, dcc, Input, Output, callback
import dash_bootstrap_components as dbc
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from data_loader import tests_t, tests_normality, qq_points


#%% Hypothesis Testing Setup

# Labels for numerical features
test_labels = {
    "price": "Product Price (BRL)",
    "freight_value": "Freight Value (BRL)",
    "payment_value": "Payment Value (BRL)",
    "product_weight_g": "Product Weight (g)",
    "Recency": "Recency (Days)",
    "Monetary": "Total Spending (BRL)",
    "AvgPrice": "Average Product Price (BRL)",
    "AvgFreight": "Average Freight (BRL)",
    "AvgWeight": "Average Product Weight (g)",
    "AvgInstallments": "Average Installments",
    "AvgDeliveryDays": "Average Delivery Days",
    "AvgDelayDays": "Average Delay Days"
}

# Dataset options
test_view_options = [
    {"label": "Orders", "value": "order"},
    {"label": "Customers", "value": "customer"}
]

# Hypothesis test options
hypothesis_options = [
    {
        "label": "Freight Outside SP vs. SP",
        "value": "freight outside SP vs SP"
    },
    {
        "label": "Order Value: Weekend vs. Weekday",
        "value": "order value weekend vs weekday"
    }
]

# Initial Q-Q plot feature options
qq_options = []

order_variables = qq_points[
    qq_points["view"] == "order"
]["variable"].unique()

for variable in order_variables:

    qq_options.append({
        "label": test_labels[variable],
        "value": variable
    })


#%% Graph Formatting

def format_test_graph(fig, height=450):

    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=40, r=40, t=65, b=65)
    )

    fig.update_xaxes(showgrid=True)
    fig.update_yaxes(showgrid=True)

    return fig


#%% Tests Layout

tests_layout = html.Div([
    html.H2("Hypothesis Testing"),

    html.P("Evaluate statistical differences between groups "
           "and investigate the normality of numerical features "
           "using hypothesis tests and Q-Q plots."),

    # 4.1 Hypothesis Testing
    dbc.Card([
        dbc.CardHeader(
            html.H5("4.1 Hypothesis Testing",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            html.P("Two-sample t-tests compare the means "
                   "of two groups. The significance level "
                   "is 0.05."),

            html.Label("Select a hypothesis test:"),

            dbc.Select(
                id="hypothesis-test",
                options=hypothesis_options,
                value="freight outside SP vs SP"
            ),

            # Hypotheses
            html.H5("Hypotheses", className="mt-3"),

            html.P(id="null-hypothesis"),
            html.P(id="alternative-hypothesis"),

            # KPI Cards
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="test-statistic",
                                style={"color": "#277c6a"}
                            ),
                            html.P("t-statistic")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="test-p-value",
                                style={"color": "#277c6a"}
                            ),
                            html.P("p-value")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="test-effect-size",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Cohen's d")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            dbc.Badge(
                                id="test-decision",
                                className="fs-6"
                            ),
                            html.P(
                                "Test Decision",
                                className="mt-2"
                            )
                        ])
                    ], className="h-100")
                ], xs=6, lg=3)

            ], className="g-3 mt-2"),

            dbc.Spinner(
                dcc.Graph(id="hypothesis-graph")
            ),

            html.H5("Hypothesis Test Results"),

            html.Div(id="hypothesis-results-table"),

            html.H5("Observation"),
            html.P(id="hypothesis-observation"),

            html.H6("Interpreting Effect Size"),

            html.P("Cohen's d measures the standardized "
                   "difference between group means. Its "
                   "absolute value describes the magnitude "
                   "of the difference, while its sign "
                   "indicates the direction."),

            html.Small("Common reference values for absolute "
                       "Cohen's d are 0.20 (small), 0.50 "
                       "(medium), and 0.80 (large). These "
                       "are general guidelines.")
        ])
    ], className="mt-3"),

    # 4.2 Q-Q Plots
    dbc.Card([
        dbc.CardHeader(
            html.H5("4.2 Q-Q Plots",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            html.P("A quantile-quantile plot compares the "
                   "observed distribution of a numerical feature "
                   "with a theoretical normal distribution."),

            dbc.Row([
                dbc.Col([
                    html.Label("Select a dataset:"),

                    dbc.Select(
                        id="qq-view",
                        options=test_view_options,
                        value="order"
                    )
                ], xs=12, md=4),

                dbc.Col([
                    html.Label("Select a numerical feature:"),

                    dbc.Select(
                        id="qq-variable",
                        options=qq_options,
                        value="price"
                    )
                ], xs=12, md=4),

                dbc.Col([
                    html.Label("Select a transformation:"),

                    dbc.RadioItems(
                        id="qq-state",
                        options=[
                            {"label": "Original data",
                             "value": "raw"},
                            {"label": "Log-transformed",
                             "value": "log1p"}
                        ],
                        value="raw",
                        inline=True
                    )
                ], xs=12, md=4)

            ], className="g-3"),

            dbc.Checklist(
                id="qq-reference",
                options=[
                    {"label": "Show reference line",
                     "value": "line"}
                ],
                value=["line"],
                className="mt-3"
            ),

            dbc.Spinner(
                dcc.Graph(id="qq-graph")
            ),

            html.H5("Observation"),
            html.P(id="qq-observation"),

            html.H6("Interpretation"),

            html.P("Points that follow the reference line "
                   "indicate that the observed distribution "
                   "is closer to a normal distribution. "
                   "Systematic departures from the line "
                   "suggest non-normality."),

            html.Small("The Q-Q points are provided directly "
                       "by the backend. The log transformation "
                       "uses log(1 + x).")
        ])
    ], className="mt-3"),

    # 4.3 Normality Testing
    dbc.Card([
        dbc.CardHeader(
            html.H5("4.3 Normality Testing",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            html.P("Compare normality statistics before and "
                   "after applying a logarithmic transformation."),

            dbc.Row([
                dbc.Col([
                    html.Label("Select a dataset:"),

                    dbc.Select(
                        id="normality-view",
                        options=test_view_options,
                        value="order"
                    )
                ], xs=12, md=6),

                dbc.Col([
                    html.Label("Select a statistic:"),

                    dbc.RadioItems(
                        id="normality-statistic",
                        options=[
                            {"label": "Shapiro-Wilk W",
                             "value": "shapiro"},
                            {"label": "Kolmogorov-Smirnov D",
                             "value": "ks"},
                            {"label": "Skewness",
                             "value": "skewness"}
                        ],
                        value="shapiro",
                        inline=True
                    )
                ], xs=12, md=6)

            ], className="g-3"),

            # Normality KPI Cards
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            dbc.Badge(
                                id="normality-original",
                                color="secondary",
                                className="fs-5"
                            ),
                            html.P(
                                "Average Original Statistic",
                                className="mt-2"
                            )
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            dbc.Badge(
                                id="normality-transformed",
                                color="primary",
                                className="fs-5"
                            ),
                            html.P(
                                "Average Transformed Statistic",
                                className="mt-2"
                            )
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="normality-improved",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Features Improved")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="normality-recommended",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Log Transform Recommended")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3)

            ], className="g-3 mt-2"),

            dbc.Spinner(
                dcc.Graph(id="normality-graph")
            ),

            html.H5("Normality Summary Table"),

            html.Div(id="normality-table"),

            html.H5("Observation"),
            html.P(id="normality-observation"),

            html.H6("Interpreting the Statistics"),

            html.P("Shapiro-Wilk W values closer to 1 indicate "
                   "closer agreement with a normal distribution. "
                   "Kolmogorov-Smirnov D values closer to 0 "
                   "indicate smaller distributional differences. "
                   "Skewness closer to 0 indicates greater symmetry."),

            html.Small("Normality-test p-values are not provided "
                       "in the backend results. These statistics "
                       "describe agreement with normality but "
                       "do not establish formal rejection decisions. "
                       "The averages summarize features with both "
                       "original and transformed results.")
        ])
    ], className="mt-3")

], className="pt-3")


#%% 4.1 Hypothesis Testing Callback

@callback(
    Output("null-hypothesis", "children"),
    Output("alternative-hypothesis", "children"),
    Output("test-statistic", "children"),
    Output("test-p-value", "children"),
    Output("test-effect-size", "children"),
    Output("test-decision", "children"),
    Output("test-decision", "color"),
    Output("hypothesis-graph", "figure"),
    Output("hypothesis-results-table", "children"),
    Output("hypothesis-observation", "children"),
    Input("hypothesis-test", "value")
)
def update_hypothesis_test(selected_test):

    # Select the backend test result
    row = tests_t[
        tests_t["test"] == selected_test
    ].iloc[0]

    # Define the hypotheses and group labels
    if selected_test == "freight outside SP vs SP":

        group_1 = "Outside Sao Paulo"
        group_2 = "Sao Paulo"

        feature = "Mean Freight Value (BRL)"

        null_hypothesis = (
            "H0: The mean freight value outside Sao Paulo "
            "equals the mean freight value within Sao Paulo."
        )

        alternative_hypothesis = (
            "H1: The mean freight values outside and "
            "within Sao Paulo are different."
        )

    else:

        group_1 = "Weekend"
        group_2 = "Weekday"

        feature = "Mean Order Value (BRL)"

        null_hypothesis = (
            "H0: The mean order value on weekends equals "
            "the mean order value on weekdays."
        )

        alternative_hypothesis = (
            "H1: The mean order values on weekends "
            "and weekdays are different."
        )

    # Retrieve the backend statistics
    mean_1 = row["mean_group_1"]
    mean_2 = row["mean_group_2"]

    t_stat = row["t"]
    p_value = row["p_value"]
    effect_size = row["cohen_d"]

    # Format the p-value
    # A stored zero represents a rounded very small value
    if p_value == 0:

        p_text = "< 0.0001"

    elif p_value < 0.01:

        p_text = f"{p_value:.2e}"

    else:

        p_text = f"{p_value:.2f}"

    # Determine the hypothesis test decision
    if row["reject_H0"]:

        decision = "Reject H0"
        decision_color = "success"

        conclusion = (
            "There is sufficient statistical evidence "
            "that the group means are different."
        )

    else:

        decision = "Fail to reject H0"
        decision_color = "secondary"

        conclusion = (
            "There is insufficient statistical evidence "
            "to conclude that the group means are different."
        )

    # Create a group mean comparison
    plot_data = pd.DataFrame({
        "Group": [group_1, group_2],
        "Mean": [mean_1, mean_2]
    })

    fig = px.bar(
        plot_data,
        x="Group",
        y="Mean",
        text="Mean",
        color="Group",
        title=f"Group Comparison: {feature}",
        labels={
            "Group": "Group",
            "Mean": feature
        },
        color_discrete_sequence=[
            "#277c6a",
            "#8ab9ac"
        ]
    )

    fig.update_traces(
        texttemplate="%{y:,.2f}",
        textposition="outside",
        hovertemplate="%{x}<br>"
                      "Mean: %{y:,.2f}<extra></extra>"
    )

    fig.update_yaxes(
        range=[0, max(mean_1, mean_2) * 1.2],
        tickformat=",.2f"
    )

    fig.update_layout(showlegend=False)

    # Create the results table
    table_data = pd.DataFrame({
        "Statistic": [
            f"Mean: {group_1}",
            f"Mean: {group_2}",
            "Difference in Means",
            "t-statistic",
            "p-value",
            "Cohen's d",
            "Significance Level",
            "Decision"
        ],
        "Result": [
            f"{mean_1:,.2f}",
            f"{mean_2:,.2f}",
            f"{mean_1 - mean_2:,.2f}",
            f"{t_stat:.2f}",
            p_text,
            f"{effect_size:.2f}",
            "0.05",
            decision
        ]
    })

    table = dbc.Table.from_dataframe(
        table_data,
        striped=True,
        bordered=True,
        hover=True,
        index=False,
        responsive=True
    )

    # Interpret the effect size
    absolute_effect = abs(effect_size)

    if absolute_effect < 0.20:
        effect_description = "negligible"

    elif absolute_effect < 0.50:
        effect_description = "small"

    elif absolute_effect < 0.80:
        effect_description = "medium"

    else:
        effect_description = "large"

    # Create the observation
    observation = (
        f"The mean for {group_1} is BRL {mean_1:,.2f}, "
        f"compared with BRL {mean_2:,.2f} for {group_2}. "
        f"The t-statistic is {t_stat:.2f}, and the "
        f"reported p-value is {p_text}. "
        f"At the 0.05 significance level, we "
        f"{decision.lower()}. {conclusion} "
        f"Cohen's d is {effect_size:.2f}, indicating "
        f"a {effect_description} standardized difference."
    )

    return (
        null_hypothesis,
        alternative_hypothesis,
        f"{t_stat:.2f}",
        p_text,
        f"{effect_size:.2f}",
        decision,
        decision_color,
        format_test_graph(fig),
        table,
        observation
    )


#%% 4.2 Q-Q Plot Feature Selection Callback

@callback(
    Output("qq-variable", "options"),
    Output("qq-variable", "value"),
    Input("qq-view", "value")
)
def update_qq_options(selected_view):

    # Find variables belonging to the selected dataset
    variables = qq_points[
        qq_points["view"] == selected_view
    ]["variable"].unique()

    options = []

    for variable in variables:

        options.append({
            "label": test_labels[variable],
            "value": variable
        })

    # Select the first available feature
    return options, variables[0]


#%% 4.2 Q-Q Plot Transformation Callback

@callback(
    Output("qq-state", "options"),
    Output("qq-state", "value"),
    Input("qq-view", "value"),
    Input("qq-variable", "value")
)
def update_qq_transformations(selected_view, variable):

    # Find available transformations
    states = qq_points[
        (qq_points["view"] == selected_view) &
        (qq_points["variable"] == variable)
    ]["state"].unique()

    options = [
        {"label": "Original data", "value": "raw"}
    ]

    # Only enable log transformation when available
    if "log1p" in states:

        options.append({
            "label": "Log-transformed",
            "value": "log1p"
        })

    else:

        options.append({
            "label": "Log-transformed (unavailable)",
            "value": "log1p",
            "disabled": True
        })

    return options, "raw"


#%% 4.2 Q-Q Plot Callback

@callback(
    Output("qq-graph", "figure"),
    Output("qq-observation", "children"),
    Input("qq-view", "value"),
    Input("qq-variable", "value"),
    Input("qq-state", "value"),
    Input("qq-reference", "value")
)
def update_qq_graph(selected_view, variable,
                    state, reference_line):

    # Filter the backend Q-Q points
    data = qq_points[
        (qq_points["view"] == selected_view) &
        (qq_points["variable"] == variable) &
        (qq_points["state"] == state)
    ].copy()

    # Handle an unavailable selection
    if data.empty:

        fig = go.Figure()

        fig.add_annotation(
            text="No Q-Q points available for this selection.",
            showarrow=False
        )

        fig.update_layout(
            title="Q-Q Plot",
            xaxis_title="Theoretical Normal Quantiles",
            yaxis_title="Observed Quantiles"
        )

        return (
            format_test_graph(fig),
            "Select an available feature and transformation."
        )

    # Sort by the theoretical quantiles
    data = data.sort_values("theoretical")

    label = test_labels[variable]

    if state == "raw":

        state_label = "Original Data"
        axis_label = f"Observed Quantiles: {label}"

    else:

        state_label = "Log-Transformed Data"
        axis_label = f"Observed Quantiles: log(1 + {variable})"

    # Create the Q-Q scatter plot
    fig = px.scatter(
        data,
        x="theoretical",
        y="ordered",
        title=f"Q-Q Plot: {label} ({state_label})",
        labels={
            "theoretical": "Theoretical Normal Quantiles",
            "ordered": axis_label
        },
        color_discrete_sequence=["#277c6a"]
    )

    fig.update_traces(
        marker=dict(size=5, opacity=0.65),
        name="Observed quantiles",
        showlegend=True,
        hovertemplate="Theoretical: %{x:.2f}<br>"
                      "Observed: %{y:,.2f}<extra></extra>"
    )

    # Fit a reference line to the existing Q-Q points
    if "line" in reference_line:

        slope, intercept = np.polyfit(
            data["theoretical"],
            data["ordered"],
            1
        )

        x_line = np.array([
            data["theoretical"].min(),
            data["theoretical"].max()
        ])

        y_line = slope * x_line + intercept

        fig.add_trace(
            go.Scatter(
                x=x_line,
                y=y_line,
                mode="lines",
                name="Reference line",
                line=dict(
                    color="#d97706",
                    dash="dash",
                    width=2
                )
            )
        )

    fig.update_xaxes(tickformat=".2f")
    fig.update_yaxes(tickformat=",.2f")

    # Retrieve the corresponding normality statistics
    row = tests_normality[
        (tests_normality["view"] == selected_view) &
        (tests_normality["variable"] == variable)
    ].iloc[0]

    # Select the correct statistics
    if state == "raw":

        shapiro = row["shapiro_W"]
        ks = row["ks_D"]
        skewness = row["skewness"]

    else:

        shapiro = row["shapiro_W_log"]
        ks = row["ks_D_log"]
        skewness = row["skewness_log"]

    # Describe skewness
    if skewness > 0.50:

        distribution = (
            "The distribution has positive skewness, "
            "indicating a longer right tail."
        )

    elif skewness < -0.50:

        distribution = (
            "The distribution has negative skewness, "
            "indicating a longer left tail."
        )

    else:

        distribution = (
            "The distribution has relatively low skewness, "
            "suggesting greater symmetry."
        )

    observation = (
        f"For {label}, the Shapiro-Wilk W statistic "
        f"is {shapiro:.2f}, the Kolmogorov-Smirnov D "
        f"statistic is {ks:.2f}, and skewness is "
        f"{skewness:.2f}. {distribution}"
    )

    # Compare original and transformed normality statistics
    if state == "log1p":

        original_shapiro = row["shapiro_W"]

        if shapiro > original_shapiro:

            observation += (
                f" The Shapiro-Wilk statistic increased "
                f"from {original_shapiro:.2f} to "
                f"{shapiro:.2f}, suggesting closer "
                f"agreement with normality after "
                f"the transformation."
            )

        elif shapiro < original_shapiro:

            observation += (
                f" The Shapiro-Wilk statistic decreased "
                f"from {original_shapiro:.2f} to "
                f"{shapiro:.2f}, suggesting that the "
                f"transformation did not improve this "
                f"measure of normality."
            )

        else:

            observation += (
                " The Shapiro-Wilk statistic did not change."
            )

    return format_test_graph(fig, 500), observation


#%% 4.3 Normality Testing Callback

@callback(
    Output("normality-graph", "figure"),
    Output("normality-table", "children"),
    Output("normality-original", "children"),
    Output("normality-transformed", "children"),
    Output("normality-improved", "children"),
    Output("normality-recommended", "children"),
    Output("normality-observation", "children"),
    Input("normality-view", "value"),
    Input("normality-statistic", "value")
)
def update_normality_graph(selected_view, statistic):

    # Filter the selected dataset
    data = tests_normality[
        tests_normality["view"] == selected_view
    ].copy()

    # Replace variable names with readable labels
    data["Feature"] = data["variable"].map(test_labels)

    # Select the statistic
    if statistic == "shapiro":

        raw_column = "shapiro_W"
        log_column = "shapiro_W_log"

        label = "Shapiro-Wilk W"

        interpretation = (
            "Values closer to 1 indicate closer "
            "agreement with normality."
        )

    elif statistic == "ks":

        raw_column = "ks_D"
        log_column = "ks_D_log"

        label = "Kolmogorov-Smirnov D"

        interpretation = (
            "Values closer to 0 indicate smaller "
            "distributional differences."
        )

    else:

        raw_column = "skewness"
        log_column = "skewness_log"

        label = "Skewness"

        interpretation = (
            "Values closer to 0 indicate "
            "greater symmetry."
        )

    # Create the grouped bar chart
    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=data["Feature"],
            y=data[raw_column],
            name="Original",
            marker_color="#277c6a",
            text=data[raw_column],
            texttemplate="%{y:.2f}",
            textposition="outside",
            hovertemplate="%{x}<br>"
                          "Original: %{y:.2f}<extra></extra>"
        )
    )

    fig.add_trace(
        go.Bar(
            x=data["Feature"],
            y=data[log_column],
            name="Log-transformed",
            marker_color="#8ab9ac",
            text=data[log_column],
            texttemplate="%{y:.2f}",
            textposition="outside",
            hovertemplate="%{x}<br>"
                          "Log-transformed: "
                          "%{y:.2f}<extra></extra>"
        )
    )

    fig.update_layout(
        title=f"{label}: Original vs. Log-Transformed",
        xaxis_title="Feature",
        yaxis_title=label,
        barmode="group"
    )

    fig.update_xaxes(
        tickangle=-25,
        automargin=True
    )

    fig.update_yaxes(tickformat=".2f")

    # Add a reference line
    if statistic == "shapiro":

        fig.add_hline(
            y=1,
            line_dash="dash",
            line_color="#d97706",
            annotation_text="Reference: 1.00"
        )

        fig.update_yaxes(range=[0, 1.15])

    else:

        fig.add_hline(
            y=0,
            line_dash="dash",
            line_color="#d97706"
        )

    # Only compare features with both statistics available
    comparison = data.dropna(
        subset=[raw_column, log_column]
    ).copy()

    # Calculate the average statistics
    original_average = comparison[raw_column].mean()
    transformed_average = comparison[log_column].mean()

    # Count how many features improved
    if statistic == "shapiro":

        improved = (
            comparison[log_column] >
            comparison[raw_column]
        ).sum()

    elif statistic == "ks":

        improved = (
            comparison[log_column] <
            comparison[raw_column]
        ).sum()

    else:

        improved = (
            comparison[log_column].abs() <
            comparison[raw_column].abs()
        ).sum()

    # Count backend transformation recommendations
    recommended = (
        data["transform"] == "log1p"
    ).sum()

    # Create the normality summary table
    table_data = data[
        [
            "Feature",
            "shapiro_W",
            "shapiro_W_log",
            "ks_D",
            "ks_D_log",
            "skewness",
            "skewness_log",
            "transform"
        ]
    ].copy()

    # Format numerical statistics to two decimal places
    numerical_columns = [
        "shapiro_W",
        "shapiro_W_log",
        "ks_D",
        "ks_D_log",
        "skewness",
        "skewness_log"
    ]

    for column in numerical_columns:

        table_data[column] = table_data[column].apply(
            lambda x: f"{x:.2f}" if pd.notna(x) else "N/A"
        )

    # Make transformation recommendations readable
    table_data["transform"] = table_data["transform"].replace({
        "log1p": "Log transform",
        "leave": "Keep original",
        "cannot log (negatives)": "Unavailable: negative values"
    })

    table_data.columns = [
        "Feature",
        "Shapiro W",
        "Shapiro W (Log)",
        "KS D",
        "KS D (Log)",
        "Skewness",
        "Skewness (Log)",
        "Recommendation"
    ]

    table = dbc.Table.from_dataframe(
        table_data,
        striped=True,
        bordered=True,
        hover=True,
        index=False,
        responsive=True
    )

    # Select the dataset label
    if selected_view == "order":
        dataset_label = "order"

    else:
        dataset_label = "customer"

    # Generate an observation
    observation = (
        f"For the selected {dataset_label} features, "
        f"{improved} of {len(comparison)} comparable "
        f"features improved under the {label} measure "
        f"after log transformation. {interpretation} "
        f"The backend recommends log transformation "
        f"for {recommended} of {len(data)} features."
    )

    if len(comparison) < len(data):

        observation += (
            " Features without transformed statistics "
            "are excluded from the improvement comparison."
        )

    observation += (
        " Improvements in these descriptive statistics "
        "do not establish that a feature is normally distributed."
    )

    return (
        format_test_graph(fig, 500),
        table,
        f"{original_average:.2f}",
        f"{transformed_average:.2f}",
        f"{improved}/{len(comparison)}",
        f"{recommended}/{len(data)}",
        observation
    )