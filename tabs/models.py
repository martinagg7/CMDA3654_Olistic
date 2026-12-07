#%% Imports [FE]
from dash import html, dcc, Input, Output, callback
import dash_bootstrap_components as dbc
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from data_loader import models, roc, confusion
from data_loader import lda_axis, lda_cuts, lda_weights
from data_loader import class_balance, knn_k_search
from data_loader import regression, regression_coefficients
from data_loader import regression_models, regularization_path

#%% Models Setup

lda_name = "LDA"
knn_name = "KNN (k=7, distance)"

model_colors = {
    lda_name: "#8ab9ac",
    knn_name: "#277c6a"
}

model_options = [
    {"label": "LDA", "value": lda_name},
    {"label": "KNN", "value": knn_name}
]

classification_metrics = {
    "accuracy": "Test Accuracy",
    "auc": "AUC",
    "base_rate": "Baseline Accuracy",
    "lift": "Accuracy Above Baseline",
    "cv_mean": "Mean Cross-Validation Accuracy",
    "cv_sd": "Cross-Validation Standard Deviation",
    "precision_low": "Precision (Low Value)",
    "recall_low": "Recall (Low Value)",
    "f1_low": "F1 Score (Low Value)",
    "precision_high": "Precision (High Value)",
    "recall_high": "Recall (High Value)",
    "f1_high": "F1 Score (High Value)"
}

regression_metrics = {
    "train_r2": "Training R Squared",
    "test_r2": "Testing R Squared",
    "test_mse": "Testing Mean Squared Error",
    "n_nonzero": "Number of Nonzero Coefficients"
}

regression_colors = {
    "OLS": "#277c6a",
    "Ridge": "#8ab9ac",
    "Lasso": "#d97706",
    "Elastic Net": "#2563a6"
}

class_colors = {
    "low value": "#8ab9ac",
    "high value": "#277c6a"
}

# Regression model options
regression_options = []

for model in regression_models["model"]:

    regression_options.append({
        "label": model,
        "value": model
    })

# Classification metric options
classification_options = []

for metric in classification_metrics:

    classification_options.append({
        "label": classification_metrics[metric],
        "value": metric
    })

# Regression metric options
regression_metric_options = []

for metric in regression_metrics:

    regression_metric_options.append({
        "label": regression_metrics[metric],
        "value": metric
    })

# Feature options for regularization paths
path_options = []

for variable in regularization_path["variable"].unique():

    path_options.append({
        "label": variable,
        "value": variable
    })


#%% Graph Formatting

def format_model_graph(fig, height=450):

    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=40, r=40, t=65, b=65)
    )

    fig.update_xaxes(showgrid=True)
    fig.update_yaxes(showgrid=True)

    return fig


#%% Number Formatting

def format_model_number(value):

    if pd.isna(value):
        return "N/A"

    return f"{value:,.2f}"


def format_model_pvalue(value):

    if pd.isna(value):
        return "N/A"

    elif value == 0:
        return "< 0.0001"

    elif value < 0.01:
        return f"{value:.2e}"

    else:
        return f"{value:.2f}"


#%% Models Layout

models_layout = html.Div([
    html.H2("Predictive Models"),

    html.P("Compare classification models for predicting "
           "low-value and high-value orders, and investigate "
           "regression models for predicting freight costs."),

    html.P("The classification target is based on whether "
           "the order payment exceeds the backend's median "
           "payment threshold."),

    # 5.1 LDA Classification
    dbc.Card([
        dbc.CardHeader(
            html.H5("5.1 Linear Discriminant Analysis (LDA)",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            html.P("LDA projects observations onto an axis "
                   "that helps separate the two classes."),

            # Class Balance
            html.H5("Class Balance"),

            dbc.RadioItems(
                id="model-balance-view",
                options=[
                    {"label": "Count", "value": "orders"},
                    {"label": "Percentage", "value": "pct"}
                ],
                value="orders",
                inline=True
            ),

            dcc.Graph(id="model-balance-graph"),

            html.H5("Observation"),
            html.P(id="model-balance-observation"),

            html.Hr(),

            # LDA Separation
            html.H5("LDA Class Separation"),

            dbc.Row([
                dbc.Col([
                    html.Label("Select histogram scale:"),

                    dbc.RadioItems(
                        id="lda-histogram-scale",
                        options=[
                            {"label": "Count", "value": "count"},
                            {"label": "Density", "value": "density"}
                        ],
                        value="density",
                        inline=True
                    )
                ], xs=12, md=6),

                dbc.Col([
                    html.Label("Reference lines:"),

                    dbc.Checklist(
                        id="lda-reference-lines",
                        options=[
                            {"label": "Class centers",
                             "value": "centers"},
                            {"label": "Midpoint threshold",
                             "value": "threshold"}
                        ],
                        value=["centers", "threshold"],
                        inline=True
                    )
                ], xs=12, md=6)

            ], className="g-3"),

            # LDA KPI Cards
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="lda-accuracy",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Test Accuracy")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="lda-threshold",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Midpoint Threshold")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="lda-cohen",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Cohen's d")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="lda-fisher",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Fisher Criterion")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3)

            ], className="g-3 mt-2"),

            dbc.Spinner(
                dcc.Graph(id="lda-separation-graph")
            ),

            html.H5("Observation"),
            html.P(id="lda-separation-observation"),

            html.Hr(),

            # LDA Feature Weights
            html.H5("LDA Feature Weights"),

            dbc.RadioItems(
                id="lda-weight-view",
                options=[
                    {"label": "All features", "value": "all"},
                    {"label": "High-value direction",
                     "value": "high value"},
                    {"label": "Low-value direction",
                     "value": "low value"}
                ],
                value="all",
                inline=True
            ),

            dcc.Graph(id="lda-weights-graph"),

            html.H5("Observation"),
            html.P(id="lda-weights-observation"),

            html.Small("LDA weights describe contributions "
                       "to the discriminant axis. They do "
                       "not establish causal relationships.")
        ])
    ], className="mt-3"),

    # 5.2 KNN Classification
    dbc.Card([
        dbc.CardHeader(
            html.H5("5.2 K-Nearest Neighbors (KNN)",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            html.P("KNN classifies an observation using "
                   "the classes of nearby observations."),

            dbc.RadioItems(
                id="knn-search-view",
                options=[
                    {"label": "Accuracy", "value": "accuracy"},
                    {"label": "Error rate", "value": "error_rate"}
                ],
                value="accuracy",
                inline=True
            ),

            html.Label(
                "Select the number of neighbors (k):",
                className="mt-3"
            ),

            dcc.Slider(
                id="knn-selected-k",
                min=1,
                max=30,
                step=1,
                value=7,
                marks={
                    1: "1",
                    5: "5",
                    7: "7",
                    10: "10",
                    15: "15",
                    20: "20",
                    25: "25",
                    30: "30"
                }
            ),

            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="knn-k-value",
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
                                id="knn-search-accuracy",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Search Accuracy")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="knn-search-error",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Search Error Rate")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="knn-final-accuracy",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Final Model Test Accuracy")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3)

            ], className="g-3 mt-2"),

            dbc.Spinner(
                dcc.Graph(id="knn-search-graph")
            ),

            html.H5("Observation"),
            html.P(id="knn-search-observation"),

            html.Small("The k-search results use cross-validation "
                       "on a training-data sample. Changing k "
                       "explores the stored results and does not "
                       "retrain the final distance-weighted model.")
        ])
    ], className="mt-3"),

    # 5.3 LDA Confusion Matrix
    dbc.Card([
        dbc.CardHeader(
            html.H5("5.3 LDA Confusion Matrix",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            dbc.RadioItems(
                id="lda-confusion-view",
                options=[
                    {"label": "Count", "value": "n"},
                    {"label": "Percentage of actual class",
                     "value": "pct_of_real"}
                ],
                value="n",
                inline=True
            ),

            dcc.Graph(id="lda-confusion-graph"),

            html.H5("Observation"),
            html.P(id="lda-confusion-observation")
        ])
    ], className="mt-3"),

    # 5.4 KNN Confusion Matrix
    dbc.Card([
        dbc.CardHeader(
            html.H5("5.4 KNN Confusion Matrix",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            dbc.RadioItems(
                id="knn-confusion-view",
                options=[
                    {"label": "Count", "value": "n"},
                    {"label": "Percentage of actual class",
                     "value": "pct_of_real"}
                ],
                value="n",
                inline=True
            ),

            dcc.Graph(id="knn-confusion-graph"),

            html.H5("Observation"),
            html.P(id="knn-confusion-observation"),

            html.Small("The diagonal cells represent correct "
                       "predictions. The off-diagonal cells "
                       "represent classification errors.")
        ])
    ], className="mt-3"),

    # 5.5 ROC Curves
    dbc.Card([
        dbc.CardHeader(
            html.H5("5.5 ROC Curves and AUC",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            html.P("The ROC curve compares the true positive "
                   "rate and false positive rate across "
                   "classification thresholds."),

            dbc.Checklist(
                id="roc-selected-models",
                options=model_options,
                value=[lda_name, knn_name],
                inline=True
            ),

            dbc.Checklist(
                id="roc-chance-line",
                options=[
                    {"label": "Show chance reference line",
                     "value": "chance"}
                ],
                value=["chance"],
                className="mt-2"
            ),

            dbc.Spinner(
                dcc.Graph(id="roc-graph")
            ),

            html.H5("Observation"),
            html.P(id="roc-observation"),

            html.Small("AUC values closer to 1 indicate better "
                       "ability to distinguish between classes. "
                       "An AUC of 0.50 represents chance-level "
                       "discrimination.")
        ])
    ], className="mt-3"),

    # 5.6 Classification Model Comparison
    dbc.Card([
        dbc.CardHeader(
            html.H5("5.6 Classification Model Comparison",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            html.Label("Select a performance metric:"),

            dbc.Select(
                id="classification-metric",
                options=classification_options,
                value="accuracy"
            ),

            dcc.Graph(id="classification-comparison-graph"),

            html.H5("Classification Results Table"),
            html.Div(id="classification-table"),

            html.H5("Observation"),
            html.P(id="classification-observation"),

            html.H6("Cross-Validation"),

            html.P("Cross-validation evaluates model performance "
                   "across different training and validation "
                   "splits. The mean accuracy describes average "
                   "performance, while the standard deviation "
                   "describes variation across the folds."),

            html.Small("The reported classification cross-validation "
                       "results use five folds. Test accuracy and "
                       "cross-validation accuracy are separate "
                       "performance measurements.")
        ])
    ], className="mt-3"),

    # 5.7 Regression Analysis
    dbc.Card([
        dbc.CardHeader(
            html.H5("5.7 Regression Analysis",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            html.P("The regression model predicts log(1 + freight "
                   "value) using product weight, volume, dimensions, "
                   "and whether the customer is located in Sao Paulo."),

            # Regression Summary
            html.H5("Overall Regression Results"),

            dbc.RadioItems(
                id="regression-summary-view",
                options=[
                    {"label": "All statistics", "value": "all"},
                    {"label": "Model fit", "value": "fit"},
                    {"label": "Overall F-test", "value": "f_test"}
                ],
                value="all",
                inline=True
            ),

            # Regression KPI Cards
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="regression-r2",
                                style={"color": "#277c6a"}
                            ),
                            html.P("R Squared")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="regression-adjusted-r2",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Adjusted R Squared")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="regression-f-stat",
                                style={"color": "#277c6a"}
                            ),
                            html.P("F-statistic")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="regression-f-pvalue",
                                style={"color": "#277c6a"}
                            ),
                            html.P("F-test p-value")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3)

            ], className="g-3 mt-2"),

            html.Div(
                id="regression-summary-table",
                className="mt-3"
            ),

            html.H5("Observation"),
            html.P(id="regression-summary-observation"),

            html.H5("Overall F-test"),

            html.P("H0: All six slope coefficients equal zero."),

            html.P("H1: At least one slope coefficient "
                   "is different from zero."),

            dbc.Badge(
                id="regression-f-decision",
                className="fs-6"
            ),

            html.P(
                id="regression-f-observation",
                className="mt-2"
            ),

            html.Hr(),

            # Regression Coefficients
            html.H5("OLS Regression Coefficients"),

            dbc.RadioItems(
                id="regression-coefficient-view",
                options=[
                    {"label": "Coefficients with confidence intervals",
                     "value": "coefficient"},
                    {"label": "Standard errors",
                     "value": "std_error"},
                    {"label": "t-statistics",
                     "value": "t"}
                ],
                value="coefficient",
                inline=True
            ),

            dbc.Spinner(
                dcc.Graph(id="regression-coefficient-graph")
            ),

            html.H5("Regression Coefficient Table"),
            html.Div(id="regression-coefficient-table"),

            html.H5("Observation"),
            html.P(id="regression-coefficient-observation"),

            html.Small("The coefficients describe the fitted "
                       "relationship on the transformed response "
                       "and standardized predictor scales.")
        ])
    ], className="mt-3"),

    # 5.8 Regularization and VIF
    dbc.Card([
        dbc.CardHeader(
            html.H5("5.8 Regularization and Multicollinearity",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            html.H5("Variance Inflation Factor (VIF)"),

            html.P("VIF measures how strongly a predictor "
                   "is related to the other predictors in "
                   "a regression model."),

            dbc.RadioItems(
                id="model-vif-scale",
                options=[
                    {"label": "Logarithmic scale", "value": "log"},
                    {"label": "Linear scale", "value": "linear"}
                ],
                value="log",
                inline=True
            ),

            dcc.Graph(id="model-vif-graph"),

            html.H5("Observation"),
            html.P(id="model-vif-observation"),

            html.Small("VIF values above 5 or 10 are common "
                       "warning thresholds for multicollinearity."),

            html.Hr(),

            # Regression Model Comparison
            html.H5("Regression Model Comparison"),

            html.P("Compare ordinary least squares with "
                   "Ridge (L2), Lasso (L1), and Elastic Net "
                   "(combined L1 and L2 regularization)."),

            html.Label("Select a performance metric:"),

            dbc.Select(
                id="regression-model-metric",
                options=regression_metric_options,
                value="test_r2"
            ),

            dcc.Graph(id="regression-model-graph"),

            html.H5("Regression Model Results"),
            html.Div(id="regression-model-table"),

            html.H5("Observation"),
            html.P(id="regression-model-observation"),

            html.Hr(),

            # Coefficients Across Regression Models
            html.H5("Regularized Coefficient Comparison"),

            dbc.Checklist(
                id="coefficient-selected-models",
                options=regression_options,
                value=["OLS", "Ridge", "Lasso", "Elastic Net"],
                inline=True
            ),

            dcc.Graph(id="coefficient-comparison-graph"),

            html.H5("Observation"),
            html.P(id="coefficient-comparison-observation"),

            html.Hr(),

            # Regularization Paths
            html.H5("Regularization Paths"),

            html.P("The coefficient paths show how regression "
                   "coefficients change as the regularization "
                   "strength increases."),

            dbc.RadioItems(
                id="regularization-selected-model",
                options=[
                    {"label": "Ridge", "value": "ridge"},
                    {"label": "Lasso", "value": "lasso"}
                ],
                value="ridge",
                inline=True
            ),

            html.Label(
                "Select predictors to display:",
                className="mt-3"
            ),

            dbc.Checklist(
                id="regularization-selected-features",
                options=path_options,
                value=regularization_path["variable"].unique().tolist(),
                inline=True
            ),

            dbc.Spinner(
                dcc.Graph(id="regularization-path-graph")
            ),

            html.H5("Observation"),
            html.P(id="regularization-path-observation"),

            html.Small("Ridge shrinks coefficients through an "
                       "L2 penalty. Lasso uses an L1 penalty "
                       "that can set coefficients exactly to zero. "
                       "Elastic Net combines both penalties, "
                       "but separate Elastic Net paths are not "
                       "provided in the backend results.")
        ])
    ], className="mt-3")

], className="pt-3")


#%% 5.1 Class Balance Callback

@callback(
    Output("model-balance-graph", "figure"),
    Output("model-balance-observation", "children"),
    Input("model-balance-view", "value")
)
def update_class_balance(view):

    data = class_balance.copy()

    # Rename the class column for display
    data = data.rename(columns={
        "class": "Class"
    })

    if view == "orders":

        label = "Number of Orders"
        text_format = "%{y:,}"
        tick_format = ",d"

    else:

        label = "Percentage of Orders (%)"
        text_format = "%{y:.2f}%"
        tick_format = ".2f"

    fig = px.bar(
        data,
        x="Class",
        y=view,
        text=view,
        color="Class",
        title="Classification Class Balance",
        labels={
            "Class": "Order Class",
            view: label
        },
        color_discrete_sequence=[
            "#8ab9ac",
            "#277c6a"
        ]
    )

    fig.update_traces(
        texttemplate=text_format,
        textposition="outside"
    )

    fig.update_yaxes(
        tickformat=tick_format,
        range=[0, data[view].max() * 1.2]
    )

    fig.update_layout(showlegend=False)

    largest = data.loc[data["orders"].idxmax()]

    observation = (
        f"The majority class is {largest['Class']}, "
        f"representing {largest['pct']:.2f}% of orders. "
        f"A classifier that always predicts the majority "
        f"class would achieve approximately "
        f"{largest['pct']:.2f}% accuracy on this dataset."
    )

    return format_model_graph(fig), observation

#%% 5.1 LDA Separation Callback

@callback(
    Output("lda-separation-graph", "figure"),
    Output("lda-accuracy", "children"),
    Output("lda-threshold", "children"),
    Output("lda-cohen", "children"),
    Output("lda-fisher", "children"),
    Output("lda-separation-observation", "children"),
    Input("lda-histogram-scale", "value"),
    Input("lda-reference-lines", "value")
)
def update_lda_separation(scale, reference_lines):

    row = models[
        models["model"] == lda_name
    ].iloc[0]

    # Retrieve class centers and threshold
    low_center = lda_cuts.loc[
        lda_cuts["line"] == "m0 - centre of low value",
        "value"
    ].iloc[0]

    high_center = lda_cuts.loc[
        lda_cuts["line"] == "m1 - centre of high value",
        "value"
    ].iloc[0]

    threshold = lda_cuts.loc[
        lda_cuts["line"] == "threshold - the midpoint",
        "value"
    ].iloc[0]

    # Select histogram normalization
    if scale == "density":

        histnorm = "probability density"
        axis_label = "Probability Density"

    else:

        histnorm = None
        axis_label = "Number of Test Observations"

    fig = px.histogram(
        lda_axis,
        x="projection",
        color="real",
        nbins=75,
        histnorm=histnorm,
        barmode="overlay",
        opacity=0.55,
        title="LDA Projection by Actual Class",
        labels={
            "projection": "LDA Projection",
            "real": "Actual Class"
        },
        color_discrete_map=class_colors
    )

    fig.update_layout(
        yaxis_title=axis_label
    )

    # Add the class centers
    if "centers" in reference_lines:

        fig.add_vline(
            x=low_center,
            line_dash="dot",
            line_color="#2563a6",
            annotation_text=f"Low center: {low_center:.2f}",
            annotation_position="top left"
        )

        fig.add_vline(
            x=high_center,
            line_dash="dot",
            line_color="#277c6a",
            annotation_text=f"High center: {high_center:.2f}",
            annotation_position="top right"
        )

    # Add the classification midpoint
    if "threshold" in reference_lines:

        fig.add_vline(
            x=threshold,
            line_dash="dash",
            line_color="#d97706",
            annotation_text=f"Threshold: {threshold:.2f}",
            annotation_position="bottom right"
        )

    fig.update_xaxes(tickformat=".2f")
    fig.update_yaxes(tickformat=".2f")

    observation = (
        f"The projected low-value class is centered at "
        f"{low_center:.2f}, while the high-value class is "
        f"centered at {high_center:.2f}. The midpoint "
        f"threshold is {threshold:.2f}. "
        f"The distributions overlap, so perfect separation "
        f"is not achieved. The reported test accuracy "
        f"is {row['accuracy'] * 100:.2f}%."
    )

    return (
        format_model_graph(fig, 500),
        f"{row['accuracy'] * 100:.2f}%",
        f"{threshold:.2f}",
        f"{row['cohen_d']:.2f}",
        f"{row['fisher']:.2f}",
        observation
    )


#%% 5.1 LDA Feature Weights Callback

@callback(
    Output("lda-weights-graph", "figure"),
    Output("lda-weights-observation", "children"),
    Input("lda-weight-view", "value")
)
def update_lda_weights(view):

    data = lda_weights.copy()

    if view != "all":

        data = data[
            data["pushes_towards"] == view
        ]

    data = data.sort_values(
        "weight",
        ascending=True
    )

    fig = px.bar(
        data,
        x="weight",
        y="variable",
        color="pushes_towards",
        text="weight",
        orientation="h",
        title="LDA Discriminant Feature Weights",
        labels={
            "weight": "LDA Weight",
            "variable": "Feature",
            "pushes_towards": "Direction"
        },
        color_discrete_map=class_colors
    )

    fig.update_traces(
        texttemplate="%{x:.2f}",
        textposition="outside",
        cliponaxis=False
    )

    fig.add_vline(
        x=0,
        line_color="black"
    )

    fig.update_xaxes(tickformat=".2f")

    largest = data.loc[
        data["weight"].abs().idxmax()
    ]

    observation = (
        f"{largest['variable']} has the largest "
        f"absolute weight among the displayed features "
        f"({largest['weight']:.2f}), contributing "
        f"toward the {largest['pushes_towards']} direction. "
        f"Positive and negative weights represent "
        f"opposite directions on the discriminant axis."
    )

    return format_model_graph(fig, 550), observation


#%% 5.2 KNN Classification Callback

@callback(
    Output("knn-search-graph", "figure"),
    Output("knn-k-value", "children"),
    Output("knn-search-accuracy", "children"),
    Output("knn-search-error", "children"),
    Output("knn-final-accuracy", "children"),
    Output("knn-search-observation", "children"),
    Input("knn-search-view", "value"),
    Input("knn-selected-k", "value")
)
def update_knn_search(view, selected_k):

    data = knn_k_search.copy()

    data = data.sort_values("k")

    # Select the requested k
    selected = data[
        data["k"] == selected_k
    ].iloc[0]

    # Find the best search accuracy
    best = data.loc[
        data["accuracy"].idxmax()
    ]

    best_k = int(best["k"])

    # Retrieve final KNN results
    final = models[
        models["model"] == knn_name
    ].iloc[0]

    # Convert proportions to percentages
    data["Percentage"] = data[view] * 100

    if view == "accuracy":
        label = "Cross-Validation Accuracy (%)"

    else:
        label = "Cross-Validation Error Rate (%)"

    fig = px.line(
        data,
        x="k",
        y="Percentage",
        markers=True,
        title=f"KNN Search: {label}",
        labels={
            "k": "Number of Neighbors (k)",
            "Percentage": label
        },
        color_discrete_sequence=["#277c6a"]
    )

    # Highlight the selected k
    fig.add_trace(
        go.Scatter(
            x=[selected_k],
            y=[selected[view] * 100],
            mode="markers",
            name="Selected k",
            marker=dict(
                color="#d97706",
                size=12
            )
        )
    )

    # Show the best k
    fig.add_vline(
        x=best_k,
        line_dash="dash",
        line_color="#2563a6",
        annotation_text=f"Best k = {best_k}"
    )

    fig.update_xaxes(dtick=2)
    fig.update_yaxes(tickformat=".2f")

    observation = (
        f"At k = {selected_k}, the search accuracy is "
        f"{selected['accuracy'] * 100:.2f}% and the "
        f"error rate is {selected['error_rate'] * 100:.2f}%. "
        f"The best search accuracy is "
        f"{best['accuracy'] * 100:.2f}% at k = {best_k}. "
        f"The final distance-weighted KNN model achieved "
        f"{final['accuracy'] * 100:.2f}% test accuracy."
    )

    return (
        format_model_graph(fig),
        str(selected_k),
        f"{selected['accuracy'] * 100:.2f}%",
        f"{selected['error_rate'] * 100:.2f}%",
        f"{final['accuracy'] * 100:.2f}%",
        observation
    )


#%% Confusion Matrix Function

def create_confusion_matrix(model, view):

    data = confusion[
        confusion["model"] == model
    ].copy()

    # Reshape results into actual by predicted classes
    matrix = data.pivot(
        index="real",
        columns="predicted",
        values=view
    )

    matrix = matrix.reindex(
        index=["real low", "real high"],
        columns=["pred low", "pred high"]
    )

    matrix.index = [
        "Actual Low",
        "Actual High"
    ]

    matrix.columns = [
        "Predicted Low",
        "Predicted High"
    ]

    if view == "n":

        text_format = ",.0f"
        color_label = "Count"
        color_max = matrix.max().max()

    else:

        text_format = ".2f"
        color_label = "Percentage (%)"
        color_max = 100

    fig = px.imshow(
        matrix,
        text_auto=text_format,
        color_continuous_scale="Teal",
        zmin=0,
        zmax=color_max,
        aspect="auto",
        title=f"{model}: Confusion Matrix",
        labels={
            "x": "Predicted Class",
            "y": "Actual Class",
            "color": color_label
        }
    )

    if view == "pct_of_real":

        fig.update_traces(
            texttemplate="%{z:.2f}%"
        )

    # Retrieve the four confusion matrix counts
    true_low = data.loc[
        (data["real"] == "real low") &
        (data["predicted"] == "pred low"),
        "n"
    ].iloc[0]

    false_high = data.loc[
        (data["real"] == "real low") &
        (data["predicted"] == "pred high"),
        "n"
    ].iloc[0]

    false_low = data.loc[
        (data["real"] == "real high") &
        (data["predicted"] == "pred low"),
        "n"
    ].iloc[0]

    true_high = data.loc[
        (data["real"] == "real high") &
        (data["predicted"] == "pred high"),
        "n"
    ].iloc[0]

    total = data["n"].sum()

    correct = true_low + true_high

    accuracy = correct / total * 100

    observation = (
        f"{model} correctly classified {correct:,} of "
        f"{total:,} test observations "
        f"({accuracy:.2f}% accuracy). "
        f"{false_high:,} low-value observations were "
        f"incorrectly classified as high-value, while "
        f"{false_low:,} high-value observations were "
        f"incorrectly classified as low-value."
    )

    return format_model_graph(fig), observation


#%% 5.3 LDA Confusion Matrix Callback

@callback(
    Output("lda-confusion-graph", "figure"),
    Output("lda-confusion-observation", "children"),
    Input("lda-confusion-view", "value")
)
def update_lda_confusion(view):

    return create_confusion_matrix(
        lda_name,
        view
    )


#%% 5.4 KNN Confusion Matrix Callback

@callback(
    Output("knn-confusion-graph", "figure"),
    Output("knn-confusion-observation", "children"),
    Input("knn-confusion-view", "value")
)
def update_knn_confusion(view):

    return create_confusion_matrix(
        knn_name,
        view
    )


#%% 5.5 ROC Curves Callback

@callback(
    Output("roc-graph", "figure"),
    Output("roc-observation", "children"),
    Input("roc-selected-models", "value"),
    Input("roc-chance-line", "value")
)
def update_roc_graph(selected_models, reference_line):

    fig = go.Figure()

    if not selected_models:

        fig.add_annotation(
            text="Select at least one classification model.",
            showarrow=False
        )

        fig.update_layout(
            title="Receiver Operating Characteristic Curves",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate"
        )

        return (
            format_model_graph(fig),
            "Select a model to compare its ROC curve."
        )

    # Add a ROC curve for each selected model
    for model in selected_models:

        data = roc[
            roc["model"] == model
        ].copy()

        auc = models.loc[
            models["model"] == model,
            "auc"
        ].iloc[0]

        fig.add_trace(
            go.Scatter(
                x=data["fpr"],
                y=data["tpr"],
                mode="lines",
                name=f"{model} (AUC = {auc:.2f})",
                line=dict(
                    color=model_colors[model],
                    width=3
                ),
                hovertemplate="False positive rate: "
                              "%{x:.2f}<br>"
                              "True positive rate: "
                              "%{y:.2f}<extra></extra>"
            )
        )

    # Add the chance reference line
    if "chance" in reference_line:

        fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Chance (AUC = 0.50)",
                line=dict(
                    color="gray",
                    dash="dash"
                )
            )
        )

    fig.update_layout(
        title="Receiver Operating Characteristic Curves",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate"
    )

    fig.update_xaxes(
        range=[0, 1],
        tickformat=".2f"
    )

    fig.update_yaxes(
        range=[0, 1.02],
        tickformat=".2f"
    )

    # Find the highest AUC among selected models
    comparison = models[
        models["model"].isin(selected_models)
    ]

    best = comparison.loc[
        comparison["auc"].idxmax()
    ]

    if len(selected_models) > 1:

        observation = (
            f"{best['model']} has the highest reported "
            f"AUC at {best['auc']:.2f}, indicating better "
            f"discrimination between the two classes "
            f"than the other displayed model."
        )

    else:

        observation = (
            f"{best['model']} has an AUC of "
            f"{best['auc']:.2f}. An AUC above 0.50 "
            f"indicates better discrimination than chance."
        )

    return format_model_graph(fig, 500), observation


#%% 5.6 Classification Model Comparison Callback

@callback(
    Output("classification-comparison-graph", "figure"),
    Output("classification-table", "children"),
    Output("classification-observation", "children"),
    Input("classification-metric", "value")
)
def update_classification_comparison(metric):

    data = models.copy()

    label = classification_metrics[metric]

    # Display selected proportion metrics as percentages
    percentage_metrics = [
        "accuracy",
        "base_rate",
        "lift",
        "cv_mean",
        "cv_sd"
    ]

    if metric in percentage_metrics:

        data["Result"] = data[metric] * 100

        if metric in ["lift", "cv_sd"]:
            axis_label = label + " (Percentage Points)"
            text_format = "%{y:.2f}"

        else:
            axis_label = label + " (%)"
            text_format = "%{y:.2f}%"

    else:

        data["Result"] = data[metric]
        axis_label = label
        text_format = "%{y:.2f}"

    fig = px.bar(
        data,
        x="model",
        y="Result",
        text="Result",
        color="model",
        title=f"Classification Comparison: {label}",
        labels={
            "model": "Classification Model",
            "Result": axis_label
        },
        color_discrete_map=model_colors
    )

    fig.update_traces(
        texttemplate=text_format,
        textposition="outside"
    )

    fig.update_yaxes(
        tickformat=".2f",
        range=[0, max(data["Result"].max() * 1.2, 0.01)]
    )

    fig.update_layout(showlegend=False)

    # Create the complete model comparison table
    table_data = data[
        [
            "model",
            "accuracy",
            "auc",
            "base_rate",
            "lift",
            "cv_mean",
            "cv_sd",
            "precision_low",
            "recall_low",
            "f1_low",
            "precision_high",
            "recall_high",
            "f1_high"
        ]
    ].copy()

    for column in ["accuracy", "base_rate", "cv_mean"]:

        table_data[column] = table_data[column].apply(
            lambda x: f"{x * 100:.2f}%"
        )

    for column in ["lift", "cv_sd"]:

        table_data[column] = table_data[column].apply(
            lambda x: f"{x * 100:.2f}"
        )

    for column in [
        "auc",
        "precision_low",
        "recall_low",
        "f1_low",
        "precision_high",
        "recall_high",
        "f1_high"
    ]:

        table_data[column] = table_data[column].apply(
            format_model_number
        )

    table_data.columns = [
        "Model",
        "Accuracy",
        "AUC",
        "Baseline",
        "Lift (pp)",
        "CV Mean",
        "CV SD (pp)",
        "Precision Low",
        "Recall Low",
        "F1 Low",
        "Precision High",
        "Recall High",
        "F1 High"
    ]

    table = dbc.Table.from_dataframe(
        table_data,
        striped=True,
        bordered=True,
        hover=True,
        index=False,
        responsive=True
    )

    # A smaller CV standard deviation means less variation
    if metric == "cv_sd":

        best = data.loc[
            data["Result"].idxmin()
        ]

        observation = (
            f"{best['model']} has the smaller "
            f"cross-validation standard deviation "
            f"({best['Result']:.2f} percentage points), "
            f"indicating less variation across folds."
        )

    elif data["Result"].nunique() == 1:

        observation = (
            f"Both models have the same reported "
            f"{label.lower()}."
        )

    else:

        best = data.loc[
            data["Result"].idxmax()
        ]

        other = data.loc[
            data["Result"].idxmin()
        ]

        observation = (
            f"{best['model']} has the higher "
            f"{label.lower()} at "
            f"{best['Result']:.2f}, compared with "
            f"{other['Result']:.2f} for "
            f"{other['model']}. "
            f"The values are displayed in {axis_label}."
        )

    return format_model_graph(fig), table, observation


#%% 5.7 Regression Summary Callback

@callback(
    Output("regression-summary-table", "children"),
    Output("regression-r2", "children"),
    Output("regression-adjusted-r2", "children"),
    Output("regression-f-stat", "children"),
    Output("regression-f-pvalue", "children"),
    Output("regression-summary-observation", "children"),
    Output("regression-f-decision", "children"),
    Output("regression-f-decision", "color"),
    Output("regression-f-observation", "children"),
    Input("regression-summary-view", "value")
)
def update_regression_summary(view):

    # Retrieve the backend regression statistics
    r2 = regression.loc[
        regression["measure"] == "R squared",
        "value"
    ].iloc[0]

    adjusted_r2 = regression.loc[
        regression["measure"] == "adjusted R squared",
        "value"
    ].iloc[0]

    f_stat = regression.loc[
        regression["measure"] == "F statistic",
        "value"
    ].iloc[0]

    p_value = regression.loc[
        regression["measure"] == "p value",
        "value"
    ].iloc[0]

    df_model = regression.loc[
        regression["measure"] == "df model",
        "value"
    ].iloc[0]

    df_residuals = regression.loc[
        regression["measure"] == "df residuals",
        "value"
    ].iloc[0]

    # Select the requested summary statistics
    data = regression.copy()

    if view == "fit":

        data = data[
            data["measure"].isin([
                "observations",
                "R squared",
                "adjusted R squared",
                "residual standard error",
                "AIC",
                "BIC",
                "condition number"
            ])
        ]

    elif view == "f_test":

        data = data[
            data["measure"].isin([
                "F statistic",
                "p value",
                "df model",
                "df residuals"
            ])
        ]

    # Create the summary table
    data = data.copy()

    data["Result"] = data["value"].apply(
        format_model_number
    )

    for index, row in data.iterrows():

        if row["measure"] == "p value":

            data.loc[index, "Result"] = format_model_pvalue(
                row["value"]
            )

        elif row["measure"] in [
            "observations",
            "df model",
            "df residuals"
        ]:

            data.loc[index, "Result"] = f"{row['value']:,.0f}"

    table_data = data[
        ["measure", "Result"]
    ].copy()

    table_data.columns = [
        "Statistic",
        "Result"
    ]

    table = dbc.Table.from_dataframe(
        table_data,
        striped=True,
        bordered=True,
        hover=True,
        index=False,
        responsive=True
    )

    # Interpret model fit
    observation = (
        f"The training R squared is {r2:.2f}, "
        f"meaning approximately {r2 * 100:.2f}% "
        f"of the variation in log-transformed freight "
        f"value is explained by the fitted model. "
        f"The adjusted R squared is {adjusted_r2:.2f}."
    )

    # Overall F-test decision
    if p_value < 0.05:

        decision = "Reject H0"
        color = "success"

        conclusion = (
            "There is sufficient evidence that at "
            "least one slope coefficient differs from zero."
        )

    else:

        decision = "Fail to reject H0"
        color = "secondary"

        conclusion = (
            "There is insufficient evidence that "
            "any slope coefficient differs from zero."
        )

    f_observation = (
        f"The overall F-test has an F-statistic of "
        f"{f_stat:,.2f}, with "
        f"{df_model:.0f} numerator degrees of freedom "
        f"and {df_residuals:,.0f} denominator degrees "
        f"of freedom. The reported p-value is "
        f"{format_model_pvalue(p_value)}. "
        f"At the 0.05 significance level, we "
        f"{decision.lower()}. {conclusion}"
    )

    return (
        table,
        f"{r2:.2f}",
        f"{adjusted_r2:.2f}",
        f"{f_stat:,.2f}",
        format_model_pvalue(p_value),
        observation,
        decision,
        color,
        f_observation
    )


#%% 5.7 Regression Coefficients Callback

@callback(
    Output("regression-coefficient-graph", "figure"),
    Output("regression-coefficient-table", "children"),
    Output("regression-coefficient-observation", "children"),
    Input("regression-coefficient-view", "value")
)
def update_regression_coefficients(view):

    data = regression_coefficients.copy()

    if view == "coefficient":

        label = "OLS Coefficient"

        # Confidence interval distances from the coefficient
        data["upper_error"] = (
            data["ci_high"] - data["coefficient"]
        )

        data["lower_error"] = (
            data["coefficient"] - data["ci_low"]
        )

        fig = px.scatter(
            data,
            x="coefficient",
            y="variable",
            error_x="upper_error",
            error_x_minus="lower_error",
            title="OLS Coefficients with Confidence Intervals",
            labels={
                "coefficient": label,
                "variable": "Predictor"
            },
            color_discrete_sequence=["#277c6a"]
        )

        fig.update_traces(
            marker=dict(size=10),
            hovertemplate="%{y}<br>"
                          "Coefficient: "
                          "%{x:.2f}<extra></extra>"
        )

    else:

        if view == "std_error":
            label = "Standard Error"

        else:
            label = "t-statistic"

        fig = px.bar(
            data,
            x=view,
            y="variable",
            text=view,
            orientation="h",
            title=f"Regression {label} by Predictor",
            labels={
                view: label,
                "variable": "Predictor"
            },
            color_discrete_sequence=["#277c6a"]
        )

        fig.update_traces(
            texttemplate="%{x:.2f}",
            textposition="outside",
            cliponaxis=False
        )

    fig.add_vline(
        x=0,
        line_color="gray",
        line_dash="dash"
    )

    fig.update_xaxes(tickformat=".2f")

    # Create the regression coefficient table
    table_data = data[
        [
            "variable",
            "coefficient",
            "std_error",
            "t",
            "p_value",
            "ci_low",
            "ci_high"
        ]
    ].copy()

    for column in [
        "coefficient",
        "std_error",
        "t",
        "ci_low",
        "ci_high"
    ]:

        table_data[column] = table_data[column].apply(
            format_model_number
        )

    table_data["p_value"] = table_data["p_value"].apply(
        format_model_pvalue
    )

    table_data.columns = [
        "Predictor",
        "Coefficient",
        "Std. Error",
        "t-statistic",
        "p-value",
        "CI Lower",
        "CI Upper"
    ]

    table = dbc.Table.from_dataframe(
        table_data,
        striped=True,
        bordered=True,
        hover=True,
        index=False,
        responsive=True
    )

    # Create the observation
    largest = data.loc[
        data[view].abs().idxmax()
    ]

    observation = (
        f"{largest['variable']} has the largest absolute "
        f"{label.lower()} among the displayed predictors "
        f"({largest[view]:.2f}). "
        f"Individual regression coefficients should be "
        f"interpreted carefully because several predictors "
        f"have substantial multicollinearity."
    )

    return format_model_graph(fig), table, observation


#%% 5.8 Variance Inflation Factor Callback

@callback(
    Output("model-vif-graph", "figure"),
    Output("model-vif-observation", "children"),
    Input("model-vif-scale", "value")
)
def update_vif_graph(scale):

    data = regression_coefficients.copy()

    data = data.sort_values(
        "vif",
        ascending=True
    )

    fig = px.bar(
        data,
        x="vif",
        y="variable",
        color="flag",
        text="vif",
        orientation="h",
        log_x=(scale == "log"),
        title="Variance Inflation Factor by Predictor",
        labels={
            "vif": "Variance Inflation Factor",
            "variable": "Predictor",
            "flag": "Backend Assessment"
        },
        color_discrete_map={
            "fine": "#277c6a",
            "severe": "#b34c42"
        }
    )

    # Use a dot plot on the logarithmic scale
    if scale == "log":

        fig = px.scatter(
            data,
            x="vif",
            y="variable",
            color="flag",
            text="vif",
            log_x=True,
            title="Variance Inflation Factor by Predictor",
            labels={
                "vif": "Variance Inflation Factor",
                "variable": "Predictor",
                "flag": "Backend Assessment"
            },
            color_discrete_map={
                "fine": "#277c6a",
                "severe": "#b34c42"
            }
        )

        fig.update_traces(
            texttemplate="%{x:,.2f}",
            textposition="middle right",
            marker=dict(size=11),
            cliponaxis=False
        )

    else:

        fig.update_traces(
            texttemplate="%{x:,.2f}",
            textposition="outside",
            cliponaxis=False
        )

    fig.add_vline(
        x=5,
        line_dash="dash",
        line_color="#d97706"
    )

    fig.add_vline(
        x=10,
        line_dash="dot",
        line_color="#b34c42"
    )

    fig.update_xaxes(tickformat=",.2f")

    highest = data.loc[data["vif"].idxmax()]

    severe_count = (
        data["vif"] > 10
    ).sum()

    observation = (
        f"{highest['variable']} has the highest VIF "
        f"at {highest['vif']:,.2f}. "
        f"{severe_count} of {len(data)} predictors "
        f"have VIF values above 10. "
        f"High multicollinearity can make individual "
        f"coefficient estimates unstable, even when "
        f"overall predictive performance remains useful."
    )

    return format_model_graph(fig, 500), observation


#%% 5.8 Regression Model Comparison Callback

@callback(
    Output("regression-model-graph", "figure"),
    Output("regression-model-table", "children"),
    Output("regression-model-observation", "children"),
    Input("regression-model-metric", "value")
)
def update_regression_model_comparison(metric):

    data = regression_models.copy()

    label = regression_metrics[metric]

    fig = px.bar(
        data,
        x="model",
        y=metric,
        color="model",
        text=metric,
        title=f"Regression Model Comparison: {label}",
        labels={
            "model": "Regression Model",
            metric: label
        },
        color_discrete_map=regression_colors
    )

    if metric == "n_nonzero":

        fig.update_traces(
            texttemplate="%{y:.0f}",
            textposition="outside"
        )

        fig.update_yaxes(tickformat=",d")

    else:

        fig.update_traces(
            texttemplate="%{y:.2f}",
            textposition="outside"
        )

        fig.update_yaxes(tickformat=".2f")

    fig.update_yaxes(
        range=[
            min(0, data[metric].min() * 1.2),
            data[metric].max() * 1.2
        ]
    )

    fig.update_layout(showlegend=False)

    # Create the regression comparison table
    table_data = data[
        [
            "model",
            "lambda",
            "train_r2",
            "test_r2",
            "test_mse",
            "n_nonzero"
        ]
    ].copy()

    # Use scientific notation for small regularization strengths
    table_data["lambda"] = table_data["lambda"].apply(
        lambda x: f"{x:.2e}" if pd.notna(x) else "N/A"
    )

    for column in [
        "train_r2",
        "test_r2",
        "test_mse"
    ]:

        table_data[column] = table_data[column].apply(
            format_model_number
        )

    table_data["n_nonzero"] = table_data["n_nonzero"].apply(
        lambda x: f"{x:.0f}"
    )

    table_data.columns = [
        "Model",
        "Lambda",
        "Train R Squared",
        "Test R Squared",
        "Test MSE",
        "Nonzero Coefficients"
    ]

    table = dbc.Table.from_dataframe(
        table_data,
        striped=True,
        bordered=True,
        hover=True,
        index=False,
        responsive=True
    )

    # Smaller error is preferred
    if metric == "test_mse":

        best = data.loc[data[metric].idxmin()]

        observation = (
            f"{best['model']} has the lowest reported "
            f"testing mean squared error at "
            f"{best[metric]:.2f}. Smaller MSE values "
            f"indicate smaller squared prediction errors."
        )

    # Fewer coefficients indicate a simpler model
    elif metric == "n_nonzero":

        simplest = data.loc[data[metric].idxmin()]

        observation = (
            f"{simplest['model']} uses the fewest nonzero "
            f"coefficients ({simplest[metric]:.0f}). "
            f"This demonstrates how regularization can "
            f"produce a simpler model, although fewer "
            f"predictors do not necessarily improve accuracy."
        )

    # Higher R squared is preferred
    else:

        best = data.loc[data[metric].idxmax()]

        observation = (
            f"{best['model']} has the highest reported "
            f"{label.lower()} at {best[metric]:.2f}. "
            f"The regression models have similar R squared "
            f"values, so regularization and model simplicity "
            f"are also important considerations."
        )

    return format_model_graph(fig), table, observation


#%% 5.8 Regularized Coefficient Comparison Callback

@callback(
    Output("coefficient-comparison-graph", "figure"),
    Output("coefficient-comparison-observation", "children"),
    Input("coefficient-selected-models", "value")
)
def update_coefficient_comparison(selected_models):

    fig = go.Figure()

    if not selected_models:

        fig.add_annotation(
            text="Select at least one regression model.",
            showarrow=False
        )

        return (
            format_model_graph(fig),
            "Select a model to display its coefficients."
        )

    data = regression_coefficients.copy()

    # Add the selected regression models
    for model in selected_models:

        fig.add_trace(
            go.Bar(
                x=data["variable"],
                y=data[model],
                name=model,
                marker_color=regression_colors[model],
                hovertemplate="%{x}<br>"
                              "Coefficient: "
                              "%{y:.2f}<extra></extra>"
            )
        )

    fig.update_layout(
        title="Regression Coefficients Across Models",
        xaxis_title="Predictor",
        yaxis_title="Coefficient",
        barmode="group"
    )

    fig.add_hline(
        y=0,
        line_color="gray"
    )

    fig.update_xaxes(
        tickangle=-25,
        automargin=True
    )

    fig.update_yaxes(tickformat=".2f")

    observation = (
        "Regularization changes the magnitude of "
        "regression coefficients and can reduce the "
        "influence of strongly correlated predictors."
    )

    if "Lasso" in selected_models:

        zero_features = data.loc[
            data["Lasso"] == 0,
            "variable"
        ].tolist()

        if zero_features:

            observation += (
                " Lasso sets the coefficient of "
                + ", ".join(zero_features)
                + " to zero, demonstrating feature selection."
            )

    return format_model_graph(fig, 500), observation


#%% 5.8 Regularization Paths Callback

@callback(
    Output("regularization-path-graph", "figure"),
    Output("regularization-path-observation", "children"),
    Input("regularization-selected-model", "value"),
    Input("regularization-selected-features", "value")
)
def update_regularization_path(model, selected_features):

    # Select the regularization model and predictors
    data = regularization_path[
        (regularization_path["model"] == model) &
        (regularization_path["variable"].isin(selected_features))
    ].copy()

    if data.empty:

        fig = go.Figure()

        fig.add_annotation(
            text="Select at least one predictor.",
            showarrow=False
        )

        return (
            format_model_graph(fig),
            "Select predictors to display their "
            "regularization paths."
        )

    data = data.sort_values("alpha")

    fig = px.line(
        data,
        x="alpha",
        y="coefficient",
        color="variable",
        log_x=True,
        title=f"{model.title()} Regularization Paths",
        labels={
            "alpha": "Regularization Strength (Lambda)",
            "coefficient": "Coefficient",
            "variable": "Predictor"
        }
    )

    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="gray"
    )

    fig.update_traces(
        line=dict(width=2),
        hovertemplate="Lambda: %{x:.2e}<br>"
                      "Coefficient: %{y:.2f}"
                      "<extra>%{fullData.name}</extra>"
    )

    fig.update_yaxes(tickformat=".2f")

    # Compare the coefficients at the largest lambda
    final_alpha = data["alpha"].max()

    final_data = data[
        data["alpha"] == final_alpha
    ]

    zero_count = (
        final_data["coefficient"] == 0
    ).sum()

    if model == "ridge":

        observation = (
            "Ridge applies an L2 penalty that "
            "shrinks coefficient magnitudes as the "
            "regularization strength increases. "
            "Unlike Lasso, Ridge does not generally "
            "perform exact feature selection."
        )

    else:

        observation = (
            "Lasso applies an L1 penalty that can "
            "shrink coefficients exactly to zero. "
            f"At the largest displayed regularization "
            f"strength, {zero_count} of "
            f"{len(final_data)} selected coefficients "
            f"are zero."
        )

    return format_model_graph(fig, 500), observation