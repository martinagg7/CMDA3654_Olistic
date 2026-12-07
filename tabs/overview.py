#%% Imports
from dash import html, dcc, Input, Output, callback
import dash_bootstrap_components as dbc
import plotly.express as px

from data_loader import cleaning, missing, columns
from data_loader import categorical_levels, orders, customers


#%% Overview Statistics
rows_after_joins = cleaning.loc[0, "n_rows"]
null_rows_removed = cleaning.loc[1, "n_removed"]
impossible_rows_removed = cleaning.loc[3, "n_removed"]
final_rows = cleaning.loc[3, "n_rows"]


#%% Overview Figures
cleaning_fig = px.funnel(
    cleaning,
    x="n_rows",
    y="step",
    title="Data Cleaning Process",
    labels={"n_rows": "Number of Rows",
            "step": "Cleaning Step"},
    color_discrete_sequence=["#277c6a"],
    template="plotly_white"
)

cleaning_fig.update_traces(
    texttemplate="%{value:,}",
    textposition="inside",
    hovertemplate="%{y}<br>Rows remaining: %{value:,}<extra></extra>"
)

cleaning_fig.update_layout(
    height=300,
    margin=dict(l=20, r=20, t=50, b=40),
    xaxis_title="Number of Rows Remaining",
    yaxis_title="Cleaning Step"
)

cleaning_fig.update_xaxes(showgrid=True, showticklabels=False)


#%% Overview
overview_layout = html.Div([
    html.H2("Olist E-Commerce Dataset Analysis"),
    html.P("Kate Pierce (Front End) and Martina Garcia (Back End)"),

    html.H4("About the Dataset"),
    html.P("Olist is a Brazilian e-commerce company that connects small businesses to "
           "online marketplaces. The public dataset contains real, anonymized orders "
           "placed between 2016 and 2018, including product details, pricing, payment "
           "method, customer location, and shipping status."),

    html.H4("About the Project"),
    html.P("We explore the Olist data through visualizations and apply data analytics "
           "techniques to better understand customers and orders."),

    # KPI Cards
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H3(f"{rows_after_joins:,}",
                            style={"color": "#277c6a"}),
                    html.P("Rows after joins"),
                ])
            ], className="h-100")
        ], xs=12, sm=6, lg=3),

        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H3(f"{null_rows_removed:,}",
                            style={"color": "#277c6a"}),
                    html.P("Null rows removed"),
                ])
            ], className="h-100")
        ], xs=12, sm=6, lg=3),

        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H3(f"{impossible_rows_removed:,}",
                            style={"color": "#277c6a"}),
                    html.P("Impossible values removed"),
                ])
            ], className="h-100")
        ], xs=12, sm=6, lg=3),

        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H3(f"{final_rows:,}",
                            style={"color": "#277c6a"}),
                    html.P("Final rows kept"),
                ])
            ], className="h-100")
        ], xs=12, sm=6, lg=3),
    ], className="g-3"),

    # 1.1 Cleaning Funnel
    dbc.Card([
        dbc.CardHeader(
            html.H5("1.1 What was removed, step by step",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            dbc.RadioItems(
                id="cleaning-view",
                options=[
                    {"label": "Rows remaining", "value": "n_rows"},
                    {"label": "Rows removed", "value": "n_removed"},
                ],
                value="n_rows",
                inline=True
            ),

            dcc.Graph(id="cleaning-graph", figure=cleaning_fig),

            html.H5("Observation"),
            html.P("Most observations were retained during data cleaning. "
                   "Missing values accounted for the majority of removed rows, "
                   "while only eight rows were removed for impossible values. "
                   "No duplicate rows were removed."),
        ])
    ], className="mt-3"),

    # 1.2 Missing Values
    dbc.Card([
        dbc.CardHeader(
            html.H5("1.2 Missing values before cleaning",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            dbc.RadioItems(
                id="missing-view",
                options=[
                    {"label": "Percentage", "value": "pct_missing"},
                    {"label": "Count", "value": "n_missing"},
                ],
                value="pct_missing",
                inline=True
            ),

            dcc.Graph(id="missing-graph"),

            html.H5("Observation"),
            html.P("Product category and product description length had the "
                   "highest percentages of missing values at 1.39% each. "
                   "All variables were below the 5% reference threshold. "
                   "Rows containing missing values were removed during "
                   "data cleaning."),
        ])
    ], className="mt-3"),

    # 1.3 Column Dictionary and Dataset Preview
    dbc.Card([
        dbc.CardHeader(
            html.H5("1.3 The two datasets and their columns",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            html.Label("Select a dataset:"),

            dbc.Select(
                id="dataset-view",
                options=[
                    {"label": "Orders", "value": "orders"},
                    {"label": "Customers", "value": "customers"},
                ],
                value="orders"
            ),

            html.Div(id="dataset-description", className="mt-3"),

            # Cleaned Dataset Preview
            html.H5("Cleaned Dataset Preview", className="mt-3"),
            html.P("First five rows of the selected dataset."),

            html.Div(id="dataset-preview"),

            # Column Dictionary
            html.H5("Column Dictionary", className="mt-3"),

            html.Div(
                id="column-table",
                style={"maxHeight": "350px", "overflowY": "auto"}
            ),

            # Interactive Observation
            html.H5("Observation", className="mt-3"),
            html.P(id="dataset-observation"),
        ])
    ], className="mt-3"),

    # 1.4 Sources of Bias
    dbc.Card([
        dbc.CardHeader(
            html.H5("1.4 Sources of bias",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            html.H5("Dominant Categories"),

            html.Div(id="bias-table"),

            html.Label("Select a categorical feature:"),

            dbc.Select(
                id="bias-view",
                options=[
                    {"label": "Product Category",
                     "value": "product_category_name"},
                    {"label": "Customer State",
                     "value": "customer_state"},
                    {"label": "Payment Type",
                     "value": "payment_type"},
                ],
                value="customer_state"
            ),

            dcc.Graph(id="bias-graph"),

            html.H5("Observation"),
            html.P("The dataset is not evenly distributed across categories. "
                   "Sao Paulo accounts for 42.17% of order lines, while "
                   "credit cards account for 76.37%. These imbalances "
                   "may influence the analytical results."),

            html.H5("Randomization"),
            html.P("The classification models use a shuffled and stratified "
                   "train/test split, with 75% of observations used for "
                   "training and 25% for testing. A random state of 42 "
                   "is used for reproducibility."),

            html.P("Only delivered orders are included in the cleaned "
                   "dataset, which may introduce selection bias."),
        ])
    ], className="mt-3"),

], className="pt-3")


#%% Overview Callbacks

# 1.1 Cleaning Funnel
@callback(
    Output("cleaning-graph", "figure"),
    Input("cleaning-view", "value")
)
def update_cleaning_graph(selected_view):

    if selected_view == "n_rows":
        fig = cleaning_fig

    else:
        fig = px.bar(
            cleaning,
            x="n_removed",
            y="step",
            orientation="h",
            title="Rows Removed at Each Step",
            labels={"n_removed": "Number of Rows Removed",
                    "step": "Cleaning Step"},
            color_discrete_sequence=["#277c6a"],
            template="plotly_white",
            text="n_removed"
        )

        fig.update_traces(
            texttemplate="%{x:,}",
            textposition="outside",
            hovertemplate="%{y}<br>Rows removed: %{x:,}<extra></extra>"
        )

        fig.update_layout(
            height=300,
            margin=dict(l=20, r=40, t=50, b=40),
            yaxis=dict(autorange="reversed")
        )

        fig.update_xaxes(
            showgrid=True,
            tickformat=",d",
            range=[0, cleaning["n_removed"].max() * 1.15]
        )

    return fig


# 1.2 Missing Values
@callback(
    Output("missing-graph", "figure"),
    Input("missing-view", "value")
)
def update_missing_graph(selected_view):

    if selected_view == "pct_missing":
        axis_label = "Percentage of Missing Values (%)"

    else:
        axis_label = "Number of Missing Values"

    fig = px.bar(
        missing,
        x=selected_view,
        y="column",
        orientation="h",
        title="Missing Values by Feature",
        labels={selected_view: axis_label,
                "column": "Feature"},
        color_discrete_sequence=["#277c6a"],
        template="plotly_white",
        text=selected_view
    )

    if selected_view == "pct_missing":

        fig.update_traces(
            texttemplate="%{x:.2f}%",
            textposition="outside",
            hovertemplate="%{y}<br>Missing: %{x:.2f}%<extra></extra>"
        )

        fig.add_vline(
            x=5,
            line_dash="dash",
            line_color="#b34c42",
            annotation_text="5% threshold",
            annotation_position="top left"
        )

        fig.update_xaxes(
            range=[0, 5.5],
            tickformat=".2f"
        )

    else:

        fig.update_traces(
            texttemplate="%{x:,}",
            textposition="outside",
            hovertemplate="%{y}<br>Missing: %{x:,}<extra></extra>"
        )

        fig.update_xaxes(
            range=[0, missing["n_missing"].max() * 1.15],
            tickformat=",d"
        )

    fig.update_layout(
        height=400,
        margin=dict(l=20, r=40, t=60, b=40),
        yaxis=dict(autorange="reversed")
    )

    fig.update_xaxes(showgrid=True)

    return fig


# 1.3 Column Dictionary and Dataset Preview
@callback(
    Output("column-table", "children"),
    Output("dataset-description", "children"),
    Output("dataset-preview", "children"),
    Output("dataset-observation", "children"),
    Input("dataset-view", "value")
)
def update_column_table(selected_dataset):

    # Filter the column dictionary
    filtered_columns = columns[
        columns["table"] == selected_dataset
    ]

    table_data = filtered_columns[
        ["column", "dtype", "role", "description"]
    ]

    table = dbc.Table.from_dataframe(
        table_data,
        striped=True,
        bordered=True,
        hover=True,
        index=False,
        responsive=True
    )

    # Select the dataset and observation
    if selected_dataset == "orders":
        selected_data = orders

        description = (
            "Orders dataset: one row per product within a delivered order."
        )

        observation = (
            "The orders dataset contains product, transaction, payment, "
            "and delivery information. Since an order can contain multiple "
            "products, the same order ID and total payment value may "
            "appear across multiple rows."
        )

    else:
        selected_data = customers

        description = (
            "Customers dataset: one row per unique customer."
        )

        observation = (
            "The customers dataset summarizes individual purchasing "
            "behavior, including purchase frequency, total spending, "
            "and average delivery times. These features are useful "
            "for identifying customer segments."
        )

    # Display dataset dimensions
    description = description + (
        f" Contains {selected_data.shape[0]:,} rows "
        f"and {selected_data.shape[1]} columns."
    )

    # Get the first five rows
    preview_data = selected_data.head().copy()

    # Format floating-point values to two decimal places
    for column in preview_data.select_dtypes(include="float").columns:
        preview_data[column] = preview_data[column].apply(
            lambda x: f"{x:.2f}"
        )

    # Create the preview table
    preview = dbc.Table.from_dataframe(
        preview_data,
        striped=True,
        bordered=True,
        hover=True,
        index=False,
        responsive=True
    )

    return table, description, preview, observation


# 1.4 Sources of Bias
@callback(
    Output("bias-graph", "figure"),
    Output("bias-table", "children"),
    Input("bias-view", "value")
)
def update_bias_graph(selected_variable):

    # Find the dominant category for each variable
    dominant_categories = categorical_levels[
        categorical_levels["rank"] == 1
    ]

    summary = dominant_categories[
        ["variable", "level", "n", "pct"]
    ].copy()

    summary.columns = [
        "Variable", "Dominant Category", "Count", "Percentage"
    ]

    # Format percentages and counts
    summary["Percentage"] = summary["Percentage"].apply(
        lambda x: f"{x:.2f}%"
    )

    summary["Count"] = summary["Count"].apply(
        lambda x: f"{x:,}"
    )

    # Create the dominant categories table
    table = dbc.Table.from_dataframe(
        summary,
        striped=True,
        bordered=True,
        hover=True,
        index=False,
        responsive=True
    )

    # Filter to the selected categorical variable
    filtered_data = categorical_levels[
        categorical_levels["variable"] == selected_variable
    ]

    # Display up to ten most common categories
    filtered_data = filtered_data.sort_values(
        "n", ascending=False
    ).head(10)

    fig = px.bar(
        filtered_data,
        x="pct",
        y="level",
        orientation="h",
        title="Most Common Categories (Up to 10)",
        labels={"pct": "Percentage (%)",
                "level": "Category"},
        color_discrete_sequence=["#277c6a"],
        template="plotly_white",
        text="pct"
    )

    fig.update_traces(
        texttemplate="%{x:.2f}%",
        textposition="outside",
        hovertemplate="%{y}<br>Percentage: %{x:.2f}%<extra></extra>"
    )

    fig.update_layout(
        height=400,
        margin=dict(l=20, r=40, t=50, b=40),
        yaxis=dict(autorange="reversed")
    )

    fig.update_xaxes(
        range=[0, filtered_data["pct"].max() * 1.2],
        showgrid=True,
        tickformat=".2f"
    )

    return fig, table