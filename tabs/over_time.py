#%% Imports [FE]
from dash import html, dcc, Input, Output, callback
import dash_bootstrap_components as dbc
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from data_loader import timeseries, acf, growth


#%% Over Time Setup

# Separate the time series by frequency
daily_data = timeseries[
    timeseries["grain"] == "daily"
].copy()

monthly_data = timeseries[
    timeseries["grain"] == "monthly"
].copy()

weekday_data = timeseries[
    timeseries["grain"] == "weekday"
].copy()

# Convert daily and monthly periods to dates
daily_data["period"] = pd.to_datetime(daily_data["period"])
monthly_data["period"] = pd.to_datetime(monthly_data["period"])

# Sort observations chronologically
daily_data = daily_data.sort_values("period")
monthly_data = monthly_data.sort_values("period")

# Separate the growth results
trend_data = growth[
    growth["block"] == "trend"
].copy()

year_data = growth[
    growth["block"] == "year_comparison"
].copy()

# Labels for the numerical features
time_labels = {
    "n_orders": "Number of Orders",
    "revenue": "Revenue (BRL)",
    "ticket": "Average Order Value (BRL)",
    "pct_vs_monday": "Orders Relative to Monday (%)"
}

time_options = [
    {"label": "Number of Orders", "value": "n_orders"},
    {"label": "Revenue", "value": "revenue"}
]

weekday_order = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]


#%% Graph Formatting

def format_time_graph(fig, height=450):

    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=40, r=40, t=65, b=65)
    )

    fig.update_xaxes(showgrid=True)
    fig.update_yaxes(showgrid=True)

    return fig


#%% Over Time Layout

time_layout = html.Div([
    html.H2("Over Time"),

    html.P("Explore changes in order activity, revenue, seasonal "
           "patterns, autocorrelation, and business growth."),

    html.P( "The time-series analysis covers January 5, 2017 "
        "through August 29, 2018, containing 94,852 distinct "
        "orders. Earlier observations were excluded because "
        "order activity in 2016 was sparse and could distort "
        "the analysis of temporal patterns."),

    # 3.1 Order and Revenue Trends
    dbc.Card([
        dbc.CardHeader(
            html.H5("3.1 Order and Revenue Trends",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    html.Label("Select a feature:"),

                    dbc.Select(
                        id="time-feature",
                        options=time_options,
                        value="n_orders"
                    )
                ], xs=12, md=4),

                dbc.Col([
                    html.Label("Select a frequency:"),

                    dbc.RadioItems(
                        id="time-frequency",
                        options=[
                            {"label": "Daily", "value": "daily"},
                            {"label": "Monthly", "value": "monthly"}
                        ],
                        value="daily",
                        inline=True
                    )
                ], xs=12, md=4),

                dbc.Col([
                    html.Label("Select a visualization:"),

                    dbc.RadioItems(
                        id="time-chart-type",
                        options=[
                            {"label": "Line plot", "value": "line"},
                            {"label": "Area plot", "value": "area"}
                        ],
                        value="line",
                        inline=True
                    )
                ], xs=12, md=4)

            ], className="g-3"),

            # Select a year
            html.Label("Select a year:", className="mt-3"),

            dbc.RadioItems(
                id="time-year",
                options=[
                    {"label": "All years", "value": "all"},
                    {"label": "2017", "value": "2017"},
                    {"label": "2018", "value": "2018"}
                ],
                value="all",
                inline=True
            ),

            # KPI Cards
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="time-total-orders",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Total Orders")
                        ])
                    ], className="h-100")
                ], xs=12, sm=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="time-total-revenue",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Total Revenue (BRL)")
                        ])
                    ], className="h-100")
                ], xs=12, sm=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="time-average-ticket",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Average Order Value (BRL)")
                        ])
                    ], className="h-100")
                ], xs=12, sm=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="time-average-orders",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Average Orders per Day")
                        ])
                    ], className="h-100")
                ], xs=12, sm=6, lg=3)

            ], className="g-3 mt-2"),

            dbc.Spinner(
                dcc.Graph(id="time-trend-graph")
            ),

            html.H5("Observation"),
            html.P(id="time-trend-observation"),

            html.Small("Revenue and order counts are taken from the "
                       "backend time series. Only the available dates "
                       "within the selected year are included.")
        ])
    ], className="mt-3"),

    # 3.2 Seasonal Patterns
    dbc.Card([
        dbc.CardHeader(
            html.H5("3.2 Seasonal Patterns",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            html.Label("Select a comparison:"),

            dbc.RadioItems(
                id="seasonal-view",
                options=[
                    {"label": "Orders by weekday",
                     "value": "weekday_orders"},
                    {"label": "Revenue by weekday",
                     "value": "weekday_revenue"},
                    {"label": "Orders relative to Monday",
                     "value": "weekday_percentage"},
                    {"label": "Monthly orders",
                     "value": "monthly_orders"},
                    {"label": "Monthly revenue",
                     "value": "monthly_revenue"},
                    {"label": "Monthly average order value",
                     "value": "monthly_ticket"}
                ],
                value="weekday_orders",
                inline=True
            ),

            dbc.Spinner(
                dcc.Graph(id="seasonal-graph")
            ),

            html.H5("Observation"),
            html.P(id="seasonal-observation"),

            html.Small("Weekday results represent daily averages "
                       "grouped by day of the week. Monthly results "
                       "represent the available observations in each month.")
        ])
    ], className="mt-3"),

    # 3.3 Autocorrelation
    dbc.Card([
        dbc.CardHeader(
            html.H5("3.3 Autocorrelation and Correlogram",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            html.P("Autocorrelation measures the relationship between "
                   "a time series and its previous values."),

            dbc.Row([
                dbc.Col([
                    html.Label("Select a time series:"),

                    dbc.Select(
                        id="acf-series",
                        options=time_options,
                        value="n_orders"
                    )
                ], xs=12, md=6),

                dbc.Col([
                    html.Label("Select a correlation measure:"),

                    dbc.RadioItems(
                        id="acf-measure",
                        options=[
                            {"label": "ACF", "value": "acf"},
                            {"label": "PACF", "value": "pacf"}
                        ],
                        value="acf",
                        inline=True
                    )
                ], xs=12, md=6)

            ], className="g-3"),

            html.Label(
                "Maximum lag (days):",
                className="mt-3"
            ),

            dcc.Slider(
                id="acf-max-lag",
                min=1,
                max=40,
                step=1,
                value=40,
                marks={
                    1: "1",
                    7: "7",
                    14: "14",
                    21: "21",
                    28: "28",
                    35: "35",
                    40: "40"
                }
            ),

            dbc.Spinner(
                dcc.Graph(id="acf-graph")
            ),

            html.H5("Observation"),
            html.P(id="acf-observation"),

            html.H6("Interpretation"),

            html.P("ACF measures correlation between current and "
                   "previous observations. PACF measures the direct "
                   "relationship at a particular lag after accounting "
                   "for shorter lags."),

            html.Small("Significance indicators are provided by the "
                       "backend for the order-count ACF only. "
                       "Revenue PACF values are not available.")
        ])
    ], className="mt-3"),

    # 3.4 Growth Analysis
    dbc.Card([
        dbc.CardHeader(
            html.H5("3.4 Growth Analysis",
                    className="mb-0 fw-bold")
        ),

        dbc.CardBody([
            html.P("Compare business performance between January "
                   "and August of 2017 and 2018."),

            html.Label("Select a growth measure:"),

            dbc.RadioItems(
                id="growth-measure",
                options=[
                    {"label": "Orders per day",
                     "value": "orders_per_day"},
                    {"label": "Revenue per day",
                     "value": "revenue_per_day"},
                    {"label": "Average order value",
                     "value": "ticket"}
                ],
                value="orders_per_day",
                inline=True
            ),

            # Growth KPI Cards
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="growth-2017",
                                style={"color": "#277c6a"}
                            ),
                            html.P("2017 Jan-Aug")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="growth-2018",
                                style={"color": "#277c6a"}
                            ),
                            html.P("2018 Jan-Aug")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(
                                id="growth-ratio",
                                style={"color": "#277c6a"}
                            ),
                            html.P("Growth Ratio")
                        ])
                    ], className="h-100")
                ], xs=6, lg=3),

                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            dbc.Badge(
                                id="growth-percentage",
                                color="success",
                                className="fs-5"
                            ),
                            html.P(
                                "Percentage Change",
                                className="mt-2"
                            )
                        ])
                    ], className="h-100")
                ], xs=6, lg=3)

            ], className="g-3 mt-2"),

            dcc.Graph(id="growth-graph"),

            html.H5("Observation"),
            html.P(id="growth-observation"),

            html.Hr(),

            # Backend linear trend results
            html.H5("Linear Trend Statistics"),

            html.Label("Select a time series:"),

            dbc.Select(
                id="linear-trend-series",
                options=time_options,
                value="n_orders"
            ),

            html.Div(
                id="linear-trend-table",
                className="mt-3"
            ),

            html.H5("Observation"),
            html.P(id="linear-trend-observation"),

            html.Small("The linear trend statistics are taken "
                       "directly from the backend analysis.")
        ])
    ], className="mt-3")

], className="pt-3")


#%% 3.1 Order and Revenue Trends Callback

@callback(
    Output("time-trend-graph", "figure"),
    Output("time-total-orders", "children"),
    Output("time-total-revenue", "children"),
    Output("time-average-ticket", "children"),
    Output("time-average-orders", "children"),
    Output("time-trend-observation", "children"),
    Input("time-feature", "value"),
    Input("time-frequency", "value"),
    Input("time-chart-type", "value"),
    Input("time-year", "value")
)
def update_time_trends(feature, frequency, chart_type, year):

    # Select the frequency
    if frequency == "daily":
        data = daily_data.copy()
        frequency_label = "Daily"

    else:
        data = monthly_data.copy()
        frequency_label = "Monthly"

    # Use daily data to calculate the KPI cards
    selected_daily = daily_data.copy()

    # Filter the selected year
    if year != "all":

        data = data[
            data["period"].dt.year == int(year)
        ]

        selected_daily = selected_daily[
            selected_daily["period"].dt.year == int(year)
        ]

    # Calculate the KPI values
    total_orders = selected_daily["n_orders"].sum()
    total_revenue = selected_daily["revenue"].sum()

    average_ticket = total_revenue / total_orders

    average_orders = selected_daily["n_orders"].mean()

    # Select the feature label
    label = time_labels[feature]

    title = f"{frequency_label} {label}"

    # Line plot
    if chart_type == "line":

        fig = px.line(
            data,
            x="period",
            y=feature,
            title=title,
            labels={
                "period": "Date",
                feature: label
            },
            color_discrete_sequence=["#277c6a"]
        )

        fig.update_traces(
            line=dict(width=2)
        )

    # Area plot
    else:

        fig = px.area(
            data,
            x="period",
            y=feature,
            title=title,
            labels={
                "period": "Date",
                feature: label
            },
            color_discrete_sequence=["#277c6a"]
        )

    fig.update_traces(
        hovertemplate="Date: %{x|%b %d, %Y}<br>"
                      "Value: %{y:,.2f}<extra></extra>"
    )

    fig.update_xaxes(
        tickformat="%b %Y"
    )

    fig.update_yaxes(
        tickformat=",.2f",
        rangemode="tozero"
    )

    # Find the highest observation
    peak = data.loc[data[feature].idxmax()]

    # Format the peak date
    if frequency == "daily":
        peak_date = peak["period"].strftime("%B %d, %Y")

    else:
        peak_date = peak["period"].strftime("%B %Y")

    # Create the observation
    observation = (
        f"The highest {frequency_label.lower()} value "
        f"occurred in {peak_date}, reaching "
        f"{peak[feature]:,.2f}. "
        f"The selected period contains "
        f"{total_orders:,.0f} orders and "
        f"BRL {total_revenue:,.2f} in revenue."
    )

    return (
        format_time_graph(fig),
        f"{total_orders:,.0f}",
        f"{total_revenue:,.2f}",
        f"{average_ticket:,.2f}",
        f"{average_orders:,.2f}",
        observation
    )


#%% 3.2 Seasonal Patterns Callback

@callback(
    Output("seasonal-graph", "figure"),
    Output("seasonal-observation", "children"),
    Input("seasonal-view", "value")
)
def update_seasonal_graph(selected_view):

    # Weekday comparisons
    if selected_view in [
        "weekday_orders",
        "weekday_revenue",
        "weekday_percentage"
    ]:

        data = weekday_data.copy()

        if selected_view == "weekday_orders":

            feature = "n_orders"
            label = "Average Orders per Day"

        elif selected_view == "weekday_revenue":

            feature = "revenue"
            label = "Average Daily Revenue (BRL)"

        else:

            feature = "pct_vs_monday"
            label = "Orders Relative to Monday (%)"

        fig = px.bar(
            data,
            x="period",
            y=feature,
            text=feature,
            title=f"{label} by Weekday",
            labels={
                "period": "Day of the Week",
                feature: label
            },
            category_orders={
                "period": weekday_order
            },
            color_discrete_sequence=["#277c6a"]
        )

        fig.update_traces(
            texttemplate="%{y:,.2f}",
            textposition="outside",
            hovertemplate="%{x}<br>"
                          "%{y:,.2f}<extra></extra>"
        )

        # Monday reference line
        if selected_view == "weekday_percentage":

            fig.add_hline(
                y=100,
                line_dash="dash",
                line_color="#d97706",
                annotation_text="Monday reference"
            )

        # Find the highest and lowest weekdays
        highest = data.loc[data[feature].idxmax()]
        lowest = data.loc[data[feature].idxmin()]

        observation = (
            f"{highest['period']} has the highest value "
            f"at {highest[feature]:,.2f}, while "
            f"{lowest['period']} has the lowest value "
            f"at {lowest[feature]:,.2f}. "
            f"This shows how activity differs "
            f"throughout the week."
        )

    # Monthly comparisons
    else:

        data = monthly_data.copy()

        if selected_view == "monthly_orders":
            feature = "n_orders"

        elif selected_view == "monthly_revenue":
            feature = "revenue"

        else:
            feature = "ticket"

        label = time_labels[feature]

        # Create readable month labels
        data["Month"] = data["period"].dt.strftime("%b %Y")

        fig = px.bar(
            data,
            x="Month",
            y=feature,
            text=feature,
            title=f"Monthly {label}",
            labels={
                "Month": "Month",
                feature: label
            },
            color_discrete_sequence=["#277c6a"]
        )

        fig.update_traces(
            texttemplate="%{y:,.2f}",
            textposition="outside",
            hovertemplate="%{x}<br>"
                          "%{y:,.2f}<extra></extra>"
        )

        fig.update_xaxes(
            tickangle=-45,
            automargin=True
        )

        # Find the highest and lowest months
        highest = data.loc[data[feature].idxmax()]
        lowest = data.loc[data[feature].idxmin()]

        observation = (
            f"The highest monthly value occurred in "
            f"{highest['Month']} ({highest[feature]:,.2f}), "
            f"while the lowest occurred in "
            f"{lowest['Month']} ({lowest[feature]:,.2f}). "
            f"These differences reflect changes in business "
            f"activity over the observed months."
        )

    fig.update_yaxes(
        tickformat=",.2f",
        range=[0, data[feature].max() * 1.25]
    )

    return format_time_graph(fig, 500), observation


#%% 3.3 Autocorrelation Callback

@callback(
    Output("acf-graph", "figure"),
    Output("acf-observation", "children"),
    Input("acf-series", "value"),
    Input("acf-measure", "value"),
    Input("acf-max-lag", "value")
)
def update_acf_graph(series, measure, max_lag):

    # Filter the selected time series
    data = acf[
        (acf["series"] == series) &
        (acf["lag"] <= max_lag)
    ].copy()

    data = data.sort_values("lag")

    # Remove unavailable correlation values
    data = data.dropna(subset=[measure])

    # Handle unavailable revenue PACF
    if data.empty:

        fig = go.Figure()

        fig.add_annotation(
            text="PACF is not available for revenue. "
                 "Select ACF or Number of Orders.",
            showarrow=False
        )

        fig.update_layout(
            title="Partial Autocorrelation Function",
            xaxis_title="Lag (Days)",
            yaxis_title="Partial Autocorrelation"
        )

        return (
            format_time_graph(fig),
            "The backend provides revenue ACF values, "
            "but does not provide revenue PACF values."
        )

    # Select the graph title
    if measure == "acf":
        title = "Autocorrelation Function (ACF)"
        axis_label = "Autocorrelation"

    else:
        title = "Partial Autocorrelation Function (PACF)"
        axis_label = "Partial Autocorrelation"

    # Use backend significance indicators for order ACF
    if series == "n_orders" and measure == "acf":

        data["Significance"] = "Not significant"

        data.loc[
            data["significant"] == 1,
            "Significance"
        ] = "Significant"

        # Lag zero is the series compared with itself
        data.loc[
            data["lag"] == 0,
            "Significance"
        ] = "Lag zero"

        fig = px.bar(
            data,
            x="lag",
            y=measure,
            color="Significance",
            color_discrete_map={
                "Significant": "#277c6a",
                "Not significant": "#b5b5b5",
                "Lag zero": "#174c41"
            },
            title=f"{time_labels[series]}: {title}",
            labels={
                "lag": "Lag (Days)",
                measure: axis_label
            }
        )

    # Standard correlogram
    else:

        fig = px.bar(
            data,
            x="lag",
            y=measure,
            title=f"{time_labels[series]}: {title}",
            labels={
                "lag": "Lag (Days)",
                measure: axis_label
            },
            color_discrete_sequence=["#277c6a"]
        )

    # Add a horizontal reference line at zero
    fig.add_hline(
        y=0,
        line_color="black",
        line_width=1
    )

    fig.update_traces(
        hovertemplate="Lag: %{x}<br>"
                      "Correlation: %{y:.2f}<extra></extra>"
    )

    fig.update_yaxes(
        range=[-1.05, 1.05],
        tickformat=".2f"
    )

    fig.update_xaxes(
        dtick=7
    )

    fig.update_layout(
        bargap=0.65
    )

    # Exclude lag zero from interpretation
    nonzero_lags = data[
        data["lag"] > 0
    ]

    # Find the strongest correlation
    strongest = nonzero_lags.loc[
        nonzero_lags[measure].abs().idxmax()
    ]

    observation = (
        f"Excluding lag zero, the strongest absolute "
        f"{measure.upper()} value is "
        f"{strongest[measure]:.2f} at lag "
        f"{int(strongest['lag'])}."
    )

    # Discuss weekly autocorrelation if lag 7 is shown
    weekly = data[data["lag"] == 7]

    if not weekly.empty:

        weekly_value = weekly.iloc[0][measure]

        observation += (
            f" The value at lag 7 is "
            f"{weekly_value:.2f}, which helps assess "
            f"relationships at a weekly interval."
        )

    # Discuss significance when available
    if series == "n_orders" and measure == "acf":

        significant_count = (
            nonzero_lags["significant"] == 1
        ).sum()

        observation += (
            f" The backend identifies "
            f"{significant_count} of "
            f"{len(nonzero_lags)} displayed nonzero "
            f"lags as significant."
        )

    else:

        observation += (
            " Significance indicators are not "
            "provided for this selected measure."
        )

    observation += (
        " Autocorrelation may also reflect an underlying "
        "trend, so it does not establish seasonality by itself."
    )

    return format_time_graph(fig), observation


#%% 3.4 Growth Comparison Callback

@callback(
    Output("growth-graph", "figure"),
    Output("growth-2017", "children"),
    Output("growth-2018", "children"),
    Output("growth-ratio", "children"),
    Output("growth-percentage", "children"),
    Output("growth-observation", "children"),
    Input("growth-measure", "value")
)
def update_growth_graph(measure):

    # Select the growth measure
    data = year_data[
        year_data["measure"] == measure
    ].copy()

    # Retrieve the backend values
    value_2017 = data.loc[
        data["item"] == "2017 Jan-Aug",
        "value"
    ].iloc[0]

    value_2018 = data.loc[
        data["item"] == "2018 Jan-Aug",
        "value"
    ].iloc[0]

    ratio = data.loc[
        data["item"] == "ratio",
        "value"
    ].iloc[0]

    # Convert the backend ratio to percentage change
    percentage = (ratio - 1) * 100

    # Select the feature label
    growth_labels = {
        "orders_per_day": "Average Orders per Day",
        "revenue_per_day": "Average Daily Revenue (BRL)",
        "ticket": "Average Order Value (BRL)"
    }

    label = growth_labels[measure]

    # Exclude the ratio from the comparison graph
    plot_data = data[
        data["item"] != "ratio"
    ].copy()

    fig = px.bar(
        plot_data,
        x="item",
        y="value",
        text="value",
        color="item",
        title=f"2017 vs. 2018: {label}",
        labels={
            "item": "Period",
            "value": label
        },
        category_orders={
            "item": ["2017 Jan-Aug", "2018 Jan-Aug"]
        },
        color_discrete_map={
            "2017 Jan-Aug": "#8ab9ac",
            "2018 Jan-Aug": "#277c6a"
        }
    )

    fig.update_traces(
        texttemplate="%{y:,.2f}",
        textposition="outside",
        hovertemplate="%{x}<br>"
                      "%{y:,.2f}<extra></extra>"
    )

    fig.update_yaxes(
        tickformat=",.2f",
        range=[0, plot_data["value"].max() * 1.2]
    )

    fig.update_layout(
        showlegend=False
    )

    # Describe the direction of change
    if percentage >= 0:
        direction = "increased"

    else:
        direction = "decreased"

    observation = (
        f"{label} {direction} by "
        f"{abs(percentage):.2f}% from January-August "
        f"2017 to January-August 2018. "
        f"The 2018 value was {ratio:.2f} times "
        f"the 2017 value."
    )

    return (
        format_time_graph(fig),
        f"{value_2017:,.2f}",
        f"{value_2018:,.2f}",
        f"{ratio:.2f}x",
        f"{percentage:+.2f}%",
        observation
    )


#%% 3.4 Linear Trend Statistics Callback

@callback(
    Output("linear-trend-table", "children"),
    Output("linear-trend-observation", "children"),
    Input("linear-trend-series", "value")
)
def update_linear_trend_table(series):

    # Filter the selected series
    data = trend_data[
        trend_data["item"] == series
    ].copy()

    # Retrieve backend trend statistics
    slope = data.loc[
        data["measure"] == "slope_per_day",
        "value"
    ].iloc[0]

    intercept = data.loc[
        data["measure"] == "intercept",
        "value"
    ].iloc[0]

    correlation = data.loc[
        data["measure"] == "corr_with_time",
        "value"
    ].iloc[0]

    # Create the results table
    table_data = pd.DataFrame({
        "Statistic": [
            "Slope per day",
            "Intercept",
            "Correlation with time"
        ],
        "Value": [
            f"{slope:,.2f}",
            f"{intercept:,.2f}",
            f"{correlation:.2f}"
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

    # Select the slope units
    if series == "n_orders":
        units = "orders"

    else:
        units = "BRL"

    # Describe the trend
    if slope >= 0:
        direction = "upward"

    else:
        direction = "downward"

    observation = (
        f"The fitted linear trend has a slope of "
        f"{slope:,.2f} {units} per day, indicating "
        f"an overall {direction} trend. "
        f"The correlation with time is "
        f"{correlation:.2f}. This describes the "
        f"historical relationship and does not "
        f"guarantee future growth."
    )

    return table, observation