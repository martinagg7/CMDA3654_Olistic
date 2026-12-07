#%% Imports and Setup [FE]
from dash import Dash, html, dcc, Input, Output, State
import dash_bootstrap_components as dbc

from tabs.overview import overview_layout
from tabs.explore import explore_layout
from tabs.over_time import time_layout
from tabs.tests import tests_layout
from tabs.models import models_layout
from tabs.segments import segments_layout

from data_loader import orders, customers

external_stylesheets = [dbc.themes.BOOTSTRAP]
my_app = Dash(__name__,external_stylesheets=external_stylesheets,
    suppress_callback_exceptions=True)

server = my_app.server


#%% Navigation Bar [FE]

navbar = dbc.Navbar(
    dbc.Container([

        # Dashboard icon and title
        html.Div([

            html.Img(
                src=my_app.get_asset_url("cart.png"),
                height="45px",
                alt="Shopping cart icon",
                className="me-3"),

            html.Div([

                html.H1(
                    "Olist E-Commerce Dashboard",
                    className="mb-0",
                    style={
                        "fontSize": "26px",
                        "color": "white"}),

                html.P(
                    "CS/STAT 3654 | Fall 2026",
                    className="mb-0",
                    style={
                        "fontSize": "14px",
                        "color": "white"
                    }
                )

            ])

        ], className="d-flex align-items-center"),


        # Navigation resources and download
        html.Div([

            # Resource links
            dbc.DropdownMenu(
                children=[

                    dbc.DropdownMenuItem(
                        "Original Olist Dataset",
                        href="https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce",
                        target="_blank"),

                    dbc.DropdownMenuItem(
                        "GitHub Repository",
                        href="https://github.com/martinagg7/CMDA3654_Olistic",
                        target="_blank"
                    ),

                ],
                label="Resources",
                color="light",
                className="me-3"),

            # Select a dataset to download
            dbc.Select(
                id="download-dataset-select",
                options=[
                    {
                        "label": "Orders",
                        "value": "orders"
                    },
                    {
                        "label": "Customers",
                        "value": "customers"
                    }
                ],
                value="orders",
                className="me-2",
                style={
                    "width": "130px"
                }
            ),

            # Download button
            dbc.Button(
                "Download Data",
                id="download-data-button",
                color="light",
                n_clicks=0,
                style={
                    "color": "#277c6a"
                }
            ),

            # Download tooltip
            dbc.Tooltip(
                "Download the selected cleaned dataset as a CSV file.",
                target="download-data-button",
                placement="bottom"
            ),

        ], className="d-flex align-items-center flex-wrap")

    ], fluid=True),

    color="#277c6a",
    dark=True,
    className="mb-3 rounded")
#%% Layout [FE]

my_app.layout = dbc.Container([
    # Navigation bar
    navbar,

    # Download component
    dcc.Download(id="download-data"),

    # Dashboard tabs
    dbc.Tabs([

        dbc.Tab(
            label="Overview",
            children=[overview_layout]
        ),

        dbc.Tab(
            label="Explore",
            children=[explore_layout]
        ),

        dbc.Tab(
            label="Over Time",
            children=[time_layout]
        ),

        dbc.Tab(
            label="Tests",
            children=[tests_layout]
        ),

        dbc.Tab(
            label="Models",
            children=[models_layout]
        ),

        dbc.Tab(
            label="Segments",
            children=[segments_layout]
        ),

    ])

], fluid=True,
    className="px-4 pt-3 pb-4",
    style={
        "backgroundColor": "#f8f9fa",
        "minHeight": "100vh"
    }
)


#%% Download Callback [FE]

@my_app.callback(
    Output("download-data", "data"),
    Input("download-data-button", "n_clicks"),
    State("download-dataset-select", "value"),
    prevent_initial_call=True
)
def download_data(n_clicks, selected_dataset):

    # Download the cleaned orders dataset
    if selected_dataset == "orders":

        return dcc.send_data_frame(
            orders.to_csv,
            "olist_cleaned_orders.csv",
            index=False
        )

    # Download the cleaned customers dataset
    else:

        return dcc.send_data_frame(
            customers.to_csv,
            "olist_cleaned_customers.csv",
            index=False
        )


#%% Run [FE]

if __name__ == "__main__":

    my_app.run(debug=True, port=8050)