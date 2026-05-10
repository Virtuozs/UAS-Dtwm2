from dash import html, dcc
import dash_bootstrap_components as dbc

from db import get_years

YEARS = get_years()

layout = html.Div(

    className="page-content",

    children=[

        # ── Header ─────────────────────────────────────
        dbc.Row([
            dbc.Col([
                html.H2("Global Infrastructure Map", className="page-header"),
                html.Div(
                    "Global oil & gas infrastructure observatory",
                    className="section-header",
                ),
            ])
        ], className="mb-4"),

        # ── Filters ────────────────────────────────────
        dbc.Row([

            dbc.Col([
                html.Label("Commodity", className="filter-label"),
                dcc.RadioItems(
                    id="p2-commodity",
                    options=[
                        {"label": "Oil", "value": "oil"},
                        {"label": "Gas", "value": "gas"},
                    ],
                    value="oil",
                    inline=True,
                    className="commodity-radio",
                ),
            ], md=3),

            dbc.Col([
                html.Label("Year", className="filter-label"),
                dcc.Slider(
                    id="p2-year",
                    min=min(YEARS),
                    max=max(YEARS),
                    step=1,
                    value=max(YEARS),
                    marks={y: str(y) for y in YEARS[::5]},
                    className="dongo-slider",
                ),
            ], md=9),

        ], className="filter-row mb-4"),

        # ── Map ────────────────────────────────────────
        dbc.Card([
            dbc.CardHeader("Infrastructure & Energy Balance"),
            dbc.CardBody(
                dcc.Graph(
                    id="p2-global-map",
                    config={"displayModeBar": False},
                    style={"height": "720px"},
                )
            ),
        ], className="dongo-card mb-4"),

        # ── Bottom charts ─────────────────────────────
        dbc.Row([

            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("Production vs Consumption"),
                    dbc.CardBody(
                        dcc.Graph(
                            id="p2-country-trend",
                            config={"displayModeBar": False},
                            style={"height": "380px"},
                        )
                    ),
                ], className="dongo-card"),
            ], md=8),

            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("Infrastructure Mix"),
                    dbc.CardBody(
                        dcc.Graph(
                            id="p2-facility-mix",
                            config={"displayModeBar": False},
                            style={"height": "380px"},
                        )
                    ),
                ], className="dongo-card"),
            ], md=4),

        ], className="g-4"),
    ],
)