from dash import html, dcc
import dash_bootstrap_components as dbc

layout = html.Div([

    # ── Header ─────────────────────────────────────────────
    html.Div([

        html.Div([
            html.H1(
                "Global Overview",
                className="page-header"
            ),

            html.P(
                "Global oil and gas market intelligence overview",
                className="page-subheader"
            ),
        ]),

        html.Div([

            html.Label(
                "Commodity",
                className="filter-label"
            ),

            dcc.RadioItems(
                id="overview-commodity",
                options=[
                    {"label": "Oil", "value": "oil"},
                    {"label": "Gas", "value": "gas"},
                ],
                value="oil",
                inline=True,
                className="commodity-radio"
            ),

        ], className="overview-filter")

    ], className="overview-header"),


    # ── KPI STRIP ──────────────────────────────────────────
    dbc.Row([

        dbc.Col(
            dbc.Card([
                dbc.CardBody([
                    html.Div("Production", className="kpi-label"),
                    html.Div(id="kpi-production", className="kpi-value"),
                    html.Div(id="kpi-production-unit", className="kpi-unit"),
                    html.Div(id="kpi-production-delta"),
                    html.Div(id="kpi-production-period", className="kpi-period"),
                ])
            ], className="kpi-card"),
            md=2
        ),

        dbc.Col(
            dbc.Card([
                dbc.CardBody([
                    html.Div("Consumption", className="kpi-label"),
                    html.Div(id="kpi-consumption", className="kpi-value"),
                    html.Div(id="kpi-consumption-unit", className="kpi-unit"),
                    html.Div(id="kpi-consumption-delta"),
                    html.Div(id="kpi-consumption-period", className="kpi-period"),
                ])
            ], className="kpi-card"),
            md=2
        ),

        dbc.Col(
            dbc.Card([
                dbc.CardBody([
                    html.Div("Net Balance", className="kpi-label"),
                    html.Div(id="kpi-balance", className="kpi-value"),
                    html.Div("production - consumption", className="kpi-unit"),
                    html.Div(id="kpi-balance-delta"),
                    html.Div(id="kpi-balance-period", className="kpi-period"),
                ])
            ], className="kpi-card"),
            md=2
        ),

        dbc.Col(
            dbc.Card([
                dbc.CardBody([
                    html.Div("Benchmark", className="kpi-label"),
                    html.Div(id="kpi-price", className="kpi-value"),
                    html.Div(id="kpi-price-unit", className="kpi-unit"),
                    html.Div(id="kpi-price-delta"),
                    html.Div(id="kpi-price-period", className="kpi-period"),
                ])
            ], className="kpi-card"),
            md=3
        ),

        dbc.Col(
            dbc.Card([
                dbc.CardBody([
                    html.Div("Facilities", className="kpi-label"),
                    html.Div(id="kpi-facilities", className="kpi-value"),
                    html.Div("tracked assets", className="kpi-unit"),
                ])
            ], className="kpi-card"),
            md=3
        ),

    ], className="g-3 mb-4"),


    # ── MAIN PRICE VIEW ────────────────────────────────────
    dbc.Row([

        dbc.Col([

            dbc.Card([

                dbc.CardHeader(
                    id="overview-price-title"
                ),

                dbc.CardBody([

                    dcc.Loading(

                        dcc.Graph(
                            id="overview-price-chart",
                            config={
                                "displayModeBar": False
                            },
                            className="graph-hero"
                        )

                    )

                ])

            ], className="dongo-card")

        ])

    ], className="mb-4"),


    # ── SUPPLY / DEMAND ────────────────────────────────────
    dbc.Row([

        dbc.Col([

            dbc.Card([

                dbc.CardHeader(
                    id="overview-production-title"
                ),

                dbc.CardBody([

                    dcc.Loading(

                        dcc.Graph(
                            id="overview-production-chart",
                            config={
                                "displayModeBar": False
                            },
                            className="graph-md"
                        )

                    )

                ])

            ], className="dongo-card h-100")

        ], md=6),


        dbc.Col([

            dbc.Card([

                dbc.CardHeader(
                    id="overview-consumption-title"
                ),

                dbc.CardBody([

                    dcc.Loading(

                        dcc.Graph(
                            id="overview-consumption-chart",
                            config={
                                "displayModeBar": False
                            },
                            className="graph-md"
                        )

                    )

                ])

            ], className="dongo-card h-100")

        ], md=6),

    ], className="g-3")

], className="page-content")