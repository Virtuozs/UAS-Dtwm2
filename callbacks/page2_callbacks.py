from dash import Input, Output
import plotly.express as px

from db import query


# ─────────────────────────────────────────────
# simple state (selected country)
# ─────────────────────────────────────────────
_SELECTED_COUNTRY = "USA"


# ─────────────────────────────────────────────
# MAP
# ─────────────────────────────────────────────
def register_map(app):

    @app.callback(
        Output("p2-global-map", "figure"),
        Input("p2-commodity", "value"),
        Input("p2-year", "value"),
    )
    def update_map(commodity, year):

        df = query(
            """
            SELECT iso3, country_name, net_balance
            FROM v_net_balance
            WHERE commodity = ? AND year = ?
            """,
            [commodity, year],
        )

        if df.empty:
            return px.choropleth(title="No data")

        df["net_balance"] = df["net_balance"].fillna(0)

        fig = px.choropleth(
            df,
            locations="iso3",
            color="net_balance",
            hover_name="country_name",
            color_continuous_scale="RdBu",
        )

        fig.update_layout(
            paper_bgcolor="#2d2d2d",
            plot_bgcolor="#2d2d2d",
            margin=dict(l=0, r=0, t=0, b=0),
            geo=dict(
                showframe=False,
                showcoastlines=True,
                projection_type="natural earth",
            ),
        )

        return fig


# ─────────────────────────────────────────────
# TREND
# ─────────────────────────────────────────────
def register_country_trend(app):

    @app.callback(
        Output("p2-country-trend", "figure"),
        Input("p2-global-map", "clickData"),
        Input("p2-commodity", "value"),
        Input("p2-year", "value"),
    )
    def update_trend(clickData, commodity, year):

        global _SELECTED_COUNTRY

        if clickData and "points" in clickData:
            _SELECTED_COUNTRY = clickData["points"][0]["location"]

        df = query(
            """
            SELECT year, production, consumption
            FROM v_net_balance
            WHERE iso3 = ? AND commodity = ? AND year <= ?
            ORDER BY year
            """,
            [_SELECTED_COUNTRY, commodity, year],
        )

        if df.empty:
            return px.line(title="No data")

        fig = px.line(df, x="year", y=["production", "consumption"])

        fig.update_layout(
            paper_bgcolor="#2d2d2d",
            plot_bgcolor="#2d2d2d",
            margin=dict(l=10, r=10, t=10, b=10),
        )

        return fig


# ─────────────────────────────────────────────
# FACILITY MIX
# ─────────────────────────────────────────────
def register_facility_mix(app):

    @app.callback(
        Output("p2-facility-mix", "figure"),
        Input("p2-global-map", "clickData"),
    )
    def update_facility(clickData):

        global _SELECTED_COUNTRY

        if clickData and "points" in clickData:
            _SELECTED_COUNTRY = clickData["points"][0]["location"]

        df = query(
            """
            SELECT facility_type, SUM(facility_count) AS total
            FROM fact_infrastructure
            WHERE iso3 = ?
            GROUP BY facility_type
            ORDER BY total DESC
            """,
            [_SELECTED_COUNTRY],
        )

        if df.empty:
            return px.bar(title="No data")

        fig = px.bar(df, x="facility_type", y="total")

        fig.update_layout(
            paper_bgcolor="#2d2d2d",
            plot_bgcolor="#2d2d2d",
            margin=dict(l=10, r=10, t=10, b=10),
        )

        return fig


# ─────────────────────────────────────────────
# REQUIRED ENTRYPOINT
# ─────────────────────────────────────────────
def register_callbacks(app):
    register_map(app)
    register_country_trend(app)
    register_facility_mix(app)