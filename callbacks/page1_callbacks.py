from dash import callback, Output, Input
import plotly.graph_objects as go

from db import (
    query,
    get_facility_count_by_commodity,
    get_brent_latest,
    get_henryhub_latest,
    get_latest_year,
    get_global_metrics,
    get_latest_benchmark_price,
    get_previous_benchmark_price,
)


# ── THEME ─────────────────────────────────────────────────

def commodity_color(commodity):
    return "#FFC107" if commodity == "oil" else "#29B6F6"


def benchmark_name(commodity):
    return "Brent" if commodity == "oil" else "Henry Hub"


def benchmark_unit(commodity):
    return "USD / barrel" if commodity == "oil" else "USD / MMBtu"


# ── KPI CALLBACK ──────────────────────────────────────────

def calc_delta(current, previous):

    if previous == 0:
        return "■ 0.0%", "flat"

    pct = ((current - previous) / previous) * 100

    if pct > 0:
        return f"▲ {pct:.1f}%", "up"

    elif pct < 0:
        return f"▼ {abs(pct):.1f}%", "down"

    return "■ 0.0%", "flat"

# @callback(
#     Output("kpi-production", "children"),
#     Output("kpi-production-unit", "children"),

#     Output("kpi-consumption", "children"),
#     Output("kpi-consumption-unit", "children"),

#     Output("kpi-balance", "children"),

#     Output("kpi-price", "children"),
#     Output("kpi-price-unit", "children"),

#     Output("kpi-facilities", "children"),

#     Input("overview-commodity", "value"),
# )
# def update_kpis(commodity):

#     latest_year = int(query("""
#         SELECT MAX(year) AS year
#         FROM v_net_balance
#     """)["year"].iloc[0])

#     df = query("""
#         SELECT
#             SUM(production) AS production,
#             SUM(consumption) AS consumption
#         FROM v_net_balance
#         WHERE commodity = ?
#           AND year = ?
#     """, [commodity, latest_year])

#     production = float(df["production"].iloc[0] or 0)
#     consumption = float(df["consumption"].iloc[0] or 0)

#     balance = production - consumption

#     unit = (
#         "million bbl/day"
#         if commodity == "oil"
#         else "bcm"
#     )

#     benchmark = (
#         f"${get_brent_latest():,.2f}"
#         if commodity == "oil"
#         else f"${get_henryhub_latest():,.2f}"
#     )

#     return (
#         f"{production:,.1f}",
#         unit,

#         f"{consumption:,.1f}",
#         unit,

#         f"{balance:,.1f}",

#         benchmark,
#         benchmark_unit(commodity),

#         f"{get_facility_count_by_commodity(commodity):,}"
#     )

@callback(

    Output("kpi-production", "children"),
    Output("kpi-production-unit", "children"),
    Output("kpi-production-delta", "children"),
    Output("kpi-production-delta", "className"),
    Output("kpi-production-period", "children"),

    Output("kpi-consumption", "children"),
    Output("kpi-consumption-unit", "children"),
    Output("kpi-consumption-delta", "children"),
    Output("kpi-consumption-delta", "className"),
    Output("kpi-consumption-period", "children"),

    Output("kpi-balance", "children"),
    Output("kpi-balance-delta", "children"),
    Output("kpi-balance-delta", "className"),
    Output("kpi-balance-period", "children"),

    Output("kpi-price", "children"),
    Output("kpi-price-unit", "children"),
    Output("kpi-price-delta", "children"),
    Output("kpi-price-delta", "className"),
    Output("kpi-price-period", "children"),

    Output("kpi-facilities", "children"),

    Input("overview-commodity", "value"),
)
def update_kpis(commodity):

    latest_year = get_latest_year()
    previous_year = latest_year - 1

    current = get_global_metrics(
        commodity,
        latest_year
    )

    previous = get_global_metrics(
        commodity,
        previous_year
    )

    production = current["production"]
    consumption = current["consumption"]
    balance = current["balance"]
    prev_balance = previous["balance"]

    balance_delta, balance_class = calc_delta(
        balance,
        prev_balance
    )

    prev_production = previous["production"]
    prev_consumption = previous["consumption"]

    prod_delta, prod_class = calc_delta(
        production,
        prev_production
    )

    cons_delta, cons_class = calc_delta(
        consumption,
        prev_consumption
    )

    benchmark = get_latest_benchmark_price(
        commodity
    )

    benchmark_prev = get_previous_benchmark_price(
        commodity
    )

    price_delta, price_class = calc_delta(
        benchmark["price"],
        benchmark_prev
    )

    unit = (
        "million bbl/day"
        if commodity == "oil"
        else "bcm"
    )

    benchmark_unit = (
        "USD / barrel"
        if commodity == "oil"
        else "USD / MMBtu"
    )

    return (

        # Production
        f"{production:,.1f}",
        unit,
        prod_delta,
        f"kpi-delta {prod_class}",
        f"{latest_year} Latest Available",

        # Consumption
        f"{consumption:,.1f}",
        unit,
        cons_delta,
        f"kpi-delta {cons_class}",
        f"{latest_year} Latest Available",

        # Balance
        f"{balance:,.1f}",
        balance_delta,
        f"kpi-delta {balance_class}",
        f"{latest_year} Latest Available",

        # Benchmark
        f"${benchmark['price']:,.2f}",
        benchmark_unit,
        price_delta,
        f"kpi-delta {price_class}",
        str(benchmark["date"]),

        # Facilities
        f"{get_facility_count_by_commodity(commodity):,}",
    )

# ── PRICE CHART ───────────────────────────────────────────

@callback(
    Output("overview-price-chart", "figure"),
    Output("overview-price-title", "children"),
    Input("overview-commodity", "value"),
)
def update_price_chart(commodity):

    benchmark = benchmark_name(commodity)

    df = query("""
        SELECT
            price_date,
            price_usd
        FROM fact_price
        WHERE benchmark = ?
          AND price_usd IS NOT NULL
        ORDER BY price_date
    """, [benchmark])

    color = commodity_color(commodity)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df["price_date"],
        y=df["price_usd"],
        mode="lines",
        line=dict(
            color=color,
            width=3,
        ),
        fill="tozeroy",
        fillcolor=(
            "rgba(255,193,7,0.10)"
            if commodity == "oil"
            else "rgba(41,182,246,0.10)"
        ),
        hovertemplate=
            "<b>%{y:.2f}</b><extra></extra>"
    ))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#2d2d2d",
        plot_bgcolor="#2d2d2d",

        height=460,

        margin=dict(
            l=10,
            r=10,
            t=10,
            b=10,
        ),

        hovermode="x unified",

        xaxis=dict(
            title=None,
            showgrid=False,
            rangeslider=dict(visible=True),
        ),

        yaxis=dict(
            title=None,
            gridcolor="#444444",
            zeroline=False,
        ),
    )

    return fig, f"{benchmark} Price Timeseries"


# ── PRODUCTION CHART ──────────────────────────────────────

@callback(
    Output("overview-production-chart", "figure"),
    Output("overview-production-title", "children"),
    Input("overview-commodity", "value"),
)
def update_production_chart(commodity):

    df = query("""
        SELECT
            year,
            SUM(production) AS production
        FROM v_net_balance
        WHERE commodity = ?
        GROUP BY year
        ORDER BY year
    """, [commodity])

    color = commodity_color(commodity)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df["year"],
        y=df["production"],
        mode="lines",
        fill="tozeroy",
        line=dict(
            color=color,
            width=2,
        ),
    ))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#2d2d2d",
        plot_bgcolor="#2d2d2d",

        height=320,

        margin=dict(
            l=10,
            r=10,
            t=10,
            b=10,
        ),

        xaxis=dict(
            title=None,
            showgrid=False,
        ),

        yaxis=dict(
            title=None,
            gridcolor="#444444",
        ),
    )

    return fig, f"{commodity.title()} Production Trend"


# ── CONSUMPTION CHART ─────────────────────────────────────

@callback(
    Output("overview-consumption-chart", "figure"),
    Output("overview-consumption-title", "children"),
    Input("overview-commodity", "value"),
)
def update_consumption_chart(commodity):

    df = query("""
        SELECT
            year,
            SUM(consumption) AS consumption
        FROM v_net_balance
        WHERE commodity = ?
        GROUP BY year
        ORDER BY year
    """, [commodity])

    color = commodity_color(commodity)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df["year"],
        y=df["consumption"],
        mode="lines",
        line=dict(
            color=color,
            width=3,
        ),
    ))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#2d2d2d",
        plot_bgcolor="#2d2d2d",

        height=320,

        margin=dict(
            l=10,
            r=10,
            t=10,
            b=10,
        ),

        xaxis=dict(
            title=None,
            showgrid=False,
        ),

        yaxis=dict(
            title=None,
            gridcolor="#444444",
        ),
    )

    return fig, f"{commodity.title()} Consumption Trend"