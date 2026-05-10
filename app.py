"""
DONGO — Dashboard Oil & Gas Observatory
Run: python app.py  →  http://127.0.0.1:8050

Set DONGO_DB env var to point at your DuckDB file (default: dongo.duckdb).
"""

import dash
from dash import Dash, html, dcc, Input, Output
import dash_bootstrap_components as dbc

app = Dash(
    __name__,
    use_pages=False,           # manual routing — simpler for UAS
    external_stylesheets=[
        dbc.themes.DARKLY,
        "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap",
    ],
    suppress_callback_exceptions=True,
    title="DONGO — Oil & Gas Observatory",
)

# ── Sidebar ──────────────────────────────────────────────────────
sidebar = html.Div([
    html.Div([
        html.P("🛢 DONGO", className="brand-title"),
        html.P("Dashboard Oil & Gas Observatory", className="brand-sub"),
    ], className="sidebar-brand"),

    html.Div([
        dcc.Link("Overview",          href="/",          className="nav-link-item", id="nav-overview"),
        dcc.Link("Global Infrastructure Map",        href="/infrastructure", className="nav-link-item", id="nav-infrastructure"),
        dcc.Link("Country Deep-Dive", href="/country",   className="nav-link-item", id="nav-country"),
        dcc.Link("Data Mining",       href="/mining",    className="nav-link-item", id="nav-mining"),
    ], className="nav-section"),

    html.Div([
        html.P("Data: 1965–2025"),
        html.P("Source: EI / EIA / OGIM / GOGET"),
    ], className="sidebar-footer"),
], id="sidebar")

# ── App Layout ────────────────────────────────────────────────────
app.layout = html.Div([
    dcc.Location(id="url", refresh=False),
    sidebar,
    html.Div(id="main-content"),
], style={"background": "#222222", "minHeight": "100vh"})


# ── Routing ───────────────────────────────────────────────────────
@app.callback(
    Output("main-content",    "children"),
    Output("nav-overview",    "className"),
    Output("nav-infrastructure",  "className"),
    Output("nav-country",     "className"),
    Output("nav-mining",      "className"),
    Input("url", "pathname"),
)
def route(pathname):
    from layouts.page1_overview   import layout as p1
    from layouts.page2_infrastructures import layout as p2

    base  = "nav-link-item"
    actv  = "nav-link-item active"

    pages = {
        "/":           (p1, actv, base, base, base),
        "/infrastructure": (p2, base, actv, base, base),
        "/country":    (p3, base, base, actv, base),
        "/mining":     (p4, base, base, base, actv),
    }
    layout, *nav_classes = pages.get(pathname, pages["/"])
    return layout, *nav_classes


# ── Register all callbacks ────────────────────────────────────────
import callbacks.page1_callbacks  # noqa: F401
import callbacks.page2_callbacks as c2
c2.register_callbacks(app) # noqa: F401


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8050)