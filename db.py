"""
DONGO — Phase 2 | db.py
========================
Thin query helper for the dashboard and mining phases.

Usage:
    from db import query, get_connection

    df = query("SELECT * FROM v_net_balance WHERE year = 2023")

    con = get_connection()
    df1 = query("SELECT * FROM dim_country", con=con)
    df2 = query("SELECT * FROM v_price_yearly_avg", con=con)
    con.close()
"""

from __future__ import annotations

import os
from pathlib import Path

import duckdb
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
DB_PATH      = Path(os.getenv("DONGO_DB_PATH", str(PROJECT_ROOT / "dongo.duckdb")))


# ── Core connection + query ──────────────────────────────────────────────────

def get_connection(read_only: bool = True) -> duckdb.DuckDBPyConnection:
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Database not found at {DB_PATH}. "
            "Run `python build_db.py` first."
        )
    return duckdb.connect(str(DB_PATH), read_only=read_only)


def query(sql: str, params: list | None = None, con: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame:
    _close_after = con is None
    if con is None:
        con = get_connection(read_only=True)
    try:
        result = con.execute(sql, params or []).df()
    finally:
        if _close_after:
            con.close()
    return result


# ── Original convenience helpers ─────────────────────────────────────────────

def get_countries() -> pd.DataFrame:
    return query("SELECT iso3, country_name, region FROM dim_country ORDER BY country_name")


def get_years() -> list[int]:
    return query("SELECT year FROM dim_time ORDER BY year")["year"].tolist()


def get_benchmarks() -> list[str]:
    return query("SELECT DISTINCT benchmark FROM fact_price ORDER BY benchmark")["benchmark"].tolist()


def get_commodities() -> list[str]:
    return query("SELECT DISTINCT commodity FROM dim_product ORDER BY commodity")["commodity"].tolist()


def get_net_balance(
    commodity: str,
    year_min: int,
    year_max: int,
    iso3_list: list[str] | None = None,
) -> pd.DataFrame:
    sql = """
        SELECT *
        FROM   v_net_balance
        WHERE  commodity = ?
          AND  year BETWEEN ? AND ?
    """
    params = [commodity, year_min, year_max]
    if iso3_list:
        placeholders = ", ".join("?" * len(iso3_list))
        sql += f" AND iso3 IN ({placeholders})"
        params.extend(iso3_list)
    return query(sql, params)


def get_top_producers(commodity: str, year: int, n: int = 10) -> pd.DataFrame:
    return query(
        """
        SELECT iso3, country_name, region, production
        FROM   v_top_producers
        WHERE  commodity = ?
          AND  year      = ?
        ORDER  BY production DESC
        LIMIT  ?
        """,
        [commodity, year, n],
    )


def get_price_series(benchmarks: list[str], year_min: int, year_max: int) -> pd.DataFrame:
    placeholders = ", ".join("?" * len(benchmarks))
    return query(
        f"""
        SELECT price_date, year, benchmark, price_usd, units
        FROM   fact_price
        WHERE  benchmark IN ({placeholders})
          AND  year BETWEEN ? AND ?
        ORDER  BY price_date
        """,
        [*benchmarks, year_min, year_max],
    )


def get_global_totals(year: int) -> pd.DataFrame:
    return query(
        """
        SELECT commodity, direction, unit, global_total
        FROM   v_global_totals
        WHERE  year = ?
        ORDER  BY commodity, direction
        """,
        [year],
    )


def get_facility_summary() -> pd.DataFrame:
    return query(
        """
        SELECT iso3, country_name, region,
               SUM(facility_count) AS total_facilities
        FROM   v_facility_count_by_country
        GROUP  BY iso3, country_name, region
        ORDER  BY total_facilities DESC
        """
    )


# ── Page 1: Overview ────────────────────────────────────────────────────────

# ── KPI HELPERS ───────────────────────────────────────────

def get_latest_year() -> int:

    df = query("""
        SELECT MAX(year) AS year
        FROM v_net_balance
    """)

    return int(df["year"].iloc[0])


def get_global_metrics(
    commodity: str,
    year: int,
) -> dict:

    df = query("""
        SELECT
            COALESCE(SUM(production), 0)  AS production,
            COALESCE(SUM(consumption), 0) AS consumption
        FROM v_net_balance
        WHERE commodity = ?
          AND year = ?
    """, [commodity, year])

    row = df.iloc[0]

    production = float(row["production"])
    consumption = float(row["consumption"])

    return {
        "production": production,
        "consumption": consumption,
        "balance": production - consumption,
    }


def get_latest_benchmark_price(
    commodity: str
) -> dict:

    benchmark = (
        "Brent"
        if commodity == "oil"
        else "Henry Hub"
    )

    df = query("""
        SELECT
            price_date,
            price_usd
        FROM fact_price
        WHERE benchmark = ?
          AND price_usd IS NOT NULL
        ORDER BY price_date DESC
        LIMIT 1
    """, [benchmark])

    if df.empty:
        return {
            "price": 0,
            "date": None,
        }

    row = df.iloc[0]

    return {
        "price": float(row["price_usd"]),
        "date": row["price_date"],
    }


def get_previous_benchmark_price(
    commodity: str
) -> float:

    benchmark = (
        "Brent"
        if commodity == "oil"
        else "Henry Hub"
    )

    df = query("""
        SELECT
            price_usd
        FROM fact_price
        WHERE benchmark = ?
          AND price_usd IS NOT NULL
        ORDER BY price_date DESC
        LIMIT 1 OFFSET 1
    """, [benchmark])

    if df.empty:
        return 0.0

    return float(df["price_usd"].iloc[0])

def get_global_oil_production() -> float:
    df = query(
        """
        SELECT global_total FROM v_global_totals
        WHERE commodity = 'oil'
          AND direction = 'production'
          AND year = (SELECT MAX(year) FROM v_global_totals)
        """
    )
    return float(df["global_total"].iloc[0]) if not df.empty and df["global_total"].iloc[0] is not None else 0.0


def get_global_gas_production() -> float:
    df = query(
        """
        SELECT global_total FROM v_global_totals
        WHERE commodity = 'gas'
          AND direction = 'production'
          AND year = (SELECT MAX(year) FROM v_global_totals)
        """
    )
    return float(df["global_total"].iloc[0]) if not df.empty and df["global_total"].iloc[0] is not None else 0.0

def get_henryhub_latest() -> float:
    df = query("""
        SELECT price_usd
        FROM fact_price
        WHERE benchmark = 'Henry Hub'
          AND price_usd IS NOT NULL
        ORDER BY price_date DESC
        LIMIT 1
    """)

    return float(df["price_usd"].iloc[0]) if not df.empty else 0.0


def get_brent_latest() -> float:
    df = query(
        "SELECT price_usd FROM fact_price WHERE benchmark = 'Brent' AND price_usd IS NOT NULL ORDER BY price_date DESC LIMIT 1"
    )
    return float(df["price_usd"].iloc[0]) if not df.empty else 0.0


def get_largest_exporter() -> tuple[str, float]:
    df = query(
        """
        SELECT country_name, net_balance
        FROM   v_net_balance
        WHERE  commodity = 'oil'
          AND  year = (SELECT MAX(year) FROM v_net_balance)
          AND  net_balance > 0
        ORDER  BY net_balance DESC LIMIT 1
        """
    )
    return (df["country_name"].iloc[0], float(df["net_balance"].iloc[0])) if not df.empty else ("N/A", 0.0)


def get_total_facilities() -> int:
    df = get_facility_summary()
    return int(df["total_facilities"].sum()) if not df.empty else 0

def get_facility_count_by_commodity(
    commodity: str
) -> int:

    oil_types = [
        "Crude_Oil_Refineries",
        "Offshore_Platforms",
        "Petroleum_Terminals",
        "Tank_Battery",
    ]

    gas_types = [
        "LNG_Facilities",
        "Natural_Gas_Compressor_Stations",
        "Gathering_and_Processing",
        "Injection_and_Disposal",
    ]

    selected = oil_types if commodity == "oil" else gas_types

    placeholders = ",".join(["?"] * len(selected))

    sql = f"""
        SELECT
            COALESCE(SUM(facility_count), 0) AS total
        FROM fact_infrastructure
        WHERE facility_type IN ({placeholders})
    """

    df = query(sql, selected)

    return int(df["total"].iloc[0])


def get_price_timeseries(benchmark: str) -> pd.DataFrame:
    """Returns period (date), value (price_usd) for a single benchmark key."""
    bm_map = {"brent": "Brent", "wti": "WTI", "henryhub": "Henry Hub"}
    label  = bm_map.get(benchmark, benchmark)
    return query(
        """
        SELECT price_date AS period, price_usd AS value
        FROM   fact_price
        WHERE  benchmark = ? AND price_usd IS NOT NULL
        ORDER  BY price_date
        """,
        [label],
    )


# ── Page 2: Production & Consumption ────────────────────────────────────────

def get_country_map_data(year: int, commodity: str) -> pd.DataFrame:

    return query(
        """
        WITH energy AS (

            SELECT
                v.iso3,
                c.country_name,
                c.region,
                c.latitude,
                c.longitude,

                v.production,
                v.consumption,
                v.net_balance

            FROM v_net_balance v
            JOIN dim_country c
                ON v.iso3 = c.iso3

            WHERE v.year = ?
              AND v.commodity = ?

        ),

        facilities AS (

            SELECT
                iso3,
                SUM(facility_count) AS facilities

            FROM fact_infrastructure
            GROUP BY iso3

        )

        SELECT
            e.*,
            COALESCE(f.facilities, 0) AS facilities

        FROM energy e
        LEFT JOIN facilities f
            ON e.iso3 = f.iso3
        """,
        [int(year), commodity],
    )

def get_country_facility_breakdown(iso3: str) -> pd.DataFrame:

    return query(
        """
        SELECT
            facility_type,
            SUM(facility_count) AS total

        FROM fact_infrastructure

        WHERE iso3 = ?

        GROUP BY facility_type
        ORDER BY total DESC
        """,
        [iso3],
    )

def get_country_timeseries(
    iso3: str,
    commodity: str,
) -> pd.DataFrame:

    return query(
        """
        SELECT
            year,
            production,
            consumption,
            net_balance

        FROM v_net_balance

        WHERE iso3 = ?
          AND commodity = ?

        ORDER BY year
        """,
        [iso3, commodity],
    )

def get_net_balance_map(year: int, commodity: str) -> pd.DataFrame:
    """Per-country net balance for the choropleth map."""
    return query(
        """
        SELECT vnb.iso3, dc.country_name,
               vnb.production, vnb.consumption, vnb.net_balance
        FROM   v_net_balance vnb
        JOIN   dim_country dc ON vnb.iso3 = dc.iso3
        WHERE  vnb.year = ? AND vnb.commodity = ?
        """,
        [year, commodity],
    )


def get_top10_producers(year: int) -> pd.DataFrame:
    """Top 10 producers for both oil and gas with consumption — grouped bar chart."""
    return query(
        """
        WITH ranked AS (
            SELECT iso3, country_name, commodity,
                   production, consumption,
                   ROW_NUMBER() OVER (
                       PARTITION BY commodity
                       ORDER BY production DESC
                   ) AS rn
            FROM v_net_balance
            WHERE year = ?
        )
        SELECT * FROM ranked WHERE rn <= 10
        ORDER BY commodity, production DESC
        """,
        [year],
    )


def get_country_list() -> list[dict]:
    df = get_countries()
    return [{"label": row["country_name"], "value": row["iso3"]} for _, row in df.iterrows()]


def get_region_list() -> list[dict]:
    df = query(
        "SELECT DISTINCT region FROM dim_country WHERE region IS NOT NULL ORDER BY region"
    )
    return [{"label": r, "value": r} for r in df["region"].tolist()]


# ── Page 3: Country Deep-Dive ────────────────────────────────────────────────

def get_country_energy(iso3: str, year_min: int, year_max: int) -> pd.DataFrame:
    """Production, consumption, net balance per year per commodity for one country."""
    return query(
        """
        SELECT year, commodity, production, consumption, net_balance
        FROM   v_net_balance
        WHERE  iso3 = ? AND year BETWEEN ? AND ?
        ORDER  BY year, commodity
        """,
        [iso3, year_min, year_max],
    )


def get_country_info(iso3: str) -> dict:
    df = query(
        "SELECT country_name, region, cluster_label FROM dim_country WHERE iso3 = ?",
        [iso3],
    )
    if df.empty:
        return {"name": iso3, "region": "", "cluster": ""}
    row = df.iloc[0]
    return {
        "name":    row["country_name"],
        "region":  row["region"],
        "cluster": row.get("cluster_label", "") or "",
    }


def get_price_yearly_avg() -> pd.DataFrame:
    """Annual average Brent price — for the price-vs-production scatter on Page 3."""
    return query(
        """
        SELECT year, AVG(price_usd) AS brent_avg
        FROM   fact_price
        WHERE  benchmark = 'Brent' AND price_usd IS NOT NULL
        GROUP  BY year
        ORDER  BY year
        """
    )


# ── Page 4: Mining Results ───────────────────────────────────────────────────

def get_cluster_results() -> pd.DataFrame:
    return pd.read_csv(PROJECT_ROOT / "mining" / "cluster_results.csv")


def get_regression_results() -> pd.DataFrame:
    return pd.read_csv(PROJECT_ROOT / "mining" / "regression_results.csv")


def get_regression_coefficients() -> pd.DataFrame:
    return pd.read_csv(PROJECT_ROOT / "mining" / "regression_coefficients.csv")