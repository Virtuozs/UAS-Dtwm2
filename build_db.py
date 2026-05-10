"""
DONGO — Phase 2 | build_db.py
==============================
Builds the DuckDB warehouse from processed CSVs.

Steps:
  1. Load processed CSVs into staging DataFrames
  2. Run SQL files 01–04 (dimensions → facts → indexes → views)
  3. Populate dim_country from EI production data + region lookup
  4. Populate fact_energy from oil/gas production & consumption CSVs
  5. Populate fact_price from price_timeseries.csv
  6. Populate fact_infrastructure from ogim_facilities.csv
  7. Print row counts for every table

Run with:
  uv run python build_db.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import duckdb
import pandas as pd
from dotenv import load_dotenv

# ── Paths ──────────────────────────────────────────────────────────────────
load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR     = PROJECT_ROOT / "data" / "processed"
SQL_DIR      = PROJECT_ROOT / "sql"
DB_PATH      = Path(os.getenv("DONGO_DB_PATH", str(PROJECT_ROOT / "dongo.duckdb")))

SQL_FILES = [
    SQL_DIR / "create_dimensions.sql",
    SQL_DIR / "create_facts.sql",
    SQL_DIR / "create_indexes.sql",
    SQL_DIR / "analytical_views.sql",
]

# ── Region lookup ───────────────────────────────────────────────────────────
# Maps EI Statistical Review region labels → standardised region names.
# Country rows not in EI aggregates are assigned via iso3 lookup below.
EI_REGION_MAP: dict[str, str] = {
    "North America":       "Americas",
    "S. & Cent. America":  "Americas",
    "South & Central America": "Americas",
    "Europe":              "Europe & CIS",
    "CIS":                 "Europe & CIS",
    "Commonwealth of Independent States": "Europe & CIS",
    "Middle East":         "Middle East",
    "Africa":              "Africa",
    "Asia Pacific":        "Asia Pacific",
}

# Fallback: iso3 → region for countries whose EI rows don't carry a region label.
ISO3_REGION: dict[str, str] = {
    # Americas
    "USA": "Americas", "CAN": "Americas", "MEX": "Americas",
    "BRA": "Americas", "ARG": "Americas", "COL": "Americas",
    "VEN": "Americas", "ECU": "Americas", "PER": "Americas",
    "CHL": "Americas", "BOL": "Americas", "TTO": "Americas",
    "GUY": "Americas", "SUR": "Americas",
    # Europe & CIS
    "GBR": "Europe & CIS", "NOR": "Europe & CIS", "NLD": "Europe & CIS",
    "DEU": "Europe & CIS", "FRA": "Europe & CIS", "ITA": "Europe & CIS",
    "ESP": "Europe & CIS", "POL": "Europe & CIS", "ROU": "Europe & CIS",
    "DNK": "Europe & CIS", "RUS": "Europe & CIS", "KAZ": "Europe & CIS",
    "AZE": "Europe & CIS", "TKM": "Europe & CIS", "UZB": "Europe & CIS",
    "UKR": "Europe & CIS", "BLR": "Europe & CIS",
    # Middle East
    "SAU": "Middle East", "IRN": "Middle East", "IRQ": "Middle East",
    "ARE": "Middle East", "KWT": "Middle East", "QAT": "Middle East",
    "OMN": "Middle East", "YEM": "Middle East", "BHR": "Middle East",
    "SYR": "Middle East", "ISR": "Middle East",
    # Africa
    "NGA": "Africa", "AGO": "Africa", "DZA": "Africa", "LBY": "Africa",
    "EGY": "Africa", "GAB": "Africa", "COD": "Africa", "GNQ": "Africa",
    "SDN": "Africa", "SSD": "Africa", "TUN": "Africa", "CMR": "Africa",
    "COG": "Africa", "TCD": "Africa", "MOZ": "Africa", "TZA": "Africa",
    # Asia Pacific
    "CHN": "Asia Pacific", "IND": "Asia Pacific", "JPN": "Asia Pacific",
    "KOR": "Asia Pacific", "AUS": "Asia Pacific", "IDN": "Asia Pacific",
    "MYS": "Asia Pacific", "THA": "Asia Pacific", "VNM": "Asia Pacific",
    "BGD": "Asia Pacific", "PAK": "Asia Pacific", "MMR": "Asia Pacific",
    "PNG": "Asia Pacific", "BRN": "Asia Pacific", "NZL": "Asia Pacific",
}

ISO3_COORDS: dict[str, tuple[float, float]] = {

    # Americas
    "USA": (39.8, -98.5),
    "CAN": (56.1, -106.3),
    "MEX": (23.6, -102.5),
    "BRA": (-14.2, -51.9),
    "ARG": (-38.4, -63.6),
    "COL": (4.5, -74.1),
    "VEN": (6.4, -66.5),

    # Europe & CIS
    "GBR": (55.3, -3.4),
    "NOR": (60.4, 8.5),
    "DEU": (51.1, 10.4),
    "FRA": (46.2, 2.2),
    "ITA": (41.9, 12.5),
    "RUS": (61.5, 105.3),
    "KAZ": (48.0, 67.0),

    # Middle East
    "SAU": (23.9, 45.1),
    "IRN": (32.4, 53.7),
    "IRQ": (33.2, 43.7),
    "ARE": (24.3, 54.3),
    "QAT": (25.3, 51.2),
    "KWT": (29.3, 47.5),

    # Africa
    "NGA": (9.1, 8.7),
    "DZA": (28.0, 1.6),
    "LBY": (26.3, 17.2),
    "AGO": (-11.2, 17.8),
    "EGY": (26.8, 30.8),

    # Asia Pacific
    "CHN": (35.8, 104.1),
    "IND": (20.6, 78.9),
    "JPN": (36.2, 138.2),
    "KOR": (36.5, 127.8),
    "AUS": (-25.2, 133.8),
    "IDN": (-2.5, 118.0),
    "MYS": (4.2, 102.0),
    "THA": (15.8, 101.0),
}

OPEC_COUNTRIES = {
    "SAU",
    "IRN",
    "IRQ",
    "ARE",
    "KWT",
    "VEN",
    "NGA",
    "DZA",
    "LBY",
    "AGO",
    "COG",
    "GNQ",
}

DEFAULT_REGION = "Other"


def get_region(iso3: str) -> str:
    return ISO3_REGION.get(iso3, DEFAULT_REGION)


# ── Helpers ─────────────────────────────────────────────────────────────────

def run_sql_file(con: duckdb.DuckDBPyConnection, path: Path) -> None:
    print(f"  Running {path.name} ...", end=" ")
    sql = path.read_text(encoding="utf-8")
    con.execute(sql)
    print("done")


def row_count(con: duckdb.DuckDBPyConnection, table: str) -> int:
    return con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def print_counts(con: duckdb.DuckDBPyConnection) -> None:
    tables = [
        "dim_country", "dim_time", "dim_product",
        "fact_energy", "fact_price", "fact_infrastructure",
    ]
    print("\n── Row counts ──────────────────────────────")
    for t in tables:
        try:
            n = row_count(con, t)
            print(f"  {t:<30} {n:>10,}")
        except Exception as e:
            print(f"  {t:<30} ERROR: {e}")
    print("────────────────────────────────────────────\n")


# ── Loaders ─────────────────────────────────────────────────────────────────

# def load_dim_country(con: duckdb.DuckDBPyConnection) -> None:
#     """Build dim_country from the union of all four EI CSVs."""
#     print("  Loading dim_country ...", end=" ")

#     frames = []
#     for fname in [
#         "country_production_oil.csv",
#         "country_production_gas.csv",
#         "country_consumption_oil.csv",
#         "country_consumption_gas.csv",
#     ]:
#         p = DATA_DIR / fname
#         if not p.exists():
#             print(f"\n  WARNING: {fname} not found, skipping")
#             continue
#         df = pd.read_csv(p, usecols=lambda c: c in {"Country", "iso3"})
#         frames.append(df)

#     if not frames:
#         raise FileNotFoundError("No EI CSVs found — cannot build dim_country")

#     countries = (
#         pd.concat(frames, ignore_index=True)
#         .drop_duplicates(subset=["iso3"])
#         .dropna(subset=["iso3"])
#         .rename(columns={"Country": "country_name"})
#         .assign(region=lambda d: d["iso3"].map(get_region))
#     )

#     # Filter out regional aggregates (iso3 length != 3 or not uppercase alpha)
#     countries = countries[
#         countries["iso3"].str.match(r"^[A-Z]{3}$", na=False)
#     ].copy()

#     result = con.execute("""
#         INSERT OR IGNORE INTO dim_country (iso3, country_name, region)
#         SELECT iso3, country_name, region FROM countries
#     """)
#     print(f"{len(countries):,} rows")

def load_dim_country(con: duckdb.DuckDBPyConnection) -> None:

    print("  Loading dim_country ...", end=" ")

    frames = []

    for fname in [
        "country_production_oil.csv",
        "country_production_gas.csv",
        "country_consumption_oil.csv",
        "country_consumption_gas.csv",
    ]:

        p = DATA_DIR / fname

        if not p.exists():
            continue

        df = pd.read_csv(
            p,
            usecols=lambda c: c in {
                "Country",
                "iso3",
            }
        )

        frames.append(df)

    if not frames:
        raise FileNotFoundError(
            "No EI CSVs found"
        )

    countries = (
        pd.concat(
            frames,
            ignore_index=True
        )
        .drop_duplicates(
            subset=["iso3"]
        )
        .dropna(
            subset=["iso3"]
        )
        .rename(
            columns={
                "Country": "country_name"
            }
        )
    )

    countries = countries[
        countries["iso3"].str.match(
            r"^[A-Z]{3}$",
            na=False
        )
    ].copy()

    # ── Region ─────────────────────────────

    countries["region"] = (
        countries["iso3"]
        .map(get_region)
    )

    # ── Coordinates ───────────────────────

    countries["latitude"] = (
        countries["iso3"]
        .map(
            lambda x: ISO3_COORDS.get(x, (None, None))[0]
        )
    )

    countries["longitude"] = (
        countries["iso3"]
        .map(
            lambda x: ISO3_COORDS.get(x, (None, None))[1]
        )
    )

    # ── Extra Metadata ────────────────────

    countries["subregion"] = None
    countries["income_group"] = None

    countries["is_opec"] = (
        countries["iso3"]
        .isin(OPEC_COUNTRIES)
    )

    con.execute("""
        INSERT OR REPLACE INTO dim_country (

            iso3,
            country_name,
            region,

            latitude,
            longitude,

            subregion,
            income_group,

            is_opec

        )

        SELECT
            iso3,
            country_name,
            region,

            latitude,
            longitude,

            subregion,
            income_group,

            is_opec

        FROM countries
    """)

    print(f"{len(countries):,} rows")

def load_fact_energy(con: duckdb.DuckDBPyConnection) -> None:
    """Load oil/gas production and consumption into fact_energy."""

    # product_id mapping matches dim_product seed values in 01_create_dimensions.sql
    sources = [
        ("country_production_oil.csv",  1, "Production"),
        ("country_production_gas.csv",  3, "Production"),
        ("country_consumption_oil.csv", 2, "Consumption"),
        ("country_consumption_gas.csv", 4, "Consumption"),
    ]

    total = 0
    for fname, product_id, value_col in sources:
        p = DATA_DIR / fname
        if not p.exists():
            print(f"  WARNING: {fname} not found, skipping")
            continue

        df = pd.read_csv(p)

        # Normalise column names
        df.columns = [c.strip() for c in df.columns]

        # Resolve value column (handles both 'Production' and 'Consumption')
        if value_col not in df.columns:
            candidates = [c for c in df.columns if c.lower() in {"production", "consumption", "value"}]
            if not candidates:
                print(f"  WARNING: cannot find value column in {fname}, skipping")
                continue
            value_col = candidates[0]

        required = {"iso3", "Year", value_col}
        missing  = required - set(df.columns)
        if missing:
            print(f"  WARNING: {fname} missing columns {missing}, skipping")
            continue

        df = df[["iso3", "Year", value_col, "source"] if "source" in df.columns else ["iso3", "Year", value_col]].copy()
        df = df.rename(columns={"Year": "year", value_col: "value"})
        df["product_id"] = product_id

        # Keep only country-level rows (valid iso3)
        df = df[df["iso3"].str.match(r"^[A-Z]{3}$", na=False)]
        # Keep only years in dim_time
        df = df[df["year"].between(1965, 2025)]
        # Drop nulls in value; keep zeros
        df = df.dropna(subset=["value"])
        df["value"] = df["value"].astype(float)

        if "source" not in df.columns:
            df["source"] = None

        result = con.execute("""
            INSERT OR IGNORE INTO fact_energy (iso3, year, product_id, value, source)
            SELECT iso3, year, product_id, value, source FROM df
        """)

        n = len(df)
        total += n
        print(f"  fact_energy ← {fname:<40} {n:>8,} rows")

    print(f"  fact_energy total: {total:,} rows")


def load_fact_price(con: duckdb.DuckDBPyConnection) -> None:
    """Load daily spot prices into fact_price."""
    print("  Loading fact_price ...", end=" ")

    p = DATA_DIR / "price_timeseries.csv"
    if not p.exists():
        print("WARNING: price_timeseries.csv not found, skipping")
        return

    df = pd.read_csv(p, parse_dates=["period"])
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns={"period": "price_date", "value": "price_usd"})

    required = {"price_date", "price_usd", "benchmark"}
    if not required.issubset(df.columns):
        print(f"WARNING: missing columns {required - set(df.columns)}, skipping")
        return

    df = df.dropna(subset=["price_usd"])
    df["price_usd"]  = df["price_usd"].astype(float)
    df["price_date"] = pd.to_datetime(df["price_date"]).dt.date
    df["year"]       = pd.to_datetime(df["price_date"]).dt.year

    # Keep only years covered by dim_time
    df = df[df["year"].between(1965, 2025)]

    for col in ("product", "units"):
        if col not in df.columns:
            df[col] = None

    result = con.execute("""
        INSERT OR IGNORE INTO fact_price (price_date, year, benchmark, product, price_usd, units)
        SELECT price_date, year, benchmark, product, price_usd, units FROM df
    """)
    print(f"{len(df):,} rows")


def load_fact_infrastructure(con: duckdb.DuckDBPyConnection) -> None:
    """Aggregate OGIM facilities into fact_infrastructure."""
    print("  Loading fact_infrastructure ...", end=" ")

    p = DATA_DIR / "ogim_facilities.csv"
    if not p.exists():
        print("WARNING: ogim_facilities.csv not found, skipping")
        return

    df = pd.read_csv(p, low_memory=False)
    df.columns = [c.strip().lower() for c in df.columns]

    # Resolve column aliases across OGIM layers
    if "facility_type" not in df.columns:
        for alias in ("type", "fac_type", "asset_type"):
            if alias in df.columns:
                df = df.rename(columns={alias: "facility_type"})
                break

    if "status" not in df.columns:
        for alias in ("operating_status", "op_status"):
            if alias in df.columns:
                df = df.rename(columns={alias: "status"})
                break

    required = {"facility_type", "status"}
    if not required.issubset(df.columns):
        print(f"WARNING: missing columns {required - set(df.columns)}, skipping")
        return

    # iso3 column may be empty if Phase 1 resolve_iso3 was skipped;
    # fall back to deriving it from the country column via pycountry.
    if "iso3" not in df.columns or df["iso3"].isna().all():
        try:
            import pycountry
            ISO_OVERRIDES = {
                "Russia": "RUS", "Iran": "IRN", "South Korea": "KOR",
                "North Korea": "PRK", "Syria": "SYR", "Bolivia": "BOL",
                "Tanzania": "TZA", "Venezuela": "VEN", "Vietnam": "VNM",
                "Brunei": "BRN", "Congo": "COG",
                "Democratic Republic of Congo": "COD",
                "Trinidad and Tobago": "TTO",
            }
            def _resolve(name):
                if pd.isna(name):
                    return None
                name = str(name).strip()
                if len(name) == 3 and name.isupper():
                    return name
                if name in ISO_OVERRIDES:
                    return ISO_OVERRIDES[name]
                try:
                    return pycountry.countries.lookup(name).alpha_3
                except Exception:
                    return None
            df["iso3"] = df["country"].map(_resolve)
            print(f"  (iso3 derived from country column)")
        except ImportError:
            print("  WARNING: pycountry not installed; iso3 column empty, skipping")
            return

    df["iso3"] = df["iso3"].str.strip().str.upper()
    df = df[["iso3", "facility_type", "status"]].copy()
    df = df[df["iso3"].str.match(r"^[A-Z]{3}$", na=False)]
    df["status"] = df["status"].fillna("Unknown")
    df = df.dropna(subset=["facility_type"])

    # Aggregate to counts
    agg = (
        df.groupby(["iso3", "facility_type", "status"], as_index=False)
        .size()
        .rename(columns={"size": "facility_count"})
    )

    # Only insert rows where iso3 exists in dim_country
    valid_iso3 = con.execute("SELECT iso3 FROM dim_country").df()["iso3"].tolist()
    agg = agg[agg["iso3"].isin(valid_iso3)]

    result = con.execute("""
        INSERT OR IGNORE INTO fact_infrastructure (iso3, facility_type, status, facility_count)
        SELECT iso3, facility_type, status, facility_count FROM agg
    """)
    print(f"{len(agg):,} rows")


# ── Main ─────────────────────────────────────────────────────────────────────

def build() -> None:
    print(f"\nDONGO — build_db.py")
    print(f"  DB path  : {DB_PATH}")
    print(f"  Data dir : {DATA_DIR}\n")

    if DB_PATH.exists():
        print(f"  Removing existing database at {DB_PATH}")
        DB_PATH.unlink()

    con = duckdb.connect(str(DB_PATH))

    # ── Step 1: DDL ────────────────────────────────────────────
    print("── Step 1: Running SQL DDL files ──────────────────")
    for sql_file in SQL_FILES:
        run_sql_file(con, sql_file)

    # ── Step 2: Populate dimensions ────────────────────────────
    print("\n── Step 2: Populating dimensions ──────────────────")
    # dim_time and dim_product are seeded inside 01_create_dimensions.sql
    load_dim_country(con)

    missing_coords = con.execute("""
        SELECT COUNT(*)
        FROM dim_country
        WHERE latitude IS NULL
        OR longitude IS NULL
    """).fetchone()[0]

    print(f"  Countries missing coordinates: {missing_coords}")

    # ── Step 3: Populate facts ─────────────────────────────────
    print("\n── Step 3: Populating facts ────────────────────────")
    load_fact_energy(con)
    load_fact_price(con)
    load_fact_infrastructure(con)

    # ── Step 4: Verify ─────────────────────────────────────────
    print("\n── Step 4: Verification ────────────────────────────")
    result = con.execute("""
        SELECT 'dim_country'         AS table_name, COUNT(*) AS row_count FROM dim_country
        UNION ALL SELECT 'dim_time',          COUNT(*) FROM dim_time
        UNION ALL SELECT 'dim_product',       COUNT(*) FROM dim_product
        UNION ALL SELECT 'fact_energy',       COUNT(*) FROM fact_energy
        UNION ALL SELECT 'fact_price',        COUNT(*) FROM fact_price
        UNION ALL SELECT 'fact_infrastructure', COUNT(*) FROM fact_infrastructure
        ORDER BY table_name
    """).df()
    print(result.to_string(index=False))

    print_counts(con)
    con.close()
    print("Build complete.\n")


if __name__ == "__main__":
    try:
        build()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)