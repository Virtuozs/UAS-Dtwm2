"""
phase1_etl.py
=============
DONGO — Phase 1: Extract, Transform, Load (to CSV)

Sources:
  1. EIA REST API          → price_timeseries.csv
  2. EI Statistical Review → country_production_oil.csv
                             country_production_gas.csv
                             country_consumption_oil.csv
                             country_consumption_gas.csv
  3. OGIM GeoPackage       → ogim_facilities.csv
  4. GOGET Excel           → goget_units.csv

Usage:
  python phase1_etl.py

Secrets:
  EIA_API_KEY in .env or environment variable.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pycountry
import requests
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

load_dotenv()

ROOT        = Path(__file__).parent
RAW_DIR     = ROOT / "data" / "raw"
OUT_DIR     = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EIA_API_KEY = os.environ.get("EIA_API_KEY", "")

# EIA series ids — (series_id, benchmark_label, product_label, units_label)
EIA_SERIES = [
    ("PET.RBRTE.D",   "Brent",      "crude oil",     "USD/barrel"),
    ("PET.RWTC.D",    "WTI",        "crude oil",     "USD/barrel"),
    ("NG.RNGWHHD.D",  "Henry Hub",  "natural gas",   "USD/MMBtu"),
]

EIA_BASE_URL = "https://api.eia.gov/v2/seriesid/{series_id}"

# Country names that pycountry cannot resolve — mapped to correct alpha_3
ISO_OVERRIDES: dict[str, str] = {
    "USA":                          "USA",
    "Russia":                       "RUS",
    "Iran":                         "IRN",
    "South Korea":                  "KOR",
    "North Korea":                  "PRK",
    "Vietnam":                      "VNM",
    "Syria":                        "SYR",
    "Bolivia":                      "BOL",
    "Venezuela":                    "VEN",
    "Tanzania":                     "TZA",
    "Congo":                        "COG",
    "Democratic Republic of Congo": "COD",
    "Ivory Coast":                  "CIV",
    "Cote d'Ivoire":                "CIV",
    "Libya":                        "LBY",
    "Moldova":                      "MDA",
    "Kosovo":                       "XKX",
    "Palestinian Territories":      "PSE",
    "Taiwan":                       "TWN",
    "Trinidad & Tobago":            "TTO",
    "Other Middle East":            None,
    "Other Africa":                 None,
    "Other Asia Pacific":           None,
    "Other Americas":               None,
    "Other CIS":                    None,
    "Other Europe":                 None,
}

# EI rows to drop by exact match or prefix
EI_DROP_EXACT = {
    "Total World", "Total", "OECD", "Non-OECD", "OPEC",
    "European Union", "CIS", "Former Soviet Union",
}
EI_DROP_PREFIX = (
    "of which", "Of which", "USSR", "Total North America",
    "Total S. & Cent. America", "Total Europe", "Total CIS",
    "Total Middle East", "Total Africa", "Total Asia Pacific",
    "Total Latin America", "of which:", "   ",
)

# ---------------------------------------------------------------------------
# Helpers: ISO-3 resolution
# ---------------------------------------------------------------------------

def resolve_iso3(name: str | None) -> str | None:
    """
    Resolve a country name (or already-valid ISO-3 code) to alpha_3.

    Early-exit if the value already looks like a 3-letter uppercase code
    (covers OGIM layers that store ISO directly).
    """
    if pd.isna(name) or name is None:
        return None

    name = str(name).strip()

    # Already an ISO-3 code — return as-is
    if len(name) == 3 and name.isupper():
        return name

    # Manual overrides (handles common pycountry failures)
    if name in ISO_OVERRIDES:
        return ISO_OVERRIDES[name]

    try:
        return pycountry.countries.lookup(name).alpha_3
    except LookupError:
        return None


# ---------------------------------------------------------------------------
# Helpers: EI Statistical Review
# ---------------------------------------------------------------------------

def load_ei_sheet(path: Path, sheet_name: str) -> pd.DataFrame:
    """
    Read one wide-format EI sheet.
    - Renames the first column (e.g. 'Thousand barrels daily') to 'Country'
    - Keeps only Country + integer year columns (strips growth/change stat columns
      like '2024.1', '2014-24', '2024.2')
    """
    df = pd.read_excel(path, sheet_name=sheet_name, header=2)
    df = df.rename(columns={df.columns[0]: "Country"})

    # Keep only Country column + columns whose name is a plain integer year
    year_cols = [c for c in df.columns if str(c).strip().isdigit()]
    df = df[["Country"] + year_cols]

    return df


def clean_ei_countries(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop regional aggregate rows and footnote rows from an EI wide table.
    Keeps legitimate country rows only.
    """
    df = df[df["Country"].notna()].copy()
    df = df[~df["Country"].isin(EI_DROP_EXACT)]
    df = df[~df["Country"].astype(str).str.startswith(EI_DROP_PREFIX)]
    return df


def ei_wide_to_long(
    df: pd.DataFrame,
    commodity: str,
    unit: str,
    value_col: str = "Production",
    source: str = "Energy Institute Statistical Review",
) -> pd.DataFrame:
    """
    Melt a cleaned wide EI table into long format.

    Parameters
    ----------
    df        : cleaned wide DataFrame (Country + year columns)
    commodity : "oil" or "gas"
    unit      : e.g. "thousand barrels/day"
    value_col : column name for the melted value — "Production" or "Consumption"
    source    : provenance label
    """
    year_cols = [c for c in df.columns if str(c).strip().isdigit()]
    long_df = df.melt(
        id_vars="Country",
        value_vars=year_cols,
        var_name="Year",
        value_name=value_col,
    )

    # Only drop rows where Year is unparseable; keep zeros
    long_df = long_df[pd.to_numeric(long_df["Year"], errors="coerce").notna()].copy()
    long_df["Year"] = long_df["Year"].astype(int)
    long_df[value_col] = pd.to_numeric(long_df[value_col], errors="coerce").fillna(0.0)

    long_df["commodity"] = commodity
    long_df["unit"]      = unit
    long_df["source"]    = source
    long_df["iso3"]      = long_df["Country"].apply(resolve_iso3)

    return long_df[["Country", "iso3", "Year", value_col, "commodity", "unit", "source"]]


# ---------------------------------------------------------------------------
# Extract — EIA spot prices
# ---------------------------------------------------------------------------

def fetch_eia_prices() -> pd.DataFrame:
    """
    Fetch all available daily spot price history from the EIA v2 API
    using offset-based pagination (5,000 rows per call).

    Returns a tidy DataFrame with columns:
      period, value, benchmark, product, units
    """
    if not EIA_API_KEY:
        print("  [WARN] EIA_API_KEY not set — skipping price fetch.")
        return pd.DataFrame()

    all_rows: list[dict] = []

    for series_id, benchmark, product, units in EIA_SERIES:
        print(f"  Fetching EIA series: {series_id}  ({benchmark})")
        url    = EIA_BASE_URL.format(series_id=series_id)
        offset = 0

        while True:
            params = {
                "api_key": EIA_API_KEY,
                "data[]":  "value",
                "sort[0][column]": "period",
                "sort[0][direction]": "asc",
                "length":  5000,
                "offset":  offset,
            }

            try:
                r = requests.get(url, params=params, timeout=30)
                r.raise_for_status()
                data = r.json()
            except requests.RequestException as exc:
                print(f"  [ERROR] EIA request failed: {exc}")
                break

            if "response" not in data or "data" not in data["response"]:
                print(f"  [ERROR] Unexpected EIA response structure: {list(data.keys())}")
                break

            chunk = data["response"]["data"]
            if not chunk:
                break

            for row in chunk:
                all_rows.append({
                    "period":    row.get("period"),
                    "value":     row.get("value"),
                    "benchmark": benchmark,
                    "product":   product,
                    "units":     units,
                })

            print(f"    offset={offset:,}  rows retrieved so far={len(all_rows):,}")

            if len(chunk) < 5000:
                break
            offset += 5000
            time.sleep(0.2)   # polite rate limiting

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    df["period"] = pd.to_datetime(df["period"], errors="coerce")
    df = df[df["value"].notna()].copy()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df


# ---------------------------------------------------------------------------
# Extract — EI Statistical Review (4 sheets from 1 Excel)
# ---------------------------------------------------------------------------

def extract_ei(path: Path) -> dict[str, pd.DataFrame]:
    """
    Extract and clean all four EI production/consumption sheets.

    Returns dict with keys:
      oil_prod, gas_prod, oil_cons, gas_cons
    """
    print(f"  Reading EI Excel: {path.name}")

    oil_prod_raw = load_ei_sheet(path, "Oil Production - barrels")
    gas_prod_raw = load_ei_sheet(path, "Gas Production - Bcm")
    oil_cons_raw = load_ei_sheet(path, "Oil Consumption - barrels")
    gas_cons_raw = load_ei_sheet(path, "Gas Consumption - Bcm")

    results = {}

    for key, raw, commodity, unit, vcol in [
        ("oil_prod", oil_prod_raw, "oil", "thousand barrels/day",    "Production"),
        ("gas_prod", gas_prod_raw, "gas", "billion cubic metres/year","Production"),
        ("oil_cons", oil_cons_raw, "oil", "thousand barrels/day",    "Consumption"),
        ("gas_cons", gas_cons_raw, "gas", "billion cubic metres/year","Consumption"),
    ]:
        cleaned = clean_ei_countries(raw)
        long    = ei_wide_to_long(cleaned, commodity, unit, value_col=vcol)
        results[key] = long
        print(f"    {key}: {len(long):,} rows after cleaning")

    return results


# ---------------------------------------------------------------------------
# Extract — OGIM GeoPackage (streaming, layer by layer, no geopandas)
# ---------------------------------------------------------------------------

OGIM_SKIP_LAYERS = {
    "Oil_and_Natural_Gas_Wells",
    "Oil_and_Natural_Gas_Basins",
    "Oil_and_Natural_Gas_Fields",
    "Oil_and_Natural_Gas_License_Blocks",
    "Natural_Gas_Flaring_Detections",
    "Equipment_and_Components",
    "Data_Catalog",
}


def _pick(cols: list[str], candidates: list[str]) -> str | None:
    for c in candidates:
        if c in cols:
            return c
    return None


def extract_ogim(path: Path, out_path: Path) -> int:
    """
    Stream each OGIM layer one at a time using fiona (no geopandas).
    Writes rows directly to CSV to avoid loading all data into memory.
    Returns total row count written.
    """
    import fiona

    try:
        all_layers = fiona.listlayers(path)
    except Exception as exc:
        print(f"  [WARN] Cannot list OGIM layers: {exc}")
        return 0

    layers = [l for l in all_layers if l not in OGIM_SKIP_LAYERS]
    print(f"  OGIM: {len(all_layers)} total layers, processing {len(layers)} "
          f"(skipping {len(all_layers) - len(layers)})")

    total_rows     = 0
    header_written = False

    for layer in layers:
        print(f"    -> '{layer}' ...", end=" ", flush=True)
        try:
            with fiona.open(path, layer=layer) as src:
                props_keys   = list(src.schema["properties"].keys())
                country_col  = _pick(props_keys, ["country", "Country", "country_name", "COUNTRY", "iso3", "ISO3"])
                fac_type_col = _pick(props_keys, ["facility_type", "type", "Type", "FacilityType", "subtype"])
                status_col   = _pick(props_keys, ["status", "Status", "operating_status"])
                operator_col = _pick(props_keys, ["operator", "Operator", "operator_name"])

                rows = []
                for feature in src:
                    props  = feature["properties"]
                    geom   = feature.get("geometry") or {}
                    coords = geom.get("coordinates") if geom else None
                    if geom.get("type") == "Point" and coords:
                        lon, lat = coords[0], coords[1]
                    else:
                        lon, lat = None, None

                    country_val = props.get(country_col) if country_col else None
                    rows.append({
                        "country":       country_val,
                        "iso3":          resolve_iso3(country_val),
                        "facility_type": props.get(fac_type_col, layer) if fac_type_col else layer,
                        "status":        props.get(status_col)   if status_col   else None,
                        "lat":           lat,
                        "lon":           lon,
                        "operator":      props.get(operator_col) if operator_col else None,
                        "layer":         layer,
                        "source":        "ogim",
                    })

                if rows:
                    pd.DataFrame(rows).to_csv(
                        out_path, mode="a", index=False, header=not header_written
                    )
                    header_written = True
                    total_rows += len(rows)
                    print(f"{len(rows):,} rows")
                else:
                    print("0 rows, skipped")

        except Exception as exc:
            print(f"ERROR: {exc}")
            continue

    return total_rows


# ---------------------------------------------------------------------------
# Extract — GOGET Excel (2 sheets joined on unit_id)
# ---------------------------------------------------------------------------

def extract_goget(path: Path) -> pd.DataFrame:
    """
    Load GOGET production and reserves sheets, deduplicate on unit_id
    (keep latest year per unit), then merge.
    """
    print(f"  Reading GOGET Excel: {path.name}")

    xl = pd.ExcelFile(path)
    print(f"    Sheets: {xl.sheet_names}")

    # --- Main data sheet (unit metadata) ---
    prod = pd.read_excel(path, sheet_name="Main data")
    prod.columns = [c.lower().replace(" ", "_").replace("-", "_") for c in prod.columns]

    # All rows in Main data are unit records — no kind filter needed
    production = prod.copy()

    # Keep latest production year per unit_id
    year_col_prod = next((c for c in production.columns if "year" in c), None)
    if year_col_prod:
        production[year_col_prod] = pd.to_numeric(production[year_col_prod], errors="coerce")
        production = (
            production
            .sort_values(year_col_prod, ascending=True)
            .drop_duplicates(subset="unit_id", keep="last")
        )
        print(f"    production rows after dedup: {len(production):,}")

    # --- Production & reserves sheet ---
    res = pd.read_excel(path, sheet_name="Production & reserves")
    res.columns = [c.lower().replace(" ", "_").replace("-", "_") for c in res.columns]

    year_col_res = next((c for c in res.columns if "year" in c), None)
    if year_col_res:
        res[year_col_res] = pd.to_numeric(res[year_col_res], errors="coerce")
        res = (
            res
            .sort_values(year_col_res, ascending=True)
            .drop_duplicates(subset="unit_id", keep="last")
        )
        print(f"    reserves rows after dedup: {len(res):,}")

    merged = production.merge(res, on="unit_id", how="left", suffixes=("", "_reserves"))

    # Normalize iso3 — may be stored as country name or already ISO
    if "iso3" not in merged.columns:
        country_col = next((c for c in merged.columns if "country" in c), None)
        if country_col:
            merged["iso3"] = merged[country_col].apply(resolve_iso3)
    else:
        merged["iso3"] = merged["iso3"].apply(
            lambda v: resolve_iso3(v) if not (isinstance(v, str) and len(v) == 3 and v.isupper()) else v
        )

    merged["source"] = "goget"
    return merged


# ---------------------------------------------------------------------------
# Validate & report
# ---------------------------------------------------------------------------

def report_quality(name: str, df: pd.DataFrame) -> None:
    """Print a brief quality summary for a dataframe."""
    print(f"\n{'='*60}")
    print(f"  Table: {name}  |  Rows: {len(df):,}  |  Cols: {len(df.columns)}")
    print(f"  Columns: {list(df.columns)}")
    null_rates = (df.isnull().mean() * 100).round(1)
    for col, rate in null_rates.items():
        if rate > 0:
            print(f"    null: {col} = {rate}%")
    print(f"{'='*60}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("\n" + "=" * 60)
    print("  DONGO Phase 1 — ETL Pipeline")
    print("=" * 60 + "\n")

    # ---- 1. EIA spot prices ----
    print("[1/4] EIA spot prices")
    price_raw_path = RAW_DIR / "price_timeseries.csv"

    if price_raw_path.exists():
        print("  Found cached price CSV — loading from disk")
        prices = pd.read_csv(price_raw_path, parse_dates=["period"])
    else:
        prices = fetch_eia_prices()
        if not prices.empty:
            prices.to_csv(price_raw_path, index=False)
            print(f"  Saved raw prices: {len(prices):,} rows → {price_raw_path}")

    if not prices.empty:
        prices_out = prices.copy()
        prices_out["period"] = pd.to_datetime(prices_out["period"])
        prices_out = prices_out[prices_out["value"].notna()]
        report_quality("fact_price", prices_out)
        prices_out.to_csv(OUT_DIR / "price_timeseries.csv", index=False)
        print(f"  ✓ price_timeseries.csv  ({len(prices_out):,} rows)")

    # ---- 2. EI Statistical Review ----
    print("\n[2/4] EI Statistical Review (Excel)")
    ei_path = RAW_DIR / "EI_Statistical_Review.xlsx"

    if not ei_path.exists():
        print(f"  [WARN] EI Excel not found at {ei_path}")
        print("  Place EI_Statistical_Review.xlsx in data/raw/ and re-run.")
    else:
        ei_tables = extract_ei(ei_path)

        name_map = {
            "oil_prod": "country_production_oil.csv",
            "gas_prod": "country_production_gas.csv",
            "oil_cons": "country_consumption_oil.csv",
            "gas_cons": "country_consumption_gas.csv",
        }

        for key, csv_name in name_map.items():
            df = ei_tables[key]
            report_quality(key, df)
            df.to_csv(OUT_DIR / csv_name, index=False)
            print(f"  ✓ {csv_name}  ({len(df):,} rows)")

    # ---- 3. OGIM GeoPackage ----
    print("\n[3/4] OGIM GeoPackage")
    ogim_path = RAW_DIR / "ogim_facilities.gpkg"

    if not ogim_path.exists():
        # Try alternate extensions
        for ext in ["ogim_facilities.gpkg", "OGIM.gpkg", "ogim.gpkg"]:
            candidate = RAW_DIR / ext
            if candidate.exists():
                ogim_path = candidate
                break
        else:
            # Fallback: check for pre-extracted CSV
            ogim_csv = RAW_DIR / "ogim_facilities.csv"
            if ogim_csv.exists():
                print("  Found pre-extracted OGIM CSV — using it directly")
                ogim = pd.read_csv(ogim_csv)
                ogim["source"] = "ogim"
                ogim["iso3"] = ogim.get("iso3", ogim.get("country", pd.Series())).apply(
                    lambda v: resolve_iso3(v) if pd.notna(v) else None
                )
                report_quality("ogim", ogim)
                ogim.to_csv(OUT_DIR / "ogim_facilities.csv", index=False)
                print(f"  ✓ ogim_facilities.csv  ({len(ogim):,} rows)")
                ogim_path = None
            else:
                print("  [WARN] No OGIM GeoPackage or CSV found in data/raw/")
                print("  Place ogim_facilities.gpkg (or ogim_facilities.csv) in data/raw/")
                ogim_path = None

    if ogim_path is not None:
        ogim_out = OUT_DIR / "ogim_facilities.csv"
        ogim_out.unlink(missing_ok=True)  # remove any previous partial file
        row_count = extract_ogim(ogim_path, ogim_out)
        if row_count > 0:
            print(f"  ✓ ogim_facilities.csv  ({row_count:,} rows total)")
        else:
            print("  [WARN] No OGIM rows written")

    # ---- 4. GOGET Excel ----
    print("\n[4/4] GOGET Excel")
    goget_path = RAW_DIR / "goget_units.xlsx"

    if not goget_path.exists():
        for name in ["GOGET.xlsx", "goget.xlsx", "goget_units.xlsx"]:
            candidate = RAW_DIR / name
            if candidate.exists():
                goget_path = candidate
                break
        else:
            print("  [WARN] No GOGET Excel found in data/raw/")
            print("  Place goget_units.xlsx in data/raw/ and re-run.")
            goget_path = None

    if goget_path is not None:
        goget = extract_goget(goget_path)
        report_quality("goget", goget)
        goget.to_csv(OUT_DIR / "goget_units.csv", index=False)
        print(f"  ✓ goget_units.csv  ({len(goget):,} rows)")

    # ---- Done ----
    print("\n" + "=" * 60)
    print("  Phase 1 complete.")
    out_files = list(OUT_DIR.glob("*.csv"))
    print(f"  Output files ({len(out_files)}) in {OUT_DIR}:")
    for f in sorted(out_files):
        size_kb = f.stat().st_size / 1024
        print(f"    {f.name}  ({size_kb:.1f} KB)")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()