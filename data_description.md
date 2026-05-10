# data_description.md
## DONGO — Phase 1: Data Description

---

## 1. Source Inventory

| # | File | Table | Rows (est.) | Source | Extraction |
|---|------|-------|-------------|--------|------------|
| 1 | `country_production_oil.csv` | `oil_prod` | ~8,000 | Energy Institute Statistical Review | Excel sheet |
| 2 | `country_production_gas.csv` | `gas_prod` | ~8,000 | Energy Institute Statistical Review | Excel sheet |
| 3 | `country_consumption_oil.csv` | `oil_cons` | ~9,000 | Energy Institute Statistical Review | Excel sheet |
| 4 | `country_consumption_gas.csv` | `gas_cons` | ~9,000 | Energy Institute Statistical Review | Excel sheet |
| 5 | `price_timeseries.csv` | `fact_price` | ~20,000 | EIA REST API (v2) | HTTP pagination |
| 6 | `ogim_facilities.csv` | `ogim` | ~500,000 | Oil & Gas Infrastructure Monitor | GeoPackage |
| 7 | `goget_units.csv` | `goget` | ~50,000 | Global Energy Monitor (GOGET) | Excel 2-sheet |

---

## 2. Schema per Table

### `oil_prod` / `gas_prod`
| Column | Type | Description |
|--------|------|-------------|
| Country | string | Full country name |
| iso3 | string (3-char) | ISO alpha-3 code, resolved via pycountry |
| Year | int | Calendar year (1965–2023) |
| Production | float | Thousand barrels/day (oil) or bcm/year (gas) |
| commodity | string | "oil" or "gas" |
| unit | string | Unit string |
| source | string | "Energy Institute Statistical Review" |

### `oil_cons` / `gas_cons`
Same schema as above, with `Consumption` in place of `Production`.

> **Note:** The original EI Excel uses `Consumtion` (typo) in raw filenames.
> Corrected to `Consumption` in all warehouse column names and processed filenames.

### `fact_price`
| Column | Type | Description |
|--------|------|-------------|
| period | date | Daily trading date |
| value | float | Spot price (USD/barrel or USD/MMBtu) |
| benchmark | string | "Brent", "WTI", or "Henry Hub" |
| product | string | "crude oil" or "natural gas" |
| units | string | Unit string |

> **Note:** Price is daily; production/consumption is annual. No natural join key
> beyond year. `fact_price` is a standalone fact table connected to `dim_time` via year.

### `ogim`
| Column | Type | Description |
|--------|------|-------------|
| country | string | Country name from source layer |
| iso3 | string | ISO alpha-3 (early-exit for values already in ISO format) |
| facility_type | string | Type of facility |
| status | string | Operating status |
| lat / lon | float | Coordinates |
| operator | string | Operator name |
| layer | string | Source GeoPackage layer |
| source | string | "ogim" |

### `goget`
| Column | Type | Description |
|--------|------|-------------|
| unit_id | string | Primary key |
| country | string | Country name |
| iso3 | string | ISO alpha-3 |
| commodity | string | Oil / gas |
| status | string | Unit operating status |
| production | float | Production value |
| reserves | float | Reserves value |
| source | string | "goget" |

---

## 3. Data Quality Notes

### Known Issues Fixed in ETL

| Issue | Severity | Fix Applied |
|-------|----------|-------------|
| `ei_wide_to_long` named all values `Production` including consumption sheets | 🔴 Critical | Added `value_col` parameter; consumption sheets pass `"Consumption"` |
| EIA API returned only ~5,000 rows (last ~20 years) | 🔴 Critical | Offset-based pagination loop added |
| `resolve_iso3` broke on OGIM layers storing ISO codes directly | 🔴 Critical | Early-exit: if `len==3 and isupper()`, return as-is |
| Zeros dropped with NaN in `dropna` | 🟡 Refactoring | Only drop unparseable Year rows; `fillna(0)` for value |
| GOGET merge fan-out on non-unique `unit_id` | 🟡 Refactoring | Dedup by `unit_id`, keep latest year before merge |
| All Colab-specific code (`drive.mount`, hardcoded paths) | 🟡 Refactoring | Replaced with `python-dotenv` + `pathlib.Path` |
| No error handling on EIA API call | 🟡 Refactoring | `raise_for_status()` + response key validation added |
| Filename typo: `country_consumtion_*.csv` | 🟢 Minor | Corrected to `country_consumption_*.csv` in processed output |
| Dead code: GDP fetch from Our World in Data | 🟢 Minor | Removed entirely |
| `Source` column casing inconsistent | 🟢 Minor | Standardized to lowercase `source` across all tables |

---

## 4. Row Counts (populated after running phase1_etl.py)

| Table | Raw Rows | After Cleaning | Notes |
|-------|----------|----------------|-------|
| oil_prod | — | — | |
| gas_prod | — | — | |
| oil_cons | — | — | |
| gas_cons | — | — | |
| fact_price | — | — | |
| ogim | — | — | |
| goget | — | — | |

> Run `python phase1_etl.py` to populate these counts.

---

## 5. Regional Aggregates

The EI data includes regional totals (e.g. "Total World", "Total Asia Pacific").
These are stripped from fact tables using `EI_DROP_EXACT` and `EI_DROP_PREFIX` sets.
They are **not** stored separately in this version (not needed for dashboard KPIs).

---

## 6. iso3 Resolution

- `pycountry.countries.lookup()` handles most country names correctly.
- ~20 edge cases require `ISO_OVERRIDES` (e.g. "Iran", "Russia", "South Korea",
  "Taiwan", "Kosovo", "Ivory Coast").
- OGIM layers store ISO codes directly — early-exit prevents double-resolution.
- Rows with unresolvable country names get `iso3 = NULL` and are excluded from
  `dim_country` but kept in raw tables for auditability.
