-- =============================================================
-- DONGO — create_indexes.sql
-- Indexes on fact table foreign keys and common filter columns.
-- DuckDB uses ART indexes; run after tables are populated.
-- =============================================================

-- -------------------------------------------------------------
-- fact_energy
-- -------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_energy_iso3
    ON fact_energy (iso3);

CREATE INDEX IF NOT EXISTS idx_energy_year
    ON fact_energy (year);

CREATE INDEX IF NOT EXISTS idx_energy_product_id
    ON fact_energy (product_id);

-- Composite: most dashboard queries filter by iso3 + year range
CREATE INDEX IF NOT EXISTS idx_energy_iso3_year
    ON fact_energy (iso3, year);

-- Composite: commodity/direction slice across all countries
CREATE INDEX IF NOT EXISTS idx_energy_product_year
    ON fact_energy (product_id, year);

-- -------------------------------------------------------------
-- fact_price
-- -------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_price_year
    ON fact_price (year);

CREATE INDEX IF NOT EXISTS idx_price_benchmark
    ON fact_price (benchmark);

-- Composite: time-series chart filters by benchmark + date range
CREATE INDEX IF NOT EXISTS idx_price_benchmark_date
    ON fact_price (benchmark, price_date);

-- -------------------------------------------------------------
-- fact_infrastructure
-- -------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_infra_iso3
    ON fact_infrastructure (iso3);

CREATE INDEX IF NOT EXISTS idx_infra_facility_type
    ON fact_infrastructure (facility_type);

CREATE INDEX IF NOT EXISTS idx_infra_status
    ON fact_infrastructure (status);