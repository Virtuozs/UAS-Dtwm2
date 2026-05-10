-- =============================================================
-- DONGO — create_facts.sql
-- Creates all three fact tables for the Star Schema.
-- Requires 01_create_dimensions.sql to have run first.
-- =============================================================

-- -------------------------------------------------------------
-- fact_energy
-- Central fact table. One row per (iso3, year, product_id).
-- product_id FK → dim_product (4 rows: oil/gas × prod/cons)
-- net_balance is only meaningful when both production AND consumption exist for the same commodity in the same row;
-- it is computed per commodity in analytical_views.sql.
-- -------------------------------------------------------------
CREATE TABLE IF NOT EXISTS fact_energy (
    iso3              VARCHAR(3)  NOT NULL REFERENCES dim_country(iso3),
    year              INTEGER     NOT NULL REFERENCES dim_time(year),
    product_id        INTEGER     NOT NULL REFERENCES dim_product(product_id),
    value             DOUBLE      NOT NULL,   -- production OR consumption amount
    source            VARCHAR,                -- originating dataset label

    PRIMARY KEY (iso3, year, product_id)
);

-- -------------------------------------------------------------
-- fact_price
-- Daily spot price series for Brent, WTI, Henry Hub, Dubai.
-- Joins to dim_time via year extracted from date (no FK on date
-- itself — price granularity is daily, dim_time granularity is
-- annual). No direct join to fact_energy.
-- -------------------------------------------------------------
CREATE TABLE IF NOT EXISTS fact_price (
    price_date   DATE       NOT NULL,
    year         INTEGER    NOT NULL REFERENCES dim_time(year),
    benchmark    VARCHAR    NOT NULL,   -- 'Brent' | 'WTI' | 'Henry Hub' | 'Dubai'
    product      VARCHAR,               -- e.g. 'EPCBRENT', series label from EIA
    price_usd    DOUBLE     NOT NULL,   -- USD/barrel or USD/MMBtu
    units        VARCHAR,

    PRIMARY KEY (price_date, benchmark)
);

-- -------------------------------------------------------------
-- fact_infrastructure
-- Aggregated facility counts from OGIM GeoPackage.
-- One row per (iso3, facility_type, status) combination.
-- Raw lat/lon rows are not stored — only the count aggregate.
-- -------------------------------------------------------------
CREATE TABLE IF NOT EXISTS fact_infrastructure (
    iso3            VARCHAR(3)  NOT NULL REFERENCES dim_country(iso3),
    facility_type   VARCHAR     NOT NULL,
    status          VARCHAR     NOT NULL,
    facility_count  INTEGER     NOT NULL DEFAULT 0,

    PRIMARY KEY (iso3, facility_type, status)
);