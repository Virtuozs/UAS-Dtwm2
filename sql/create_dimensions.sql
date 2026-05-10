-- =============================================================
-- DONGO — create_dimensions.sql
-- Creates all three dimension tables for the Star Schema.
-- =============================================================

-- -------------------------------------------------------------
-- dim_country
-- One row per ISO3 country code.
-- Regional aggregates are excluded from fact tables because they are handled by the dim_region_aggregate view (analytical_views).
-- -------------------------------------------------------------
CREATE TABLE IF NOT EXISTS dim_country (
    iso3            VARCHAR(3)   NOT NULL PRIMARY KEY,

    country_name    VARCHAR      NOT NULL,
    region          VARCHAR      NOT NULL,

    latitude        DOUBLE,
    longitude       DOUBLE,

    subregion       VARCHAR,
    income_group    VARCHAR,

    is_opec         BOOLEAN DEFAULT FALSE
);

-- -------------------------------------------------------------
-- dim_time
-- One row per calendar year covered by the warehouse (1965–2025).
-- decade  : '1960s', '1970s', …
-- era     : Pre-Shock | Oil Crisis | Post-Shock | Modern
-- -------------------------------------------------------------
CREATE TABLE IF NOT EXISTS dim_time (
    year    INTEGER  NOT NULL PRIMARY KEY,
    decade  VARCHAR  NOT NULL,
    era     VARCHAR  NOT NULL
);

INSERT INTO dim_time (year, decade, era)
SELECT
    y                                                      AS year,
    CONCAT(CAST(FLOOR(y / 10) * 10 AS INTEGER), 's')      AS decade,
    CASE
        WHEN y BETWEEN 1965 AND 1972 THEN 'Pre-Shock'
        WHEN y BETWEEN 1973 AND 1985 THEN 'Oil Crisis'
        WHEN y BETWEEN 1986 AND 1999 THEN 'Post-Shock'
        ELSE                               'Modern'
    END                                                    AS era
FROM generate_series(1965, 2025) AS t(y)
ON CONFLICT (year) DO NOTHING;

-- -------------------------------------------------------------
-- dim_product
-- Four rows: oil production, oil consumption, gas production,
-- gas consumption — kept as explicit dimension so fact_energy
-- can store both commodities and both directions in one table.
-- -------------------------------------------------------------
CREATE TABLE IF NOT EXISTS dim_product (
    product_id  INTEGER      NOT NULL PRIMARY KEY,
    commodity   VARCHAR      NOT NULL,   -- 'oil' | 'gas'
    direction   VARCHAR      NOT NULL,   -- 'production' | 'consumption'
    unit        VARCHAR      NOT NULL,
    description VARCHAR
);

INSERT INTO dim_product (product_id, commodity, direction, unit, description)
VALUES
    (1, 'oil', 'production',  'thousand barrels/day',   'Crude oil & NGL production'),
    (2, 'oil', 'consumption', 'thousand barrels/day',   'Oil products consumption'),
    (3, 'gas', 'production',  'billion cubic metres/yr','Natural gas production'),
    (4, 'gas', 'consumption', 'billion cubic metres/yr','Natural gas consumption')
ON CONFLICT (product_id) DO NOTHING;