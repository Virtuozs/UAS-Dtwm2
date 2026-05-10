-- =============================================================
-- DONGO — analytical_views.sql
-- Analytical views used by the dashboard and mining phases.
-- Requires all tables from 01–02 to exist and be populated.
-- =============================================================

-- -------------------------------------------------------------
-- v_net_balance
-- Net balance (production - consumption) per country, year, and commodity. Positive = net exporter, negative = importer.
-- Joins production and consumption rows from fact_energy via product_id, then subtracts.
-- -------------------------------------------------------------
CREATE OR REPLACE VIEW v_net_balance AS
SELECT
    p.iso3,
    c.country_name,
    c.region,
    p.year,
    t.decade,
    t.era,
    dp.commodity,
    dp.unit,
    p.value                          AS production,
    COALESCE(cn.value, 0)            AS consumption,
    p.value - COALESCE(cn.value, 0)  AS net_balance
FROM fact_energy        p
JOIN dim_product        dp ON dp.product_id = p.product_id AND dp.direction = 'production'
JOIN dim_country        c  ON c.iso3        = p.iso3
JOIN dim_time           t  ON t.year        = p.year
LEFT JOIN fact_energy   cn ON cn.iso3       = p.iso3
                          AND cn.year       = p.year
                          AND cn.product_id = dp.product_id + 1  -- consumption = production + 1 in dim_product
;

-- -------------------------------------------------------------
-- v_top_producers
-- Top producers by commodity for a given year.
-- Dashboard uses this for the Top 10 bar chart.
-- Filter on commodity and year in the calling query.
-- -------------------------------------------------------------
CREATE OR REPLACE VIEW v_top_producers AS
SELECT
    fe.iso3,
    dc.country_name,
    dc.region,
    fe.year,
    dp.commodity,
    dp.unit,
    fe.value  AS production
FROM fact_energy  fe
JOIN dim_product  dp ON dp.product_id = fe.product_id AND dp.direction = 'production'
JOIN dim_country  dc ON dc.iso3       = fe.iso3
JOIN dim_time     dt ON dt.year       = fe.year
;

-- -------------------------------------------------------------
-- v_price_yearly_avg
-- Annual average price per benchmark, derived from daily fact_price. Used by the Overview page KPI and trend lines.
-- -------------------------------------------------------------
CREATE OR REPLACE VIEW v_price_yearly_avg AS
SELECT
    year,
    benchmark,
    units,
    ROUND(AVG(price_usd), 4)  AS avg_price_usd,
    ROUND(MIN(price_usd), 4)  AS min_price_usd,
    ROUND(MAX(price_usd), 4)  AS max_price_usd,
    COUNT(*)                  AS trading_days
FROM fact_price
GROUP BY year, benchmark, units
;

-- -------------------------------------------------------------
-- v_facility_count_by_country
-- Total facility count per country, broken down by status.
-- Used by the Overview KPI card and the choropleth map.
-- -------------------------------------------------------------
CREATE OR REPLACE VIEW v_facility_count_by_country AS
SELECT
    fi.iso3,
    dc.country_name,
    dc.region,
    fi.facility_type,
    fi.status,
    fi.facility_count
FROM fact_infrastructure  fi
JOIN dim_country          dc ON dc.iso3 = fi.iso3
;

-- -------------------------------------------------------------
-- v_global_totals
-- Single-row summary of global production and consumption
-- for the latest year available, per commodity.
-- Used by Overview KPI cards.
-- -------------------------------------------------------------
CREATE OR REPLACE VIEW v_global_totals AS
SELECT
    fe.year,
    dp.commodity,
    dp.unit,
    dp.direction,
    SUM(fe.value)  AS global_total
FROM fact_energy  fe
JOIN dim_product  dp ON dp.product_id = fe.product_id
GROUP BY fe.year, dp.commodity, dp.unit, dp.direction
;

-- -------------------------------------------------------------
-- v_region_aggregate
-- Regional roll-ups excluded from country-level fact tables.
-- Produced by summing dim_country rows within each region and does NOT rely on the regional aggregate rows in the raw CSVs.
-- -------------------------------------------------------------
CREATE OR REPLACE VIEW v_region_aggregate AS
SELECT
    dc.region,
    fe.year,
    t.decade,
    t.era,
    dp.commodity,
    dp.direction,
    dp.unit,
    SUM(fe.value)  AS total_value
FROM fact_energy  fe
JOIN dim_country  dc ON dc.iso3       = fe.iso3
JOIN dim_time     t  ON t.year        = fe.year
JOIN dim_product  dp ON dp.product_id = fe.product_id
GROUP BY dc.region, fe.year, t.decade, t.era, dp.commodity, dp.direction, dp.unit
;