"""
DONGO — Phase 3a: K-Means Country Energy Profile Clustering
============================================================
Segments countries into energy profile clusters based on production,
consumption, net balance ratio, and growth metrics (2000–2023).

Run with:
    uv run python mining/clustering.py

Outputs:
    mining/cluster_results.csv
    mining/scaler.joblib
    mining/plots/elbow_curve.png
    mining/plots/cluster_scatter.png
    mining/plots/cluster_scatter_gas.png
    dim_country.cluster_id updated in dongo.duckdb

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
KNOWN ISSUES FIXED (v2)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

FIX 1 — Guyana growth-rate outlier collapsing Cluster 3
--------------------------------------------------------
WHAT HAPPENED:
  In the first run, Guyana received its own dedicated cluster (Cluster 3,
  1 country) because its oil_prod_growth value was 39,118% — roughly 40×
  larger than the next highest country. This happened because Guyana's
  oil production was effectively zero in 2000 (first data point ≈ 0 kbd)
  but grew to ~100 kbd by 2023 after the Stabroek offshore field came
  online (~2019). The percentage formula (last - first) / (first + 1) × 100
  amplifies any country that starts from a near-zero base, regardless of
  whether the absolute change is economically significant.

  K-Means uses Euclidean distance on the scaled feature space. After
  StandardScaler, Guyana's growth score was ~14 standard deviations above
  the mean — so far from every other point that the algorithm allocated an
  entire centroid just to contain it, wasting one of our four clusters.

HOW IT WAS FIXED:
  oil_prod_growth is now winsorised (clipped) at the 95th percentile of
  the distribution BEFORE scaling. Any value above that cap is set to the
  cap value. This preserves the ordering (high-growth countries still score
  higher than low-growth ones) but prevents a single extreme value from
  dominating the distance calculations. The raw unclipped value is still
  stored in cluster_results.csv as oil_prod_growth_raw so it remains
  visible for the report.

  95th percentile was chosen over 99th because with only 48 countries the
  99th percentile is just the top country (Guyana itself). 95th ≈ top 2–3
  countries, which is a more stable cutoff.

FIX 2 — CLUSTER_LABELS dict was statically assigned and wrong
--------------------------------------------------------------
WHAT HAPPENED:
  The label names (Major Exporters / Large Consumers / Small Balanced /
  Emerging Producers) were hard-coded to cluster IDs 0–3. K-Means does not
  guarantee which numeric ID maps to which energy profile — the assignment
  depends on centroid initialisation and the data geometry. In the first run:
    • Cluster 0 (labelled "Major Exporters") actually contained China,
      Brazil, Nigeria — large consumers with negative net balance (−0.12).
    • Cluster 1 (labelled "Large Consumers") actually contained Saudi
      Arabia, Iran, Canada — the real net exporters (net balance +0.58).
  The labels were the exact opposite of reality.

HOW IT WAS FIXED:
  After fitting, the script inspects the mean net_balance_ratio per cluster
  and dynamically assigns the semantic label based on actual cluster
  characteristics:
    • Highest net_balance_ratio  → "Major Net Exporters"
    • Most negative ratio        → "Large Net Importers"
    • Highest avg_oil_prod among remaining → "Dominant Producers"
    • Remaining                  → "Small / Balanced Economies"
  This remap runs every time, so the labels stay correct even if the
  cluster IDs shift between runs or when k is changed.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

from __future__ import annotations

import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MINING_DIR = PROJECT_ROOT / "mining"
PLOTS_DIR = MINING_DIR / "plots"

YEAR_MIN = 2000
YEAR_MAX = 2023
MIN_DATA_YEARS = 10   # country must have ≥10 years of data in range
K_RANGE = range(2, 11)
K_FINAL = 4
RANDOM_STATE = 42

# product_id mapping (from dim_product in the warehouse)
PROD_OIL = 1   # oil production
PROD_GAS = 3   # gas production
CONS_OIL = 2   # oil consumption
CONS_GAS = 4   # gas consumption

# ---------------------------------------------------------------------------
# Imports (after path setup so db.py resolves correctly)
# ---------------------------------------------------------------------------

sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from db import get_connection, query  # noqa: E402


# ---------------------------------------------------------------------------
# Extract
# ---------------------------------------------------------------------------

def extract() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Pull energy values and country metadata from DuckDB.

    Returns
    -------
    energy : DataFrame  — fact_energy rows for 2000–2023
    countries : DataFrame — dim_country (iso3, country_name, region)
    """
    energy = query(
        """
        SELECT
            fe.iso3,
            fe.year,
            fe.product_id,
            fe.value
        FROM fact_energy fe
        WHERE fe.year BETWEEN ? AND ?
          AND fe.value IS NOT NULL
        """,
        params=[YEAR_MIN, YEAR_MAX],
    )

    countries = query(
        "SELECT iso3, country_name, region FROM dim_country"
    )

    print(f"[extract] energy rows: {len(energy):,}")
    print(f"[extract] countries in dim_country: {len(countries):,}")
    return energy, countries


# ---------------------------------------------------------------------------
# Transform — feature engineering
# ---------------------------------------------------------------------------

def _pivot_avg(energy: pd.DataFrame, product_id: int, col_name: str) -> pd.Series:
    """Return mean value per iso3 for a given product_id."""
    sub = energy[energy["product_id"] == product_id]
    return sub.groupby("iso3")["value"].mean().rename(col_name)


def _oil_prod_growth(energy: pd.DataFrame) -> pd.DataFrame:
    """
    Oil production growth rate: (value_last - value_first) / (value_first + 1) * 100
    Uses earliest/latest available year within range if 2000 or 2023 is missing.

    Returns a two-column DataFrame:
      oil_prod_growth      — winsorised at the 95th percentile (used for clustering)
      oil_prod_growth_raw  — original unclipped value (stored in CSV for reporting)

    WHY WINSORISE:
      Countries that started from near-zero production (e.g. Guyana, which had
      effectively 0 kbd in 2000 but ~100 kbd by 2023 after Stabroek came online)
      produce astronomically large percentage growth values (39,000%+). After
      StandardScaler these outliers sit 14+ standard deviations from the mean,
      causing K-Means to waste an entire cluster centroid on a single country.
      Clipping at the 95th percentile preserves the rank ordering — fast-growing
      countries still score higher — while preventing any single point from
      dominating the Euclidean distance calculations.
    """
    sub = energy[energy["product_id"] == PROD_OIL].sort_values("year")
    first = sub.groupby("iso3")["value"].first()
    last = sub.groupby("iso3")["value"].last()
    raw = (last - first) / (first.abs() + 1) * 100

    cap = raw.quantile(0.95)
    clipped = raw.clip(upper=cap)

    return pd.DataFrame({
        "oil_prod_growth": clipped,
        "oil_prod_growth_raw": raw,
    })


def transform(energy: pd.DataFrame, countries: pd.DataFrame) -> pd.DataFrame:
    """
    Build one row per country with clustering features.

    Features used for clustering (all passed through StandardScaler)
    ----------------------------------------------------------------
    avg_oil_prod       mean oil production 2000–2023 (kbd)
    avg_gas_prod       mean gas production 2000–2023 (bcm/yr)
    avg_oil_cons       mean oil consumption 2000–2023 (kbd)
    avg_gas_cons       mean gas consumption 2000–2023 (bcm/yr)
    net_balance_ratio  (avg_prod_oil - avg_cons_oil) / (avg_prod_oil + avg_cons_oil + 1)
    oil_prod_growth    oil production growth rate 2000→2023 (%), winsorised at 95th pct

    Additional column stored in CSV but NOT used for clustering
    -----------------------------------------------------------
    oil_prod_growth_raw  unclipped growth rate (for reporting / audit trail)
    """
    avg_oil_prod = _pivot_avg(energy, PROD_OIL, "avg_oil_prod")
    avg_gas_prod = _pivot_avg(energy, PROD_GAS, "avg_gas_prod")
    avg_oil_cons = _pivot_avg(energy, CONS_OIL, "avg_oil_cons")
    avg_gas_cons = _pivot_avg(energy, CONS_GAS, "avg_gas_cons")
    growth_df = _oil_prod_growth(energy)   # two-column DataFrame (clipped + raw)

    features = (
        pd.concat([avg_oil_prod, avg_gas_prod, avg_oil_cons, avg_gas_cons, growth_df], axis=1)
        .reset_index()
        .rename(columns={"index": "iso3"})
    )

    # net balance ratio (oil-based — most comparable across countries)
    features["net_balance_ratio"] = (
        (features["avg_oil_prod"] - features["avg_oil_cons"])
        / (features["avg_oil_prod"] + features["avg_oil_cons"] + 1)
    )

    # merge country metadata
    df = countries.merge(features, on="iso3", how="inner")

    # coverage filter: country must appear in ≥ MIN_DATA_YEARS of energy records
    year_counts = (
        energy[energy["product_id"] == PROD_OIL]
        .groupby("iso3")["year"]
        .nunique()
        .rename("data_years")
    )
    df = df.merge(year_counts, on="iso3", how="left")
    before = len(df)
    df = df[df["data_years"] >= MIN_DATA_YEARS].copy()
    print(f"[transform] dropped {before - len(df)} countries with <{MIN_DATA_YEARS} data years")

    # drop countries where all numeric features are zero or null
    feature_cols = ["avg_oil_prod", "avg_gas_prod", "avg_oil_cons", "avg_gas_cons",
                    "net_balance_ratio", "oil_prod_growth"]
    before = len(df)
    df = df[~df[feature_cols].isnull().all(axis=1)]
    df = df[~(df[feature_cols].fillna(0) == 0).all(axis=1)]
    print(f"[transform] dropped {before - len(df)} all-zero/null countries")

    # fill remaining NaN in features with 0
    df[feature_cols] = df[feature_cols].fillna(0)
    df["oil_prod_growth_raw"] = df["oil_prod_growth_raw"].fillna(0)

    # report the cap that was applied
    raw_max = df["oil_prod_growth_raw"].max()
    clipped_max = df["oil_prod_growth"].max()
    n_clipped = (df["oil_prod_growth_raw"] > clipped_max).sum()
    print(
        f"[transform] oil_prod_growth winsorised at 95th pct = {clipped_max:.1f}% "
        f"(raw max = {raw_max:.1f}%, {n_clipped} country/countries clipped)"
    )

    print(f"[transform] final feature matrix: {len(df)} countries × {len(feature_cols)} features")
    return df, feature_cols


# ---------------------------------------------------------------------------
# Fit — elbow method + final K-Means
# ---------------------------------------------------------------------------

def fit(df: pd.DataFrame, feature_cols: list[str]) -> tuple[KMeans, StandardScaler, np.ndarray]:
    """
    1. Normalise features with StandardScaler.
    2. Run elbow method for k=2..10, plot inertia.
    3. Fit final K-Means with K_FINAL clusters.

    Returns
    -------
    model   : fitted KMeans
    scaler  : fitted StandardScaler
    X_scaled: normalised feature matrix
    """
    X = df[feature_cols].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # --- elbow curve ---
    inertias = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(list(K_RANGE), inertias, marker="o", color="#2196F3", linewidth=2)
    ax.axvline(K_FINAL, color="#F44336", linestyle="--", label=f"Chosen k={K_FINAL}")
    ax.set_xlabel("Number of Clusters (k)", fontsize=12)
    ax.set_ylabel("Inertia (Within-cluster SSE)", fontsize=12)
    ax.set_title("K-Means Elbow Curve — Country Energy Profiles", fontsize=13)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "elbow_curve.png", dpi=150)
    plt.close(fig)
    print(f"[fit] elbow curve saved → {PLOTS_DIR / 'elbow_curve.png'}")

    # --- final model ---
    model = KMeans(n_clusters=K_FINAL, random_state=RANDOM_STATE, n_init=10)
    model.fit(X_scaled)
    print(f"[fit] K-Means fitted with k={K_FINAL}, inertia={model.inertia_:.2f}")
    return model, scaler, X_scaled


# ---------------------------------------------------------------------------
# Evaluate — scatter plots + cluster summaries
# ---------------------------------------------------------------------------

CLUSTER_PALETTE = ["#E53935", "#1E88E5", "#43A047", "#FB8C00"]

# Semantic labels are assigned DYNAMICALLY in remap_cluster_labels() below.
# Do NOT hard-code cluster IDs here — K-Means does not guarantee which numeric
# ID maps to which energy profile. The mapping is inferred from the actual
# cluster statistics after fitting.
CLUSTER_LABELS: dict[int, str] = {}


def remap_cluster_labels(df: pd.DataFrame) -> dict[int, str]:
    """
    Inspect actual cluster statistics and assign human-readable labels.

    WHY THIS IS NEEDED:
      K-Means initialises centroids randomly (even with random_state=42, the
      final centroid numbering is an implementation detail, not a semantic
      guarantee). In the first run of this script, the label dict was
      hard-coded as {0: "Major Exporters", 1: "Large Consumers", ...} but
      Cluster 0 actually contained China, Brazil and Nigeria (net importers)
      while Cluster 1 held Saudi Arabia and Iran (net exporters) — the exact
      opposite of the labels. This function reads the actual per-cluster mean
      net_balance_ratio and avg_oil_prod to assign labels that reflect reality.

    Assignment logic
    ----------------
    1. Highest mean net_balance_ratio  → "Major Net Exporters"
       (these countries produce far more than they consume)
    2. Most negative mean net_balance_ratio → "Large Net Importers"
       (high consumption relative to production)
    3. Of the two remaining clusters, the one with higher avg_oil_prod
       → "Dominant Producers" (large absolute output, roughly balanced)
    4. The last remaining cluster → "Small / Balanced Economies"
    """
    stats = df.groupby("cluster_id").agg(
        net_bal=("net_balance_ratio", "mean"),
        oil_prod=("avg_oil_prod", "mean"),
    )

    remaining = list(stats.index)
    labels: dict[int, str] = {}

    # 1. Major exporters — highest net balance ratio
    exporters = stats.loc[remaining, "net_bal"].idxmax()
    labels[exporters] = "Major Net Exporters"
    remaining.remove(exporters)

    # 2. Large importers — most negative net balance ratio
    importers = stats.loc[remaining, "net_bal"].idxmin()
    labels[importers] = "Large Net Importers"
    remaining.remove(importers)

    # 3. Dominant producers — higher avg oil prod of the two left
    dominant = stats.loc[remaining, "oil_prod"].idxmax()
    labels[dominant] = "Dominant Producers"
    remaining.remove(dominant)

    # 4. Everything else
    labels[remaining[0]] = "Small / Balanced Economies"

    print("\n[remap] Dynamic cluster label assignment:")
    for cid, lbl in sorted(labels.items()):
        nb = stats.loc[cid, "net_bal"]
        op = stats.loc[cid, "oil_prod"]
        print(f"  Cluster {cid} → '{lbl}'  (net_bal={nb:.3f}, avg_oil_prod={op:.1f} kbd)")

    return labels


def _scatter_plot(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    filename: str,
    x_label: str,
    y_label: str,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(11, 7))
    for cid in sorted(df["cluster_id"].unique()):
        sub = df[df["cluster_id"] == cid]
        ax.scatter(
            sub[x_col],
            sub[y_col],
            label=f"Cluster {cid}: {CLUSTER_LABELS.get(cid, '')}",
            color=CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)],
            s=60,
            alpha=0.8,
            edgecolors="white",
            linewidths=0.5,
        )
        # annotate top 5 countries per cluster by x-axis value
        top = sub.nlargest(5, x_col)
        for _, row in top.iterrows():
            ax.annotate(
                row["iso3"],
                (row[x_col], row[y_col]),
                fontsize=7,
                xytext=(4, 2),
                textcoords="offset points",
                color="#333333",
            )
    ax.set_xlabel(x_label, fontsize=11)
    ax.set_ylabel(y_label, fontsize=11)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / filename, dpi=150)
    plt.close(fig)
    print(f"[evaluate] scatter saved → {PLOTS_DIR / filename}")


def evaluate(df: pd.DataFrame) -> None:
    """Generate scatter plots and print cluster summary table."""
    global CLUSTER_LABELS
    CLUSTER_LABELS = remap_cluster_labels(df)

    # Oil scatter
    _scatter_plot(
        df,
        x_col="avg_oil_prod",
        y_col="net_balance_ratio",
        filename="cluster_scatter.png",
        x_label="Avg Oil Production 2000–2023 (kbd)",
        y_label="Net Balance Ratio (Oil)",
        title="Country Energy Clusters — Oil Production vs Net Balance",
    )

    # Gas scatter
    _scatter_plot(
        df,
        x_col="avg_gas_prod",
        y_col="avg_gas_cons",
        filename="cluster_scatter_gas.png",
        x_label="Avg Gas Production 2000–2023 (bcm/yr)",
        y_label="Avg Gas Consumption 2000–2023 (bcm/yr)",
        title="Country Energy Clusters — Gas Production vs Consumption",
    )

    # Summary table
    print("\n── Cluster Summary ──────────────────────────────────────────")
    summary = (
        df.groupby("cluster_id")
        .agg(
            country_count=("iso3", "count"),
            avg_oil_prod=("avg_oil_prod", "mean"),
            avg_oil_cons=("avg_oil_cons", "mean"),
            net_bal_ratio=("net_balance_ratio", "mean"),
            oil_growth_pct=("oil_prod_growth", "mean"),
        )
        .round(2)
    )
    print(summary.to_string())

    print("\n── Top 3 Countries per Cluster (by avg oil production) ──────")
    for cid in sorted(df["cluster_id"].unique()):
        top = (
            df[df["cluster_id"] == cid]
            .nlargest(3, "avg_oil_prod")[["country_name", "region", "avg_oil_prod"]]
        )
        print(f"\nCluster {cid} — {CLUSTER_LABELS.get(cid, '')}:")
        print(top.to_string(index=False))

    print("\n── Region distribution per cluster ──────────────────────────")
    region_dist = (
        df.groupby(["cluster_id", "region"])["iso3"]
        .count()
        .unstack(fill_value=0)
    )
    print(region_dist.to_string())


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

def save(df: pd.DataFrame, model: KMeans, scaler: StandardScaler) -> None:
    """
    Write:
    - mining/cluster_results.csv
    - mining/scaler.joblib
    - dim_country.cluster_id column in dongo.duckdb
    """
    MINING_DIR.mkdir(parents=True, exist_ok=True)

    # CSV
    output_cols = [
        "iso3", "country_name", "region", "cluster_id",
        "avg_oil_prod", "avg_gas_prod", "avg_oil_cons", "avg_gas_cons",
        "net_balance_ratio", "oil_prod_growth", "oil_prod_growth_raw",
    ]
    df[output_cols].sort_values(["cluster_id", "country_name"]).to_csv(
        MINING_DIR / "cluster_results.csv", index=False
    )
    print(f"[save] cluster_results.csv → {MINING_DIR / 'cluster_results.csv'}")

    # Scaler
    joblib.dump(scaler, MINING_DIR / "scaler.joblib")
    print(f"[save] scaler.joblib → {MINING_DIR / 'scaler.joblib'}")

    # DuckDB — write cluster_id back to dim_country
    con = get_connection(read_only=False)
    try:
        # Add column if it doesn't exist yet
        existing = con.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'dim_country' AND column_name = 'cluster_id'"
        ).fetchall()
        if not existing:
            con.execute("ALTER TABLE dim_country ADD COLUMN cluster_id INTEGER")
            print("[save] added cluster_id column to dim_country")

        # Reset all to NULL first, then update
        con.execute("UPDATE dim_country SET cluster_id = NULL")

        updates = df[["iso3", "cluster_id"]].values.tolist()
        for iso3, cid in updates:
            con.execute(
                "UPDATE dim_country SET cluster_id = ? WHERE iso3 = ?",
                [int(cid), iso3],
            )

        written = con.execute(
            "SELECT COUNT(*) FROM dim_country WHERE cluster_id IS NOT NULL"
        ).fetchone()[0]
        print(f"[save] cluster_id written to {written} rows in dim_country")
        con.commit()
    finally:
        con.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("DONGO — Phase 3a: K-Means Country Clustering")
    print("=" * 60)

    # 1. Extract
    energy, countries = extract()

    # 2. Transform
    df, feature_cols = transform(energy, countries)

    # 3. Fit
    model, scaler, X_scaled = fit(df, feature_cols)

    # 4. Assign cluster labels
    df["cluster_id"] = model.labels_

    # 5. Evaluate (plots + summary)
    evaluate(df)

    # 6. Save outputs
    save(df, model, scaler)

    # Final summary
    print("\n── Final Cluster Sizes ───────────────────────────────────────")
    sizes = df["cluster_id"].value_counts().sort_index()
    for cid, count in sizes.items():
        print(f"  Cluster {cid} ({CLUSTER_LABELS.get(cid, '?'):20s}): {count} countries")

    print("\n✓ Phase 3a complete.")
    print(f"  Plots   → {PLOTS_DIR}")
    print(f"  Results → {MINING_DIR / 'cluster_results.csv'}")
    print(f"  Scaler  → {MINING_DIR / 'scaler.joblib'}")
    print("  dim_country.cluster_id updated in dongo.duckdb")


if __name__ == "__main__":
    main()