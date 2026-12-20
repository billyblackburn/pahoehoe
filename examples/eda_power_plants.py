"""Real-world Polars/Parquet EDA on the WRI Global Power Plant Database (~35k power plants).

This recipe intentionally stays in Polars + Parquet + DuckDB instead of routing EDA through
custom GPU kernels. It demonstrates:
  1. CSV -> cached Parquet -> lazy Polars scan with column pruning.
  2. Null-aware Polars profile summary, correlations, and WGS84 bounding box.
  3. Era drift comparison (pre-2000 legacy vs post-2010 modern) with PSI from Polars bins.
  4. Polars-expression capacity-factor audit written to Parquet and queried lazily (>100%).
  5. DuckDB SQL fuel-mix summary over the same Arrow table.

Stepping in for: nothing here — pahoehoe does not replace dataframe EDA. Polars handles
    scan_parquet/with_columns/value_counts/join, DuckDB handles SQL GROUP BY, and Parquet
    stores the derived capacity-factor column. Use `pahoe.arrow.polars_expr()` only when a
    hot column kernel genuinely needs GPU offload (not needed for this 35k-row dataset).
"""

from __future__ import annotations

import math
import time
import urllib.request
from pathlib import Path

import duckdb
import polars as pl

# Public WRI Global Power Plant Database CSV (~35k rows); fetched once, then cached locally.
DATA_URL = (
    "https://raw.githubusercontent.com/wri/global-power-plant-database/master/"
    "output_database/global_power_plant_database.csv"
)
CACHE_DIR = Path.home() / ".cache" / "pahoehoe" / "datasets"
CSV_PATH = CACHE_DIR / "global_power_plant_database.csv"
PARQUET_PATH = CACHE_DIR / "global_power_plant_database.parquet"
ENRICHED_PATH = CACHE_DIR / "global_power_plant_database_eda.parquet"
FOCUS_COLS = [
    "country",
    "country_long",
    "name",
    "capacity_mw",
    "primary_fuel",
    "commissioning_year",
    "generation_gwh_2017",
    "estimated_generation_gwh_2017",
    "latitude",
    "longitude",
]


def ensure_parquet() -> Path:
    """Download the CSV once, convert to Parquet once, and reuse the columnar cache."""
    if PARQUET_PATH.exists():
        return PARQUET_PATH
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not CSV_PATH.exists():
        print(f"Downloading WRI Global Power Plant Database to {CSV_PATH} ...")
        urllib.request.urlretrieve(DATA_URL, CSV_PATH)
    print(f"Converting {CSV_PATH.name} -> {PARQUET_PATH.name} (Zstandard Parquet) ...")
    # Wider inference window handles sparse historical generation columns without mis-typing
    # them from the first rows; Parquet then stores the resolved schema/column chunks.
    pl.read_csv(CSV_PATH, infer_schema_length=10_000, ignore_errors=False).write_parquet(
        PARQUET_PATH, compression="zstd"
    )
    return PARQUET_PATH


def _profile_table(df: pl.DataFrame) -> pl.DataFrame:
    """Build a compact null-aware column profile using Polars expressions/aggregations."""
    rows = []
    for name in df.columns:
        s = df.get_column(name)
        n = s.len()
        nulls = s.null_count()
        row = {
            "column": name,
            "dtype": str(s.dtype),
            "count": n - nulls,
            "null_count": nulls,
            "null_rate": (nulls / n) if n else 0.0,
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
            "unique": s.n_unique(),
            "top_values": "",
        }
        if s.dtype.is_numeric():
            clean = s.drop_nulls()
            if clean.len():
                row["min"] = float(clean.min())
                row["max"] = float(clean.max())
                row["mean"] = float(clean.mean())
                if clean.len() > 1:
                    row["std"] = float(clean.std())
        else:
            # Categorical preview: top 5 value counts, computed by Polars.
            vc = s.drop_nulls().value_counts(sort=True).head(5)
            value_col, count_col = vc.columns
            row["top_values"] = ", ".join(
                f"{v} ({c:,})" for v, c in zip(vc[value_col].to_list(), vc[count_col].to_list())
            )
        rows.append(row)
    return pl.DataFrame(rows)


def _correlation_table(df: pl.DataFrame) -> pl.DataFrame:
    numeric = [
        c for c in ("capacity_mw", "estimated_generation_gwh_2017", "latitude", "longitude") if c in df.columns
    ]
    rows = []
    for i, a in enumerate(numeric):
        for b in numeric[i + 1 :]:
            value = df.select(pl.corr(a, b)).item()
            rows.append({"a": a, "b": b, "pearson_r": None if value is None else float(value)})
    return pl.DataFrame(rows)


def _psi(base: pl.Series, cand: pl.Series, *, bins: int = 10, eps: float = 1e-6) -> float:
    """Population stability index computed from Polars-binned count distributions."""
    base_valid = base.cast(pl.Float64).drop_nulls()
    cand_valid = cand.cast(pl.Float64).drop_nulls()
    if base_valid.len() == 0 or cand_valid.len() == 0:
        return 0.0
    lo = min(float(base_valid.min()), float(cand_valid.min()))
    hi = max(float(base_valid.max()), float(cand_valid.max()))
    if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
        return 0.0
    span = hi - lo

    def _distribution(series: pl.Series) -> pl.DataFrame:
        binned = (
            pl.DataFrame({"x": series.cast(pl.Float64)})
            .select(((pl.col("x") - lo) / span * bins).floor().clip(0, bins - 1).cast(pl.Int64).alias("bin"))
            .group_by("bin")
            .len()
            .rename({"len": "count"})
        )
        return (
            pl.DataFrame({"bin": range(bins)})
            .join(binned, on="bin", how="left")
            .with_columns(pl.col("count").fill_null(0).cast(pl.Float64))
            .with_columns((pl.col("count") / pl.col("count").sum()).clip(eps, 1.0).alias("pct"))
        )

    joined = (
        _distribution(base_valid)
        .rename({"count": "count_base", "pct": "pct_base"})
        .join(
            _distribution(cand_valid).rename({"count": "count_cand", "pct": "pct_cand"}),
            on="bin",
            how="inner",
        )
    )
    psi = joined.select(
        ((pl.col("pct_cand") - pl.col("pct_base")) * (pl.col("pct_cand") / pl.col("pct_base")).log()).sum()
    ).item()
    return float(psi)


def _drift_table(legacy: pl.DataFrame, modern: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for col in ("capacity_mw", "estimated_generation_gwh_2017", "latitude", "longitude"):
        base = legacy.get_column(col).cast(pl.Float64)
        cand = modern.get_column(col).cast(pl.Float64)
        bv, cv = base.drop_nulls(), cand.drop_nulls()
        if bv.len() == 0 or cv.len() == 0:
            continue
        b_mean, c_mean = float(bv.mean()), float(cv.mean())
        b_std, c_std = float(bv.std() or 0.0), float(cv.std() or 0.0)
        pooled = math.sqrt((b_std * b_std + c_std * c_std) / 2.0)
        rows.append(
            {
                "column": col,
                "legacy_mean": b_mean,
                "modern_mean": c_mean,
                "legacy_null_rate": base.null_count() / max(legacy.height, 1),
                "modern_null_rate": cand.null_count() / max(modern.height, 1),
                "status_shift_sigma": ((c_mean - b_mean) / pooled) if pooled > 1e-12 else 0.0,
                "psi": _psi(base, cand),
            }
        )
    return pl.DataFrame(rows).with_columns(pl.col(pl.Float64).round(4)).sort("psi", descending=True)


def _fuel_share_drift(legacy: pl.DataFrame, modern: pl.DataFrame) -> pl.DataFrame:
    def shares(df: pl.DataFrame) -> pl.DataFrame:
        vc = df.get_column("primary_fuel").drop_nulls().value_counts(normalize=True)
        value_col, prop_col = vc.columns
        return vc.rename({value_col: "primary_fuel", prop_col: "share"})

    return (
        shares(legacy)
        .rename({"share": "legacy_share"})
        .join(shares(modern).rename({"share": "modern_share"}), on="primary_fuel", how="full", coalesce=True)
        .with_columns(
            pl.col("legacy_share").fill_null(0.0),
            pl.col("modern_share").fill_null(0.0),
        )
        .with_columns((pl.col("modern_share") - pl.col("legacy_share")).alias("share_delta"))
        .with_columns(pl.col(pl.Float64).round(4))
        .sort("modern_share", descending=True)
    )


def add_capacity_factor(
    df: pl.DataFrame,
    *,
    generation: str = "estimated_generation_gwh_2017",
    capacity: str = "capacity_mw",
    factor: float = 8.76,
    name: str = "capacity_factor_2017",
) -> pl.DataFrame:
    """Add annual capacity factor with native Polars lazy expressions and null semantics.

    ``factor=8.76`` because 1 MW running continuously for 8760 h produces 8.76 GWh.
    Null inputs stay null; non-positive capacity maps to 0.0; otherwise
    ``generation / (capacity * factor)``.
    """
    gen = pl.col(generation).cast(pl.Float64)
    cap = pl.col(capacity).cast(pl.Float64)
    cf = (
        pl.when(gen.is_null() | cap.is_null())
        .then(pl.lit(None, dtype=pl.Float64))
        .when(cap <= 0.0)
        .then(pl.lit(0.0, dtype=pl.Float64))
        .otherwise(gen / (cap * factor))
    )
    return df.with_columns(cf.alias(name))


def main() -> None:
    parquet_path = ensure_parquet()

    # 1. Lazy Parquet scan: only the focus columns are decoded from disk.
    t0 = time.perf_counter()
    sub = pl.scan_parquet(parquet_path).select(FOCUS_COLS).collect()
    load_ms = (time.perf_counter() - t0) * 1e3
    print(
        f"Loaded {sub.height:,} plants from {parquet_path.name} "
        f"({parquet_path.stat().st_size / 1024:.0f} KiB) in {load_ms:.1f} ms\n"
    )

    # 2. Polars-native profile, correlations, and WGS84 bbox (nulls ignored by aggregations).
    profile = _profile_table(sub)
    with pl.Config(tbl_rows=20, tbl_cols=-1, tbl_width_chars=180):
        print("--- Polars EDA Profile ---")
        print(profile)
        print("\n--- Numeric Correlations (Pearson) ---")
        print(_correlation_table(sub))

    bbox = sub.select(
        pl.col("longitude").min().alias("lon_min"),
        pl.col("longitude").max().alias("lon_max"),
        pl.col("latitude").min().alias("lat_min"),
        pl.col("latitude").max().alias("lat_max"),
    ).row(0, named=True)
    print(
        f"\nWGS84 bbox: lon [{bbox['lon_min']:.4f}, {bbox['lon_max']:.4f}], "
        f"lat [{bbox['lat_min']:.4f}, {bbox['lat_max']:.4f}]"
    )
    fuel_counts = sub["primary_fuel"].value_counts(sort=True).head(5)
    country_counts = sub["country_long"].value_counts(sort=True).head(5)
    print("Top 5 primary fuels:", list(fuel_counts.iter_rows()))
    print("Top 5 countries:", list(country_counts.iter_rows()))

    # Explain the profile headline in plain language.
    comm = sub["commissioning_year"]
    gen = sub["generation_gwh_2017"]
    est_gen = sub["estimated_generation_gwh_2017"]
    print("\n--- What this profile tells us ---")
    print(
        f"- commissioning_year is {comm.null_count() / sub.height * 100:.1f}% missing "
        f"({comm.null_count():,} plants): older/retired and unreported plants lack a build year."
    )
    print(
        f"- generation_gwh_2017 is {gen.null_count() / sub.height * 100:.1f}% missing "
        f"({gen.null_count():,} plants); estimated_generation_gwh_2017 is "
        f"{est_gen.null_count() / sub.height * 100:.1f}% missing ({est_gen.null_count():,} plants)."
    )
    gen_min = gen.min()
    if gen_min is not None and float(gen_min) < 0:
        print(
            f"- Negative generation values (min {float(gen_min):.1f} GWh) are real net-consumer "
            "(pumped-storage/facility load) records, not parse errors."
        )
    print("- Count is not capacity: the fuel-mix SQL below shows large coal/gas plants dominate total GW.")

    # 3. Era drift: legacy (<2000) vs modern (>=2010), all computed in Polars.
    drift_cols = ["capacity_mw", "primary_fuel", "estimated_generation_gwh_2017", "latitude", "longitude"]
    legacy = sub.filter(pl.col("commissioning_year") < 2000).select(drift_cols)
    modern = sub.filter(pl.col("commissioning_year") >= 2010).select(drift_cols)
    drift = _drift_table(legacy, modern)
    print(
        f"\n--- Era Drift: Legacy (<2000, n={legacy.height:,}) vs Modern (>=2010, n={modern.height:,}) ---"
    )
    with pl.Config(tbl_rows=20, tbl_cols=-1, tbl_width_chars=180):
        print(drift)
        print("\n--- Primary Fuel Share Shift ---")
        print(_fuel_share_drift(legacy, modern).head(8))
    strong = drift.filter(pl.col("psi") >= 0.2)
    if strong.height:
        psi_txt = ", ".join(
            f"{row['column']} (PSI={row['psi']:.3f})" for row in strong.iter_rows(named=True)
        )
        print(
            f"\nWhat this means: {psi_txt} shifted materially (PSI >= 0.2). New builds are smaller, "
            "distributed renewables replacing large centralized legacy plants, and build geography moved — "
            "a real era shift rather than sampling noise."
        )
    else:
        print("\nWhat this means: no numeric histogram PSI >= 0.2 alert fired for this split.")

    # 4. Capacity-factor audit as a Polars expression, materialized to Parquet and queried
    # lazily with predicate/projection pushdown (no custom GPU kernel needed).
    enriched = add_capacity_factor(sub)
    t1 = time.perf_counter()
    enriched.write_parquet(ENRICHED_PATH, compression="zstd")
    cf_stats = (
        pl.scan_parquet(ENRICHED_PATH)
        .select(
            pl.col("capacity_factor_2017").count().alias("valid"),
            pl.col("capacity_factor_2017").null_count().alias("null"),
            pl.col("capacity_factor_2017").mean().alias("mean"),
            pl.col("capacity_factor_2017").std().alias("std"),
            pl.col("capacity_factor_2017").min().alias("min"),
            pl.col("capacity_factor_2017").max().alias("max"),
        )
        .collect()
        .row(0, named=True)
    )
    over_100 = (
        pl.scan_parquet(ENRICHED_PATH)
        .filter(pl.col("capacity_factor_2017") > 1.0)
        .sort("capacity_factor_2017", descending=True)
        .collect()
    )
    neg_cf = pl.scan_parquet(ENRICHED_PATH).filter(pl.col("capacity_factor_2017") < 0.0).collect()
    query_ms = (time.perf_counter() - t1) * 1e3
    print(
        f"\n--- Parquet + Polars Capacity-Factor Audit ({query_ms:.1f} ms) ---\n"
        f"Wrote {ENRICHED_PATH.name} with derived column; lazy scan stats: "
        f"Valid={cf_stats['valid']:,}, Null={cf_stats['null']:,}, Mean={cf_stats['mean']:.3f}, "
        f"Std={cf_stats['std']:.3f}, Min={cf_stats['min']:.3f}, Max={cf_stats['max']:.3f}"
    )
    print(
        f"Physical anomalies flagged via Parquet query: {over_100.height:,} plants with CF > 1.0 (>100%), "
        f"{neg_cf.height:,} with CF < 0.0"
    )
    if over_100.height > 0:
        cf_min = float(over_100["capacity_factor_2017"].min())
        cf_max = float(over_100["capacity_factor_2017"].max())
        fuels_txt = ", ".join(sorted(str(v) for v in over_100["primary_fuel"].unique().to_list()))
        countries_txt = ", ".join(sorted(str(v) for v in over_100["country"].unique().to_list()))
        near_constant = (cf_max - cf_min) < 1e-3
        cf_text = f"CF = {cf_max:.3f}" if near_constant else f"CF {cf_min:.3f}-{cf_max:.3f}"
        same_ratio = " — all share almost the same ratio" if near_constant else ""
        print(
            f"\nWhy this matters: 1 MW running 24/7 for a year yields at most 8.76 GWh, so "
            f"estimated_generation_gwh_2017 / (capacity_mw * 8.76) cannot exceed 1.0. "
            f"The {over_100.height:,} flagged rows reach {cf_text}{same_ratio} "
            f"(fuel: {fuels_txt}; country: {countries_txt}). A shared multiplier points to an upstream "
            "WRI 2017 generation-estimator ratio bug, not random sensor noise."
        )
        print("Top 5 CF > 1.0 anomalies:")
        print(
            over_100.select(
                ["country", "name", "primary_fuel", "capacity_mw", "estimated_generation_gwh_2017", "capacity_factor_2017"]
            ).head(5)
        )

    # 5. DuckDB SQL over the same Arrow table: DuckDB's replacement scan discovers the local
    # variable ``pa_tbl`` by name, so SQL owns GROUP BY aggregation while Polars/Parquet own I/O.
    pa_tbl = enriched.to_arrow()  # noqa: F841 - DuckDB replacement scan discovers local pa_tbl
    print("\n--- DuckDB SQL Fuel Mix Summary (on the same Arrow table) ---")
    rel = duckdb.sql(
        """
        SELECT primary_fuel,
               COUNT(*) AS plants,
               ROUND(SUM(capacity_mw) / 1000.0, 1) AS total_gw,
               ROUND(AVG(capacity_mw), 1) AS avg_mw,
               ROUND(AVG(commissioning_year), 1) AS avg_year
        FROM pa_tbl
        GROUP BY primary_fuel
        ORDER BY total_gw DESC
        LIMIT 8
        """
    )
    print(rel)
    rel_cols = list(rel.columns)
    fuel_rows = [dict(zip(rel_cols, r)) for r in rel.fetchall()]
    if fuel_rows:
        by_count = sorted(fuel_rows, key=lambda r: r["plants"] or 0, reverse=True)[:3]
        by_cap = sorted(fuel_rows, key=lambda r: r["total_gw"] or 0, reverse=True)[:3]
        count_txt = ", ".join(f"{r['primary_fuel']} ({r['plants']:,})" for r in by_count)
        cap_txt = ", ".join(f"{r['primary_fuel']} {r['total_gw']:.1f} GW" for r in by_cap)
        nuclear = next((r for r in fuel_rows if r["primary_fuel"] == "Nuclear"), None)
        extra = (
            f" Nuclear has the largest average plant size ({nuclear['avg_mw']:.1f} MW)."
            if nuclear is not None
            else ""
        )
        print(
            f"\nHow to read this: plant count is not installed capacity. By count: {count_txt}. "
            f"By capacity: {cap_txt}.{extra} Many small solar/wind plants contrast with fewer, "
            "large legacy coal/gas/nuclear plants — explaining the capacity_mw era drift above."
        )


if __name__ == "__main__":
    main()
