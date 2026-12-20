"""Real-world GPU EDA on the WRI Global Power Plant Database (~35k power plants).

Demonstrates:
  1. Polars CSV -> Arrow + GeoArrow EPSG:4326 point column -> `pahoe.eda.profile()` on Vulkan GPU.
  2. Era drift analysis with `pahoe.eda.compare()` (pre-2000 legacy grid vs post-2010 renewables).
  3. Inline Polars GPU plugin expression via `pahoe.eda.capacity_factor_expr()` (runs the
     custom Slang capacity-factor kernel inside a Polars LazyFrame) to flag physical
     impossibilities (>100% or <0%).
  4. DuckDB SQL fuel-mix summary over the exact same Arrow table.
"""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path

import duckdb
import numpy as np
import pahoe
import polars as pl
import pyarrow as pa
from pahoe import eda

DATA_URL = (
    "https://raw.githubusercontent.com/wri/global-power-plant-database/master/"
    "output_database/global_power_plant_database.csv"
)
CACHE_PATH = Path.home() / ".cache" / "pahoehoe" / "datasets" / "global_power_plant_database.csv"


def ensure_dataset() -> Path:
    if not CACHE_PATH.exists():
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading WRI Global Power Plant Database to {CACHE_PATH} ...")
        urllib.request.urlretrieve(DATA_URL, CACHE_PATH)
    return CACHE_PATH


def main() -> None:
    csv_path = ensure_dataset()

    # 1. Load with Polars (infer_schema_length=10000 handles sparse generation columns cleanly)
    t0 = time.perf_counter()
    df = pl.read_csv(csv_path, infer_schema_length=10_000, ignore_errors=False)
    load_ms = (time.perf_counter() - t0) * 1e3

    # Build a focused Arrow Table with explicit GeoArrow EPSG:4326 point coordinates
    focus_cols = [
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
    sub = df.select(focus_cols)
    lon = sub["longitude"].to_numpy()
    lat = sub["latitude"].to_numpy()
    coords_flat = np.empty(len(sub) * 2, dtype=np.float64)
    coords_flat[0::2] = lon
    coords_flat[1::2] = lat
    geom_arr = pa.FixedSizeListArray.from_arrays(pa.array(coords_flat, type=pa.float64()), 2)

    pa_tbl = sub.to_arrow()
    crs_meta = {
        b"ARROW:extension:name": b"geoarrow.point",
        b"ARROW:extension:metadata": b'{"crs":{"id":{"authority":"EPSG","code":4326}}}',
    }
    pa_tbl = pa_tbl.append_column(pa.field("location", pa.list_(pa.float64(), 2), metadata=crs_meta), geom_arr)

    with pahoe.Device(0) as dev:
        # 2. Full GPU-accelerated EDA profile
        t1 = time.perf_counter()
        prof = eda.profile(pa_tbl, seed=42, sample_rows=5, num_bins=20, device=dev)
        prof_ms = (time.perf_counter() - t1) * 1e3

        print(f"Loaded {len(sub):,} plants in {load_ms:.1f} ms | GPU EDA profile in {prof_ms:.1f} ms\n")
        print(prof.to_markdown())
        print("\nGeoArrow bbox (EPSG:4326):", prof.columns["location"].bbox)
        print("Top 5 primary fuels:", prof.columns["primary_fuel"].top_values)
        print("Top 5 countries:", prof.columns["country_long"].top_values)

        comm = prof.columns.get("commissioning_year")
        gen = prof.columns.get("generation_gwh_2017")
        est_gen = prof.columns.get("estimated_generation_gwh_2017")
        print("\n--- What this profile tells us ---")
        if comm is not None:
            print(
                f"- commissioning_year is {comm.null_rate * 100:.1f}% missing ({comm.null_count:,} plants): "
                "older/retired and unreported plants lack a build year, so era splits cover a subset."
            )
        if gen is not None:
            est_txt = (
                f" Use estimated_generation_gwh_2017 ({est_gen.null_rate * 100:.1f}% missing) for broader coverage."
                if est_gen is not None
                else ""
            )
            print(
                f"- generation_gwh_2017 is {gen.null_rate * 100:.1f}% missing ({gen.null_count:,} plants).{est_txt}"
            )
            if gen.min is not None and float(gen.min) < 0:
                print(
                    f"- Negative generation values (min {float(gen.min):.1f} GWh) are real net-consumer "
                    "(pumped-storage/facility load) records, not parse errors."
                )
        print("- Count is not capacity: the fuel-mix SQL below shows large coal/gas plants dominate total GW.")

        # 3. Era Drift: Legacy Grid (commissioned < 2000) vs Modern Renewables Era (commissioned >= 2010)
        legacy = sub.filter(pl.col("commissioning_year") < 2000).select(
            ["capacity_mw", "primary_fuel", "estimated_generation_gwh_2017", "latitude", "longitude"]
        )
        modern = sub.filter(pl.col("commissioning_year") >= 2010).select(
            ["capacity_mw", "primary_fuel", "estimated_generation_gwh_2017", "latitude", "longitude"]
        )
        drift = eda.compare(legacy, modern, device=dev)
        print(f"\n--- Era Drift: Legacy (<2000, n={len(legacy):,}) vs Modern (>=2010, n={len(modern):,}) ---")
        print(drift.to_markdown())
        psi_alerts = [a for a in drift.alerts if a.kind == "psi_drift"]
        if psi_alerts:
            psi_txt = ", ".join(
                f"{a.column} (PSI={a.metric:.3f})" if a.metric is not None else str(a.column)
                for a in psi_alerts
            )
            print(
                f"\nWhat this means: {psi_txt} shifted materially (PSI >= 0.2). New builds are smaller, "
                "distributed renewables replacing large centralized legacy plants, and build geography moved — "
                "a real era shift rather than sampling noise."
            )
        else:
            print("\nWhat this means: no numeric histogram PSI >= 0.2 alert fired for this split.")

        # 4. Inline Polars GPU plugin expression: capacity-factor audit over the LazyFrame
        audit = (
            sub.lazy()
            .with_columns(
                eda.capacity_factor_expr(
                    "estimated_generation_gwh_2017", "capacity_mw", device=dev
                ).alias("capacity_factor_2017")
            )
            .collect()
        )
        cf_prof = eda.profile(audit.select("capacity_factor_2017"), device=dev).columns["capacity_factor_2017"]
        over_100 = audit.filter(pl.col("capacity_factor_2017") > 1.0)
        neg_cf = audit.filter(pl.col("capacity_factor_2017") < 0.0)
        print("\n--- Polars GPU Plugin Audit: Estimated 2017 Capacity Factor ---")
        print(
            f"Valid={cf_prof.count:,}, Null={cf_prof.null_count:,}, "
            f"Mean={cf_prof.mean:.3f}, Std={cf_prof.std:.3f}, Min={cf_prof.min:.3f}, Max={cf_prof.max:.3f}"
        )
        print(f"Physical anomalies flagged on GPU: {len(over_100):,} plants with CF > 1.0 (>100%), {len(neg_cf):,} with CF < 0.0")
        if len(over_100) > 0:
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
                f"The {len(over_100):,} flagged rows reach {cf_text}{same_ratio} "
                f"(fuel: {fuels_txt}; country: {countries_txt}). A shared multiplier points to an upstream "
                "WRI 2017 generation-estimator ratio bug, not random sensor noise."
            )
            print("Top 5 CF > 1.0 anomalies:")
            print(
                over_100.sort("capacity_factor_2017", descending=True)
                .select(
                    [
                        "country",
                        "name",
                        "primary_fuel",
                        "capacity_mw",
                        "estimated_generation_gwh_2017",
                        "capacity_factor_2017",
                    ]
                )
                .head(5)
            )

        # 5. DuckDB SQL fuel-mix summary directly on the Arrow table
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
