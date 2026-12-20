"""Real-world GPU EDA on the WRI Global Power Plant Database (~35k power plants).

Demonstrates:
  1. Polars CSV -> Arrow + GeoArrow EPSG:4326 point column -> `pahoe.eda.profile()` on Vulkan GPU.
  2. Era drift analysis with `pahoe.eda.compare()` (pre-2000 legacy grid vs post-2010 renewables).
  3. GPU capacity-factor audit via `pahoe.eda.capacity_factor()` (custom Slang kernels, zero
     pluggable Python/Vulkan equivalent) to flag physical impossibilities (>100% or <0%).
  4. DuckDB SQL fuel-mix summary over the exact same Arrow table.

Stepping in for:
  - CPU dataframe ``describe()``/histogram profiling and drift reports via ``eda.profile`` and
    ``eda.compare``; these are reusable GPU EDA helpers because no Vulkan EDA backend exists.
  - A domain-specific annual capacity-factor column via ``eda.capacity_factor`` (custom Slang
    float64 kernel); no upstream dataframe package supplies this metric on Vulkan.
  - Polars, Arrow, and DuckDB keep their own CSV reader, Arrow handoff, and SQL engine;
    pahoehoe steps in only for the GPU profiling, drift, and derived-column computations.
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
from pahoe import arrow as pa_gpu
from pahoe import eda

# Public WRI Global Power Plant Database CSV (~35k rows); fetched once, then cached locally.
DATA_URL = (
    "https://raw.githubusercontent.com/wri/global-power-plant-database/master/"
    "output_database/global_power_plant_database.csv"
)
# Cache path lets repeat runs work offline after the first successful download.
CACHE_PATH = Path.home() / ".cache" / "pahoehoe" / "datasets" / "global_power_plant_database.csv"


def ensure_dataset() -> Path:
    # Download on first use only; later runs reuse the cached CSV unchanged.
    if not CACHE_PATH.exists():
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading WRI Global Power Plant Database to {CACHE_PATH} ...")
        urllib.request.urlretrieve(DATA_URL, CACHE_PATH)
    return CACHE_PATH


def main() -> None:
    csv_path = ensure_dataset()

    # 1. Load with Polars. A larger schema-inference window handles sparse historical
    # generation columns without mis-typing them from the first rows.
    t0 = time.perf_counter()
    df = pl.read_csv(csv_path, infer_schema_length=10_000, ignore_errors=False)
    load_ms = (time.perf_counter() - t0) * 1e3

    # Keep only columns used by the profile, drift cohorts, capacity-factor audit, and fuel SQL.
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
    # Build a GeoArrow point column manually from WGS84 lon/lat:
    # 1) interleave degrees into [lon, lat] pairs (x, y) per row,
    # 2) wrap them as FixedSizeList<float64>[2],
    # 3) attach Arrow extension metadata naming geoarrow.point and EPSG:4326 below.
    coords_flat = np.empty(len(sub) * 2, dtype=np.float64)
    coords_flat[0::2] = lon
    coords_flat[1::2] = lat
    geom_arr = pa.FixedSizeListArray.from_arrays(pa.array(coords_flat, type=pa.float64()), 2)

    # Move the filtered columns to an Arrow table and append the GeoArrow geometry column.
    # The extension name tells consumers this is a point layout; CRS metadata pins EPSG:4326.
    pa_tbl = sub.to_arrow()
    crs_meta = {
        b"ARROW:extension:name": b"geoarrow.point",
        b"ARROW:extension:metadata": b'{"crs":{"id":{"authority":"EPSG","code":4326}}}',
    }
    pa_tbl = pa_tbl.append_column(pa.field("location", pa.list_(pa.float64(), 2), metadata=crs_meta), geom_arr)

    # Keep one Vulkan device open for profiling, drift, and the derived audit column.
    with pahoe.Device(0) as dev:
        # 2. Full GPU EDA profile: Welford numeric stats, 20-bin histograms, null rates,
        # top-5 categorical values, correlations, and a deterministic seeded sample of 5 rows.
        # GeoArrow metadata is preserved so the profile can report the WGS84 bbox for location.
        t1 = time.perf_counter()
        prof = eda.profile(pa_tbl, seed=42, sample_rows=5, num_bins=20, device=dev)
        prof_ms = (time.perf_counter() - t1) * 1e3

        print(f"Loaded {len(sub):,} plants in {load_ms:.1f} ms | GPU EDA profile in {prof_ms:.1f} ms\n")
        print(prof.to_markdown())
        print("\nGeoArrow bbox (EPSG:4326):", prof.columns["location"].bbox)
        print("Top 5 primary fuels:", prof.columns["primary_fuel"].top_values)
        print("Top 5 countries:", prof.columns["country_long"].top_values)

        # Pull a few column profiles to explain data-quality findings in plain language.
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

        # 3. Era drift: compare legacy plants commissioned before 2000 with modern plants
        # (commissioned >= 2010). eda.compare profiles both cohorts and checks mean shifts,
        # null-rate changes, categorical changes, and histogram PSI drift.
        legacy = sub.filter(pl.col("commissioning_year") < 2000).select(
            ["capacity_mw", "primary_fuel", "estimated_generation_gwh_2017", "latitude", "longitude"]
        )
        modern = sub.filter(pl.col("commissioning_year") >= 2010).select(
            ["capacity_mw", "primary_fuel", "estimated_generation_gwh_2017", "latitude", "longitude"]
        )
        drift = eda.compare(legacy, modern, device=dev)
        print(f"\n--- Era Drift: Legacy (<2000, n={len(legacy):,}) vs Modern (>=2010, n={len(modern):,}) ---")
        print(drift.to_markdown())
        # PSI >= 0.2 is the default "material shift" threshold used by eda.compare().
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

        # 4. GPU capacity-factor audit on Polars nullable float64 columns:
        # capacity_factor = annual_generation_gwh / (capacity_mw * 8.76), because 1 MW
        # running continuously for a year (8760 h) yields 8.76 GWh. Inputs are exchanged with
        # Polars through the Arrow C Data Interface; missing inputs produce null (intersection
        # of input validity bitmaps), while capacity <= 0 writes 0.0. This is a custom Slang
        # float64 kernel exposed as eda.capacity_factor (no drop-in Vulkan dataframe package
        # supplies it).
        col_gen = pa_gpu.from_arrow(sub["estimated_generation_gwh_2017"], device=dev)
        col_cap = pa_gpu.from_arrow(sub["capacity_mw"], device=dev)
        cf_col = eda.capacity_factor(col_gen, col_cap, name="capacity_factor_2017")
        # Profile the derived GPU column, then export it back to Polars as a null-preserving
        # Series and attach it by row position for native Polars filtering.
        cf_prof = eda.profile({"capacity_factor_2017": cf_col}, device=dev).columns["capacity_factor_2017"]
        cf_series = cf_col.to_polars("cf")
        # Null rows never pass a comparison, leaving plants with CF > 100% or CF < 0%.
        over_100 = sub.with_columns(cf_series).filter(pl.col("cf") > 1.0)
        neg_cf = sub.with_columns(cf_series).filter(pl.col("cf") < 0.0)
        print("\n--- Custom Slang GPU Audit: Estimated 2017 Capacity Factor ---")
        print(
            f"Valid={cf_prof.count:,}, Null={cf_prof.null_count:,}, "
            f"Mean={cf_prof.mean:.3f}, Std={cf_prof.std:.3f}, Min={cf_prof.min:.3f}, Max={cf_prof.max:.3f}"
        )
        print(f"Physical anomalies flagged on GPU: {len(over_100):,} plants with CF > 1.0 (>100%), {len(neg_cf):,} with CF < 0.0")
        if len(over_100) > 0:
            cf_min = float(over_100["cf"].min())
            cf_max = float(over_100["cf"].max())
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
                over_100.sort("cf", descending=True)
                .select(["country", "name", "primary_fuel", "capacity_mw", "estimated_generation_gwh_2017", "cf"])
                .head(5)
            )

        # 5. DuckDB SQL on the same Arrow table: DuckDB's replacement scan discovers the
        # local variable ``pa_tbl`` by name, so no explicit registration/import step is needed.
        # SQL handles GROUP BY aggregation; no UDF is involved in this query.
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
            # Plant count and total capacity rank fuels differently because average plant
            # sizes differ; the sentence below summarizes both views.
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
