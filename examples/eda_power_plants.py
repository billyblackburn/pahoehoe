"""Real-world GPU EDA on the WRI Global Power Plant Database (~35k power plants).

Demonstrates:
  1. Polars CSV -> Arrow + GeoArrow EPSG:4326 point column -> `pahoe.eda.profile()` on Vulkan GPU.
  2. Era drift analysis with `pahoe.eda.compare()` (pre-2000 legacy grid vs post-2010 renewables).
  3. Custom Slang GPU audit kernel over Arrow `(values, validity)` buffers to compute annual
     capacity factors (`gen_gwh / (capacity_mw * 8.76)`) and flag physical impossibilities (>100% or <0%).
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
from pahoe import arrow as pa_gpu
from pahoe import eda

DATA_URL = (
    "https://raw.githubusercontent.com/wri/global-power-plant-database/master/"
    "output_database/global_power_plant_database.csv"
)
CACHE_PATH = Path.home() / ".cache" / "pahoehoe" / "datasets" / "global_power_plant_database.csv"

CAPACITY_FACTOR_SLANG = """
struct Push {
    uint n;
    uint has_v_gen;
    uint has_v_cap;
};
[[vk::push_constant]] ConstantBuffer<Push> pc;

[[vk::binding(0, 0)]] StructuredBuffer<double> gen_gwh;
[[vk::binding(1, 0)]] StructuredBuffer<uint> v_gen;
[[vk::binding(2, 0)]] StructuredBuffer<double> cap_mw;
[[vk::binding(3, 0)]] StructuredBuffer<uint> v_cap;
[[vk::binding(4, 0)]] RWStructuredBuffer<double> out_cf;

bool is_valid(StructuredBuffer<uint> bm, uint has_bm, uint i) {
    if (has_bm == 0u) return true;
    return ((bm[i >> 5u] >> (i & 31u)) & 1u) != 0u;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void capacity_factor(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.n) return;
    if (!is_valid(v_gen, pc.has_v_gen, i) || !is_valid(v_cap, pc.has_v_cap, i)) {
        out_cf[i] = 0.0;
        return;
    }
    double cap = cap_mw[i];
    // 1 MW running 24/7 for 365 days = 8.76 GWh/yr
    out_cf[i] = (cap > 0.0) ? (gen_gwh[i] / (cap * 8.76)) : 0.0;
}
"""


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

        # 4. Custom Slang GPU Audit Kernel: annual capacity factor on Arrow (values, validity)
        col_gen = pa_gpu.from_arrow(sub["estimated_generation_gwh_2017"], device=dev)
        col_cap = pa_gpu.from_arrow(sub["capacity_mw"], device=dev)
        n = col_gen.length
        out_cf_buf = dev.buffer((n,), np.float64)
        kern = pahoe.compile_kernel(CAPACITY_FACTOR_SLANG, entry="capacity_factor", device=dev)
        va_gen = col_gen.validity if col_gen.validity is not None else col_gen._dummy_u32()
        va_cap = col_cap.validity if col_cap.validity is not None else col_cap._dummy_u32()
        kern(
            gen_gwh=col_gen.values,
            v_gen=va_gen,
            cap_mw=col_cap.values,
            v_cap=va_cap,
            out_cf=out_cf_buf,
            n=n,
            has_v_gen=1 if col_gen.validity is not None else 0,
            has_v_cap=1 if col_cap.validity is not None else 0,
            threads=(n, 1, 1),
        )
        # Wrap GPU output buffer as a first-class Arrow Column reusing combined validity
        out_v, nc = pa_gpu.ops._combine_validity(col_gen, col_cap, entry="validity_and")
        cf_col = pa_gpu.Column(
            pa_gpu.ArrowField.make("capacity_factor_2017", pa_gpu.float64),
            n,
            device=dev,
            null_count=nc,
            validity=out_v,
            values=out_cf_buf,
            values_nbytes=n * 8,
        )
        cf_prof = eda.profile({"capacity_factor_2017": cf_col}, device=dev).columns["capacity_factor_2017"]
        cf_series = cf_col.to_polars("cf")
        over_100 = sub.with_columns(cf_series).filter(pl.col("cf") > 1.0)
        neg_cf = sub.with_columns(cf_series).filter(pl.col("cf") < 0.0)
        print("\n--- Custom Slang GPU Audit: Estimated 2017 Capacity Factor ---")
        print(
            f"Valid={cf_prof.count:,}, Null={cf_prof.null_count:,}, "
            f"Mean={cf_prof.mean:.3f}, Std={cf_prof.std:.3f}, Min={cf_prof.min:.3f}, Max={cf_prof.max:.3f}"
        )
        print(f"Physical anomalies flagged on GPU: {len(over_100):,} plants with CF > 1.0 (>100%), {len(neg_cf):,} with CF < 0.0")
        if len(over_100) > 0:
            print("Top 5 CF > 1.0 anomalies:")
            print(
                over_100.sort("cf", descending=True)
                .select(["country", "name", "primary_fuel", "capacity_mw", "estimated_generation_gwh_2017", "cf"])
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


if __name__ == "__main__":
    main()
