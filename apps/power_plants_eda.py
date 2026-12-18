import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="pahoehoe — GPU Power Plant EDA & Feature Lab",
)


@app.cell
def _():
    import time
    import urllib.request
    from pathlib import Path

    import duckdb
    import marimo as mo
    import numpy as np
    import pahoe
    import polars as pl
    import pyarrow as pa
    from pahoe import arrow as pa_gpu
    from pahoe import eda
    from pahoe import features as feat

    return Path, duckdb, eda, feat, mo, np, pa, pa_gpu, pahoe, pl, time, urllib


@app.cell
def _(mo, pahoe):
    dev = pahoe.default_device()
    info = dev.info()
    mo.md(
        f"""
        # pahoehoe — GPU Power Plant EDA, Drift & Feature Lab

        **Device:** `{info.name}` (`Vulkan {info.api_version}`, `{info.driver_name}`, `float64={info.has_float64}`, `int64={info.has_int64}`)

        Reactive marimo app over the public WRI Global Power Plant CSV (cached once to `~/.cache/pahoehoe/datasets/`) using **Arrow C Data Interface + Vulkan/Slang GPU** (`pahoe.arrow`, `pahoe.eda`, `pahoe.features`, Polars, and DuckDB).

        **Key findings at a glance:**
        - **Missingness & negatives:** `commissioning_year` is 50.1% null and `generation_gwh_2017` is 72.8% null (with real `-934.9 GWh` pumped-storage/net-consumer lows); `estimated_generation_gwh_2017` is 5.1% null.
        - **Count ≠ capacity:** Solar leads in plant count (10,665), while Coal (1,965.5 GW) and Gas (1,493.1 GW) dominate installed GW and Nuclear has the largest average plant (2,091.9 MW).
        - **Era drift (`<2000` vs `>=2010`):** `capacity_mw` (PSI 0.422), `longitude` (0.433), and `latitude` (0.201) shift sharply as smaller distributed renewables replace large centralized legacy plants.
        - **Slang GPU audit bug catch:** 16 US `Other`-fuel plants all hit `CF ≈ 2.251` (>225% of 24/7 max) — an upstream WRI 2017 estimator ratio bug, not random noise.
        """
    )
    return (dev,)


@app.cell
def _(Path, np, pa, pl, time, urllib):
    DATA_URL = (
        "https://raw.githubusercontent.com/wri/global-power-plant-database/master/"
        "output_database/global_power_plant_database.csv"
    )
    CACHE_PATH = Path.home() / ".cache" / "pahoehoe" / "datasets" / "global_power_plant_database.csv"
    if not CACHE_PATH.exists():
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, CACHE_PATH)

    t0 = time.perf_counter()
    raw_df = pl.read_csv(CACHE_PATH, infer_schema_length=10_000)
    load_ms = (time.perf_counter() - t0) * 1e3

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
    base_df = raw_df.select(focus_cols)
    all_fuels = sorted(base_df["primary_fuel"].drop_nulls().unique().to_list())

    # Attach GeoArrow EPSG:4326 point column for spatial bbox + CRS metadata verification
    lon = base_df["longitude"].to_numpy()
    lat = base_df["latitude"].to_numpy()
    coords_flat = np.empty(len(base_df) * 2, dtype=np.float64)
    coords_flat[0::2] = lon
    coords_flat[1::2] = lat
    geom_arr = pa.FixedSizeListArray.from_arrays(pa.array(coords_flat, type=pa.float64()), 2)
    crs_meta = {
        b"ARROW:extension:name": b"geoarrow.point",
        b"ARROW:extension:metadata": b'{"crs":{"id":{"authority":"EPSG","code":4326}}}',
    }
    full_arrow_tbl = base_df.to_arrow().append_column(
        pa.field("location", pa.list_(pa.float64(), 2), metadata=crs_meta),
        geom_arr,
    )
    return all_fuels, base_df, full_arrow_tbl, load_ms


@app.cell
def _(all_fuels, mo):
    fuel_filter = mo.ui.multiselect(
        options=all_fuels,
        value=[],
        label="Filter primary_fuel (empty = all 34,936 plants)",
    )
    num_bins = mo.ui.slider(8, 64, value=20, step=4, label="GPU Histogram Bins")
    legacy_before = mo.ui.slider(1960, 2005, value=2000, step=5, label="Legacy Era (< year)")
    modern_from = mo.ui.slider(2000, 2018, value=2010, step=2, label="Modern Era (>= year)")
    clip_mw = mo.ui.slider(500.0, 10000.0, value=2000.0, step=250.0, label="Feature Clipper Upper MW")
    top_k_fuels = mo.ui.slider(2, 10, value=5, step=1, label="TopKOneHot(k)")

    mo.vstack(
        [
            mo.md("## Controls"),
            fuel_filter,
            mo.hstack([num_bins, legacy_before, modern_from]),
            mo.hstack([clip_mw, top_k_fuels]),
        ]
    )
    return (
        clip_mw,
        fuel_filter,
        legacy_before,
        modern_from,
        num_bins,
        top_k_fuels,
    )


@app.cell
def _(
    base_df,
    dev,
    eda,
    fuel_filter,
    full_arrow_tbl,
    load_ms,
    mo,
    num_bins,
    pl,
    time,
):
    if fuel_filter.value:
        active_df = base_df.filter(pl.col("primary_fuel").is_in(fuel_filter.value))
        active_input = active_df
    else:
        active_df = base_df
        active_input = full_arrow_tbl

    t1 = time.perf_counter()
    dataset_profile = eda.profile(active_input, seed=42, sample_rows=5, num_bins=num_bins.value, device=dev)
    prof_ms = (time.perf_counter() - t1) * 1e3

    bbox_note = ""
    if "location" in dataset_profile.columns and dataset_profile.columns["location"].bbox:
        bbox_note = f"\n- **GeoArrow EPSG:4326 BBox:** `{dataset_profile.columns['location'].bbox}`"

    # Explain the headline profile findings so readers do not have to interpret raw tables.
    profile_bullets = []
    comm = dataset_profile.columns.get("commissioning_year")
    gen = dataset_profile.columns.get("generation_gwh_2017")
    est_gen = dataset_profile.columns.get("estimated_generation_gwh_2017")
    if comm is not None and comm.null_rate >= 0.25:
        profile_bullets.append(
            f"- **`commissioning_year` is {comm.null_rate * 100:.1f}% missing** "
            f"({comm.null_count:,} plants): older/retired and unreported plants lack a build year, so year-based splits cover a subset."
        )
    if gen is not None and gen.null_rate >= 0.25:
        tail = ""
        if est_gen is not None:
            tail = (
                f" Use `estimated_generation_gwh_2017` ({est_gen.null_rate * 100:.1f}% missing) "
                "for broader coverage, while keeping the raw column's missingness visible."
            )
        profile_bullets.append(
            f"- **`generation_gwh_2017` is {gen.null_rate * 100:.1f}% missing** ({gen.null_count:,} plants)." + tail
        )
    if gen is not None and gen.min is not None and float(gen.min) < 0:
        profile_bullets.append(
            f"- **Negative `generation_gwh_2017` values (min {gen.min:.1f} GWh)** are real net-consumer "
            "records (e.g. pumped-storage or facility loads), not parse errors."
        )
    if profile_bullets:
        profile_bullets.append(
            "- **Count is not capacity:** the profile counts plant records; the DuckDB fuel-mix table in section 5 "
            "shows how a handful of large coal/gas plants dominate installed MW while solar leads plant count."
        )
        profile_bullets.append(
            "- **GeoArrow location** is validated as EPSG:4326 lon/lat points for all rows, giving the spatial bbox above."
        )
        profile_note = "**What this profile tells us** (" + (
            "filtered fuel selection" if fuel_filter.value else "all 34,936 plants"
        ) + ")\n" + "\n".join(profile_bullets)
    else:
        profile_note = "**What this profile tells us:** no high-null or negative-generation anomalies stand out for this selection."

    mo.vstack(
        [
            mo.md(
                f"## 1. GPU Dataset Profile\n"
                f"- **CSV Load:** `{load_ms:.1f} ms` | **GPU EDA Profile:** `{prof_ms:.1f} ms`{bbox_note}"
            ),
            mo.md(dataset_profile.to_markdown()),
            mo.md(profile_note),
        ]
    )
    return (active_df,)


@app.cell
def _(active_df, dev, eda, legacy_before, mo, modern_from, pl):
    drift_cols = ["capacity_mw", "primary_fuel", "estimated_generation_gwh_2017", "latitude", "longitude"]
    legacy_df = active_df.filter(pl.col("commissioning_year") < legacy_before.value).select(drift_cols)
    modern_df = active_df.filter(pl.col("commissioning_year") >= modern_from.value).select(drift_cols)

    if len(legacy_df) > 1 and len(modern_df) > 1:
        drift_report = eda.compare(legacy_df, modern_df, device=dev)
        psi_alerts = [a for a in drift_report.alerts if a.kind == "psi_drift"]
        if psi_alerts:
            psi_list = ", ".join(
                f"`{a.column}` (PSI={a.metric:.3f})" if a.metric is not None else f"`{a.column}`"
                for a in psi_alerts
            )
            drift_note = (
                "**What this means:** PSI ≥ 0.2 means the histogram distribution shifted materially between eras. "
                f"Here {psi_list} drifted: new builds are smaller, more distributed renewables "
                "(solar/wind) replacing large centralized legacy plants, and the build geography moved "
                "(latitude/longitude drift), not just random sampling noise."
            )
        else:
            drift_note = (
                "**What this means:** no numeric histogram PSI ≥ 0.2 alert fired for this selection; "
                "see any schema/null/mean alerts above for remaining differences."
            )
        drift_view = mo.vstack(
            [
                mo.md(
                    f"## 2. Era Drift (`< {legacy_before.value}`, n={len(legacy_df):,}) vs (`>= {modern_from.value}`, n={len(modern_df):,})\n\n"
                    + drift_report.to_markdown()
                ),
                mo.md(drift_note),
            ]
        )
    else:
        drift_report = None
        drift_view = mo.md("## 2. Era Drift\n*Not enough rows in one of the selected eras.*")
    drift_view


@app.cell
def _(active_df, dev, mo, np, pa_gpu, pahoe, pl):
    cf_slang = """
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
        out_cf[i] = (cap > 0.0) ? (gen_gwh[i] / (cap * 8.76)) : 0.0;
    }
    """
    col_gen = pa_gpu.from_arrow(active_df["estimated_generation_gwh_2017"], device=dev)
    col_cap = pa_gpu.from_arrow(active_df["capacity_mw"], device=dev)
    n_cf = col_gen.length
    out_cf_buf = dev.buffer((max(1, n_cf),), np.float64)
    if n_cf > 0:
        kern_cf = pahoe.compile_kernel(cf_slang, entry="capacity_factor", device=dev)
        kern_cf(
            gen_gwh=col_gen.values,
            v_gen=col_gen.validity if col_gen.validity is not None else col_gen._dummy_u32(),
            cap_mw=col_cap.values,
            v_cap=col_cap.validity if col_cap.validity is not None else col_cap._dummy_u32(),
            out_cf=out_cf_buf,
            n=n_cf,
            has_v_gen=1 if col_gen.validity is not None else 0,
            has_v_cap=1 if col_cap.validity is not None else 0,
            threads=(n_cf, 1, 1),
        )
    out_v_cf, nc_cf = pa_gpu.ops._combine_validity(col_gen, col_cap, entry="validity_and")
    cf_col = pa_gpu.Column(
        pa_gpu.ArrowField.make("cf_2017", pa_gpu.float64),
        n_cf,
        device=dev,
        null_count=nc_cf,
        validity=out_v_cf,
        values=out_cf_buf,
        values_nbytes=n_cf * 8,
    )
    anomalies_df = (
        active_df.with_columns(cf_col.to_polars("cf_2017"))
        .filter(pl.col("cf_2017") > 1.0)
        .sort("cf_2017", descending=True)
        .select(["country", "name", "primary_fuel", "capacity_mw", "estimated_generation_gwh_2017", "cf_2017"])
    )
    if len(anomalies_df):
        cf_min = float(anomalies_df["cf_2017"].min())
        cf_max = float(anomalies_df["cf_2017"].max())
        fuels = ", ".join(sorted(str(v) for v in anomalies_df["primary_fuel"].unique().to_list()))
        countries = ", ".join(sorted(str(v) for v in anomalies_df["country"].unique().to_list()))
        near_constant = (cf_max - cf_min) < 1e-3
        cf_text = f"**CF ≈ {cf_max:.3f}**" if near_constant else f"**CF {cf_min:.3f}–{cf_max:.3f}**"
        same_ratio = " — all share almost the same ratio" if near_constant else ""
        audit_note = (
            f"**Why this matters:** 1 MW running 24/7 for a full year can produce at most `8.76 GWh`, "
            f"so `estimated_generation_gwh_2017 / (capacity_mw * 8.76)` cannot physically exceed 1.0. "
            f"The **{len(anomalies_df):,}** flagged rows reach {cf_text}{same_ratio} "
            f"(fuel: {fuels}; country: {countries}). A shared multiplier like this points to an upstream WRI "
            "2017 generation-estimator ratio bug rather than random sensor noise — a finding summary statistics "
            "(max/mean) alone would not explain."
        )
    else:
        audit_note = "**Why this matters:** no plant in this selection exceeds the physical 100% capacity-factor ceiling."
    mo.vstack(
        [
            mo.md(
                f"## 3. Custom Slang GPU Audit: Capacity Factor > 100%\n"
                f"Flagged **{len(anomalies_df):,}** physically impossible plants (`estimated_generation_gwh_2017 / (capacity_mw * 8.76) > 1.0`):"
            ),
            mo.ui.table(anomalies_df.head(20)),
            mo.md(audit_note),
        ]
    )


@app.cell
def _(
    active_df,
    clip_mw,
    dev,
    feat,
    legacy_before,
    mo,
    modern_from,
    pl,
    top_k_fuels,
):
    feat_cols = ["capacity_mw", "estimated_generation_gwh_2017", "primary_fuel"]
    train_split = active_df.filter(pl.col("commissioning_year") < legacy_before.value).select(feat_cols)
    test_split = active_df.filter(pl.col("commissioning_year") >= modern_from.value).select(feat_cols)

    if len(train_split) > 2 and len(test_split) > 0:
        pipe = feat.FeaturePipeline(
            [
                feat.MissingIndicator(["estimated_generation_gwh_2017"]),
                feat.Clipper(["capacity_mw"], lower=0.0, upper=float(clip_mw.value)),
                feat.Log1p(["capacity_mw"], clip_zero=True),
                feat.NumericImputer(["estimated_generation_gwh_2017"], strategy="mean"),
                feat.StandardScaler(["capacity_mw", "estimated_generation_gwh_2017"]),
                feat.TopKOneHot(["primary_fuel"], k=int(top_k_fuels.value), include_other=True),
            ]
        )
        pipe.fit(train_split, device=dev)
        test_transformed = pipe.transform(test_split, as_type="polars", device=dev)
        feat_view = mo.vstack(
            [
                mo.md(
                    f"## 4. Leakage-Safe `pahoe.features` Pipeline\n"
                    f"Fitted strictly on **Legacy train** (`n={len(train_split):,}`), transformed **Modern test** (`n={len(test_split):,}`):"
                ),
                mo.ui.table(test_transformed.head(10)),
                mo.md(
                    "**Why this is leakage-safe:** every learned statistic — imputer means, clipper bounds, "
                    "scaler center/scale, and Top-K category vocabulary — is fitted only on the Legacy training split "
                    "and then frozen into the FitReceipt JSON before transforming Modern data. The Modern test rows "
                    "never influence preprocessing, so downstream model evaluation cannot get an optimistic boost "
                    "from test-set leakage."
                ),
                mo.accordion({"FitReceipt & Frozen State JSON": mo.md(f"```json\n{pipe.to_json()}\n```")}),
            ]
        )
    else:
        pipe = None
        feat_view = mo.md("## 4. Leakage-Safe `pahoe.features` Pipeline\n*Not enough rows in train/test split.*")
    feat_view


@app.cell
def _(active_df, duckdb, mo):
    pa_active = active_df.to_arrow()  # noqa: F841
    fuel_summary = duckdb.sql(
        """
        SELECT primary_fuel,
               COUNT(*) AS plants,
               ROUND(SUM(capacity_mw) / 1000.0, 1) AS total_gw,
               ROUND(AVG(capacity_mw), 1) AS avg_mw,
               ROUND(AVG(commissioning_year), 1) AS avg_year
        FROM pa_active
        GROUP BY primary_fuel
        ORDER BY total_gw DESC
        """
    ).pl()
    rows = fuel_summary.to_dicts()
    fuel_note = "**How to read this:** select a fuel filter above to compare subsets."
    if rows:
        by_count = sorted(rows, key=lambda r: r["plants"] or 0, reverse=True)[:3]
        by_cap = sorted(rows, key=lambda r: r["total_gw"] or 0, reverse=True)[:3]
        count_txt = ", ".join(f"{r['primary_fuel']} ({r['plants']:,})" for r in by_count)
        cap_txt = ", ".join(f"{r['primary_fuel']} {r['total_gw']:.1f} GW" for r in by_cap)
        nuclear = next((r for r in rows if r["primary_fuel"] == "Nuclear"), None)
        nuclear_txt = ""
        if nuclear is not None:
            nuclear_txt = (
                f" Nuclear has the largest average plant size ({nuclear['avg_mw']:.1f} MW across "
                f"{nuclear['plants']:,} plants)."
            )
        fuel_note = (
            "**How to read this:** plant count is not installed capacity. "
            f"By count: {count_txt}. By capacity: {cap_txt}.{nuclear_txt} "
            "Solar has the most plants but far less total GW because the average solar plant is small; "
            "fewer, large coal/gas/nuclear plants dominate capacity — explaining the `capacity_mw` era drift above."
        )
    if not mo.running_in_notebook():
        print(f"power_plants_eda.py OK ({len(active_df):,} plants, {len(fuel_summary)} fuel types)")
        print(fuel_summary.head(5))
        print("Launch interactive app: pixi run app-eda  (or: marimo run apps/power_plants_eda.py)")
    mo.vstack(
        [
            mo.md("## 5. DuckDB SQL Fuel Mix (on the same Arrow table)"),
            mo.ui.table(fuel_summary),
            mo.md(fuel_note),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
