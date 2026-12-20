import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="pahoehoe — Power Plant EDA (Polars/Parquet) & GPU Feature Lab",
)


@app.cell
def _():
    import math
    import time
    import urllib.request
    from pathlib import Path

    import duckdb
    import marimo as mo
    import pahoe
    import polars as pl
    from pahoe import features as feat

    return Path, duckdb, feat, math, mo, pahoe, pl, time, urllib


@app.cell
def _(mo, pahoe):
    dev = pahoe.default_device()
    info = dev.info()
    mo.md(
        f"""
        # pahoehoe — Power Plant EDA (Polars/Parquet) & GPU Feature Lab

        **Device:** `{info.name}` (`Vulkan {info.api_version}`, `{info.driver_name}`, `float64={info.has_float64}`, `int64={info.has_int64}`)

        Reactive marimo app over the public WRI Global Power Plant CSV (cached once and converted to Parquet in `~/.cache/pahoehoe/datasets/`). **Polars, Parquet, and DuckDB** handle EDA end-to-end; section 4 uses `pahoe.features` for the GPU preprocessing pipeline.

        **Key findings at a glance:**
        - **Missingness & negatives:** `commissioning_year` is 50.1% null and `generation_gwh_2017` is 72.8% null (with real `-934.9 GWh` pumped-storage/net-consumer lows); `estimated_generation_gwh_2017` is 5.1% null.
        - **Count ≠ capacity:** Solar leads in plant count (10,665), while Coal (1,965.5 GW) and Gas (1,493.1 GW) dominate installed GW and Nuclear has the largest average plant (2,091.9 MW).
        - **Era shift (`<2000` vs `>=2010`):** mean `capacity_mw` falls from 251 to 146 MW, longitude/latitude PSI ≈ 0.30/0.27, and the fuel mix moves from hydro/coal/gas toward solar/wind.
        - **Capacity-factor audit (Polars):** 16 US `Other`-fuel plants all hit `CF ≈ 2.251` (>225% of 24/7 max) — an upstream WRI 2017 estimator ratio bug, not random noise.
        """
    )
    return (dev,)


@app.cell
def _(Path, pl, time, urllib):
    DATA_URL = (
        "https://raw.githubusercontent.com/wri/global-power-plant-database/master/"
        "output_database/global_power_plant_database.csv"
    )
    CACHE_DIR = Path.home() / ".cache" / "pahoehoe" / "datasets"
    CSV_PATH = CACHE_DIR / "global_power_plant_database.csv"
    PARQUET_PATH = CACHE_DIR / "global_power_plant_database.parquet"

    # Download CSV once, convert once to Parquet, then reuse the columnar cache on every run.
    if not PARQUET_PATH.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        if not CSV_PATH.exists():
            urllib.request.urlretrieve(DATA_URL, CSV_PATH)
        pl.read_csv(CSV_PATH, infer_schema_length=10_000, ignore_errors=False).write_parquet(
            PARQUET_PATH, compression="zstd"
        )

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
    t0 = time.perf_counter()
    # Lazy scan prunes unused CSV columns and decodes only the focus projection from Parquet.
    base_df = pl.scan_parquet(PARQUET_PATH).select(focus_cols).collect()
    load_ms = (time.perf_counter() - t0) * 1e3
    parquet_kb = PARQUET_PATH.stat().st_size / 1024
    all_fuels = sorted(base_df["primary_fuel"].drop_nulls().unique().to_list())
    return all_fuels, base_df, load_ms, parquet_kb


@app.cell
def _(all_fuels, mo):
    fuel_filter = mo.ui.multiselect(
        options=all_fuels,
        value=[],
        label="Filter primary_fuel (empty = all 34,936 plants)",
    )
    legacy_before = mo.ui.slider(1960, 2005, value=2000, step=5, label="Legacy Era (< year)")
    modern_from = mo.ui.slider(2000, 2018, value=2010, step=2, label="Modern Era (>= year)")
    clip_mw = mo.ui.slider(500.0, 10000.0, value=2000.0, step=250.0, label="Feature Clipper Upper MW")
    top_k_fuels = mo.ui.slider(2, 10, value=5, step=1, label="TopKOneHot(k)")

    mo.vstack(
        [
            mo.md("## Controls"),
            fuel_filter,
            mo.hstack([legacy_before, modern_from]),
            mo.hstack([clip_mw, top_k_fuels]),
        ]
    )
    return (
        clip_mw,
        fuel_filter,
        legacy_before,
        modern_from,
        top_k_fuels,
    )


@app.cell
def _(base_df, fuel_filter, load_ms, mo, parquet_kb, pl, time):
    active_df = (
        base_df.filter(pl.col("primary_fuel").is_in(fuel_filter.value))
        if fuel_filter.value
        else base_df
    )

    def _profile_table(df: pl.DataFrame) -> pl.DataFrame:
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
                vc = s.drop_nulls().value_counts(sort=True).head(5)
                value_col, count_col = vc.columns
                row["top_values"] = ", ".join(
                    f"{v} ({c:,})"
                    for v, c in zip(vc[value_col].to_list(), vc[count_col].to_list())
                )
            rows.append(row)
        return pl.DataFrame(rows)

    numeric_cols = [
        c
        for c in ("capacity_mw", "estimated_generation_gwh_2017", "latitude", "longitude")
        if c in active_df.columns
    ]
    corr_rows = []
    for i, a in enumerate(numeric_cols):
        for b in numeric_cols[i + 1 :]:
            value = active_df.select(pl.corr(a, b)).item()
            corr_rows.append({"a": a, "b": b, "pearson_r": None if value is None else float(value)})
    corr_df = pl.DataFrame(corr_rows)

    _t_profile = time.perf_counter()
    summary = _profile_table(active_df)
    prof_ms = (time.perf_counter() - _t_profile) * 1e3

    bbox = active_df.select(
        pl.col("longitude").min().alias("lon_min"),
        pl.col("longitude").max().alias("lon_max"),
        pl.col("latitude").min().alias("lat_min"),
        pl.col("latitude").max().alias("lat_max"),
    ).row(0, named=True)

    bullets = []
    comm_nulls = active_df["commissioning_year"].null_count()
    gen_nulls = active_df["generation_gwh_2017"].null_count()
    est_nulls = active_df["estimated_generation_gwh_2017"].null_count()
    if active_df.height and comm_nulls / active_df.height >= 0.25:
        bullets.append(
            f"- **`commissioning_year` is {comm_nulls / active_df.height * 100:.1f}% missing** "
            f"({comm_nulls:,} plants): older/retired and unreported plants lack a build year."
        )
    if active_df.height and gen_nulls / active_df.height >= 0.25:
        bullets.append(
            f"- **`generation_gwh_2017` is {gen_nulls / active_df.height * 100:.1f}% missing** "
            f"({gen_nulls:,} plants); `estimated_generation_gwh_2017` is "
            f"{est_nulls / active_df.height * 100:.1f}% missing ({est_nulls:,} plants)."
        )
    gen_min = active_df["generation_gwh_2017"].min()
    if gen_min is not None and float(gen_min) < 0:
        bullets.append(
            f"- **Negative `generation_gwh_2017` values (min {float(gen_min):.1f} GWh)** are real "
            "net-consumer (pumped-storage/facility load) records, not parse errors."
        )
    bullets.extend(
        [
            "- **Count is not capacity:** the DuckDB fuel-mix table in section 5 shows how large "
            "coal/gas plants dominate installed MW while solar leads plant count.",
            f"- **WGS84 bbox (lon/lat, EPSG:4326):** `{bbox['lon_min']:.4f}..{bbox['lon_max']:.4f}`, "
            f"`{bbox['lat_min']:.4f}..{bbox['lat_max']:.4f}`.",
        ]
    )
    profile_note = "**What this profile tells us** (" + (
        "filtered fuel selection" if fuel_filter.value else "all 34,936 plants"
    ) + ")\n" + "\n".join(bullets)

    mo.vstack(
        [
            mo.md(
                f"## 1. Polars Dataset Profile (Parquet-backed)\n"
                f"- **Parquet size:** `{parquet_kb:,.0f} KiB` | **Lazy Parquet load:** `{load_ms:.1f} ms` | "
                f"**Polars summary:** `{prof_ms:.1f} ms`"
            ),
            mo.ui.table(summary),
            mo.accordion({"Numeric correlations (Pearson)": mo.ui.table(corr_df)}),
            mo.md(profile_note),
        ]
    )
    return (active_df,)


@app.cell
def _(active_df, legacy_before, math, modern_from, mo, pl):
    drift_cols = ["capacity_mw", "primary_fuel", "estimated_generation_gwh_2017", "latitude", "longitude"]
    legacy_df = active_df.filter(pl.col("commissioning_year") < legacy_before.value).select(drift_cols)
    modern_df = active_df.filter(pl.col("commissioning_year") >= modern_from.value).select(drift_cols)

    def _psi(base: pl.Series, cand: pl.Series, *, bins: int = 10, eps: float = 1e-6) -> float:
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
                .select(
                    ((pl.col("x") - lo) / span * bins)
                    .floor()
                    .clip(0, bins - 1)
                    .cast(pl.Int64)
                    .alias("bin")
                )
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
        value = joined.select(
            ((pl.col("pct_cand") - pl.col("pct_base")) * (pl.col("pct_cand") / pl.col("pct_base")).log()).sum()
        ).item()
        return float(value)

    def _shares(df: pl.DataFrame) -> pl.DataFrame:
        vc = df.get_column("primary_fuel").drop_nulls().value_counts(normalize=True)
        value_col, prop_col = vc.columns
        return vc.rename({value_col: "primary_fuel", prop_col: "share"})

    if len(legacy_df) > 1 and len(modern_df) > 1:
        _drift_rows = []
        for col in ("capacity_mw", "estimated_generation_gwh_2017", "latitude", "longitude"):
            base = legacy_df.get_column(col).cast(pl.Float64)
            cand = modern_df.get_column(col).cast(pl.Float64)
            bv, cv = base.drop_nulls(), cand.drop_nulls()
            if bv.len() == 0 or cv.len() == 0:
                continue
            b_mean, c_mean = float(bv.mean()), float(cv.mean())
            b_std, c_std = float(bv.std() or 0.0), float(cv.std() or 0.0)
            pooled = math.sqrt((b_std * b_std + c_std * c_std) / 2.0)
            _drift_rows.append(
                {
                    "column": col,
                    "legacy_mean": b_mean,
                    "modern_mean": c_mean,
                    "legacy_null_rate": base.null_count() / max(legacy_df.height, 1),
                    "modern_null_rate": cand.null_count() / max(modern_df.height, 1),
                    "status_shift_sigma": ((c_mean - b_mean) / pooled) if pooled > 1e-12 else 0.0,
                    "psi": _psi(base, cand),
                }
            )
        drift_df = pl.DataFrame(_drift_rows).with_columns(pl.col(pl.Float64).round(4)).sort("psi", descending=True)
        fuel_drift = (
            _shares(legacy_df)
            .rename({"share": "legacy_share"})
            .join(
                _shares(modern_df).rename({"share": "modern_share"}),
                on="primary_fuel",
                how="full",
                coalesce=True,
            )
            .with_columns(
                pl.col("legacy_share").fill_null(0.0),
                pl.col("modern_share").fill_null(0.0),
            )
            .with_columns((pl.col("modern_share") - pl.col("legacy_share")).alias("share_delta"))
            .with_columns(pl.col(pl.Float64).round(4))
            .sort("modern_share", descending=True)
            .head(8)
        )
        strong = drift_df.filter(pl.col("psi") >= 0.2)
        if strong.height:
            psi_list = ", ".join(
                f"`{row['column']}` (PSI={row['psi']:.3f})" for row in strong.iter_rows(named=True)
            )
            drift_note = (
                "**What this means:** PSI ≥ 0.2 means distributions shifted materially between eras. "
                f"Here {psi_list} drifted; mean capacity fell as distributed renewables replaced large "
                "centralized legacy plants, and build geography moved — a real era shift, not sampling noise."
            )
        else:
            drift_note = (
                "**What this means:** no numeric histogram PSI ≥ 0.2 alert fired for this selection; "
                "compare the mean/null-rate and fuel-share columns for remaining differences."
            )
        drift_view = mo.vstack(
            [
                mo.md(
                    f"## 2. Era Drift (`< {legacy_before.value}`, n={len(legacy_df):,}) vs "
                    f"(`>= {modern_from.value}`, n={len(modern_df):,})"
                ),
                mo.ui.table(drift_df),
                mo.md("### Primary Fuel Share Shift"),
                mo.ui.table(fuel_drift),
                mo.md(drift_note),
            ]
        )
    else:
        drift_view = mo.md("## 2. Era Drift\n*Not enough rows in one of the selected eras.*")
    drift_view


@app.cell
def _(active_df, mo, pl, time):
    _t_cf = time.perf_counter()
    gen = pl.col("estimated_generation_gwh_2017").cast(pl.Float64)
    cap = pl.col("capacity_mw").cast(pl.Float64)
    cf_expr = (
        pl.when(gen.is_null() | cap.is_null())
        .then(pl.lit(None, dtype=pl.Float64))
        .when(cap <= 0.0)
        .then(pl.lit(0.0, dtype=pl.Float64))
        .otherwise(gen / (cap * 8.76))
    )
    cf_df = active_df.with_columns(cf_expr.alias("cf_2017"))
    cf_stats = (
        cf_df.select(
            pl.col("cf_2017").count().alias("valid"),
            pl.col("cf_2017").null_count().alias("null"),
            pl.col("cf_2017").mean().alias("mean"),
            pl.col("cf_2017").std().alias("std"),
            pl.col("cf_2017").min().alias("min"),
            pl.col("cf_2017").max().alias("max"),
        )
        .with_columns(pl.col(pl.Float64).round(4))
    )
    anomalies_df = (
        cf_df.filter(pl.col("cf_2017") > 1.0)
        .sort("cf_2017", descending=True)
        .select(["country", "name", "primary_fuel", "capacity_mw", "estimated_generation_gwh_2017", "cf_2017"])
    )
    neg_count = cf_df.filter(pl.col("cf_2017") < 0.0).height
    cf_ms = (time.perf_counter() - _t_cf) * 1e3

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
            f"(fuel: {fuels}; country: {countries}). A shared multiplier points to an upstream WRI "
            "2017 generation-estimator ratio bug rather than random sensor noise."
        )
    else:
        audit_note = "**Why this matters:** no plant in this selection exceeds the physical 100% capacity-factor ceiling."
    mo.vstack(
        [
            mo.md(
                f"## 3. Polars Capacity-Factor Audit (> 100%) — `{cf_ms:.1f} ms`\n"
                f"Computed with native Polars nullable expressions (`null` inputs stay null, "
                f"`capacity <= 0` maps to 0.0); flagged **{len(anomalies_df):,}** plants with CF > 1.0 "
                f"and **{neg_count:,}** with CF < 0.0:"
            ),
            mo.ui.table(cf_stats),
            mo.ui.table(anomalies_df.head(20)),
            mo.md(audit_note),
        ]
    )
    return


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
                    f"## 4. Leakage-Safe GPU `pahoe.features` Pipeline\n"
                    f"Fitted strictly on **Legacy train** (`n={len(train_split):,}`), transformed "
                    f"**Modern test** (`n={len(test_split):,}`) on Vulkan:"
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
        feat_view = mo.md("## 4. Leakage-Safe GPU `pahoe.features` Pipeline\n*Not enough rows in train/test split.*")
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
    _fuel_rows = fuel_summary.to_dicts()
    fuel_note = "**How to read this:** select a fuel filter above to compare subsets."
    if _fuel_rows:
        by_count = sorted(_fuel_rows, key=lambda r: r["plants"] or 0, reverse=True)[:3]
        by_cap = sorted(_fuel_rows, key=lambda r: r["total_gw"] or 0, reverse=True)[:3]
        count_txt = ", ".join(f"{r['primary_fuel']} ({r['plants']:,})" for r in by_count)
        cap_txt = ", ".join(f"{r['primary_fuel']} {r['total_gw']:.1f} GW" for r in by_cap)
        nuclear = next((r for r in _fuel_rows if r["primary_fuel"] == "Nuclear"), None)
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
            "fewer, large coal/gas/nuclear plants dominate capacity — explaining the `capacity_mw` era shift above."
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
