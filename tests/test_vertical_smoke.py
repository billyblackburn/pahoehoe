"""Vertical, lazy-import, integration-script, and Array API extension smoke tests.

Covers P1/P2 roadmap invariants without adding any runtime dependencies beyond NumPy:
- Zero eager imports of optional verticals on ``import pahoe*``.
- Arrow / DataFrame / GeoArrow roundtrips across installed optional engines.
- Syntax verification of all ``examples/integrations/**/*.py`` scripts and live execution
  of scripts whose optional dependencies are installed.
- Full Array API 2025.12 parity between ``pahoe.{linalg,fft}`` and ``pahoe.array_api.{linalg,fft}``.
- Syntax and lean-import checks for ``apps/[!_]*.py`` and reference modules.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pahoe
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
INTEGRATIONS_DIR = REPO_ROOT / "examples" / "integrations"
APPS_DIR = REPO_ROOT / "apps"

OPTIONAL_PACKAGES = (
    "pyarrow",
    "polars",
    "duckdb",
    "pandas",
    "datafusion",
    "lance",
    "narwhals",
    "ibis",
    "scipy",
    "sklearn",
    "einops",
    "array_api_extra",
    "PIL",
    "xarray",
    "zarr",
    "h5py",
    "dask",
    "rasterio",
    "skimage",
    "soundfile",
    "laspy",
    "trimesh",
    "pyvista",
    "arviz",
    "geopandas",
    "lonboard",
    "torch",
    "networkx",
    "awkward",
    "pint",
    "emcee",
    "optuna",
)

ARRAY_API_2025_12_LINALG = (
    "cholesky",
    "cross",
    "det",
    "diagonal",
    "eig",
    "eigh",
    "eigvals",
    "eigvalsh",
    "inv",
    "matmul",
    "matrix_norm",
    "matrix_power",
    "matrix_rank",
    "matrix_transpose",
    "outer",
    "pinv",
    "qr",
    "slogdet",
    "solve",
    "svd",
    "svdvals",
    "tensordot",
    "trace",
    "vecdot",
    "vector_norm",
)

ARRAY_API_2025_12_FFT = (
    "fft",
    "ifft",
    "fftn",
    "ifftn",
    "rfft",
    "irfft",
    "rfftn",
    "irfftn",
    "hfft",
    "ihfft",
    "fftfreq",
    "rfftfreq",
    "fftshift",
    "ifftshift",
)

RUNNABLE_INTEGRATIONS: dict[str, tuple[str, ...]] = {
    "numpy/numpy_example.py": (),
    "dlpack/dlpack_example.py": (),
    "dlpack/all_in_one_interop_showcase.py": (),
    "arrow/pyarrow_example.py": ("pyarrow",),
    "arrow/arrow_stream_example.py": ("pyarrow",),
    "arrow/pandas_example.py": ("pandas", "pyarrow"),
    "arrow/polars_example.py": ("polars", "pyarrow"),
    "arrow/duckdb_example.py": ("duckdb", "pyarrow"),
    "arrow/geoarrow_example.py": ("pyarrow",),
    "numpy/pillow_example.py": ("PIL",),
    "array_api/sklearn_array_api_example.py": ("sklearn", "scipy"),
    "dlpack/torch_slang_autograd_example.py": ("torch",),
    "plugins/networkx_backend_example.py": ("networkx",),
    "plugins/zarr_example.py": ("zarr",),
    "plugins/awkward_example.py": ("awkward",),
    "numpy/pint_example.py": ("pint",),
    "numpy/emcee_example.py": ("emcee",),
    "numpy/optuna_example.py": ("optuna",),
}


def _require_repo_only_workloads() -> None:
    if importlib.util.find_spec("pahoe_workloads") is None:
        pytest.skip("repo-only pahoe_workloads package is not present in this source tree")


def test_lazy_imports_clean_subprocess() -> None:
    """Importing core and optional pahoe bridges must never eagerly import optional packages."""
    _require_repo_only_workloads()
    code = f"""
import sys
import pahoe
import pahoe.arrow
import pahoe.arrow.geo
import pahoe.arrow.interop
import pahoe.arrow.table
import pahoe.linalg
import pahoe.fft
import pahoe.sparse
import pahoe.spatial
import pahoe.random
import pahoe.ndimage
import pahoe_workloads.sklearn
import pahoe.scipy_bridge
import pahoe_workloads.mcmc
import pahoe_workloads.photonics
import pahoe_workloads.mini_llama
import pahoe_workloads.gguf
import pahoe_workloads.safetensors
import pahoe.torch
import pahoe.torch_bridge
import pahoe.networkx_backend
import pahoe.zarr_codecs
import pahoe.awkward
opts = {list(OPTIONAL_PACKAGES)!r}
loaded = sorted(p for p in opts if p in sys.modules or any(m.startswith(p + ".") for m in sys.modules))
assert not loaded, f"Eagerly imported optional packages: {{loaded}}"
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lazy-import check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_reference_workloads_quarantined_from_core() -> None:
    """Core pahoe must not expose or eagerly import repo-only reference workloads."""
    _require_repo_only_workloads()
    code = """
import sys
import pahoe
assert 'pahoe_workloads' not in sys.modules
for name in ('sklearn', 'features', 'eda', 'mcmc', 'mini_llama', 'gguf', 'safetensors', 'photonics'):
    assert not hasattr(pahoe, name), name
import pahoe_workloads
assert 'pahoe_workloads' in sys.modules
import pahoe_workloads.sklearn
import pahoe_workloads.features
import pahoe_workloads.eda
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"workload quarantine check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_dataframe_and_geo_arrow_smoke(device) -> None:
    """Roundtrip values and nulls through installed Arrow/DataFrame engines and GeoArrow."""
    pa = pytest.importorskip("pyarrow")
    from pahoe import arrow as pa_gpu
    from pahoe.arrow import geo as pa_geo

    arr = pa.array([1.0, None, 3.0, 4.0], type=pa.float32())
    col = pa_gpu.Column.from_arrow(arr, device=device)
    out = pa.array(col)
    assert out.to_pylist() == [1.0, None, 3.0, 4.0]

    tbl = pa_gpu.Table.from_pyarrow(
        pa.table({"x": arr, "y": pa.array([2.0, 3.0, None, 5.0], type=pa.float32())}),
        device=device,
    )
    tbl_pa = tbl.to_pyarrow()
    assert tbl_pa.column("x").to_pylist() == [1.0, None, 3.0, 4.0]
    assert tbl_pa.column("y").to_pylist() == [2.0, 3.0, None, 5.0]

    pts = pa_geo.points_from_lon_lat([-122.3, 0.0, None], [47.6, 51.5, 10.0], device=device)
    pts_pa = pts.to_pyarrow()
    assert len(pts_pa) == 3
    assert pts_pa.is_null().to_pylist() == [False, False, True]

    if importlib.util.find_spec("polars") is not None:
        import polars as pl

        df_pl = pl.DataFrame({"v": pl.Series([10.0, None, 30.0], dtype=pl.Float32)})
        t_pl = pa_gpu.Table.from_polars(df_pl, device=device)
        assert t_pl.to_polars()["v"].to_list() == [10.0, None, 30.0]

    if importlib.util.find_spec("duckdb") is not None:
        import duckdb

        con = duckdb.connect()
        pa_gpu.register_duckdb_udf(con, "smoke_dbl", lambda a: pa_gpu.add(a, a), ["FLOAT"], "FLOAT", device=device)
        got = [r[0] for r in con.execute("SELECT smoke_dbl(v) FROM (VALUES (1.0::FLOAT), (NULL), (3.0::FLOAT)) t(v)").fetchall()]
        assert got == [2.0, None, 6.0]

    if importlib.util.find_spec("pandas") is not None:
        import pandas as pd

        ser = pd.Series([1.0, np.nan, 3.0], dtype="float32")
        c_pd = pa_gpu.Column.from_pandas(ser, device=device)
        assert np.allclose(c_pd.to_pandas().to_numpy(dtype=np.float32), ser.to_numpy(), equal_nan=True)

    if importlib.util.find_spec("narwhals") is not None and importlib.util.find_spec("polars") is not None:
        import narwhals as nw
        import polars as pl

        df = nw.from_native(pl.DataFrame({"x": [1.0, 2.0, 3.0]}))
        assert df["x"].to_list() == [1.0, 2.0, 3.0]


def test_integration_scripts_syntax() -> None:
    """Every integration script in examples/integrations/**/*.py must parse cleanly."""
    scripts = sorted(INTEGRATIONS_DIR.rglob("*.py"))
    assert len(scripts) >= 25
    for script in scripts:
        ast.parse(script.read_text(encoding="utf-8"), filename=str(script))


@pytest.mark.parametrize("script_name,required_mods", sorted(RUNNABLE_INTEGRATIONS.items()))
def test_integration_script_runs(script_name: str, required_mods: tuple[str, ...], tmp_path: Path) -> None:
    """Execute integration scripts whose optional dependencies are installed."""
    missing = [m for m in required_mods if importlib.util.find_spec(m) is None]
    if missing:
        pytest.skip(f"optional dep(s) not installed: {missing}")
    script = INTEGRATIONS_DIR / script_name
    assert script.exists()
    env = os.environ.copy()
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"{script_name} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_linalg_and_fft_array_api_2025_12_parity(device) -> None:
    """Keep pahoe.linalg/fft namespace exports synced with Array API 2025.12."""
    xp = pahoe.array_api
    linalg_all = set(pahoe.linalg.__all__)
    for name in ARRAY_API_2025_12_LINALG:
        assert hasattr(xp.linalg, name), f"xp.linalg missing {name}"
        assert hasattr(pahoe.linalg, name), f"pahoe.linalg missing {name}"
        assert name in linalg_all, f"pahoe.linalg.__all__ missing {name}"
    for name in ARRAY_API_2025_12_FFT:
        assert hasattr(xp.fft, name), f"xp.fft missing {name}"
        assert hasattr(pahoe.fft, name), f"pahoe.fft missing {name}"

    a = pahoe.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32, device=device)
    np.testing.assert_allclose(pahoe.linalg.matrix_transpose(a).to_numpy(), [[1.0, 3.0], [2.0, 4.0]])
    np.testing.assert_allclose(pahoe.linalg.trace(a).to_numpy(), 5.0)
    u = pahoe.asarray([1.0, 2.0], dtype=np.float32, device=device)
    v = pahoe.asarray([3.0, 4.0], dtype=np.float32, device=device)
    np.testing.assert_allclose(pahoe.linalg.outer(u, v).to_numpy(), [[3.0, 4.0], [6.0, 8.0]])
    np.testing.assert_allclose(pahoe.linalg.vecdot(u, v).to_numpy(), 11.0)


def test_reference_apps_parse_and_lean() -> None:
    """Plain-Python surface/showcase apps parse cleanly without notebook runtimes."""
    _require_repo_only_workloads()
    if not APPS_DIR.is_dir():
        pytest.skip("repo-only apps directory is not present in this source tree")
    surface_apps = sorted(APPS_DIR.glob("*_app.py"))
    showcase_apps = sorted((APPS_DIR / "showcase").glob("*.py"))
    assert len(surface_apps) == 6, f"expected 6 surface apps, found {[p.name for p in surface_apps]}"
    assert len(showcase_apps) == 5, f"expected 5 showcase apps, found {[p.name for p in showcase_apps]}"
    apps = [*surface_apps, *showcase_apps, APPS_DIR / "_stream.py"]
    for app in apps:
        text = app.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(app))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name.split(".")[0] != "marimo" for alias in node.names), f"{app} imports marimo"
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "marimo", f"{app} imports marimo"
    # marimo is out of scope: it must not linger in dependencies, tasks, or CI workflows.
    for rel in ("pyproject.toml", "pixi.toml", ".github/workflows/ci.yml", ".github/workflows/release.yml"):
        assert "marimo" not in (REPO_ROOT / rel).read_text(encoding="utf-8").lower(), f"{rel} still references marimo"
    # Ensure reference modules stay importable without extra dependencies.
    for mod in ("pahoe_workloads.gguf", "pahoe_workloads.safetensors", "pahoe_workloads.mcmc", "pahoe_workloads.photonics", "pahoe_workloads.mini_llama"):
        assert importlib.import_module(mod) is not None
