"""Public C SDK (pahoe.h + CMake package + pkg-config) build/install smoke test."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.vulkan

REPO_ROOT = Path(__file__).resolve().parent.parent
SMOKE_SOURCE = REPO_ROOT / "examples" / "c" / "smoke.c"


def _conda_lib_dir() -> str:
    env = os.environ.get("CONDA_PREFIX")
    if env:
        return str(Path(env) / "lib")
    fallback = REPO_ROOT / ".pixi" / "envs" / "default" / "lib"
    return str(fallback)


def _run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise AssertionError(
            f"command failed ({proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def test_c_sdk_install_cmake_consumer_and_smoke(tmp_path: Path) -> None:
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("cmake not available")
    ninja = shutil.which("ninja")
    if ninja is None:
        pytest.skip("ninja not available")

    build = tmp_path / "build"
    prefix = tmp_path / "prefix"
    configure = [
        cmake,
        "-S",
        str(REPO_ROOT / "csrc"),
        "-B",
        str(build),
        "-G",
        "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_INSTALL_PREFIX={prefix}",
        "-DPAHOE_BUILD_C_SDK=ON",
        "-DPAHOE_BUILD_C_EXAMPLES=ON",
    ]
    _run(configure)
    _run([cmake, "--build", str(build), "--parallel", "2"])
    _run([cmake, "--install", str(build)])

    # Installed layout: umbrella + subheaders, shared libs, CMake package, pkg-config.
    assert (prefix / "include" / "pahoe" / "pahoe.h").is_file()
    for header in ("pahoe_bindings.h", "pahoe_runtime.h", "pahoe_slang.h"):
        assert (prefix / "include" / "pahoe" / header).is_file()
    lib_dirs = [p for p in prefix.glob("lib*") if p.is_dir()]
    assert lib_dirs, f"no lib directory under {prefix}"
    lib_dir = next((p for p in lib_dirs if (p / "libpahoe.so").is_file()), lib_dirs[0])
    assert (lib_dir / "libpahoe.so").is_file()
    assert (lib_dir / "libpahoe_slang.so").is_file()
    assert (lib_dir / "pkgconfig" / "pahoe.pc").is_file()
    assert (lib_dir / "cmake" / "pahoe" / "pahoeConfig.cmake").is_file()
    assert (lib_dir / "cmake" / "pahoe" / "pahoeTargets.cmake").is_file()

    pc_text = (lib_dir / "pkgconfig" / "pahoe.pc").read_text(encoding="utf-8")
    assert "Version: " in pc_text
    assert "-lpahoe" in pc_text and "-lpahoe_slang" in pc_text

    # CMake package consumer using find_package(pahoe CONFIG REQUIRED).
    consumer = tmp_path / "consumer"
    consumer.mkdir()
    shutil.copy2(SMOKE_SOURCE, consumer / "smoke.c")
    (consumer / "CMakeLists.txt").write_text(
        """
cmake_minimum_required(VERSION 3.20)
project(pahoe_c_sdk_consumer C)
find_package(pahoe CONFIG REQUIRED)
add_executable(pahoe_c_consumer smoke.c)
target_link_libraries(pahoe_c_consumer PRIVATE pahoe::pahoe pahoe::pahoe_slang)
""".lstrip(),
        encoding="utf-8",
    )
    consumer_build = tmp_path / "consumer-build"
    _run(
        [
            cmake,
            "-S",
            str(consumer),
            "-B",
            str(consumer_build),
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_PREFIX_PATH={prefix}",
            # Conda's cross-linker defaults stricter than the system loader; allow
            # transitive symbols in shared deps (pahoe resolves Vulkan/Slang at runtime).
            "-DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined",
        ]
    )
    _run([cmake, "--build", str(consumer_build), "--parallel", "2"])
    exe = consumer_build / "pahoe_c_consumer"
    assert exe.is_file()

    env = os.environ.copy()
    ld_parts = [str(lib_dir), _conda_lib_dir()]
    if env.get("LD_LIBRARY_PATH"):
        ld_parts.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(ld_parts)
    out = _run([str(exe)], env=env)
    assert "pahoe C SDK" in out.stdout
    assert "pahoe_c_smoke OK" in out.stdout

    # pkg-config metadata: validate via binary when available, else check fields.
    pkg_config = shutil.which("pkg-config")
    if pkg_config is not None:
        pc_env = env.copy()
        pc_env["PKG_CONFIG_PATH"] = str(lib_dir / "pkgconfig")
        flags = _run([pkg_config, "--cflags", "--libs", "pahoe"], env=pc_env).stdout.split()
        compiler = shutil.which("cc")
        if compiler is not None:
            pc_exe = tmp_path / "pahoe_pc_consumer"
            _run(
                [
                    compiler,
                    "-Wl,--allow-shlib-undefined",
                    # Object before libraries: GNU ld --as-needed (Ubuntu default)
                    # drops -lpahoe if it appears before the source file.
                    str(SMOKE_SOURCE),
                    *flags,
                    "-o",
                    str(pc_exe),
                ],
                env=pc_env,
            )
            pc_out = _run([str(pc_exe)], env=env)
            assert "pahoe_c_smoke OK" in pc_out.stdout
