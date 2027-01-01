"""Public C SDK (pahoe.h + CMake package + pkg-config) build/install smoke test."""

from __future__ import annotations

import ctypes
import importlib.util
import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.vulkan

REPO_ROOT = Path(__file__).resolve().parent.parent
SMOKE_SOURCE = REPO_ROOT / "examples" / "c" / "smoke.c"
ARROW_SOURCE = REPO_ROOT / "examples" / "c" / "arrow_c_data.c"
CPP_SMOKE_SOURCE = REPO_ROOT / "examples" / "cpp" / "smoke.cpp"
CPP_NV12_SOURCE = REPO_ROOT / "examples" / "cpp" / "nv12_dmabuf_pipeline.cpp"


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

    # Installed layout: umbrella + subheaders (C + C++20), shared libs, CMake package, pkg-config.
    assert (prefix / "include" / "pahoe" / "pahoe.h").is_file()
    assert (prefix / "include" / "pahoe" / "pahoe.hpp").is_file()
    for header in ("pahoe_bindings.h", "pahoe_runtime.h", "pahoe_slang.h"):
        assert (prefix / "include" / "pahoe" / header).is_file()
    assert (build / "pahoe_c_arrow_example").is_file()
    assert (build / "pahoe_cpp_smoke").is_file()
    assert (build / "pahoe_cpp_nv12_dmabuf_pipeline").is_file()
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

    # Build-tree pure-C Arrow C Data example (nullable sliced column + all-valid column).
    arrow_out = _run([str(build / "pahoe_c_arrow_example")], env=env)
    assert "pahoe_c_arrow_c_data OK" in arrow_out.stdout
    assert "null_count=3" in arrow_out.stdout
    assert "validity=NULL" in arrow_out.stdout

    # Optional real-consumer check: import the C-produced ArrowArray/ArrowSchema
    # zero-copy into PyArrow (skipped if PyArrow is not installed in this env).
    compiler = shutil.which("cc")
    if compiler is not None and importlib.util.find_spec("pyarrow") is not None:
        import pyarrow as pa

        class ArrowSchema(ctypes.Structure):
            _fields_ = [
                ("format", ctypes.c_void_p),
                ("name", ctypes.c_void_p),
                ("metadata", ctypes.c_void_p),
                ("flags", ctypes.c_int64),
                ("n_children", ctypes.c_int64),
                ("children", ctypes.c_void_p),
                ("dictionary", ctypes.c_void_p),
                ("release", ctypes.c_void_p),
                ("private_data", ctypes.c_void_p),
            ]

        class ArrowArray(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_int64),
                ("null_count", ctypes.c_int64),
                ("offset", ctypes.c_int64),
                ("n_buffers", ctypes.c_int64),
                ("n_children", ctypes.c_int64),
                ("buffers", ctypes.c_void_p),
                ("children", ctypes.c_void_p),
                ("dictionary", ctypes.c_void_p),
                ("release", ctypes.c_void_p),
                ("private_data", ctypes.c_void_p),
            ]

        arrow_so = tmp_path / "libpahoe_arrow_example.so"
        _run(
            [
                compiler,
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Wpedantic",
                "-Werror",
                "-shared",
                "-fPIC",
                "-DPAHOE_ARROW_NO_MAIN",
                f"-I{prefix / 'include'}",
                str(ARROW_SOURCE),
                "-L",
                str(lib_dir),
                "-lpahoe",
                "-lpahoe_slang",
                "-Wl,--allow-shlib-undefined",
                f"-Wl,-rpath,{lib_dir}",
                f"-Wl,-rpath,{_conda_lib_dir()}",
                "-o",
                str(arrow_so),
            ],
            env=env,
        )
        arrow_lib = ctypes.CDLL(str(arrow_so))
        arrow_lib.pahoe_arrow_example_build.argtypes = [
            ctypes.POINTER(ArrowSchema),
            ctypes.POINTER(ArrowArray),
        ]
        arrow_lib.pahoe_arrow_example_build.restype = ctypes.c_int
        schema = ArrowSchema()
        array = ArrowArray()
        assert arrow_lib.pahoe_arrow_example_build(ctypes.byref(schema), ctypes.byref(array)) == 0
        pa_array = pa.Array._import_from_c(ctypes.addressof(array), ctypes.addressof(schema))
        pa_array.validate(full=True)
        assert pa_array.type == pa.float32()
        assert len(pa_array) == 11
        assert pa_array.null_count == 3
        assert pa_array.to_pylist() == [
            -1.25,
            0.0,
            None,
            2.5,
            3.75,
            None,
            6.25,
            7.5,
            8.75,
            None,
            11.25,
        ]
        del pa_array

    # Build-tree C++20 smoke & NV12 DMA-BUF media pipeline binaries.
    cpp_build_out = _run([str(build / "pahoe_cpp_smoke")], env=env)
    assert "pahoe_cpp_image_kernel OK" in cpp_build_out.stdout
    assert "pahoe_cpp_smoke OK" in cpp_build_out.stdout
    nv12_build_out = _run([str(build / "pahoe_cpp_nv12_dmabuf_pipeline")], env=env)
    assert "pahoe_cpp_nv12_dmabuf_pipeline OK" in nv12_build_out.stdout

    # C++20 CMake package consumer using pahoe::pahoe_cpp + pahoe::pahoe_slang.
    cpp_consumer = tmp_path / "cpp-consumer"
    cpp_consumer.mkdir()
    shutil.copy2(CPP_SMOKE_SOURCE, cpp_consumer / "smoke.cpp")
    shutil.copy2(CPP_NV12_SOURCE, cpp_consumer / "nv12_dmabuf_pipeline.cpp")
    (cpp_consumer / "CMakeLists.txt").write_text(
        """
cmake_minimum_required(VERSION 3.20)
project(pahoe_cpp_sdk_consumer CXX)
find_package(pahoe CONFIG REQUIRED)
add_executable(pahoe_cpp_consumer smoke.cpp)
target_link_libraries(pahoe_cpp_consumer PRIVATE pahoe::pahoe_cpp pahoe::pahoe_slang)
target_compile_options(pahoe_cpp_consumer PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_executable(pahoe_cpp_nv12_consumer nv12_dmabuf_pipeline.cpp)
target_link_libraries(pahoe_cpp_nv12_consumer PRIVATE pahoe::pahoe_cpp pahoe::pahoe_slang)
target_compile_options(pahoe_cpp_nv12_consumer PRIVATE -Wall -Wextra -Wpedantic -Werror)
""".lstrip(),
        encoding="utf-8",
    )
    cpp_consumer_build = tmp_path / "cpp-consumer-build"
    _run(
        [
            cmake,
            "-S",
            str(cpp_consumer),
            "-B",
            str(cpp_consumer_build),
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_PREFIX_PATH={prefix}",
            "-DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined",
        ]
    )
    _run([cmake, "--build", str(cpp_consumer_build), "--parallel", "2"])
    cpp_exe = cpp_consumer_build / "pahoe_cpp_consumer"
    assert cpp_exe.is_file()
    cpp_out = _run([str(cpp_exe)], env=env)
    assert "pahoe_cpp_image_kernel OK" in cpp_out.stdout
    assert "pahoe_cpp_smoke OK" in cpp_out.stdout
    nv12_exe = cpp_consumer_build / "pahoe_cpp_nv12_consumer"
    assert nv12_exe.is_file()
    nv12_out = _run([str(nv12_exe)], env=env)
    assert "pahoe_cpp_nv12_dmabuf_pipeline OK" in nv12_out.stdout

    # Runtime-only C++20 CMake consumer (links ONLY pahoe::pahoe_cpp, no pahoe::pahoe_slang).
    rt_consumer = tmp_path / "cpp-runtime-only"
    rt_consumer.mkdir()
    (rt_consumer / "main.cpp").write_text(
        """
#include <pahoe/pahoe.hpp>
#include <cmath>
#include <iostream>
#include <vector>

int main() {
    pahoe::Device dev(0);
    const std::vector<float> src{1.0f, 2.5f, -3.0f, 4.25f};
    pahoe::Buffer buf = dev.upload(src);
    const std::vector<float> dst = buf.to_vector<float>();
    if (dst.size() != src.size()) return 1;
    for (std::size_t i = 0; i < src.size(); ++i) {
        if (std::fabs(dst[i] - src[i]) > 1e-6f) return 1;
    }
    std::cout << "pahoe_cpp_runtime_only OK\\n";
    return 0;
}
""".lstrip(),
        encoding="utf-8",
    )
    (rt_consumer / "CMakeLists.txt").write_text(
        """
cmake_minimum_required(VERSION 3.20)
project(pahoe_cpp_runtime_only CXX)
find_package(pahoe CONFIG REQUIRED)
add_executable(pahoe_cpp_runtime_only main.cpp)
target_link_libraries(pahoe_cpp_runtime_only PRIVATE pahoe::pahoe_cpp)
target_compile_options(pahoe_cpp_runtime_only PRIVATE -Wall -Wextra -Wpedantic -Werror)
""".lstrip(),
        encoding="utf-8",
    )
    rt_build = tmp_path / "cpp-runtime-only-build"
    _run(
        [
            cmake,
            "-S",
            str(rt_consumer),
            "-B",
            str(rt_build),
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_PREFIX_PATH={prefix}",
            "-DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined",
        ]
    )
    _run([cmake, "--build", str(rt_build), "--parallel", "2"])
    rt_out = _run([str(rt_build / "pahoe_cpp_runtime_only")], env=env)
    assert "pahoe_cpp_runtime_only OK" in rt_out.stdout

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
                    "-lm",
                    "-o",
                    str(pc_exe),
                ],
                env=pc_env,
            )
            pc_out = _run([str(pc_exe)], env=env)
            assert "pahoe_c_smoke OK" in pc_out.stdout
            pc_arrow_exe = tmp_path / "pahoe_pc_arrow_example"
            _run(
                [
                    compiler,
                    "-std=c11",
                    "-Wall",
                    "-Wextra",
                    "-Wpedantic",
                    "-Werror",
                    "-Wl,--allow-shlib-undefined",
                    str(ARROW_SOURCE),
                    *flags,
                    "-lm",
                    "-o",
                    str(pc_arrow_exe),
                ],
                env=pc_env,
            )
            pc_arrow_out = _run([str(pc_arrow_exe)], env=env)
            assert "pahoe_c_arrow_c_data OK" in pc_arrow_out.stdout
        cxx_compiler = shutil.which("c++")
        if cxx_compiler is not None:
            pc_cpp_exe = tmp_path / "pahoe_pc_cpp_consumer"
            _run(
                [
                    cxx_compiler,
                    "-std=c++20",
                    "-Wall",
                    "-Wextra",
                    "-Wpedantic",
                    "-Werror",
                    "-Wl,--allow-shlib-undefined",
                    str(CPP_SMOKE_SOURCE),
                    *flags,
                    "-o",
                    str(pc_cpp_exe),
                ],
                env=pc_env,
            )
            pc_cpp_out = _run([str(pc_cpp_exe)], env=env)
            assert "pahoe_cpp_smoke OK" in pc_cpp_out.stdout


def test_rust_sdk_build_and_smoke(tmp_path: Path) -> None:
    """Build and run the zero-dependency Rust FFI crate (default + runtime-only) under -D warnings."""
    cargo = shutil.which("cargo")
    if cargo is None:
        pytest.skip("cargo not available")

    manifest = REPO_ROOT / "examples" / "rust" / "Cargo.toml"
    if not manifest.is_file():
        pytest.skip("examples/rust/Cargo.toml not present")

    lib_dir = REPO_ROOT / "build"
    if not ((lib_dir / "libpahoe.so").is_file() and (lib_dir / "libpahoe_slang.so").is_file()):
        cmake = shutil.which("cmake")
        ninja = shutil.which("ninja")
        if cmake is None or ninja is None:
            pytest.skip("libpahoe.so not prebuilt and cmake/ninja unavailable")
        lib_dir = tmp_path / "native-build"
        _run(
            [
                cmake,
                "-S",
                str(REPO_ROOT / "csrc"),
                "-B",
                str(lib_dir),
                "-G",
                "Ninja",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DPAHOE_BUILD_C_SDK=OFF",
                "-DPAHOE_BUILD_C_EXAMPLES=OFF",
            ]
        )
        _run([cmake, "--build", str(lib_dir), "--parallel", "2"])

    target_dir = tmp_path / "rust-target"
    env = os.environ.copy()
    env["PAHOE_LIB_DIR"] = str(lib_dir)
    env["RUSTFLAGS"] = "-D warnings"
    env["CARGO_TARGET_DIR"] = str(target_dir)
    for vk_var in ("VK_DRIVER_FILES", "VK_ICD_FILENAMES", "VK_ADD_LAYER_PATH"):
        if env.get(vk_var):
            parts = []
            for p in env[vk_var].split(os.pathsep):
                path = Path(p)
                parts.append(str(path if path.is_absolute() else (REPO_ROOT / path).resolve()))
            env[vk_var] = os.pathsep.join(parts)
    ld_parts = [str(lib_dir), _conda_lib_dir()]
    if env.get("LD_LIBRARY_PATH"):
        ld_parts.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(ld_parts)

    _run([cargo, "test", "--manifest-path", str(manifest), "--", "--test-threads=1"], env=env)
    smoke_out = _run(
        [cargo, "run", "--manifest-path", str(manifest), "--example", "smoke"],
        env=env,
    )
    assert "pahoe_rs_image_kernel OK" in smoke_out.stdout
    assert "pahoe_rs_smoke OK" in smoke_out.stdout

    _run(
        [
            cargo,
            "test",
            "--manifest-path",
            str(manifest),
            "--no-default-features",
            "--",
            "--test-threads=1",
        ],
        env=env,
    )
    rt_out = _run(
        [
            cargo,
            "run",
            "--manifest-path",
            str(manifest),
            "--no-default-features",
            "--example",
            "runtime_only",
        ],
        env=env,
    )
    assert "pahoe_rs_runtime_only OK" in rt_out.stdout
