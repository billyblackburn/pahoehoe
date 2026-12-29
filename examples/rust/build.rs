use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn has_libpahoe(dir: &Path) -> bool {
    dir.join("libpahoe.so").is_file()
}

fn find_via_pkg_config() -> Option<PathBuf> {
    let out = Command::new("pkg-config")
        .args(["--libs-only-L", "pahoe"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let stdout = String::from_utf8(out.stdout).ok()?;
    for tok in stdout.split_whitespace() {
        if let Some(raw) = tok.strip_prefix("-L") {
            let p = PathBuf::from(raw);
            if has_libpahoe(&p) {
                return Some(p);
            }
        }
    }
    None
}

fn find_lib_dir() -> PathBuf {
    if let Ok(explicit) = env::var("PAHOE_LIB_DIR") {
        let p = PathBuf::from(&explicit);
        if has_libpahoe(&p) {
            return p;
        }
        panic!(
            "PAHOE_LIB_DIR={explicit} does not contain libpahoe.so. \
             Build csrc first or point PAHOE_LIB_DIR to an installed SDK lib directory."
        );
    }

    if let Some(pc_dir) = find_via_pkg_config() {
        return pc_dir;
    }

    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let candidates = [
        manifest.join("../../build"),
        manifest.join("../../csrc/build"),
        manifest.join("../../python/pahoe"),
    ];
    for c in candidates {
        if has_libpahoe(&c) {
            return c.canonicalize().unwrap_or(c);
        }
    }

    panic!(
        "Could not locate libpahoe.so. Set PAHOE_LIB_DIR or PKG_CONFIG_PATH, \
         or build the C runtime in the repo root (pixi run build)."
    );
}

fn main() {
    println!("cargo:rerun-if-env-changed=PAHOE_LIB_DIR");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_PATH");
    println!("cargo:rerun-if-env-changed=CONDA_PREFIX");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_SLANG");

    let lib_dir = find_lib_dir();
    let slang_enabled = env::var_os("CARGO_FEATURE_SLANG").is_some();

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=pahoe");
    if slang_enabled {
        if !lib_dir.join("libpahoe_slang.so").is_file() {
            panic!(
                "Feature `slang` enabled, but {} does not contain libpahoe_slang.so. \
                 Disable default features (--no-default-features) for runtime-only use.",
                lib_dir.display()
            );
        }
        println!("cargo:rustc-link-lib=dylib=pahoe_slang");
    }

    // Conda linkers may not search system Vulkan/glibc dirs; shared libraries resolve
    // their own DT_NEEDED entries at runtime.
    println!("cargo:rustc-link-arg=-Wl,--allow-shlib-undefined");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
    if let Ok(conda) = env::var("CONDA_PREFIX") {
        let conda_lib = PathBuf::from(conda).join("lib");
        if conda_lib.is_dir() {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", conda_lib.display());
        }
    }
}
