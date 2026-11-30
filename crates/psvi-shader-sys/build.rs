// Build script for psvi-shader-sys.
//
// Finds the translator's static bundle (`libkyty_shader_bundle.a`, `kyty_shader_bundle.lib` on MSVC) through KYTY_SHADER_LIB_DIR and
// its header through KYTY_SHADER_INCLUDE_DIR. When the library directory is unset (or the archive
// is missing), the crate builds in STUB mode: every entry point returns
// KYTY_SHADER_ERROR_UNSUPPORTED (or a neutral value), `AVAILABLE` is false, and tests skip.
//
// When the header is available it is checked against the ABI version these bindings were written
// for (major must match), so a changed header is noticed at build time.

use std::env;
use std::path::PathBuf;

const BINDINGS_ABI_MAJOR: u32 = 1;

fn main() {
    println!("cargo:rerun-if-env-changed=KYTY_SHADER_LIB_DIR");
    println!("cargo:rerun-if-env-changed=KYTY_SHADER_INCLUDE_DIR");
    println!("cargo:rustc-check-cfg=cfg(kyty_shader_stub)");
    println!("cargo:rustc-check-cfg=cfg(kyty_abi_1_5)");
    println!("cargo:rustc-check-cfg=cfg(kyty_abi_1_6)");
    // ABI 1.5 entry points (kyty_shader_call_link_emit) are bound when the header given by
    // KYTY_SHADER_INCLUDE_DIR declares minor >= 5 (or the `abi-1-5` feature forces them); older
    // bundles build with the stubs, which return KYTY_SHADER_ERROR_UNSUPPORTED. The same for ABI
    // 1.6 (the shader store writer: minor >= 6 or the `abi-1-6` feature).
    let mut abi_1_5 = env::var_os("CARGO_FEATURE_ABI_1_5").is_some();
    let mut abi_1_6 = env::var_os("CARGO_FEATURE_ABI_1_6").is_some();

    let lib_dir = env::var_os("KYTY_SHADER_LIB_DIR").map(PathBuf::from);
    let archive_name = if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        "kyty_shader_bundle.lib"
    } else {
        "libkyty_shader_bundle.a"
    };
    let archive = lib_dir.as_ref().map(|d| d.join(archive_name));
    let have_lib = archive.as_ref().is_some_and(|a| a.is_file());

    if let Some(inc) = env::var_os("KYTY_SHADER_INCLUDE_DIR").map(PathBuf::from) {
        let header = inc.join("kyty_shader.h");
        println!("cargo:rerun-if-changed={}", header.display());
        match std::fs::read_to_string(&header) {
            Ok(text) => {
                let major = text
                    .lines()
                    .find_map(|l| l.trim().strip_prefix("#define KYTY_SHADER_ABI_MAJOR"))
                    .and_then(|v| v.trim().parse::<u32>().ok());
                let minor = text
                    .lines()
                    .find_map(|l| l.trim().strip_prefix("#define KYTY_SHADER_ABI_MINOR"))
                    .and_then(|v| v.trim().parse::<u32>().ok());
                if major == Some(BINDINGS_ABI_MAJOR) && minor.is_some_and(|m| m >= 5) {
                    abi_1_5 = true;
                }
                if major == Some(BINDINGS_ABI_MAJOR) && minor.is_some_and(|m| m >= 6) {
                    abi_1_6 = true;
                }
                match major {
                    Some(m) if m == BINDINGS_ABI_MAJOR => {}
                    Some(m) => panic!(
                        "kyty_shader.h ABI major {m} != {BINDINGS_ABI_MAJOR} of these bindings; update psvi-shader-sys"
                    ),
                    None => {
                        println!("cargo:warning=kyty_shader.h: KYTY_SHADER_ABI_MAJOR not found")
                    }
                }
            }
            Err(e) => println!("cargo:warning=cannot read {}: {e}", header.display()),
        }
    }

    if have_lib && abi_1_5 {
        println!("cargo:rustc-cfg=kyty_abi_1_5");
    }
    if have_lib && abi_1_6 {
        println!("cargo:rustc-cfg=kyty_abi_1_6");
    }

    if have_lib {
        let dir = lib_dir.unwrap();
        println!("cargo:rerun-if-changed={}", archive.unwrap().display());
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-lib=static=kyty_shader_bundle");
        let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
        if target_os == "linux" {
            println!("cargo:rustc-link-lib=dylib=stdc++");
            println!("cargo:rustc-link-lib=dylib=m");
            println!("cargo:rustc-link-lib=dylib=dl");
            println!("cargo:rustc-link-lib=dylib=pthread");
        } else if target_os == "macos" {
            println!("cargo:rustc-link-lib=dylib=c++");
        }
        println!("cargo:lib_dir={}", dir.display());
    } else {
        if lib_dir.is_some() {
            println!(
                "cargo:warning=KYTY_SHADER_LIB_DIR is set but {archive_name} is not there: building the stub"
            );
        }
        println!("cargo:rustc-cfg=kyty_shader_stub");
    }
}
