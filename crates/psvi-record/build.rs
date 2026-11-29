//! Compiles PSVI's own compute shaders in `shaders/` (the indirect guard) to SPIR-V with `glslc`
//! (override with `GLSLC`). Without `glslc` an empty file is written; the guard then reports
//! itself unavailable and guarded indirect ops are refused.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    let src = PathBuf::from("shaders");
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=GLSLC");
    let glslc = std::env::var("GLSLC").unwrap_or_else(|_| "glslc".to_string());
    let shaders: &[&str] = &["indirect_guard"];
    for n in shaders {
        let p = src.join(format!("{n}.comp"));
        let dst = out.join(format!("{n}.spv"));
        let ok = Command::new(&glslc)
            .args(["--target-env=vulkan1.3", "-O"])
            .arg(&p)
            .arg("-o")
            .arg(&dst)
            .status()
            .is_ok_and(|s| s.success());
        if !ok {
            println!(
                "cargo:warning=glslc failed or missing for {n}; the indirect guard is unavailable"
            );
            let _ = std::fs::write(&dst, []);
        }
    }
}
