//! Compiles the test shader in `shaders/` with `glslc` (override with `GLSLC`). Without `glslc`
//! an empty file is written and the GPU tests that need it skip.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=GLSLC");
    let glslc = std::env::var("GLSLC").unwrap_or_else(|_| "glslc".to_string());
    {
        let n = "heap_sample";
        let dst = out.join(format!("{n}.spv"));
        let ok = Command::new(&glslc)
            .args(["--target-env=vulkan1.3", "-O"])
            .arg(format!("shaders/{n}.comp"))
            .arg("-o")
            .arg(&dst)
            .status()
            .is_ok_and(|s| s.success());
        if !ok {
            println!("cargo:warning=glslc failed or missing for {n}; GPU tests skip");
            let _ = std::fs::write(&dst, []);
        }
    }
}
