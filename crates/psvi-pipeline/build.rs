//! Compiles PSVI's own pipeline stages in `shaders/` (the mesh task stage) to SPIR-V with
//! `glslc` (override with `GLSLC`). Without `glslc` an empty file is written; pipelines that need
//! the stage then fail with `Error::Unsupported` and their draws are not rendered.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    let src = PathBuf::from("shaders");
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=GLSLC");
    let glslc = std::env::var("GLSLC").unwrap_or_else(|_| "glslc".to_string());
    for n in ["mesh_task.task"] {
        let dst = out.join(format!("{n}.spv"));
        let ok = Command::new(&glslc)
            .args(["--target-env=vulkan1.3", "-O"])
            .arg(src.join(n))
            .arg("-o")
            .arg(&dst)
            .status()
            .is_ok_and(|s| s.success());
        if !ok {
            println!("cargo:warning=glslc failed or missing for {n}; the mesh task stage is unavailable");
            let _ = std::fs::write(&dst, []);
        }
    }
}
