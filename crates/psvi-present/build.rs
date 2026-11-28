//! Compiles `shaders/` to SPIR-V with `glslc` when it is installed (same scheme as psvi-vk).
//! Without `glslc` empty files are written: the conversion draw then reports
//! `PresentError::ShadersMissing` and its GPU tests skip; the blit path needs no shader.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    let src = PathBuf::from("shaders");
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=GLSLC");
    let glslc = std::env::var("GLSLC").unwrap_or_else(|_| "glslc".to_string());
    for name in ["present.vert", "present.frag"] {
        let dst = out.join(format!("{name}.spv"));
        let ok = Command::new(&glslc)
            .args(["--target-env=vulkan1.3", "-O"])
            .arg(src.join(name))
            .arg("-o")
            .arg(&dst)
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !ok {
            println!(
                "cargo:warning=glslc failed or missing for {name}; the conversion draw is unavailable"
            );
            let _ = std::fs::write(&dst, []);
        }
    }
}
