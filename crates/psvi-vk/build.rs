//! Compiles the test shaders in `tests/shaders` to SPIR-V with `glslc` when it is installed.
//! Without `glslc` empty files are written and the GPU tests that need them skip.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    let src = PathBuf::from("tests/shaders");
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    println!("cargo:rerun-if-changed=tests/shaders");
    println!("cargo:rerun-if-env-changed=GLSLC");
    let glslc = std::env::var("GLSLC").unwrap_or_else(|_| "glslc".to_string());
    let Ok(entries) = std::fs::read_dir(&src) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        let dst = out.join(format!("{name}.spv"));
        let ok = Command::new(&glslc)
            .args(["--target-env=vulkan1.3", "-O"])
            .arg(&p)
            .arg("-o")
            .arg(&dst)
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !ok {
            println!(
                "cargo:warning=glslc failed or missing for {name}; GPU tests needing it will skip"
            );
            let _ = std::fs::write(&dst, []);
        }
    }
}
