//! Compiles `shaders/` to SPIR-V with `glslc` (override with `GLSLC`), falling back to `glslang`
//! (override with `GLSLANG`, else `glslang` on the PATH) when `glslc` is not installed (same
//! scheme as psvi-record). Without either, empty files are written: the conversion draw then
//! reports `PresentError::ShadersMissing` and its GPU tests skip; the blit path needs no shader.

use std::path::{Path, PathBuf};
use std::process::Command;

fn run(cmd: &str, args: &[String]) -> bool {
    Command::new(cmd).args(args).status().is_ok_and(|s| s.success())
}

fn glslc_args(src: &Path, dst: &Path) -> Vec<String> {
    vec![
        "--target-env=vulkan1.3".into(),
        "-O".into(),
        src.display().to_string(),
        "-o".into(),
        dst.display().to_string(),
    ]
}

/// glslang asks for Vulkan with `-V`, takes the target environment as a separate word and
/// spells optimization `-Os`.
fn glslang_args(src: &Path, dst: &Path) -> Vec<String> {
    vec![
        "-V".into(),
        "--target-env".into(),
        "vulkan1.3".into(),
        "-Os".into(),
        "-o".into(),
        dst.display().to_string(),
        src.display().to_string(),
    ]
}

fn main() {
    let src = PathBuf::from("shaders");
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=GLSLC");
    println!("cargo:rerun-if-env-changed=GLSLANG");
    let glslc = std::env::var("GLSLC").unwrap_or_else(|_| "glslc".to_string());
    let glslang = std::env::var("GLSLANG").unwrap_or_else(|_| "glslang".to_string());
    for name in ["present.vert", "present.frag"] {
        let p = src.join(name);
        let dst = out.join(format!("{name}.spv"));
        let ok = run(&glslc, &glslc_args(&p, &dst)) || run(&glslang, &glslang_args(&p, &dst));
        if !ok {
            println!(
                "cargo:warning=glslc and glslang failed or missing for {name}; the conversion draw is unavailable"
            );
            let _ = std::fs::write(&dst, []);
        }
    }
}
