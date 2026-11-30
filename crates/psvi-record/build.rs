//! Compiles PSVI's own compute shaders in `shaders/` (the indirect guard) to SPIR-V with `glslc`
//! (override with `GLSLC`), falling back to `glslang` (override with `GLSLANG`) when `glslc` is
//! not installed. Without either, an empty file is written; the guard then reports itself
//! unavailable and guarded indirect ops are refused.

use std::path::{Path, PathBuf};
use std::process::Command;

/// glslc's flags and their glslang equivalents: glslang asks for Vulkan with `-V`, takes the
/// target environment as a separate word, and spells optimization `-Os`.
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

fn run(cmd: &str, args: &[String]) -> bool {
    Command::new(cmd)
        .args(args)
        .status()
        .is_ok_and(|s| s.success())
}

fn main() {
    let src = PathBuf::from("shaders");
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=GLSLC");
    println!("cargo:rerun-if-env-changed=GLSLANG");
    let glslc = std::env::var("GLSLC").unwrap_or_else(|_| "glslc".to_string());
    let glslang = std::env::var("GLSLANG").unwrap_or_else(|_| {
        r"F:\Users\Snake\Downloads\gtavips5\anyps5\tools\glslang\bin\glslang.exe".to_string()
    });
    let shaders: &[&str] = &["indirect_guard"];
    for n in shaders {
        let p = src.join(format!("{n}.comp"));
        let dst = out.join(format!("{n}.spv"));
        let glslc_args = vec![
            "--target-env=vulkan1.3".to_string(),
            "-O".to_string(),
            p.display().to_string(),
            "-o".to_string(),
            dst.display().to_string(),
        ];
        let ok = run(&glslc, &glslc_args) || run(&glslang, &glslang_args(&p, &dst));
        if !ok {
            println!(
                "cargo:warning=glslc and glslang failed for {n}; the indirect guard is unavailable"
            );
            let _ = std::fs::write(&dst, []);
        }
    }
}
