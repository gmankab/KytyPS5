use std::path::PathBuf;
use std::process::Command;

fn main() {
    let src = PathBuf::from(r"F:\Users\Snake\Downloads\gtavips5\anyps5\kyty\crates\psvi-present\shaders");
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let glslang = r"F:\Users\Snake\Downloads\gtavips5\anyps5\tools\glslang\bin\glslang.exe";
    for name in ["present.vert", "present.frag"] {
        let dst = out.join(format!("{name}.spv"));
        let ok = Command::new(glslang)
            .args(["-V", "--target-env", "vulkan1.3", "-Os"])
            .arg(src.join(name))
            .arg("-o")
            .arg(&dst)
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !ok {
            println!("cargo:warning=glslang failed for {name}; the conversion draw is unavailable");
            let _ = std::fs::write(&dst, []);
        }
    }
}
