//! `shc-rq-reference --recipes <file> --programs <file>`
//!
//! Ground truth for ray query step 4 (task shc-rt-ray-query-step4): translates every recipe of the
//! listed programs (first column: program hash, hex) with the reference library and ray queries on
//! (`HostProfile::ray_query`), and prints per module whether the reference lowered a BVH walk to a
//! ray query (`OpRayQueryInitializeKHR` in its SPIR-V) and the flattened-SRT slot pairs of its
//! TLASes (`Module::ray_query_tlases`, the reference's `program.info.ray_query_tlases`). One line per
//! module names shader hashes: keep the output outside git. Needs the reference library. CPU only.

use std::collections::HashSet;
use std::path::Path;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arg = |n: &str| a.iter().position(|x| x == n).and_then(|i| a.get(i + 1)).cloned();
    let (Some(recipes), Some(programs)) = (arg("--recipes"), arg("--programs")) else {
        eprintln!("usage: shc-rq-reference --recipes <file> --programs <file>");
        std::process::exit(2);
    };
    let want: HashSet<u64> = std::fs::read_to_string(&programs)
        .expect("programs")
        .lines()
        .filter_map(|l| l.split_whitespace().next())
        .filter_map(|t| u64::from_str_radix(t.trim_start_matches("0x"), 16).ok())
        .collect();
    let rec = psvi_shader::Recipes::open(Path::new(&recipes)).expect("recipes");
    let info = rec.info().expect("recipes info");
    let mut profile = psvi_shader::default_profile();
    profile.ray_query = 1;
    let (mut modules, mut lowered, mut failed) = (0u32, 0u32, 0u32);
    for i in 0..info.variant_count {
        let Ok(r) = rec.get(i) else { continue };
        if !want.contains(&r.key.hash) {
            continue;
        }
        modules += 1;
        let module = r.translate(profile).and_then(|p| p.emit(r.specialization, r.window, profile));
        let m = match module {
            Ok(m) => m,
            Err(e) => {
                failed += 1;
                println!("{:016x} stage {} translate failed: {e}", r.key.hash, r.key.stage);
                continue;
            }
        };
        let w = m.spirv();
        let mut k = 5usize;
        let mut rq = false;
        while k < w.len() {
            let n = (w[k] >> 16) as usize;
            rq |= w[k] & 0xffff == 4473;
            k += n.max(1);
        }
        lowered += u32::from(rq);
        let tlases = m.ray_query_tlases();
        println!(
            "{:016x} stage {} module {:016x} ray query {} tlas slots {:?}",
            r.key.hash,
            r.key.stage,
            m.info().map(|i| i.module_id).unwrap_or(0),
            if rq { "yes" } else { "no" },
            tlases
        );
    }
    eprintln!("modules {modules}, lowered by the reference {lowered}, translate failed {failed}");
}
