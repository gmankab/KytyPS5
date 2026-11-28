// SPDX-License-Identifier: GPL-2.0-only
//! `psvi-firstpix --trace <dir> --oracle <dir> --pass N [--capture <dir>] [--out <dir>]
//! [--device real|lavapipe] [--list]`
#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
    let Some(oracle_dir) = arg("--oracle").map(PathBuf::from) else {
        eprintln!("--oracle required");
        return ExitCode::from(2);
    };
    let cap_dir = arg("--capture").map(PathBuf::from).or_else(|| oracle_dir.parent().map(PathBuf::from)).unwrap();
    let store = std::env::var_os("PSVI_SHADER_STORE").map(PathBuf::from).expect("PSVI_SHADER_STORE");
    let pass_first: u64 = arg("--first").and_then(|v| v.parse().ok()).unwrap();
    let pass_last: u64 = arg("--last").and_then(|v| v.parse().ok()).unwrap();
    psvi_shader::init(false, true).expect("translator");
    let cap = psvi_capture::Capture::open(&cap_dir).expect("capture");
    let oracle = psvi_oracle::OracleDump::open(&oracle_dir).expect("oracle");
    let programs = psvi_resolve::programs::Programs::open(&store).expect("programs");
    let t = std::time::Instant::now();
    let d = psvi_firstpix::drive::drive(&cap, &oracle.ops, pass_first..pass_last + 1, &programs, args.iter().any(|a| a == "--prefix")).expect("drive");
    println!("drive {:.1} s, scan ops {}, resolved before {}", t.elapsed().as_secs_f64(), d.scan_ops, d.resolved_before);
    for n in &d.notes { println!("note: {n}"); }
    for o in &d.ops {
        let or = &oracle.ops[o.ordinal as usize];
        println!("op {} scan {} derive {:?} errs {:?}", o.ordinal, o.scan_index, o.derive_error, o.stage_errors);
        if let Some(r) = &o.resolved {
            for s in &r.stages {
                let os = &or.slots[s.slot as usize];
                println!("  slot {} module {:x?} oracle {:x} key {:x}/{:x} ud {} srt {} b/i/s {}/{}/{} pt {:?} push {:?}", s.slot, s.module_id, os.module_id, s.program_key_hash, os.program_key_hash, s.user_data.len(), s.flat_srt.len(), s.buffers.len(), s.images.len(), s.samplers.len(), s.page_table, s.push_window);
            }
            println!("  accesses {} uploads {} unresolved {:?}", r.accesses.len(), r.uploads.len(), r.unresolved);
        }
    }
    ExitCode::SUCCESS
}
