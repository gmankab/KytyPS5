//! Restores the GPU-readable segments of the game image (registered shader code and the register
//! tables next to it) that a Windows recording stored as zero pages, from another recording of
//! the same game build, into `<capture>/snapshot-restore.bin` (psvi_capture::RESTORE_FILE).
//!
//! Why: on Windows the recorder of the original emulator reads guest memory only through the
//! backing file of direct/flexible memory (frameCapture.cpp `ReadGuest`); the game image (kind
//! Code), stacks and runtime ranges have no backing file there and are recorded as zeros. The GPU
//! reads the image's GPU-readable segments (protection bit 0x10): shader code and the tables
//! SET_SH_REG_INDIRECT loads.
//!
//! Restored: whole pages of Code ranges with GPU read protection that read as all zero in the
//! capture, when the source holds a range with the same start, size and protection and the page
//! has data there. Afterwards every executed oracle stage's code hash is checked against the
//! capture's reference; the file is removed again if any differs.
//!
//! usage: restore_gpu_image <capture dir> <source capture dir>
//! (the oracle is <capture dir>/oracle). Refuses when the restore file exists already.
use psvi_capture::format::RangeType;
use psvi_guestmap::GuestMap;
use psvi_resolve::derive::compute_code_hash;
use psvi_resolve::oracle::{Oracle, STATUS_EXECUTED};
use psvi_resolve::resolve::MapReader;
use psvi_resolve::run::Registry;
use std::io::Write;
use std::path::Path;

const PAGE: u64 = 4096;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let [_, dst_dir, src_dir] = args.as_slice() else {
        eprintln!("usage: restore_gpu_image <capture dir> <source capture dir>");
        std::process::exit(2);
    };
    let out_path = Path::new(dst_dir).join(psvi_capture::RESTORE_FILE);
    if out_path.exists() {
        eprintln!("{} exists already: remove it first to rebuild it", out_path.display());
        std::process::exit(2);
    }
    let cap = psvi_capture::Capture::open(Path::new(dst_dir)).unwrap();
    let src = psvi_capture::Capture::open(Path::new(src_dir)).unwrap();
    let (mem, src_mem) = (cap.snapshot_memory(), src.snapshot_memory());
    let mut runs: Vec<(u64, Vec<u8>)> = Vec::new();
    let (mut zero_pages, mut no_source, mut source_zero) = (0u64, 0u64, 0u64);
    let (mut b, mut sb) = ([0u8; PAGE as usize], [0u8; PAGE as usize]);
    for r in cap
        .ranges()
        .iter()
        .filter(|r| r.kind == RangeType::Code && r.protection & 0x10 != 0)
    {
        let same = src
            .range_of(r.start)
            .is_some_and(|s| s.start == r.start && s.size == r.size && s.protection == r.protection);
        println!(
            "game image range {:#x}..{:#x} protection {:#x}: {}",
            r.start,
            r.end(),
            r.protection,
            if same { "the source has the same range" } else { "NOT in the source alike, skipped" }
        );
        let mut p = r.start;
        while p < r.end() {
            let zero = mem.read(p, &mut b).is_err() || b.iter().all(|&x| x == 0);
            if zero {
                zero_pages += 1;
                if !same || src_mem.read(p, &mut sb).is_err() {
                    no_source += 1;
                } else if sb.iter().all(|&x| x == 0) {
                    source_zero += 1;
                } else {
                    match runs.last_mut() {
                        Some((a, v)) if *a + v.len() as u64 == p => v.extend_from_slice(&sb),
                        _ => runs.push((p, sb.to_vec())),
                    }
                }
            }
            p += PAGE;
        }
    }
    let bytes: usize = runs.iter().map(|r| r.1.len()).sum();
    println!(
        "zero pages {zero_pages}: restored {} in {} runs, zero in the source too {source_zero}, no source {no_source}",
        bytes as u64 / PAGE,
        runs.len()
    );
    let mut f = std::fs::File::create(&out_path).unwrap();
    f.write_all(psvi_capture::RESTORE_MAGIC).unwrap();
    for (a, v) in &runs {
        f.write_all(&a.to_le_bytes()).unwrap();
        f.write_all(&(v.len() as u32).to_le_bytes()).unwrap();
        f.write_all(v).unwrap();
    }
    drop(f);
    drop(cap);
    // Check: the restored capture's code at every executed stage hashes as the reference's did.
    let cap = psvi_capture::Capture::open(Path::new(dst_dir)).unwrap();
    let oracle = Oracle::open(&Path::new(dst_dir).join("oracle")).unwrap();
    let reg = Registry::from_capture(&cap);
    let map = GuestMap::new(&cap, 0).unwrap();
    let m = MapReader(&map);
    let (mut same, mut differ, mut unknown) = (0u64, 0u64, 0u64);
    for op in oracle.ops.iter().filter(|o| o.status == STATUS_EXECUTED && o.flags & 8 != 0) {
        for s in op.slots.iter().filter(|s| s.present()) {
            match reg.maps.get(&s.code_addr).map(|sm| compute_code_hash(sm, &m)) {
                Some(Some(h)) if h == s.code_hash => same += 1,
                Some(_) => differ += 1,
                None => unknown += 1,
            }
        }
    }
    println!("check: executed stages with the reference's code hash {same}, other code {differ}, not registered {unknown}");
    drop(map);
    drop(cap);
    if differ != 0 {
        std::fs::remove_file(&out_path).unwrap();
        println!("restore removed again: some code differs from what the reference ran");
        std::process::exit(1);
    }
    println!("restore written: {}", out_path.display());
}
