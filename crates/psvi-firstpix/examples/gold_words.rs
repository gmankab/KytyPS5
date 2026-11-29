//! Diagnostic: the reference's GPU-written dwords at some addresses after every pass whose
//! golden/buffers record holds them (`gold_words <trace> <addr hex>[,<addr hex>..]`).
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        eprintln!("gold_words <trace> <addr hex>[,<addr hex>..]");
        std::process::exit(2);
    }
    let t = psvi_trace::Trace::open(std::path::Path::new(&a[1])).expect("trace");
    let addrs: Vec<u64> = a[2]
        .split(',')
        .map(|s| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).expect("addr") & !3)
        .collect();
    let mut pbs: Vec<_> = t.gold().pass_buffers().iter().collect();
    pbs.sort_by_key(|p| p.pass);
    for pb in pbs {
        for &ad in &addrs {
            for r in pb.ranges.iter().filter(|r| r.address <= ad && ad + 4 <= r.address + r.size) {
                let w = t
                    .golden_bytes(&r.data)
                    .and_then(|d| d.get((ad - r.address) as usize..(ad - r.address) as usize + 4))
                    .map_or("unavailable".to_string(), |b| {
                        format!("{:08x}", u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    });
                println!(
                    "pass {} (ops {}..={}): {ad:#x} = {w} (range {:#x}+{:#x}, status {:?}, writers {:?})",
                    pb.pass, pb.first_op, pb.last_op, r.address, r.size, r.status, r.writer_ops
                );
            }
        }
    }
}
