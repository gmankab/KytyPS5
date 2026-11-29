//! Diagnostic: the reference's V#s, T#s and flattened SRT words of oracle ops (`oracle_core <oracle dir> <op> [<op>...]`).
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        eprintln!("oracle_core <oracle dir> <op> [<op>...]");
        std::process::exit(2);
    }
    let o = psvi_oracle::OracleDump::open(&a[1]).expect("oracle");
    let ops: Vec<u64> = a[2..].iter().filter_map(|s| s.parse().ok()).collect();
    let b = o.snapshot_bytes().expect("snapshots");
    psvi_oracle::for_each_snapshot(&b, |s| {
        if !ops.contains(&s.op) {
            return;
        }
        let c = s.decode_core().expect("core");
        println!("op {} slot {} module {:016x} user data {:x?}", s.op, s.slot, s.module_id, s.user_data_words());
        for (i, d) in c.buffers.iter().enumerate() {
            let w = d.words;
            let base = u64::from(w[0]) | (u64::from(w[1] & 0xffff) << 32);
            println!("  V#{i}: base {base:#x} stride {} records {:#x} words {:08x?}", (w[1] >> 16) & 0x3fff, w[2], &w[..d.dword_count as usize]);
        }
        println!("  flat SRT {:x?}", c.flat);
    })
    .expect("iterate");
}
