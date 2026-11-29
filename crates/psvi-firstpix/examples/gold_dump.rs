//! Diagnostic: the reference's bytes of a guest range after one pass, from the pass's
//! golden/buffers record (`gold_dump <trace> <pass> <addr hex> <len hex> <out file>`); without
//! the last three arguments: the pass's recorded ranges and their writers.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 3 && a.len() != 6 {
        eprintln!("gold_dump <trace> <pass> [<addr hex> <len hex> <out file>]");
        std::process::exit(2);
    }
    let t = psvi_trace::Trace::open(std::path::Path::new(&a[1])).expect("trace");
    let pass: u32 = a[2].parse().expect("pass");
    let hex = |s: &str| u64::from_str_radix(s.trim_start_matches("0x"), 16).expect("hex");
    let Some(pb) = t.gold().pass_buffers().iter().find(|p| p.pass == pass) else {
        eprintln!("pass {pass}: no golden buffers record");
        std::process::exit(1);
    };
    if a.len() == 3 {
        for r in &pb.ranges {
            println!("{:#x}+{:#x} status {:?} writers {:?}", r.address, r.size, r.status, r.writer_ops);
        }
        return;
    }
    let (addr, len) = (hex(&a[3]), hex(&a[4]));
    let Some(r) = pb.ranges.iter().find(|r| r.address <= addr && addr + len <= r.address + r.size) else {
        eprintln!("pass {pass}: no recorded range holds {addr:#x}+{len:#x}");
        std::process::exit(1);
    };
    let d = t.golden_bytes(&r.data).expect("golden bytes");
    let o = (addr - r.address) as usize;
    std::fs::write(&a[5], &d[o..o + len as usize]).expect("write");
    println!("range {:#x}+{:#x} status {:?}, {} writers", r.address, r.size, r.status, r.writer_ops.len());
}
