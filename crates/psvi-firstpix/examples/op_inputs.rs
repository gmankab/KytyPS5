//! Diagnostic: the reference's inputs of oracle ops and guest ranges from the capture's memory.
//!
//! `op_inputs <capture> <out dir> <call | snap> [op ordinal]... [--ranges FILE]`
//!
//! Per op and present stage slot: `<out>/op<N>.s<slot>.txt` with the oracle record (packet,
//! params, module id) and the snapshot's sections (CORE: buffer V#s, image T#s, samplers, the
//! flattened SRT; USER_DATA words), and the raw SPECIALIZATION / INDIRECT_TABLES / MISC payloads
//! as `.spec.bin` / `.tables.bin` / `.misc.bin`.
//!
//! `--ranges FILE`: lines `<addr hex> <len hex>`; each range of the capture's memory as of the
//! call (`snap`: the start snapshot) goes to `<out>/mem/<addr hex>.bin`. Unreadable pages are
//! written as zeros and counted on stderr (page granular, 4 KiB).
use std::fmt::Write as _;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("op_inputs <capture> <out dir> <call | snap> [op ordinal]... [--ranges FILE]");
        std::process::exit(2);
    }
    let cap_dir = std::path::Path::new(&a[1]);
    let out = std::path::PathBuf::from(&a[2]);
    std::fs::create_dir_all(out.join("mem")).expect("out dir");
    let mut ops: Vec<u64> = Vec::new();
    let mut ranges: Option<String> = None;
    let mut i = 4;
    while i < a.len() {
        if a[i] == "--calls" {
            // Every call that is not a memory record (submissions, rewind releases, frame marks),
            // with the number of memory records before it.
            let cap = psvi_capture::Capture::open(cap_dir).expect("capture");
            let mut mem = 0u32;
            for c in cap.calls() {
                let c = c.expect("call");
                match c.call() {
                    psvi_capture::Call::Memory { .. } => mem += 1,
                    psvi_capture::Call::Shader(_) => {}
                    other => {
                        println!("call {} (+{mem} memory records): {other:x?}", c.index);
                        mem = 0;
                    }
                }
            }
            i += 1;
        } else if a[i] == "--ranges" {
            ranges = a.get(i + 1).cloned();
            i += 2;
        } else {
            ops.push(a[i].parse().expect("op ordinal"));
            i += 1;
        }
    }
    if !ops.is_empty() {
        let oracle = psvi_oracle::OracleDump::open(cap_dir.join("oracle")).expect("oracle");
        let bytes = oracle.snapshot_bytes().expect("snapshots");
        for &o in &ops {
            let r = &oracle.ops[o as usize];
            println!(
                "op {o}: kind {} opcode {:#x} status {} flags {:#x} packet {:#x} params {:x?} indirect args {:#x}",
                r.kind, r.opcode, r.status, r.flags, r.packet_addr, r.params, r.indirect_args_addr
            );
        }
        psvi_oracle::for_each_snapshot(&bytes, |s| {
            if !ops.contains(&s.op) {
                return;
            }
            let name = format!("op{}.s{}", s.op, s.slot);
            let mut t = String::new();
            let r = &oracle.ops[s.op as usize];
            writeln!(t, "op {} slot {} stage {} module {:016x} code {:#x}", s.op, s.slot, s.stage_type, s.module_id, s.code_addr).unwrap();
            writeln!(t, "packet {:#x} params {:x?}", r.packet_addr, r.params).unwrap();
            let words = |w: &[u32]| w.iter().map(|x| format!("{x:08x}")).collect::<Vec<_>>().join(" ");
            writeln!(t, "ud {}", words(&s.user_data_words())).unwrap();
            match s.decode_core() {
                Ok(c) => {
                    for (k, b) in c.buffers.iter().enumerate() {
                        writeln!(t, "buf {k} {} {}", b.dword_count, words(&b.words)).unwrap();
                    }
                    for (k, b) in c.images.iter().enumerate() {
                        writeln!(t, "img {k} {} {}", b.dword_count, words(&b.words)).unwrap();
                    }
                    for (k, b) in c.samplers.iter().enumerate() {
                        writeln!(t, "smp {k} {} {}", b.dword_count, words(&b.words)).unwrap();
                    }
                    writeln!(t, "flat {}", words(&c.flat)).unwrap();
                }
                Err(e) => writeln!(t, "core: {e}").unwrap(),
            }
            std::fs::write(out.join(format!("{name}.txt")), t).unwrap();
            std::fs::write(out.join(format!("{name}.spec.bin")), s.specialization).unwrap();
            std::fs::write(out.join(format!("{name}.tables.bin")), s.indirect_tables).unwrap();
            std::fs::write(out.join(format!("{name}.misc.bin")), s.misc).unwrap();
            println!(
                "op {} slot {}: module {:016x}, core {} bytes, user data {} bytes, tables {} bytes, misc {} bytes -> {name}.txt",
                s.op,
                s.slot,
                s.module_id,
                s.core.len(),
                s.user_data.len(),
                s.indirect_tables.len(),
                s.misc.len()
            );
        })
        .expect("snapshots.bin");
    }
    if let Some(file) = ranges {
        let cap = psvi_capture::Capture::open(cap_dir).expect("capture");
        println!("capture: {} calls", cap.num_calls());
        let mem = if a[3] == "snap" {
            cap.snapshot_memory()
        } else {
            cap.memory_at(a[3].parse().expect("call"))
        };
        let text = std::fs::read_to_string(&file).expect("ranges file");
        let (mut total, mut bad) = (0u64, 0u64);
        for line in text.lines() {
            let mut p = line.split_whitespace();
            let (Some(x), Some(n)) = (p.next(), p.next()) else {
                continue;
            };
            let addr = u64::from_str_radix(x.trim_start_matches("0x"), 16).expect("addr");
            let len = usize::from_str_radix(n.trim_start_matches("0x"), 16).expect("len");
            let mut b = vec![0u8; len];
            if mem.read(addr, &mut b).is_err() {
                // Page by page: unreadable pages stay zero.
                let mut off = 0usize;
                while off < len {
                    let n = (0x1000 - ((addr as usize + off) & 0xfff)).min(len - off);
                    if mem.read(addr + off as u64, &mut b[off..off + n]).is_err() {
                        b[off..off + n].fill(0);
                        bad += 1;
                        eprintln!("unreadable page at {:#x}", (addr + off as u64) & !0xfff);
                    }
                    off += n;
                }
            }
            total += len as u64;
            std::fs::write(out.join("mem").join(format!("{addr:x}.bin")), &b).unwrap();
        }
        println!("memory: {total} bytes written, {bad} unreadable pages (zeros)");
    }
}
