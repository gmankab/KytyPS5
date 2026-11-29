//! Diagnostic: how a guest range changes over the capture's calls (`mem_track <capture> <addr> <len> [step]`).
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let cap = psvi_capture::Capture::open(std::path::Path::new(&a[1])).expect("capture");
    let addr = u64::from_str_radix(a[2].trim_start_matches("0x"), 16).expect("addr");
    let len = usize::from_str_radix(a[3].trim_start_matches("0x"), 16).expect("len");
    let step: u32 = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(25);
    for f in cap.frames() { println!("frame {:?}", f); }
    let n = cap.header().calls as u32;
    let mut prev: Option<Vec<u8>> = None;
    let mut c = 0;
    while c < n {
        let mut b = vec![0u8; len];
        let ok = cap.memory_at(c).read(addr, &mut b).is_ok();
        if prev.as_ref() != Some(&b) {
            let w: Vec<String> = b.chunks_exact(4).take(12).map(|x| format!("{:08x}", u32::from_le_bytes([x[0], x[1], x[2], x[3]]))).collect();
            println!("call {c}: ok {ok} nonzero bytes {} {}", b.iter().filter(|x| **x != 0).count(), w.join(" "));
            prev = Some(b);
        }
        c += step;
    }
}
