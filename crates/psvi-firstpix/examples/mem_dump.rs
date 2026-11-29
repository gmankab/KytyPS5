//! Diagnostic: a guest range from the capture's memory at one call (`mem_dump <capture> <call> <addr> <len> <out file>`).
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 6 {
        eprintln!("mem_dump <capture> <call> <addr hex> <len hex> <out file>");
        std::process::exit(2);
    }
    let cap = psvi_capture::Capture::open(std::path::Path::new(&a[1])).expect("capture");
    let call: u32 = a[2].parse().expect("call");
    let addr = u64::from_str_radix(a[3].trim_start_matches("0x"), 16).expect("addr");
    let len = usize::from_str_radix(a[4].trim_start_matches("0x"), 16).expect("len");
    let mut b = vec![0u8; len];
    cap.memory_at(call).read(addr, &mut b).expect("read");
    std::fs::write(&a[5], &b).expect("write");
}
