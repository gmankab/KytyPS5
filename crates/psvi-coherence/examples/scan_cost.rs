//! Where does PAGEMAP_SCAN time go: per ioctl, per VMA, or per page?
//! `cargo run --release --example scan_cost -- [GiB] [pieces]`
#[cfg(target_os = "linux")]
fn main() {
    use psvi_coherence::uffd::UffdTracker;
    use psvi_coherence::util::thread_cpu_ns;
    use psvi_coherence::workload::{Backing, Mapping};
    let a: Vec<String> = std::env::args().collect();
    let gib: f64 = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(1.0);
    let n: u64 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(10_000);
    let len = ((gib * (1u64 << 30) as f64) as u64) & !0x1f_ffff;
    let piece = (len / n) & !0xfff;
    let time = |f: &mut dyn FnMut()| {
        let mut v = Vec::new();
        for _ in 0..7 {
            let c = thread_cpu_ns();
            f();
            v.push(thread_cpu_ns() - c);
        }
        v.sort();
        v[3] as f64 / 1e3
    };
    for vmas in ["one-vma", "n-vmas"] {
        let m = Mapping::new(len, Backing::Anon).unwrap();
        let mut t = UffdTracker::new().unwrap();
        unsafe {
            if vmas == "one-vma" {
                t.register_vma_only(m.base..m.base + len).unwrap();
            } else {
                // Alternate WP-registered pieces and unregistered half-gaps.
                for i in 0..n {
                    let s = m.base + i * piece;
                    t.register_vma_only(s..((s + piece / 2) & !0xfff))
                        .unwrap_or(());
                }
            }
        }
        let _ = t.set_writeprotect(m.base..m.base + len, true);
        let mut out = Vec::new();
        for wp in [false, true] {
            let one = time(&mut || {
                out.clear();
                t.scan_written(m.base..m.base + len, wp, &mut out).unwrap();
            });
            let many = time(&mut || {
                out.clear();
                for i in 0..n {
                    let s = m.base + i * piece;
                    t.scan_written(s..s + piece, wp, &mut out).unwrap();
                }
            });
            println!(
                "{vmas:8} wp_matching={wp:5} span {gib} GiB: 1 ioctl {one:8.0} us | {n} ioctls {many:8.0} us ({:.2} us/ioctl extra)",
                (many - one) / n as f64
            );
        }
    }
}
#[cfg(not(target_os = "linux"))]
fn main() {}
