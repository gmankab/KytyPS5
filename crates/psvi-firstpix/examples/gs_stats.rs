//! Diagnostic: per-level float statistics of a gpu-state image (`gs_stats <trace> <address hex>`).
use psvi_trace::gold::{Aspect, DataStatus, ImageQuery};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t = psvi_trace::Trace::open(std::path::Path::new(&a[1])).expect("trace");
    let addr = u64::from_str_radix(a[2].trim_start_matches("0x"), 16).expect("addr");
    let gold = t.gold();
    for m in gold.lookup(addr, &ImageQuery::default()) {
        let img = &gold.gpu_images()[m.index];
        println!("image {}x{} levels {} fmt {}", img.backing.width, img.backing.height, img.backing.levels, img.backing.format);
        for asp in [Aspect::Color, Aspect::Depth] {
            for l in 0..img.backing.levels.max(1) {
                let Some(s) = img.subresource(asp, l, 0) else { continue };
                if s.status != DataStatus::Ok { println!("  level {l} status not ok"); continue; }
                let Some(b) = t.gpu_state_bytes(&s.data) else { continue };
                let f: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                let (mut mn, mut mx, mut sum, mut nz) = (f32::MAX, f32::MIN, 0f64, 0usize);
                for &x in &f { mn = mn.min(x); mx = mx.max(x); sum += f64::from(x); if x != 0.0 { nz += 1; } }
                println!("  {asp:?} level {l} {}x{}: min {mn} max {mx} mean {:.5} nonzero {nz}/{}", s.layout.width, s.layout.height, sum / f.len() as f64, f.len());
            }
        }
    }
}
