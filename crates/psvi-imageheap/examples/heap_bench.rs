//! CPU costs of the heap on the title's real descriptor table (no GPU): mirror build, per-draw
//! consumer costs (frozen lookup, serial acquire hit), cost per changed slot (apply + view
//! update + packet), packet freeze.
//!
//! Env: PSVI_CAPTURE. Needs the translator library (classification).

use std::hint::black_box;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Instant;

use psvi_imageheap::mirror::{FakeSlots, Mirror, TableSource, TranslatorClassifier};
use psvi_imageheap::source::{FrozenSource, Publisher, SerialSource};
use psvi_shader::{HEAP_ROOT_VALID, ImageHeapRequest, ImageHeapSource};

struct Table {
    base: u64,
    words: Mutex<Vec<u32>>,
}
impl TableSource for Table {
    fn mapped(&self, a: u64, n: u64) -> bool {
        a >= self.base && a + n <= self.base + self.words.lock().unwrap().len() as u64 * 4
    }
    fn read(&self, a: u64, out: &mut [u32]) -> bool {
        if !self.mapped(a, out.len() as u64 * 4) {
            return false;
        }
        let o = ((a - self.base) / 4) as usize;
        out.copy_from_slice(&self.words.lock().unwrap()[o..o + out.len()]);
        true
    }
}

fn main() {
    let Some(cdir) = std::env::var_os("PSVI_CAPTURE").map(PathBuf::from) else {
        eprintln!("SKIP: PSVI_CAPTURE unset");
        return;
    };
    if !psvi_shader::available() {
        eprintln!("SKIP: translator library not linked");
        return;
    }
    let _ = psvi_shader::init(false, true);
    let cap = psvi_capture::Capture::open(&cdir).expect("capture");
    let f = cap.frames()[0];
    let mem = cap.memory_at(f.end_call.saturating_sub(1));
    let rd = |a: u64, n: usize| {
        let mut b = vec![0u8; n];
        mem.read(a, &mut b).expect("read");
        b
    };
    let g = psvi_title::TEXTURE_DESCRIPTOR_POOL;
    let u64at = |va: u64| u64::from_le_bytes(rd(psvi_title::guest(va), 8).try_into().unwrap());
    let u32at = |va: u64| u32::from_le_bytes(rd(psvi_title::guest(va), 4).try_into().unwrap());
    let (base, count, elem) = (
        u64at(g.base_u64),
        u64::from(u32at(g.count_u32)),
        u64::from(u32at(g.element_u32)),
    );
    let bytes = rd(base, (count * elem) as usize);
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let table = Table {
        base,
        words: Mutex::new(words),
    };
    let req = |root: u32| ImageHeapRequest {
        base,
        size: count * elem,
        step: elem,
        first: 0,
        count,
        root_image: 0,
        root_key: HEAP_ROOT_VALID | root,
    };
    let roots = [3u32, 1, 0x205, 0x203, 5];

    // Build.
    let t = Instant::now();
    let mut m = Mirror::new(
        Box::new(TranslatorClassifier),
        Box::new(FakeSlots::default()),
        1 << 18,
    );
    m.begin_batch(1);
    for r in roots {
        m.acquire(&req(r), &table).expect("acquire");
    }
    let build = t.elapsed();
    let t = Instant::now();
    let p = m.finish_batch();
    let freeze = t.elapsed();
    println!(
        "build: {:.1} ms for {} views over {} entries ({} elements); first packet {:.1} ms, {} KiB of slot words",
        build.as_secs_f64() * 1e3,
        m.view_count(),
        count,
        p.new_elements.len(),
        freeze.as_secs_f64() * 1e3,
        p.upload_bytes() >> 10
    );

    // Serial acquire hit (no change since the last acquisition): the post-pass replay per draw.
    let heap = Mutex::new(m);
    let n = 200_000;
    let rq = req(3);
    let t = Instant::now();
    for _ in 0..n {
        let src = SerialSource::new(&heap, &table);
        black_box(src.acquire(black_box(&rq)).map(|v| v.slot_count));
    }
    println!(
        "serial acquire (hit, no change): {:.0} ns",
        t.elapsed().as_nanos() as f64 / n as f64
    );

    // Frozen lookup: what a parallel walk pays per acquisition.
    let mut publ = Publisher::default();
    {
        let mut m = heap.lock().unwrap();
        let acq: Vec<_> = roots
            .iter()
            .map(|&r| psvi_imageheap::Acquired {
                request: req(r),
                answer: m.acquire(&req(r), &table),
            })
            .collect();
        publ.note(&acq);
    }
    let frozen = publ.publish(|_| true);
    let n = 2_000_000;
    let t = Instant::now();
    let mut src = FrozenSource::new(&frozen);
    let mut sink = Vec::new();
    for i in 0..n {
        black_box(src.acquire(black_box(&rq)).map(|v| v.slot_count));
        if i % 8 == 7 {
            sink.clear();
            src.drain(&mut sink);
        }
    }
    println!(
        "frozen lookup (lock-free): {:.1} ns",
        t.elapsed().as_nanos() as f64 / n as f64
    );

    // Per changed slot: edit one T# (as the streamer does: level fields), apply, take it in all
    // views at their next acquisition, freeze the packet.
    let live: Vec<u64> = {
        let m = heap.lock().unwrap();
        let (slots, _) = m.view_slots(&req(3)).unwrap();
        (0..count)
            .filter(|s| slots[(s * elem / 4) as usize] != 0)
            .collect()
    };
    let mut x = 0x9e37_79b9u64;
    let iters = 2000u64;
    let (mut apply_ns, mut acquire_ns, mut freeze_ns, mut up) = (0u128, 0u128, 0u128, 0u64);
    for b in 0..iters {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let slot = live[(x % live.len() as u64) as usize];
        let a = base + slot * elem;
        {
            let mut w = table.words.lock().unwrap();
            let o = (slot * elem / 4) as usize;
            // BASE_LEVEL 0 <-> 1 (dword 3 bits 12-15): a new descriptor of the same texture.
            w[o + 3] ^= 1 << 12;
        }
        let mut m = heap.lock().unwrap();
        m.begin_batch(b + 2);
        let t = Instant::now();
        m.apply_written(a..a + elem, &table);
        apply_ns += t.elapsed().as_nanos();
        let t = Instant::now();
        m.begin_draw();
        for r in roots {
            black_box(m.acquire(&req(r), &table));
        }
        acquire_ns += t.elapsed().as_nanos();
        let t = Instant::now();
        let p = m.finish_batch();
        freeze_ns += t.elapsed().as_nanos();
        up += p.upload_bytes();
        m.gpu_completed(b + 1);
    }
    println!(
        "per changed slot: apply {:.2} us, take in {} views {:.2} us, packet {:.2} us ({} bytes uploaded per change)",
        apply_ns as f64 / 1e3 / iters as f64,
        roots.len(),
        acquire_ns as f64 / 1e3 / iters as f64,
        freeze_ns as f64 / 1e3 / iters as f64,
        up / iters
    );
    let m = heap.lock().unwrap();
    println!("counters: {:?}", m.counters);
}
