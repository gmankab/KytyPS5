//! The psvi-cache adapter: the cache's `changed(range, frame)` with frame = our epoch.
#![cfg(all(feature = "cache", target_os = "linux"))]

use psvi_cache::coherence::Coherence as CacheTrait;
use psvi_coherence::cache_adapter::CacheCoherence;
use psvi_coherence::registry::{BMechanism, Class, Config, FrameDriver};
use psvi_coherence::workload::{Backing, Mapping};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

#[test]
fn adapter_follows_epochs() {
    let m = Mapping::new(4 << 20, Backing::Memfd).unwrap();
    let mut d = FrameDriver::new(Config {
        window: m.base..m.base + m.len,
        b_mechanism: BMechanism::UffdAsync,
        coalesce_gap: 256 << 10,
    })
    .unwrap();
    let c: Arc<dyn CacheTrait> = Arc::new(CacheCoherence(d.coherence()));
    let buf = m.base + (1 << 20)..m.base + (1 << 20) + 65536;
    unsafe { d.declare(buf.clone(), Class::B).unwrap() };
    let frame = d.begin_frame().unwrap().epoch; // the cache uploads in `frame`
    assert!(!c.changed(buf.clone(), frame));
    unsafe { (*((buf.start + 4096) as *const AtomicU64)).store(5, Ordering::Relaxed) };
    let next = d.begin_frame().unwrap().epoch;
    assert!(c.changed(buf.clone(), frame), "rebuild in the next frame");
    assert!(!c.changed(buf.clone(), next));
    // Class A (chunk pool): always re-upload.
    let pool = m.base..m.base + 65536;
    unsafe { d.declare(pool.clone(), Class::A).unwrap() };
    assert!(c.changed(pool, next));
}
