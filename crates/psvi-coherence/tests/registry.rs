//! Registry behaviour: classes, epochs, lazy tracking, descriptor slots, stress.
#![cfg(target_os = "linux")]

use psvi_coherence::registry::{BMechanism, Class, Config, FrameDriver};
use psvi_coherence::workload::{Backing, Mapping};
use psvi_coherence::{PAGE, signal};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

fn write(addr: u64, v: u64) {
    unsafe { (*(addr as *const AtomicU64)).store(v, Ordering::Relaxed) };
}

fn read(addr: u64) -> u64 {
    unsafe { (*(addr as *const AtomicU64)).load(Ordering::Relaxed) }
}

fn driver(m: &Mapping, mech: BMechanism) -> (FrameDriver, Vec<signal::HookId>) {
    let d = FrameDriver::new(Config {
        window: m.base..m.base + m.len,
        b_mechanism: mech,
        coalesce_gap: 256 << 10,
    })
    .unwrap();
    let mut ids = Vec::new();
    let hooks = d.fault_hooks();
    if !hooks.is_empty() {
        let r = signal::install().unwrap();
        for h in hooks {
            ids.push(r.add(h).unwrap());
        }
    }
    (d, ids)
}

fn unhook(ids: Vec<signal::HookId>) {
    if let Ok(r) = signal::install() {
        for i in ids {
            r.remove(i);
        }
    }
}

fn lazy_tracking(mech: BMechanism) {
    let m = Mapping::new(8 << 20, Backing::Anon).unwrap();
    let (mut d, ids) = driver(&m, mech);
    let c = d.coherence();
    let tex = m.base + (2 << 20)..m.base + (6 << 20);
    let e0 = c.epoch();
    // First sighting: unknown -> changed, queued.
    assert!(c.changed(tex.clone(), e0));
    let f1 = d.begin_frame().unwrap();
    assert_eq!(f1.armed_bytes, 4 << 20);
    // Read in frame e0 happened before arming: must be re-read once.
    assert!(c.changed(tex.clone(), e0));
    // Read again in frame f1: clean now.
    assert!(!c.changed(tex.clone(), f1.epoch));
    let f2 = d.begin_frame().unwrap();
    assert!(!c.changed(tex.clone(), f1.epoch));
    // A write is visible at the next boundary, page-precise.
    write(tex.start + 5 * PAGE + 8, 42);
    assert!(!c.changed(tex.clone(), f2.epoch), "not before the boundary");
    let f3 = d.begin_frame().unwrap();
    assert!(f3.stamped_pages >= 1);
    assert!(c.changed(tex.clone(), f2.epoch));
    assert!(c.changed(tex.start + 5 * PAGE..tex.start + 6 * PAGE, f2.epoch));
    assert!(!c.changed(tex.start + 6 * PAGE..tex.end, f2.epoch));
    assert!(!c.changed(tex.clone(), f3.epoch));
    // Large clean ranges are answered per 2 MiB block.
    let q = c.query_counters();
    assert!(q.blocks_skipped > 0, "{q:?}");
    unhook(ids);
}

#[test]
fn lazy_tracking_uffd() {
    lazy_tracking(BMechanism::UffdAsync);
}

#[test]
fn lazy_tracking_mprotect() {
    lazy_tracking(BMechanism::Mprotect);
}

#[test]
fn lazy_tracking_hash() {
    lazy_tracking(BMechanism::Hash);
}

#[test]
fn classes() {
    let m = Mapping::new(4 << 20, Backing::Anon).unwrap();
    let (mut d, ids) = driver(&m, BMechanism::Auto);
    let c = d.coherence();
    let r = |i: u64| m.base + i * (256 << 10)..m.base + (i + 1) * (256 << 10);
    unsafe {
        d.declare(r(0), Class::A).unwrap();
        d.declare(r(1), Class::B).unwrap();
        d.declare(r(2), Class::BHot).unwrap();
        d.declare(r(3), Class::C).unwrap();
        d.declare(r(4), Class::D).unwrap();
    }
    let f = d.begin_frame().unwrap();
    let e = f.epoch;
    assert!(c.changed(r(0), e), "A always changed");
    assert!(!c.changed(r(1), e));
    assert!(!c.changed(r(2), e));
    assert!(!c.changed(r(3), e), "C: CPU never writes");
    assert!(!c.changed(r(4), e), "D: complete stage writes");
    for i in 0..5 {
        write(r(i).start + 64, 7);
    }
    let f = d.begin_frame().unwrap();
    assert!(c.changed(r(1), e), "B write detected");
    assert!(c.changed(r(2), e), "hot write detected by hashing");
    assert!(f.hashed.dirty_pages == 1, "{:?}", f.hashed);
    assert_eq!(c.class_of(r(2).start), Some(Class::BHot));
    // Re-declare B as A through the queue.
    c.declare(r(1), Class::A);
    let f = d.begin_frame().unwrap();
    assert!(c.changed(r(1), f.epoch));
    // Forget drops tracking: unknown again.
    c.forget(r(2));
    d.begin_frame().unwrap();
    assert_eq!(c.class_of(r(2).start), None);
    assert_eq!(d.tracked_bytes().1, 0);
    // Outside the window: conservative.
    assert!(c.changed(0x1000..0x2000, f.epoch));
    unhook(ids);
}

#[test]
fn descriptor_slots() {
    let m = Mapping::new(8 << 20, Backing::Anon).unwrap();
    let (mut d, ids) = driver(&m, BMechanism::Auto);
    const SLOT: u64 = 36;
    let base = m.base + (1 << 20) + 8; // not page-aligned on purpose
    let (ti, view) = unsafe { d.register_table(base, SLOT as u32, 20_000).unwrap() };
    let f0 = d.begin_frame().unwrap();
    assert!(f0.table_changes.is_empty());
    let slot_addr = |s: u64| base + s * SLOT;
    // Slot 5: change one byte-word. Slot 500: rewrite the same bytes. Slot 19_999: change.
    let a5 = slot_addr(5) & !7;
    write(a5 + 8, read(a5 + 8) ^ 0xff00);
    let a500 = slot_addr(500) & !7;
    write(a500, read(a500));
    let alast = (slot_addr(19_999) + 8) & !7;
    write(alast, read(alast).wrapping_add(1));
    let f1 = d.begin_frame().unwrap();
    assert_eq!(f1.table_changes.len(), 1);
    let (i, slots) = &f1.table_changes[0];
    assert_eq!(*i, ti);
    // The word at a5+8 may straddle slot 5/6; the last word straddles 19998/19999.
    let s5 = ((a5 + 8 - base) / SLOT) as u32;
    let slast = ((alast - base) / SLOT) as u32;
    assert_eq!(slots, &vec![s5, slast]);
    assert!(view.slot_changed(s5, f0.epoch));
    assert!(!view.slot_changed(500, f0.epoch));
    assert!(!view.slot_changed(s5, f1.epoch));
    let f2 = d.begin_frame().unwrap();
    assert!(f2.table_changes.is_empty());
    unhook(ids);
}

/// End-to-end property under concurrent writers: a cache that re-reads every page whose
/// `changed(page, read_epoch)` is true holds exactly the memory contents once writers stop.
fn stress(mech: BMechanism) {
    let m = Mapping::new(16 << 20, Backing::Anon).unwrap();
    let (mut d, ids) = driver(&m, mech);
    let c = d.coherence();
    let pages = 1024u64; // 4 MiB tracked through lazy registration
    let start = m.base + (4 << 20);
    let mut cache: Vec<(u64, u64)> = (0..pages).map(|_| (0, 0)).collect();
    let stop = AtomicBool::new(false);
    std::thread::scope(|s| {
        for w in 0..4u64 {
            let stop = &stop;
            s.spawn(move || {
                let mut x = 0x1234_5678u64 ^ (w << 40) | 1;
                let mut v = w << 56;
                while !stop.load(Ordering::Relaxed) {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    v += 1;
                    let p = x % pages;
                    write(start + p * PAGE + (x >> 32) % 512 * 8, v);
                }
            });
        }
        for _frame in 0..60 {
            let e = c.epoch();
            for (p, (sum, ep)) in cache.iter_mut().enumerate() {
                let a = start + p as u64 * PAGE;
                if *ep == 0 || c.changed(a..a + PAGE, *ep) {
                    *sum = (0..512).fold(0u64, |h, i| h.rotate_left(5) ^ read(a + i * 8));
                    *ep = e;
                }
            }
            d.begin_frame().unwrap();
        }
        stop.store(true, Ordering::Relaxed);
    });
    // Writers stopped: one boundary picks up their last writes, then refresh.
    let e_before = c.epoch();
    d.begin_frame().unwrap();
    let mut stale = 0;
    for (p, (sum, ep)) in cache.iter_mut().enumerate() {
        let a = start + p as u64 * PAGE;
        let truth = (0..512).fold(0u64, |h, i| h.rotate_left(5) ^ read(a + i * 8));
        let refreshed = c.changed(a..a + PAGE, *ep);
        if !refreshed && *sum != truth {
            stale += 1;
        }
        let _ = e_before;
    }
    assert_eq!(stale, 0, "{mech:?}: stale cache pages");
    unhook(ids);
}

#[test]
fn stress_uffd() {
    stress(BMechanism::UffdAsync);
}

#[test]
fn stress_mprotect() {
    stress(BMechanism::Mprotect);
}

#[test]
fn stress_hash() {
    stress(BMechanism::Hash);
}

/// Class E: a CPU read of a GPU-owned range blocks on the fetch callback, which fills the bytes
/// through the backing alias; the range then becomes class B.
#[test]
fn gpu_owned_fetch_on_read() {
    // One memfd mapped twice: guest view and fault-free alias.
    let len = 64 << 10;
    let (guest, alias) = unsafe {
        let fd = libc::memfd_create(c"psvi-e".as_ptr(), libc::MFD_CLOEXEC);
        assert!(fd >= 0);
        assert_eq!(libc::ftruncate(fd, len as i64), 0);
        let rw = libc::PROT_READ | libc::PROT_WRITE;
        let g = libc::mmap(std::ptr::null_mut(), len, rw, libc::MAP_SHARED, fd, 0);
        let a = libc::mmap(std::ptr::null_mut(), len, rw, libc::MAP_SHARED, fd, 0);
        libc::close(fd);
        assert!(g != libc::MAP_FAILED && a != libc::MAP_FAILED);
        (g as u64, a as u64)
    };
    let mut d = FrameDriver::new(Config {
        window: guest..guest + len as u64,
        b_mechanism: BMechanism::UffdAsync,
        coalesce_gap: 256 << 10,
    })
    .unwrap();
    let fetch_calls = Arc::new(AtomicU64::new(0));
    let fc = Arc::clone(&fetch_calls);
    d.enable_gpu_owned(
        alias as i64 - guest as i64,
        Box::new(move |r, dst| {
            fc.fetch_add(1, Ordering::Relaxed);
            // "GPU data": word i = 0xE000 + i.
            for i in 0..(r.end - r.start) / 8 {
                unsafe {
                    (*((dst + i * 8) as *const AtomicU64)).store(0xE000 + i, Ordering::Relaxed)
                };
            }
        }),
    );
    let router = signal::install().unwrap();
    let ids: Vec<_> = d
        .fault_hooks()
        .into_iter()
        .map(|h| router.add(h).unwrap())
        .collect();
    let c = d.coherence();
    let r = guest + 4096..guest + 4096 + 16384;
    unsafe { d.declare(r.clone(), Class::E).unwrap() };
    let f0 = d.begin_frame().unwrap();
    assert!(!c.changed(r.clone(), f0.epoch));
    // Several readers at once: exactly one fetch, all see the GPU bytes.
    let t0 = std::time::Instant::now();
    std::thread::scope(|s| {
        for k in 0..4u64 {
            let r = r.clone();
            s.spawn(move || {
                let i = k * 100;
                assert_eq!(read(r.start + i * 8), 0xE000 + i);
            });
        }
    });
    let dt = t0.elapsed();
    assert_eq!(fetch_calls.load(Ordering::Relaxed), 1);
    // Single-fetch latency, measured on a fresh range.
    let r2 = guest + 32768..guest + 32768 + 4096;
    unsafe { d.declare(r2.clone(), Class::E).unwrap() };
    let t1 = std::time::Instant::now();
    assert_eq!(read(r2.start), 0xE000);
    let one = t1.elapsed();
    eprintln!("class E: 4 concurrent readers {dt:?}, one fault+fetch(4 KiB)+mprotect {one:?}");
    let f1 = d.begin_frame().unwrap();
    assert_eq!(f1.fetched.len(), 2);
    assert_eq!(c.class_of(r.start), Some(Class::B));
    // Fetched ranges are stamped: caches re-read them.
    assert!(c.changed(r.clone(), f0.epoch));
    for i in ids {
        router.remove(i);
    }
    drop(d);
    unsafe {
        libc::munmap(guest as *mut _, len);
        libc::munmap(alias as *mut _, len);
    }
}

/// A `VM_PFNMAP` mapping (a dma-buf; here from /dev/udmabuf, like an exported Vulkan allocation)
/// cannot be registered with userfaultfd; `Auto` falls back to protection faults for it.
#[test]
fn pfnmap_falls_back_to_faults() {
    const UDMABUF_CREATE: libc::c_ulong = 0x4018_7542;
    #[repr(C)]
    struct Create {
        memfd: u32,
        flags: u32,
        offset: u64,
        size: u64,
    }
    let len = 1usize << 20;
    let p = unsafe {
        let dev = libc::open(c"/dev/udmabuf".as_ptr(), libc::O_RDWR | libc::O_CLOEXEC);
        if dev < 0 {
            eprintln!("skipped: /dev/udmabuf not accessible");
            return;
        }
        let mfd = libc::memfd_create(
            c"psvi-pfn".as_ptr(),
            libc::MFD_ALLOW_SEALING | libc::MFD_CLOEXEC,
        );
        assert_eq!(libc::ftruncate(mfd, len as i64), 0);
        assert_eq!(libc::fcntl(mfd, libc::F_ADD_SEALS, libc::F_SEAL_SHRINK), 0);
        let c = Create {
            memfd: mfd as u32,
            flags: 1,
            offset: 0,
            size: len as u64,
        };
        let buf = libc::ioctl(dev, UDMABUF_CREATE, &c);
        libc::close(dev);
        libc::close(mfd);
        if buf < 0 {
            eprintln!("skipped: UDMABUF_CREATE failed");
            return;
        }
        let p = libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            buf,
            0,
        );
        libc::close(buf);
        assert!(p != libc::MAP_FAILED);
        p as u64
    };
    let mut d = FrameDriver::new(Config {
        window: p..p + len as u64,
        b_mechanism: BMechanism::Auto,
        coalesce_gap: 256 << 10,
    })
    .unwrap();
    let router = signal::install().unwrap();
    let ids: Vec<_> = d
        .fault_hooks()
        .into_iter()
        .map(|h| router.add(h).unwrap())
        .collect();
    let c = d.coherence();
    unsafe { d.declare(p..p + len as u64, Class::B).unwrap() };
    let kinds = d.tracked_by_kind();
    eprintln!("tracked by kind: {kinds:?}");
    assert_eq!(kinds[0].1, 0, "uffd must refuse a PFNMAP mapping");
    assert_eq!(kinds[1].1, len as u64);
    let f = d.begin_frame().unwrap();
    write(p + 3 * PAGE, 9);
    d.begin_frame().unwrap();
    assert!(c.changed(p + 3 * PAGE..p + 4 * PAGE, f.epoch));
    assert!(!c.changed(p + 4 * PAGE..p + len as u64, f.epoch));
    for i in ids {
        router.remove(i);
    }
    drop(d);
    unsafe { libc::munmap(p as *mut _, len) };
}

/// The title's texture-descriptor pool size: 131,072 slots of 36 bytes (4.5 MiB), a few hundred
/// streaming edits per frame. Prints the frame-boundary cost (informational).
#[test]
fn descriptor_pool_cost() {
    let m = Mapping::new(8 << 20, Backing::Memfd).unwrap();
    let (mut d, ids) = driver(&m, BMechanism::UffdAsync);
    let base = m.base + 4096;
    let (_, view) = unsafe { d.register_table(base, 36, 131_072).unwrap() };
    d.begin_frame().unwrap();
    let mut x = 0x9E37_79B9u64;
    let mut cpu = Vec::new();
    let mut reported = 0;
    for f in 0..20u64 {
        for _ in 0..300 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let slot = x % 131_072;
            let a = (base + slot * 36) & !7;
            write(a + 8, f << 32 | slot);
        }
        let r = d.begin_frame().unwrap();
        cpu.push(r.cpu_ns);
        reported += r.table_changes.iter().map(|(_, s)| s.len()).sum::<usize>();
    }
    cpu.sort();
    eprintln!(
        "descriptor pool 131072 x 36 B, 300 edits/frame: begin_frame cpu median {} us, {} slots reported/frame",
        cpu[10] / 1000,
        reported / 20
    );
    assert!(reported / 20 >= 250, "edits must be reported");
    assert!(!view.slot_changed(0, u64::MAX - 1));
    unhook(ids);
}

/// Nearby class B ranges are tracked as one span (fewer VMAs for the scan); gap pages that
/// already have a class are never adopted.
#[test]
fn coalescing() {
    let m = Mapping::new(8 << 20, Backing::Anon).unwrap();
    let (mut d, ids) = driver(&m, BMechanism::UffdAsync);
    let c = d.coherence();
    let k = |x: u64| m.base + x * 4096;
    unsafe {
        d.declare(k(100)..k(110), Class::B).unwrap();
        d.declare(k(130)..k(140), Class::C).unwrap();
        d.declare(k(120)..k(125), Class::B).unwrap(); // gap 110..120 adopted
        d.declare(k(150)..k(160), Class::B).unwrap(); // gap 125..150 holds C: no coalescing
    }
    let f = d.begin_frame().unwrap();
    assert_eq!(c.class_of(k(115)), Some(Class::B), "gap adopted");
    assert_eq!(c.class_of(k(135)), Some(Class::C), "classified gap kept");
    assert_eq!(
        c.class_of(k(145)),
        None,
        "gap to the previous B range holds C: not adopted"
    );
    write(k(112), 1);
    d.begin_frame().unwrap();
    assert!(
        c.changed(k(112)..k(113), f.epoch),
        "writes in an adopted gap are tracked"
    );
    assert!(!c.changed(k(100)..k(110), f.epoch));
    unhook(ids);
}

/// Host-declared writes (streamed data through the backing alias, dynamic-resource locks) stamp
/// tracked pages at the next boundary; untracked pages keep answering "changed".
#[test]
fn written_events_stamp_tracked_pages() {
    let m = Mapping::new(4 << 20, Backing::Anon).unwrap();
    let (mut d, ids) = driver(&m, BMechanism::UffdAsync);
    let c = d.coherence();
    let tracked = m.base..m.base + (2 << 20);
    c.declare(tracked.clone(), Class::B);
    let f1 = d.begin_frame().unwrap();
    assert!(!c.changed(tracked.clone(), f1.epoch));
    // No CPU write through the tracked view: only the declaration says the bytes changed.
    c.written(tracked.start + 3 * PAGE + 100..tracked.start + 5 * PAGE);
    c.written(m.base + (3 << 20)..m.base + (3 << 20) + PAGE); // untracked: no stamp
    assert!(
        !c.changed(tracked.clone(), f1.epoch),
        "applied at the boundary"
    );
    let f2 = d.begin_frame().unwrap();
    assert_eq!(f2.written_events, 2);
    assert_eq!(f2.written_pages, 2);
    assert!(c.changed(tracked.start + 3 * PAGE..tracked.start + 4 * PAGE, f1.epoch));
    assert!(c.changed(tracked.start + 4 * PAGE..tracked.start + 5 * PAGE, f1.epoch));
    assert!(!c.changed(tracked.start + 5 * PAGE..tracked.end, f1.epoch));
    assert!(!c.changed(tracked.clone(), f2.epoch));
    assert!(c.changed(m.base + (3 << 20)..m.base + (3 << 20) + PAGE, f2.epoch));
    // Owner-side immediate form.
    assert_eq!(d.note_written(tracked.start..tracked.start + 1), 1);
    assert!(c.changed(tracked.start..tracked.start + PAGE, f2.epoch));
    unhook(ids);
}

/// Memory identity: a write declared at one guest address of an aliased page also stamps the
/// other guest address of that page.
#[test]
fn aliased_pages_are_stamped_at_every_address() {
    use psvi_ir::alias::{AliasMap, PhysMapping};
    let m = Mapping::new(4 << 20, Backing::Anon).unwrap();
    let (mut d, ids) = driver(&m, BMechanism::UffdAsync);
    let c = d.coherence();
    let tracked = m.base..m.base + (4 << 20);
    c.declare(tracked.clone(), Class::B);
    // The first and the third MiB show the same physical memory.
    let (a, b) = (m.base, m.base + (2 << 20));
    d.set_aliases(Some(std::sync::Arc::new(AliasMap::from_mappings([
        PhysMapping {
            va: a,
            len: 1 << 20,
            phys: 0x100_0000,
        },
        PhysMapping {
            va: b,
            len: 1 << 20,
            phys: 0x100_0000,
        },
    ]))));
    let f1 = d.begin_frame().unwrap();
    assert!(!c.changed(tracked.clone(), f1.epoch));
    c.written(b + 5 * PAGE..b + 5 * PAGE + 8);
    let f2 = d.begin_frame().unwrap();
    assert_eq!(f2.written_pages, 2);
    assert!(
        c.changed(a + 5 * PAGE..a + 6 * PAGE, f1.epoch),
        "seen through the alias"
    );
    assert!(c.changed(b + 5 * PAGE..b + 6 * PAGE, f1.epoch));
    assert!(!c.changed(a + 6 * PAGE..a + (1 << 20), f1.epoch));
    assert_eq!(d.note_written(a..a + 1), 2);
    assert!(c.changed(b..b + PAGE, f2.epoch));
    unhook(ids);
}

/// Bounded arming: a large declaration is armed in budget-sized slices, one per frame; pages
/// still queued answer "changed"; writes to armed slices are seen.
#[test]
fn incremental_arming() {
    let m = Mapping::new(8 << 20, Backing::Anon).unwrap();
    let (mut d, ids) = driver(&m, BMechanism::UffdAsync);
    d.set_arm_budget(2 << 20);
    let c = d.coherence();
    c.declare(m.base..m.base + (7 << 20), Class::B);
    let f1 = d.begin_frame().unwrap();
    assert_eq!(f1.armed_bytes, 2 << 20);
    assert_eq!(f1.pending_arm_bytes, 5 << 20);
    assert!(!c.changed(m.base..m.base + (2 << 20), f1.epoch));
    assert!(c.changed(m.base + (2 << 20)..m.base + (3 << 20), f1.epoch));
    write(m.base + 8, 1);
    // The query above also queued that 1 MiB as a first sighting (lazy tracking): armed now.
    let f2 = d.begin_frame().unwrap();
    assert_eq!(f2.armed_bytes, 3 << 20);
    assert!(f2.stamped_pages >= 1);
    let f3 = d.begin_frame().unwrap();
    let f4 = d.begin_frame().unwrap();
    assert_eq!(f4.pending_arm_bytes, 0);
    assert!(f3.armed_bytes > 0);
    assert!(!c.changed(m.base..m.base + (7 << 20), f4.epoch));
    assert_eq!(d.tracked_bytes().0, 7 << 20);
    unhook(ids);
}

/// K6 exception cases at the registry level: a freed descriptor slot that returns with the same
/// 32 bytes reports no slot change, but the memory events (streamed data landing through the
/// alias, unmap) make the texture's range "changed", so a cache keyed on (slot bytes, memory
/// epoch) re-reads; a refcount-held old descriptor whose memory was unmapped also sees "changed".
#[test]
fn identical_slot_bytes_need_memory_events() {
    let m = Mapping::new(4 << 20, Backing::Anon).unwrap();
    let (mut d, ids) = driver(&m, BMechanism::UffdAsync);
    let c = d.coherence();
    let table = m.base;
    let tex = m.base + (1 << 20)..m.base + (2 << 20);
    let (ti, view) = unsafe { d.register_table(table, 32, 64) }.unwrap();
    c.declare(tex.clone(), Class::B);
    write(table + 5 * 32, 0xdead_beef); // slot 5 describes `tex`
    let f1 = d.begin_frame().unwrap();
    assert_eq!(f1.table_changes, vec![(ti, vec![5])]);
    // The cache reads slot 5 and the texture in frame f1.
    let e = f1.epoch;
    assert!(!view.slot_changed(5, e));
    assert!(!c.changed(tex.clone(), e));
    // Free (zero) and re-create the slot with identical bytes within one frame, while the
    // streamer refills the texture memory through the alias (no CPU write seen by the tracker).
    write(table + 5 * 32, 0);
    write(table + 5 * 32, 0xdead_beef);
    c.written(tex.start + 64 * PAGE..tex.start + 80 * PAGE);
    let f2 = d.begin_frame().unwrap();
    assert!(f2.table_changes.is_empty(), "same 32 bytes: no slot change");
    assert!(!view.slot_changed(5, e));
    assert!(c.changed(tex.clone(), e), "the memory event invalidates");
    // Unmap under a still-referenced descriptor: forget -> changed for every epoch.
    c.forget(tex.clone());
    let f3 = d.begin_frame().unwrap();
    assert_eq!(f3.forgets, 1);
    assert!(c.changed(tex.clone(), f3.epoch));
    unhook(ids);
}
