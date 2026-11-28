//! Each tracker under concurrent writers, checked against the ground-truth write log.
#![cfg(target_os = "linux")]

use psvi_coherence::tracker::WriteTracker;
use psvi_coherence::workload::{Backing, Config, Mech, run};
use std::time::Duration;

fn cfg(mech: Mech, backing: Backing) -> Config {
    Config {
        mech,
        backing,
        total_bytes: 48 << 20,
        registered_bytes: 24 << 20,
        ranges: 100,
        writers: 4,
        cold_pages_per_frame: 300,
        hot_pages: 64,
        unregistered_bytes_per_frame: 2 << 20,
        hz: None,
        duration: Duration::from_millis(700),
        verify: true,
        seed: 7,
        coalesce_gap: 0,
    }
}

fn check(mech: Mech, backing: Backing) {
    let r = run(&cfg(mech, backing)).expect("run");
    eprintln!(
        "{mech:?} {backing:?}: frames {} writes {} missed {} fp {}",
        r.frames, r.tracked_writes, r.missed, r.false_positive_pages
    );
    assert!(r.frames > 5, "too few frames");
    assert!(r.tracked_writes > 1000);
    assert_eq!(r.missed, 0, "{mech:?} missed writes");
    assert_eq!(r.false_positive_pages, 0, "{mech:?} false positives");
}

#[test]
fn uffd_async_anon() {
    check(Mech::Uffd, Backing::Anon);
}

#[test]
fn uffd_async_memfd() {
    check(Mech::Uffd, Backing::Memfd);
}

#[test]
fn uffd_async_thp_is_page_precise() {
    // Async write-protect splits a huge PMD on the first write: reports stay 4 KiB precise.
    check(Mech::Uffd, Backing::AnonThp);
}

#[test]
fn mprotect_anon() {
    check(Mech::Mprotect, Backing::Anon);
}

#[test]
fn mprotect_memfd() {
    check(Mech::Mprotect, Backing::Memfd);
}

#[test]
fn hash_anon() {
    check(Mech::Hash, Backing::Anon);
}

#[test]
fn softdirty_loses_writes_or_not() {
    // Documented defect: read-then-clear is not atomic. The test only records the outcome.
    let r = run(&cfg(Mech::SoftDirtyScan, Backing::Anon)).expect("run");
    eprintln!(
        "soft-dirty: writes {} missed {} fp {}",
        r.tracked_writes, r.missed, r.false_positive_pages
    );
    assert!(r.frames > 5);
}

/// Writes made by the kernel on the process's behalf (`read(2)` into a protected page) are
/// resolved and reported by the asynchronous mode even with UFFD_USER_MODE_ONLY.
#[test]
fn uffd_reports_kernel_writes() {
    use psvi_coherence::uffd::UffdTracker;
    let m = psvi_coherence::workload::Mapping::new(1 << 20, Backing::Anon).unwrap();
    let mut t = UffdTracker::new().unwrap();
    unsafe { t.register(m.base..m.base + m.len).unwrap() };
    let mut out = Vec::new();
    t.collect(&mut out).unwrap();
    assert!(out.is_empty());
    let mut fds = [0i32; 2];
    unsafe {
        assert_eq!(libc::pipe(fds.as_mut_ptr()), 0);
        assert_eq!(libc::write(fds[1], b"hello".as_ptr() as *const _, 5), 5);
        let dst = (m.base + 5 * 4096 + 100) as *mut libc::c_void;
        assert_eq!(libc::read(fds[0], dst, 5), 5);
        libc::close(fds[0]);
        libc::close(fds[1]);
    }
    t.collect(&mut out).unwrap();
    assert_eq!(out, vec![m.base + 5 * 4096..m.base + 6 * 4096]);
    t.unregister(m.base..m.base + m.len).unwrap();
    eprintln!("uffd info: {:?}", t.info());
}
