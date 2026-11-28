//! loom models of the ready-once handle and the claim protocol the workers use for de-duplicated
//! jobs. Run: `RUSTFLAGS="--cfg loom" cargo test -p psvi-compile --test loom_ready --release`.
#![cfg(loom)]

use loom::sync::Arc;
use loom::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use psvi_compile::ready::ReadyCell;

#[test]
fn set_exactly_once_and_waiters_see_it() {
    loom::model(|| {
        let c = Arc::new(ReadyCell::<u32>::new());
        let c1 = Arc::clone(&c);
        let c2 = Arc::clone(&c);
        let s1 = loom::thread::spawn(move || c1.set(1).is_ok());
        let s2 = loom::thread::spawn(move || c2.set(2).is_ok());
        let v = c.wait();
        let (a, b) = (s1.join().unwrap(), s2.join().unwrap());
        assert!(a ^ b, "exactly one set succeeds");
        assert_eq!(v, if a { 1 } else { 2 });
        assert_eq!(c.try_get(), Some(v));
    });
}

#[test]
fn poll_never_sees_partial_state() {
    loom::model(|| {
        let c = Arc::new(ReadyCell::<(u32, u32)>::new());
        let c1 = Arc::clone(&c);
        let t = loom::thread::spawn(move || {
            let _ = c1.set((7, 7));
        });
        if c.is_ready() {
            assert_eq!(c.try_get(), Some((7, 7)));
        } else if let Some(v) = c.try_get() {
            assert_eq!(v, (7, 7));
        }
        t.join().unwrap();
        assert_eq!(c.try_get(), Some((7, 7)));
    });
}

#[test]
fn duplicate_jobs_compile_once() {
    // Two workers pop two heap entries of one request (a priority bump); the claim flag lets
    // exactly one compile, and the handle becomes ready once.
    loom::model(|| {
        let claimed = Arc::new(AtomicBool::new(false));
        let compiles = Arc::new(AtomicUsize::new(0));
        let cell = Arc::new(ReadyCell::<usize>::new());
        let mut ts = Vec::new();
        for _ in 0..2 {
            let (claimed, compiles, cell) = (
                Arc::clone(&claimed),
                Arc::clone(&compiles),
                Arc::clone(&cell),
            );
            ts.push(loom::thread::spawn(move || {
                if !claimed.swap(true, Ordering::AcqRel) {
                    let n = compiles.fetch_add(1, Ordering::Relaxed) + 1;
                    cell.set(n).unwrap();
                }
            }));
        }
        let v = cell.wait();
        for t in ts {
            t.join().unwrap();
        }
        assert_eq!(v, 1);
        assert_eq!(compiles.load(Ordering::Relaxed), 1);
    });
}
