//! Model tests. Run with:
//! `RUSTFLAGS="--cfg loom" cargo test -p psvi-sync --test loom --release`
#![cfg(loom)]
#![allow(deprecated)]

use loom::sync::{Arc, Condvar, Mutex};
use loom::thread;
use psvi_sync::{
    CompletionSource, GuestSyncSink, LabelTable, LabelTableConfig, LabelWrite, ReorderBuffer,
};

/// A host-signalled timeline built from loom primitives.
struct MockTimeline {
    value: Mutex<u64>,
    cv: Condvar,
}

impl MockTimeline {
    fn new() -> Self {
        Self {
            value: Mutex::new(0),
            cv: Condvar::new(),
        }
    }
    fn signal(&self, v: u64) {
        let mut g = self.value.lock().unwrap();
        if v > *g {
            *g = v;
        }
        drop(g);
        self.cv.notify_all();
    }
}

impl CompletionSource for MockTimeline {
    type Error = String;
    fn completed(&self) -> Result<u64, String> {
        Ok(*self.value.lock().unwrap())
    }
    fn wait_for(&self, value: u64) -> Result<u64, String> {
        let mut g = self.value.lock().unwrap();
        while *g < value {
            g = self.cv.wait(g).unwrap();
        }
        Ok(*g)
    }
}

#[derive(Default)]
struct RecSink {
    writes: Vec<(u64, u64)>,
}
impl GuestSyncSink for RecSink {
    fn write_label(&mut self, a: u64, v: u64) {
        self.writes.push((a, v));
    }
}

#[test]
fn reorder_two_producers_backpressure() {
    loom::model(|| {
        let rb = Arc::new(ReorderBuffer::new(0, 1));
        let a = {
            let rb = rb.clone();
            thread::spawn(move || rb.insert(1, 'b').unwrap())
        };
        let b = {
            let rb = rb.clone();
            thread::spawn(move || rb.insert(0, 'a').unwrap())
        };
        assert_eq!(rb.take(), Some('a'));
        assert_eq!(rb.take(), Some('b'));
        a.join().unwrap();
        b.join().unwrap();
    });
}

#[test]
fn reorder_close_wakes_consumer() {
    loom::model(|| {
        let rb = Arc::new(ReorderBuffer::<u32>::new(0, 2));
        let c = {
            let rb = rb.clone();
            thread::spawn(move || {
                let mut got = Vec::new();
                while let Some(x) = rb.take() {
                    got.push(x);
                }
                got
            })
        };
        rb.insert(1, 1).unwrap();
        rb.insert(0, 0).unwrap();
        rb.close();
        let got = c.join().unwrap();
        // Close may race with the consumer, but whatever was taken is an in-order prefix and
        // both items were inserted before close, so both are delivered.
        assert_eq!(got, vec![0, 1]);
    });
}

#[test]
fn label_waiter_is_woken_in_order() {
    let mut b = loom::model::Builder::new();
    b.preemption_bound = Some(3);
    b.check(|| {
        let table = Arc::new(LabelTable::new(LabelTableConfig::default()));
        let tl = Arc::new(MockTimeline::new());
        let completer = {
            let (table, tl) = (table.clone(), tl.clone());
            thread::spawn(move || {
                let mut sink = RecSink::default();
                table.run_completion(&*tl, &mut sink).unwrap();
                sink.writes
            })
        };
        let waiter = {
            let table = table.clone();
            thread::spawn(move || table.wait_label(0x40, 2))
        };
        table
            .schedule(
                1,
                LabelWrite {
                    address: 0x40,
                    value: 1,
                },
            )
            .unwrap();
        table
            .schedule(
                2,
                LabelWrite {
                    address: 0x40,
                    value: 2,
                },
            )
            .unwrap();
        tl.signal(1);
        tl.signal(2);
        // Join the waiter before shutdown: the wake-up must come from the write, not from the end.
        let woke = waiter.join().unwrap();
        table.shutdown();
        let writes = completer.join().unwrap();
        assert_eq!(woke, Ok(2));
        // Either both separately (in order) or coalesced to the newest.
        assert!(
            writes == vec![(0x40, 1), (0x40, 2)] || writes == vec![(0x40, 2)],
            "{writes:?}"
        );
    });
}

#[test]
fn label_two_waiters_two_addresses() {
    let mut b = loom::model::Builder::new();
    b.preemption_bound = Some(2);
    b.check(|| {
        let table = Arc::new(LabelTable::new(LabelTableConfig::default()));
        let tl = Arc::new(MockTimeline::new());
        let completer = {
            let (table, tl) = (table.clone(), tl.clone());
            thread::spawn(move || table.run_completion(&*tl, &mut RecSink::default()))
        };
        let w1 = {
            let table = table.clone();
            thread::spawn(move || table.wait_label(0x10, 1))
        };
        let w2 = {
            let table = table.clone();
            thread::spawn(move || table.wait_label(0x20, 5))
        };
        table
            .schedule(
                1,
                LabelWrite {
                    address: 0x10,
                    value: 1,
                },
            )
            .unwrap();
        table
            .schedule(
                1,
                LabelWrite {
                    address: 0x20,
                    value: 5,
                },
            )
            .unwrap();
        tl.signal(1);
        assert_eq!(w1.join().unwrap(), Ok(1));
        assert_eq!(w2.join().unwrap(), Ok(5));
        table.shutdown();
        completer.join().unwrap().unwrap();
        assert_eq!(table.parked_addresses(), 0);
    });
}

#[test]
fn shutdown_without_writes_releases_waiter() {
    loom::model(|| {
        let table = Arc::new(LabelTable::new(LabelTableConfig::default()));
        let tl = Arc::new(MockTimeline::new());
        let completer = {
            let (table, tl) = (table.clone(), tl.clone());
            thread::spawn(move || table.run_completion(&*tl, &mut RecSink::default()))
        };
        let w = {
            let table = table.clone();
            thread::spawn(move || table.wait_label(0x10, 1))
        };
        table.shutdown();
        completer.join().unwrap().unwrap();
        assert_eq!(w.join().unwrap(), Err(psvi_sync::SyncError::Closed));
    });
}
