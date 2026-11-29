//! Ordinary multi-threaded stress tests (std primitives).
#![cfg(not(loom))]
#![allow(deprecated)] // exercises the deprecated sink trait on purpose

use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use psvi_sync::label::{LABEL_COUNTER_MASK, make_label, next_label};
use psvi_sync::{
    CompletionSource, GuestSyncSink, LabelTable, LabelTableConfig, LabelWrite, ReorderBuffer,
    label_reached,
};

struct Timeline {
    v: Mutex<u64>,
    cv: Condvar,
}
impl Timeline {
    fn signal(&self, x: u64) {
        *self.v.lock().unwrap() = x;
        self.cv.notify_all();
    }
}
impl CompletionSource for Timeline {
    type Error = String;
    fn completed(&self) -> Result<u64, String> {
        Ok(*self.v.lock().unwrap())
    }
    fn wait_for(&self, value: u64) -> Result<u64, String> {
        let mut g = self.v.lock().unwrap();
        while *g < value {
            g = self.cv.wait(g).unwrap();
        }
        Ok(*g)
    }
}

#[test]
fn reorder_many_producers() {
    const N: u64 = 20_000;
    const P: u64 = 8;
    let rb = Arc::new(ReorderBuffer::new(0, 16));
    let hs: Vec<_> = (0..P)
        .map(|p| {
            let rb = rb.clone();
            thread::spawn(move || {
                let mut s = p;
                while s < N {
                    rb.insert(s, s * 3).unwrap();
                    s += P;
                }
            })
        })
        .collect();
    for i in 0..N {
        assert_eq!(rb.take(), Some(i * 3));
    }
    for h in hs {
        h.join().unwrap();
    }
}

#[derive(Default)]
struct CheckSink {
    last: Option<u64>,
    count: u64,
}
impl GuestSyncSink for CheckSink {
    fn write_label(&mut self, _a: u64, v: u64) {
        if let Some(l) = self.last {
            assert!(
                label_reached(v, l) && v != l,
                "label went backwards: {l:#x} -> {v:#x}"
            );
        }
        self.last = Some(v);
        self.count += 1;
    }
}

#[test]
fn label_stress_with_wraparound_and_waiters() {
    const N: u64 = 5_000;
    let table = Arc::new(LabelTable::new(LabelTableConfig::default()));
    let tl = Arc::new(Timeline {
        v: Mutex::new(0),
        cv: Condvar::new(),
    });
    let start = make_label(0, LABEL_COUNTER_MASK - 2_000);
    let completer = {
        let (table, tl) = (table.clone(), tl.clone());
        thread::spawn(move || {
            let mut s = CheckSink::default();
            table.run_completion(&*tl, &mut s).unwrap();
            s
        })
    };
    // Waiters on a spread of targets, some across the wrap.
    let mut targets = Vec::new();
    let mut v = start;
    for i in 0..N {
        if i % 500 == 0 {
            targets.push(v);
        }
        v = next_label(v);
    }
    let waiters: Vec<_> = targets
        .iter()
        .map(|&t| {
            let table = table.clone();
            thread::spawn(move || {
                let got = table.wait_label(0x1000, t).unwrap();
                assert!(label_reached(got, t));
            })
        })
        .collect();
    let gpu = {
        let tl = tl.clone();
        thread::spawn(move || {
            for c in 1..=N {
                tl.signal(c);
                if c % 64 == 0 {
                    thread::yield_now();
                }
            }
        })
    };
    let mut v = start;
    for c in 1..=N {
        table
            .schedule(
                c,
                LabelWrite {
                    address: 0x1000,
                    value: v,
                },
            )
            .unwrap();
        v = next_label(v);
    }
    gpu.join().unwrap();
    table.shutdown();
    for w in waiters {
        w.join().unwrap();
    }
    let sink = completer.join().unwrap();
    assert_eq!(
        table.current_label(0x1000),
        Some(make_label(0, start + N - 1))
    );
    let st = table.stats();
    assert_eq!(st.written + st.coalesced, N);
    assert_eq!(sink.count, st.written);
}

#[test]
fn host_guest_sync_receives_labels_and_wakes() {
    use psvi_host::{GuestSync, MemError};
    #[derive(Default)]
    struct Host(std::sync::Mutex<Vec<(char, u64, u64)>>);
    impl GuestSync for Host {
        fn write_label(&self, addr: u64, value: u64) -> Result<(), MemError> {
            self.0.lock().unwrap().push(('w', addr, value));
            Ok(())
        }
        fn write_label32(&self, addr: u64, value: u32) -> Result<(), MemError> {
            self.0.lock().unwrap().push(('4', addr, u64::from(value)));
            Ok(())
        }
        fn wake(&self, addr: u64) {
            self.0.lock().unwrap().push(('k', addr, 0));
        }
    }
    let t = LabelTable::new(LabelTableConfig::default());
    let l = psvi_ir::resolved::LabelTarget {
        address: 0x40,
        value: 0x1_0000_0007,
        width: psvi_ir::resolved::Width::U32,
        urgent: false,
    };
    t.schedule_label(1, l).unwrap();
    let h = Host::default();
    assert_eq!(t.apply_through_host(1, &h), 1);
    assert_eq!(*h.0.lock().unwrap(), vec![('4', 0x40, 7), ('k', 0x40, 0)]);
    assert_eq!(t.current_label(0x40), Some(7));
}

/// A 32-bit label is a 32-bit store: the guest dword after it (a canary) is untouched, and a
/// 64-bit label next to it is a full 64-bit store.
#[test]
fn label_32_leaves_the_next_dword_alone() {
    use psvi_host::{GuestSync, MemError};
    struct Mem(std::sync::Mutex<[u8; 32]>);
    impl GuestSync for Mem {
        fn write_label(&self, addr: u64, value: u64) -> Result<(), MemError> {
            let a = addr as usize;
            self.0.lock().unwrap()[a..a + 8].copy_from_slice(&value.to_le_bytes());
            Ok(())
        }
        fn write_label32(&self, addr: u64, value: u32) -> Result<(), MemError> {
            let a = addr as usize;
            self.0.lock().unwrap()[a..a + 4].copy_from_slice(&value.to_le_bytes());
            Ok(())
        }
        fn wake(&self, _: u64) {}
    }
    let m = Mem(std::sync::Mutex::new([0xcc; 32]));
    let t = LabelTable::new(LabelTableConfig::default());
    let target = |address, value, width| psvi_ir::resolved::LabelTarget {
        address,
        value,
        width,
        urgent: false,
    };
    use psvi_ir::resolved::Width;
    t.schedule_label(1, target(0, 0xffff_ffff_0000_0005, Width::U32))
        .unwrap();
    t.schedule_label(1, target(16, 0x0102_0304_0506_0708, Width::U64))
        .unwrap();
    assert_eq!(t.apply_through_host(1, &m), 2);
    let b = *m.0.lock().unwrap();
    assert_eq!(&b[0..4], &5u32.to_le_bytes());
    assert_eq!(&b[4..8], &[0xcc; 4], "canary after the 32-bit label");
    assert_eq!(&b[16..24], &0x0102_0304_0506_0708u64.to_le_bytes());
    assert_eq!(&b[24..32], &[0xcc; 8]);
}
