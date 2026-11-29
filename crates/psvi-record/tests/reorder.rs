//! Reorder buffer: many producers (std) and, under `--cfg loom`, the model tests
//! (`RUSTFLAGS="--cfg loom" cargo test --release -p psvi-record --test reorder`).

#[cfg(not(loom))]
#[test]
fn reorder_many_producers() {
    use psvi_record::reorder::ReorderBuffer;
    use std::sync::Arc;
    use std::thread;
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

#[cfg(loom)]
mod model {
    use loom::sync::Arc;
    use loom::thread;
    use psvi_record::reorder::ReorderBuffer;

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
            assert_eq!(c.join().unwrap(), vec![0, 1]);
        });
    }
}
