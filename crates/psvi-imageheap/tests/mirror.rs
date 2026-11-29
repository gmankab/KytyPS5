//! Mirror semantics with a fake classifier and fake guest memory (no translator, no GPU).

use psvi_imageheap::mirror::{
    CAPACITY, Classifier, ELEMENT_MASK, FakeSlots, KIND_SHIFT, Mirror, State, TableSource,
    TextureInfo,
};
use psvi_shader::{Descriptor, HEAP_ROOT_VALID, ImageHeapRequest};
use std::cell::RefCell;

/// Kind 0 for a zero dword 0, else 1 + (dword 7 & 3).
struct Fake;
impl Classifier for Fake {
    fn kind(&self, _root: u32, d: &mut Descriptor) -> u32 {
        if d.dwords[0] == 0 {
            d.dwords = [0; 8];
            0
        } else {
            1 + (d.dwords[7] & 3)
        }
    }
}

struct Mem {
    base: u64,
    words: RefCell<Vec<u32>>,
}
impl TableSource for Mem {
    fn mapped(&self, a: u64, n: u64) -> bool {
        a >= self.base && a + n <= self.base + self.words.borrow().len() as u64 * 4
    }
    fn read(&self, a: u64, out: &mut [u32]) -> bool {
        if !self.mapped(a, out.len() as u64 * 4) {
            return false;
        }
        let o = ((a - self.base) / 4) as usize;
        out.copy_from_slice(&self.words.borrow()[o..o + out.len()]);
        true
    }
}
impl Mem {
    fn set_slot(&self, base: u64, slot: usize, d: [u32; 8]) {
        let o = ((base - self.base) / 4) as usize + slot * 8;
        self.words.borrow_mut()[o..o + 8].copy_from_slice(&d);
    }
}

fn desc(addr: u32, kind_bits: u32) -> [u32; 8] {
    [addr, 0, 0, 0, 0, 0, 0, kind_bits]
}

const ROOT: u32 = HEAP_ROOT_VALID | 3;

fn req(base: u64, slots: u64) -> ImageHeapRequest {
    ImageHeapRequest {
        base,
        size: slots * 32,
        step: 32,
        first: 0,
        count: slots,
        root_image: 0,
        root_key: ROOT,
    }
}

fn mirror() -> Mirror {
    Mirror::new(Box::new(Fake), Box::new(FakeSlots::default()), CAPACITY)
}

fn mem(base: u64, slots: usize) -> Mem {
    Mem {
        base,
        words: RefCell::new(vec![0; slots * 8 + 64]),
    }
}

#[test]
fn view_slots_follow_the_table() {
    let m = mem(0x10000, 64);
    m.set_slot(0x10000, 0, desc(0x100, 0));
    m.set_slot(0x10000, 1, desc(0x200, 1));
    m.set_slot(0x10000, 2, desc(0x100, 0)); // same descriptor as slot 0
    let mut h = mirror();
    let r = req(0x10000, 64);
    let a = h.acquire(&r, &m).unwrap();
    assert_eq!(a.slot_count, 64 * 8);
    assert_eq!(a.kinds.len(), 2);
    let (slots, _) = h.view_slots(&r).unwrap();
    assert_eq!(slots[0] >> KIND_SHIFT, 0);
    assert_eq!(slots[8] >> KIND_SHIFT, 1);
    assert_eq!(slots[0], slots[16], "same descriptor, same element");
    assert_ne!(slots[0] & ELEMENT_MASK, slots[8] & ELEMENT_MASK);
    assert_eq!(slots[24], 0, "null entry");
    assert_eq!(slots[1], 0, "no probe reads dword 1");
    assert_eq!(*slots.last().unwrap(), 0, "trailing null slot");
    let c = h.check_view(&r).unwrap();
    assert_eq!((c.selected, c.kinds), (3, 2));
    let p = h.finish_batch();
    assert_eq!(p.new_elements.len(), 2);
    assert_eq!(p.uploads.len(), 1);
    assert_eq!(p.uploads[0].words.len(), 64 * 8 + 1);
    // A second acquisition with no change uploads nothing.
    h.acquire(&r, &m).unwrap();
    assert!(h.finish_batch().is_empty());
}

#[test]
fn changes_move_slots_and_recycle_after_completion() {
    let m = mem(0x10000, 16);
    m.set_slot(0x10000, 3, desc(0x300, 0));
    let mut h = mirror();
    let r = req(0x10000, 16);
    h.begin_batch(1);
    h.acquire(&r, &m).unwrap();
    let old = h.view_slots(&r).unwrap().0[24];
    h.finish_batch();
    // The title edits slot 3 in place (K6 A1: T# rebuilt at completion).
    h.begin_batch(2);
    m.set_slot(0x10000, 3, desc(0x400, 0));
    let changed = h
        .apply_written(0x10000 + 3 * 32..0x10000 + 4 * 32, &m)
        .unwrap();
    assert_eq!(changed, 1);
    h.begin_draw();
    h.acquire(&r, &m).unwrap();
    let new = h.view_slots(&r).unwrap().0[24];
    assert_ne!(old, new);
    let p = h.finish_batch();
    assert_eq!(p.released, vec![old & ELEMENT_MASK]);
    assert_eq!(p.uploads.len(), 1);
    assert_eq!(p.uploads[0].offset_words, 24);
    h.check_view(&r).unwrap();
    // Not reused before the GPU completed batch 2.
    h.begin_batch(3);
    m.set_slot(0x10000, 5, desc(0x500, 0));
    h.apply_written(0x10000..0x10000 + 16 * 32, &m);
    h.acquire(&r, &m).unwrap();
    let e5 = h.view_slots(&r).unwrap().0[40] & ELEMENT_MASK;
    assert_ne!(e5, old & ELEMENT_MASK);
    h.finish_batch();
    h.gpu_completed(2);
    h.begin_batch(4);
    m.set_slot(0x10000, 6, desc(0x600, 0));
    h.apply_written(0x10000..0x10000 + 16 * 32, &m);
    h.acquire(&r, &m).unwrap();
    let e6 = h.view_slots(&r).unwrap().0[48] & ELEMENT_MASK;
    assert_eq!(e6, old & ELEMENT_MASK, "recycled after completion");
    h.check_view(&r).unwrap();
}

#[test]
fn replaced_memory_gives_a_new_element_and_unmapped_reads_null() {
    let m = mem(0x10000, 8);
    m.set_slot(0x10000, 0, desc(0x100, 0));
    m.set_slot(0x10000, 1, desc(0x200, 0));
    let mut h = mirror();
    let r = req(0x10000, 8);
    h.acquire(&r, &m).unwrap();
    let p = h.finish_batch();
    for n in &p.new_elements {
        let a = n.key.address();
        h.set_texture(
            n.index,
            Some(TextureInfo {
                range: a..a + 0x100,
                bytes: 0x100,
            }),
        );
    }
    let e0 = h.view_slots(&r).unwrap().0[0];
    // Same 32 bytes, new texels (K6 exception 3/4): explicit event.
    assert_eq!(h.memory_replaced(0x10000..0x10010), 1);
    let e0b = h.view_slots(&r).unwrap().0[0];
    assert_ne!(e0, e0b);
    assert_eq!(
        h.elements()[(e0b & ELEMENT_MASK) as usize].state,
        State::Live
    );
    let p = h.finish_batch();
    assert_eq!(
        p.new_elements.iter().map(|n| n.index).collect::<Vec<_>>(),
        vec![e0b & ELEMENT_MASK]
    );
    h.set_texture(
        e0b & ELEMENT_MASK,
        Some(TextureInfo {
            range: 0x10000..0x10100,
            bytes: 0x100,
        }),
    );
    // Unmapped: buried, reads null until the descriptor changes.
    h.unmapped(0x20000..0x20100);
    assert_eq!(h.table_count(), 1);
    assert_eq!(h.view_slots(&r).unwrap().0[8], 0);
    h.check_view(&r).unwrap();
    h.begin_draw();
    h.acquire(&r, &m).unwrap();
    assert_eq!(h.view_slots(&r).unwrap().0[8], 0, "still buried");
    m.set_slot(0x10000, 1, desc(0x280, 0));
    h.apply_written(0x10020..0x10040, &m);
    h.acquire(&r, &m).unwrap();
    assert_ne!(h.view_slots(&r).unwrap().0[8], 0, "descriptor changed");
    h.check_view(&r).unwrap();
    // Unmapping the table itself drops it.
    h.unmapped(0x10000..0x10001);
    assert_eq!(h.table_count(), 0);
}

#[test]
fn idle_tables_leave_or_move() {
    let m = mem(0x10000, 4096);
    let mut h = mirror();
    let small = req(0x10000, 16);
    h.acquire(&small, &m).unwrap();
    h.begin_draw();
    h.suspend_point();
    assert_eq!(h.table_count(), 1);
    h.suspend_point();
    assert_eq!(h.table_count(), 0, "small table idle one frame");
    // Large table (>= 64 KiB): moves to a new base of the same size after idling.
    m.set_slot(0x10000, 0, desc(0x100, 2));
    let big = req(0x10000, 2048);
    h.acquire(&big, &m).unwrap();
    h.begin_draw();
    h.suspend_point();
    h.suspend_point();
    assert_eq!(h.table_count(), 1);
    let moved = ImageHeapRequest {
        base: 0x10000 + 2048 * 32 - 2048 * 32 + 64,
        ..big
    };
    // base must be inside the fake memory: shift by 64 bytes (two slots).
    let a = h.acquire(&moved, &m).unwrap();
    assert_eq!(h.table_count(), 1, "moved, not created");
    assert_eq!(h.counters.memories_moved, 1);
    // The view kept its kinds from the old base (history), though the new table has none.
    assert_eq!(a.kinds.len(), 1);
}

#[test]
fn malformed_requests_are_refused() {
    let m = mem(0x10000, 16);
    let mut h = mirror();
    let r = req(0x10000, 16);
    for bad in [
        ImageHeapRequest { step: 0, ..r },
        ImageHeapRequest { count: 0, ..r },
        ImageHeapRequest { base: 0x10002, ..r },
        ImageHeapRequest { root_key: 3, ..r },
        ImageHeapRequest { base: 0x90000, ..r },
    ] {
        assert!(h.acquire(&bad, &m).is_none());
    }
}

/// Random edits, replacements and unmaps against the reference semantics (`check_view`).
#[test]
fn random_edits_keep_reference_semantics() {
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % n
    };
    let slots = 256usize;
    let m = mem(0x10000, slots);
    let mut h = Mirror::new(Box::new(Fake), Box::new(FakeSlots::default()), 512);
    let reqs = [
        req(0x10000, slots as u64),
        ImageHeapRequest {
            first: 32,
            count: 7,
            ..req(0x10000, slots as u64)
        },
        ImageHeapRequest {
            step: 64,
            root_key: ROOT | (1 << 10),
            ..req(0x10000, slots as u64)
        },
    ];
    for batch in 1..400u64 {
        h.begin_batch(batch);
        for _ in 0..rnd(6) {
            let s = rnd(slots as u64) as usize;
            let d = if rnd(5) == 0 {
                [0; 8]
            } else {
                desc(0x100 * (1 + rnd(40) as u32), rnd(4) as u32)
            };
            m.set_slot(0x10000, s, d);
            let a = 0x10000 + s as u64 * 32;
            h.apply_written(a..a + 32, &m).unwrap();
        }
        if rnd(10) == 0 {
            let a = (0x100 * (1 + rnd(40))) << 8;
            h.memory_replaced(a..a + 1);
        }
        h.begin_draw();
        for r in &reqs {
            if rnd(3) != 0 {
                h.acquire(r, &m).unwrap();
                h.check_view(r)
                    .unwrap_or_else(|e| panic!("batch {batch}: {e}"));
            }
        }
        let p = h.finish_batch();
        for n in &p.new_elements {
            let a = n.key.address();
            h.set_texture(
                n.index,
                Some(TextureInfo {
                    range: a..a + 256,
                    bytes: 256,
                }),
            );
        }
        if batch > 2 {
            h.gpu_completed(batch - 2);
        }
        if batch % 50 == 0 {
            h.suspend_point();
        }
    }
    assert_eq!(h.counters.capacity_failures, 0);
    assert!(h.counters.elements_released > 0);
}

#[test]
fn level_edits_at_the_same_address_ask_for_a_reread() {
    let m = mem(0x10000, 8);
    m.set_slot(0x10000, 2, desc(0x700, 0));
    let mut h = mirror();
    let r = req(0x10000, 8);
    h.acquire(&r, &m).unwrap();
    for n in &h.finish_batch().new_elements {
        let a = n.key.address();
        h.set_texture(
            n.index,
            Some(TextureInfo {
                range: a..a + 0x400,
                bytes: 0x400,
            }),
        );
    }
    // K6 A1: BASE_LEVEL lowered in place, same base address.
    let mut d = desc(0x700, 0);
    d[3] = 1 << 12;
    m.set_slot(0x10000, 2, d);
    h.apply_written(0x10040..0x10060, &m);
    h.begin_draw();
    h.acquire(&r, &m).unwrap();
    let p = h.finish_batch();
    assert_eq!(p.reread, vec![0x70000..0x70400]);
    // A different address is a new texture, not a reread.
    m.set_slot(0x10000, 2, desc(0x800, 0));
    h.apply_written(0x10040..0x10060, &m);
    h.acquire(&r, &m).unwrap();
    assert!(h.finish_batch().reread.is_empty());
}
