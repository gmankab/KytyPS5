//! Device side on lavapipe with validation (`VK_DRIVER_FILES` = the lavapipe ICD; skips
//! otherwise): set 1 creation, slot words uploaded per batch into the arena and read by a shader
//! through the view's device address, ordered across batches, keys past the table clamped to
//! the trailing null slot, retirement after completion.

use std::cell::RefCell;

use psvi_imageheap::check::{self, Sample};
use psvi_imageheap::mirror::{Classifier, ELEMENT_MASK, KIND_SHIFT, Mirror, TableSource};
use psvi_imageheap::{GpuHeap, HeapConfig, NewElement, Resolved, TextureSource, Unresolved};
use psvi_shader::{Descriptor, HEAP_ROOT_VALID, ImageHeapRequest};
use psvi_vk::{Context, ContextConfig, DevicePolicy};

struct Fake;
impl Classifier for Fake {
    fn kind(&self, _root: u32, d: &mut Descriptor) -> u32 {
        if d.dwords[0] == 0 {
            d.dwords = [0; 8];
            0
        } else {
            1 + (d.dwords[7] & 1)
        }
    }
}

struct Mem(RefCell<Vec<u32>>);
const BASE: u64 = 0x4000_0000;
impl TableSource for Mem {
    fn mapped(&self, a: u64, n: u64) -> bool {
        a >= BASE && a + n <= BASE + self.0.borrow().len() as u64 * 4
    }
    fn read(&self, a: u64, out: &mut [u32]) -> bool {
        if !self.mapped(a, out.len() as u64 * 4) {
            return false;
        }
        let o = ((a - BASE) / 4) as usize;
        out.copy_from_slice(&self.0.borrow()[o..o + out.len()]);
        true
    }
}

/// Elements resolve to the null image (no textures needed for slot-word checks).
struct NoTextures;
impl TextureSource for NoTextures {
    fn resolve(&self, _e: &NewElement) -> Result<Resolved, Unresolved> {
        Err(Unresolved::Permanent("no textures in this test".into()))
    }
}

fn ctx() -> Option<Context> {
    let icd = std::env::var("VK_DRIVER_FILES").unwrap_or_default();
    if !icd.contains("lvp_icd") || psvi_imageheap::HEAP_SAMPLE_SPV.is_empty() {
        eprintln!("SKIP: set VK_DRIVER_FILES to the lavapipe ICD (and install glslc)");
        return None;
    }
    Some(
        Context::new(&ContextConfig {
            app_name: "psvi-imageheap-test".into(),
            policy: DevicePolicy::CpuOnly,
            validation: true,
            print_validation: true,
            sync_validation: false,
        })
        .expect("lavapipe context"),
    )
}

#[test]
fn slot_words_reach_the_shader_in_batch_order() {
    let Some(ctx) = ctx() else { return };
    let (mut heap, arena) = GpuHeap::new(
        &ctx,
        HeapConfig {
            capacity: 4096,
            arena_bytes: 1 << 20,
        },
    )
    .unwrap();
    let mut m = Mirror::new(Box::new(Fake), Box::new(arena), heap.capacity());
    let slots = 64usize;
    let mem = Mem(RefCell::new(vec![0; slots * 8]));
    let set = |s: usize, a: u32, k: u32| {
        let mut w = mem.0.borrow_mut();
        w[s * 8] = a;
        w[s * 8 + 7] = k;
    };
    for s in 0..slots {
        if s % 3 != 0 {
            set(s, 0x100 + s as u32, (s % 2) as u32);
        }
    }
    let r = ImageHeapRequest {
        base: BASE,
        size: slots as u64 * 32,
        step: 32,
        first: 0,
        count: slots as u64,
        root_image: 0,
        root_key: HEAP_ROOT_VALID | 3,
    };
    let samples: Vec<Sample> = (0..slots as u32 + 4)
        .map(|s| Sample {
            key: s * 32,
            cls: 5,
            ..Default::default()
        })
        .collect();
    let mut ids = Vec::new();
    for batch in 1..=3u64 {
        m.begin_batch(batch);
        if batch == 2 {
            set(4, 0x999, 1); // edit in place: slot 4 moves to a new element
            set(5, 0, 0); // cleared: null
            m.apply_written(BASE + 4 * 32..BASE + 6 * 32, &mem).unwrap();
        }
        m.begin_draw();
        let a = m.acquire(&r, &mem).unwrap();
        let p = m.finish_batch();
        heap.prepare(&p, &mut m, &NoTextures);
        let out = check::run(&ctx, &heap, a.slots, a.slot_count, &samples, |rec| {
            heap.record(&ctx, &p, rec).map(|_| ())
        })
        .unwrap();
        let (cpu, _) = m.view_slots(&r).unwrap();
        for (i, s) in samples.iter().enumerate() {
            let d = (s.key / 4).min(a.slot_count) as usize;
            assert_eq!(out[i][0], cpu[d], "batch {batch} key {}", s.key);
            assert_eq!(out[i][1], cpu[d] & ELEMENT_MASK);
            assert_eq!(out[i][2], cpu[d] >> KIND_SHIFT);
        }
        // Keys past the table read the trailing null slot.
        assert_eq!(out[slots + 3][0], 0);
        ids.push(out[4][1]);
        if batch == 2 {
            assert_eq!(p.released.len(), 2, "slot 4's and 5's old elements");
            assert_eq!(out[5][0], 0);
            assert_ne!(ids[0], ids[1]);
        }
        heap.gpu_completed(batch, &mut m);
    }
    assert_eq!(
        heap.upload_counters().0,
        2,
        "a full first upload, then one changed range"
    );
    let v = ctx.validation();
    assert_eq!(v.error_count(), 0, "validation: {:#?}", v.messages());
}
