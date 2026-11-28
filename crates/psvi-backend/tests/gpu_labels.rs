//! The label table driven by a real queue timeline, on lavapipe only (moved here from psvi-vk
//! with the glue). Run with
//! `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p psvi-backend --features gpu --test gpu_labels`.
//! Without that variable the test skips and no Vulkan instance is created.

#![cfg(feature = "gpu")]
#![allow(deprecated)] // TODO(contract): move to psvi_host::GuestSync + LabelTable::run_completion_host

use psvi_backend::gpu_sync::{TimelineCompletion, submit_with_labels};
use psvi_sync::{GuestSyncSink, LabelTable, LabelTableConfig, LabelWrite};
use psvi_vk::{
    Batch, Buffer, BufferDesc, CommandPool, Context, ContextConfig, DevicePolicy, MemoryClass,
    MemoryDependency, vk,
};
use std::sync::{Arc, Mutex};

/// A lavapipe context with validation, or `None` (skip) unless `VK_DRIVER_FILES` names the
/// lavapipe ICD, so the real GPU driver is never loaded.
fn lavapipe(test: &str) -> Option<Context> {
    let icd = std::env::var("VK_DRIVER_FILES").unwrap_or_default();
    if !icd.contains("lvp_icd") {
        eprintln!("SKIP {test}: set VK_DRIVER_FILES to the lavapipe ICD to run GPU tests");
        return None;
    }
    assert!(
        std::env::var("PSVI_ALLOW_REAL_GPU").is_err(),
        "tests must never run with PSVI_ALLOW_REAL_GPU"
    );
    let ctx = Context::new(&ContextConfig {
        app_name: format!("psvi-backend-test-{test}"),
        policy: DevicePolicy::CpuOnly,
        validation: true,
        print_validation: true,
        sync_validation: true,
    })
    .expect("context on lavapipe");
    assert!(ctx.caps().is_cpu, "selected device must be a CPU device");
    Some(ctx)
}

const COPY_AFTER_COPY: MemoryDependency = MemoryDependency {
    src_stage: vk::PipelineStageFlags2::ALL_TRANSFER,
    src_access: vk::AccessFlags2::TRANSFER_WRITE,
    dst_stage: vk::PipelineStageFlags2::ALL_TRANSFER,
    dst_access: vk::AccessFlags2::TRANSFER_WRITE,
};

struct RecordingSink(Arc<Mutex<Vec<(u64, u64)>>>);
impl GuestSyncSink for RecordingSink {
    fn write_label(&mut self, a: u64, v: u64) {
        self.0.lock().unwrap().push((a, v));
    }
}

#[test]
fn timeline_driven_label_writes_wake_parked_waiters() {
    let Some(ctx) = lavapipe("labels") else {
        return;
    };
    const LABEL: u64 = 0x1000;
    let table = Arc::new(LabelTable::new(LabelTableConfig::default()));
    let writes = Arc::new(Mutex::new(Vec::new()));
    let work = Buffer::new(
        &ctx,
        &BufferDesc {
            name: "work",
            size: 1 << 16,
            usage: vk::BufferUsageFlags::TRANSFER_DST,
            class: MemoryClass::GpuOnly,
        },
    )
    .unwrap();
    std::thread::scope(|s| {
        let timeline = TimelineCompletion(Arc::clone(ctx.queue().timeline()));
        let (t2, w2) = (Arc::clone(&table), Arc::clone(&writes));
        let completer = s.spawn(move || t2.run_completion(&timeline, &mut RecordingSink(w2)));
        let waiters: Vec<_> = [1u64, 10, 50, 99, 100]
            .into_iter()
            .map(|target| {
                let t = Arc::clone(&table);
                s.spawn(move || (target, t.wait_label(LABEL, target)))
            })
            .collect();
        let mut pool = CommandPool::new(&ctx, "labels").unwrap();
        for i in 1..=100u64 {
            let mut r = pool.begin_primary().unwrap();
            r.memory_barrier(COPY_AFTER_COPY);
            r.fill_buffer(&work, 0, 1 << 16, i as u32).unwrap();
            let list = r.finish().unwrap();
            submit_with_labels(
                ctx.queue(),
                Batch::new().with(list),
                &[LabelWrite {
                    address: LABEL,
                    value: i,
                }],
                &table,
            )
            .unwrap();
        }
        for w in waiters {
            let (target, got) = w.join().unwrap();
            let got = got.unwrap();
            assert!(psvi_sync::label_reached(got, target), "{got} < {target}");
        }
        table.shutdown();
        completer.join().unwrap().unwrap();
    });
    let w = writes.lock().unwrap();
    assert!(
        w.windows(2).all(|p| p[0].1 < p[1].1),
        "label writes must be strictly increasing"
    );
    assert_eq!(w.last(), Some(&(LABEL, 100)));
    let st = table.stats();
    assert_eq!(st.scheduled, 100);
    assert_eq!(st.written + st.coalesced, 100);
    let v = ctx.validation();
    assert_eq!(v.error_count(), 0, "validation errors: {:#?}", v.messages());
}
