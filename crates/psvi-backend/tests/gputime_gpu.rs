//! The render device's per-unit GPU timer on a device: node stamps written into a unit's pool
//! are read only after the timeline passed the unit's value (never before, never blocking),
//! reach the reporter as per-category and per-program time, and the pool is reused.
//!
//! lavapipe (`VK_DRIVER_FILES=.../lvp_icd.json`) or a real GPU with `PSVI_ALLOW_REAL_GPU=1`;
//! skipped when neither gives a device with usable timestamps.
#![cfg(feature = "render")]

use std::time::Duration;

use psvi_backend::render::gputime::UnitTimer;
use psvi_gputime::Category;
use psvi_vk::{Batch, Buffer, BufferDesc, CommandPool, Context, ContextConfig, DevicePolicy, MemoryClass, vk};

const PROG_DISPATCH: u64 = 0x1111_2222_3333_4444;
const PROG_DRAW: u64 = 0x5555_6666_7777_8888;

fn context() -> Option<Context> {
    match Context::new(&ContextConfig {
        app_name: "psvi-backend-gputime".into(),
        policy: DevicePolicy::RealGpuIfAllowed,
        validation: false,
        print_validation: false,
        sync_validation: false,
    }) {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("SKIP: no device ({e}); lavapipe or PSVI_ALLOW_REAL_GPU=1");
            None
        }
    }
}

/// Records two "nodes" (a fill each) with the record stage's stamp layout (slots 2n, 2n+1)
/// and submits them; returns the timeline value.
fn unit(ctx: &Context, cmd: &mut CommandPool, pool: &psvi_vk::TimestampPool, buf: &Buffer) -> u64 {
    let mut r = cmd.begin_primary().unwrap();
    for node in 0..2u32 {
        r.write_timestamp(pool, 2 * node, vk::PipelineStageFlags2::TOP_OF_PIPE).unwrap();
        r.fill_buffer(buf, 0, 16 << 20, node).unwrap();
        r.write_timestamp(pool, 2 * node + 1, vk::PipelineStageFlags2::BOTTOM_OF_PIPE).unwrap();
    }
    let list = r.finish().unwrap();
    ctx.queue().submit(Batch::new().with(list)).unwrap()
}

#[test]
fn unit_times_read_after_completion_only() {
    let Some(ctx) = context() else { return };
    let Some(mut timer) = UnitTimer::new(&ctx) else {
        eprintln!("SKIP: timestamps not usable on this device");
        return;
    };
    let mut cmd = CommandPool::new(&ctx, "gputime-test").unwrap();
    let buf = Buffer::new(
        &ctx,
        &BufferDesc {
            name: "gputime-test",
            size: 16 << 20,
            usage: vk::BufferUsageFlags::TRANSFER_DST,
            class: MemoryClass::GpuOnly,
        },
    )
    .unwrap();
    let nodes = vec![(Category::GuestDispatch, PROG_DISPATCH), (Category::GuestDraw, PROG_DRAW)];

    for round in 0..3 {
        let pool = timer.pool_for(&ctx, nodes.len()).unwrap();
        assert!(pool.capacity() >= 4);
        let v = unit(&ctx, &mut cmd, &pool, &buf);
        timer.submitted(v, pool, nodes.clone());
        assert_eq!(timer.pending(), 1);
        // A value before the unit's: nothing is read (the unit may still run).
        assert_eq!(timer.poll(v - 1), 0, "round {round}: read before its value completed");
        assert_eq!(timer.pending(), 1);
        ctx.queue().wait(v, Some(Duration::from_secs(20))).unwrap();
        let done = ctx.queue().timeline().completed().unwrap();
        assert_eq!(timer.poll(done), 1, "round {round}");
        assert_eq!(timer.pending(), 0);
    }
    assert_eq!(timer.units_read, 3);
    assert_eq!(timer.unreadable, 0);

    let report = timer.report(1.0, 3, 1.0);
    eprintln!("{report}");
    assert!(report.contains("[gpu-time]"), "{report}");
    assert!(report.contains("[gpu-time-cat]"), "{report}");
    // One region per node and frame, one span per unit.
    let cat: String = report.lines().filter(|l| l.starts_with("[gpu-time-cat]")).collect();
    assert!(cat.contains("guest_disp=") && cat.contains("guest_disp=0.") , "{report}");
    for name in ["guest_draw", "guest_disp"] {
        let field = cat.split_whitespace().find(|f| f.starts_with(&format!("{name}="))).unwrap();
        assert!(field.ends_with("/1"), "{name}: {field}");
    }
    assert!(report.contains("main=") && report.contains("/1.0buf"), "{report}");
    // Program attribution: both hashes appear in the top list.
    let top: String = report.lines().filter(|l| l.starts_with("[gpu-time-top]")).collect();
    assert!(top.contains(&format!("{PROG_DISPATCH:016x}")), "{report}");
    assert!(top.contains(&format!("{PROG_DRAW:016x}")), "{report}");
}
