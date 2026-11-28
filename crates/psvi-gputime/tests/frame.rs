//! A synthetic frame on lavapipe: regions recorded by "the record stage", resolved after the
//! timeline reports the batch done, aggregated per window, reported in the reference line
//! formats, and summarised by the reference's own `gtsum.py`.
//!
//! The GPU work is buffer fills and copies; the times are lavapipe's, not GPU numbers. What is
//! checked is structure: every buffer's regions add up to its span, attribution to categories
//! and programs (hashes only), counts per frame, the off-window classification, and that
//! `gtsum.py` (path from `PSVI_GTSUM`, skipped when unset) reproduces the aggregates.

use std::collections::HashMap;
use std::process::Command;
use std::time::Duration;

use psvi_gputime::model::{CATEGORY_COUNT, Program, top_programs};
use psvi_gputime::{BufferKind, Category, GpuTimer, ResolvedBuffer};
use psvi_vk::{
    Batch, Buffer, BufferDesc, CommandPool, Context, ContextConfig, DevicePolicy, MemoryClass,
    MemoryDependency, vk,
};

const PROG_A: u64 = 0x1111_2222_3333_4444;
const PROG_B: u64 = 0x5555_6666_7777_8888;
const PROG_C: u64 = 0x9999_aaaa_bbbb_cccc;

fn gpu_context() -> Option<Context> {
    let icd = std::env::var("VK_DRIVER_FILES").unwrap_or_default();
    if !icd.contains("lvp_icd") {
        eprintln!("SKIP: set VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json (lavapipe only)");
        return None;
    }
    assert!(std::env::var("PSVI_ALLOW_REAL_GPU").is_err());
    let ctx = Context::new(&ContextConfig {
        app_name: "psvi-gputime-test".into(),
        policy: DevicePolicy::CpuOnly,
        validation: true,
        print_validation: true,
        sync_validation: false,
    })
    .expect("lavapipe context");
    assert!(ctx.caps().is_cpu);
    Some(ctx)
}

fn buffer(ctx: &Context, name: &str, size: u64) -> Buffer {
    Buffer::new(
        ctx,
        &BufferDesc {
            name,
            size,
            usage: vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            class: MemoryClass::GpuOnly,
        },
    )
    .unwrap()
}

fn barrier() -> MemoryDependency {
    MemoryDependency {
        src_stage: vk::PipelineStageFlags2::ALL_TRANSFER,
        src_access: vk::AccessFlags2::TRANSFER_WRITE,
        dst_stage: vk::PipelineStageFlags2::ALL_TRANSFER,
        dst_access: vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
    }
}

/// Records and submits one frame: a main buffer (upload, clear, three dispatches of two
/// programs, a draw, barriers) and a detached readback buffer. Returns the batch value.
fn frame(
    ctx: &Context,
    pool: &mut CommandPool,
    timer: &mut GpuTimer,
    a: &Buffer,
    b: &Buffer,
) -> u64 {
    const MB: u64 = 1 << 20;
    let mut r = pool.begin_primary().unwrap();
    let mut main = timer
        .begin(ctx, &mut r, BufferKind::Main)
        .unwrap()
        .expect("pool");
    main.region(&mut r, Category::Upload, 0, |r| {
        r.copy_buffer(a, 0, b, 0, 4 * MB).unwrap()
    })
    .unwrap();
    r.memory_barrier(barrier());
    main.region(&mut r, Category::Clear, 0, |r| {
        r.fill_buffer(a, 0, 4 * MB, 0).unwrap()
    })
    .unwrap();
    r.memory_barrier(barrier());
    for (cat, hash, size) in [
        (Category::GuestDispatch, PROG_A, 8 * MB),
        (Category::GuestDispatch, PROG_B, 2 * MB),
        (Category::GuestDraw, PROG_C, MB),
        (Category::GuestDispatch, PROG_A, 8 * MB),
    ] {
        main.region(&mut r, cat, hash, |r| {
            r.fill_buffer(b, 0, size, 0x3f80_0000).unwrap()
        })
        .unwrap();
        r.memory_barrier(barrier());
    }
    let main = main.end(&mut r).unwrap();
    let list = r.finish().unwrap();
    let mut r2 = pool.begin_primary().unwrap();
    let mut det = timer
        .begin(ctx, &mut r2, BufferKind::Detached)
        .unwrap()
        .expect("pool");
    det.mark(&mut r2, Category::Readback, 0).unwrap();
    r2.copy_buffer(b, 0, a, 0, 2 * MB).unwrap();
    let det = det.end(&mut r2).unwrap();
    let list2 = r2.finish().unwrap();
    let v = ctx
        .queue()
        .submit(Batch::new().with(list).with(list2))
        .unwrap();
    timer.submitted(main, v);
    timer.submitted(det, v);
    v
}

/// Per window: frames, category ticks, region counts, programs (independent of the reporter).
#[derive(Default)]
struct Expect {
    frames: u64,
    cat_ticks: [u64; CATEGORY_COUNT],
    cat_ops: [u64; CATEGORY_COUNT],
    programs: HashMap<u64, Program>,
}

fn account(e: &mut Expect, b: &ResolvedBuffer) {
    for i in 0..b.ticks.len() - 1 {
        let d = b.ticks[i + 1] - b.ticks[i];
        let c = b.ops[i].category as usize;
        e.cat_ticks[c] += d;
        if i != 0 {
            e.cat_ops[c] += 1;
        }
        if b.ops[i].category.is_guest() {
            let p = e.programs.entry(b.ops[i].hash).or_default();
            p.ticks += d;
            p.count += 1;
            p.draw = b.ops[i].category == Category::GuestDraw;
        }
    }
}

#[test]
fn synthetic_frame_structure_and_gtsum() {
    let Some(ctx) = gpu_context() else { return };
    let mut pool = CommandPool::new(&ctx, "gputime").unwrap();
    let mut timer = GpuTimer::new(&ctx, 256, 16).unwrap();
    let a = buffer(&ctx, "a", 8 << 20);
    let b = buffer(&ctx, "b", 8 << 20);
    let period = timer.period_ns();
    let mut log = String::new();
    let mut windows: Vec<Expect> = Vec::new();
    // Four windows with marks on (t = 75..90), then one with marks off (t = 95).
    for (wi, t) in [75.0, 80.0, 85.0, 90.0, 95.0].into_iter().enumerate() {
        let marks = wi < 4;
        timer.set_marks(marks);
        let mut e = Expect {
            frames: 3,
            ..Default::default()
        };
        for _ in 0..3 {
            let v = frame(&ctx, &mut pool, &mut timer, &a, &b);
            // Nothing is read before the timeline says the batch is done.
            assert!(timer.collect(v - 1).unwrap().is_empty());
            ctx.queue().wait(v, Some(Duration::from_secs(30))).unwrap();
            let done = timer
                .collect(ctx.queue().timeline().completed().unwrap())
                .unwrap();
            assert_eq!(done.len(), 2);
            assert_eq!(timer.pending(), 0);
            for buf in &done {
                // Regions add up to the buffer's span exactly.
                let span = buf.ticks.last().unwrap() - buf.ticks[0];
                let sum: u64 = buf.ticks.windows(2).map(|w| w[1] - w[0]).sum();
                assert_eq!(sum, span);
                assert!(
                    buf.ticks.windows(2).all(|w| w[1] >= w[0]),
                    "stamps in order"
                );
                if marks && buf.kind == BufferKind::Main {
                    // begin, 6 regions each followed by a return to emu_other, end.
                    assert_eq!(buf.ops.len(), 1 + 6 * 2 + 1);
                } else if buf.kind == BufferKind::Main {
                    assert_eq!(buf.ops.len(), 2, "marks off: start and end only");
                }
                account(&mut e, buf);
            }
        }
        if marks {
            assert_eq!(e.cat_ops[Category::GuestDispatch as usize], 9);
            assert_eq!(e.cat_ops[Category::GuestDraw as usize], 3);
            assert_eq!(e.cat_ops[Category::Upload as usize], 3);
            assert_eq!(e.cat_ops[Category::Clear as usize], 3);
            assert_eq!(
                e.cat_ops[Category::Readback as usize],
                0,
                "detached buffers open with readback"
            );
            assert_eq!(e.programs[&PROG_A].count, 6);
            assert_eq!(e.programs[&PROG_B].count, 3);
            assert!(e.programs[&PROG_C].draw);
        }
        let w = timer.reporter().window().clone();
        assert_eq!(w.category_ticks, e.cat_ticks);
        assert_eq!(w.category_ops, e.cat_ops);
        assert_eq!(w.kind_buffers, [3, 3, 0]);
        log += &timer.report(5.0, 3, t);
        windows.push(e);
    }
    let v = ctx.validation();
    assert_eq!(v.error_count(), 0, "validation errors: {:#?}", v.messages());
    eprintln!("{log}");
    assert!(log.contains("[gpu-time] t=95 secs=5.0 frames=3 frame_ms=1666.67 ops=off"));
    assert!(log.contains("[gpu-time-total] t=90 frames=12"));
    assert!(
        !log.contains("[gpu-time-total] t=95"),
        "off windows are not in the totals"
    );

    let Some(gtsum) = std::env::var_os("PSVI_GTSUM").filter(|s| !s.is_empty()) else {
        eprintln!("SKIP gtsum part: PSVI_GTSUM (path of the reference gtsum.py) is unset");
        return;
    };
    let dir = std::env::temp_dir().join(format!("psvi-gputime-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("out.txt"), &log).unwrap();
    let o = Command::new("python3")
        .arg("-I")
        .arg(&gtsum)
        .arg(&dir)
        .arg("70")
        .output()
        .expect("python3");
    let out = String::from_utf8(o.stdout).unwrap();
    eprintln!("{out}{}", String::from_utf8_lossy(&o.stderr));
    assert!(o.status.success());
    assert!(out.contains("== ops=off: 1 windows t=95..95, 3 frames in 5 s"));
    assert!(out.contains(
        "== ops=on: 4 windows t=75..90, 12 frames in 20 s -> frame time 1666.7 ms (0.6 fps)"
    ));

    // Expected frame-weighted aggregates over the four on-windows.
    let on = &windows[..4];
    let frames: u64 = on.iter().map(|e| e.frames).sum();
    let ms = |ticks: u64| ticks as f64 * period / 1e6 / frames as f64;
    let mut cat_lines = 0;
    for line in out.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        // "     guest_disp      12.34 ms/f  56.7%  regions     3.0/f"
        if f.len() == 6 && f[2] == "ms/f" && f[4] == "regions" {
            let c = Category::ALL
                .iter()
                .find(|c| c.name() == f[0])
                .expect("category name");
            let want_ms = ms(on.iter().map(|e| e.cat_ticks[*c as usize]).sum());
            let got_ms: f64 = f[1].parse().unwrap();
            // gtsum re-weights the 2-decimal per-window values: allow their rounding.
            assert!(
                (got_ms - want_ms).abs() <= 0.011,
                "{line}: want {want_ms:.3}"
            );
            let want_n =
                on.iter().map(|e| e.cat_ops[*c as usize]).sum::<u64>() as f64 / frames as f64;
            let got_n: f64 = f[5].trim_end_matches("/f").parse().unwrap();
            assert!((got_n - want_n).abs() < 0.051, "{line}");
            cat_lines += 1;
        }
    }
    assert_eq!(cat_lines, CATEGORY_COUNT, "gtsum lists every category");
    let mut all = HashMap::new();
    for e in on {
        for (h, p) in &e.programs {
            let q: &mut Program = all.entry(*h).or_default();
            q.ticks += p.ticks;
            q.count += p.count;
            q.draw = p.draw;
        }
    }
    let mut top_lines = 0;
    for (h, p) in top_programs(&all, 15) {
        let hex = format!("{h:016x}");
        let line = out
            .lines()
            .find(|l| l.trim_start().starts_with(&hex))
            .expect("program in gtsum top list");
        let f: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(f[1], if p.draw { "draw" } else { "disp" });
        let got_ms: f64 = f[2].parse().unwrap();
        assert!((got_ms - ms(p.ticks)).abs() <= 0.011, "{line}");
        let got_n: f64 = line
            .split("n=")
            .nth(1)
            .unwrap()
            .trim_start()
            .split('/')
            .next()
            .unwrap()
            .parse()
            .unwrap();
        assert!(
            (got_n - p.count as f64 / frames as f64).abs() < 0.051,
            "{line}"
        );
        assert_eq!(
            f.last(),
            Some(&"?"),
            "no names without a run-time name table"
        );
        top_lines += 1;
    }
    assert_eq!(top_lines, 3);
}
