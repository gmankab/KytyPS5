//! Saves the planner INPUT of real frames to a stream file, so the PLAN stage can be replayed
//! and profiled offline (`plan_replay <file>`, `plan_bench`) without the resolve stage.
//!
//! A copy of `psvi_chainprobe::probe`'s loop (scan, resolve, backend plan adapter, host-only
//! marking per frame); the planner is not run here. Needs a build against the translator
//! library (`KYTY_SHADER_LIB_DIR`, `KYTY_SHADER_INCLUDE_DIR`).
//!
//! Usage: `PSVI_CAPTURE=<capture dir> PSVI_SHADER_STORE=<store dir> real_dump <out file>
//! [--frames N]`. Keep the output outside git (it is derived from a capture).

use psvi_backend::plan_adapter::PlanAdapter;
use psvi_ir::plan::input::PlanInput;
use psvi_ir::resolved::ResolvedSegment;
use psvi_ir::{Op, SegmentOutput};
use psvi_plan::codec;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let Some(out_path) = a.get(1).filter(|s| !s.starts_with("--")) else {
        eprintln!(
            "usage: real_dump <out file> [--frames N]  (env PSVI_CAPTURE, PSVI_SHADER_STORE)"
        );
        std::process::exit(2);
    };
    let max_frames: Option<usize> = a
        .iter()
        .position(|x| x == "--frames")
        .and_then(|i| a.get(i + 1))
        .and_then(|s| s.parse().ok());
    let (Some(cap), Some(store)) = (
        std::env::var_os("PSVI_CAPTURE"),
        std::env::var_os("PSVI_SHADER_STORE"),
    ) else {
        eprintln!("set PSVI_CAPTURE and PSVI_SHADER_STORE");
        std::process::exit(2);
    };
    if !psvi_shader::available() {
        eprintln!("psvi-shader built against the stub (set KYTY_SHADER_LIB_DIR)");
        std::process::exit(2);
    }
    let _ = psvi_shader::init(false, true);
    let cap = psvi_capture::Capture::open(std::path::Path::new(&cap)).expect("capture");
    let frames = dump(&cap, std::path::Path::new(&store), max_frames);
    for (i, f) in frames.iter().enumerate() {
        eprintln!(
            "frame {i}: {} ops, {} accesses, {} targets",
            f.ops.len(),
            f.accesses.len(),
            f.targets.len()
        );
    }
    std::fs::write(out_path, codec::encode_stream(&frames).expect("encode")).expect("write");
    eprintln!("wrote {} frames to {out_path}", frames.len());
}

fn dump(
    cap: &psvi_capture::Capture,
    store: &std::path::Path,
    max: Option<usize>,
) -> Vec<PlanInput> {
    let events = psvi_scan::capture::intake_events(cap).expect("intake events");
    let mut segs: Vec<SegmentOutput> = Vec::new();
    let ro = psvi_scan::capture::RunOptions {
        scan: psvi_scan::ScanConfig::production(),
        ..Default::default()
    };
    psvi_scan::capture::run_capture(cap, &ro, |_, out| segs.push(out.clone())).expect("scan");
    let programs = psvi_resolve::programs::Programs::open(store).expect("store");
    let host = psvi_resolve::derive::HostConfig {
        cpu_reads_thread_dimension_args: true,
        ..programs.capture_host()
    };
    let mut stage = psvi_resolve::stage::ResolveStage::new(&programs, host).expect("stage");
    let registry = psvi_resolve::run::Registry::from_capture(cap);
    for m in registry.maps.values() {
        stage.register_shader(*m);
    }
    let call_of = |s: &SegmentOutput| {
        events
            .get(s.segment.event_seq as usize)
            .map_or(0, |e| e.origin)
    };
    let first = segs.first().map_or(0, call_of);
    let mut map = psvi_guestmap::GuestMap::new(cap, first).expect("guest map");
    let _ = psvi_shader::install_walker_fault_handler();
    let mut adapter = PlanAdapter::new();
    let mut input = PlanInput::default();
    let mut rseg = ResolvedSegment::default();
    let mut cur: Option<u32> = None;
    let mut frames = Vec::new();
    let mut index = 0u32;
    'segments: for s in &segs {
        let call = call_of(s);
        if call > map.ordinal() {
            let pages = map.advance(call).expect("advance");
            stage.cpu_wrote(&pages);
        }
        stage.add_segment(s);
        rseg.begin(s);
        for (i, (op, id)) in s.ops.iter().zip(s.op_ids()).enumerate() {
            if cur.is_some_and(|f| f != id.frame) {
                adapter.append(&rseg, &mut input);
                rseg.begin(s);
                adapter.mark_host_only(&mut input);
                frames.push(std::mem::take(&mut input));
                if max.is_some_and(|m| frames.len() >= m) {
                    break 'segments;
                }
            }
            cur = Some(id.frame);
            if rseg.push_scan_op_id(s, i, id) {
                continue;
            }
            let (snapshot, r) = match op {
                Op::Draw(d) => (d.snapshot, d.user_data),
                Op::Dispatch(d) => (d.snapshot, d.user_data),
                _ => continue,
            };
            let us = r.start as usize;
            let ud = s.user_data.get(us..us + r.total() as usize).unwrap_or(&[]);
            let inp = psvi_resolve::stage::OpInput {
                index,
                queue: s.segment.queue,
                op,
                snapshot,
                user_data: ud,
                counts: r.counts,
            };
            index += 1;
            let reader = psvi_resolve::resolve::MapReader(&map);
            let load = |a| map.guard_load(a);
            let out = psvi_shader::WalkerGuard::scoped(map.guard_counts(), &load, || {
                stage.resolve_op(&reader, &inp)
            })
            .expect("resolve");
            match (&out.op, &out.segment) {
                (Some(_), Some(seg)) if !seg.ops.is_empty() => {
                    let mut o = seg.ops[0];
                    o.id = id;
                    psvi_resolve::merge::append_op(&mut rseg, seg, &o);
                }
                (Some(o), _) => psvi_chainprobe::push_legacy_op(&mut rseg, id, op, o),
                (None, _) => {}
            }
        }
        adapter.append(&rseg, &mut input);
        rseg.begin(s);
    }
    if max.is_none_or(|m| frames.len() < m) && cur.is_some() && !input.ops.is_empty() {
        adapter.mark_host_only(&mut input);
        frames.push(input);
    }
    frames
}
