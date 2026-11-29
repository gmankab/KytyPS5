//! Long-lived planner hygiene (the live path keeps one planner for hours and reuses ids).
//!
//! - `long_run synth <frames> [--check K] [--batch K]`: synthetic frames (`synth_frame`, a new
//!   random frame each time) with id churn: before every frame 64 texture ids are retired and
//!   defined again (reuse), and 16 ids of a rotating window are retired for good while 16 new
//!   ones appear. Prints, per window of 200 frames, ns per op, the planner's carried state
//!   (`Planner::footprint`) and the process RSS. `--check K`: the checker follows the first K
//!   frames. `--batch K`: every frame is planned in inputs of about K ops (per-batch planning).
//! - `long_run real <rounds>`: the frames of `PSVI_PLAN_STREAMS` planned again and again by one
//!   planner (state and ids carry over, as for a title that repeats the same frame).

use psvi_plan::model::*;
use psvi_plan::plan::Plan;
use psvi_plan::synth::{FrameProfile, Rng, synth_frame};
use psvi_plan::{Checker, Config, KnownOrdering, Planner, WildcardOrdering, codec};
use std::time::Instant;

fn rss_kib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse().ok())
        })
        .unwrap_or(0)
}

fn arg<T: std::str::FromStr>(a: &[String], name: &str) -> Option<T> {
    a.iter()
        .position(|x| x == name)
        .and_then(|i| a.get(i + 1))
        .and_then(|s| s.parse().ok())
}

/// Cut an input into inputs of about `k` ops (cuts only before a GPU op).
fn split(f: &PlanInput, k: usize) -> Vec<PlanInput> {
    let mut v = Vec::new();
    let mut cur = PlanInput::default();
    for op in &f.ops {
        if cur.ops.len() >= k && op.is_gpu_work() {
            v.push(std::mem::take(&mut cur));
        }
        let mut op = *op;
        if let OpKind::Draw { target, depth } = op.kind {
            cur.targets.push(f.targets[target as usize]);
            op.kind = OpKind::Draw {
                target: cur.targets.len() as u32 - 1,
                depth,
            };
        }
        let acc = f.op_accesses(&op).to_vec();
        cur.push(op.kind, op.flags, op.safe, &acc);
    }
    if !cur.ops.is_empty() {
        v.push(cur);
    }
    v
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mode = a.get(1).cloned().unwrap_or_default();
    let n: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(1000);
    let check_k: usize = arg(&a, "--check").unwrap_or(0);
    let batch: Option<usize> = arg(&a, "--batch");
    let known = KnownOrdering::TitleSyncPoints;
    let mut planner = Planner::new(Config {
        known,
        ..Config::default()
    });
    let mut checker = Checker::with_known(WildcardOrdering::TitleSyncPoints, known);
    let mut plan = Plan::default();
    let (mut w_ns, mut w_ops, mut w_inputs) = (0u128, 0usize, 0usize);
    let report = |i: usize, planner: &Planner, ns: u128, ops: usize, inputs: usize| {
        let f = planner.footprint();
        println!(
            "{i:6}: {:6.0} ns/op over {ops} ops in {inputs} inputs; resources {} (slots {}, dense ids {}), tracks {} (slots {}), segments {}, pooled chunks {}, heap-dirty {}; RSS {} MiB",
            ns as f64 / ops.max(1) as f64,
            f.resources,
            f.resource_slots,
            f.dense_ids,
            f.tracks,
            f.track_slots,
            f.segments,
            f.pooled_chunks,
            f.heap_dirty,
            rss_kib() / 1024
        );
    };
    match mode.as_str() {
        "synth" => {
            let mut prof = FrameProfile::rf();
            prof.wild_dispatch = 0.05;
            prof.wild_draw = 0.02;
            prof.heap_frac = 0.2;
            let mut rng = Rng::new(7);
            // Rotating window of long-lived extra textures (ids beyond the profile's).
            const EXTRA: u32 = 400_000;
            let mut next_extra = EXTRA;
            let mut extra: std::collections::VecDeque<u32> = Default::default();
            for fi in 0..n {
                let mut f = synth_frame(&prof, 1, fi as u64, fi == 0);
                let mut pre = PlanInput::default();
                for _ in 0..64 {
                    let res = 1000 + rng.below(3000) as u32;
                    pre.push(OpKind::Retire { res }, 0, None, &[]);
                    pre.push(
                        OpKind::Define {
                            res,
                            layout: Layout::ShaderReadOnly,
                            init: true,
                        },
                        0,
                        None,
                        &[],
                    );
                }
                for _ in 0..16 {
                    if extra.len() >= 2000
                        && let Some(old) = extra.pop_front()
                    {
                        pre.push(OpKind::Retire { res: old }, 0, None, &[]);
                    }
                    let res = next_extra;
                    next_extra += 1;
                    extra.push_back(res);
                    pre.push(
                        OpKind::Define {
                            res,
                            layout: Layout::ShaderReadOnly,
                            init: true,
                        },
                        0,
                        None,
                        &[],
                    );
                }
                // Sample a few of the extra textures in the frame's first dispatch-like op.
                let sample: Vec<Access> = extra
                    .iter()
                    .rev()
                    .take(8)
                    .map(|&res| Access {
                        res,
                        range: Range::Image(ImageRange::color(0, 1)),
                        kind: AccessKind::Read,
                        usage: Usage::Sampled,
                        shader: 0,
                        flags: 0,
                    })
                    .collect();
                pre.push(OpKind::Dispatch { indirect: false }, 0, None, &sample);
                // pre + frame as one input.
                let base_t = pre.targets.len() as u32;
                for op in &f.ops {
                    let mut op = *op;
                    if let OpKind::Draw { target, depth } = op.kind {
                        op.kind = OpKind::Draw {
                            target: target + base_t,
                            depth,
                        };
                    }
                    let acc = f.op_accesses(&op).to_vec();
                    pre.push(op.kind, op.flags, op.safe, &acc);
                }
                pre.targets.append(&mut f.targets);
                let inputs = match batch {
                    Some(k) => split(&pre, k),
                    None => vec![pre],
                };
                for inp in &inputs {
                    let t = Instant::now();
                    planner.plan(inp, &mut plan).expect("plan");
                    w_ns += t.elapsed().as_nanos();
                    w_ops += inp.ops.len();
                    w_inputs += 1;
                    if fi < check_k
                        && let Err(v) = checker.check(inp, &plan)
                    {
                        panic!("frame {fi}: {:#?}", &v[..v.len().min(4)]);
                    }
                }
                if fi % 200 == 199 || fi + 1 == n || fi == 0 {
                    report(fi, &planner, w_ns, w_ops, w_inputs);
                    (w_ns, w_ops, w_inputs) = (0, 0, 0);
                }
            }
        }
        "real" => {
            let Some(p) = std::env::var_os("PSVI_PLAN_STREAMS") else {
                eprintln!("set PSVI_PLAN_STREAMS");
                return;
            };
            let mut frames: Vec<PlanInput> = Vec::new();
            for f in std::env::split_paths(&p) {
                frames.extend(
                    codec::decode_stream(&std::fs::read(&f).expect("read")).expect("decode"),
                );
            }
            for round in 0..n {
                for (fi, f) in frames.iter().enumerate() {
                    let t = Instant::now();
                    planner.plan(f, &mut plan).expect("plan");
                    w_ns += t.elapsed().as_nanos();
                    w_ops += f.ops.len();
                    w_inputs += 1;
                    if round * frames.len() + fi < check_k
                        && let Err(v) = checker.check(f, &plan)
                    {
                        panic!("round {round} frame {fi}: {:#?}", &v[..v.len().min(4)]);
                    }
                }
                if round % 20 == 19 || round + 1 == n || round == 0 {
                    report(round, &planner, w_ns, w_ops, w_inputs);
                    (w_ns, w_ops, w_inputs) = (0, 0, 0);
                }
            }
        }
        _ => eprintln!("usage: long_run synth <frames> [--check K] [--batch K] | real <rounds>"),
    }
}
