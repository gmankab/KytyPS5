//! Synthetic op streams.
//!
//! - [`FrameProfile`] / [`synth_frame`]: a frame shaped like the measured title frames (counts and
//!   proportions from the frame statistics: draws, direct/indirect dispatches, render-target
//!   changes, distinct target sets, drains, cache actions, partial flushes, segment labels, DMA
//!   copies), with a plausible reuse pattern: GPU culling dispatches write indirect arguments and
//!   instance data that the following pass reads, dispatches form dependent waves separated by
//!   the title's drains, later passes sample earlier render targets, mip chains are built by
//!   compute, constants and static textures are host-written.
//! - [`random_stream`]: small random streams with heavy resource collisions for property tests.

use crate::model::*;

/// Deterministic generator (splitmix64).
#[derive(Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9e37_79b9_7f4a_7c15)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: u64) -> u64 {
        if n == 0 { 0 } else { self.next_u64() % n }
    }
    pub fn chance(&mut self, p: f64) -> bool {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64 * 1.0 < p
    }
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Per-frame counts (from the frame statistics) plus knobs for what the statistics cannot say.
#[derive(Clone, Debug)]
pub struct FrameProfile {
    pub draws: u32,
    pub draw_indirect_frac: f64,
    pub dispatch_direct: u32,
    pub dispatch_indirect: u32,
    pub rt_changes: u32,
    pub rt_sets: u32,
    pub drains: u32,
    pub cache_actions: u32,
    pub partial_flushes: u32,
    pub general_waits: u32,
    pub labels: u32,
    pub copies: u32,
    pub clears: u32,
    /// Fraction of dispatches / draws whose shaders reach memory through the page table.
    pub wild_dispatch: f64,
    pub wild_draw: f64,
    /// Fraction of draws/dispatches that read the bindless image array without exact slots.
    pub heap_frac: f64,
}

impl FrameProfile {
    /// The open-world night street frame (bench f0): 5,452 draws, 2,606 + 1,769 dispatches,
    /// 97 RT changes, 86 distinct sets, 881 drains, 1,148 ACQUIRE_MEM, 277 EVENT_WRITE,
    /// 253 released segments, 81 DMA copies.
    pub fn bench() -> Self {
        FrameProfile {
            draws: 5452,
            draw_indirect_frac: 0.764,
            dispatch_direct: 2606,
            dispatch_indirect: 1769,
            rt_changes: 97,
            rt_sets: 86,
            drains: 881,
            cache_actions: 1148,
            partial_flushes: 277,
            general_waits: 0,
            labels: 253,
            copies: 81,
            clears: 40,
            wild_dispatch: 0.0,
            wild_draw: 0.0,
            heap_frac: 0.0,
        }
    }
    /// The open-world frame with async compute folded in (rf f0): 3,815 draws, 2,372 + 1,779
    /// dispatches, 94 RT changes, 83 sets, 724 drains (+48 other waits), 1,063 ACQUIRE_MEM,
    /// 432 EVENT_WRITE, 223 segments, 50 DMA copies.
    pub fn rf() -> Self {
        FrameProfile {
            draws: 3815,
            draw_indirect_frac: 0.746,
            dispatch_direct: 2372,
            dispatch_indirect: 1779,
            rt_changes: 94,
            rt_sets: 83,
            drains: 724,
            cache_actions: 1063,
            partial_flushes: 432,
            general_waits: 48,
            labels: 223,
            copies: 50,
            clears: 40,
            wild_dispatch: 0.0,
            wild_draw: 0.0,
            heap_frac: 0.0,
        }
    }
}

const RT_COLOR: u32 = 0; // 0..80 colour targets, 80..96 with 6 mips
const RT_MIPPED: u32 = 80;
const RT_DEPTH: u32 = 100; // 100..116
const TEX: u32 = 1000; // 3000 static textures
const ARGS: u32 = 10_000; // 600
const INST: u32 = 20_000; // 600
const STORE: u32 = 30_000; // 1500
const CONST: u32 = 100_000; // 8000 rotating, host-written
const VTX: u32 = 200_000; // 2000 static vertex/index buffers

fn buf(res: u32, kind: AccessKind, usage: Usage, shader: u8) -> Access {
    Access {
        res,
        range: Range::Buffer {
            offset: 0,
            len: 1 << 16,
        },
        kind,
        usage,
        shader,
        flags: 0,
    }
}
fn cpu(mut a: Access) -> Access {
    a.flags |= access_flags::CPU_ONLY;
    a
}
fn img(res: u32, r: ImageRange, kind: AccessKind, usage: Usage, shader: u8) -> Access {
    Access {
        res,
        range: Range::Image(r),
        kind,
        usage,
        shader,
        flags: 0,
    }
}
fn wild(kind: AccessKind) -> Access {
    Access {
        res: 0,
        range: Range::Memory,
        kind,
        usage: Usage::Storage,
        shader: 0,
        flags: 0,
    }
}
fn heap() -> Access {
    Access {
        res: 0,
        range: Range::ImageHeap,
        kind: AccessKind::Read,
        usage: Usage::Sampled,
        shader: 0,
        flags: 0,
    }
}

enum Item {
    Op(OpKind, u8, Vec<Access>),
    WaveEnd,
}

/// The fixed target sets of a profile (stable across frames).
pub fn frame_targets(p: &FrameProfile) -> Vec<TargetSet> {
    let mut rng = Rng::new(0x7a46_e75e);
    let mut v = Vec::new();
    for k in 0..p.rt_sets.max(1) {
        let mut ts = TargetSet::default();
        let n = match rng.below(10) {
            0..=4 => 1,
            5..=7 => 2,
            8 => 3,
            _ => 4,
        };
        let mut used = Vec::new();
        for color in ts.color.iter_mut().take(n) {
            let mut r = if k % 9 == 4 {
                RT_MIPPED + rng.below(16) as u32
            } else {
                RT_COLOR + rng.below(80) as u32
            };
            while used.contains(&r) {
                r = RT_COLOR + rng.below(80) as u32;
            }
            used.push(r);
            *color = Some(Attachment {
                res: r,
                range: ImageRange::color(0, 1),
                resolve: None,
            });
        }
        if rng.chance(0.6) {
            ts.depth = Some(Attachment {
                res: RT_DEPTH + rng.below(16) as u32,
                range: ImageRange::depth(),
                resolve: None,
            });
        }
        v.push(ts);
    }
    v
}

fn spread(rng: &mut Rng, total: u32, parts: usize, zero_p: f64) -> Vec<u32> {
    let w: Vec<f64> = (0..parts)
        .map(|_| {
            if rng.chance(zero_p) {
                0.0
            } else {
                rng.unit() * rng.unit() * rng.unit() + 0.01
            }
        })
        .collect();
    let s: f64 = w.iter().sum::<f64>().max(1e-9);
    let mut out: Vec<u32> = w
        .iter()
        .map(|x| (x / s * total as f64).floor() as u32)
        .collect();
    let mut rem = total.saturating_sub(out.iter().sum());
    while rem > 0 {
        let k = rng.below(parts as u64) as usize;
        if w[k] > 0.0 || zero_p == 0.0 {
            out[k] += 1;
            rem -= 1;
        }
    }
    out
}

/// One synthetic frame. `frame` varies the random choices; resource ids and target sets are
/// stable, so consecutive frames planned by one `Planner` see a steady state.
/// `defines`: emit `Define` ops for the host-written static textures (first frame).
pub fn synth_frame(p: &FrameProfile, seed: u64, frame: u64, defines: bool) -> PlanInput {
    let mut rng = Rng::new(seed.wrapping_mul(1_000_003).wrapping_add(frame));
    let targets = frame_targets(p);
    let mut items: Vec<Item> = Vec::new();
    if defines {
        for t in 0..3000 {
            items.push(Item::Op(
                OpKind::Define {
                    res: TEX + t,
                    layout: Layout::ShaderReadOnly,
                    init: true,
                },
                0,
                vec![],
            ));
        }
    }
    let passes = p.rt_changes.max(1) as usize;
    let draws = spread(&mut rng, p.draws, passes, 0.0);
    let ndisp = p.dispatch_direct + p.dispatch_indirect;
    let disps = spread(&mut rng, ndisp, passes, 0.3);
    let ind_frac = p.dispatch_indirect as f64 / ndisp.max(1) as f64;
    let mut copies_left = p.copies;
    let mut clears_left = p.clears;
    let mut cst = 0u32;
    let mut next_args = 0u32;
    let mut next_inst = 0u32;
    let mut next_store = 0u32;
    let mut written_rts: Vec<u32> = Vec::new();
    let mut written_depth: Vec<u32> = Vec::new();
    let mut all_args: Vec<u32> = Vec::new();
    let mut seq: Vec<usize> = (0..p.rt_sets as usize).collect();
    while seq.len() < passes {
        let k = rng.below(p.rt_sets as u64) as usize;
        let pos = 1 + rng.below(seq.len() as u64) as usize;
        if seq[pos - 1] != k && seq.get(pos) != Some(&k) {
            seq.insert(pos, k);
        }
    }
    seq.truncate(passes);
    let new_const = |cst: &mut u32| {
        *cst += 1;
        CONST + *cst % 8000
    };
    for pi in 0..passes {
        // Compute block: dependent waves of independent dispatches.
        let mut remaining = disps[pi];
        let mut prev_out: Vec<u32> = Vec::new();
        let mut prev_args: Vec<u32> = Vec::new();
        let mut block_args: Vec<u32> = Vec::new();
        let mut block_inst: Vec<u32> = Vec::new();
        while remaining > 0 {
            let mut wsize = 1;
            while wsize < 12 && rng.chance(0.78) {
                wsize += 1;
            }
            let wsize = wsize.min(remaining);
            let mut outs = Vec::new();
            let mut args_out = Vec::new();
            let mipchain = rng.chance(0.03) && !written_rts.is_empty();
            if mipchain {
                // A downsample chain: each mip its own wave.
                let r = RT_MIPPED + rng.below(16) as u32;
                for m in 0..5u8 {
                    let acc = vec![
                        cpu(buf(
                            new_const(&mut cst),
                            AccessKind::Read,
                            Usage::Uniform,
                            0,
                        )),
                        img(
                            r,
                            ImageRange::color(m, 1),
                            AccessKind::Read,
                            Usage::Sampled,
                            0,
                        ),
                        img(
                            r,
                            ImageRange::color(m + 1, 1),
                            AccessKind::Write,
                            Usage::Storage,
                            0,
                        ),
                    ];
                    items.push(Item::Op(OpKind::Dispatch { indirect: false }, 0, acc));
                    items.push(Item::WaveEnd);
                }
                remaining = remaining.saturating_sub(5);
                continue;
            }
            for _ in 0..wsize {
                let mut acc = vec![cpu(buf(
                    new_const(&mut cst),
                    AccessKind::Read,
                    Usage::Uniform,
                    0,
                ))];
                for _ in 0..rng.below(3) {
                    acc.push(cpu(img(
                        TEX + rng.below(3000) as u32,
                        ImageRange::color(0, 1),
                        AccessKind::Read,
                        Usage::Sampled,
                        0,
                    )));
                }
                for _ in 0..(1 + rng.below(2)) {
                    if let Some(&b) = prev_out.get(rng.below(prev_out.len().max(1) as u64) as usize)
                    {
                        if !acc.iter().any(|a| a.res == b) {
                            acc.push(buf(b, AccessKind::Read, Usage::Storage, 0));
                        }
                    }
                }
                let indirect = rng.chance(ind_frac);
                if indirect {
                    let src = prev_args
                        .get(rng.below(prev_args.len().max(1) as u64) as usize)
                        .copied()
                        .or_else(|| all_args.last().copied());
                    match src {
                        Some(a) if !acc.iter().any(|x| x.res == a) => {
                            acc.push(buf(a, AccessKind::Read, Usage::Indirect, 0))
                        }
                        Some(_) => {}
                        None => acc.push(cpu(buf(
                            VTX + rng.below(2000) as u32,
                            AccessKind::Read,
                            Usage::Indirect,
                            0,
                        ))),
                    }
                }
                if rng.chance(0.5) {
                    // Culling: writes indirect arguments and instance data.
                    let a = ARGS + next_args % 600;
                    next_args += 1;
                    let i = INST + next_inst % 600;
                    next_inst += 1;
                    acc.retain(|x| x.res != a && x.res != i);
                    acc.push(buf(a, AccessKind::Write, Usage::Storage, 0));
                    acc.push(buf(i, AccessKind::Write, Usage::Storage, 0));
                    args_out.push(a);
                    block_args.push(a);
                    block_inst.push(i);
                    all_args.push(a);
                } else {
                    let s = STORE + next_store % 1500;
                    next_store += 1;
                    acc.retain(|x| x.res != s);
                    acc.push(buf(s, AccessKind::Write, Usage::Storage, 0));
                    outs.push(s);
                }
                if rng.chance(0.06) && !written_rts.is_empty() {
                    let r = written_rts[rng.below(written_rts.len() as u64) as usize];
                    acc.push(img(
                        r,
                        ImageRange::color(0, 1),
                        AccessKind::Read,
                        Usage::Sampled,
                        0,
                    ));
                }
                if rng.chance(p.wild_dispatch) {
                    acc.push(wild(AccessKind::ReadWrite));
                }
                if rng.chance(p.heap_frac) {
                    acc.push(heap());
                }
                items.push(Item::Op(OpKind::Dispatch { indirect }, 0, acc));
            }
            if copies_left > 0 && rng.chance(0.05) && !outs.is_empty() {
                let s = outs[0];
                let d = STORE + next_store % 1500;
                next_store += 1;
                items.push(Item::Op(
                    OpKind::Copy,
                    0,
                    vec![
                        buf(s, AccessKind::Read, Usage::TransferSrc, 0),
                        buf(d, AccessKind::Write, Usage::TransferDst, 0),
                    ],
                ));
                outs.push(d);
                copies_left -= 1;
            }
            items.push(Item::WaveEnd);
            remaining -= wsize;
            prev_out = outs;
            prev_out.extend(block_inst.iter().rev().take(4).copied());
            prev_args = args_out;
        }
        // The pass.
        let t = seq[pi];
        let ts = targets[t];
        let post = pi * 10 >= passes * 6;
        let first_depth = ts.depth.is_some_and(|d| !written_depth.contains(&d.res));
        let depth_use = match ts.depth {
            None => DepthUse::None,
            Some(_) if first_depth || rng.chance(0.5) => DepthUse::ReadWrite,
            Some(_) => DepthUse::ReadOnly,
        };
        // Clears for first use of a target in the frame.
        if clears_left > 0 {
            for a in ts.color.iter().flatten().chain(ts.depth.iter()) {
                if clears_left > 0
                    && !written_rts.contains(&a.res)
                    && !written_depth.contains(&a.res)
                {
                    items.push(Item::Op(
                        OpKind::Clear { value: 0 },
                        0,
                        vec![img(
                            a.res,
                            a.range,
                            AccessKind::Write,
                            Usage::TransferDst,
                            0,
                        )],
                    ));
                    clears_left -= 1;
                }
            }
        }
        let sample_rts: Vec<u32> = if post {
            written_rts
                .iter()
                .copied()
                .filter(|r| !ts.color.iter().flatten().any(|a| a.res == *r))
                .rev()
                .take(4)
                .collect()
        } else {
            Vec::new()
        };
        let sample_depth = if depth_use != DepthUse::ReadWrite {
            ts.depth
                .map(|d| d.res)
                .filter(|r| written_depth.contains(r))
        } else {
            None
        };
        for _ in 0..draws[pi] {
            let mut acc = vec![cpu(buf(
                new_const(&mut cst),
                AccessKind::Read,
                Usage::Uniform,
                0,
            ))];
            if rng.chance(p.draw_indirect_frac) {
                let src = block_args
                    .get(rng.below(block_args.len().max(1) as u64) as usize)
                    .copied()
                    .or_else(|| all_args.last().copied());
                match src {
                    Some(a) => acc.push(buf(a, AccessKind::Read, Usage::Indirect, 0)),
                    None => acc.push(cpu(buf(
                        VTX + rng.below(2000) as u32,
                        AccessKind::Read,
                        Usage::Indirect,
                        0,
                    ))),
                }
                if let Some(&i) = block_inst.get(rng.below(block_inst.len().max(1) as u64) as usize)
                {
                    acc.push(buf(i, AccessKind::Read, Usage::Storage, shader::PRE_RASTER));
                }
            }
            acc.push(cpu(buf(
                VTX + rng.below(2000) as u32,
                AccessKind::Read,
                Usage::Vertex,
                0,
            )));
            for _ in 0..(1 + rng.below(3)) {
                acc.push(cpu(img(
                    TEX + rng.below(3000) as u32,
                    ImageRange::color(0, 1),
                    AccessKind::Read,
                    Usage::Sampled,
                    shader::FRAGMENT,
                )));
            }
            if !sample_rts.is_empty() && rng.chance(0.7) {
                let r = sample_rts[rng.below(sample_rts.len() as u64) as usize];
                acc.push(img(
                    r,
                    ImageRange::color(0, 1),
                    AccessKind::Read,
                    Usage::Sampled,
                    shader::FRAGMENT,
                ));
            }
            if let Some(d) = sample_depth {
                if rng.chance(0.3) {
                    acc.push(img(
                        d,
                        ImageRange::depth(),
                        AccessKind::Read,
                        Usage::Sampled,
                        shader::FRAGMENT,
                    ));
                }
            }
            if rng.chance(p.wild_draw) {
                acc.push(wild(AccessKind::Read));
            }
            if rng.chance(p.heap_frac) {
                acc.push(heap());
            }
            items.push(Item::Op(
                OpKind::Draw {
                    target: t as u32,
                    depth: depth_use,
                },
                0,
                acc,
            ));
        }
        for a in ts.color.iter().flatten() {
            if !written_rts.contains(&a.res) {
                written_rts.push(a.res);
            }
        }
        if let (Some(d), DepthUse::ReadWrite) = (ts.depth, depth_use) {
            if !written_depth.contains(&d.res) {
                written_depth.push(d.res);
            }
        }
        items.push(Item::WaveEnd);
    }
    let last_rt = targets[seq[passes - 1]]
        .color
        .iter()
        .flatten()
        .next()
        .map_or(RT_COLOR, |a| a.res);
    items.push(Item::Op(
        OpKind::Present,
        0,
        vec![img(
            last_rt,
            ImageRange::color(0, 1),
            AccessKind::Read,
            Usage::TransferSrc,
            0,
        )],
    ));

    // Sync ops: drains (+ cache action) at wave ends first, the rest anywhere; partial
    // flushes and stand-alone cache actions anywhere; labels evenly; general waits anywhere.
    let gpu_positions: Vec<usize> = items
        .iter()
        .enumerate()
        .filter(|(_, it)| matches!(it, Item::Op(k, _, _) if !matches!(k, OpKind::Define { .. })))
        .map(|(i, _)| i)
        .collect();
    let wave_ends: Vec<usize> = items
        .iter()
        .enumerate()
        .filter(|(_, it)| matches!(it, Item::WaveEnd))
        .map(|(i, _)| i)
        .collect();
    let n_items = items.len();
    let mut before: Vec<Vec<SyncKind>> = vec![Vec::new(); n_items + 1];
    let mut label_val = frame * 1_000_000;
    let mut drains_left = p.drains;
    for &w in &wave_ends {
        if drains_left == 0 {
            break;
        }
        label_val += 1;
        before[w].push(SyncKind::Drain { value: label_val });
        before[w].push(SyncKind::CacheAction {
            base: 0,
            size: u64::MAX,
            flags: 0,
        });
        drains_left -= 1;
    }
    let pick = |rng: &mut Rng| gpu_positions[rng.below(gpu_positions.len() as u64) as usize];
    for _ in 0..drains_left {
        label_val += 1;
        let k = pick(&mut rng);
        before[k].push(SyncKind::Drain { value: label_val });
        before[k].push(SyncKind::CacheAction {
            base: 0,
            size: u64::MAX,
            flags: 0,
        });
    }
    for _ in 0..p.cache_actions.saturating_sub(p.drains) {
        let k = pick(&mut rng);
        before[k].push(SyncKind::CacheAction {
            base: 0,
            size: 1 << 20,
            flags: 1,
        });
    }
    for _ in 0..p.partial_flushes {
        let k = pick(&mut rng);
        before[k].push(SyncKind::PartialFlush { event: 7 });
    }
    for _ in 0..p.general_waits {
        let k = pick(&mut rng);
        before[k].push(SyncKind::Wait {
            id: rng.below(1000) as u32,
        });
    }
    let nl = p.labels.max(1) as usize;
    for l in 0..nl {
        let k = gpu_positions[(l + 1) * gpu_positions.len() / (nl + 1)];
        label_val += 1;
        before[k].push(SyncKind::Label {
            value: label_val,
            urgent: true,
        });
    }
    let mut out = PlanInput {
        ops: Vec::new(),
        accesses: Vec::new(),
        targets,
        ..Default::default()
    };
    for (i, it) in items.into_iter().enumerate() {
        for s in &before[i] {
            out.push(OpKind::Sync(*s), 0, None, &[]);
        }
        if let Item::Op(k, f, acc) = it {
            out.push(k, f, None, &acc);
        }
    }
    out
}

/// Options for [`random_stream`].
#[derive(Clone, Copy, Debug)]
pub struct RandomOpts {
    pub ops: usize,
    pub wildcard: f64,
    pub heap: f64,
    pub safe: f64,
    pub invalid: f64,
    pub feedback: f64,
    pub define: f64,
}

impl Default for RandomOpts {
    fn default() -> Self {
        RandomOpts {
            ops: 120,
            wildcard: 0.08,
            heap: 0.04,
            safe: 0.02,
            invalid: 0.01,
            feedback: 0.05,
            define: 0.02,
        }
    }
}

/// A small random stream: 6 buffers, 4 colour images (2 mips, 2 layers), 2 depth images,
/// 2 host-only resources, 6 target sets (some with MSAA resolves); every op kind.
pub fn random_stream(seed: u64, o: RandomOpts) -> PlanInput {
    let mut rng = Rng::new(seed);
    const B: u32 = 0;
    const C: u32 = 100;
    const D: u32 = 200;
    const H: u32 = 300;
    let color_range = |rng: &mut Rng| {
        let mb = rng.below(2) as u8;
        let mc = 1 + rng.below(2 - mb as u64) as u8;
        let lb = rng.below(2) as u16;
        let lc = 1 + rng.below(2 - lb as u64) as u16;
        ImageRange {
            aspects: aspect::COLOR,
            mip_base: mb,
            mip_count: mc,
            layer_base: lb,
            layer_count: lc,
        }
    };
    let mut targets = Vec::new();
    for _ in 0..6 {
        let mut ts = TargetSet::default();
        let n = rng.below(3) as usize;
        let mut used = Vec::new();
        for color in ts.color.iter_mut().take(n) {
            let r = C + rng.below(4) as u32;
            if used.contains(&r) {
                continue;
            }
            used.push(r);
            let range = ImageRange {
                aspects: aspect::COLOR,
                mip_base: rng.below(2) as u8,
                mip_count: 1,
                layer_base: rng.below(2) as u16,
                layer_count: 1,
            };
            let resolve = if rng.chance(0.15) {
                let rr = C + rng.below(4) as u32;
                if used.contains(&rr) {
                    None
                } else {
                    used.push(rr);
                    Some((rr, ImageRange::color(0, 1)))
                }
            } else {
                None
            };
            *color = Some(Attachment {
                res: r,
                range,
                resolve,
            });
        }
        if rng.chance(0.6) {
            let aspects = if rng.chance(0.3) {
                aspect::DEPTH | aspect::STENCIL
            } else {
                aspect::DEPTH
            };
            ts.depth = Some(Attachment {
                res: D + rng.below(2) as u32,
                range: ImageRange {
                    aspects,
                    mip_base: 0,
                    mip_count: 1,
                    layer_base: 0,
                    layer_count: 1,
                },
                resolve: None,
            });
        }
        targets.push(ts);
    }
    if rng.chance(0.1) {
        // A malformed target set.
        targets.push(TargetSet {
            color: [
                Some(Attachment {
                    res: C,
                    range: ImageRange::color(0, 2),
                    resolve: None,
                }),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ],
            depth: None,
        });
    }
    let mut input = PlanInput {
        ops: Vec::new(),
        accesses: Vec::new(),
        targets: targets.clone(),
        ..Default::default()
    };
    let rand_buf = |rng: &mut Rng, kind: AccessKind, usage: Usage| {
        let off = rng.below(4) * 256;
        Access {
            res: B + rng.below(6) as u32,
            range: Range::Buffer {
                offset: off,
                len: 256 * (1 + rng.below(3)),
            },
            kind,
            usage,
            shader: rng.below(4) as u8,
            flags: 0,
        }
    };
    let rand_img = |rng: &mut Rng, kind: AccessKind, usage: Usage| {
        if rng.chance(0.2) {
            let aspects = if rng.chance(0.5) {
                aspect::DEPTH
            } else {
                aspect::DEPTH | aspect::STENCIL
            };
            Access {
                res: D + rng.below(2) as u32,
                range: Range::Image(ImageRange {
                    aspects,
                    mip_base: 0,
                    mip_count: 1,
                    layer_base: 0,
                    layer_count: 1,
                }),
                kind,
                usage,
                shader: rng.below(4) as u8,
                flags: 0,
            }
        } else {
            Access {
                res: C + rng.below(4) as u32,
                range: Range::Image(color_range(rng)),
                kind,
                usage,
                shader: rng.below(4) as u8,
                flags: 0,
            }
        }
    };
    input.push(
        OpKind::Define {
            res: H + 1,
            layout: Layout::ShaderReadOnly,
            init: true,
        },
        0,
        None,
        &[],
    );
    for _ in 0..o.ops {
        let mut acc: Vec<Access> = Vec::new();
        let mut safe = None;
        if rng.chance(o.safe) {
            safe = Some(if rng.chance(0.5) {
                SafeReason::UnknownAccess
            } else {
                psvi_ir::SafeReason::from(psvi_ir::UnsupportedReason::ALL[rng.below(17) as usize])
            });
        }
        let r = rng.below(100);
        let kind = match r {
            0..=34 => {
                let target = rng.below(input.targets.len() as u64) as u32;
                let depth = match rng.below(3) {
                    0 => DepthUse::None,
                    1 => DepthUse::ReadOnly,
                    _ => DepthUse::ReadWrite,
                };
                for _ in 0..rng.below(4) {
                    let a = match rng.below(7) {
                        0 => rand_buf(&mut rng, AccessKind::Read, Usage::Vertex),
                        1 => rand_buf(&mut rng, AccessKind::Read, Usage::Indirect),
                        2 => rand_buf(&mut rng, AccessKind::Read, Usage::Uniform),
                        3 => {
                            let k = if rng.chance(0.5) {
                                AccessKind::Write
                            } else {
                                AccessKind::ReadWrite
                            };
                            rand_buf(&mut rng, k, Usage::Storage)
                        }
                        4 | 5 => rand_img(&mut rng, AccessKind::Read, Usage::Sampled),
                        _ => rand_img(&mut rng, AccessKind::Write, Usage::Storage),
                    };
                    acc.push(a);
                }
                if rng.chance(0.2) {
                    acc.push(Access {
                        res: H + 1,
                        range: Range::Image(ImageRange::color(0, 1)),
                        kind: AccessKind::Read,
                        usage: Usage::Sampled,
                        shader: 0,
                        flags: access_flags::CPU_ONLY,
                    });
                }
                OpKind::Draw { target, depth }
            }
            35..=59 => {
                for _ in 0..(1 + rng.below(4)) {
                    let a = match rng.below(6) {
                        0 => rand_buf(&mut rng, AccessKind::Read, Usage::Indirect),
                        1 => rand_buf(&mut rng, AccessKind::Read, Usage::Uniform),
                        2 => rand_buf(&mut rng, AccessKind::ReadWrite, Usage::Storage),
                        3 => rand_buf(&mut rng, AccessKind::Write, Usage::Storage),
                        4 => rand_img(&mut rng, AccessKind::Read, Usage::Sampled),
                        _ => {
                            let k = if rng.chance(0.5) {
                                AccessKind::Write
                            } else {
                                AccessKind::Read
                            };
                            rand_img(&mut rng, k, Usage::Storage)
                        }
                    };
                    acc.push(a);
                }
                if rng.chance(0.2) {
                    acc.push(Access {
                        res: H,
                        range: Range::Buffer { offset: 0, len: 64 },
                        kind: AccessKind::Read,
                        usage: Usage::Uniform,
                        shader: 0,
                        flags: access_flags::CPU_ONLY,
                    });
                }
                OpKind::Dispatch {
                    indirect: rng.chance(0.4),
                }
            }
            60..=65 => {
                if rng.chance(0.5) {
                    acc.push(rand_buf(&mut rng, AccessKind::Read, Usage::TransferSrc));
                    acc.push(rand_buf(&mut rng, AccessKind::Write, Usage::TransferDst));
                } else {
                    acc.push(rand_img(&mut rng, AccessKind::Read, Usage::TransferSrc));
                    acc.push(rand_img(&mut rng, AccessKind::Write, Usage::TransferDst));
                }
                OpKind::Copy
            }
            66..=71 => {
                // Often exactly an attachment of a target set (fold / in-pass candidates).
                let ts = &targets[rng.below(targets.len() as u64) as usize];
                let att = ts
                    .color
                    .iter()
                    .flatten()
                    .chain(ts.depth.iter())
                    .nth(rng.below(3) as usize)
                    .copied();
                match att {
                    Some(a) if rng.chance(0.7) => acc.push(Access {
                        res: a.res,
                        range: Range::Image(a.range),
                        kind: AccessKind::Write,
                        usage: Usage::TransferDst,
                        shader: 0,
                        flags: 0,
                    }),
                    _ => acc.push(if rng.chance(0.5) {
                        rand_img(&mut rng, AccessKind::Write, Usage::TransferDst)
                    } else {
                        rand_buf(&mut rng, AccessKind::Write, Usage::TransferDst)
                    }),
                }
                OpKind::Clear { value: 0 }
            }
            72..=73 => {
                acc.push(if rng.chance(0.5) {
                    rand_img(&mut rng, AccessKind::Read, Usage::Present)
                } else {
                    rand_img(&mut rng, AccessKind::Read, Usage::TransferSrc)
                });
                OpKind::Present
            }
            74..=96 => {
                let k = match rng.below(8) {
                    0 | 1 => SyncKind::Drain {
                        value: rng.next_u64(),
                    },
                    2 => SyncKind::Label {
                        value: rng.next_u64(),
                        urgent: rng.chance(0.5),
                    },
                    3 => SyncKind::Wait {
                        id: rng.below(9) as u32,
                    },
                    4 => SyncKind::PartialFlush { event: 7 },
                    5 | 6 => SyncKind::CacheAction {
                        base: 0,
                        size: 4096,
                        flags: 0,
                    },
                    _ => SyncKind::PfpSync,
                };
                input.push(OpKind::Sync(k), 0, None, &[]);
                continue;
            }
            _ => {
                if rng.chance(o.define * 25.0) {
                    let res = if rng.chance(0.5) {
                        B + rng.below(6) as u32
                    } else {
                        C + rng.below(4) as u32
                    };
                    let k = if rng.chance(0.8) {
                        OpKind::Define {
                            res,
                            layout: if res >= C {
                                Layout::ShaderReadOnly
                            } else {
                                Layout::Undefined
                            },
                            init: rng.chance(0.5),
                        }
                    } else {
                        OpKind::Retire { res }
                    };
                    input.push(k, 0, None, &[]);
                }
                continue;
            }
        };
        if matches!(kind, OpKind::Draw { .. } | OpKind::Dispatch { .. }) {
            if rng.chance(o.wildcard) {
                let k = match rng.below(3) {
                    0 => AccessKind::Read,
                    1 => AccessKind::Write,
                    _ => AccessKind::ReadWrite,
                };
                acc.push(Access {
                    res: 0,
                    range: Range::Memory,
                    kind: k,
                    usage: Usage::Storage,
                    shader: 0,
                    flags: 0,
                });
            }
            if rng.chance(o.heap) {
                acc.push(Access {
                    res: 0,
                    range: Range::ImageHeap,
                    kind: AccessKind::Read,
                    usage: Usage::Sampled,
                    shader: 0,
                    flags: 0,
                });
            }
        }
        if rng.chance(o.invalid) {
            acc.push(Access {
                res: B,
                range: Range::Buffer { offset: 0, len: 0 },
                kind: AccessKind::Read,
                usage: Usage::Uniform,
                shader: 0,
                flags: 0,
            });
        }
        let flags = if rng.chance(o.feedback) {
            op_flags::FEEDBACK
        } else {
            0
        };
        input.push(kind, flags, safe, &acc);
    }
    input
}
