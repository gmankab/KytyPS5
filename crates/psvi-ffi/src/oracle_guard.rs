//! Offline guard of the live entry (`PSVI_RENDER_ORACLE=<oracle dir>`, offline replay only):
//! every stage of an op is compared with the reference's snapshot before the op is lowered.
//! A module that differs from the reference's (GPU rule 1), a pointer-like word of the
//! flattened SRT that differs (resolve's walk read other memory than the reference's did,
//! e.g. a descriptor table the GPU wrote earlier in the frame) or a buffer base that differs
//! refuses the op (its writes taint later readers). Live (no oracle) the guard does not exist.
//!
//! Identity: the oracle's ops are draws/dispatches in stream order; each scan draw/dispatch
//! takes the first unused oracle ordinal with its packet address (what psvi-resolve's run does).

use psvi_backend::render::assist::{
    buffer_base_mismatch, buffer_base_mismatch_own_words, op_addresses, srt_pointer_mismatch, srt_pointer_mismatch_own_words_addressed,
};
use psvi_ir::Op;
use psvi_ir::resolved::{ResolvedSegment, ShaderWork};
use std::collections::{HashMap, VecDeque};

/// The reference's snapshot of one stage.
struct Snap {
    module_id: u64,
    flat: Vec<u32>,
    buffers: Vec<[u32; 4]>,
    /// Flattened-SRT word indices holding the image heap's slot address (host specific).
    masked: Vec<usize>,
}

/// Counters of the guard.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct OracleStats {
    /// Scan draws/dispatches given an oracle ordinal / without one.
    pub matched: u64,
    pub unmatched: u64,
    /// Stages compared / without a snapshot.
    pub stages_compared: u64,
    pub stages_without_snapshot: u64,
    /// Ops refused: module differs, flattened-SRT pointer word differs, buffer base differs.
    pub refused_module: u64,
    pub refused_srt: u64,
    pub refused_buffer: u64,
    /// Call-program stages whose live-emitted module id differs (not refused: emitted).
    pub callprog_module_differs: u64,
    /// Ops re-resolved by the deferred resolve that were compared / equal to the reference's.
    pub deferred_compared: u64,
    pub deferred_equal: u64,
    /// Of those: every flattened-SRT word equal (heap slot words excluded), not only pointers.
    pub deferred_all_words_equal: u64,
    /// Re-resolved stages: pointers / V# bases that differ from the reference's but are valid
    /// GPU-built descriptors of this run (counted, not refused).
    pub deferred_gpu_layout: u64,
    /// Re-resolved stages whose module is not the reference's (counted, not refused: another
    /// specialization of the same program, selected by descriptors this run's GPU built).
    pub deferred_module_differs: u64,
    pub examples: Vec<String>,
}

impl OracleStats {
    pub fn refused(&self) -> u64 {
        self.refused_module + self.refused_srt + self.refused_buffer
    }
}

pub struct OracleGuard {
    by_packet: HashMap<u64, VecDeque<u64>>,
    snaps: HashMap<(u64, u32), Snap>,
    /// Scan op index of the current segment -> oracle ordinal.
    seg: HashMap<u32, u64>,
    pub stats: OracleStats,
    /// `PSVI_RENDER_ORACLE_GPU_LAYOUT` (default 1): see [`OracleGuard::check`].
    gpu_layout_lenient: bool,
}

impl OracleGuard {
    /// Reads the oracle dump (`ops.bin`, `snapshots/snapshots.bin`).
    pub fn open(dir: &std::path::Path) -> Result<Self, String> {
        let o = psvi_oracle::OracleDump::open(dir).map_err(|e| format!("oracle {}: {e}", dir.display()))?;
        let mut by_packet: HashMap<u64, VecDeque<u64>> = HashMap::new();
        for r in &o.ops {
            if r.is_draw() || r.is_dispatch() {
                by_packet.entry(r.packet_addr).or_default().push_back(r.ordinal);
            }
        }
        let bytes = o.snapshot_bytes().map_err(|e| format!("oracle snapshots: {e}"))?;
        let mut snaps = HashMap::new();
        psvi_oracle::for_each_snapshot(&bytes, |s| {
            let Ok(c) = s.decode_core() else { return };
            let masked = psvi_shader::Specialization::decode(s.specialization)
                .map(|sp| {
                    let mut v = Vec::new();
                    for i in sp.images.iter().filter(|i| i.heap) {
                        let o = i.indirect_mapping_offset as usize;
                        v.extend([o + 1, o + 2]);
                    }
                    v
                })
                .unwrap_or_default();
            let buffers = c
                .buffers
                .iter()
                .map(|b| [b.words[0], b.words[1], b.words[2], b.words[3]])
                .collect();
            snaps.insert(
                (s.op, s.slot),
                Snap {
                    module_id: s.module_id,
                    flat: c.flat,
                    buffers,
                    masked,
                },
            );
        })
        .map_err(|e| format!("oracle snapshots: {e}"))?;
        Ok(Self {
            by_packet,
            snaps,
            seg: HashMap::new(),
            stats: OracleStats::default(),
            gpu_layout_lenient: std::env::var("PSVI_RENDER_ORACLE_GPU_LAYOUT").as_deref() != Ok("0"),
        })
    }

    /// Gives the segment's draws/dispatches their oracle ordinals (every one, rendered or not,
    /// so the identity stays aligned).
    pub fn begin_segment(&mut self, ops: &[Op]) {
        self.seg.clear();
        for (i, op) in ops.iter().enumerate() {
            if !matches!(op, Op::Draw(_) | Op::Dispatch(_)) {
                continue;
            }
            match self.by_packet.get_mut(&op.packet()).and_then(VecDeque::pop_front) {
                Some(o) => {
                    self.stats.matched += 1;
                    self.seg.insert(i as u32, o);
                }
                None => self.stats.unmatched += 1,
            }
        }
    }

    /// The oracle ordinal of scan op `i` of the current segment.
    pub fn ordinal(&self, i: u32) -> Option<u64> {
        self.seg.get(&i).copied()
    }

    /// Checks the stages of scan op `i` (its newest walk `w` in `seg`); `Some(why)` refuses it.
    /// `deferred`: the walk is a re-resolve of the deferred resolve (counted separately).
    /// `mapped`: whether a guest address is mapped (pointer-like words).
    pub fn check(
        &mut self,
        i: u32,
        seg: &ResolvedSegment,
        w: &ShaderWork,
        deferred: bool,
        mapped: &dyn Fn(u64) -> bool,
    ) -> Option<String> {
        let ord = self.ordinal(i)?;
        let mut why = None;
        let mut compared = false;
        let mut all_equal = true;
        for sb in w.stages.get(&seg.stages) {
            let Some(s) = self.snaps.get(&(ord, u32::from(sb.slot))) else {
                self.stats.stages_without_snapshot += 1;
                continue;
            };
            self.stats.stages_compared += 1;
            compared = true;
            if let Some(m) = sb.module.module_id
                && m != s.module_id
            {
                if sb.call_link != 0 {
                    self.stats.callprog_module_differs += 1;
                } else if deferred && self.gpu_layout_lenient {
                    // A re-resolved walk read descriptors the GPU built in THIS run: they select
                    // the specialization, so a module that is not the reference's says "not the
                    // reference's run", not "wrong" (TEST ORACLE, as the pointer comparison
                    // below; the offline replay reports it the same way for ops resolved on the
                    // run's own GPU words). What guards the op is validity: the pointer / V#
                    // shape rule below, and the renderer's own refusal of a module it cannot
                    // serve. Counted and logged, not refused.
                    self.stats.deferred_module_differs += 1;
                    all_equal = false;
                    if self.stats.deferred_module_differs <= 16 {
                        eprintln!(
                            "[psvi-oracle] op {ord} slot {} (re-resolved): module {m:016x}, reference {:016x}: reported, not refused (descriptors of this run's GPU)",
                            sb.slot, s.module_id
                        );
                    }
                } else {
                    self.stats.refused_module += 1;
                    why = Some(format!(
                        "oracle op {ord} slot {}: module {m:016x}, reference {:016x}",
                        sb.slot, s.module_id
                    ));
                    break;
                }
            }
            let flat = sb.flat_srt.get(&seg.words);
            if std::env::var("PSVI_RENDER_TRACE_ORD")
                .is_ok_and(|v| v.split(',').any(|x| x.trim().parse::<u64>().ok() == Some(ord)))
            {
                let ud = sb.user_data.get(&seg.words);
                eprintln!(
                    "[trace-ord {ord}] slot {} module {:016x?} (reference {:016x}) user data {:x?}\n[trace-ord {ord}]   flat ours {:x?}\n[trace-ord {ord}]   flat ref  {:x?}\n[trace-ord {ord}]   V# ours {:x?}",
                    sb.slot,
                    sb.module.module_id,
                    s.module_id,
                    ud,
                    &flat[..flat.len().min(64)],
                    &s.flat[..s.flat.len().min(64)],
                    sb.buffers.get(&seg.buffers).iter().map(|b| b.vsharp).collect::<Vec<_>>()
                );
            }
            all_equal &= flat.len() == s.flat.len()
                && flat
                    .iter()
                    .zip(&s.flat)
                    .enumerate()
                    .all(|(k, (a, b))| a == b || s.masked.contains(&k));
            // Re-resolved walks read descriptors the GPU built in this run: allocations of a
            // GPU-side allocator (atomics) may land at other offsets than the reference's while
            // the descriptors are equally valid. There a pointer that differs but is a mapped
            // guest pointer on both sides, and a V# whose words other than the base are equal,
            // are counted (gpu_layout) instead of refused. Garbage (unmapped / non-pointer words,
            // other sizes or formats) is still refused.
            let lenient = deferred && self.gpu_layout_lenient;
            // The rule itself is the renderer's ONE implementation (render::assist, shared with
            // the offline replay's ops resolved on the run's own GPU words).
            let srt_bad = if lenient {
                let acc = seg.op_accesses(w);
                let (accepted, k0) = srt_pointer_mismatch_own_words_addressed(flat, &s.flat, &s.masked, mapped, &|p| {
                    op_addresses(acc, p)
                });
                self.stats.deferred_gpu_layout += u64::from(accepted);
                k0
            } else {
                srt_pointer_mismatch(flat, &s.flat, &s.masked, mapped)
            };
            if let Some(k) = srt_bad {
                self.stats.refused_srt += 1;
                why = Some(format!(
                    "oracle op {ord} slot {}: flat SRT pointer word {k} differs (ours {:x?}, reference {:x?})",
                    sb.slot,
                    &flat[k.min(flat.len())..flat.len().min(k + 4)],
                    &s.flat[k.min(s.flat.len())..s.flat.len().min(k + 4)]
                ));
                break;
            }
            let ours: Vec<[u32; 4]> = sb.buffers.get(&seg.buffers).iter().map(|b| b.vsharp).collect();
            let buf_bad = if lenient {
                // Word 3 (format / out-of-bounds bits) may differ too: the reference's own
                // walk read the block before its GPU wrote it (oracle op 1586 of gold-1b:
                // the capture's write-back holds PSVI's words, not the snapshot's).
                let (accepted, k0) = buffer_base_mismatch_own_words(&ours, &s.buffers, mapped);
                self.stats.deferred_gpu_layout += u64::from(accepted);
                k0
            } else {
                buffer_base_mismatch(&ours, &s.buffers)
            };
            if let Some(k) = buf_bad {
                self.stats.refused_buffer += 1;
                why = Some(format!(
                    "oracle op {ord} slot {}: buffer {k} base differs (ours {:08x?}, reference {:08x?})",
                    sb.slot, ours[k], s.buffers[k]
                ));
                break;
            }
        }
        if deferred && compared {
            self.stats.deferred_compared += 1;
            if why.is_none() {
                self.stats.deferred_equal += 1;
                if all_equal {
                    self.stats.deferred_all_words_equal += 1;
                }
            }
        }
        if let Some(w) = &why
            && self.stats.examples.len() < 40
        {
            self.stats.examples.push(format!("{}{w}", if deferred { "(re-resolved) " } else { "" }));
        }
        why
    }
}
