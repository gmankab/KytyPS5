//! `psvi capture stats`: per-frame statistics of the walked PM4.

use crate::drive::{Mem, Segment, SegmentKind, Sink, Slot};
use psvi_capture::Call;
use psvi_pm4::{
    ApplyStats, DecodeError, Decoded, Flow, Packet, PacketCtx, RegSpace, RegisterShadow, Stage,
    WalkEnd, WalkSummary,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

#[derive(Default)]
pub struct FrameStats {
    pub packets: u64,
    pub dwords: u64,
    pub ops: BTreeMap<&'static str, u64>,
    pub draws: u64,
    pub dispatch_direct: u64,
    pub dispatch_indirect: u64,
    /// [space][0 direct, 1 indirect]: packets and registers.
    pub reg_packets: [[u64; 2]; 3],
    pub regs: [[u64; 2]; 3],
    pub reg_skipped: u64,
    pub reg_out_of_range: u64,
    pub reg_table_faults: u64,
    pub ib_chain: u64,
    pub ib_call: u64,
    pub branches: u64,
    pub rewinds_passed: u64,
    pub cond_exec: u64,
    pub nops: u64,
    pub nop_payload_dw: u64,
    pub fillers: u64,
    pub predicated: u64,
    pub unknown: BTreeMap<u8, u64>,
    pub malformed: BTreeMap<u8, u64>,
    pub nop_custom: BTreeMap<u8, u64>,
    pub shaders: BTreeSet<(Stage, u64)>,
    pub segments: Vec<(SegmentKind, u64, u64, u64)>, // kind, dwords, packets, buffers
    pub ends: BTreeMap<&'static str, u64>,
    pub max_depth: usize,
    pub submits: u64,
    pub releases: u64,
    pub memory_records: u64,
    pub memory_bytes: u64,
    pub zero_dispatches: u64,
}

#[derive(Default)]
pub struct StatsSink {
    pub frames: BTreeMap<Slot, FrameStats>,
}

impl StatsSink {
    fn frame(&mut self, slot: Slot) -> &mut FrameStats {
        self.frames.entry(slot).or_default()
    }
}

impl Sink for StatsSink {
    fn call(&mut self, slot: Slot, _index: u32, call: &Call<'_>) {
        let f = self.frame(slot);
        match call {
            Call::Submit { .. } => f.submits += 1,
            Call::ReleaseRewind { .. } => f.releases += 1,
            Call::Memory { raw_bytes } => {
                f.memory_records += 1;
                f.memory_bytes += raw_bytes;
            }
            _ => {}
        }
    }

    fn packet(
        &mut self,
        seg: &Segment,
        _ctx: &PacketCtx,
        d: &Decoded<'_>,
        apply: &ApplyStats,
        shadow: &RegisterShadow,
        _mem: &Mem<'_>,
    ) -> Flow {
        let f = self.frame(seg.slot);
        f.packets += 1;
        f.dwords += d.size as u64;
        *f.ops.entry(d.packet.name()).or_default() += 1;
        if d.predicated {
            f.predicated += 1;
        }
        f.reg_skipped += u64::from(apply.skipped);
        f.reg_out_of_range += u64::from(apply.out_of_range);
        f.reg_table_faults += u64::from(apply.table_fault);
        match d.packet {
            Packet::SetReg { space, .. } => {
                f.reg_packets[space.index()][0] += 1;
                f.regs[space.index()][0] += u64::from(apply.direct);
            }
            Packet::SetRegIndirect { space, .. } => {
                f.reg_packets[space.index()][1] += 1;
                f.regs[space.index()][1] += u64::from(apply.indirect);
            }
            Packet::IndirectBuffer { chain: true, .. } => f.ib_chain += 1,
            Packet::IndirectBuffer { chain: false, .. } => f.ib_call += 1,
            Packet::Branch { .. } => f.branches += 1,
            Packet::Rewind { .. } => f.rewinds_passed += 1,
            Packet::CondExec { .. } => f.cond_exec += 1,
            Packet::Nop { payload } => {
                f.nops += 1;
                f.nop_payload_dw += payload.len() as u64;
            }
            Packet::Filler => f.fillers += 1,
            Packet::Unknown { opcode, .. } => *f.unknown.entry(opcode).or_default() += 1,
            Packet::Malformed { opcode, .. } => *f.malformed.entry(opcode).or_default() += 1,
            Packet::NopCustom { r, .. } => *f.nop_custom.entry(r).or_default() += 1,
            Packet::DispatchDirect { x, y, z, .. } => {
                f.dispatch_direct += 1;
                if x == 0 || y == 0 || z == 0 {
                    f.zero_dispatches += 1;
                }
                add_shader(f, shadow, Stage::Cs);
            }
            Packet::DispatchIndirect { .. } => {
                f.dispatch_indirect += 1;
                add_shader(f, shadow, Stage::Cs);
            }
            p if p.is_draw() => {
                f.draws += 1;
                for st in Stage::GRAPHICS {
                    add_shader(f, shadow, st);
                }
            }
            _ => {}
        }
        Flow::Continue
    }

    fn segment_end(&mut self, seg: &Segment, s: &WalkSummary) {
        let f = self.frame(seg.slot);
        f.segments.push((seg.kind, s.dwords, s.packets, s.buffers));
        *f.ends.entry(crate::drive::end_name(&s.end)).or_default() += 1;
        f.max_depth = f.max_depth.max(s.max_depth);
        if let WalkEnd::Error {
            error: DecodeError::NotType3 { .. },
            ..
        } = s.end
        {
            *f.ops.entry("(not type-3)").or_default() += 1;
        }
    }
}

fn add_shader(f: &mut FrameStats, shadow: &RegisterShadow, stage: Stage) {
    if shadow.is_written(RegSpace::Sh, stage.pgm_lo()) {
        let a = shadow.program_address(stage);
        if a != 0 {
            f.shaders.insert((stage, a));
        }
    }
}

fn dist(v: &mut [u64]) -> String {
    if v.is_empty() {
        return "n=0".into();
    }
    v.sort_unstable();
    let sum: u64 = v.iter().sum();
    format!(
        "n={} min={} med={} max={} total={}",
        v.len(),
        v[0],
        v[v.len() / 2],
        v[v.len() - 1],
        sum
    )
}

pub fn report(frames: &BTreeMap<Slot, FrameStats>) -> String {
    let mut o = String::new();
    for (slot, f) in frames {
        if f.packets == 0 && f.submits == 0 && f.releases == 0 {
            continue;
        }
        let _ = writeln!(o, "== frame {slot}");
        let _ = writeln!(
            o,
            "  calls: submits {} rewind-releases {} memory-records {} ({:.1} MiB written)",
            f.submits,
            f.releases,
            f.memory_records,
            f.memory_bytes as f64 / (1 << 20) as f64
        );
        let _ = writeln!(
            o,
            "  packets {} ({} KiB of commands), max call depth {}",
            f.packets,
            f.dwords * 4 / 1024,
            f.max_depth
        );
        let draws: Vec<String> = f
            .ops
            .iter()
            .filter(|(k, _)| k.starts_with("DRAW_"))
            .map(|(k, v)| format!("{k} {v}"))
            .collect();
        let _ = writeln!(o, "  draws {}: {}", f.draws, draws.join(", "));
        let _ = writeln!(
            o,
            "  dispatches {}: direct {} (zero-size {}), indirect {}",
            f.dispatch_direct + f.dispatch_indirect,
            f.dispatch_direct,
            f.zero_dispatches,
            f.dispatch_indirect
        );
        let _ = writeln!(o, "  register writes (packets / registers):");
        let mut tot = [0u64; 2];
        for space in RegSpace::ALL {
            let i = space.index();
            let _ = writeln!(
                o,
                "    {}: direct {} / {}, indirect {} / {}",
                space.name(),
                f.reg_packets[i][0],
                f.regs[i][0],
                f.reg_packets[i][1],
                f.regs[i][1]
            );
            tot[0] += f.regs[i][0];
            tot[1] += f.regs[i][1];
        }
        let _ = writeln!(
            o,
            "    total registers: direct {} indirect {}; skipped (NOP reg/sentinel) {}, out of range {}, unreadable tables {}",
            tot[0], tot[1], f.reg_skipped, f.reg_out_of_range, f.reg_table_faults
        );
        let _ = writeln!(
            o,
            "  control: IB chain {} call {} branch {}, rewinds passed {}, cond-exec {}, NOP {} (payload {} dw), fillers {}, predicated {}",
            f.ib_chain,
            f.ib_call,
            f.branches,
            f.rewinds_passed,
            f.cond_exec,
            f.nops,
            f.nop_payload_dw,
            f.fillers,
            f.predicated
        );
        let g = |k: &str| f.ops.get(k).copied().unwrap_or(0);
        let _ = writeln!(
            o,
            "  sync: RELEASE_MEM {} EVENT_WRITE {} WAIT_REG_MEM {} WAIT_REG_MEM_64 {} ACQUIRE_MEM {} WRITE_DATA {} DMA_DATA {}",
            g("RELEASE_MEM"),
            g("EVENT_WRITE"),
            g("WAIT_REG_MEM"),
            g("WAIT_REG_MEM_64"),
            g("ACQUIRE_MEM"),
            g("WRITE_DATA"),
            g("DMA_DATA")
        );
        let mut by_stage: BTreeMap<Stage, u64> = BTreeMap::new();
        for (st, _) in &f.shaders {
            *by_stage.entry(*st).or_default() += 1;
        }
        let stages: Vec<String> = by_stage
            .iter()
            .map(|(s, n)| format!("{} {n}", s.name()))
            .collect();
        let distinct: BTreeSet<u64> = f.shaders.iter().map(|(_, a)| *a).collect();
        let _ = writeln!(
            o,
            "  distinct shader addresses {} ({})",
            distinct.len(),
            stages.join(", ")
        );
        for kind in [SegmentKind::Submit, SegmentKind::Release] {
            let segs: Vec<_> = f.segments.iter().filter(|s| s.0 == kind).collect();
            let mut bytes: Vec<u64> = segs.iter().map(|s| s.1 * 4).collect();
            let mut bufs: Vec<u64> = segs.iter().map(|s| s.3).collect();
            let _ = writeln!(
                o,
                "  walks from {kind:?}: bytes {}; buffers {}",
                dist(&mut bytes),
                dist(&mut bufs)
            );
        }
        let ends: Vec<String> = f.ends.iter().map(|(k, v)| format!("{k} {v}")).collect();
        let _ = writeln!(o, "  walk ends: {}", ends.join(", "));
        if !f.unknown.is_empty() || !f.malformed.is_empty() || !f.nop_custom.is_empty() {
            let _ = writeln!(
                o,
                "  UNDECODED: unknown opcodes {:?}, malformed {:?}, unknown NOP codes {:?}",
                hex_map(&f.unknown),
                hex_map(&f.malformed),
                hex_map(&f.nop_custom)
            );
        }
        let _ = writeln!(o, "  opcode histogram:");
        let mut ops: Vec<_> = f.ops.iter().collect();
        ops.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        for (k, v) in ops {
            let _ = writeln!(o, "    {v:>8} {k}");
        }
    }
    o
}

fn hex_map(m: &BTreeMap<u8, u64>) -> Vec<String> {
    m.iter().map(|(k, v)| format!("{k:#04x}:{v}")).collect()
}
