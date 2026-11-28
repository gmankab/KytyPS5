//! `psvi capture dump`: the decoded packets of one frame, for debugging.

use crate::drive::{Mem, Segment, Sink, Slot};
use psvi_pm4::{
    ApplyStats, CommandMemory, Decoded, Flow, Packet, PacketCtx, RegisterShadow, WalkSummary,
};
use std::io::Write;

pub struct DumpSink<W: Write> {
    pub out: W,
    pub frame: u32,
    pub skip: u64,
    pub limit: u64,
    pub seen: u64,
    pub printed: u64,
    pub open: bool,
}

fn words(v: &[u32], max: usize) -> String {
    let mut s: Vec<String> = v.iter().take(max).map(|x| format!("{x:08x}")).collect();
    if v.len() > max {
        s.push(format!("... ({} dw)", v.len()));
    }
    s.join(" ")
}

impl<W: Write> DumpSink<W> {
    fn active(&self, slot: Slot) -> bool {
        slot == Slot::Frame(self.frame) && self.printed < self.limit
    }
}

impl<W: Write> Sink for DumpSink<W> {
    fn segment_start(&mut self, seg: &Segment) {
        self.open = self.active(seg.slot) && self.seen >= self.skip;
        if self.open {
            let _ = writeln!(
                self.out,
                "-- call {} {:?} queue {:#x} at {:#x}",
                seg.call, seg.kind, seg.queue, seg.start
            );
        }
    }

    fn packet(
        &mut self,
        seg: &Segment,
        ctx: &PacketCtx,
        d: &Decoded<'_>,
        apply: &ApplyStats,
        _shadow: &RegisterShadow,
        mem: &Mem<'_>,
    ) -> Flow {
        if !self.active(seg.slot) {
            return Flow::Continue;
        }
        self.seen += 1;
        if self.seen <= self.skip {
            return Flow::Continue;
        }
        self.printed += 1;
        let indent = "  ".repeat(ctx.depth);
        let pred = if d.predicated { " [pred]" } else { "" };
        let detail = match d.packet {
            Packet::SetReg {
                space,
                offset,
                values,
                ..
            } => {
                format!("{} {offset:#x} = {}", space.name(), words(values, 8))
            }
            Packet::SetRegIndirect {
                space,
                table,
                count,
            } => {
                let mut pairs = vec![0u32; (count.min(6) * 2) as usize];
                let shown = match CommandMemory::read_dwords(mem, table, &mut pairs) {
                    Ok(()) => pairs
                        .chunks(2)
                        .map(|p| format!("{:#x}={:08x}", p[0], p[1]))
                        .collect::<Vec<_>>()
                        .join(" "),
                    Err(e) => format!("unreadable at {:#x}", e.addr),
                };
                format!(
                    "{} table {table:#x} x{count} [{shown}{}] (wrote {} skipped {})",
                    space.name(),
                    if count > 6 { " ..." } else { "" },
                    apply.indirect,
                    apply.skipped
                )
            }
            Packet::Nop { payload }
            | Packet::PushMarker { payload }
            | Packet::PopMarker { payload }
            | Packet::Pssr { payload } => words(payload, 8),
            Packet::WriteData {
                control,
                address,
                data,
                ..
            } => {
                format!(
                    "control {control:#x} addr {address:#x} data {}",
                    words(data, 8)
                )
            }
            Packet::Unknown { opcode, body } | Packet::Malformed { opcode, body } => {
                format!(
                    "opcode {opcode:#04x} header {:#010x} body {}",
                    d.header,
                    words(body, 12)
                )
            }
            p => format!("{p:x?}"),
        };
        let _ = writeln!(
            self.out,
            "{:#012x} {indent}{} ({} dw){pred} {detail}",
            ctx.address,
            d.packet.name(),
            d.size
        );
        Flow::Continue
    }

    fn segment_end(&mut self, _seg: &Segment, s: &WalkSummary) {
        if self.open {
            self.open = false;
            let _ = writeln!(
                self.out,
                "-- end: {:?} ({} packets, {} buffers)",
                s.end, s.packets, s.buffers
            );
        }
    }
}
