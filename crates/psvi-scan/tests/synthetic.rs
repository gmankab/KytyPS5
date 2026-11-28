//! Scan tests on synthetic command streams built with psvi-pm4's encoder (no real data).

use psvi_ir::state::{Group, RegSpace as IrSpace};
use psvi_ir::{
    DataSource, DispatchKind, DrawKind, IntakeEvent, IntakeKind, Op, RegRef, SegmentEnd,
    SegmentOutput, SegmentStart, UnsupportedReason,
};
use psvi_pm4::decode::{AgcMarker, Decoded, Packet};
use psvi_pm4::encode::Builder;
use psvi_pm4::regs::RegSpace;
use psvi_pm4::walk::{CommandMemory, FlatMemory, Flow, PacketCtx, Visitor, Walker};
use psvi_pm4::{DecodeOptions, RegisterShadow};
use psvi_scan::{Budgets, C, ScanConfig, Scanner};

const BASE: u64 = 0x1_0000_0000;

fn a(dw: usize) -> u64 {
    BASE + dw as u64 * 4
}

fn mem() -> FlatMemory {
    FlatMemory {
        base: BASE,
        dw: vec![0; 1 << 16],
    }
}

fn put(m: &mut FlatMemory, at: usize, dw: &[u32]) {
    m.dw[at..at + dw.len()].copy_from_slice(dw);
}

fn sh(offset: u32, values: &[u32]) -> Packet<'_> {
    Packet::SetReg {
        space: RegSpace::Sh,
        index_form: false,
        offset,
        values,
    }
}

fn cx(offset: u32, values: &[u32]) -> Packet<'_> {
    Packet::SetReg {
        space: RegSpace::Context,
        index_form: false,
        offset,
        values,
    }
}

fn draw() -> Packet<'static> {
    Packet::DrawIndexAuto {
        vertex_count: 3,
        initiator: 2,
    }
}

fn release_mem(address: u64, data: u64, data_sel: u32) -> Packet<'static> {
    Packet::ReleaseMem {
        event_type: 0x28,
        event_index: 5,
        gcr_cntl: 0x30e,
        cache_policy: 0,
        dst_sel: 0,
        int_sel: 0,
        data_sel,
        address,
        data,
        int_ctx_id: 0,
    }
}

/// Runs events, collecting every segment output.
fn run(scanner: &mut Scanner, events: &[(IntakeKind, &FlatMemory)]) -> Vec<SegmentOutput> {
    let mut outs = Vec::new();
    for (i, (kind, m)) in events.iter().enumerate() {
        let ev = IntakeEvent::new(i as u64, i as u32, *kind);
        scanner
            .on_event(&ev, *m, &mut |o: &SegmentOutput| {
                o.validate().unwrap();
                outs.push(o.clone());
            })
            .unwrap();
    }
    outs
}

fn submit(b: &Builder, at: usize) -> IntakeKind {
    IntakeKind::Submit {
        queue: 0,
        addr: a(at),
        dwords: b.dw.len() as u32,
    }
}

fn draws(o: &SegmentOutput) -> Vec<psvi_ir::DrawRecord> {
    o.ops
        .iter()
        .filter_map(|op| if let Op::Draw(d) = op { Some(*d) } else { None })
        .collect()
}

#[test]
fn consecutive_draws_share_state_groups() {
    let mut b = Builder::new();
    b.push(cx(0x318, &[0x1000])); // CB_COLOR0_BASE
    b.push(cx(0x08E, &[0xf])); // CB_TARGET_MASK: slot 0
    b.push(sh(0x008, &[0x100, 0])); // PGM_LO/HI_PS
    b.push(sh(0x00B, &[4 << 1])); // RSRC2_PS: 4 user SGPRs
    b.push(sh(0x00C, &[1, 2, 3, 4, 99])); // 5 written, 4 used
    b.push(draw());
    b.push(sh(0x00C, &[5, 6, 7, 8]));
    b.push(draw());
    b.push(cx(0x318, &[0x2000]));
    b.push(draw());
    let mut m = mem();
    put(&mut m, 0, &b.dw);
    let mut s = Scanner::new(ScanConfig::default());
    let outs = run(&mut s, &[(submit(&b, 0), &m)]);
    assert_eq!(outs.len(), 1);
    let o = &outs[0];
    assert_eq!(o.segment.end, Some(SegmentEnd::Done));
    let d = draws(o);
    assert_eq!(d.len(), 3);
    assert_eq!(
        d[0].snapshot, d[1].snapshot,
        "user-data-only change shares the snapshot"
    );
    assert_ne!(d[1].snapshot, d[2].snapshot);
    assert_eq!(o.snapshots.len(), 2);
    // First draw: one version per group; third draw: only the render-target group.
    assert_eq!(o.groups.len(), Group::ALL.len() + 1);
    assert_eq!(o.groups.last().unwrap().group, Group::RenderTargets);
    let (s0, s1) = (o.snapshots[0], o.snapshots[1]);
    for g in Group::ALL {
        assert_eq!(
            s0.group(g) == s1.group(g),
            g != Group::RenderTargets,
            "{g:?}"
        );
    }
    let rt = o.groups.last().unwrap();
    let pos = Group::RenderTargets
        .position(IrSpace::Context, 0x318)
        .unwrap();
    assert_eq!(o.group_values(rt)[pos], 0x2000);
    assert_eq!(d[0].user_data.counts, [4, 0, 0, 0]);
    assert_eq!(
        &o.user_data[d[0].user_data.range(psvi_ir::UdStage::Ps)],
        &[1, 2, 3, 4]
    );
    assert_eq!(
        &o.user_data[d[1].user_data.range(psvi_ir::UdStage::Ps)],
        &[5, 6, 7, 8]
    );
    assert_eq!(d[0].color_slots, 1);
    assert_eq!(s.counters().get(C::Draws), 3);
    assert_eq!(s.counters().get(C::RegShUserData), 9);
}

#[test]
fn table_cache_hits_and_invalidates_on_new_contents() {
    let mut b = Builder::new();
    b.push(Packet::SetRegIndirect {
        space: RegSpace::Sh,
        table: a(0x1000),
        count: 3,
    });
    b.push(draw());
    let mut m1 = mem();
    put(&mut m1, 0, &b.dw);
    // PGM_LO_PS, PGM_HI_PS (with a selector bit set), and a sentinel entry.
    put(&mut m1, 0x1000, &[0x8, 0x100, 0x1000_0009, 0, u32::MAX, 7]);
    let mut m2 = m1.clone();
    put(&mut m2, 0x1000, &[0x8, 0x200]);
    let mut s = Scanner::new(ScanConfig::default());
    let ev = submit(&b, 0);
    let outs = run(&mut s, &[(ev, &m1), (ev, &m1), (ev, &m2)]);
    let c = s.counters();
    assert_eq!(
        (
            c.get(C::TableHits),
            c.get(C::TableMisses),
            c.get(C::TableContentChanges)
        ),
        (1, 2, 1)
    );
    assert_eq!(c.get(C::RegSkipped), 3);
    assert_eq!(s.register_file(0).unwrap().get(RegSpace::Sh, 0x8), 0x200);
    // The shader group got a new version only when the contents changed.
    let shader_versions: Vec<usize> = outs
        .iter()
        .map(|o| {
            o.groups
                .iter()
                .filter(|v| v.group == Group::GfxPrograms)
                .count()
        })
        .collect();
    assert_eq!(shader_versions, vec![1, 0, 1]);
    assert_eq!(s.table_cache_len(), 2);
}

/// Builds a released-chain scenario: buffer 0 parks on a REWIND whose chain is patched later.
struct Chain {
    rewind0: u64,
    b0: Vec<u32>,
}

fn chain_start() -> Chain {
    let mut b0 = Builder::new();
    b0.push(sh(0x00B, &[4 << 1]));
    let rewind0 = a(b0.pos());
    b0.push(Packet::Rewind {
        released: false,
        offload: false,
    });
    b0.push(Packet::IndirectBuffer {
        address: 0,
        dwords: 0,
        chain: true,
        control: 0,
    });
    Chain { rewind0, b0: b0.dw }
}

fn release_patch(m: &mut FlatMemory, chain: &Chain, target: usize, dwords: u32) {
    let r = ((chain.rewind0 - BASE) / 4) as usize;
    m.dw[r + 1] |= 0x8000_0000;
    let mut ib = Builder::new();
    ib.push(Packet::IndirectBuffer {
        address: a(target),
        dwords,
        chain: true,
        control: 0,
    });
    put(m, r + 2, &ib.dw);
}

#[test]
fn late_user_data_and_label_are_read_from_released_bytes() {
    let ch = chain_start();
    let label_addr = a(0x8000);
    let final_label = 0x0000_0000_0000_0042u64;
    let build = |ud: &[u32], label: u64| {
        let mut b = Builder::new();
        b.push(sh(0x00C, ud));
        b.push(draw());
        b.push(release_mem(label_addr, label, 2));
        b.push(Packet::Nop { payload: &[0, 0] });
        b.push(Packet::Rewind {
            released: false,
            offload: false,
        });
        b.push(Packet::IndirectBuffer {
            address: 0,
            dwords: 0,
            chain: true,
            control: 0,
        });
        b
    };
    // At submit time the next buffer exists with reserved-but-unfilled user data and the
    // placeholder label (K2 §2G, K4 §2.1); at release it is final.
    let early = build(&[0, 0, 0, 0], 0xFFFF_FFFF_FFFF_FFFE);
    let late = build(&[11, 12, 13, 14], final_label);
    let mut m1 = mem();
    put(&mut m1, 0, &ch.b0);
    put(&mut m1, 0x400, &early.dw);
    let mut m2 = m1.clone();
    put(&mut m2, 0x400, &late.dw);
    release_patch(&mut m2, &ch, 0x400, late.dw.len() as u32);
    let mut s = Scanner::new(ScanConfig::default());
    let sub = IntakeKind::Submit {
        queue: 0,
        addr: a(0),
        dwords: ch.b0.len() as u32,
    };
    let outs = run(
        &mut s,
        &[
            (sub, &m1),
            (IntakeKind::Release { rewind: ch.rewind0 }, &m2),
        ],
    );
    assert_eq!(outs.len(), 2);
    assert_eq!(
        outs[0].segment.end,
        Some(SegmentEnd::Suspended { rewind: ch.rewind0 })
    );
    let o = &outs[1];
    assert_eq!(o.segment.start, Some(SegmentStart::Release));
    assert_eq!(o.segment.seq, 1);
    let d = draws(o);
    assert_eq!(
        &o.user_data[d[0].user_data.range(psvi_ir::UdStage::Ps)],
        &[11, 12, 13, 14]
    );
    let label = o.segment.label.unwrap();
    assert_eq!(
        (label.address, label.value, label.is64),
        (label_addr, final_label, true)
    );
    assert_eq!(s.counters().get(C::PlaceholderLabels), 0);
    assert_eq!(s.counters().get(C::TailMismatch), 0);
    // Spans: the released REWIND + chain, then the new buffer up to the next REWIND.
    assert_eq!(o.segment.spans[0].addr, ch.rewind0);
    assert_eq!(o.segment.spans[1].addr, a(0x400));
    let tail_rewind = a(0x400 + late.dw.len() - 6);
    assert_eq!(
        o.segment.end,
        Some(SegmentEnd::Suspended {
            rewind: tail_rewind
        })
    );
    assert_eq!(o.segment.spans[1].end(), tail_rewind);
    assert_eq!(s.counters().get(C::RewindsPassed), 1);
}

#[test]
fn drain_pattern_is_recognised() {
    let addr = a(0x9000);
    let build = |value: u32, between: bool, wait_addr: u64| {
        let mut b = Builder::new();
        b.push(release_mem(addr, 7, 1));
        if between {
            b.push(sh(0x240, &[1]));
        }
        b.agc_wait_reg_mem32(wait_addr, 3, value, u32::MAX);
        b.push(Packet::AcquireMem {
            coher_cntl: 0,
            size: 0,
            base: 0,
            poll_interval: 10,
            gcr_cntl: Some(0),
        });
        b
    };
    let cases = [
        (7, false, addr, true),
        (8, false, addr, false),
        (7, true, addr, false),
        (7, false, addr + 32, false),
    ];
    for (value, between, wait_addr, drain) in cases {
        let b = build(value, between, wait_addr);
        let mut m = mem();
        put(&mut m, 0, &b.dw);
        let mut s = Scanner::new(ScanConfig::default());
        let outs = run(&mut s, &[(submit(&b, 0), &m)]);
        let names: Vec<&str> = outs[0].ops.iter().map(|o| o.name()).collect();
        if drain {
            assert_eq!(names, ["drain", "acquire-mem"]);
            let Op::Drain {
                address,
                value,
                is64,
                ..
            } = outs[0].ops[0]
            else {
                panic!()
            };
            assert_eq!((address, value, is64), (addr, 7, false));
            assert_eq!(s.counters().get(C::LabelWrites), 0);
        } else {
            assert_eq!(
                names,
                ["label-write", "wait-reg-mem", "acquire-mem"],
                "{value} {between} {wait_addr:#x}"
            );
            assert!(matches!(
                outs[0].ops[0],
                Op::LabelWrite {
                    data: DataSource::Imm32(7),
                    ..
                }
            ));
        }
    }
}

#[test]
fn self_containment_reports_inherited_consumed_registers_only() {
    let ch = chain_start();
    let mut b0 = Builder::new();
    b0.push(cx(0x200, &[0x77])); // DB_DEPTH_CONTROL
    b0.push(cx(0x08E, &[0xf])); // CB_TARGET_MASK: slot 0 only
    b0.push(cx(0x318 + 4 * 0xF, &[0x4444])); // CB_COLOR4_BASE: slot 4, disabled
    b0.push(sh(0x00B, &[4 << 1])); // RSRC2_PS: 4 user SGPRs
    b0.push(sh(0x00C, &[1, 2, 3, 4, 5, 6, 7, 8])); // words 4..7 unused
    b0.push(draw());
    let rewind0 = a(b0.pos());
    b0.push(Packet::Rewind {
        released: false,
        offload: false,
    });
    b0.push(Packet::IndirectBuffer {
        address: 0,
        dwords: 0,
        chain: true,
        control: 0,
    });
    let mut b1 = Builder::new();
    b1.push(sh(0x00C, &[9])); // rewrites word 0 only
    b1.push(draw());
    b1.push(draw());
    let mut m1 = mem();
    put(&mut m1, 0, &b0.dw);
    let mut m2 = m1.clone();
    let ch = Chain { rewind0, ..ch };
    release_patch(&mut m2, &ch, 0x400, b1.dw.len() as u32);
    put(&mut m2, 0x400, &b1.dw);
    let mut s = Scanner::new(ScanConfig::verify());
    let outs = run(
        &mut s,
        &[
            (submit(&b0, 0), &m1),
            (IntakeKind::Release { rewind: rewind0 }, &m2),
        ],
    );
    assert!(
        outs[0].verify.read_before_write.is_empty(),
        "the first segment writes all it reads"
    );
    let rbw = &outs[1].verify.read_before_write;
    let has = |space, offset| rbw.contains(&RegRef { space, offset });
    assert!(has(IrSpace::Context, 0x200));
    assert!(has(IrSpace::Context, 0x08E));
    assert!(has(IrSpace::Sh, 0x00B));
    assert!(has(IrSpace::Sh, 0x00D) && has(IrSpace::Sh, 0x00F));
    assert!(!has(IrSpace::Sh, 0x00C), "rewritten in the segment");
    assert!(
        !has(IrSpace::Sh, 0x010),
        "user-data word beyond the shader's count"
    );
    assert!(
        !has(IrSpace::Context, 0x318 + 4 * 0xF),
        "disabled colour slot"
    );
    assert!(has(IrSpace::Sh, 0x00E));
    assert_eq!(rbw.len(), 6, "{rbw:?}");
}

#[test]
fn malformed_chains_hit_budgets_without_panicking() {
    // A chain to itself.
    let mut b = Builder::new();
    b.push(Packet::Nop { payload: &[] });
    b.push(Packet::IndirectBuffer {
        address: a(0),
        dwords: 5,
        chain: true,
        control: 0,
    });
    let mut m = mem();
    put(&mut m, 0, &b.dw);
    let cfg = ScanConfig {
        budgets: Budgets {
            max_buffers_per_segment: 1000,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut s = Scanner::new(cfg);
    let outs = run(
        &mut s,
        &[
            (submit(&b, 0), &m),
            (IntakeKind::Release { rewind: a(0) }, &m),
        ],
    );
    assert_eq!(outs.len(), 1);
    assert!(matches!(
        outs[0].segment.end,
        Some(SegmentEnd::Limit { .. })
    ));
    assert!(matches!(
        outs[0].ops.last(),
        Some(Op::Unsupported {
            reason: UnsupportedReason::Budget,
            ..
        })
    ));
    assert_eq!(s.counters().get(C::ReleasesOnFaulted), 1);
    // A chain into unmapped memory, a truncated packet, an unknown opcode.
    let mut b = Builder::new();
    b.push(Packet::Unknown {
        opcode: 0x77,
        body: &[1, 2],
    });
    b.push(Packet::IndirectBuffer {
        address: 0xdead_0000,
        dwords: 4,
        chain: true,
        control: 0,
    });
    let mut m = mem();
    put(&mut m, 0, &b.dw);
    let mut s = Scanner::new(ScanConfig::default());
    let outs = run(&mut s, &[(submit(&b, 0), &m)]);
    assert!(matches!(
        outs[0].segment.end,
        Some(SegmentEnd::Fault { .. })
    ));
    assert_eq!(s.counters().reason(UnsupportedReason::UnknownOpcode), 1);
    assert_eq!(s.counters().unknown_opcodes[0x77], 1);
    let mut m = mem();
    put(&mut m, 0, &[0xC010_7600]); // SET_SH_REG claiming 18 dwords
    let mut s = Scanner::new(ScanConfig::default());
    let outs = run(
        &mut s,
        &[(
            IntakeKind::Submit {
                queue: 0,
                addr: a(0),
                dwords: 4,
            },
            &m,
        )],
    );
    assert!(matches!(
        outs[0].segment.end,
        Some(SegmentEnd::DecodeError { .. })
    ));
}

#[test]
fn ops_and_cp_state() {
    let mut b = Builder::new();
    b.push(Packet::SetBase {
        index: 1,
        address: 0x5000,
        shader_type: 0,
    });
    b.push(Packet::SetBase {
        index: 1,
        address: 0x6000,
        shader_type: 1,
    });
    b.push(Packet::NumInstances { count: 4 });
    b.push(Packet::DrawIndirect {
        indexed: false,
        data_offset: 0x20,
        vertex_offset_reg: 0x10,
        instance_offset_reg: 0x11,
        index_offset_reg: None,
        initiator: 2,
    });
    b.push(Packet::DispatchIndirect {
        args: psvi_pm4::DispatchArgs::Offset(0x40),
        initiator: 1,
    });
    b.push(Packet::WriteData {
        control: 0x500,
        dst_sel: 5,
        address: 0x7000,
        data: &[1, 2, 3],
    });
    b.push(Packet::CondExec {
        address: a(0x9000),
        exec_dwords: 0,
    });
    let mut m = mem();
    put(&mut m, 0, &b.dw);
    m.dw[0x9000] = 1;
    let mut s = Scanner::new(ScanConfig::default());
    let outs = run(&mut s, &[(submit(&b, 0), &m)]);
    let o = &outs[0];
    let Op::Draw(d) = o.ops[0] else { panic!() };
    assert_eq!(d.instances, 4);
    assert!(matches!(
        d.kind,
        DrawKind::Indirect {
            base: 0x5000,
            data_offset: 0x20,
            ..
        }
    ));
    assert!(
        matches!(o.ops[1], Op::Dispatch(x) if x.kind == DispatchKind::Indirect { base: 0x6000, offset: 0x40 })
    );
    let Op::WriteData {
        payload_start, len, ..
    } = o.ops[2]
    else {
        panic!()
    };
    assert_eq!(
        &o.payload[payload_start as usize..][..len as usize],
        &[1, 2, 3]
    );
    assert!(matches!(
        o.ops[3],
        Op::Unsupported {
            reason: UnsupportedReason::CondExec,
            ..
        }
    ));
    assert_eq!(s.counters().get(C::ExpectedAbsentSeen), 1);
}

// ---------------------------------------------------------------------------------------------
// Property tests (hand-rolled generator, deterministic seeds).

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// A random but well-formed command buffer at dword 0 plus register tables, mixing every
/// register form with draws, dispatches and sync packets.
fn random_stream(rng: &mut Rng) -> (FlatMemory, Builder) {
    let mut m = mem();
    let mut b = Builder::new();
    let mut table_at = 0x4000usize;
    let n = 50 + rng.below(400);
    let mut vals = Vec::new();
    for _ in 0..n {
        match rng.below(14) {
            0..=3 => {
                let space = RegSpace::ALL[rng.below(3) as usize];
                let max = if space == RegSpace::Uconfig {
                    0x400
                } else {
                    space.size() as u64
                };
                let offset = if rng.below(20) == 0 {
                    space.nop_offset()
                } else {
                    rng.below(max + 4) as u32
                };
                vals.clear();
                for _ in 0..1 + rng.below(8) {
                    vals.push(rng.next() as u32);
                }
                b.push(Packet::SetReg {
                    space,
                    index_form: false,
                    offset,
                    values: &vals,
                });
            }
            4..=5 => {
                let space = RegSpace::ALL[rng.below(3) as usize];
                let count = rng.below(12) as u32;
                let addr = a(table_at);
                for _ in 0..count {
                    let off = match rng.below(10) {
                        0 => u32::MAX,
                        1 => space.nop_offset(),
                        2 => (rng.below(space.size() as u64) as u32) | 0x1000_0000,
                        _ => rng.below(space.size() as u64 + 2) as u32,
                    };
                    m.dw[table_at] = off;
                    m.dw[table_at + 1] = rng.next() as u32;
                    table_at += 2;
                }
                // Sometimes reuse an older table address (cache hits).
                let addr = if rng.below(3) == 0 { a(0x4000) } else { addr };
                b.push(Packet::SetRegIndirect {
                    space,
                    table: addr,
                    count,
                });
            }
            6..=7 => {
                b.push(draw());
            }
            8 => {
                b.push(Packet::DispatchDirect {
                    x: 1,
                    y: 2,
                    z: 3,
                    initiator: 1,
                });
            }
            9 => {
                b.push(release_mem(
                    a(0x9000),
                    rng.below(4),
                    1 + rng.below(2) as u32,
                ));
            }
            10 => {
                b.agc_wait_reg_mem32(a(0x9000), 3, rng.below(4) as u32, u32::MAX);
            }
            11 => {
                b.push(Packet::Nop { payload: &[1, 2] });
            }
            12 => {
                b.push(Packet::ContextState {
                    op: rng.below(4) as u32,
                    payload: &[0],
                });
            }
            _ => {
                b.push(Packet::EventWrite {
                    event_type: 4,
                    event_index: 0,
                    address: None,
                });
            }
        }
        if table_at > 0xF000 {
            table_at = 0x4000;
        }
    }
    put(&mut m, 0, &b.dw);
    (m, b)
}

/// Reference: psvi-pm4's register shadow applied over the same walk, hashed at every draw /
/// dispatch.
struct Reference<'m> {
    shadow: RegisterShadow,
    mem: &'m FlatMemory,
    hashes: Vec<psvi_ir::RegHashes>,
}

impl Visitor for Reference<'_> {
    fn packet(&mut self, _: &PacketCtx, d: &Decoded<'_>) -> Flow {
        self.shadow
            .apply(&d.packet, Some(self.mem as &dyn CommandMemory));
        if d.packet.is_draw() || d.packet.is_dispatch() {
            self.hashes
                .push(psvi_scan::regfile::oracle_hashes(&self.shadow));
        }
        Flow::Continue
    }
}

#[test]
fn register_state_matches_the_pm4_shadow_on_random_streams() {
    for seed in 1..60u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let (mut m, mut b) = random_stream(&mut rng);
        b.push(draw()); // so the last group versions describe the final register file
        put(&mut m, 0, &b.dw);
        // psvi-pm4's shadow applies resets.
        let cfg = ScanConfig {
            hash_every_op: true,
            hash_segments: true,
            apply_resets: true,
            ..Default::default()
        };
        let mut s = Scanner::new(cfg);
        let outs = run(&mut s, &[(submit(&b, 0), &m)]);
        let mine: Vec<psvi_ir::RegHashes> = outs
            .iter()
            .flat_map(|o| o.verify.op_hashes.iter().map(|h| h.hashes))
            .collect();
        let mut r = Reference {
            shadow: RegisterShadow::new(),
            mem: &m,
            hashes: Vec::new(),
        };
        Walker::new(DecodeOptions::default()).walk(&m, a(0), b.dw.len() as u32, &mut r);
        if mine != r.hashes {
            let i = mine
                .iter()
                .zip(&r.hashes)
                .position(|(x, y)| x != y)
                .unwrap_or(0);
            // Re-run the reference up to op i and compare files.
            struct Upto<'m> {
                shadow: RegisterShadow,
                mem: &'m FlatMemory,
                n: usize,
                stop: usize,
                at: u64,
            }
            impl Visitor for Upto<'_> {
                fn packet(&mut self, c: &PacketCtx, d: &Decoded<'_>) -> Flow {
                    self.shadow
                        .apply(&d.packet, Some(self.mem as &dyn CommandMemory));
                    if d.packet.is_draw() || d.packet.is_dispatch() {
                        if self.n == self.stop {
                            self.at = c.address;
                            return Flow::Stop;
                        }
                        self.n += 1;
                    }
                    Flow::Continue
                }
            }
            let mut u = Upto {
                shadow: RegisterShadow::new(),
                mem: &m,
                n: 0,
                stop: i,
                at: 0,
            };
            Walker::new(DecodeOptions::default()).walk(&m, a(0), b.dw.len() as u32, &mut u);
            let mut s2 = Scanner::new(ScanConfig::default());
            let cut = ((u.at - BASE) / 4) as u32;
            run(
                &mut s2,
                &[(
                    IntakeKind::Submit {
                        queue: 0,
                        addr: a(0),
                        dwords: cut,
                    },
                    &m,
                )],
            );
            let d = s2.register_file(0).unwrap().to_shadow().diff(&u.shadow);
            panic!(
                "seed {seed}: op {i} at {:#x}: diff (old = reference) {:?}",
                u.at,
                &d[..d.len().min(8)]
            );
        }
        assert_eq!(
            outs.last().unwrap().verify.reg_hashes_after,
            psvi_scan::regfile::oracle_hashes(&r.shadow),
            "seed {seed}"
        );
        // Group versions reproduce the register file at each op.
        let rf = s.register_file(0).unwrap();
        let mut latest = std::collections::HashMap::new();
        for o in &outs {
            for v in &o.groups {
                latest.insert(v.group, o.group_values(v).to_vec());
            }
        }
        for (g, vals) in latest {
            let mut at = 0;
            for rg in g.ranges() {
                let sp = match rg.space {
                    IrSpace::Context => RegSpace::Context,
                    IrSpace::Sh => RegSpace::Sh,
                    IrSpace::Uconfig => RegSpace::Uconfig,
                };
                assert_eq!(
                    &vals[at..at + rg.len()],
                    &rf.values(sp)[rg.start as usize..rg.end as usize]
                );
                at += rg.len();
            }
        }
    }
}

#[test]
fn arbitrary_memory_and_events_never_panic_and_stay_in_budget() {
    for seed in 1..200u64 {
        let mut rng = Rng(seed.wrapping_mul(0x2545_F491_4F6C_DD1D));
        let mut m = mem();
        // Random dwords with a bias to type-3 headers of plausible opcodes.
        for d in m.dw.iter_mut().take(0x2000) {
            *d = match rng.below(4) {
                0 => 0xC000_0000 | ((rng.below(16) as u32) << 16) | ((rng.below(256) as u32) << 8),
                1 => (BASE as u32).wrapping_add(rng.below(0x8000) as u32 * 4),
                _ => rng.next() as u32,
            };
        }
        let cfg = ScanConfig {
            budgets: Budgets {
                max_packets_per_segment: 5000,
                max_buffers_per_segment: 200,
                max_ops_per_segment: 300,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut s = Scanner::new(cfg);
        let mut evs = Vec::new();
        for _ in 0..20 {
            let k = match rng.below(4) {
                0 | 1 => IntakeKind::Submit {
                    queue: if rng.below(4) == 0 { 0x20 } else { 0 },
                    addr: a(rng.below(0x2000) as usize),
                    dwords: rng.below(0x800) as u32,
                },
                2 => IntakeKind::Release {
                    rewind: a(rng.below(0x2000) as usize),
                },
                _ => IntakeKind::SuspendPoint,
            };
            evs.push((k, &m));
        }
        for o in run(&mut s, &evs) {
            assert!(o.ops.len() <= 302, "seed {seed}: {} ops", o.ops.len());
            assert!(o.segment.packets <= 5000);
        }
    }
}

#[test]
fn output_stream_is_deterministic() {
    let encode_run = || {
        let mut bytes = Vec::new();
        for seed in 1..20u64 {
            let mut rng = Rng(seed * 7919);
            let (m, b) = random_stream(&mut rng);
            let mut s = Scanner::new(ScanConfig {
                hash_every_op: true,
                ..Default::default()
            });
            for o in run(&mut s, &[(submit(&b, 0), &m), (submit(&b, 0), &m)]) {
                psvi_ir::codec::append(&o, &mut bytes).unwrap();
            }
        }
        bytes
    };
    let x = encode_run();
    assert!(!x.is_empty());
    assert_eq!(x, encode_run());
}

#[test]
fn kind_names_match_the_decoder() {
    let pool = [1u32, 2, 3, 4];
    let packets = [
        Packet::Filler,
        Packet::Nop { payload: &pool },
        Packet::PushMarker { payload: &pool },
        Packet::ContextState {
            op: 1,
            payload: &pool,
        },
        Packet::Pssr { payload: &pool },
        Packet::NopCustom {
            r: 3,
            payload: &pool,
        },
        cx(1, &pool),
        sh(1, &pool),
        Packet::SetReg {
            space: RegSpace::Uconfig,
            index_form: true,
            offset: 1,
            values: &pool,
        },
        Packet::SetRegIndirect {
            space: RegSpace::Uconfig,
            table: 0,
            count: 0,
        },
        Packet::Agc(AgcMarker::WaitBegin32 { address: 0 }),
        Packet::Agc(AgcMarker::DrawEnd),
        Packet::ResetQueue { op: 0 },
        Packet::SetBase {
            index: 1,
            address: 0,
            shader_type: 0,
        },
        Packet::DrawIndexOffset2 {
            max_index_count: 0,
            index_offset: 0,
            index_count: 0,
            initiator: 0,
        },
        Packet::DrawIndirect {
            indexed: true,
            data_offset: 0,
            vertex_offset_reg: 0,
            instance_offset_reg: 0,
            index_offset_reg: None,
            initiator: 0,
        },
        Packet::IndirectBuffer {
            address: 0,
            dwords: 0,
            chain: false,
            control: 0,
        },
        Packet::WaitRegMem {
            is64: true,
            control: 0,
            function: 0,
            address: 0,
            reference: 0,
            mask: 0,
            poll_interval: 0,
        },
        Packet::PfpSyncMe,
        Packet::Unknown {
            opcode: 1,
            body: &pool,
        },
        Packet::Malformed {
            opcode: 1,
            body: &pool,
        },
    ];
    for p in packets {
        assert_eq!(
            psvi_scan::kinds::NAMES[psvi_scan::kinds::index(&p)],
            p.name()
        );
    }
    assert_eq!(psvi_scan::kinds::NAMES.len(), psvi_scan::kinds::COUNT);
    for n in psvi_title::EXPECTED_ABSENT {
        assert!(psvi_scan::kinds::by_name(n).is_some(), "{n}");
    }
}

#[test]
fn queued_submits_and_release_bookkeeping() {
    let ch = chain_start();
    let mut m1 = mem();
    put(&mut m1, 0, &ch.b0);
    let mut other = Builder::new();
    other.push(draw());
    put(&mut m1, 0x600, &other.dw);
    let mut m2 = m1.clone();
    let mut b1 = Builder::new();
    b1.push(draw());
    put(&mut m2, 0x400, &b1.dw);
    release_patch(&mut m2, &ch, 0x400, b1.dw.len() as u32);
    let mut s = Scanner::new(ScanConfig::default());
    let sub0 = IntakeKind::Submit {
        queue: 0,
        addr: a(0),
        dwords: ch.b0.len() as u32,
    };
    let outs = run(
        &mut s,
        &[
            (sub0, &m1),
            (submit(&other, 0x600), &m1), // waits behind the parked walk
            (IntakeKind::Release { rewind: a(0x7777) }, &m1), // not released in memory: no progress
            (IntakeKind::Release { rewind: ch.rewind0 }, &m2),
            (
                IntakeKind::ComputeSubmit {
                    queue: 0x20,
                    addr: a(0x600),
                    dwords: other.dw.len() as u32,
                },
                &m2,
            ),
        ],
    );
    let starts: Vec<_> = outs
        .iter()
        .map(|o| (o.segment.queue, o.segment.start.unwrap()))
        .collect();
    assert_eq!(
        starts,
        [
            (0, SegmentStart::Submit),
            (0, SegmentStart::Release),
            (0, SegmentStart::Queued),
            (0x20, SegmentStart::Submit)
        ]
    );
    let c = s.counters();
    assert_eq!(
        (
            c.get(C::SubmitsQueued),
            c.get(C::EmptyResumes),
            c.get(C::ReleasesMismatched)
        ),
        (1, 1, 1)
    );
    let seqs: Vec<u32> = outs.iter().map(|o| o.segment.seq).collect();
    assert_eq!(seqs, [0, 1, 2, 3]);
}

#[test]
fn state_resets_are_ops_and_optional() {
    let mut b = Builder::new();
    b.push(cx(0x200, &[5]));
    b.push(Packet::ContextState {
        op: 0,
        payload: &[0, 0],
    });
    b.push(Packet::ClearState { value: 0 });
    b.push(draw());
    let mut m = mem();
    put(&mut m, 0, &b.dw);
    // (apply_resets, raw_shadow): legacy raw file; production view; verify (view + raw shadow).
    for (apply, raw) in [(false, false), (true, false), (true, true)] {
        let mut s = Scanner::new(ScanConfig {
            apply_resets: apply,
            raw_shadow: raw,
            hash_segments: true,
            ..Default::default()
        });
        let outs = run(&mut s, &[(submit(&b, 0), &m)]);
        let names: Vec<&str> = outs[0].ops.iter().map(|o| o.name()).collect();
        assert_eq!(names, ["context-state", "context-state", "draw"]);
        // The resolving view reflects resets when they are applied.
        let view = s.resolving_file(0).unwrap();
        assert_eq!(
            view.get(RegSpace::Context, 0x200),
            if apply { 0 } else { 5 }
        );
        assert_eq!(view.is_written(RegSpace::Context, 0x200), !apply);
        // The verification file is the raw shadow when kept, else the view.
        let rf = s.register_file(0).unwrap();
        let raw_value = !apply || raw;
        assert_eq!(
            rf.get(RegSpace::Context, 0x200),
            if raw_value { 5 } else { 0 }
        );
        assert_eq!(rf.hashes_uncached(), outs[0].verify.reg_hashes_after);
        // Snapshots are cut from the view.
        let grp = psvi_ir::Group::of(psvi_ir::RegSpace::Context, 0x200).unwrap();
        let g = outs[0].groups.iter().find(|v| v.group == grp).unwrap();
        let pos = grp.position(psvi_ir::RegSpace::Context, 0x200).unwrap();
        assert_eq!(outs[0].group_values(g)[pos], if apply { 0 } else { 5 });
    }
}

#[test]
fn flip_packets_end_frames_and_watermark_retires_old_state() {
    let mut b = Builder::new();
    b.push(cx(0x200, &[1]));
    b.push(draw());
    b.push(Packet::Flip {
        handle: 1,
        buffer_index: 0,
        flip_mode: 0,
        flip_arg: 0,
        label: 0,
    });
    b.push(cx(0x200, &[2]));
    b.push(draw());
    let mut m = mem();
    put(&mut m, 0, &b.dw);
    let mut s = Scanner::new(ScanConfig::default());
    let outs = run(&mut s, &[(submit(&b, 0), &m), (submit(&b, 0), &m)]);
    assert_eq!(outs.len(), 2);
    let o = &outs[0];
    assert_eq!(o.frame, 0);
    let ids: Vec<_> = o.op_ids().collect();
    let names: Vec<_> = o.ops.iter().map(|x| x.name()).collect();
    assert_eq!(names, ["draw", "flip", "draw"]);
    // The flip belongs to the frame it ends; the op after it is the next frame.
    assert_eq!(ids.iter().map(|i| i.frame).collect::<Vec<_>>(), [0, 0, 1]);
    assert_eq!(o.op_id(2), ids[2]);
    assert_eq!(o.frame_after(), 1);
    assert_eq!(outs[1].frame, 1);
    assert_eq!(outs[1].frame_after(), 2);
    assert_eq!(s.frame(), 2);
    // Watermark: after segment 0 only the latest snapshot is live; older ones are dead.
    let w = o.retire;
    let last = o.snapshots.last().unwrap().id;
    assert!(!w.snapshot_dead(last));
    assert!(
        o.snapshots
            .iter()
            .filter(|x| x.id != last)
            .all(|x| w.snapshot_dead(x.id))
    );
    for v in &o.groups {
        let live = o.snapshots.last().unwrap().group(v.group) == v.id;
        assert_eq!(w.group_dead(v.group, v.id), !live, "{:?}", v.group);
    }
    assert!(outs[1].retire.snapshots_before >= w.snapshots_before);
}
