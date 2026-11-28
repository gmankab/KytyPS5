//! Property-style tests with a deterministic PRNG: arbitrary dword streams never panic or read
//! out of bounds; encode -> decode round-trips; walker and register shadow semantics.

use psvi_pm4::encode::{Builder, encode};
use psvi_pm4::opcodes::*;
use psvi_pm4::regs::{self, RegSpace};
use psvi_pm4::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn u32(&mut self) -> u32 {
        (self.next() >> 32) as u32
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn bool(&mut self) -> bool {
        self.next() & 1 != 0
    }
    fn addr(&mut self, align: u64, bits: u32) -> u64 {
        (self.next() & (u64::MAX >> (64 - bits))) & !(align - 1)
    }
}

/// A dword that is likely to be an interesting header.
fn header_ish(rng: &mut Rng) -> u32 {
    let ops = [
        IT_NOP, IT_SET_BASE, IT_DRAW_INDEX_AUTO, IT_INDIRECT_BUFFER, IT_REWIND, IT_COND_EXEC,
        IT_SET_SH_REG, IT_SET_CONTEXT_REG_INDIRECT, IT_SET_UCONFIG_REG, IT_RELEASE_MEM, IT_WRITE_DATA,
        IT_WAIT_REG_MEM_64, 0x77,
    ];
    match rng.below(4) {
        0 => rng.u32(),
        1 => 0x8000_0000,
        _ => header(
            rng.below(20) as u32 + if rng.below(50) == 0 { 0x4000 } else { 0 },
            ops[rng.below(ops.len() as u64) as usize],
            rng.below(64) as u8,
        ),
    }
}

#[test]
fn arbitrary_streams_never_panic() {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    for round in 0..3000 {
        let n = rng.below(200) as usize;
        let dw: Vec<u32> = (0..n).map(|_| if rng.below(3) == 0 { header_ish(&mut rng) } else { rng.u32() }).collect();
        for opts in [DecodeOptions::default(), DecodeOptions { compute_queue: true }] {
            for start in 0..n {
                if let Ok(d) = decode(&dw[start..], opts) {
                    assert!(d.size >= 1 && d.size <= n - start, "round {round}");
                    let _ = d.packet.name();
                }
            }
            let total: usize = packets(&dw, opts).filter_map(|r| r.ok()).map(|(_, d)| d.size).sum();
            assert!(total <= n);
        }
    }
}

#[test]
fn arbitrary_memory_walks_terminate() {
    let mut rng = Rng(42);
    let base = 0x1_0000_0000u64;
    for _ in 0..500 {
        let n = 64 + rng.below(512) as usize;
        let mut dw: Vec<u32> = (0..n).map(|_| header_ish(&mut rng)).collect();
        // Plant IB packets that point back into the buffer (loops) and elsewhere.
        for _ in 0..rng.below(8) {
            let at = rng.below(n as u64 - 4) as usize;
            let target = base + rng.below(n as u64) * 4;
            dw[at] = header(4, IT_INDIRECT_BUFFER, 0);
            dw[at + 1] = target as u32;
            dw[at + 2] = (target >> 32) as u32;
            dw[at + 3] = (rng.below(64) as u32) | if rng.bool() { 1 << 20 } else { 0 };
        }
        let mem = FlatMemory { base, dw };
        struct Count(u64);
        impl Visitor for Count {
            fn packet(&mut self, _: &PacketCtx, _: &Decoded<'_>) -> Flow {
                self.0 += 1;
                Flow::Continue
            }
        }
        let mut w = Walker::new(DecodeOptions::default());
        w.limits = WalkLimits { max_packets: 20_000, max_dwords: 200_000, max_depth: 8, max_buffers: 5_000 };
        let mut c = Count(0);
        let s = w.walk(&mem, base, rng.below(n as u64) as u32 + 1, &mut c);
        assert_eq!(s.packets, c.0);
        assert!(s.packets <= 20_000);
        let mut shadow = RegisterShadow::new();
        // Indirect tables from random memory: never panics.
        for (_, d) in packets(&mem.dw, DecodeOptions::default()).filter_map(|r| r.ok()) {
            shadow.apply(&d.packet, Some(&mem));
        }
    }
}

fn gen_packet<'a>(rng: &mut Rng, pool: &'a [u32], opts: DecodeOptions) -> Packet<'a> {
    let slice = |rng: &mut Rng, max: u64| {
        let n = rng.below(max + 1) as usize;
        let s = rng.below((pool.len() - n) as u64) as usize;
        &pool[s..s + n]
    };
    let reg16 = |rng: &mut Rng| rng.below(0x10000) as u16;
    let opt_reg = |rng: &mut Rng, on: bool| (on && rng.bool()).then(|| rng.below(0x10000) as u16);
    loop {
        let p = match rng.below(46) {
            0 => Packet::Filler,
            1 => Packet::Nop { payload: slice(rng, 40) },
            2 => Packet::PushMarker { payload: slice(rng, 8) },
            3 => Packet::PopMarker { payload: slice(rng, 3) },
            4 => {
                let op = rng.below(4) as u32;
                let mut payload = slice(rng, 4);
                if payload.is_empty() || (payload.len() != 2 && payload.len() != 4) || payload[0] != op {
                    // Context state payloads are 2 or 4 dwords, first = op.
                    let idx = pool.iter().position(|&v| v == op).unwrap();
                    payload = &pool[idx..idx + if rng.bool() { 2 } else { 4 }];
                }
                Packet::ContextState { op, payload }
            }
            5 => Packet::Pssr { payload: slice(rng, 6) },
            6 => {
                let r = loop {
                    let r = rng.below(64) as u8;
                    if ![R_ZERO, R_PUSH_MARKER, R_POP_MARKER, R_CONTEXT_STATE, R_PSSR].contains(&r) {
                        break r;
                    }
                };
                Packet::NopCustom { r, payload: slice(rng, 5) }
            }
            7 => Packet::SetReg {
                space: RegSpace::Context,
                index_form: false,
                offset: rng.below(0x500) as u32,
                values: slice(rng, 20),
            },
            8 => Packet::SetReg {
                space: RegSpace::Sh,
                index_form: false,
                offset: rng.below(0x400) as u32,
                values: slice(rng, 20),
            },
            9 => {
                let offset = loop {
                    let o = rng.below(0x4100) as u32;
                    if o != regs::SQ_THREAD_TRACE_USERDATA_2 {
                        break o;
                    }
                };
                Packet::SetReg { space: RegSpace::Uconfig, index_form: rng.bool(), offset, values: slice(rng, 6) }
            }
            10 => Packet::SetRegIndirect {
                space: RegSpace::ALL[rng.below(3) as usize],
                table: rng.addr(4, 48),
                count: rng.below(0x4000) as u32,
            },
            11 => Packet::Agc(match rng.below(10) {
                0 => AgcMarker::WaitBegin32 { address: rng.addr(1, 48) },
                1 => AgcMarker::WaitBegin64 { address: rng.addr(1, 48) },
                2 => AgcMarker::WaitEnd,
                3 => AgcMarker::SemaphoreSignalBegin { address: rng.addr(1, 48) },
                4 => AgcMarker::SemaphoreWaitBegin { address: rng.addr(1, 48) },
                5 => AgcMarker::SemaphoreEnd,
                6 => AgcMarker::DrawIndexIndirectMultiBegin,
                7 => AgcMarker::DrawIndexMultiInstBegin,
                8 => AgcMarker::DrawIndirectMultiBegin,
                _ => AgcMarker::DrawEnd,
            }),
            12 => Packet::ResetQueue { op: rng.below(0x10000) as u32 },
            13 => Packet::Flip {
                handle: rng.below(0x1000_0000) as u32,
                buffer_index: rng.below(18) as i32 - 2,
                flip_mode: rng.below(16) as u32,
                flip_arg: rng.next(),
                label: rng.addr(4, 64),
            },
            14 => Packet::WaitFlipDone {
                buffer_index: rng.below(32) as i32 - 16,
                label: rng.bool().then(|| rng.addr(8, 50)),
            },
            15 => Packet::SetBase { index: rng.below(16) as u32, address: rng.addr(8, 48), shader_type: rng.below(4) as u32 },
            16 => Packet::IndexBase { address: rng.next() },
            17 => Packet::IndexBufferSize { count: rng.u32() },
            18 => Packet::IndexType { value: rng.u32() },
            19 => Packet::NumInstances { count: rng.u32() },
            20 => Packet::ClearState { value: rng.u32() },
            21 => Packet::DrawIndex2 { max_index_count: rng.u32(), index_address: rng.next(), index_count: rng.u32(), initiator: rng.u32() },
            22 => Packet::DrawIndexOffset2 { max_index_count: rng.u32(), index_offset: rng.u32(), index_count: rng.u32(), initiator: rng.u32() },
            23 => Packet::DrawIndexAuto { vertex_count: rng.u32(), initiator: rng.u32() },
            24 => Packet::DrawIndexMultiInst {
                instance_count: rng.u32(),
                object_ids: rng.next(),
                max_index_count: rng.u32(),
                index_address: rng.next(),
                index_count: rng.u32(),
                initiator: rng.u32(),
            },
            25 => {
                let indexed = rng.bool();
                Packet::DrawIndirect {
                    indexed,
                    data_offset: rng.u32(),
                    vertex_offset_reg: reg16(rng),
                    instance_offset_reg: reg16(rng),
                    index_offset_reg: opt_reg(rng, indexed),
                    initiator: rng.u32(),
                }
            }
            26 => {
                let indexed = rng.bool();
                Packet::DrawIndirectMulti {
                    indexed,
                    data_offset: rng.u32(),
                    vertex_offset_reg: reg16(rng),
                    instance_offset_reg: reg16(rng),
                    index_offset_reg: opt_reg(rng, indexed),
                    draw_index_reg: opt_reg(rng, true),
                    count_indirect: rng.bool(),
                    count: rng.u32(),
                    count_address: rng.next(),
                    stride: rng.u32(),
                    initiator: rng.u32(),
                }
            }
            27 => Packet::DispatchDirect { x: rng.u32(), y: rng.u32(), z: rng.u32(), initiator: rng.u32() },
            28 => Packet::DispatchIndirect {
                args: if rng.bool() { DispatchArgs::Offset(rng.u32()) } else { DispatchArgs::Address(rng.next()) },
                initiator: rng.u32(),
            },
            29 => {
                let dwords = rng.below(0x10_0000) as u32;
                let chain = rng.bool();
                let control = (rng.u32() & !0x1f_ffff) | dwords | (u32::from(chain) << 20);
                Packet::IndirectBuffer { address: rng.addr(4, 64), dwords, chain, control }
            }
            30 => Packet::Branch {
                mode: rng.below(4) as u32,
                function: rng.below(8) as u32,
                compare_address: rng.addr(8, 64),
                mask: rng.next(),
                reference: rng.next(),
                then_address: rng.addr(4, 64),
                then_dwords: rng.below(0x10_0000) as u32,
                else_address: rng.addr(4, 64),
                else_dwords: rng.below(0x10_0000) as u32,
            },
            31 => Packet::Rewind { released: rng.bool(), offload: rng.bool() },
            32 => Packet::CondExec { address: rng.addr(4, 64), exec_dwords: rng.below(0x4000) as u32 },
            33 => Packet::SetPredication {
                condition: rng.below(2) as u32,
                op: rng.below(8) as u32,
                wait_op: rng.below(2) as u32,
                address: rng.addr(16, 48),
            },
            34 => Packet::ReleaseMem {
                event_type: rng.below(64) as u32,
                event_index: rng.below(16) as u32,
                gcr_cntl: rng.below(0x1000) as u32,
                cache_policy: rng.below(4) as u32,
                dst_sel: rng.below(4) as u32,
                int_sel: rng.below(8) as u32,
                data_sel: rng.below(8) as u32,
                address: rng.addr(4, 64),
                data: rng.next(),
                int_ctx_id: rng.below(0x0800_0000) as u32,
            },
            35 => {
                let event_type = if rng.bool() { 0x39 } else { rng.below(0x39) as u32 };
                Packet::EventWrite {
                    event_type,
                    event_index: rng.below(8) as u32,
                    address: (event_type == 0x39).then(|| rng.next()),
                }
            }
            36 => Packet::AcquireMem {
                coher_cntl: rng.u32(),
                size: rng.next(),
                base: rng.next(),
                poll_interval: rng.u32(),
                gcr_cntl: rng.bool().then(|| rng.u32()),
            },
            37 => {
                let is64 = rng.bool();
                let control = rng.u32();
                Packet::WaitRegMem {
                    is64,
                    control,
                    function: control & 7,
                    address: rng.addr(if is64 { 8 } else { 4 }, 50),
                    reference: if is64 { rng.next() } else { u64::from(rng.u32()) },
                    mask: if is64 { rng.next() } else { u64::from(rng.u32()) },
                    poll_interval: rng.u32(),
                }
            }
            38 => {
                let control = rng.u32();
                Packet::MemSemaphore { address: rng.addr(8, 50), signal: control >> 29 == 6, control }
            }
            39 => {
                let control = rng.u32();
                Packet::WriteData { control, dst_sel: (control >> 8) & 0xf, address: rng.next(), data: slice(rng, 12) }
            }
            40 => {
                let (c, c2) = (rng.u32(), rng.u32());
                Packet::DmaData {
                    dst_sel: ((c >> 20) & 3) | ((c2 >> 25) & 4) | ((c2 >> 26) & 8),
                    src_sel: ((c >> 29) & 3) | ((c2 >> 24) & 4) | ((c2 >> 25) & 8),
                    src: rng.next(),
                    dst: rng.next(),
                    bytes: c2 & 0x03ff_ffff,
                    control: c,
                    control2: c2,
                }
            }
            41 => {
                let c = rng.u32();
                Packet::CopyData {
                    src_sel: ((c & 0xf) << 1) | ((c >> 30) & 1),
                    dst_sel: ((c >> 8) & 0xf) << 1,
                    src: rng.next(),
                    dst: rng.next(),
                    control: c,
                }
            }
            42 => Packet::PfpSyncMe,
            43 => Packet::GetLodStats { buffer_size: rng.u32(), address: rng.addr(64, 64), control: rng.u32() },
            44 => {
                let opcode = loop {
                    let o = rng.below(256) as u8;
                    if !HANDLED.contains(&o) {
                        break o;
                    }
                };
                Packet::Unknown { opcode, body: slice(rng, 10) }
            }
            _ => Packet::Malformed { opcode: IT_DRAW_INDEX_AUTO, body: slice(rng, 1) },
        };
        // A NOP needs at least one payload dword (an empty one would be the 1-dword filler form),
        // and a 0x4000-dword NOP is that filler form too.
        if let Packet::Nop { payload }
        | Packet::PushMarker { payload }
        | Packet::PopMarker { payload }
        | Packet::Pssr { payload }
        | Packet::NopCustom { payload, .. }
        | Packet::Unknown { body: payload, .. }
        | Packet::Malformed { body: payload, .. } = p
            && (payload.is_empty() || payload.len() + 1 == 0x4001)
        {
            continue;
        }
        let _ = opts;
        return p;
    }
}

#[test]
fn encode_decode_round_trip() {
    let mut rng = Rng(7);
    let mut pool: Vec<u32> = (0..4096).map(|_| rng.u32()).collect();
    pool[..4].copy_from_slice(&[0, 1, 2, 3]);
    pool[4..12].copy_from_slice(&[0, 0, 1, 0, 2, 0, 3, 0]);
    for opts in [DecodeOptions::default(), DecodeOptions { compute_queue: true }] {
        let mut stream = Vec::new();
        let mut expect = Vec::new();
        for _ in 0..20_000 {
            let p = gen_packet(&mut rng, &pool, opts);
            let start = stream.len();
            encode(&p, opts, &mut stream);
            let d = decode(&stream[start..], opts).unwrap_or_else(|e| panic!("{p:?}: {e}"));
            assert_eq!(d.packet, p);
            assert_eq!(d.size, stream.len() - start, "{p:?}");
            expect.push(p);
        }
        // The whole stream decodes back to the same packet sequence.
        let got: Vec<Packet> = packets(&stream, opts).map(|r| r.unwrap().1.packet).collect();
        assert_eq!(got, expect);
    }
}

#[test]
fn agc_user_data_depends_on_queue_and_r() {
    // A DCB SET_UCONFIG_REG with R=0 to USERDATA_2 is an ordinary register write; with R=1 a marker.
    let dcb = DecodeOptions::default();
    let plain = [header(3, IT_SET_UCONFIG_REG, 0), regs::SQ_THREAD_TRACE_USERDATA_2, regs::AGC_DRAW_END_TAG];
    assert!(matches!(decode(&plain, dcb).unwrap().packet, Packet::SetReg { space: RegSpace::Uconfig, offset: 0x342, .. }));
    assert_eq!(decode(&plain, DecodeOptions { compute_queue: true }).unwrap().packet, Packet::Agc(AgcMarker::DrawEnd));
    let marked = [header(3, IT_SET_UCONFIG_REG, 1), regs::SQ_THREAD_TRACE_USERDATA_2, regs::AGC_DRAW_END_TAG];
    assert_eq!(decode(&marked, dcb).unwrap().packet, Packet::Agc(AgcMarker::DrawEnd));
    // An unknown tag with R=1 stays a register write.
    let other = [header(3, IT_SET_UCONFIG_REG, 1), regs::SQ_THREAD_TRACE_USERDATA_2, 0x1234];
    assert!(matches!(decode(&other, dcb).unwrap().packet, Packet::SetReg { .. }));
    // Flip blocks need all 64 dwords.
    let mut b = Builder::new();
    b.push(Packet::Flip { handle: 3, buffer_index: 1, flip_mode: 2, flip_arg: 99, label: 0x1000 });
    assert_eq!(b.dw.len(), 64);
    let d = decode(&b.dw, dcb).unwrap();
    assert_eq!(d.size, 64);
    assert!(matches!(decode(&b.dw[..40], dcb), Err(DecodeError::Truncated { needed: 64, .. })));
    // A broken flip block (no WRITE_DATA) is malformed, not a flip.
    let mut broken = b.dw.clone();
    broken[4] = 0;
    assert!(matches!(decode(&broken, dcb).unwrap().packet, Packet::Malformed { .. }));
    // Fillers.
    assert_eq!(decode(&[0x8000_0000], dcb).unwrap().packet, Packet::Filler);
    assert_eq!(decode(&[0xFFFF_1000], dcb).unwrap().size, 1);
    assert!(matches!(decode(&[0x4000_0000, 0], dcb), Err(DecodeError::NotType3 { .. })));
    assert!(matches!(decode(&[header(5, IT_NOP, 0)], dcb), Err(DecodeError::Truncated { needed: 5, available: 1 })));
}

/// Collects visited packets.
#[derive(Default)]
struct Trace {
    names: Vec<(u64, usize, &'static str)>,
    buffers: Vec<(BufferKind, u64, u32, usize)>,
    cond: Vec<bool>,
}
impl Visitor for Trace {
    fn packet(&mut self, ctx: &PacketCtx, d: &Decoded<'_>) -> Flow {
        self.names.push((ctx.address, ctx.depth, d.packet.name()));
        Flow::Continue
    }
    fn buffer(&mut self, kind: BufferKind, address: u64, dwords: u32, depth: usize) {
        self.buffers.push((kind, address, dwords, depth));
    }
    fn cond_exec(&mut self, _: &PacketCtx, executed: bool) {
        self.cond.push(executed);
    }
}

#[test]
fn walker_follows_chains_calls_branches_and_rewinds() {
    let base = 0x10_0000u64;
    let mut mem = FlatMemory { base, dw: vec![0; 1024] };
    let at = |dw: usize| base + dw as u64 * 4;
    let place = |mem: &mut FlatMemory, pos: usize, b: &Builder| mem.dw[pos..pos + b.dw.len()].copy_from_slice(&b.dw);

    // Buffer A @0: draw, call B, cond-exec (taken: flag != 0) over a draw, cond-exec (skipped)
    // over a dispatch, branch -> C or D by flag, then chain to E (never reached: the branch chains).
    let flag = 1000usize;
    mem.dw[flag] = 5;
    mem.dw[flag + 1] = 0;
    mem.dw[flag + 2] = 0;
    let mut a = Builder::new();
    a.push(Packet::DrawIndexAuto { vertex_count: 3, initiator: 2 });
    a.push(Packet::IndirectBuffer { address: at(200), dwords: 3, chain: false, control: 3 });
    a.push(Packet::CondExec { address: at(flag), exec_dwords: 3 });
    a.push(Packet::DrawIndexAuto { vertex_count: 6, initiator: 2 });
    a.push(Packet::CondExec { address: at(flag + 1), exec_dwords: 5 });
    a.push(Packet::DispatchDirect { x: 1, y: 1, z: 1, initiator: 1 });
    a.push(Packet::Branch {
        mode: 2,
        function: 3,
        compare_address: at(flag),
        mask: 0xff,
        reference: 5,
        then_address: at(300),
        then_dwords: 8,
        else_address: at(400),
        else_dwords: 8,
    });
    let a_len = a.dw.len();
    place(&mut mem, 0, &a);
    let mut b = Builder::new();
    b.push(Packet::NumInstances { count: 2 });
    b.push(Packet::Filler);
    place(&mut mem, 200, &b);
    // C @300: unreleased rewind after a release-mem.
    let mut c = Builder::new();
    c.push(Packet::Rewind { released: true, offload: false });
    c.push(Packet::PfpSyncMe);
    c.push(Packet::Rewind { released: false, offload: false });
    c.push(Packet::IndirectBuffer { address: at(500), dwords: 2, chain: true, control: 0 });
    place(&mut mem, 300, &c);
    let mut d = Builder::new();
    d.push(Packet::PfpSyncMe);
    place(&mut mem, 500, &d);

    let mut w = Walker::default();
    let mut t = Trace::default();
    let s = w.walk(&mem, at(0), a_len as u32, &mut t);
    assert_eq!(s.end, WalkEnd::Suspended { rewind: at(304) });
    let names: Vec<&str> = t.names.iter().map(|n| n.2).collect();
    assert_eq!(
        names,
        [
            "DRAW_INDEX_AUTO",
            "INDIRECT_BUFFER(call)",
            "NUM_INSTANCES",
            "FILLER",
            "COND_EXEC",
            "DRAW_INDEX_AUTO",
            "COND_EXEC",
            "INDIRECT_BUFFER(branch)",
            "REWIND",
            "PFP_SYNC_ME",
        ]
    );
    assert_eq!(t.cond, [true, false]);
    assert_eq!(t.names[2].1, 1); // inside the call
    assert_eq!(t.buffers.len(), 3);
    assert_eq!(t.buffers[2], (BufferKind::Branch, at(300), 8, 0));
    assert_eq!(s.max_depth, 1);

    // Release the rewind and resume from it: the chain to @500 runs, then the walk is done.
    mem.dw[305] |= 0x8000_0000;
    let mut t = Trace::default();
    let s = w.walk(&mem, at(304), 6, &mut t);
    assert_eq!(s.end, WalkEnd::Done);
    let names: Vec<&str> = t.names.iter().map(|n| n.2).collect();
    assert_eq!(names, ["REWIND", "INDIRECT_BUFFER(chain)", "PFP_SYNC_ME"]);
    // The same through `resume` with the buffer end kept from the suspension.
    let mut t2 = Trace::default();
    let s2 = w.resume(&mem, at(304), at(310), &mut t2);
    assert_eq!((s2.end, s2.packets), (s.end, s.packets));
    assert_eq!(t2.names, t.names);
    // Degenerate ranges: nothing walked, or a limit before any packet.
    let mut t3 = Trace::default();
    let s3 = w.resume(&mem, at(304), at(304), &mut t3);
    assert_eq!((s3.end, s3.packets), (WalkEnd::Done, 0));
    let s3 = w.resume(&mem, at(304), at(300), &mut t3);
    assert_eq!((s3.end, s3.packets), (WalkEnd::Done, 0));
    let s3 = w.resume(&mem, 0, u64::MAX, &mut t3);
    assert_eq!((s3.end, s3.packets), (WalkEnd::Limit { at: 0 }, 0));
    assert!(t3.names.is_empty());

    // The else side when the compare fails.
    mem.dw[flag] = 4;
    let mut e = Builder::new();
    e.push(Packet::IndexType { value: 1 });
    for _ in 0..6 {
        e.push(Packet::Filler);
    }
    place(&mut mem, 400, &e);
    let mut t = Trace::default();
    let s = w.walk(&mem, at(0), a_len as u32, &mut t);
    assert_eq!(t.names[t.names.len() - 7].2, "INDEX_TYPE");
    assert_eq!(s.end, WalkEnd::Done);

    // Faults and errors.
    let mut t = Trace::default();
    let s = w.walk(&mem, at(5000), 4, &mut t);
    assert!(matches!(s.end, WalkEnd::Fault { .. }));
    mem.dw[600] = 0x4000_0000;
    let s = w.walk(&mem, at(600), 4, &mut t);
    assert!(matches!(s.end, WalkEnd::Error { error: DecodeError::NotType3 { .. }, .. }));
    // A packet running past its buffer's end.
    mem.dw[610] = header(5, IT_DISPATCH_DIRECT, 0);
    let s = w.walk(&mem, at(610), 3, &mut t);
    assert!(matches!(s.end, WalkEnd::Error { error: DecodeError::Truncated { .. }, .. }));
}

#[test]
fn walker_handles_packets_across_window_borders() {
    // Big SET_SH_REG packets so that packets straddle the 16 Ki-dword window.
    let base = 0x4000_0000u64;
    let mut b = Builder::new();
    let values: Vec<u32> = (0..9000).collect();
    let mut expect = 0;
    while b.dw.len() < 60_000 {
        b.push(Packet::SetReg { space: RegSpace::Sh, index_form: false, offset: 0x10, values: &values[..(b.dw.len() % 7000) + 1] });
        b.push(Packet::Filler);
        expect += 2;
    }
    let mem = FlatMemory { base, dw: b.dw.clone() };
    let mut t = Trace::default();
    let s = Walker::default().walk(&mem, base, b.dw.len() as u32, &mut t);
    assert_eq!(s.end, WalkEnd::Done);
    assert_eq!(s.packets, expect);
    assert_eq!(s.dwords, b.dw.len() as u64);
}

#[test]
fn register_shadow_semantics() {
    let mut mem = FlatMemory { base: 0x1000, dw: vec![0; 64] };
    // Indirect table: (offset, value) pairs, with a sentinel, a NOP register, a selector-tagged
    // offset and one out of range.
    let table = [0x10u32, 0xaa, u32::MAX, 1, regs::SH_NOP, 2, 0x1000_0011, 0xbb, 0x9999, 3];
    mem.dw[..table.len()].copy_from_slice(&table);
    let mut s = RegisterShadow::new();
    let st = s.apply(&Packet::SetRegIndirect { space: RegSpace::Sh, table: 0x1000, count: 5 }, Some(&mem));
    assert_eq!((st.indirect, st.skipped, st.out_of_range, st.table_fault), (2, 2, 1, false));
    assert_eq!(s.get(RegSpace::Sh, 0x10), 0xaa);
    assert_eq!(s.get(RegSpace::Sh, 0x11), 0xbb);
    let st = s.apply(&Packet::SetRegIndirect { space: RegSpace::Sh, table: 0x9000, count: 1 }, Some(&mem));
    assert!(st.table_fault);
    let st = s.apply(&Packet::SetRegIndirect { space: RegSpace::Sh, table: 0x1000, count: 1 }, None);
    assert!(st.table_fault);

    // Direct writes; NOP register skips the packet; values beyond the file are counted.
    let st = s.apply(&Packet::SetReg { space: RegSpace::Context, index_form: false, offset: 0x3fe, values: &[1, 2, 3] }, None);
    assert_eq!((st.direct, st.out_of_range), (2, 1));
    let st = s.apply(&Packet::SetReg { space: RegSpace::Context, index_form: false, offset: regs::CX_NOP, values: &[7] }, None);
    assert_eq!((st.direct, st.skipped), (0, 1));
    assert!(!s.is_written(RegSpace::Context, regs::CX_NOP));
    s.apply(&Packet::SetReg { space: RegSpace::Sh, index_form: false, offset: regs::COMPUTE_PGM_LO, values: &[0x1234, 0x10] }, None);
    assert_eq!(s.program_address(Stage::Cs), 0x10_0000_1234 << 8);

    // Snapshot, diff, hash.
    let snap = s.snapshot();
    assert_eq!(snap, s);
    assert_eq!(snap.hash(), s.hash());
    s.write(RegSpace::Uconfig, 0x243, 5);
    s.write(RegSpace::Sh, 0x10, 0xab);
    let d = s.diff(&snap);
    assert_eq!(d, vec![
        RegChange { space: RegSpace::Sh, offset: 0x10, old: Some(0xaa), new: Some(0xab) },
        RegChange { space: RegSpace::Uconfig, offset: 0x243, old: None, new: Some(5) },
    ]);
    assert_ne!(snap.hash(), s.hash());
    // The hash depends on the state only, not on the write order.
    let mut x = RegisterShadow::new();
    let mut y = RegisterShadow::new();
    for i in 0..50u32 {
        x.write(RegSpace::Context, i, i * 3);
        y.write(RegSpace::Context, 49 - i, (49 - i) * 3);
    }
    assert_eq!(x.hash(), y.hash());
    assert_eq!(x.dirty(RegSpace::Context).count(), 50);
    x.clear_dirty();
    assert_eq!(x.dirty(RegSpace::Context).count(), 0);
    assert_eq!(x.written_count(RegSpace::Context), 50);
    // A known value so the hash stays stable across versions.
    let mut k = RegisterShadow::new();
    k.write(RegSpace::Sh, 1, 2);
    assert_eq!(k.hash(), {
        let mut b = Vec::new();
        for v in [1u32, 1, 2] /* space SH, offset 1, value 2 */ {
            b.extend_from_slice(&v.to_le_bytes());
        }
        xxhash_rust::xxh3::xxh3_64(&b)
    });

    // Context push / clear / pop and queue resets.
    let before = s.get(RegSpace::Context, 0x3fe);
    s.apply(&Packet::ContextState { op: 3, payload: &[3, 0] }, None);
    assert!(!s.is_written(RegSpace::Context, 0x3fe));
    s.apply(&Packet::ContextState { op: 2, payload: &[2, 0] }, None);
    assert_eq!(s.get(RegSpace::Context, 0x3fe), before);
    s.apply(&Packet::ResetQueue { op: regs::reset_queue_op::SH_STATE }, None);
    assert_eq!(s.written_count(RegSpace::Sh), 0);
    assert_eq!(s.written_count(RegSpace::Uconfig), 1);
    s.apply(&Packet::ClearState { value: 0 }, None);
    assert_eq!(s.written_count(RegSpace::Context), 0);
}

