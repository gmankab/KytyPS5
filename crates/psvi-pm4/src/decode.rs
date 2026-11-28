//! Zero-copy decoding of one PM4 packet from a dword slice.
//!
//! Layouts and the length checks follow KytyPS5's command processor
//! (`command_processor/pm4Handlers.cpp`) and what `libs/agc.cpp` writes, including the AGC
//! driver encodings: user-data tags on `SQ_THREAD_TRACE_USERDATA_2` (flip and wait-flip-done
//! blocks, queue resets, brackets around waits, semaphores and multi-draws) and KytyPS5's custom
//! NOP codes (markers, context state operations, PSSR). Decoding never allocates and never reads
//! outside the given slice.

use crate::opcodes::*;
use crate::regs::{self, RegSpace};

/// How to interpret queue-dependent encodings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecodeOptions {
    /// The stream runs on an asynchronous compute queue: driver user data carries R = 0 there
    /// (R = 1 in a DCB).
    pub compute_queue: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// No dwords left.
    Empty,
    /// The packet is longer than the dwords available.
    Truncated { needed: usize, available: usize },
    /// Not a type-3 packet (and not a filler).
    NotType3 { header: u32 },
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "no dwords"),
            Self::Truncated { needed, available } => {
                write!(f, "packet needs {needed} dwords, {available} available")
            }
            Self::NotType3 { header } => write!(f, "not a type-3 packet: {header:#010x}"),
        }
    }
}

impl std::error::Error for DecodeError {}

/// Where an indirect dispatch reads its arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DispatchArgs {
    /// Offset from the dispatch base set by SET_BASE (3-dword DCB form).
    Offset(u32),
    /// Absolute address (4-dword ACB form).
    Address(u64),
}

/// AGC driver user-data packets that bracket driver sequences (`AgcIsInternalDataPacket`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AgcMarker {
    /// Begins a 32-bit WAIT_REG_MEM (carries the polled address).
    WaitBegin32 { address: u64 },
    WaitBegin64 { address: u64 },
    WaitEnd,
    SemaphoreSignalBegin { address: u64 },
    SemaphoreWaitBegin { address: u64 },
    SemaphoreEnd,
    DrawIndexIndirectMultiBegin,
    DrawIndexMultiInstBegin,
    DrawIndirectMultiBegin,
    DrawEnd,
}

/// A decoded packet. Slices borrow the input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Packet<'a> {
    /// A one-dword filler (type-2 `0x80000000` or the 1-dword NOP form).
    Filler,
    /// Plain NOP; the payload may carry data the game reads or patches.
    Nop { payload: &'a [u32] },
    PushMarker { payload: &'a [u32] },
    PopMarker { payload: &'a [u32] },
    /// Context state operation (0 clear, 1 push, 2 pop, 3 push+clear) in a NOP (R = 0x1A).
    ContextState { op: u32, payload: &'a [u32] },
    /// PSSR request in a NOP (R = 0x1B).
    Pssr { payload: &'a [u32] },
    /// A NOP with an R code KytyPS5 does not know.
    NopCustom { r: u8, payload: &'a [u32] },
    /// SET_CONTEXT_REG / SET_SH_REG / SET_UCONFIG_REG(_INDEX): consecutive registers from
    /// `offset` (normalised as KytyPS5 does).
    SetReg { space: RegSpace, index_form: bool, offset: u32, values: &'a [u32] },
    /// SET_*_REG_INDIRECT: `count` (offset, value) pairs at guest address `table`.
    SetRegIndirect { space: RegSpace, table: u64, count: u32 },
    /// AGC internal user-data marker (no register write).
    Agc(AgcMarker),
    /// AGC queue reset (tag 0xCE): `op` = reset_queue_op bits.
    ResetQueue { op: u32 },
    /// AGC flip block (64 dwords): flip the video out port's buffer.
    Flip { handle: u32, buffer_index: i32, flip_mode: u32, flip_arg: u64, label: u64 },
    /// AGC wait-until-safe-for-rendering block (32 dwords): waits for `label` to be 0.
    WaitFlipDone { buffer_index: i32, label: Option<u64> },
    SetBase { index: u32, address: u64, shader_type: u32 },
    IndexBase { address: u64 },
    IndexBufferSize { count: u32 },
    IndexType { value: u32 },
    NumInstances { count: u32 },
    ClearState { value: u32 },
    DrawIndex2 { max_index_count: u32, index_address: u64, index_count: u32, initiator: u32 },
    DrawIndexOffset2 { max_index_count: u32, index_offset: u32, index_count: u32, initiator: u32 },
    DrawIndexAuto { vertex_count: u32, initiator: u32 },
    DrawIndexMultiInst {
        instance_count: u32,
        object_ids: u64,
        max_index_count: u32,
        index_address: u64,
        index_count: u32,
        initiator: u32,
    },
    /// DRAW_INDIRECT / DRAW_INDEX_INDIRECT: args at draw base + `data_offset`.
    DrawIndirect {
        indexed: bool,
        data_offset: u32,
        vertex_offset_reg: u16,
        instance_offset_reg: u16,
        index_offset_reg: Option<u16>,
        initiator: u32,
    },
    /// DRAW_INDIRECT_MULTI / DRAW_INDEX_INDIRECT_MULTI.
    DrawIndirectMulti {
        indexed: bool,
        data_offset: u32,
        vertex_offset_reg: u16,
        instance_offset_reg: u16,
        index_offset_reg: Option<u16>,
        draw_index_reg: Option<u16>,
        count_indirect: bool,
        count: u32,
        count_address: u64,
        stride: u32,
        initiator: u32,
    },
    DispatchDirect { x: u32, y: u32, z: u32, initiator: u32 },
    DispatchIndirect { args: DispatchArgs, initiator: u32 },
    /// INDIRECT_BUFFER (4 dwords): `chain` replaces the current buffer, else a call.
    IndirectBuffer { address: u64, dwords: u32, chain: bool, control: u32 },
    /// The 14-dword INDIRECT_BUFFER form (AGC CbBranch): chains to `then` if
    /// `(*compare & mask) <function> reference`, else (mode 2) to `else`.
    Branch {
        mode: u32,
        function: u32,
        compare_address: u64,
        mask: u64,
        reference: u64,
        then_address: u64,
        then_dwords: u32,
        else_address: u64,
        else_dwords: u32,
    },
    /// REWIND: execution stops here until the game sets `released` (bit 31).
    Rewind { released: bool, offload: bool },
    /// COND_EXEC: skips `exec_dwords` dwords if the dword at `address` is 0.
    CondExec { address: u64, exec_dwords: u32 },
    SetPredication { condition: u32, op: u32, wait_op: u32, address: u64 },
    ReleaseMem {
        event_type: u32,
        event_index: u32,
        gcr_cntl: u32,
        cache_policy: u32,
        dst_sel: u32,
        int_sel: u32,
        data_sel: u32,
        address: u64,
        data: u64,
        int_ctx_id: u32,
    },
    EventWrite { event_type: u32, event_index: u32, address: Option<u64> },
    AcquireMem { coher_cntl: u32, size: u64, base: u64, poll_interval: u32, gcr_cntl: Option<u32> },
    /// WAIT_REG_MEM (32-bit) / WAIT_REG_MEM_64.
    WaitRegMem {
        is64: bool,
        control: u32,
        function: u32,
        address: u64,
        reference: u64,
        mask: u64,
        poll_interval: u32,
    },
    MemSemaphore { address: u64, signal: bool, control: u32 },
    WriteData { control: u32, dst_sel: u32, address: u64, data: &'a [u32] },
    DmaData { src_sel: u32, dst_sel: u32, src: u64, dst: u64, bytes: u32, control: u32, control2: u32 },
    CopyData { src_sel: u32, dst_sel: u32, src: u64, dst: u64, control: u32 },
    PfpSyncMe,
    GetLodStats { buffer_size: u32, address: u64, control: u32 },
    /// An opcode KytyPS5's command processor has no handler for.
    Unknown { opcode: u8, body: &'a [u32] },
    /// A known opcode with a length KytyPS5 rejects.
    Malformed { opcode: u8, body: &'a [u32] },
}

/// A packet with its framing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decoded<'a> {
    pub header: u32,
    /// Dwords consumed, header included (64 / 32 for flip / wait-flip-done blocks).
    pub size: usize,
    /// Header bit 0.
    pub predicated: bool,
    pub packet: Packet<'a>,
}

#[inline]
fn lohi(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}

/// Size in dwords of the packet starting with `header` as the header states it (1 for fillers),
/// before AGC block handling. `None` for non-type-3 headers.
pub fn framed_size(header: u32) -> Option<usize> {
    if is_filler(header) {
        Some(1)
    } else if header_type(header) == 3 {
        Some(header_len(header) as usize)
    } else {
        None
    }
}

/// Decodes the packet at the start of `dw`.
pub fn decode(dw: &[u32], opts: DecodeOptions) -> Result<Decoded<'_>, DecodeError> {
    let &header = dw.first().ok_or(DecodeError::Empty)?;
    if is_filler(header) {
        return Ok(Decoded { header, size: 1, predicated: false, packet: Packet::Filler });
    }
    if header_type(header) != 3 {
        return Err(DecodeError::NotType3 { header });
    }
    let len = header_len(header) as usize;
    if len > dw.len() {
        return Err(DecodeError::Truncated { needed: len, available: dw.len() });
    }
    let predicated = header_predicated(header);
    let h = header & !1;
    let op = header_opcode(h);
    let r = header_r(h);
    let b = &dw[1..len];
    let ok = |packet| Ok(Decoded { header, size: len, predicated, packet });
    let malformed = || ok(Packet::Malformed { opcode: op, body: b });
    let n = b.len();

    match op {
        IT_NOP => ok(match r {
            R_ZERO => Packet::Nop { payload: b },
            R_PUSH_MARKER => Packet::PushMarker { payload: b },
            R_POP_MARKER => Packet::PopMarker { payload: b },
            R_CONTEXT_STATE => {
                if (len != 3 && len != 5) || b[0] > 3 {
                    return malformed();
                }
                Packet::ContextState { op: b[0], payload: b }
            }
            R_PSSR => Packet::Pssr { payload: b },
            _ => Packet::NopCustom { r, payload: b },
        }),
        IT_SET_CONTEXT_REG | IT_SET_SH_REG => {
            if n < 1 {
                return malformed();
            }
            let (space, offset) = if op == IT_SET_SH_REG {
                (RegSpace::Sh, b[0])
            } else {
                (RegSpace::Context, regs::normalize_offset(b[0]))
            };
            ok(Packet::SetReg { space, index_form: false, offset, values: &b[1..] })
        }
        IT_SET_UCONFIG_REG | IT_SET_UCONFIG_REG_INDEX => {
            if n < 1 {
                return malformed();
            }
            if (r == 1 || opts.compute_queue) && b[0] == regs::SQ_THREAD_TRACE_USERDATA_2 && n >= 2 {
                if let Some(d) = decode_user_data(dw, h, op, b)? {
                    return Ok(Decoded { predicated, ..d });
                }
            }
            let index_form = op == IT_SET_UCONFIG_REG_INDEX;
            let offset = if index_form { b[0] & 0x0fff_ffff } else { regs::normalize_offset(b[0]) };
            ok(Packet::SetReg { space: RegSpace::Uconfig, index_form, offset, values: &b[1..] })
        }
        IT_SET_CONTEXT_REG_INDIRECT | IT_SET_SH_REG_INDIRECT | IT_SET_UCONFIG_REG_INDIRECT => {
            if len != 5 {
                return malformed();
            }
            let space = match op {
                IT_SET_CONTEXT_REG_INDIRECT => RegSpace::Context,
                IT_SET_SH_REG_INDIRECT => RegSpace::Sh,
                _ => RegSpace::Uconfig,
            };
            ok(Packet::SetRegIndirect {
                space,
                table: lohi(b[0] & !3, b[1]),
                count: b[3] & 0x3fff,
            })
        }
        IT_SET_BASE => {
            if len != 4 {
                return malformed();
            }
            ok(Packet::SetBase {
                index: b[0] & 0xf,
                address: lohi(b[1] & !7, b[2] & 0xffff),
                shader_type: (h >> 1) & 3,
            })
        }
        IT_INDEX_BASE if len == 3 => ok(Packet::IndexBase { address: lohi(b[0], b[1]) }),
        IT_INDEX_BUFFER_SIZE if len == 2 => ok(Packet::IndexBufferSize { count: b[0] }),
        IT_INDEX_TYPE if len == 2 => ok(Packet::IndexType { value: b[0] }),
        IT_NUM_INSTANCES if len == 2 => ok(Packet::NumInstances { count: b[0] }),
        IT_CLEAR_STATE if len == 2 => ok(Packet::ClearState { value: b[0] }),
        IT_PFP_SYNC_ME if len == 2 => ok(Packet::PfpSyncMe),
        IT_DRAW_INDEX_2 if len == 6 => ok(Packet::DrawIndex2 {
            max_index_count: b[0],
            index_address: lohi(b[1], b[2]),
            index_count: b[3],
            initiator: b[4],
        }),
        IT_DRAW_INDEX_OFFSET_2 if len == 5 => ok(Packet::DrawIndexOffset2 {
            max_index_count: b[0],
            index_offset: b[1],
            index_count: b[2],
            initiator: b[3],
        }),
        IT_DRAW_INDEX_AUTO if len == 3 => {
            ok(Packet::DrawIndexAuto { vertex_count: b[0], initiator: b[1] })
        }
        IT_DRAW_INDEX_MULTI_INST if len == 9 => ok(Packet::DrawIndexMultiInst {
            instance_count: b[0],
            object_ids: lohi(b[1], b[2]),
            max_index_count: b[3],
            index_address: lohi(b[4], b[5]),
            index_count: b[6],
            initiator: b[7],
        }),
        IT_DRAW_INDIRECT | IT_DRAW_INDEX_INDIRECT if len == 5 => {
            let indexed = op == IT_DRAW_INDEX_INDIRECT;
            ok(Packet::DrawIndirect {
                indexed,
                data_offset: b[0],
                vertex_offset_reg: b[1] as u16,
                instance_offset_reg: b[2] as u16,
                index_offset_reg: (indexed && b[2] & (1 << 28) != 0).then_some((b[1] >> 16) as u16),
                initiator: b[3],
            })
        }
        IT_DRAW_INDIRECT_MULTI | IT_DRAW_INDEX_INDIRECT_MULTI if len == 10 => {
            let indexed = op == IT_DRAW_INDEX_INDIRECT_MULTI;
            ok(Packet::DrawIndirectMulti {
                indexed,
                data_offset: b[0],
                vertex_offset_reg: b[1] as u16,
                instance_offset_reg: b[2] as u16,
                index_offset_reg: (indexed && b[3] & (1 << 28) != 0).then_some((b[1] >> 16) as u16),
                draw_index_reg: (b[3] >> 31 != 0).then_some(b[3] as u16),
                count_indirect: (b[3] >> 30) & 1 != 0,
                count: b[4],
                count_address: lohi(b[5], b[6]),
                stride: b[7],
                initiator: b[8],
            })
        }
        IT_DISPATCH_DIRECT if len == 5 => {
            ok(Packet::DispatchDirect { x: b[0], y: b[1], z: b[2], initiator: b[3] })
        }
        IT_DISPATCH_INDIRECT if len == 3 => {
            ok(Packet::DispatchIndirect { args: DispatchArgs::Offset(b[0]), initiator: b[1] })
        }
        IT_DISPATCH_INDIRECT if len == 4 => ok(Packet::DispatchIndirect {
            args: DispatchArgs::Address(lohi(b[0], b[1])),
            initiator: b[2],
        }),
        IT_INDIRECT_BUFFER if len == 4 => ok(Packet::IndirectBuffer {
            address: lohi(b[0] & !3, b[1]),
            dwords: b[2] & 0xf_ffff,
            chain: b[2] & (1 << 20) != 0,
            control: b[2],
        }),
        IT_INDIRECT_BUFFER if len == 14 => ok(Packet::Branch {
            mode: b[0] & 3,
            function: (b[0] >> 8) & 7,
            compare_address: lohi(b[1] & !7, b[2]),
            mask: lohi(b[3], b[4]),
            reference: lohi(b[5], b[6]),
            then_address: lohi(b[7] & !3, b[8]),
            then_dwords: b[9] & 0xf_ffff,
            else_address: lohi(b[10] & !3, b[11]),
            else_dwords: b[12] & 0xf_ffff,
        }),
        IT_REWIND if len == 2 => ok(Packet::Rewind {
            released: b[0] & 0x8000_0000 != 0,
            offload: b[0] & 0x0100_0000 != 0,
        }),
        IT_COND_EXEC if len >= 5 => ok(Packet::CondExec {
            address: lohi(b[0] & !3, b[1]),
            exec_dwords: b[3] & 0x3fff,
        }),
        IT_SET_PREDICATION if n >= 2 => {
            const FLAGS_MASK: u32 = 0x0007_1100;
            let (flags, address) = if n >= 3 && b[0] & !FLAGS_MASK == 0 && b[2] <= 0xffff {
                (b[0], lohi(b[1] & 0xffff_fff0, b[2]))
            } else {
                (b[1], lohi(b[0] & 0xffff_fff0, b[1] & 0xff))
            };
            ok(Packet::SetPredication {
                condition: (flags >> 8) & 1,
                wait_op: (flags >> 12) & 1,
                op: (flags >> 16) & 7,
                address,
            })
        }
        IT_RELEASE_MEM if len == 8 => ok(Packet::ReleaseMem {
            event_type: b[0] & 0x3f,
            event_index: (b[0] >> 8) & 0xf,
            gcr_cntl: (b[0] >> 12) & 0xfff,
            cache_policy: (b[0] >> 25) & 3,
            dst_sel: (b[1] >> 16) & 3,
            int_sel: (b[1] >> 24) & 7,
            data_sel: (b[1] >> 29) & 7,
            address: lohi(b[2] & !3, b[3]),
            data: lohi(b[4], b[5]),
            int_ctx_id: b[6] & 0x07ff_ffff,
        }),
        IT_EVENT_WRITE if n >= 1 => {
            let event_type = b[0] & 0x3f;
            let address = if event_type == 0x39 {
                if len != 4 {
                    return malformed();
                }
                Some(lohi(b[1], b[2]))
            } else {
                None
            };
            ok(Packet::EventWrite { event_type, event_index: (b[0] >> 8) & 7, address })
        }
        IT_ACQUIRE_MEM if len == 7 || len == 8 => ok(Packet::AcquireMem {
            coher_cntl: b[0],
            size: lohi(b[1], b[2]),
            base: lohi(b[3], b[4]),
            poll_interval: b[5],
            gcr_cntl: (len == 8).then(|| b[6]),
        }),
        IT_WAIT_REG_MEM if len == 7 && r == 0 => ok(Packet::WaitRegMem {
            is64: false,
            control: b[0],
            function: b[0] & 7,
            address: lohi(b[1] & !3, b[2] & 0x3ffff),
            reference: u64::from(b[3]),
            mask: u64::from(b[4]),
            poll_interval: b[5],
        }),
        IT_WAIT_REG_MEM_64 if len == 9 && r == 0 => ok(Packet::WaitRegMem {
            is64: true,
            control: b[0],
            function: b[0] & 7,
            address: lohi(b[1] & !7, b[2] & 0x3ffff),
            reference: lohi(b[3], b[4]),
            mask: lohi(b[5], b[6]),
            poll_interval: b[7],
        }),
        IT_MEM_SEMAPHORE if len == 4 => ok(Packet::MemSemaphore {
            address: lohi(b[0] & !7, b[1] & 0x3ffff),
            signal: b[2] >> 29 == 6,
            control: b[2],
        }),
        IT_WRITE_DATA if len >= 4 => ok(Packet::WriteData {
            control: b[0],
            dst_sel: (b[0] >> 8) & 0xf,
            address: lohi(b[1], b[2]),
            data: &b[3..],
        }),
        IT_DMA_DATA if len == 7 => {
            let (c, c2) = (b[0], b[5]);
            ok(Packet::DmaData {
                dst_sel: ((c >> 20) & 3) | ((c2 >> 25) & 4) | ((c2 >> 26) & 8),
                src_sel: ((c >> 29) & 3) | ((c2 >> 24) & 4) | ((c2 >> 25) & 8),
                src: lohi(b[1], b[2]),
                dst: lohi(b[3], b[4]),
                bytes: c2 & 0x03ff_ffff,
                control: c,
                control2: c2,
            })
        }
        IT_COPY_DATA if len == 6 => ok(Packet::CopyData {
            src_sel: ((b[0] & 0xf) << 1) | ((b[0] >> 30) & 1),
            dst_sel: ((b[0] >> 8) & 0xf) << 1,
            src: lohi(b[1], b[2]),
            dst: lohi(b[3], b[4]),
            control: b[0],
        }),
        IT_GET_LOD_STATS if len == 5 => ok(Packet::GetLodStats {
            buffer_size: b[0],
            address: lohi(b[1] & 0xffff_ffc0, b[2]),
            control: b[3],
        }),
        _ if HANDLED.contains(&op) => malformed(),
        _ => ok(Packet::Unknown { opcode: op, body: b }),
    }
}

/// Driver user data on SQ_THREAD_TRACE_USERDATA_2 (KytyPS5 `CpOpSetUconfigReg`,
/// `AgcIsInternalDataPacket`). `None`: an ordinary register write.
fn decode_user_data<'a>(
    dw: &'a [u32],
    h: u32,
    op: u8,
    b: &'a [u32],
) -> Result<Option<Decoded<'a>>, DecodeError> {
    let len = header_len(h) as usize;
    let tag = b[1];
    let at = |packet, size| Ok(Some(Decoded { header: dw[0], size, predicated: false, packet }));
    match tag & 0xff00_0000 {
        regs::USERDATA_TAG_FLIP => {
            let size = regs::FLIP_PACKET_DW;
            if dw.len() < size {
                return Err(DecodeError::Truncated { needed: size, available: dw.len() });
            }
            let blk = &dw[1..size];
            let r = header_r(h);
            if blk[3] != header(6, IT_WRITE_DATA, r) || blk[9] != header(8, IT_RELEASE_MEM, 0) {
                return at(Packet::Malformed { opcode: op, body: b }, len);
            }
            return at(
                Packet::Flip {
                    handle: blk[16],
                    buffer_index: ((tag << 24) as i32) >> 27,
                    flip_mode: (tag >> 8) & 0xf,
                    flip_arg: lohi(blk[7], blk[8]),
                    label: lohi(blk[12], blk[13]),
                },
                size,
            );
        }
        regs::USERDATA_TAG_WAIT_FLIP_DONE => {
            let size = regs::WAIT_FLIP_DONE_PACKET_DW;
            if dw.len() < size {
                return Err(DecodeError::Truncated { needed: size, available: dw.len() });
            }
            let blk = &dw[1..size];
            let label = (blk[2] == header(9, IT_WAIT_REG_MEM_64, 0)).then(|| lohi(blk[4], blk[5]));
            return at(
                Packet::WaitFlipDone { buffer_index: ((tag << 27) as i32) >> 27, label },
                size,
            );
        }
        regs::USERDATA_TAG_RESET_QUEUE => {
            return at(Packet::ResetQueue { op: tag & 0xffff }, len);
        }
        _ => {}
    }
    if op != IT_SET_UCONFIG_REG {
        return Ok(None);
    }
    use regs::*;
    let marker = if len == AGC_WAIT_USER_DATA_BEGIN_DW {
        let address = || lohi(b[2], tag & 0xffff);
        match tag & 0xffff_0000 {
            AGC_WAIT_USER_DATA_BEGIN_32_TAG => AgcMarker::WaitBegin32 { address: address() },
            AGC_WAIT_USER_DATA_BEGIN_64_TAG => AgcMarker::WaitBegin64 { address: address() },
            AGC_MEM_SEMAPHORE_SIGNAL_BEGIN_TAG => {
                AgcMarker::SemaphoreSignalBegin { address: address() }
            }
            AGC_MEM_SEMAPHORE_WAIT_BEGIN_TAG => AgcMarker::SemaphoreWaitBegin { address: address() },
            _ => return Ok(None),
        }
    } else if len == AGC_INTERNAL_DATA_PACKET_SIZE_DW {
        match tag {
            AGC_WAIT_USER_DATA_END_TAG => AgcMarker::WaitEnd,
            AGC_MEM_SEMAPHORE_END_TAG => AgcMarker::SemaphoreEnd,
            AGC_DRAW_INDEX_IND_MULTI_BEGIN_TAG => AgcMarker::DrawIndexIndirectMultiBegin,
            AGC_DRAW_INDEX_MULTI_INST_BEGIN_TAG => AgcMarker::DrawIndexMultiInstBegin,
            AGC_DRAW_INDIRECT_MULTI_BEGIN_TAG => AgcMarker::DrawIndirectMultiBegin,
            AGC_DRAW_END_TAG => AgcMarker::DrawEnd,
            _ => return Ok(None),
        }
    } else {
        return Ok(None);
    };
    at(Packet::Agc(marker), len)
}

impl Packet<'_> {
    /// A short stable name (opcode name, or the AGC composite's name).
    pub fn name(&self) -> &'static str {
        match self {
            Packet::Filler => "FILLER",
            Packet::Nop { .. } => "NOP",
            Packet::PushMarker { .. } => "NOP(PUSH_MARKER)",
            Packet::PopMarker { .. } => "NOP(POP_MARKER)",
            Packet::ContextState { .. } => "NOP(CONTEXT_STATE)",
            Packet::Pssr { .. } => "NOP(PSSR)",
            Packet::NopCustom { .. } => "NOP(unknown R)",
            Packet::SetReg { space: RegSpace::Context, .. } => "SET_CONTEXT_REG",
            Packet::SetReg { space: RegSpace::Sh, .. } => "SET_SH_REG",
            Packet::SetReg { space: RegSpace::Uconfig, index_form: false, .. } => "SET_UCONFIG_REG",
            Packet::SetReg { space: RegSpace::Uconfig, index_form: true, .. } => {
                "SET_UCONFIG_REG_INDEX"
            }
            Packet::SetRegIndirect { space: RegSpace::Context, .. } => "SET_CONTEXT_REG_INDIRECT",
            Packet::SetRegIndirect { space: RegSpace::Sh, .. } => "SET_SH_REG_INDIRECT",
            Packet::SetRegIndirect { space: RegSpace::Uconfig, .. } => "SET_UCONFIG_REG_INDIRECT",
            Packet::Agc(m) => match m {
                AgcMarker::WaitBegin32 { .. } => "AGC(WAIT_BEGIN32)",
                AgcMarker::WaitBegin64 { .. } => "AGC(WAIT_BEGIN64)",
                AgcMarker::WaitEnd => "AGC(WAIT_END)",
                AgcMarker::SemaphoreSignalBegin { .. } => "AGC(SEM_SIGNAL_BEGIN)",
                AgcMarker::SemaphoreWaitBegin { .. } => "AGC(SEM_WAIT_BEGIN)",
                AgcMarker::SemaphoreEnd => "AGC(SEM_END)",
                AgcMarker::DrawIndexIndirectMultiBegin => "AGC(DRAW_INDEX_IND_MULTI_BEGIN)",
                AgcMarker::DrawIndexMultiInstBegin => "AGC(DRAW_INDEX_MULTI_INST_BEGIN)",
                AgcMarker::DrawIndirectMultiBegin => "AGC(DRAW_INDIRECT_MULTI_BEGIN)",
                AgcMarker::DrawEnd => "AGC(DRAW_END)",
            },
            Packet::ResetQueue { .. } => "AGC(RESET_QUEUE)",
            Packet::Flip { .. } => "AGC(FLIP)",
            Packet::WaitFlipDone { .. } => "AGC(WAIT_FLIP_DONE)",
            Packet::SetBase { .. } => "SET_BASE",
            Packet::IndexBase { .. } => "INDEX_BASE",
            Packet::IndexBufferSize { .. } => "INDEX_BUFFER_SIZE",
            Packet::IndexType { .. } => "INDEX_TYPE",
            Packet::NumInstances { .. } => "NUM_INSTANCES",
            Packet::ClearState { .. } => "CLEAR_STATE",
            Packet::DrawIndex2 { .. } => "DRAW_INDEX_2",
            Packet::DrawIndexOffset2 { .. } => "DRAW_INDEX_OFFSET_2",
            Packet::DrawIndexAuto { .. } => "DRAW_INDEX_AUTO",
            Packet::DrawIndexMultiInst { .. } => "DRAW_INDEX_MULTI_INST",
            Packet::DrawIndirect { indexed: false, .. } => "DRAW_INDIRECT",
            Packet::DrawIndirect { indexed: true, .. } => "DRAW_INDEX_INDIRECT",
            Packet::DrawIndirectMulti { indexed: false, .. } => "DRAW_INDIRECT_MULTI",
            Packet::DrawIndirectMulti { indexed: true, .. } => "DRAW_INDEX_INDIRECT_MULTI",
            Packet::DispatchDirect { .. } => "DISPATCH_DIRECT",
            Packet::DispatchIndirect { .. } => "DISPATCH_INDIRECT",
            Packet::IndirectBuffer { chain: true, .. } => "INDIRECT_BUFFER(chain)",
            Packet::IndirectBuffer { chain: false, .. } => "INDIRECT_BUFFER(call)",
            Packet::Branch { .. } => "INDIRECT_BUFFER(branch)",
            Packet::Rewind { .. } => "REWIND",
            Packet::CondExec { .. } => "COND_EXEC",
            Packet::SetPredication { .. } => "SET_PREDICATION",
            Packet::ReleaseMem { .. } => "RELEASE_MEM",
            Packet::EventWrite { .. } => "EVENT_WRITE",
            Packet::AcquireMem { .. } => "ACQUIRE_MEM",
            Packet::WaitRegMem { is64: false, .. } => "WAIT_REG_MEM",
            Packet::WaitRegMem { is64: true, .. } => "WAIT_REG_MEM_64",
            Packet::MemSemaphore { .. } => "MEM_SEMAPHORE",
            Packet::WriteData { .. } => "WRITE_DATA",
            Packet::DmaData { .. } => "DMA_DATA",
            Packet::CopyData { .. } => "COPY_DATA",
            Packet::PfpSyncMe => "PFP_SYNC_ME",
            Packet::GetLodStats { .. } => "GET_LOD_STATS",
            Packet::Unknown { .. } => "UNKNOWN",
            Packet::Malformed { .. } => "MALFORMED",
        }
    }

    pub fn is_draw(&self) -> bool {
        matches!(
            self,
            Packet::DrawIndex2 { .. }
                | Packet::DrawIndexOffset2 { .. }
                | Packet::DrawIndexAuto { .. }
                | Packet::DrawIndexMultiInst { .. }
                | Packet::DrawIndirect { .. }
                | Packet::DrawIndirectMulti { .. }
        )
    }

    pub fn is_dispatch(&self) -> bool {
        matches!(self, Packet::DispatchDirect { .. } | Packet::DispatchIndirect { .. })
    }
}

/// Iterates the packets of a dword slice (stops after the first error, which it yields).
pub fn packets(dw: &[u32], opts: DecodeOptions) -> impl Iterator<Item = Result<(usize, Decoded<'_>), DecodeError>> + '_ {
    let mut at = 0usize;
    let mut failed = false;
    std::iter::from_fn(move || {
        if failed || at >= dw.len() {
            return None;
        }
        match decode(&dw[at..], opts) {
            Ok(d) => {
                let pos = at;
                at += d.size;
                Some(Ok((pos, d)))
            }
            Err(e) => {
                failed = true;
                Some(Err(e))
            }
        }
    })
}
