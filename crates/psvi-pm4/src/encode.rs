//! A small PM4 encoder: writes a [`Packet`] as the dwords KytyPS5's `agc.cpp` would. Used by
//! tests (round trips, synthetic command streams); not a complete AGC implementation.
//!
//! [`encode`] is the inverse of [`crate::decode`] for packets whose fields are canonical (within
//! their bit masks, addresses aligned as the layout requires).

use crate::decode::{AgcMarker, DecodeOptions, DispatchArgs, Packet};
use crate::opcodes::*;
use crate::regs::{self, RegSpace};

#[inline]
fn lo(v: u64) -> u32 {
    v as u32
}

#[inline]
fn hi(v: u64) -> u32 {
    (v >> 32) as u32
}

fn user_data_r(opts: DecodeOptions) -> u8 {
    if opts.compute_queue { 0 } else { 1 }
}

/// Appends `p` to `out`.
pub fn encode(p: &Packet<'_>, opts: DecodeOptions, out: &mut Vec<u32>) {
    let mut put = |len: usize, op: u8, r: u8, body: &[u32]| {
        debug_assert_eq!(body.len() + 1, len);
        out.push(header(len as u32, op, r));
        out.extend_from_slice(body);
    };
    let with_payload = |out: &mut Vec<u32>, r: u8, payload: &[u32]| {
        out.push(header(payload.len() as u32 + 1, IT_NOP, r));
        out.extend_from_slice(payload);
    };
    match *p {
        Packet::Filler => out.push(0x8000_0000),
        Packet::Nop { payload } => with_payload(out, R_ZERO, payload),
        Packet::PushMarker { payload } => with_payload(out, R_PUSH_MARKER, payload),
        Packet::PopMarker { payload } => with_payload(out, R_POP_MARKER, payload),
        Packet::ContextState { payload, .. } => with_payload(out, R_CONTEXT_STATE, payload),
        Packet::Pssr { payload } => with_payload(out, R_PSSR, payload),
        Packet::NopCustom { r, payload } => with_payload(out, r, payload),
        Packet::SetReg { space, index_form, offset, values } => {
            let op = match (space, index_form) {
                (RegSpace::Context, _) => IT_SET_CONTEXT_REG,
                (RegSpace::Sh, _) => IT_SET_SH_REG,
                (RegSpace::Uconfig, false) => IT_SET_UCONFIG_REG,
                (RegSpace::Uconfig, true) => IT_SET_UCONFIG_REG_INDEX,
            };
            out.push(header(values.len() as u32 + 2, op, 0));
            out.push(offset);
            out.extend_from_slice(values);
        }
        Packet::SetRegIndirect { space, table, count } => {
            let op = match space {
                RegSpace::Context => IT_SET_CONTEXT_REG_INDIRECT,
                RegSpace::Sh => IT_SET_SH_REG_INDIRECT,
                RegSpace::Uconfig => IT_SET_UCONFIG_REG_INDIRECT,
            };
            put(5, op, 0, &[lo(table) & !3, hi(table), 0x8000_0000, count & 0x3fff]);
        }
        Packet::Agc(m) => {
            let r = user_data_r(opts);
            let (tag, address) = match m {
                AgcMarker::WaitBegin32 { address } => (regs::AGC_WAIT_USER_DATA_BEGIN_32_TAG, Some(address)),
                AgcMarker::WaitBegin64 { address } => (regs::AGC_WAIT_USER_DATA_BEGIN_64_TAG, Some(address)),
                AgcMarker::SemaphoreSignalBegin { address } => {
                    (regs::AGC_MEM_SEMAPHORE_SIGNAL_BEGIN_TAG, Some(address))
                }
                AgcMarker::SemaphoreWaitBegin { address } => {
                    (regs::AGC_MEM_SEMAPHORE_WAIT_BEGIN_TAG, Some(address))
                }
                AgcMarker::WaitEnd => (regs::AGC_WAIT_USER_DATA_END_TAG, None),
                AgcMarker::SemaphoreEnd => (regs::AGC_MEM_SEMAPHORE_END_TAG, None),
                AgcMarker::DrawIndexIndirectMultiBegin => (regs::AGC_DRAW_INDEX_IND_MULTI_BEGIN_TAG, None),
                AgcMarker::DrawIndexMultiInstBegin => (regs::AGC_DRAW_INDEX_MULTI_INST_BEGIN_TAG, None),
                AgcMarker::DrawIndirectMultiBegin => (regs::AGC_DRAW_INDIRECT_MULTI_BEGIN_TAG, None),
                AgcMarker::DrawEnd => (regs::AGC_DRAW_END_TAG, None),
            };
            match address {
                Some(a) => put(
                    4,
                    IT_SET_UCONFIG_REG,
                    r,
                    &[regs::SQ_THREAD_TRACE_USERDATA_2, tag | ((a >> 32) as u32 & 0xffff), lo(a)],
                ),
                None => put(3, IT_SET_UCONFIG_REG, r, &[regs::SQ_THREAD_TRACE_USERDATA_2, tag]),
            }
        }
        Packet::ResetQueue { op } => put(
            3,
            IT_SET_UCONFIG_REG,
            user_data_r(opts),
            &[regs::SQ_THREAD_TRACE_USERDATA_2, regs::USERDATA_TAG_RESET_QUEUE | (op & 0xffff)],
        ),
        Packet::Flip { handle, buffer_index, flip_mode, flip_arg, label } => {
            // agc.cpp set_flip.
            let r = user_data_r(opts);
            let shown = buffer_index >= 0;
            let mut blk = [0u32; regs::FLIP_PACKET_DW];
            blk[0] = header(4, IT_SET_UCONFIG_REG, r);
            blk[1] = regs::SQ_THREAD_TRACE_USERDATA_2;
            blk[2] = regs::USERDATA_TAG_FLIP
                | 0x10000
                | ((flip_mode & 0xf) << 8)
                | (((buffer_index as u32) & 0x1f) << 3)
                | 7;
            blk[4] = header(6, IT_WRITE_DATA, r);
            blk[5] = 0x0601_0000;
            blk[6] = 0xc343;
            blk[8] = lo(flip_arg);
            blk[9] = hi(flip_arg);
            blk[10] = header(8, IT_RELEASE_MEM, 0);
            blk[11] = if opts.compute_queue { 0x0620_062f } else { 0x0620_0504 };
            blk[12] = if shown { 0x4201_0000 } else { 0x0201_0000 };
            blk[13] = lo(label) & !3;
            blk[14] = hi(label);
            blk[15] = u32::from(shown);
            blk[17] = handle & 0x0fff_ffff;
            blk[18] = header(regs::FLIP_PACKET_DW as u32 - 18, IT_NOP, 0);
            out.extend_from_slice(&blk);
        }
        Packet::WaitFlipDone { buffer_index, label } => {
            // agc.cpp AgcDcbWaitUntilSafeForRendering.
            let r = user_data_r(opts);
            let index = (buffer_index as u32) & 0x1f;
            let mut blk = [0u32; regs::WAIT_FLIP_DONE_PACKET_DW];
            blk[0] = header(3, IT_SET_UCONFIG_REG, r);
            blk[1] = regs::SQ_THREAD_TRACE_USERDATA_2;
            blk[2] = regs::USERDATA_TAG_WAIT_FLIP_DONE | index;
            match label {
                Some(l) => {
                    blk[3] = header(9, IT_WAIT_REG_MEM_64, 0);
                    blk[4] = 0x13; // equal, memory space
                    blk[5] = lo(l) & !7;
                    blk[6] = hi(l) & 0x3ffff;
                    blk[9] = u32::MAX;
                    blk[10] = u32::MAX;
                    blk[11] = 0x40;
                }
                None => blk[3] = header(9, IT_NOP, 0),
            }
            blk[12] = header(3, IT_SET_UCONFIG_REG, r);
            blk[13] = regs::SQ_THREAD_TRACE_USERDATA_2;
            blk[14] = regs::USERDATA_TAG_WAIT_FLIP_DONE | 0x20 | index;
            blk[15] = header(regs::WAIT_FLIP_DONE_PACKET_DW as u32 - 15, IT_NOP, 0);
            out.extend_from_slice(&blk);
        }
        Packet::SetBase { index, address, shader_type } => {
            out.push(header(4, IT_SET_BASE, 0) | ((shader_type & 3) << 1));
            out.extend_from_slice(&[index & 0xf, lo(address) & !7, hi(address) & 0xffff]);
        }
        Packet::IndexBase { address } => put(3, IT_INDEX_BASE, 0, &[lo(address), hi(address)]),
        Packet::IndexBufferSize { count } => put(2, IT_INDEX_BUFFER_SIZE, 0, &[count]),
        Packet::IndexType { value } => put(2, IT_INDEX_TYPE, 0, &[value]),
        Packet::NumInstances { count } => put(2, IT_NUM_INSTANCES, 0, &[count]),
        Packet::ClearState { value } => put(2, IT_CLEAR_STATE, 0, &[value]),
        Packet::PfpSyncMe => put(2, IT_PFP_SYNC_ME, 0, &[0]),
        Packet::DrawIndex2 { max_index_count, index_address, index_count, initiator } => put(
            6,
            IT_DRAW_INDEX_2,
            0,
            &[max_index_count, lo(index_address), hi(index_address), index_count, initiator],
        ),
        Packet::DrawIndexOffset2 { max_index_count, index_offset, index_count, initiator } => put(
            5,
            IT_DRAW_INDEX_OFFSET_2,
            0,
            &[max_index_count, index_offset, index_count, initiator],
        ),
        Packet::DrawIndexAuto { vertex_count, initiator } => {
            put(3, IT_DRAW_INDEX_AUTO, 0, &[vertex_count, initiator])
        }
        Packet::DrawIndexMultiInst {
            instance_count,
            object_ids,
            max_index_count,
            index_address,
            index_count,
            initiator,
        } => put(
            9,
            IT_DRAW_INDEX_MULTI_INST,
            0,
            &[
                instance_count,
                lo(object_ids),
                hi(object_ids),
                max_index_count,
                lo(index_address),
                hi(index_address),
                index_count,
                initiator,
            ],
        ),
        Packet::DrawIndirect {
            indexed,
            data_offset,
            vertex_offset_reg,
            instance_offset_reg,
            index_offset_reg,
            initiator,
        } => {
            let w1 = u32::from(vertex_offset_reg) | (u32::from(index_offset_reg.unwrap_or(0)) << 16);
            let w2 = u32::from(instance_offset_reg) | if index_offset_reg.is_some() { 1 << 28 } else { 0 };
            let op = if indexed { IT_DRAW_INDEX_INDIRECT } else { IT_DRAW_INDIRECT };
            put(5, op, 0, &[data_offset, w1, w2, initiator]);
        }
        Packet::DrawIndirectMulti {
            indexed,
            data_offset,
            vertex_offset_reg,
            instance_offset_reg,
            index_offset_reg,
            draw_index_reg,
            count_indirect,
            count,
            count_address,
            stride,
            initiator,
        } => {
            let w1 = u32::from(vertex_offset_reg) | (u32::from(index_offset_reg.unwrap_or(0)) << 16);
            let w3 = draw_index_reg.map_or(0, |r| u32::from(r) | (1 << 31))
                | (u32::from(count_indirect) << 30)
                | if index_offset_reg.is_some() { 1 << 28 } else { 0 };
            let op = if indexed { IT_DRAW_INDEX_INDIRECT_MULTI } else { IT_DRAW_INDIRECT_MULTI };
            put(
                10,
                op,
                0,
                &[
                    data_offset,
                    w1,
                    u32::from(instance_offset_reg),
                    w3,
                    count,
                    lo(count_address),
                    hi(count_address),
                    stride,
                    initiator,
                ],
            );
        }
        Packet::DispatchDirect { x, y, z, initiator } => {
            put(5, IT_DISPATCH_DIRECT, 0, &[x, y, z, initiator])
        }
        Packet::DispatchIndirect { args: DispatchArgs::Offset(o), initiator } => {
            put(3, IT_DISPATCH_INDIRECT, 0, &[o, initiator])
        }
        Packet::DispatchIndirect { args: DispatchArgs::Address(a), initiator } => {
            put(4, IT_DISPATCH_INDIRECT, 0, &[lo(a), hi(a), initiator])
        }
        Packet::IndirectBuffer { address, dwords, chain, control } => {
            let control = (control & !0x1f_ffff) | (dwords & 0xf_ffff) | (u32::from(chain) << 20);
            put(4, IT_INDIRECT_BUFFER, 0, &[lo(address) & !3, hi(address), control]);
        }
        Packet::Branch {
            mode,
            function,
            compare_address,
            mask,
            reference,
            then_address,
            then_dwords,
            else_address,
            else_dwords,
        } => put(
            14,
            IT_INDIRECT_BUFFER,
            0,
            &[
                (mode & 3) | ((function & 7) << 8),
                lo(compare_address) & !7,
                hi(compare_address),
                lo(mask),
                hi(mask),
                lo(reference),
                hi(reference),
                lo(then_address) & !3,
                hi(then_address),
                then_dwords & 0xf_ffff,
                lo(else_address) & !3,
                hi(else_address),
                else_dwords & 0xf_ffff,
            ],
        ),
        Packet::Rewind { released, offload } => put(
            2,
            IT_REWIND,
            0,
            &[(u32::from(released) << 31) | (u32::from(offload) << 24)],
        ),
        Packet::CondExec { address, exec_dwords } => {
            put(5, IT_COND_EXEC, 0, &[lo(address) & !3, hi(address), 0, exec_dwords & 0x3fff])
        }
        Packet::SetPredication { condition, op, wait_op, address } => put(
            4,
            IT_SET_PREDICATION,
            0,
            &[
                ((condition & 1) << 8) | ((wait_op & 1) << 12) | ((op & 7) << 16),
                lo(address) & !0xf,
                hi(address),
            ],
        ),
        Packet::ReleaseMem {
            event_type,
            event_index,
            gcr_cntl,
            cache_policy,
            dst_sel,
            int_sel,
            data_sel,
            address,
            data,
            int_ctx_id,
        } => put(
            8,
            IT_RELEASE_MEM,
            0,
            &[
                (event_type & 0x3f) | ((event_index & 0xf) << 8) | ((gcr_cntl & 0xfff) << 12) | ((cache_policy & 3) << 25),
                ((dst_sel & 3) << 16) | ((int_sel & 7) << 24) | ((data_sel & 7) << 29),
                lo(address) & !3,
                hi(address),
                lo(data),
                hi(data),
                int_ctx_id & 0x07ff_ffff,
            ],
        ),
        Packet::EventWrite { event_type, event_index, address } => {
            let w0 = (event_type & 0x3f) | ((event_index & 7) << 8);
            match address {
                Some(a) => put(4, IT_EVENT_WRITE, 0, &[w0, lo(a), hi(a)]),
                None => put(2, IT_EVENT_WRITE, 0, &[w0]),
            }
        }
        Packet::AcquireMem { coher_cntl, size, base, poll_interval, gcr_cntl } => {
            let mut b = vec![coher_cntl, lo(size), hi(size), lo(base), hi(base), poll_interval];
            if let Some(g) = gcr_cntl {
                b.push(g);
            }
            put(b.len() + 1, IT_ACQUIRE_MEM, 0, &b);
        }
        Packet::WaitRegMem { is64: false, control, address, reference, mask, poll_interval, .. } => put(
            7,
            IT_WAIT_REG_MEM,
            0,
            &[control, lo(address) & !3, hi(address) & 0x3ffff, lo(reference), lo(mask), poll_interval],
        ),
        Packet::WaitRegMem { is64: true, control, address, reference, mask, poll_interval, .. } => put(
            9,
            IT_WAIT_REG_MEM_64,
            0,
            &[
                control,
                lo(address) & !7,
                hi(address) & 0x3ffff,
                lo(reference),
                hi(reference),
                lo(mask),
                hi(mask),
                poll_interval,
            ],
        ),
        Packet::MemSemaphore { address, control, .. } => {
            put(4, IT_MEM_SEMAPHORE, 0, &[lo(address) & !7, hi(address) & 0x3ffff, control])
        }
        Packet::WriteData { control, address, data, .. } => {
            out.push(header(data.len() as u32 + 4, IT_WRITE_DATA, 0));
            out.extend_from_slice(&[control, lo(address), hi(address)]);
            out.extend_from_slice(data);
        }
        Packet::DmaData { src, dst, control, control2, .. } => put(
            7,
            IT_DMA_DATA,
            0,
            &[control, lo(src), hi(src), lo(dst), hi(dst), control2],
        ),
        Packet::CopyData { src, dst, control, .. } => {
            put(6, IT_COPY_DATA, 0, &[control, lo(src), hi(src), lo(dst), hi(dst)])
        }
        Packet::GetLodStats { buffer_size, address, control } => put(
            5,
            IT_GET_LOD_STATS,
            0,
            &[buffer_size, lo(address) & 0xffff_ffc0, hi(address), control],
        ),
        Packet::Unknown { opcode, body } | Packet::Malformed { opcode, body } => {
            out.push(header(body.len() as u32 + 1, opcode, 0));
            out.extend_from_slice(body);
        }
    }
}

/// Builds command streams for tests.
#[derive(Clone, Debug, Default)]
pub struct Builder {
    pub dw: Vec<u32>,
    pub opts: DecodeOptions,
}

impl Builder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, p: Packet<'_>) -> &mut Self {
        encode(&p, self.opts, &mut self.dw);
        self
    }

    /// Dword offset of the next packet.
    pub fn pos(&self) -> usize {
        self.dw.len()
    }

    /// An AGC wait as agc.cpp `wait_reg_mem` writes it: begin tag, WAIT_REG_MEM, end tag.
    pub fn agc_wait_reg_mem32(&mut self, address: u64, function: u32, reference: u32, mask: u32) -> &mut Self {
        self.push(Packet::Agc(AgcMarker::WaitBegin32 { address }));
        self.push(Packet::WaitRegMem {
            is64: false,
            control: 0x10 | (function & 7),
            function: function & 7,
            address,
            reference: u64::from(reference),
            mask: u64::from(mask),
            poll_interval: 10,
        });
        self.push(Packet::Agc(AgcMarker::WaitEnd))
    }
}
