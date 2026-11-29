//! Copying resolved ops between flat-table segments (worker arena -> output, in op order) and
//! the conversion to the legacy per-op output types.

use crate::output as old;
use psvi_ir::Span32;
use psvi_ir::resolved::{ResolvedKind, ResolvedOp, ResolvedSegment, StageBinding};

fn copy<T: Clone>(dst: &mut Vec<T>, src: &[T], s: Span32) -> Span32 {
    let before = dst.len();
    dst.extend_from_slice(s.get(src));
    Span32::since(dst, before)
}

/// Copies one stage binding with everything its spans reference.
pub fn append_stage(dst: &mut ResolvedSegment, src: &ResolvedSegment, sb: &StageBinding) {
    let mut b = *sb;
    b.module.specialization = copy(&mut dst.bytes, &src.bytes, sb.module.specialization);
    b.user_data = copy(&mut dst.words, &src.words, sb.user_data);
    b.flat_srt = copy(&mut dst.words, &src.words, sb.flat_srt);
    b.buffers = copy(&mut dst.buffers, &src.buffers, sb.buffers);
    b.images = copy(&mut dst.images, &src.images, sb.images);
    b.samplers = copy(&mut dst.samplers, &src.samplers, sb.samplers);
    b.vertex_resources = copy(
        &mut dst.vertex_resources,
        &src.vertex_resources,
        sb.vertex_resources,
    );
    let heap_before = dst.heap.len();
    for h in sb.heap.get(&src.heap) {
        let mut h = *h;
        h.kinds = copy(&mut dst.heap_kinds, &src.heap_kinds, h.kinds);
        dst.heap.push(h);
    }
    b.heap = Span32::since(&dst.heap, heap_before);
    dst.stages.push(b);
}

/// Copies one op of `src` (draw/dispatch with its stages, accesses, uploads, draw state) to the
/// end of `dst`.
pub fn append_op(dst: &mut ResolvedSegment, src: &ResolvedSegment, op: &ResolvedOp) {
    let mut kind = op.kind;
    match &mut kind {
        ResolvedKind::Draw(w) | ResolvedKind::Dispatch(w) => {
            let before = dst.stages.len();
            for sb in w.stages.get(&src.stages) {
                append_stage(dst, src, sb);
            }
            w.stages = Span32::since(&dst.stages, before);
            let old_acc = w.accesses;
            w.accesses = copy(&mut dst.accesses, &src.accesses, w.accesses);
            // Memory identity: canonical pieces follow their accesses, bases are merged.
            for k in 0..old_acc.len as usize {
                let si = old_acc.start as usize + k;
                let di = w.accesses.start as usize + k;
                if let psvi_ir::resolved::CanonRanges::Many(it) = src.canonical_ranges(si) {
                    let pieces: Vec<(u64, u64)> =
                        it.map(|c| (c.range.address, c.range.bytes)).collect();
                    dst.push_canon(di, &pieces);
                }
            }
            for b in &src.canon_bases {
                dst.push_canon_base(b.address, b.canonical);
            }
            if src.alias_generation != 0 {
                dst.alias_generation = src.alias_generation;
            }
            w.uploads = copy(&mut dst.uploads, &src.uploads, w.uploads);
            if let Some(st) = &mut w.state {
                st.colors = copy(&mut dst.color_states, &src.color_states, st.colors);
                st.vertex_buffers = copy(
                    &mut dst.vertex_buffers,
                    &src.vertex_buffers,
                    st.vertex_buffers,
                );
                st.vertex_resources = copy(
                    &mut dst.vertex_state,
                    &src.vertex_state,
                    st.vertex_resources,
                );
                st.dynamic.viewports =
                    copy(&mut dst.viewports, &src.viewports, st.dynamic.viewports);
                st.dynamic.clip_planes = copy(&mut dst.words, &src.words, st.dynamic.clip_planes);
            }
        }
        ResolvedKind::MemWrite(m) => {
            if let psvi_ir::resolved::MemWriteSource::Data(s) = &mut m.source {
                *s = copy(&mut dst.words, &src.words, *s);
            }
        }
        _ => {}
    }
    let reasons: Vec<_> = op.reasons.get(&src.reasons).to_vec();
    dst.push_op(op.id, op.packet, kind, &reasons);
}

fn access(b: psvi_ir::resolved::BindAccess) -> psvi_shader::Access {
    psvi_shader::Access {
        read: b.read,
        written: b.written,
        atomic: b.atomic,
    }
}

/// The legacy output of a draw/dispatch (accesses and uploads are filled by the caller).
pub fn legacy_op(
    seg: &ResolvedSegment,
    op: &ResolvedOp,
    index: u32,
    queue: u32,
) -> old::ResolvedOp {
    let (work, class) = match &op.kind {
        ResolvedKind::Draw(w) => (Some(w), old::OpClass::Draw { indirect: false }),
        ResolvedKind::Dispatch(w) => (
            Some(w),
            old::OpClass::Dispatch {
                indirect: w.indirect.is_some(),
            },
        ),
        _ => (None, old::OpClass::Draw { indirect: false }),
    };
    let mut stages = Vec::new();
    if let Some(w) = work {
        for sb in w.stages.get(&seg.stages) {
            stages.push(old::StageBinding {
                slot: sb.slot,
                stage: sb.stage,
                code_addr: sb.code_addr,
                program_key_hash: sb.module.program_key_hash,
                module_id: sb.module.module_id,
                specialization: sb.module.specialization.get(&seg.bytes).to_vec(),
                user_data: sb.user_data.get(&seg.words).to_vec(),
                push_window: sb.push_window,
                buffers: sb
                    .buffers
                    .get(&seg.buffers)
                    .iter()
                    .map(|b| old::BufferBinding {
                        vsharp: b.vsharp,
                        range: old::GuestRange {
                            address: b.range.address,
                            bytes: b.range.bytes,
                        },
                        access: access(b.access),
                    })
                    .collect(),
                images: sb
                    .images
                    .get(&seg.images)
                    .iter()
                    .map(|i| old::ImageBinding {
                        tsharp: i.tsharp,
                        dword_count: i.dword_count,
                        address: i.key.address,
                        access: access(i.access),
                    })
                    .collect(),
                samplers: sb.samplers.get(&seg.samplers).to_vec(),
                flat_srt: sb.flat_srt.get(&seg.words).to_vec(),
                heap: sb
                    .heap
                    .get(&seg.heap)
                    .iter()
                    .map(|h| old::HeapUse {
                        table: old::GuestRange::default(),
                        slot_count: h.slot_count,
                        kinds: h.kinds.get(&seg.heap_kinds).to_vec(),
                    })
                    .collect(),
                vertex_resources: sb.vertex_resources.get(&seg.vertex_resources).to_vec(),
                workgroup_counts: None,
                indirect_args: work.and_then(|w| w.indirect).map_or(0, |i| i.address),
                page_table: match sb.page_table {
                    psvi_ir::resolved::PageTableUse::None => old::PageTableUse::None,
                    psvi_ir::resolved::PageTableUse::ReadOnly => old::PageTableUse::ReadOnly,
                    psvi_ir::resolved::PageTableUse::ReadWrite => old::PageTableUse::ReadWrite,
                    psvi_ir::resolved::PageTableUse::Unknown => old::PageTableUse::Unknown,
                },
                call_link: sb.call_link,
            });
        }
    }
    old::ResolvedOp {
        index,
        queue,
        packet: op.packet,
        class,
        stages,
        accesses: Vec::new(),
        uploads: Vec::new(),
        unresolved: Vec::new(),
    }
}
