//! Resources from the reference's resource plan (SHC6, "plan source").
//!
//! The reference translator records one `MemoryInfo` per IR memory instruction while it
//! translates (`Translator::AddMemoryInfo`, frontend/translate/Memory.cpp:218-222), in translation
//! order: the blocks of the goto-eliminated graph, instructions in order. A guest instruction
//! split into per-dword IR instructions appends entries with `component_index` 1.. after its first
//! (S_LOAD Memory.cpp:356-379, FLAT_LOAD :561-585, FLAT_STORE :587-614); DS_READ2 / DS_WRITE2 with
//! two different offsets append a second entry at the secondary offset (:776-835). Resource
//! tracking patches `resource` / `sampler` of every collected instruction to the tracked resource
//! index (ResourceTracking.cpp:610-616) and the plan keeps the entries and the resource lists as
//! tracked (ExtractResourcePlan, ResourceMaterialization.cpp:1852-1861). The entry does not
//! store the pc (it lives in the IR instruction's `MemoryFlags`), so entries are paired with the
//! decoded guest instructions by order and every field both sides know is checked.
//!
//! [`ReferenceResources`] is plain data (decoded elsewhere from `kyty_shader_plan_serialize`
//! bytes); [`pair_entries`] maps guest pcs to entries; [`apply`] replaces a translated program's
//! resource table by the plan's lists and points every memory operation at the plan's resource
//! for its guest instruction, so the resource lists equal the reference's by construction.

use crate::ir::{BufferResource, ImageResource, IrOp, IrProgram, ResourceSource, SamplerResource};
use crate::types::{AccessFlags, BufferId, ImageId, SafeReason, SamplerId};
use psvi_shc_decode::{Family, ImageDimension, Instruction, Opcode};
use std::collections::BTreeMap;

/// Reference `ResourceKind` values (ShaderIR.h:54-68).
pub mod kind {
    pub const SCALAR_BUFFER: i32 = 1;
    pub const SCALAR_ADDRESS: i32 = 2;
    pub const BUFFER: i32 = 3;
    pub const INDIRECT_BUFFER: i32 = 4;
    pub const FLAT: i32 = 5;
    pub const GLOBAL: i32 = 7;
    pub const SCRATCH: i32 = 8;
    pub const LDS: i32 = 9;
    pub const GDS: i32 = 10;
    pub const IMAGE: i32 = 11;
}

/// One `MemoryInfo` of the plan (ShaderIR.h:76-102), the fields used here.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RefMemoryEntry {
    pub kind: i32,
    pub resource: u32,
    pub sampler: u32,
    pub offset: u32,
    pub secondary_offset: u32,
    pub dmask: u32,
    pub data_bits: u32,
    pub component_index: u32,
    pub image_sample_flags: u32,
    pub typed: bool,
    pub formatted: bool,
    pub idxen: bool,
    pub offen: bool,
    /// the read became a flattened-SRT read (PlanScalarReads, ResourceTracking.cpp:1640)
    pub planning_only: bool,
}

/// A tracked buffer (`BufferResource`, ShaderIR.h:185-213).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RefBuffer {
    pub read: bool,
    pub written: bool,
    pub atomic: bool,
    pub formatted: bool,
    pub scalar: bool,
    /// a buffer operation that is not a planned read uses it (ShaderInfoCollection.cpp:296-315):
    /// only live buffers get a descriptor element (DefineDescriptors, spirvEmitterModule.cpp:240-247)
    pub live: bool,
}

/// A tracked image (`ImageResource`, ShaderIR.h:219-251).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RefImage {
    /// `ImageResourceClass::Storage` (else sampled)
    pub storage: bool,
    /// `Decoder::ImageDimension` as a number (0 unknown, 1 1D, 2 1D array, 3 2D, 4 3D, 5 2D
    /// array, 6 2D MSAA, 7 2D MSAA array)
    pub dimension: u32,
    pub mip_dynamic: bool,
    pub read: bool,
    pub written: bool,
    pub atomic: bool,
    pub depth_compare: bool,
    pub cube: bool,
    pub r128: bool,
}

/// A tracked sampler (`SamplerResource`, ShaderIR.h:412-429).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RefSampler {
    pub depth_compare: bool,
}

/// The reference's tracked resources of one program (its stored resource plan).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReferenceResources {
    pub entries: Vec<RefMemoryEntry>,
    pub buffers: Vec<RefBuffer>,
    pub images: Vec<RefImage>,
    pub samplers: Vec<RefSampler>,
    /// (image, sampler)
    pub sampled_pairs: Vec<(u32, u32)>,
    /// The kept flattened-SRT reads: (memory entry index, slot) (`ResourcePlan::srt_reads`;
    /// a planned read equivalent to a kept one shares its slot and is not listed).
    pub srt_reads: Vec<(u32, u32)>,
    /// Number of flattened-SRT words.
    pub srt_words: u32,
    /// The table facts of every image / sampler whose descriptor source is an indirect
    /// descriptor (SHC7; `crate::indirect`), by resource index.
    pub image_tables: Vec<Option<crate::indirect::TableFacts>>,
    pub sampler_tables: Vec<Option<crate::indirect::TableFacts>>,
}

/// The reference plan's `ResourceKind` for a decoded memory instruction.
pub fn memory_kind(i: &Instruction) -> Option<i32> {
    // The reference emits BVH operations without a MemoryInfo entry (Memory.cpp).
    if matches!(i.opcode, Opcode::ImageBvhIntersectRay | Opcode::ImageBvh8IntersectRay) {
        return None;
    }
    Some(match i.family {
        Family::Smem => {
            if matches!(
                i.opcode,
                Opcode::SLoadDword | Opcode::SLoadDwordx2 | Opcode::SLoadDwordx4 | Opcode::SLoadDwordx8 | Opcode::SLoadDwordx16
            ) {
                kind::SCALAR_ADDRESS
            } else {
                kind::SCALAR_BUFFER
            }
        }
        Family::Mubuf | Family::Mtbuf => kind::BUFFER,
        Family::Flat => match i.memory_segment {
            1 => kind::SCRATCH,
            2 => kind::GLOBAL,
            _ => kind::FLAT,
        },
        Family::Ds => {
            if i.gds {
                kind::GDS
            } else {
                kind::LDS
            }
        }
        Family::Mimg => kind::IMAGE,
        _ => return None,
    })
}

/// The first field of `e` that differs from the decoded instruction (MemoryInfoFromDecoded,
/// Memory.cpp:64-120), or `None`.
fn mismatch(i: &Instruction, e: &RefMemoryEntry) -> Option<&'static str> {
    let k = memory_kind(i)?;
    // a load through a GPU-selected descriptor becomes IndirectBuffer (ResourceTracking.cpp:5942-5969)
    let same = e.kind == k || (e.kind == kind::INDIRECT_BUFFER && (k == kind::SCALAR_BUFFER || k == kind::BUFFER));
    if !same {
        return Some("kind");
    }
    if e.offset != i.offset {
        return Some("offset");
    }
    if e.secondary_offset != i.secondary_offset {
        return Some("secondary offset");
    }
    if k == kind::IMAGE && (e.dmask != i.dmask || e.image_sample_flags != i.image_sample_flags) {
        return Some("image fields");
    }
    if e.data_bits != i.data_bits {
        return Some("data bits");
    }
    if e.typed != i.typed || e.formatted != i.formatted || e.idxen != i.idxen || e.offen != i.offen {
        return Some("flags");
    }
    None
}

fn is_ds_pair(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::DsRead2B32
            | Opcode::DsRead2St64B32
            | Opcode::DsRead2B64
            | Opcode::DsRead2St64B64
            | Opcode::DsWrite2B32
            | Opcode::DsWrite2St64B32
            | Opcode::DsWrite2B64
            | Opcode::DsWrite2St64B64
    )
}

/// Guest instruction indices in translation order: the blocks of the structurized graph (the
/// reference translates the goto-eliminated graph, ShaderRecompiler.cpp:606), else program order.
pub fn translation_order(program: &psvi_shc_decode::Program) -> Vec<usize> {
    let g = crate::build_graph(program);
    match crate::structurize(&g) {
        Ok(s) => s.blocks.iter().flat_map(|b| b.inst_begin..b.inst_end).collect(),
        Err(_) => (0..program.instructions.len()).collect(),
    }
}

/// Pairs the plan's entries with the guest memory instructions in translation order: pc -> index
/// of the instruction's first entry. `vertex_fetch`: formatted MUBUF loads may have no entry (the
/// reference turns embedded vertex fetch into vertex attributes, GetAttribute). Every entry must
/// be paired and every paired entry must agree with its instruction, else the first difference.
pub fn pair_entries(
    program: &psvi_shc_decode::Program,
    entries: &[RefMemoryEntry],
    vertex_fetch: bool,
) -> Result<BTreeMap<u32, usize>, String> {
    let mut out = BTreeMap::new();
    let mut e = 0usize;
    for k in translation_order(program) {
        let Some(i) = program.instructions.get(k) else { continue };
        if memory_kind(i).is_none() {
            continue;
        }
        let fetch = vertex_fetch && i.family == Family::Mubuf && i.formatted;
        let Some(m) = entries.get(e) else {
            if fetch {
                continue;
            }
            return Err(format!("guest memory instruction without a plan entry ({:?} at pc {:#x})", i.family, i.pc));
        };
        if let Some(w) = mismatch(i, m) {
            if fetch {
                continue;
            }
            return Err(format!("plan entry {e} differs from the guest instruction at pc {:#x}: {w} ({:?})", i.pc, i.family));
        }
        out.insert(i.pc, e);
        e += 1;
        while entries.get(e).is_some_and(|x| x.component_index > 0 && x.kind == m.kind) {
            e += 1;
        }
        if is_ds_pair(i.opcode)
            && i.offset != i.secondary_offset
            && entries.get(e).is_some_and(|x| x.kind == m.kind && x.offset == i.secondary_offset)
        {
            e += 1;
        }
    }
    if e < entries.len() {
        return Err(format!("plan entries after the last guest memory instruction (kind {})", entries[e].kind));
    }
    Ok(out)
}

fn dimension(d: u32) -> ImageDimension {
    match d {
        1 => ImageDimension::Dim1D,
        2 => ImageDimension::Dim1DArray,
        3 => ImageDimension::Dim2D,
        4 => ImageDimension::Dim3D,
        5 => ImageDimension::Dim2DArray,
        6 => ImageDimension::Dim2DMsaa,
        7 => ImageDimension::Dim2DMsaaArray,
        _ => ImageDimension::Unknown,
    }
}

/// Replaces the program's resource table by the reference's lists and rewrites every memory
/// operation's buffer / image / sampler to the reference's resource of its guest instruction
/// (`IrProgram::mem_pc` -> `pcs` -> entry). An operation without a pc, without an entry, or whose
/// entry names no resource of the right list is an error: the module would not be the
/// reference's by construction. Our descriptor source and identity are kept on the plan resource
/// the operations first map to (the walk plan and diagnostics use them).
pub fn apply(ir: &mut IrProgram, refs: &ReferenceResources, pcs: &BTreeMap<u32, usize>) -> Result<(), SafeReason> {
    let err = |s: String| SafeReason::ResourceDiscovery(format!("reference plan: {s}"));
    let old = std::mem::take(&mut ir.resources.buffers);
    let old_images = std::mem::take(&mut ir.resources.images);
    let old_samplers = std::mem::take(&mut ir.resources.samplers);
    let mut bsrc: Vec<Option<(ResourceSource, Vec<u32>)>> = vec![None; refs.buffers.len()];
    // only scalar reads reach the buffer (ours, over every operation mapped to it)
    let mut scalar_only: Vec<Option<bool>> = vec![None; refs.buffers.len()];
    let mut isrc: Vec<Option<(ResourceSource, Vec<u32>)>> = vec![None; refs.images.len()];
    let mut ssrc: Vec<Option<(ResourceSource, Vec<u32>)>> = vec![None; refs.samplers.len()];
    let mem_pc = std::mem::take(&mut ir.mem_pc);
    let entry_of = |id: u32| -> Result<&RefMemoryEntry, SafeReason> {
        let pc = mem_pc.get(&id).ok_or_else(|| err(format!("memory operation %{id} has no guest pc")))?;
        let e = pcs.get(pc).ok_or_else(|| err(format!("no plan entry for the guest instruction at pc {pc:#x}")))?;
        refs.entries.get(*e).ok_or_else(|| err("entry index past the plan".into()))
    };
    for block in &mut ir.blocks {
        for inst in &mut block.insts {
            let id = inst.id.0;
            match &mut inst.op {
                IrOp::BufferLoad { buffer, .. }
                | IrOp::BufferStore { buffer, .. }
                | IrOp::BufferAtomic { buffer, .. }
                | IrOp::BufferAtomic64 { buffer, .. }
                | IrOp::BufferLoadFormat { buffer, .. }
                | IrOp::BufferStoreFormat { buffer, .. }
                | IrOp::BufferStoreSubword { buffer, .. }
                | IrOp::BufferStride { buffer } => {
                    let e = entry_of(id)?;
                    let r = e.resource as usize;
                    if !matches!(e.kind, kind::SCALAR_BUFFER | kind::BUFFER | kind::INDIRECT_BUFFER) || r >= refs.buffers.len() {
                        return Err(err(format!("buffer operation %{id}: entry kind {} resource {} (plan has {} buffers)", e.kind, e.resource, refs.buffers.len())));
                    }
                    if bsrc[r].is_none() {
                        bsrc[r] = old.get(buffer.0 as usize).map(|b| (b.source.clone(), b.identity.clone()));
                    }
                    let so = old.get(buffer.0 as usize).is_some_and(|b| b.scalar_only);
                    scalar_only[r] = Some(scalar_only[r].unwrap_or(true) && so);
                    *buffer = BufferId(e.resource);
                }
                IrOp::ImageLoad { image, .. }
                | IrOp::ImageStore { image, .. }
                | IrOp::ImageAtomic { image, .. }
                | IrOp::ImageQuerySize { image, .. } => {
                    let e = entry_of(id)?;
                    let r = e.resource as usize;
                    if e.kind != kind::IMAGE || r >= refs.images.len() {
                        return Err(err(format!("image operation %{id}: entry kind {} resource {} (plan has {} images)", e.kind, e.resource, refs.images.len())));
                    }
                    if isrc[r].is_none() {
                        isrc[r] = old_images.get(image.0 as usize).map(|b| (b.source.clone(), b.identity.clone()));
                    }
                    *image = ImageId(e.resource);
                }
                IrOp::ImageSample { image, sampler, .. }
                | IrOp::ImageGather4 { image, sampler, .. }
                | IrOp::ImageQueryLod { image, sampler, .. } => {
                    let e = entry_of(id)?;
                    let (r, s) = (e.resource as usize, e.sampler as usize);
                    if e.kind != kind::IMAGE || r >= refs.images.len() || s >= refs.samplers.len() {
                        return Err(err(format!(
                            "sampled image operation %{id}: entry kind {} image {} sampler {} (plan has {} images, {} samplers)",
                            e.kind,
                            e.resource,
                            e.sampler,
                            refs.images.len(),
                            refs.samplers.len()
                        )));
                    }
                    if isrc[r].is_none() {
                        isrc[r] = old_images.get(image.0 as usize).map(|b| (b.source.clone(), b.identity.clone()));
                    }
                    if ssrc[s].is_none() {
                        ssrc[s] = old_samplers.get(sampler.0 as usize).map(|b| (b.source.clone(), b.identity.clone()));
                    }
                    *image = ImageId(e.resource);
                    *sampler = SamplerId(e.sampler);
                }
                _ => {}
            }
        }
    }
    let src = |o: &Option<(ResourceSource, Vec<u32>)>| o.clone().unwrap_or((ResourceSource::Fixed(u32::MAX), Vec::new()));
    ir.resources.buffers = refs
        .buffers
        .iter()
        .enumerate()
        .map(|(n, b)| {
            let (source, identity) = src(&bsrc[n]);
            BufferResource {
                identity,
                id: BufferId(n as u32),
                source,
                access: AccessFlags { read: b.read, written: b.written, atomic: b.atomic },
                scalar_only: scalar_only[n].unwrap_or(b.scalar),
                formatted: b.formatted,
                stride_bytes: 0,
            }
        })
        .collect();
    ir.resources.images = refs
        .images
        .iter()
        .enumerate()
        .map(|(n, i)| {
            let (source, identity) = src(&isrc[n]);
            let dim = dimension(i.dimension);
            let dim_offset = match dim {
                ImageDimension::Dim1D => 0,
                ImageDimension::Dim1DArray => 1,
                ImageDimension::Dim2D | ImageDimension::Unknown => 2,
                ImageDimension::Dim2DArray => 3,
                ImageDimension::Dim2DMsaa => 4,
                ImageDimension::Dim2DMsaaArray => 5,
                ImageDimension::Dim3D => 6,
            };
            // same numbering as ResourceTable::get_or_insert_image
            let binding_kind = if i.storage {
                29 + dim_offset
            } else if i.depth_compare {
                22 + dim_offset
            } else {
                1 + dim_offset
            };
            ImageResource {
                identity,
                id: ImageId(n as u32),
                source,
                access: AccessFlags { read: i.read, written: i.written, atomic: i.atomic },
                dimension: dim,
                is_depth_compare: i.depth_compare,
                is_cube: i.cube,
                binding_kind,
                storage: i.storage,
                mip_dynamic: i.mip_dynamic,
                r128: i.r128,
                indirect: None,
            }
        })
        .collect();
    ir.resources.samplers = refs
        .samplers
        .iter()
        .enumerate()
        .map(|(n, s)| {
            let (source, identity) = src(&ssrc[n]);
            SamplerResource {
                identity,
                id: SamplerId(n as u32),
                source,
                is_depth_compare: s.depth_compare,
                indirect: None,
                finite_leaves: Vec::new(),
                literal: None,
            }
        })
        .collect();
    ir.resources.sampled_pairs = refs.sampled_pairs.iter().map(|&(i, s)| (ImageId(i), SamplerId(s))).collect();
    ir.mem_pc = mem_pc;
    Ok(())
}

/// Gives every scalar read the reference's flattened-SRT slot (SHC6, plan source): a read the
/// reference planned (`planning_only`, PlanScalarReads ResourceTracking.cpp:1520-1698) becomes
/// `SrtRead` with the reference's slot, a read it did not plan stays a memory read. Ours and the
/// reference's planning must agree on WHICH reads are planned for every live read; a read we
/// planned that the reference did not, or a planned read whose slot cannot be told, is an error.
/// A read equivalent to a kept one (not listed in `srt_reads`) takes the slot of a kept read our
/// planner gave the same slot. `srt_slots` keeps our expression where ours had the read, else a
/// placeholder (the reference's walk fills the binding; our walk plan does not apply then).
pub fn apply_srt(ir: &mut IrProgram, refs: &ReferenceResources, pcs: &BTreeMap<u32, usize>) -> Result<(), SafeReason> {
    use crate::ir::{SrtExpr, SrtSlot};
    use crate::types::Uniformity;
    let err = |s: String| SafeReason::ResourceDiscovery(format!("reference plan (flattened SRT): {s}"));
    let kept: BTreeMap<u32, u32> = refs.srt_reads.iter().copied().collect();
    // (value id, entry index, our slot if we planned it)
    let mut reads: Vec<(u32, usize, Option<u32>)> = Vec::new();
    for b in &ir.blocks {
        for i in &b.insts {
            let id = i.id.0;
            let comp = if let Some(&(c, ..)) = ir.scalar_reads.get(&id) {
                c
            } else if let Some(&(c, ..)) = ir.scalar_buffer_reads.get(&id) {
                c
            } else {
                continue;
            };
            let ours = match i.op {
                IrOp::SrtRead { slot } => Some(slot),
                IrOp::DeviceAddrLoad { .. } | IrOp::BufferLoad { .. } => None,
                _ => continue,
            };
            let Some(pc) = ir.mem_pc.get(&id) else { return Err(err(format!("scalar read %{id} has no guest pc"))) };
            let Some(&e0) = pcs.get(pc) else { return Err(err(format!("no plan entry at pc {pc:#x}"))) };
            let e = e0 + comp as usize;
            if refs.entries.get(e).is_none_or(|x| x.component_index != comp) {
                return Err(err(format!("component {comp} at pc {pc:#x} has no entry")));
            }
            reads.push((id, e, ours));
        }
    }
    // our slot -> reference slots of the kept reads we gave it
    let mut slot_map: BTreeMap<u32, std::collections::BTreeSet<u32>> = BTreeMap::new();
    for &(_, e, ours) in &reads {
        if let (Some(o), Some(&r)) = (ours, kept.get(&(e as u32))) {
            slot_map.entry(o).or_default().insert(r);
        }
    }
    // reference slot of a kept read -> our slots of its reads (planned by us)
    let mut other_slot: BTreeMap<u32, std::collections::BTreeSet<u32>> = BTreeMap::new();
    for &(_, e, ours) in &reads {
        if let (Some(o), Some(&r)) = (ours, kept.get(&(e as u32))) {
            other_slot.entry(r).or_default().insert(o);
        }
    }
    let mut new_slot: BTreeMap<u32, u32> = BTreeMap::new();
    for &(id, e, ours) in &reads {
        let planned = refs.entries[e].planning_only;
        match (planned, ours) {
            (false, Some(_)) => return Err(err(format!("read %{id} is planned here but not by the reference"))),
            (false, None) => {}
            (true, _) => {
                // a kept read, else the kept read it shares with: equal memory info is required
                // (ResourceTracking.cpp:1645-1647); when several are equal, the one our planner
                // gave the same slot
                let r = kept.get(&(e as u32)).copied().or_else(|| {
                    let same: Vec<u32> = refs
                        .srt_reads
                        .iter()
                        .filter(|&&(k, _)| refs.entries.get(k as usize) == Some(&refs.entries[e]))
                        .map(|&(_, r)| r)
                        .collect();
                    // the kept reads our planner gave the same slot read the same address: the
                    // reference kept several of them (its equivalence is narrower than ours), so
                    // their slots hold the same word and any of them is the shared one
                    let by_ours = || ours.and_then(|o| slot_map.get(&o)).and_then(|set| set.iter().copied().find(|r| same.contains(r)));
                    // a kept read our planner gave ANOTHER slot reads another address (equal
                    // expressions share a slot): of the rest, a single one is the shared read
                    let elim = || {
                        let o = ours?;
                        let rest: Vec<u32> = same.iter().copied().filter(|r| !other_slot.get(r).is_some_and(|set| !set.contains(&o))).collect();
                        if let [r] = rest.as_slice() { Some(*r) } else { None }
                    };
                    match same.as_slice() {
                        [r] => Some(*r),
                        _ => by_ours().or_else(elim),
                    }
                });
                let r = r.ok_or_else(|| err(format!("read %{id}: the reference shares a slot this compiler cannot tell")))?;
                new_slot.insert(id, r);
            }
        }
    }
    let mut slots = vec![
        SrtSlot { lo: SrtExpr::Const(0), hi: SrtExpr::Const(0), byte_offset: 0, buffer: None };
        refs.srt_words.max(refs.srt_reads.iter().map(|&(_, s)| s + 1).max().unwrap_or(0)) as usize
    ];
    for (&o, set) in &slot_map {
        for &r in set {
            if let (Some(src), Some(dst)) = (ir.srt_slots.get(o as usize), slots.get_mut(r as usize)) {
                *dst = src.clone();
            }
        }
    }
    for b in &mut ir.blocks {
        for i in &mut b.insts {
            if let Some(&r) = new_slot.get(&i.id.0) {
                i.op = IrOp::SrtRead { slot: r };
                i.uniformity = Uniformity::Uniform;
            }
        }
    }
    ir.srt_slots = slots;
    Ok(())
}
