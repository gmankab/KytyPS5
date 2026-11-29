//! Heap and descriptor-table selection facts for the emitter (SHC7; README "Image heap: IR
//! contract for the emitter").
//!
//! The reference decides per draw which images and samplers are selected through a resident
//! image heap or a descriptor table: ApplyResourceSpecialization copies `heap`, `indirect_root`,
//! `indirect_mapping_offset` and `indirect_search_iterations` from the specialization, appends
//! the candidates, and rebuilds every root's `indirect_resources` (ResourceMaterialization.cpp
//! :2361-2392). The emitter then lowers every operation on a root through the key the resource
//! tracker gave the operation's handle (ResourceTracking.cpp:620-688; EmitImageAccess,
//! spirvEmitterImage.cpp:671-760). [`fill_indirect`] copies the specialization's facts onto the
//! IR's roots; [`materialize_keys`] emits the key computation before every operation on a root.

use crate::ir::{IndirectCandidate, IndirectImage, IndirectSampler, IrInst, IrOp, IrProgram, KeySource};
use crate::types::{IrType, Uniformity, ValueId};

/// Facts of the descriptor table a root is selected from (the plan's `IndirectDescriptor` of
/// the root's descriptor source; ResourceTracking.cpp:628-662 uses them).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TableFacts {
    /// the table source is a 2-dword address (else a 4-dword V#)
    pub address_table: bool,
    pub table_offset: u32,
    pub table_stride: u32,
    /// the key is the table read's offset (reference `table_read` set, not `table_indexed`);
    /// other key forms (indexed tables, selector keys) are not derived here
    pub read_offset_key: bool,
}

/// Copies the specialization's indirect-selection facts onto the root images and samplers
/// (`indirect_root == own index`). Returns the number of roots.
pub fn fill_indirect(ir: &mut IrProgram) -> usize {
    let Some(spec) = ir.specialization.as_ref() else { return 0 };
    let mut roots = 0;
    for (n, img) in ir.resources.images.iter_mut().enumerate() {
        img.indirect = None;
        let Some(s) = spec.images.get(n) else { continue };
        if s.indirect_root != n as u32 {
            continue;
        }
        let indirect_resources = spec
            .images
            .iter()
            .enumerate()
            .filter(|(_, c)| c.indirect_root == n as u32)
            .map(|(k, c)| IndirectCandidate {
                resource: k as u32,
                numeric_class: c.numeric_class,
                dimension: c.dimension,
                cube: c.cube,
                depth_compare: img.is_depth_compare,
                storage: img.storage,
                mip_count: c.mip_count,
            })
            .collect();
        img.indirect = Some(IndirectImage {
            heap: s.heap,
            indirect_mapping_offset: s.indirect_mapping_offset,
            indirect_search_iterations: s.indirect_search_iterations,
            indirect_resources,
        });
        roots += 1;
    }
    for (n, smp) in ir.resources.samplers.iter_mut().enumerate() {
        smp.indirect = None;
        let Some(s) = spec.samplers.get(n) else { continue };
        if s.indirect_root != n as u32 {
            continue;
        }
        let indirect_resources =
            spec.samplers.iter().enumerate().filter(|(_, c)| c.indirect_root == n as u32).map(|(k, _)| k as u32).collect();
        smp.indirect = Some(IndirectSampler {
            indirect_mapping_offset: s.indirect_mapping_offset,
            indirect_search_iterations: s.indirect_search_iterations,
            indirect_resources,
        });
        roots += 1;
    }
    roots
}

/// Which key form ResourceTracking.cpp:628-662 gives the operation, or `None` when it is not
/// derived here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KeyForm {
    /// sampler: `(offset >> ctz(stride)) << 2`
    Sampler { stride: u32 },
    /// address table: `table_offset <= d ? d - table_offset : MAX`, `d = offset & ~3`
    Address { table_offset: u32 },
    /// V# table: `d <= d + imm' ? d + imm' : MAX`, `imm' = immediate & ~3`
    Buffer { immediate: u32 },
}

fn key_form(src: KeySource, facts: Option<TableFacts>, sampler: bool) -> Option<KeyForm> {
    if sampler {
        let f = facts.filter(|f| f.read_offset_key && f.table_stride != 0)?;
        return Some(KeyForm::Sampler { stride: f.table_stride });
    }
    if facts.is_some_and(|f| !f.read_offset_key || f.address_table == src.buffer_table) {
        return None;
    }
    if src.buffer_table {
        Some(KeyForm::Buffer { immediate: src.immediate })
    } else {
        facts.map(|f| KeyForm::Address { table_offset: f.table_offset })
    }
}

/// Appends instructions to a block under construction.
struct Emit<'a> {
    out: &'a mut Vec<IrInst>,
    next: &'a mut u32,
    types: &'a mut Vec<(u32, IrType)>,
}

impl Emit<'_> {
    fn op(&mut self, op: IrOp, ty: IrType) -> ValueId {
        let id = ValueId(*self.next);
        *self.next += 1;
        self.types.push((id.0, ty));
        self.out.push(IrInst { id, ty, uniformity: Uniformity::Uniform, op });
        id
    }
    fn c(&mut self, v: u32) -> ValueId {
        self.op(IrOp::ConstU32(v), IrType::U32)
    }
    fn u(&mut self, op: IrOp) -> ValueId {
        self.op(op, IrType::U32)
    }
    fn key(&mut self, form: KeyForm, offset: ValueId) -> ValueId {
        match form {
            KeyForm::Sampler { stride } => {
                let step = self.c(stride.trailing_zeros());
                let row = self.u(IrOp::LShr(offset, step));
                let two = self.c(2);
                self.u(IrOp::Shl(row, two))
            }
            KeyForm::Address { table_offset } | KeyForm::Buffer { immediate: table_offset } => {
                let mask = self.c(!3);
                let d = self.u(IrOp::BitAnd(offset, mask));
                let (valid, value) = if let KeyForm::Address { .. } = form {
                    let t = self.c(table_offset);
                    (self.op(IrOp::CmpLeU(t, d), IrType::Bool), self.u(IrOp::ISub(d, t)))
                } else {
                    let imm = self.c(table_offset & !3);
                    let off = self.u(IrOp::IAdd(d, imm));
                    (self.op(IrOp::CmpLeU(d, off), IrType::Bool), off)
                };
                let max = self.c(u32::MAX);
                self.u(IrOp::Select { cond: valid, if_true: value, if_false: max })
            }
        }
    }
}

/// Emits the key computation before every operation on an indirect root image / sampler and
/// records it in [`IrProgram::image_keys`] / [`IrProgram::sampler_keys`]. `image_tables(r)` /
/// `sampler_tables(r)` give the table facts of root `r` when known (the reference plan); without
/// them only V#-table image keys are derived. Clears [`IrProgram::key_sources`]. Returns the
/// number of operations on a root without a derived key (the emitter cannot lower them).
pub fn materialize_keys(
    ir: &mut IrProgram,
    image_tables: &dyn Fn(u32) -> Option<TableFacts>,
    sampler_tables: &dyn Fn(u32) -> Option<TableFacts>,
) -> usize {
    let sources = std::mem::take(&mut ir.key_sources);
    ir.image_keys.clear();
    ir.sampler_keys.clear();
    let mut missing = 0;
    let mut next = ir.next_value_id;
    let mut types: Vec<(u32, IrType)> = Vec::new();
    for bi in 0..ir.blocks.len() {
        let old = std::mem::take(&mut ir.blocks[bi].insts);
        let mut out: Vec<IrInst> = Vec::with_capacity(old.len());
        for inst in old {
            let (image, sampler) = match &inst.op {
                IrOp::ImageSample { image, sampler, .. } | IrOp::ImageGather4 { image, sampler, .. } | IrOp::ImageQueryLod { image, sampler, .. } => {
                    (Some(image.0), Some(sampler.0))
                }
                IrOp::ImageLoad { image, .. } | IrOp::ImageStore { image, .. } | IrOp::ImageAtomic { image, .. } | IrOp::ImageQuerySize { image, .. } => {
                    (Some(image.0), None)
                }
                _ => (None, None),
            };
            let (isrc, ssrc) = sources.get(&inst.id.0).copied().unwrap_or((None, None));
            let image_root = image.filter(|&r| ir.resources.images.get(r as usize).is_some_and(|i| i.indirect.is_some()));
            let sampler_root = sampler.filter(|&r| ir.resources.samplers.get(r as usize).is_some_and(|s| s.indirect.is_some()));
            for (root, src, is_sampler) in [(image_root, isrc, false), (sampler_root, ssrc, true)] {
                let Some(r) = root else { continue };
                let facts = if is_sampler { sampler_tables(r) } else { image_tables(r) };
                let Some((src, form)) = src.and_then(|s| key_form(s, facts, is_sampler).map(|f| (s, f))) else {
                    missing += 1;
                    continue;
                };
                let key = Emit { out: &mut out, next: &mut next, types: &mut types }.key(form, src.dynamic);
                if is_sampler {
                    ir.sampler_keys.insert(inst.id.0, key);
                } else {
                    ir.image_keys.insert(inst.id.0, key);
                }
            }
            out.push(inst);
        }
        ir.blocks[bi].insts = out;
    }
    ir.next_value_id = next;
    for (id, ty) in types {
        if ir.value_types.len() <= id as usize {
            ir.value_types.resize(id as usize + 1, IrType::U32);
        }
        ir.value_types[id as usize] = ty;
    }
    missing
}
