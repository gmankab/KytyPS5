//! Resolving one stage of one op: the walk over guest memory, and its output in the oracle's
//! byte layouts so it can be compared section by section.

use crate::heap::{HeapRows, ImageHeap};
use psvi_guestmap::GuestMap;
use psvi_shader::{Descriptor, GuestReader, Plan, ProgramKey, Specialization, WalkInput, WalkScratch};
use serde::{Deserialize, Serialize};

/// Reads for the materializer's tables go through the guest map (populating pages).
pub struct MapReader<'a, 'c>(pub &'a GuestMap<'c>);

impl GuestReader for MapReader<'_, '_> {
    fn read(&self, address: u64, out: &mut [u32]) -> bool {
        self.0.read_dwords(address, out)
    }
}

/// Inputs of one stage walk.
#[derive(Clone, Copy, Debug)]
pub struct StageRequest<'a> {
    pub user_data: &'a [u32],
    pub shader_base: u64,
    /// Compute only: workgroup counts (indirect dispatch: zeros).
    pub workgroup_counts: Option<[u32; 3]>,
    pub indirect_args_address: u64,
}

/// One resolved stage (plain data; byte fields use the oracle's layouts).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedStage {
    /// Serialized ResourceSpecialization (the translator's bytes: module selection).
    pub specialization: Vec<u8>,
    /// Oracle SPECIALIZATION section bytes.
    pub specialization_oracle: Vec<u8>,
    /// Oracle CORE section bytes (V#/T#/S#, flattened SRT).
    pub core: Vec<u8>,
    /// Oracle INDIRECT_TABLES section bytes.
    pub indirect_tables: Vec<u8>,
    /// Oracle MISC section bytes.
    pub misc: Vec<u8>,
    pub module_id: Option<u64>,
    pub walker_loads: u32,
}

fn push_desc(o: &mut Vec<u8>, d: &Descriptor) {
    o.extend_from_slice(&d.dword_count.to_le_bytes());
    for w in d.dwords {
        o.extend_from_slice(&w.to_le_bytes());
    }
}

fn u(o: &mut Vec<u8>, v: u32) {
    o.extend_from_slice(&v.to_le_bytes());
}

/// Walks `plan` for one stage. `record_loads` collects the walker's load addresses (census).
#[allow(clippy::too_many_arguments)]
pub fn resolve_stage(
    scratch: &mut WalkScratch,
    plan: &Plan,
    key: &ProgramKey,
    push_start: Option<u32>,
    map: &GuestMap<'_>,
    heap: Option<&ImageHeap<'_, '_>>,
    rows: Option<&HeapRows>,
    req: &StageRequest<'_>,
    record_loads: Option<&mut Vec<u64>>,
) -> psvi_shader::Result<ResolvedStage> {
    let reader = MapReader(map);
    let input = WalkInput {
        flags: 0,
        user_data: req.user_data,
        shader_base: req.shader_base,
        memory: Some(&reader),
        workgroup_counts: req.workgroup_counts,
        indirect_args_address: req.indirect_args_address,
        image_heap: heap.map(|h| h as &dyn psvi_shader::ImageHeapSource),
        heap_rows: rows.map(|h| h as &dyn psvi_shader::HeapRowSource),
    };
    let out = scratch.walk(plan, &input)?;
    let mut core = Vec::new();
    let (b, i, s, f) = (out.buffers(), out.images(), out.samplers(), out.flattened_srt());
    for n in [b.len(), i.len(), s.len(), f.len()] {
        u(&mut core, n as u32);
    }
    for d in b.iter().chain(i).chain(s) {
        push_desc(&mut core, d);
    }
    for w in f {
        u(&mut core, *w);
    }
    let tables = out.indirect_tables();
    let mut it = Vec::new();
    u(&mut it, tables.len() as u32);
    for t in &tables {
        for v in [t.root_resource, t.header_word, t.entries.len() as u32, t.class_index.len() as u32] {
            u(&mut it, v);
        }
        for e in t.entries {
            push_desc(&mut it, e);
        }
        for c in t.class_index {
            u(&mut it, *c);
        }
    }
    let uf = out.uniform_fill();
    let mut misc = Vec::new();
    for v in [out.branch_union(), uf.kind, uf.resource, uf.group_stride[0], uf.group_stride[1], uf.group_stride[2], uf.words, uf.value, uf.bounded_elements] {
        u(&mut misc, v);
    }
    let spec = out.specialization().to_vec();
    let loads = out.walker_loads();
    if let Some(rec) = record_loads {
        rec.extend(loads.chunks_exact(2).map(|c| c[0]));
    }
    let specialization_oracle = Specialization::decode(&spec).map(|s| s.to_oracle_bytes()).unwrap_or_default();
    let module_id = push_start.and_then(|p| key.module_id(p, &spec).ok());
    Ok(ResolvedStage {
        specialization: spec,
        specialization_oracle,
        core,
        indirect_tables: it,
        misc,
        module_id,
        walker_loads: (loads.len() / 2) as u32,
    })
}
