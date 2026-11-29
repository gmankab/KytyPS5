//! Resolving one stage of one op: the walk over guest memory, and its output in the oracle's
//! byte layouts so it can be compared section by section.

use crate::heap::HeapRows;
use psvi_guestmap::GuestMap;
use psvi_shader::{
    Descriptor, GuestReader, Plan, ProgramKey, Specialization, WalkInput, WalkOutput, WalkScratch,
};
use serde::{Deserialize, Serialize};

/// Reads for the materializer's tables go through the guest map (populating pages).
pub struct MapReader<'a, 'c>(pub &'a GuestMap<'c>);

impl GuestReader for MapReader<'_, '_> {
    fn read(&self, address: u64, out: &mut [u32]) -> bool {
        self.0.read_dwords(address, out)
    }
}

impl crate::heap::TableReader for MapReader<'_, '_> {
    fn read_dwords(&self, address: u64, out: &mut [u32]) -> bool {
        self.0.read_dwords(address, out)
    }
    fn mapped(&self, address: u64, bytes: u64) -> bool {
        bytes == 0 || (self.0.contains(address) && self.0.contains(address + bytes - 1))
    }
}

impl crate::derive::GuestBytes for MapReader<'_, '_> {
    fn read(&self, address: u64, out: &mut [u8]) -> bool {
        self.0.read(address, out)
    }
}

/// [`MapReader`] with whole-page access ([`psvi_guestmap::Pages`]): the walkers read populated
/// pages in place. [`GuestMap::write`] blocks while it lives (memory must not change during a
/// batch anyway): create it per batch, never across the map's writes on the same thread.
pub struct PagedReader<'a, 'c> {
    pub map: &'a GuestMap<'c>,
    pages: psvi_guestmap::Pages<'a, 'c>,
}

impl<'a, 'c> PagedReader<'a, 'c> {
    pub fn new(map: &'a GuestMap<'c>) -> Self {
        Self {
            map,
            pages: map.pages(),
        }
    }
}

impl GuestReader for PagedReader<'_, '_> {
    fn read(&self, address: u64, out: &mut [u32]) -> bool {
        self.map.read_dwords(address, out)
    }
}

impl crate::heap::TableReader for PagedReader<'_, '_> {
    fn read_dwords(&self, address: u64, out: &mut [u32]) -> bool {
        self.map.read_dwords(address, out)
    }
    fn mapped(&self, address: u64, bytes: u64) -> bool {
        MapReader(self.map).mapped(address, bytes)
    }
}

impl crate::derive::GuestBytes for PagedReader<'_, '_> {
    fn read(&self, address: u64, out: &mut [u8]) -> bool {
        self.map.read(address, out)
    }
    fn page(&self, page: u64) -> Option<&[u32; 1024]> {
        self.pages.page(page)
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
    /// Addresses of the walker's loads (verification detail only; empty otherwise).
    pub load_addrs: Vec<u64>,
    /// Guest byte range of every bound buffer (V# base, size) with what the shader does to it.
    pub buffer_ranges: Vec<BufferRange>,
    pub buffers: Vec<[u32; 4]>,
    /// T# and its dword count.
    pub images: Vec<([u32; 8], u32)>,
    pub image_access: Vec<psvi_shader::Access>,
    pub samplers: Vec<[u32; 4]>,
    pub flat_srt: Vec<u32>,
}

/// One bound buffer's guest range and access.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BufferRange {
    pub address: u64,
    pub bytes: u64,
    pub access: psvi_shader::Access,
}

/// `ShaderBufferResource::Base48 / GetSize` of a V#.
pub fn vsharp_range(d: &[u32; 8]) -> (u64, u64) {
    let base = (u64::from(d[0]) | (u64::from(d[1]) << 32)) & 0xffff_ffff_ffff;
    let stride = u64::from((d[1] >> 16) & 0x3fff);
    let records = u64::from(d[2]);
    (
        base,
        if stride == 0 {
            records
        } else {
            stride * records
        },
    )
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
    reader: Option<&dyn GuestReader>,
    flags: u32,
    heap: Option<&dyn psvi_shader::ImageHeapSource>,
    rows: Option<&HeapRows>,
    req: &StageRequest<'_>,
    record_loads: Option<&mut Vec<u64>>,
    oracle_bytes: bool,
) -> psvi_shader::Result<ResolvedStage> {
    let input = WalkInput {
        flags,
        user_data: req.user_data,
        shader_base: req.shader_base,
        memory: reader,
        workgroup_counts: req.workgroup_counts,
        indirect_args_address: req.indirect_args_address,
        image_heap: heap,
        heap_rows: rows.map(|h| h as &dyn psvi_shader::HeapRowSource),
    };
    let out = scratch.walk(plan, &input)?;
    if let Some(rec) = record_loads {
        rec.extend(out.walker_loads().chunks_exact(2).map(|c| c[0]));
    }
    let mut r = stage_from_output(&out, plan, oracle_bytes);
    r.module_id = push_start.and_then(|p| key.module_id(p, &r.specialization).ok());
    Ok(r)
}

/// The resolved stage of a walk's output (`oracle_bytes`: also the oracle-format sections).
pub fn stage_from_output(out: &WalkOutput<'_>, plan: &Plan, oracle_bytes: bool) -> ResolvedStage {
    let (b, i, s, f) = (
        out.buffers(),
        out.images(),
        out.samplers(),
        out.flattened_srt(),
    );
    let (mut core, mut it, mut misc) = (Vec::new(), Vec::new(), Vec::new());
    if oracle_bytes {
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
        u(&mut it, tables.len() as u32);
        for t in &tables {
            for v in [
                t.root_resource,
                t.header_word,
                t.entries.len() as u32,
                t.class_index.len() as u32,
            ] {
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
        for v in [
            out.branch_union(),
            uf.kind,
            uf.resource,
            uf.group_stride[0],
            uf.group_stride[1],
            uf.group_stride[2],
            uf.words,
            uf.value,
            uf.bounded_elements,
        ] {
            u(&mut misc, v);
        }
    }
    let spec = out.specialization().to_vec();
    let loads = out.walker_loads();
    let decoded = Specialization::decode(&spec).ok();
    let specialization_oracle = if oracle_bytes {
        decoded
            .as_ref()
            .map(|s| s.to_oracle_bytes())
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let access = plan.buffer_access();
    let iacc = plan.image_access();
    let image_access = (0..i.len())
        .map(|k| {
            let root = if k < iacc.len() {
                k
            } else {
                decoded
                    .as_ref()
                    .and_then(|s| s.images.get(k))
                    .map_or(usize::MAX, |s| s.indirect_root as usize)
            };
            iacc.get(root).copied().unwrap_or(psvi_shader::Access {
                read: true,
                written: false,
                atomic: false,
            })
        })
        .collect();
    let buffer_ranges = b
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let root = if i < access.len() {
                i
            } else {
                decoded
                    .as_ref()
                    .and_then(|s| s.buffers.get(i))
                    .map_or(usize::MAX, |s| s.indirect_root as usize)
            };
            let (address, bytes) = vsharp_range(&d.dwords);
            BufferRange {
                address,
                bytes,
                access: access.get(root).copied().unwrap_or_default(),
            }
        })
        .collect();
    ResolvedStage {
        specialization: spec,
        specialization_oracle,
        core,
        indirect_tables: it,
        misc,
        module_id: None,
        walker_loads: (loads.len() / 2) as u32,
        load_addrs: if oracle_bytes {
            loads.chunks_exact(2).map(|c| c[0]).collect()
        } else {
            Vec::new()
        },
        buffer_ranges,
        buffers: b
            .iter()
            .map(|d| [d.dwords[0], d.dwords[1], d.dwords[2], d.dwords[3]])
            .collect(),
        images: i.iter().map(|d| (d.dwords, d.dword_count)).collect(),
        image_access,
        samplers: s
            .iter()
            .map(|d| [d.dwords[0], d.dwords[1], d.dwords[2], d.dwords[3]])
            .collect(),
        flat_srt: f.to_vec(),
    }
}
