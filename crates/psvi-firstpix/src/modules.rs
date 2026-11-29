//! Compiled-module facts descriptor binding needs, loaded from the shader store by module id
//! (the one adapter to psvi-shader's module views).

use std::collections::HashMap;

use psvi_shader::{Module, ModuleInfo, Store};

use crate::Error;

/// One buffer resource (walk-resource order).
#[derive(Clone, Copy, Debug)]
pub struct Buf {
    pub descriptor_index: u32,
    pub flags: u32,
    pub max_byte_extent: u32,
    pub packed_stride: u32,
    pub indirect_root: u32,
}

/// One image resource (walk-resource order).
#[derive(Clone, Copy, Debug)]
pub struct Img {
    pub descriptor_index: u32,
    pub binding_kind: u32,
    pub resource_class: u32,
    pub numeric_class: u32,
    pub dimension: u32,
    pub mip_mode: u32,
    pub mip_count: u32,
    pub flags: u32,
}

/// One sampler resource.
#[derive(Clone, Copy, Debug)]
pub struct Smp {
    pub snapshot_index: u32,
    pub flags: u32,
}

/// What binding needs of one module.
#[derive(Clone, Debug)]
pub struct ModFacts {
    pub id: u64,
    pub info: ModuleInfo,
    pub buffers: Vec<Buf>,
    pub images: Vec<Img>,
    pub samplers: Vec<Smp>,
    pub user_data_registers: Vec<u32>,
    /// (input location, output location, flat) for rect lists.
    pub rect: Vec<(u32, u32, bool)>,
}

pub(crate) fn facts(id: u64, m: &Module) -> Result<ModFacts, Error> {
    let info = m
        .info()
        .map_err(|e| Error::Stage(format!("module {id:016x} info: {e}")))?;
    Ok(ModFacts {
        id,
        info,
        buffers: m
            .buffers()
            .iter()
            .map(|b| Buf {
                descriptor_index: b.descriptor_index,
                flags: b.flags,
                max_byte_extent: b.max_byte_extent,
                packed_stride: b.packed_stride,
                indirect_root: b.indirect_root,
            })
            .collect(),
        images: m
            .images()
            .iter()
            .map(|i| Img {
                descriptor_index: i.descriptor_index,
                binding_kind: i.binding_kind,
                resource_class: i.resource_class,
                numeric_class: i.numeric_class,
                dimension: i.dimension,
                mip_mode: i.mip_mode,
                mip_count: i.mip_count,
                flags: i.flags,
            })
            .collect(),
        samplers: m
            .samplers()
            .iter()
            .map(|s| Smp {
                snapshot_index: s.snapshot_index,
                flags: s.flags,
            })
            .collect(),
        user_data_registers: m.user_data_registers().to_vec(),
        rect: m
            .rect_parameters()
            .iter()
            .map(|r| (r.input_location, r.output_location, r.flat != 0))
            .collect(),
    })
}

/// Module facts by id, loaded once.
#[derive(Default)]
pub struct Modules {
    by_id: HashMap<u64, ModFacts>,
}

impl Modules {
    /// Registers a module emitted live (call programs): later `get`s find it without the store.
    pub fn insert_live(&mut self, facts: ModFacts) {
        self.by_id.entry(facts.id).or_insert(facts);
    }

    pub fn get(&mut self, store: &Store, id: u64) -> Result<&ModFacts, Error> {
        if let std::collections::hash_map::Entry::Vacant(slot) = self.by_id.entry(id) {
            let idx = store
                .find_module(id)
                .map_err(|e| Error::Stage(format!("module {id:016x} not in the store: {e}")))?;
            let m = store
                .load_module(idx)
                .map_err(|e| Error::Stage(format!("module {id:016x} load: {e}")))?;
            // Diagnostic: SPIR-V of every module used, for spirv-dis.
            if let Some(dir) = std::env::var_os("PSVI_FP_DUMP_SPIRV") {
                let bytes: Vec<u8> = m.spirv().iter().flat_map(|w| w.to_le_bytes()).collect();
                let _ = std::fs::write(
                    std::path::Path::new(&dir).join(format!("{id:016x}.spv")),
                    bytes,
                );
            }
            slot.insert(facts(id, &m)?);
        }
        Ok(&self.by_id[&id])
    }
}
