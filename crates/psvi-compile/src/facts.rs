//! Translator module info -> [`psvi_pipeline::layout::ModuleFacts`].

use psvi_pipeline::layout::{BINDING_KIND_COUNT, ModuleFacts, Stage};
use psvi_shader::ModuleInfo;

/// Converts the C ABI's module info. `None` when the stage value is unknown.
#[must_use]
pub fn module_facts(i: &ModuleInfo) -> Option<ModuleFacts> {
    Some(ModuleFacts {
        module_id: i.module_id,
        shader_hash: i.shader_hash,
        stage: Stage::from_raw(i.stage)?,
        wave_size: i.wave_size,
        descriptor_counts: i.descriptor_counts[..BINDING_KIND_COUNT].to_vec(),
        descriptor_mask: i.descriptor_mask,
        info_flags: i.info_flags,
        mesh_task: i.mesh_task != 0,
        vertex_fetch_components: i.vertex_fetch_components.to_vec(),
        param_export_mask: i.param_export_mask,
        rect_parameter_count: i.rect_parameter_count,
        push_data_start_dword: i.push_data_start_dword,
        shader_data_dwords: i.shader_data_dwords,
    })
}

// ---------------------------------------------------------------- binding facts

use psvi_pipeline::bind_facts::{BindFacts, BufferFact, ImageFact, RectParam, SamplerFact};

/// The walk-ordered resources and user-data registers of one module, as binding facts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModuleResources {
    pub buffers: Vec<BufferFact>,
    pub images: Vec<ImageFact>,
    pub samplers: Vec<SamplerFact>,
    pub user_data_registers: Vec<u32>,
    pub rect: Vec<RectParam>,
    /// `psvi_pipeline::fuel::invocation_bound` of the module's SPIR-V (`None`: not read).
    pub loop_bound: Option<u64>,
    /// `psvi_pipeline::fuel::local_size`.
    pub local_size: u32,
}

/// Reads a module's resources (the translator's module views).
#[must_use]
pub fn module_resources(m: &psvi_shader::Module) -> ModuleResources {
    ModuleResources {
        buffers: m
            .buffers()
            .iter()
            .map(|b| BufferFact {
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
            .map(|x| ImageFact {
                descriptor_index: x.descriptor_index,
                binding_kind: x.binding_kind,
                resource_class: x.resource_class,
                numeric_class: x.numeric_class,
                dimension: x.dimension,
                mip_mode: x.mip_mode,
                mip_count: x.mip_count,
                flags: x.flags,
            })
            .collect(),
        samplers: m
            .samplers()
            .iter()
            .map(|s| SamplerFact {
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
        loop_bound: Some(psvi_pipeline::fuel::invocation_bound(m.spirv())),
        local_size: psvi_pipeline::fuel::local_size(m.spirv()),
    }
}

/// Binding facts of module `id` from its info and resources. The ONE conversion every host
/// uses (the live entry, the offline replay, the first-pixel harness): a field filled in one
/// copy and not in another made every thread-dimension dispatch of the live entry write
/// nothing (`dispatch_thread_dword`).
#[must_use]
pub fn bind_facts_from(id: u64, i: &ModuleInfo, r: ModuleResources) -> BindFacts {
    BindFacts {
        module_id: id,
        shader_hash: i.shader_hash,
        stage: i.stage,
        user_data_base: i.user_data_base,
        info_flags: i.info_flags,
        has_address_writes: i.has_address_writes != 0,
        mesh_task: i.mesh_task != 0,
        vertex_offset_sgpr: i.vertex_offset_sgpr,
        instance_offset_sgpr: i.instance_offset_sgpr,
        descriptor_counts: i.descriptor_counts.to_vec(),
        descriptor_mask: i.descriptor_mask,
        push_data_start_dword: i.push_data_start_dword,
        memory_offset_dword: i.memory_offset_dword,
        shader_data_dwords: i.shader_data_dwords,
        // The dispatch thread extent (USE_THREAD_DIMENSIONS dispatches); `u32::MAX` (no
        // extent) is kept as is and filtered by the binder.
        dispatch_thread_dword: Some(i.dispatch_thread_dword),
        buffers: r.buffers,
        images: r.images,
        samplers: r.samplers,
        user_data_registers: r.user_data_registers,
        rect: r.rect,
        loop_bound: r.loop_bound,
        local_size: r.local_size,
    }
}

/// Binding facts of a loaded module. `None` when its info is unreadable.
#[must_use]
pub fn bind_facts(id: u64, m: &psvi_shader::Module) -> Option<BindFacts> {
    let i = m.info().ok()?;
    Some(bind_facts_from(id, &i, module_resources(m)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info() -> ModuleInfo {
        ModuleInfo {
            struct_size: 0,
            stage: 6,
            shader_hash: 0x1234,
            module_id: 9,
            wave_size: 64,
            user_data_base: 16,
            param_export_mask: 0,
            has_address_writes: 1,
            mesh_task: 0,
            reserved0: [0; 2],
            info_flags: 1 << 7,
            vertex_offset_sgpr: -1,
            instance_offset_sgpr: -1,
            vertex_fetch_components: [0; 32],
            descriptor_counts: [0; 58],
            descriptor_mask: 3,
            push_data_start_dword: 4,
            dispatch_thread_dword: 20,
            ray_query_dword: u32::MAX,
            memory_offset_dword: 23,
            memory_size_dword: 2,
            buffer_stride_dword: 0,
            shader_data_dwords: 40,
            buffer_count: 0,
            image_count: 0,
            sampler_count: 0,
            sampled_pair_count: 0,
            address_base_count: 0,
            user_address_base_count: 0,
            ray_query_tlas_count: 0,
            user_data_register_count: 0,
            input_count: 0,
            output_count: 0,
            rect_parameter_count: 0,
            reserved1: 0,
        }
    }

    #[test]
    fn every_shader_data_field_reaches_bind_facts() {
        let r = ModuleResources {
            buffers: vec![BufferFact { descriptor_index: 2, flags: 3, ..Default::default() }],
            user_data_registers: vec![1, 2],
            rect: vec![(0, 1, true)],
            ..Default::default()
        };
        let f = bind_facts_from(77, &info(), r.clone());
        assert_eq!(f.module_id, 77);
        assert_eq!(f.dispatch_thread_dword, Some(20));
        assert_eq!(f.memory_offset_dword, 23);
        assert_eq!(f.push_data_start_dword, 4);
        assert_eq!(f.shader_data_dwords, 40);
        assert_eq!(f.user_data_base, 16);
        assert!(f.has_address_writes && f.uses_image_heap());
        assert_eq!(f.descriptor_counts.len(), info().descriptor_counts.len());
        assert_eq!((f.buffers, f.user_data_registers, f.rect), (r.buffers, r.user_data_registers, r.rect));
    }
}
