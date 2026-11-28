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
