//! The live path's host facts: what the reference reads from the device it renders with (and
//! the two environment switches it reads with them), so the program keys and draw paths PSVI
//! derives are the ones the reference's pipeline cache computes on the same device. The rules
//! are `psvi_resolve::derive::HostConfig::for_device`; this module only gathers the facts.

use psvi_resolve::derive::{HostDevice, HostMeshLimits};
use psvi_vk::DeviceContext;

/// `VK_DRIVER_ID_NVIDIA_PROPRIETARY`.
const DRIVER_ID_NVIDIA_PROPRIETARY: i32 = 4;

/// The facts of `ctx`'s device (vulkanWindow.cpp device setup; `GraphicContext`).
pub fn host_device(ctx: &psvi_vk::Context) -> HostDevice {
    let c = ctx.caps();
    let l = &c.limits;
    // compute_subgroup_size_control_enabled as the reference derives it (psvi-record).
    let info = psvi_record::device::device_info(ctx, 0);
    let rgba4 = ctx.format_support(ash::vk::Format::R4G4B4A4_UNORM_PACK16);
    HostDevice {
        vendor_id: c.vendor_id,
        subgroup_size: l.subgroup_size,
        min_subgroup_size: l.min_subgroup_size,
        max_subgroup_size: l.max_subgroup_size,
        compute_subgroup_size_control: info.compute_subgroup_size_control,
        compute_wave64_halves_forced: env_is("KYTY_COMPUTE_WAVE64_HALVES", |v| v.starts_with('1')),
        max_compute_shared_memory_size: l.max_compute_shared_memory_size,
        max_viewport_dimensions: l.max_viewport_dimensions,
        max_framebuffer_extent: l.max_framebuffer_extent,
        max_mesh_payload_and_shared_memory_size: l.mesh.max_mesh_payload_and_shared_memory_size,
        mesh: HostMeshLimits {
            max_mesh_work_group_invocations: l.mesh.max_mesh_work_group_invocations,
            max_mesh_work_group_size_x: l.mesh.max_mesh_work_group_size[0],
            max_mesh_output_vertices: l.mesh.max_mesh_output_vertices,
            max_mesh_output_primitives: l.mesh.max_mesh_output_primitives,
            max_mesh_shared_memory_size: l.mesh.max_mesh_shared_memory_size,
        },
        mesh_indirect_gpu: !env_is("KYTY_MESH_INDIRECT_GPU", |v| v.starts_with('0')),
        z16_stencil_format: psvi_backend::render::z16_stencil_format(ctx),
        r4g4b4a4_render_targets: rgba4.color_attachment() && rgba4.color_attachment_blend(),
    }
}

/// The translator's ballot-guard default (`SetBallotGuardsDefault`: on with NVIDIA's own
/// driver; KYTY_BALLOT_GUARDS still overrides it inside the translator).
///
/// A driver test on purpose: it mirrors the reference's own decision at the pinned kyty commit
/// (src/graphics/presentation/window/vulkanWindow.cpp, `SetBallotGuardsDefault(graphics.driver_id
/// == vk::DriverId::eNvidiaProprietary)`). The guards change the translated modules, so PSVI
/// must decide as the reference does or its live translations differ from the reference's on
/// the same device. Change it only together with the reference.
pub fn ballot_guards_default(ctx: &psvi_vk::Context) -> bool {
    ctx.caps().driver_id == DRIVER_ID_NVIDIA_PROPRIETARY
}

fn env_is(name: &str, f: impl Fn(&str) -> bool) -> bool {
    std::env::var(name).is_ok_and(|v| f(&v))
}
