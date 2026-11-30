//! Host acceleration structures for ray-query modules: a bottom-level structure over
//! non-indexed triangles and a top-level structure over instance records, each built and waited
//! for in one submission. Needs a context created with `DeviceOptions::ray_query` on a device
//! that offers acceleration structures and ray queries ([`Context::acceleration_structure`]).
//!
//! The reference renderer builds the same two kinds for its BVH mirror
//! (`host_gpu/renderer/rayTracing.cpp`: `TriangleGeometry` :149-160, `InstanceGeometry`
//! :162-170, `Create` :234-261); this module is the one-shot form a test harness needs (no
//! updates, no caching, no batching).

use std::time::Duration;

use ash::vk;

use crate::error::VkResultExt as _;
use crate::{Batch, Buffer, BufferDesc, CommandPool, Context, MemoryClass, VkError};

const WAIT: Option<Duration> = Some(Duration::from_secs(30));

/// A built acceleration structure and its storage. The structure is destroyed on drop; drop it
/// only when no recorded or in-flight work uses it.
pub struct AccelStructure {
    fns: ash::khr::acceleration_structure::Device,
    raw: vk::AccelerationStructureKHR,
    _storage: Buffer,
    address: u64,
}

impl AccelStructure {
    pub fn raw(&self) -> vk::AccelerationStructureKHR {
        self.raw
    }

    /// The device address a ray query initialises with (`OpConvertUToAccelerationStructureKHR`).
    pub fn address(&self) -> u64 {
        self.address
    }
}

impl Drop for AccelStructure {
    fn drop(&mut self) {
        // SAFETY: created by this device's function table; the caller contract (doc above) says
        // no pending work uses it.
        unsafe { self.fns.destroy_acceleration_structure(self.raw, None) };
    }
}

/// The row-major 3x4 identity transform of an instance record.
pub const IDENTITY: vk::TransformMatrixKHR =
    vk::TransformMatrixKHR { matrix: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0] };

fn fns(ctx: &Context) -> Result<&ash::khr::acceleration_structure::Device, VkError> {
    ctx.acceleration_structure().ok_or(VkError::Misuse(
        "acceleration structures need DeviceOptions::ray_query on a device that offers them",
    ))
}

fn upload(ctx: &Context, name: &str, bytes: &[u8]) -> Result<Buffer, VkError> {
    let mut b = Buffer::new(
        ctx,
        &BufferDesc {
            name,
            size: (bytes.len() as u64).max(16),
            usage: vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            class: MemoryClass::Upload,
        },
    )?;
    b.write(0, bytes)?;
    b.flush_range(0, bytes.len() as u64)?;
    Ok(b)
}

fn address_of(b: &Buffer) -> Result<u64, VkError> {
    b.device_address().ok_or(VkError::Misuse("buffer without a device address"))
}

/// Builds one structure of `ty` over `geometry` (`count` triangles or instances).
fn build(
    ctx: &Context,
    pool: &mut CommandPool,
    name: &str,
    ty: vk::AccelerationStructureTypeKHR,
    geometry: vk::AccelerationStructureGeometryKHR<'_>,
    count: u32,
) -> Result<AccelStructure, VkError> {
    let f = fns(ctx)?.clone();
    let geometries = [geometry];
    let mut info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(ty)
        .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        .geometries(&geometries);
    let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
    // SAFETY: valid device; `info` names live geometry data.
    unsafe {
        f.get_acceleration_structure_build_sizes(
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            &info,
            &[count],
            &mut sizes,
        );
    }
    let storage = Buffer::new(
        ctx,
        &BufferDesc {
            name: &format!("{name}.storage"),
            size: sizes.acceleration_structure_size.max(256),
            usage: vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            class: MemoryClass::GpuOnly,
        },
    )?;
    let create = vk::AccelerationStructureCreateInfoKHR::default()
        .buffer(storage.raw())
        .size(sizes.acceleration_structure_size)
        .ty(ty);
    // SAFETY: the storage buffer has ACCELERATION_STRUCTURE_STORAGE usage and the build size.
    let raw = unsafe { f.create_acceleration_structure(&create, None) }
        .ctx("vkCreateAccelerationStructureKHR")?;
    let structure = AccelStructure {
        address: {
            // SAFETY: `raw` was just created by this device.
            unsafe {
                f.get_acceleration_structure_device_address(
                    &vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(raw),
                )
            }
        },
        fns: f.clone(),
        raw,
        _storage: storage,
    };
    // scratch, aligned to minAccelerationStructureScratchOffsetAlignment
    let mut props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
    // SAFETY: physical device of this instance; `props` lives for the call.
    unsafe { ctx.raw_instance().get_physical_device_properties2(ctx.physical_device(), &mut p2) };
    let align = u64::from(props.min_acceleration_structure_scratch_offset_alignment.max(1));
    let scratch = Buffer::new(
        ctx,
        &BufferDesc {
            name: &format!("{name}.scratch"),
            size: sizes.build_scratch_size.max(256) + align,
            usage: vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            class: MemoryClass::GpuOnly,
        },
    )?;
    let scratch_address = address_of(&scratch)?.next_multiple_of(align);
    info = info.dst_acceleration_structure(raw).scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch_address });
    let range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(count)];
    let r = pool.begin_primary()?;
    // SAFETY: recording into a primary command buffer of this device; every address names a
    // live buffer of the right usage, and the scratch is aligned.
    unsafe { f.cmd_build_acceleration_structures(r.raw(), &[info], &[&range]) };
    // the built structure is visible to later ray queries and structure builds
    let barrier = vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
        .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR);
    let barriers = [barrier];
    // SAFETY: same command buffer; core sync2 is enabled on every psvi-vk device.
    unsafe {
        ctx.raw_device()
            .cmd_pipeline_barrier2(r.raw(), &vk::DependencyInfo::default().memory_barriers(&barriers));
    }
    let list = r.finish()?;
    let v = ctx.queue().submit(Batch::new().with(list))?;
    ctx.queue().wait(v, WAIT)?;
    drop(scratch);
    Ok(structure)
}

/// A bottom-level structure over non-indexed triangles (three `[x, y, z]` vertices each,
/// R32G32B32 floats, stride 12). `opaque: false` leaves every hit a candidate the shader confirms
/// (the reference mirror's geometry flag is `NO_DUPLICATE_ANY_HIT_INVOCATION` only,
/// rayTracing.cpp:149-160).
pub fn build_triangle_blas(
    ctx: &Context,
    pool: &mut CommandPool,
    name: &str,
    vertices: &[[f32; 3]],
    opaque: bool,
) -> Result<AccelStructure, VkError> {
    if vertices.is_empty() || vertices.len() % 3 != 0 {
        return Err(VkError::Misuse("triangle vertices must be whole triangles"));
    }
    let bytes: Vec<u8> = vertices.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    let input = upload(ctx, &format!("{name}.vertices"), &bytes)?;
    let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
        .vertex_format(vk::Format::R32G32B32_SFLOAT)
        .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: address_of(&input)? })
        .vertex_stride(12)
        .max_vertex(vertices.len() as u32 - 1)
        .index_type(vk::IndexType::NONE_KHR);
    let flags = if opaque {
        vk::GeometryFlagsKHR::OPAQUE
    } else {
        vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION
    };
    let geometry = vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
        .geometry(vk::AccelerationStructureGeometryDataKHR { triangles })
        .flags(flags);
    let s = build(ctx, pool, name, vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL, geometry, (vertices.len() / 3) as u32);
    drop(input);
    s
}

/// A top-level structure over `instances` (each naming a bottom-level structure by
/// [`AccelStructure::address`] in `acceleration_structure_reference`).
pub fn build_tlas(
    ctx: &Context,
    pool: &mut CommandPool,
    name: &str,
    instances: &[vk::AccelerationStructureInstanceKHR],
) -> Result<AccelStructure, VkError> {
    // SAFETY: AccelerationStructureInstanceKHR is a plain 64-byte repr(C) record.
    let bytes = unsafe {
        std::slice::from_raw_parts(instances.as_ptr().cast::<u8>(), std::mem::size_of_val(instances))
    };
    let input = upload(ctx, &format!("{name}.instances"), bytes)?;
    let data = vk::AccelerationStructureGeometryInstancesDataKHR::default()
        .array_of_pointers(false)
        .data(vk::DeviceOrHostAddressConstKHR { device_address: address_of(&input)? });
    let geometry = vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::INSTANCES)
        .geometry(vk::AccelerationStructureGeometryDataKHR { instances: data });
    let s = build(ctx, pool, name, vk::AccelerationStructureTypeKHR::TOP_LEVEL, geometry, instances.len() as u32);
    drop(input);
    s
}

/// An instance record: `blas` placed with the row-major 3x4 `transform`, the given custom index
/// (24 bits), mask, shader-binding-table offset (24 bits) and flags (8 bits).
pub fn instance(
    blas: &AccelStructure,
    transform: vk::TransformMatrixKHR,
    custom_index: u32,
    mask: u8,
    sbt_offset: u32,
    flags: vk::GeometryInstanceFlagsKHR,
) -> vk::AccelerationStructureInstanceKHR {
    vk::AccelerationStructureInstanceKHR {
        transform,
        instance_custom_index_and_mask: vk::Packed24_8::new(custom_index & 0xff_ffff, mask),
        instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
            sbt_offset & 0xff_ffff,
            flags.as_raw() as u8,
        ),
        acceleration_structure_reference: vk::AccelerationStructureReferenceKHR { device_handle: blas.address() },
    }
}
