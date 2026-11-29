//! GPU self-check: a compute shader of our own (`shaders/heap_sample.comp`) that samples the heap
//! the way translated shaders do (slot word through the view's device address, element of set
//! 1), for tests and the real-data check.

use std::sync::Arc;
use std::time::Duration;

use psvi_vk::{
    Batch, BindingDesc, Buffer, BufferDesc, CommandPool, ComputePipeline, Context, Descriptor,
    DescriptorPool, DescriptorSetLayout, Layout, MemoryClass, MemoryDependency, Recorder,
    SetLayoutKind, vk,
};

use crate::Error;
use crate::gpu::GpuHeap;

/// One sample: `key` = byte offset into the table, `cls` = 0 float 2D, 1 uint 2D, 2 sint 2D,
/// 3 float 2D array (layer `z`), 4 float 3D (slice `z`), 5 slot word only (`[word, element,
/// arm, 0]`). Texels come back as raw bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sample {
    pub key: u32,
    pub cls: u32,
    pub x: i32,
    pub y: i32,
    pub z: i32,
    pub lod: u32,
}

/// Runs `samples` through the view whose slot words are at `slots` (`slot_count` table dwords).
/// `pre` records work that must precede the dispatch (texture uploads, the heap's slot upload).
pub fn run(
    ctx: &Context,
    heap: &GpuHeap,
    slots: u64,
    slot_count: u32,
    samples: &[Sample],
    pre: impl FnOnce(&mut Recorder<'_>) -> Result<(), Error>,
) -> Result<Vec<[u32; 4]>, Error> {
    let spv = crate::HEAP_SAMPLE_SPV;
    if spv.is_empty() {
        return Err(Error::Unsupported(
            "test shader not compiled (glslc missing)",
        ));
    }
    let vkerr = |e: psvi_vk::VkError| Error::Vulkan(e.to_string());
    let n = samples.len().max(1) as u64;
    let set0 = Arc::new(
        DescriptorSetLayout::new(
            ctx,
            "heapcheck.set0",
            SetLayoutKind::Normal,
            &[
                BindingDesc::new(
                    0,
                    vk::DescriptorType::STORAGE_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
                BindingDesc::new(
                    1,
                    vk::DescriptorType::STORAGE_BUFFER,
                    vk::ShaderStageFlags::COMPUTE,
                ),
            ],
        )
        .map_err(vkerr)?,
    );
    let layout = Arc::new(
        Layout::with_sets(
            ctx,
            "heapcheck.layout",
            &[Arc::clone(&set0), Arc::clone(heap.layout())],
            &[vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: 16,
            }],
        )
        .map_err(vkerr)?,
    );
    let pipe = ComputePipeline::new(ctx, Arc::clone(&layout), "heapcheck", spv).map_err(vkerr)?;
    let mut tests = Buffer::new(
        ctx,
        &BufferDesc {
            name: "heapcheck.tests",
            size: n * 32,
            usage: vk::BufferUsageFlags::STORAGE_BUFFER,
            class: MemoryClass::Upload,
        },
    )
    .map_err(vkerr)?;
    let mut b = Vec::with_capacity(samples.len() * 32);
    for s in samples {
        for w in [
            s.key, s.cls, s.x as u32, s.y as u32, s.z as u32, s.lod, 0, 0,
        ] {
            b.extend_from_slice(&w.to_le_bytes());
        }
    }
    if !b.is_empty() {
        tests.write(0, &b).map_err(vkerr)?;
    }
    let out = Buffer::new(
        ctx,
        &BufferDesc {
            name: "heapcheck.out",
            size: n * 16,
            usage: vk::BufferUsageFlags::STORAGE_BUFFER,
            class: MemoryClass::Readback,
        },
    )
    .map_err(vkerr)?;
    let pool = DescriptorPool::new(
        ctx,
        "heapcheck.pool",
        1,
        &[vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 2,
        }],
        false,
    )
    .map_err(vkerr)?;
    let set = pool.allocate(&set0, None).map_err(vkerr)?;
    set.write(&[
        Descriptor::storage(0, &tests, 0, vk::WHOLE_SIZE),
        Descriptor::storage(1, &out, 0, vk::WHOLE_SIZE),
    ])
    .map_err(vkerr)?;
    let mut cp = CommandPool::new(ctx, "heapcheck").map_err(vkerr)?;
    let mut r = cp.begin_primary().map_err(vkerr)?;
    pre(&mut r)?;
    r.bind_compute(&pipe);
    r.bind_descriptor_sets(
        vk::PipelineBindPoint::COMPUTE,
        &layout,
        0,
        &[&set, heap.set()],
        &[],
    )
    .map_err(vkerr)?;
    let mut pc = [0u8; 16];
    pc[..8].copy_from_slice(&slots.to_le_bytes());
    pc[8..12].copy_from_slice(&(samples.len() as u32).to_le_bytes());
    pc[12..].copy_from_slice(&slot_count.to_le_bytes());
    r.push_constants(&layout, 0, &pc).map_err(vkerr)?;
    r.dispatch((samples.len() as u32).div_ceil(64).max(1), 1, 1)
        .map_err(vkerr)?;
    r.memory_barrier(MemoryDependency {
        src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
        src_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
        dst_stage: vk::PipelineStageFlags2::HOST,
        dst_access: vk::AccessFlags2::HOST_READ,
    });
    let list = r.finish().map_err(vkerr)?;
    let v = ctx.queue().submit(Batch::new().with(list)).map_err(vkerr)?;
    ctx.queue()
        .wait(v, Some(Duration::from_secs(60)))
        .map_err(vkerr)?;
    let bytes = out.read(0, samples.len() as u64 * 16).map_err(vkerr)?;
    Ok(bytes
        .chunks_exact(16)
        .map(|c| {
            let w = |i: usize| u32::from_le_bytes([c[i], c[i + 1], c[i + 2], c[i + 3]]);
            [w(0), w(4), w(8), w(12)]
        })
        .collect())
}
