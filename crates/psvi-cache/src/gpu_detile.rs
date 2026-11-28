//! GPU detiling with the reference emulator's compute shaders (`shaders/gpu_tiler_*.comp`,
//! reused unchanged; driven as KytyPS5 `TileManager` drives them: three push-descriptor
//! bindings (tiled/linear storage buffers, a `TilingInfo` uniform), specialisation constants
//! `ELEMENT_BYTES` and `TILE`, 64 threads per group, one thread per element).
//!
//! The linear side uses PSVI's packed layout ([`psvi_detile::LinearLayout`]) instead of the
//! reference's padded staging pitch; the shaders take pitch and slice size as parameters, so
//! the tiled-side address computation (what parity tests check) is the reference's.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use ash::vk;
use psvi_detile::{Detiler, Family, SurfaceLayout};
use psvi_vk::{Batch, Buffer, BufferDesc, CommandPool, Context, MemoryClass, MemoryDependency};

use crate::Error;

macro_rules! spv {
    ($n:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $n, ".spv")) as &'static [u8]
    };
}

fn shader_for(f: Family) -> &'static [u8] {
    match f {
        Family::Standard256B => spv!("gpu_tiler_standard256"),
        Family::Standard4KB => spv!("gpu_tiler_standard4"),
        Family::Standard4KB3D => spv!("gpu_tiler_standard4_3d"),
        Family::Standard64KB => spv!("gpu_tiler_standard64"),
        Family::Standard64KB3D => spv!("gpu_tiler_standard64_3d"),
        Family::Prt64KB => spv!("gpu_tiler_prt"),
        Family::Prt64KB3D => spv!("gpu_tiler_prt_3d"),
        Family::RenderTarget64KB => spv!("gpu_tiler_render_target"),
        Family::Depth64KB => spv!("gpu_tiler_depth"),
    }
}

/// True if the shaders were compiled into this build.
pub fn shaders_available() -> bool {
    Family::ALL.iter().all(|f| !shader_for(*f).is_empty())
}

/// std140 `TilingInfo`: two uints, padding to 16, then 16 `Mip` structs of 11 uints padded to 48.
const MIP_STRIDE: usize = 48;
const PARAMS_BYTES: usize = 16 + 16 * MIP_STRIDE;

struct Pipelines {
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    cache: HashMap<(Family, u32, u32), vk::Pipeline>,
}

/// Detiles on the GPU through `psvi-vk` (synchronously: records, submits and waits). For tests
/// and offline use; the cache's upload path records into the frame's command buffers instead.
pub struct GpuDetiler<'c> {
    ctx: &'c Context,
    pipes: Mutex<Pipelines>,
    pool: Mutex<CommandPool>,
}

fn vkerr(e: impl std::fmt::Display) -> Error {
    Error::Vulkan(e.to_string())
}

impl<'c> GpuDetiler<'c> {
    pub fn new(ctx: &'c Context) -> Result<Self, Error> {
        if !shaders_available() {
            return Err(Error::Unsupported(
                "detiling shaders were not compiled (glslc missing)".into(),
            ));
        }
        if ctx.push_descriptor().is_none() {
            return Err(Error::Unsupported("push descriptors".into()));
        }
        let dev = ctx.raw_device();
        let st = vk::ShaderStageFlags::COMPUTE;
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(st),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(st),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(st),
        ];
        let ci = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(&bindings);
        // SAFETY: valid device; create info is local.
        let set_layout = unsafe { dev.create_descriptor_set_layout(&ci, None) }.map_err(vkerr)?;
        let sets = [set_layout];
        let pci = vk::PipelineLayoutCreateInfo::default().set_layouts(&sets);
        // SAFETY: as above; the set layout is alive.
        let layout = match unsafe { dev.create_pipeline_layout(&pci, None) } {
            Ok(l) => l,
            Err(e) => {
                // SAFETY: unused layout.
                unsafe { dev.destroy_descriptor_set_layout(set_layout, None) };
                return Err(vkerr(e));
            }
        };
        let pool = CommandPool::new(ctx, "psvi-cache.detile").map_err(vkerr)?;
        Ok(Self {
            ctx,
            pipes: Mutex::new(Pipelines {
                set_layout,
                layout,
                cache: HashMap::new(),
            }),
            pool: Mutex::new(pool),
        })
    }

    fn pipeline(
        &self,
        p: &mut Pipelines,
        family: Family,
        bpe: u32,
        tile: u32,
    ) -> Result<vk::Pipeline, Error> {
        if let Some(&pl) = p.cache.get(&(family, bpe, tile)) {
            return Ok(pl);
        }
        let code = shader_for(family);
        let words: Vec<u32> = code
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let dev = self.ctx.raw_device();
        let mci = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: valid SPIR-V produced by glslc at build time.
        let module = unsafe { dev.create_shader_module(&mci, None) }.map_err(vkerr)?;
        let values = [bpe, tile];
        let entries = [
            vk::SpecializationMapEntry {
                constant_id: 0,
                offset: 0,
                size: 4,
            },
            vk::SpecializationMapEntry {
                constant_id: 1,
                offset: 4,
                size: 4,
            },
        ];
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let spec = vk::SpecializationInfo::default()
            .map_entries(&entries)
            .data(&bytes);
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main")
            .specialization_info(&spec);
        let ci = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(p.layout);
        // SAFETY: module and layout are alive; create info borrows locals.
        let r = unsafe { dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None) };
        // SAFETY: the module is no longer needed once the pipeline exists (or failed).
        unsafe { dev.destroy_shader_module(module, None) };
        let pl = r
            .map_err(|(_, e)| vkerr(e))?
            .pop()
            .ok_or_else(|| Error::Vulkan("no pipeline".into()))?;
        p.cache.insert((family, bpe, tile), pl);
        Ok(pl)
    }

    /// Fills the std140 parameter block. Returns the element count.
    fn params(layout: &SurfaceLayout, tile: bool) -> Result<(Vec<u8>, u32), Error> {
        let block = layout
            .block
            .ok_or_else(|| Error::Unsupported("linear surfaces need no detiling".into()))?;
        let lin = layout.linear();
        let mut p = vec![0u8; PARAMS_BYTES];
        let mut total: u64 = 0;
        let put = |p: &mut [u8], at: usize, v: u64| -> Result<(), Error> {
            let v =
                u32::try_from(v).map_err(|_| Error::Unsupported("surface above 4 GiB".into()))?;
            p[at..at + 4].copy_from_slice(&v.to_le_bytes());
            Ok(())
        };
        for (l, lv) in lin.levels.iter().enumerate() {
            let m = layout.mips[l];
            let tail = l as u32 >= layout.first_tail_level;
            let texels = u64::from(lv.width) * u64::from(lv.height) * u64::from(lv.slices);
            let o = 16 + l * MIP_STRIDE;
            // src_base / dst_base swap with the direction (reference `TileManager::Prepare`).
            let (src, dst) = if tile {
                (lv.offset, m.offset)
            } else {
                (m.offset, lv.offset)
            };
            put(&mut p, o, src)?;
            put(&mut p, o + 4, dst)?;
            put(&mut p, o + 8, u64::from(lv.width))?;
            put(&mut p, o + 12, u64::from(lv.height))?;
            put(&mut p, o + 16, lv.row_bytes)?;
            put(&mut p, o + 20, lv.slice_bytes)?;
            put(&mut p, o + 24, layout.slice_stride)?;
            put(&mut p, o + 28, u64::from(m.pitch.div_ceil(block.width)))?;
            put(&mut p, o + 32, if tail { u64::from(m.tail_x) } else { 0 })?;
            put(&mut p, o + 36, if tail { u64::from(m.tail_y) } else { 0 })?;
            put(&mut p, o + 40, texels)?;
            total += texels;
        }
        put(&mut p, 0, total)?;
        Ok((p, total as u32))
    }

    fn run(
        &self,
        layout: &SurfaceLayout,
        input: &[u8],
        output: &mut [u8],
        tile: bool,
    ) -> Result<(), Error> {
        let block = layout
            .block
            .ok_or_else(|| Error::Unsupported("linear surface".into()))?;
        let (params, texels) = Self::params(layout, tile)?;
        let lin = layout.linear();
        let (in_len, out_len) = if tile {
            (lin.size, layout.total_size)
        } else {
            (layout.total_size, lin.size)
        };
        if (input.len() as u64) < in_len || (output.len() as u64) < out_len {
            return Err(Error::Unsupported("buffer too small".into()));
        }
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let pad = |n: u64| n.div_ceil(4).max(1) * 4;
        let mut src = Buffer::new(
            self.ctx,
            &BufferDesc {
                name: "detile.src",
                size: pad(in_len),
                usage,
                class: MemoryClass::Upload,
            },
        )
        .map_err(vkerr)?;
        src.write(0, &input[..in_len as usize]).map_err(vkerr)?;
        let mut dst = Buffer::new(
            self.ctx,
            &BufferDesc {
                name: "detile.dst",
                size: pad(out_len),
                usage,
                class: MemoryClass::Readback,
            },
        )
        .map_err(vkerr)?;
        if tile {
            // Tiling writes only element bytes: start from the caller's tiled bytes.
            dst.write(0, &output[..out_len as usize]).map_err(vkerr)?;
        }
        let mut ubo = Buffer::new(
            self.ctx,
            &BufferDesc {
                name: "detile.params",
                size: PARAMS_BYTES as u64,
                usage: vk::BufferUsageFlags::UNIFORM_BUFFER,
                class: MemoryClass::Upload,
            },
        )
        .map_err(vkerr)?;
        ubo.write(0, &params).map_err(vkerr)?;
        let pipeline = {
            let mut p = self.pipes.lock().map_err(|_| Error::Poisoned)?;
            let pl = self.pipeline(&mut p, block.family, block.bpe, u32::from(tile))?;
            (pl, p.layout)
        };
        let groups = u64::from(texels).div_ceil(64);
        let gy = groups.div_ceil(65535).max(1);
        let gx = groups.div_ceil(gy);
        let mut pool = self.pool.lock().map_err(|_| Error::Poisoned)?;
        let value = {
            let mut rec = pool.begin_primary().map_err(vkerr)?;
            let cb = rec.raw();
            let dev = self.ctx.raw_device();
            let infos = [
                [vk::DescriptorBufferInfo {
                    buffer: src.raw(),
                    offset: 0,
                    range: vk::WHOLE_SIZE,
                }],
                [vk::DescriptorBufferInfo {
                    buffer: dst.raw(),
                    offset: 0,
                    range: vk::WHOLE_SIZE,
                }],
                [vk::DescriptorBufferInfo {
                    buffer: ubo.raw(),
                    offset: 0,
                    range: PARAMS_BYTES as u64,
                }],
            ];
            let writes: Vec<vk::WriteDescriptorSet<'_>> = (0..3)
                .map(|i| {
                    vk::WriteDescriptorSet::default()
                        .dst_binding(i as u32)
                        .descriptor_type(if i == 2 {
                            vk::DescriptorType::UNIFORM_BUFFER
                        } else {
                            vk::DescriptorType::STORAGE_BUFFER
                        })
                        .buffer_info(&infos[i])
                })
                .collect();
            let pd = self
                .ctx
                .push_descriptor()
                .ok_or_else(|| Error::Unsupported("push descriptors".into()))?;
            // SAFETY: the command buffer is recording; pipeline, layout and buffers are alive
            // until the wait below; the group counts are within the device limits.
            unsafe {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline.0);
                pd.cmd_push_descriptor_set(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    pipeline.1,
                    0,
                    &writes,
                );
                if texels > 0 {
                    dev.cmd_dispatch(cb, gx as u32, gy as u32, 1);
                }
            }
            rec.memory_barrier(MemoryDependency {
                src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                src_access: vk::AccessFlags2::SHADER_WRITE,
                dst_stage: vk::PipelineStageFlags2::HOST,
                dst_access: vk::AccessFlags2::HOST_READ,
            });
            let list = rec.finish().map_err(vkerr)?;
            self.ctx
                .queue()
                .submit(Batch::new().with(list))
                .map_err(vkerr)?
        };
        self.ctx
            .queue()
            .wait(value, Some(std::time::Duration::from_secs(120)))
            .map_err(vkerr)?;
        let bytes = dst.read(0, out_len).map_err(vkerr)?;
        output[..out_len as usize].copy_from_slice(&bytes);
        Ok(())
    }
}

impl Detiler for GpuDetiler<'_> {
    fn detile(
        &self,
        layout: &SurfaceLayout,
        tiled: &[u8],
        linear: &mut [u8],
    ) -> Result<(), psvi_detile::Error> {
        self.run(layout, tiled, linear, false)
            .map_err(|e| psvi_detile::Error::Backend(e.to_string()))
    }
    fn tile(
        &self,
        layout: &SurfaceLayout,
        linear: &[u8],
        tiled: &mut [u8],
    ) -> Result<(), psvi_detile::Error> {
        self.run(layout, linear, tiled, true)
            .map_err(|e| psvi_detile::Error::Backend(e.to_string()))
    }
}

impl Drop for GpuDetiler<'_> {
    fn drop(&mut self) {
        let dev = self.ctx.raw_device();
        let _ = self.ctx.queue().wait(
            self.ctx.queue().timeline().last_submitted(),
            Some(std::time::Duration::from_secs(30)),
        );
        if let Ok(p) = self.pipes.get_mut() {
            // SAFETY: every submission using these objects completed (waited above).
            unsafe {
                for (_, pl) in p.cache.drain() {
                    dev.destroy_pipeline(pl, None);
                }
                dev.destroy_pipeline_layout(p.layout, None);
                dev.destroy_descriptor_set_layout(p.set_layout, None);
            }
        }
    }
}

/// Shared handle for multi-threaded callers.
pub type SharedGpuDetiler<'c> = Arc<GpuDetiler<'c>>;
