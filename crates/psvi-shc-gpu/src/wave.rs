//! Compute pipelines with a REQUIRED subgroup size (the guest wave), as the reference renderer
//! creates them (`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`, compute gets the guest
//! wave). `psvi_vk::ComputePipeline` cannot request one and RADV (Mesa 26) then compiles compute
//! at wave32, so a wave64 program would run on 32 lanes. psvi-vk enables every supported
//! Vulkan 1.3 feature, `subgroupSizeControl` included, so the request is valid.
//!
//! The pipeline is bound after a psvi-vk pipeline of the same layout (the recorder's state
//! tracking needs one); the last bind wins.

use psvi_vk::{Context, Layout, ShaderModule, vk};

use crate::run::Stats;
use crate::{Error, Result};

/// A raw compute pipeline created with a required subgroup size; destroyed on drop (callers wait
/// for every submit, so no GPU work uses it then).
pub struct WavePipeline {
    dev: ash::Device,
    pub raw: vk::Pipeline,
    pub stats: Stats,
}

impl Drop for WavePipeline {
    fn drop(&mut self) {
        // SAFETY: the pipeline was created on this device; every submit using it was waited for.
        unsafe { self.dev.destroy_pipeline(self.raw, None) };
    }
}

/// Creates the pipeline of `words` with subgroup size `wave` and reads its statistics.
pub fn create(ctx: &Context, layout: &Layout, name: &str, words: &[u32], wave: u32) -> Result<WavePipeline> {
    let lim = &ctx.caps().limits;
    if wave < lim.min_subgroup_size || wave > lim.max_subgroup_size {
        return Err(Error::Refused(format!("subgroup size {wave} outside {}..{}", lim.min_subgroup_size, lim.max_subgroup_size)));
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let m = ShaderModule::new(ctx, name, &bytes)?;
    let mut ss = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(wave);
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(m.raw())
        .name(c"main")
        .push_next(&mut ss);
    let stats_on = ctx.features().pipeline_executable_properties;
    let flags = if stats_on { vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR } else { vk::PipelineCreateFlags::empty() };
    let ci = vk::ComputePipelineCreateInfo::default().flags(flags).stage(stage).layout(layout.raw());
    let dev = ctx.raw_device().clone();
    // SAFETY: module and layout are alive for the call; the create info borrows locals.
    let raw = unsafe { dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None) }
        .map_err(|(_, e)| Error::Input(format!("{name}: vkCreateComputePipelines: {e}")))?
        .pop()
        .ok_or_else(|| Error::Input(format!("{name}: no pipeline")))?;
    let mut p = WavePipeline { dev, raw, stats: Stats { instructions: -1, code_size: -1, vgprs: -1, sgprs: -1, waves: -1, subgroup: 0 } };
    if stats_on {
        p.stats = stats(ctx, raw);
    }
    Ok(p)
}

fn stats(ctx: &Context, raw: vk::Pipeline) -> Stats {
    let mut s = Stats { instructions: -1, code_size: -1, vgprs: -1, sgprs: -1, waves: -1, subgroup: 0 };
    let ext = ash::khr::pipeline_executable_properties::Device::new(ctx.raw_instance(), ctx.raw_device());
    let info = vk::PipelineInfoKHR::default().pipeline(raw);
    // SAFETY: valid pipeline created with CAPTURE_STATISTICS on this device.
    let Ok(props) = (unsafe { ext.get_pipeline_executable_properties(&info) }) else { return s };
    for (i, pr) in props.iter().enumerate() {
        s.subgroup = pr.subgroup_size;
        let ei = vk::PipelineExecutableInfoKHR::default().pipeline(raw).executable_index(i as u32);
        // SAFETY: as above, executable index from the properties query.
        let Ok(st) = (unsafe { ext.get_pipeline_executable_statistics(&ei) }) else { continue };
        for x in st {
            // SAFETY: the union member read matches the statistic's declared format.
            let v = unsafe {
                match x.format {
                    vk::PipelineExecutableStatisticFormatKHR::BOOL32 => i64::from(x.value.b32),
                    vk::PipelineExecutableStatisticFormatKHR::INT64 => x.value.i64,
                    vk::PipelineExecutableStatisticFormatKHR::UINT64 => i64::try_from(x.value.u64).unwrap_or(i64::MAX),
                    _ => x.value.f64 as i64,
                }
            };
            let name = x.name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
            match name.as_str() {
                "Instructions" => s.instructions = v,
                "Code size" => s.code_size = v,
                "VGPRs" => s.vgprs = v,
                "SGPRs" => s.sgprs = v,
                "Subgroups per SIMD" | "Max waves per SIMD" => s.waves = v,
                _ => {}
            }
        }
    }
    s
}
