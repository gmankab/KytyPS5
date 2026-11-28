//! Compile-only Vulkan probe: creates shader modules and pipelines and reads the driver's
//! statistics through VK_KHR_pipeline_executable_properties. Never records, submits or presents
//! anything: this module does not create command pools or command buffers, does not fetch a
//! queue, and does not call any draw / dispatch / submit entry point (checked by a unit test over
//! this file's source). A device is still created with one queue because Vulkan requires it.
//!
//! Real GPUs are used only with `--real` AND `PSVI_ALLOW_REAL_GPU=1`; otherwise only a CPU
//! implementation (lavapipe) is accepted.
//!
//! Every `unsafe` block below is a Vulkan call through `ash`; the safety argument for all of them
//! is the same: handles passed in were created from the same instance/device in this module and
//! are destroyed after their last use, and the structures passed live until the call returns.

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::io::Write;
use std::path::{Path, PathBuf};

use ash::vk;

use psvi_gpustat::reflect::{Base, DescKind, Interface, Stage, matching_vertex_glsl, reflect};
use psvi_gpustat::spirv::Module;
use psvi_gpustat::{GpustatError, Result};

const ALLOW_ENV: &str = "PSVI_ALLOW_REAL_GPU";

fn vkerr(what: &str, e: vk::Result) -> GpustatError {
    GpustatError::Vulkan(format!("{what}: {e:?}"))
}

fn create_instance(entry: &ash::Entry) -> Result<ash::Instance> {
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
    let info = vk::InstanceCreateInfo::default().application_info(&app);
    // SAFETY: see module docs.
    unsafe { entry.create_instance(&info, None) }.map_err(|e| vkerr("create_instance", e))
}

fn load_entry() -> Result<ash::Entry> {
    // SAFETY: loads the system Vulkan loader; no other code runs during the load.
    unsafe { ash::Entry::load() }.map_err(|e| GpustatError::Vulkan(format!("loader: {e}")))
}

/// Lists devices (instance only, no device).
pub fn list_devices() -> Result<()> {
    let entry = load_entry()?;
    let instance = create_instance(&entry)?;
    // SAFETY: see module docs.
    let pds =
        unsafe { instance.enumerate_physical_devices() }.map_err(|e| vkerr("enumerate", e))?;
    for pd in pds {
        // SAFETY: see module docs.
        let p = unsafe { instance.get_physical_device_properties(pd) };
        let name = p
            .device_name_as_c_str()
            .map(|c| c.to_string_lossy().into_owned())
            .unwrap_or_default();
        println!("{:?}\t{name}", p.device_type);
    }
    // SAFETY: no child objects remain.
    unsafe { instance.destroy_instance(None) };
    Ok(())
}

/// A device that can compile and nothing else.
struct CompileOnly {
    instance: ash::Instance,
    device: ash::Device,
    exec: Option<ash::khr::pipeline_executable_properties::Device>,
    subgroup_size_control: bool,
    required_stages: vk::ShaderStageFlags,
    is_cpu: bool,
    /// The loader must outlive the instance (fields drop after `Drop::drop`).
    _entry: ash::Entry,
}

const WANTED_EXTENSIONS: &[&CStr] = &[
    c"VK_KHR_pipeline_executable_properties",
    c"VK_EXT_robustness2",
    c"VK_KHR_compute_shader_derivatives",
    c"VK_NV_compute_shader_derivatives",
    c"VK_EXT_shader_image_atomic_int64",
    c"VK_KHR_maintenance5",
    c"VK_KHR_maintenance6",
    c"VK_KHR_maintenance7",
    c"VK_KHR_maintenance8",
    c"VK_EXT_shader_atomic_float",
    c"VK_KHR_shader_clock",
    c"VK_EXT_mesh_shader",
    c"VK_KHR_fragment_shader_barycentric",
];

impl CompileOnly {
    fn new(real: bool) -> Result<CompileOnly> {
        if real && std::env::var(ALLOW_ENV).as_deref() != Ok("1") {
            return Err(GpustatError::Vulkan(format!("--real needs {ALLOW_ENV}=1")));
        }
        let entry = load_entry()?;
        let instance = create_instance(&entry)?;
        // SAFETY: see module docs.
        let pds =
            unsafe { instance.enumerate_physical_devices() }.map_err(|e| vkerr("enumerate", e))?;
        let want = if real {
            vk::PhysicalDeviceType::DISCRETE_GPU
        } else {
            vk::PhysicalDeviceType::CPU
        };
        let pd = pds
            .into_iter()
            // SAFETY: see module docs.
            .find(|pd| unsafe { instance.get_physical_device_properties(*pd) }.device_type == want)
            .ok_or_else(|| GpustatError::Vulkan(format!("no {want:?} device")))?;
        // SAFETY: see module docs.
        let props = unsafe { instance.get_physical_device_properties(pd) };
        let is_cpu = props.device_type == vk::PhysicalDeviceType::CPU;
        eprintln!(
            "compile-only device: {} ({:?})",
            props
                .device_name_as_c_str()
                .map(|c| c.to_string_lossy().into_owned())
                .unwrap_or_default(),
            props.device_type
        );
        // SAFETY: see module docs.
        let exts = unsafe { instance.enumerate_device_extension_properties(pd) }
            .map_err(|e| vkerr("exts", e))?;
        let has = |n: &CStr| {
            exts.iter()
                .any(|e| e.extension_name_as_c_str().ok() == Some(n))
        };
        let has_exec = has(c"VK_KHR_pipeline_executable_properties");
        if !has_exec {
            eprintln!(
                "no VK_KHR_pipeline_executable_properties: pipelines are compiled, no statistics"
            );
        }
        let enabled: Vec<*const i8> = WANTED_EXTENSIONS
            .iter()
            .filter(|n| has(n))
            .map(|n| n.as_ptr())
            .collect();

        let mut sg_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sg_props);
        // SAFETY: see module docs.
        unsafe { instance.get_physical_device_properties2(pd, &mut props2) };
        let (min_sg, max_sg) = (sg_props.min_subgroup_size, sg_props.max_subgroup_size);
        // A stage may require a size only within [min, max].
        let required_stages = if min_sg <= 32 && max_sg >= 64 {
            sg_props.required_subgroup_size_stages
        } else {
            vk::ShaderStageFlags::empty()
        };

        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut fexe = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default();
        let mut frob = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        let mut fder = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default();
        let mut fi64 = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
        let mut fbary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut f11)
            .push_next(&mut f12)
            .push_next(&mut f13);
        if has_exec {
            f2 = f2.push_next(&mut fexe);
        }
        if has(c"VK_EXT_robustness2") {
            f2 = f2.push_next(&mut frob);
        }
        if has(c"VK_KHR_compute_shader_derivatives") || has(c"VK_NV_compute_shader_derivatives") {
            f2 = f2.push_next(&mut fder);
        }
        if has(c"VK_EXT_shader_image_atomic_int64") {
            f2 = f2.push_next(&mut fi64);
        }
        if has(c"VK_KHR_fragment_shader_barycentric") {
            f2 = f2.push_next(&mut fbary);
        }
        // SAFETY: see module docs.
        unsafe { instance.get_physical_device_features2(pd, &mut f2) };
        // Like the emulator: robustBufferAccess on; robustBufferAccess2 is not what its modules
        // were made for (profile robust_buffer_access = 0), keep it off.
        f2.features.robust_buffer_access = vk::TRUE;
        let subgroup_size_control = f2_sub(&f2);
        // SAFETY: the chain pointers stay valid; we only clear one field of a chained struct.
        unsafe { clear_robust2(&mut f2) };

        let prio = [1.0f32];
        let qinfo = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(0)
            .queue_priorities(&prio)];
        let dinfo = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qinfo)
            .enabled_extension_names(&enabled)
            .push_next(&mut f2);
        // SAFETY: see module docs.
        let device = unsafe { instance.create_device(pd, &dinfo, None) }
            .map_err(|e| vkerr("create_device", e))?;
        let exec = has_exec
            .then(|| ash::khr::pipeline_executable_properties::Device::new(&instance, &device));
        Ok(CompileOnly {
            instance,
            device,
            exec,
            subgroup_size_control,
            required_stages,
            is_cpu,
            _entry: entry,
        })
    }
}

fn f2_sub(f2: &vk::PhysicalDeviceFeatures2<'_>) -> bool {
    // Walk the chain for the 1.3 struct.
    let mut p = f2.p_next as *const vk::BaseOutStructure<'_>;
    while !p.is_null() {
        // SAFETY: the chain was built above from live structs.
        let s = unsafe { &*p };
        if s.s_type == vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_3_FEATURES {
            // SAFETY: the s_type identifies the struct.
            let f13 = unsafe { &*(p as *const vk::PhysicalDeviceVulkan13Features<'_>) };
            return f13.subgroup_size_control == vk::TRUE;
        }
        p = s.p_next;
    }
    false
}

/// # Safety
/// `f2`'s chain must consist of live structs.
unsafe fn clear_robust2(f2: &mut vk::PhysicalDeviceFeatures2<'_>) {
    let mut p = f2.p_next as *mut vk::BaseOutStructure<'_>;
    while !p.is_null() {
        // SAFETY: caller guarantees a live chain.
        let s = unsafe { &mut *p };
        if s.s_type == vk::StructureType::PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT {
            // SAFETY: the s_type identifies the struct.
            let r = unsafe { &mut *(p as *mut vk::PhysicalDeviceRobustness2FeaturesEXT<'_>) };
            r.robust_buffer_access2 = vk::FALSE;
            r.robust_image_access2 = vk::FALSE;
        }
        p = s.p_next;
    }
}

impl Drop for CompileOnly {
    fn drop(&mut self) {
        // SAFETY: all child objects are destroyed by compile_one before it returns.
        unsafe {
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn desc_type(k: DescKind) -> vk::DescriptorType {
    match k {
        DescKind::StorageBuffer => vk::DescriptorType::STORAGE_BUFFER,
        DescKind::UniformBuffer => vk::DescriptorType::UNIFORM_BUFFER,
        DescKind::SampledImage => vk::DescriptorType::SAMPLED_IMAGE,
        DescKind::StorageImage => vk::DescriptorType::STORAGE_IMAGE,
        DescKind::UniformTexelBuffer => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
        DescKind::StorageTexelBuffer => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
        DescKind::Sampler => vk::DescriptorType::SAMPLER,
        DescKind::CombinedImageSampler => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        DescKind::AccelerationStructure => vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
    }
}

fn wave_of(path: &Path) -> u32 {
    std::fs::read_to_string(path.with_extension("desc"))
        .ok()
        .and_then(|t| {
            t.lines()
                .find_map(|l| l.strip_prefix("wave ").and_then(|v| v.trim().parse().ok()))
        })
        .unwrap_or(0)
}

/// One statistic row.
struct Stat {
    exe: u32,
    exe_name: String,
    subgroup: u32,
    name: String,
    value: String,
}

struct Objects<'a> {
    dev: &'a ash::Device,
    modules: Vec<vk::ShaderModule>,
    set_layouts: Vec<vk::DescriptorSetLayout>,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl Drop for Objects<'_> {
    fn drop(&mut self) {
        // SAFETY: created from `dev`, no longer used (nothing was ever submitted).
        unsafe {
            if self.pipeline != vk::Pipeline::null() {
                self.dev.destroy_pipeline(self.pipeline, None);
            }
            if self.layout != vk::PipelineLayout::null() {
                self.dev.destroy_pipeline_layout(self.layout, None);
            }
            for l in &self.set_layouts {
                self.dev.destroy_descriptor_set_layout(*l, None);
            }
            for m in &self.modules {
                self.dev.destroy_shader_module(*m, None);
            }
        }
    }
}

fn vertex_spirv(
    scratch: &Path,
    iface: &Interface,
    cache: &mut HashMap<String, Vec<u32>>,
) -> Result<Vec<u32>> {
    let src = matching_vertex_glsl(&iface.inputs);
    if let Some(w) = cache.get(&src) {
        return Ok(w.clone());
    }
    let g = scratch.join("matching.vert");
    let o = scratch.join("matching.vert.spv");
    std::fs::write(&g, &src)?;
    let st = std::process::Command::new("glslangValidator")
        .args(["-V", "--target-env", "vulkan1.3", "-o"])
        .arg(&o)
        .arg(&g)
        .output()
        .map_err(|e| GpustatError::Tool(format!("glslangValidator: {e}")))?;
    if !st.status.success() {
        return Err(GpustatError::Tool(format!(
            "glslang: {}",
            String::from_utf8_lossy(&st.stdout)
        )));
    }
    let b = std::fs::read(&o)?;
    let w: Vec<u32> = b
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    cache.insert(src, w.clone());
    Ok(w)
}

fn color_format(b: Base) -> vk::Format {
    match b {
        Base::F32 => vk::Format::R32G32B32A32_SFLOAT,
        Base::U32 => vk::Format::R32G32B32A32_UINT,
        Base::I32 => vk::Format::R32G32B32A32_SINT,
    }
}

fn compile_one(
    c: &CompileOnly,
    path: &Path,
    isa: Option<&Path>,
    scratch: &Path,
    vcache: &mut HashMap<String, Vec<u32>>,
) -> Result<(String, Vec<Stat>)> {
    let bytes = std::fs::read(path)?;
    let module = Module::parse_bytes(&bytes)?;
    let iface = reflect(&module);
    let words = module.to_words();
    let dev = &c.device;
    let mut objs = Objects {
        dev,
        modules: Vec::new(),
        set_layouts: Vec::new(),
        layout: vk::PipelineLayout::null(),
        pipeline: vk::Pipeline::null(),
    };
    let sm_info = vk::ShaderModuleCreateInfo::default().code(&words);
    // SAFETY: see module docs.
    let sm = unsafe { dev.create_shader_module(&sm_info, None) }
        .map_err(|e| vkerr("shader module", e))?;
    objs.modules.push(sm);

    // Descriptor set layouts (update-after-bind, partially bound, like the image heap).
    let max_set = iface.bindings.iter().map(|b| b.set).max().unwrap_or(0);
    for set in 0..=max_set {
        let mut seen = std::collections::HashSet::new();
        let bs: Vec<vk::DescriptorSetLayoutBinding<'_>> = iface
            .bindings
            .iter()
            // aliased variables share one binding
            .filter(|b| b.set == set && seen.insert(b.binding))
            .map(|b| {
                let count = match b.count {
                    0 if set == 1 => 262_144,
                    0 => 1024,
                    n => n,
                };
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b.binding)
                    .descriptor_type(desc_type(b.kind))
                    .descriptor_count(count)
                    .stage_flags(vk::ShaderStageFlags::ALL)
            })
            .collect();
        let flags: Vec<vk::DescriptorBindingFlags> = bs
            .iter()
            .map(|_| {
                vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
                    | vk::DescriptorBindingFlags::PARTIALLY_BOUND
            })
            .collect();
        let mut fl = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        let info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
            .bindings(&bs)
            .push_next(&mut fl);
        // SAFETY: see module docs.
        let l = unsafe { dev.create_descriptor_set_layout(&info, None) }
            .map_err(|e| vkerr("set layout", e))?;
        objs.set_layouts.push(l);
    }
    let pc = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::ALL)
        .offset(0)
        .size(128)];
    let mut linfo = vk::PipelineLayoutCreateInfo::default().set_layouts(&objs.set_layouts);
    if iface.push_constants {
        linfo = linfo.push_constant_ranges(&pc);
    }
    // SAFETY: see module docs.
    objs.layout =
        unsafe { dev.create_pipeline_layout(&linfo, None) }.map_err(|e| vkerr("layout", e))?;

    let mut flags = vk::PipelineCreateFlags::empty();
    if c.exec.is_some() {
        flags |= vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR;
    }
    if isa.is_some() && c.exec.is_some() {
        flags |= vk::PipelineCreateFlags::CAPTURE_INTERNAL_REPRESENTATIONS_KHR;
    }
    let entry = CString::new(iface.entry.clone()).unwrap_or_else(|_| c"main".to_owned());
    let wave = wave_of(path);
    let stage_name;
    match iface.stage {
        Stage::Compute => {
            stage_name = "compute";
            let mut sz = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(wave);
            let mut st = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(sm)
                .name(&entry);
            if c.subgroup_size_control
                && (wave == 32 || wave == 64)
                && c.required_stages.contains(vk::ShaderStageFlags::COMPUTE)
            {
                st = st.push_next(&mut sz);
            }
            let info = [vk::ComputePipelineCreateInfo::default()
                .flags(flags)
                .stage(st)
                .layout(objs.layout)];
            // SAFETY: see module docs.
            let p = unsafe { dev.create_compute_pipelines(vk::PipelineCache::null(), &info, None) }
                .map_err(|(_, e)| vkerr("compute pipeline", e))?;
            objs.pipeline = p[0];
        }
        Stage::Fragment => {
            stage_name = "pixel";
            let vw = vertex_spirv(scratch, &iface, vcache)?;
            let vinfo = vk::ShaderModuleCreateInfo::default().code(&vw);
            // SAFETY: see module docs.
            let vm = unsafe { dev.create_shader_module(&vinfo, None) }
                .map_err(|e| vkerr("vs module", e))?;
            objs.modules.push(vm);
            let mut sz = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(wave);
            let mut fs = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(sm)
                .name(&entry);
            if c.subgroup_size_control
                && (wave == 32 || wave == 64)
                && c.required_stages.contains(vk::ShaderStageFlags::FRAGMENT)
            {
                fs = fs.push_next(&mut sz);
            }
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(vm)
                    .name(c"main"),
                fs,
            ];
            let max_loc = iface
                .outputs
                .iter()
                .map(|o| o.location + 1)
                .max()
                .unwrap_or(0) as usize;
            let mut formats = vec![vk::Format::UNDEFINED; max_loc];
            for o in &iface.outputs {
                formats[o.location as usize] = color_format(o.base);
            }
            let blends: Vec<vk::PipelineColorBlendAttachmentState> = formats
                .iter()
                .map(|_| {
                    vk::PipelineColorBlendAttachmentState::default()
                        .color_write_mask(vk::ColorComponentFlags::RGBA)
                })
                .collect();
            let depth_format = if iface.frag_stencil {
                vk::Format::D32_SFLOAT_S8_UINT
            } else if iface.frag_depth {
                vk::Format::D32_SFLOAT
            } else {
                vk::Format::UNDEFINED
            };
            let mut rendering = vk::PipelineRenderingCreateInfo::default()
                .color_attachment_formats(&formats)
                .depth_attachment_format(depth_format)
                .stencil_attachment_format(if iface.frag_stencil {
                    depth_format
                } else {
                    vk::Format::UNDEFINED
                });
            let vi = vk::PipelineVertexInputStateCreateInfo::default();
            let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let vp = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let rs = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .line_width(1.0);
            let ms = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let ds = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(iface.frag_depth)
                .depth_write_enable(iface.frag_depth)
                .depth_compare_op(vk::CompareOp::ALWAYS);
            let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends);
            let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
            let info = [vk::GraphicsPipelineCreateInfo::default()
                .flags(flags)
                .stages(&stages)
                .vertex_input_state(&vi)
                .input_assembly_state(&ia)
                .viewport_state(&vp)
                .rasterization_state(&rs)
                .multisample_state(&ms)
                .depth_stencil_state(&ds)
                .color_blend_state(&cb)
                .dynamic_state(&dy)
                .layout(objs.layout)
                .push_next(&mut rendering)];
            // SAFETY: see module docs.
            let p =
                unsafe { dev.create_graphics_pipelines(vk::PipelineCache::null(), &info, None) }
                    .map_err(|(_, e)| vkerr("graphics pipeline", e))?;
            objs.pipeline = p[0];
        }
        _ => {
            return Err(GpustatError::Vulkan(
                "stage not compiled (only compute and pixel)".into(),
            ));
        }
    }

    let Some(exec) = c.exec.as_ref() else {
        return Ok((stage_name.to_string(), Vec::new()));
    };
    let pinfo = vk::PipelineInfoKHR::default().pipeline(objs.pipeline);
    // SAFETY: see module docs.
    let exes = unsafe { exec.get_pipeline_executable_properties(&pinfo) }
        .map_err(|e| vkerr("exe props", e))?;
    let mut stats = Vec::new();
    for (i, e) in exes.iter().enumerate() {
        let exe_name = e
            .name_as_c_str()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        // Only the translated stage, not the helper vertex shader.
        let want = match iface.stage {
            Stage::Fragment => e.stages.contains(vk::ShaderStageFlags::FRAGMENT),
            _ => true,
        };
        if !want {
            continue;
        }
        let einfo = vk::PipelineExecutableInfoKHR::default()
            .pipeline(objs.pipeline)
            .executable_index(i as u32);
        // SAFETY: see module docs.
        let ss = unsafe { exec.get_pipeline_executable_statistics(&einfo) }
            .map_err(|e| vkerr("exe stats", e))?;
        for s in ss {
            let name = s
                .name_as_c_str()
                .map(|x| x.to_string_lossy().into_owned())
                .unwrap_or_default();
            // SAFETY: `format` names the active union member.
            let value = unsafe {
                match s.format {
                    vk::PipelineExecutableStatisticFormatKHR::BOOL32 => s.value.b32.to_string(),
                    vk::PipelineExecutableStatisticFormatKHR::INT64 => s.value.i64.to_string(),
                    vk::PipelineExecutableStatisticFormatKHR::UINT64 => s.value.u64.to_string(),
                    vk::PipelineExecutableStatisticFormatKHR::FLOAT64 => s.value.f64.to_string(),
                    _ => String::new(),
                }
            };
            stats.push(Stat {
                exe: i as u32,
                exe_name: exe_name.clone(),
                subgroup: e.subgroup_size,
                name,
                value,
            });
        }
        if let Some(dir) = isa {
            let base = path.file_name().and_then(|s| s.to_str()).unwrap_or("x");
            let text = internal_representations(c, exec, &einfo)?;
            std::fs::write(dir.join(format!("{base}.exe{i}.txt")), text)?;
        }
    }
    Ok((stage_name.to_string(), stats))
}

fn internal_representations(
    c: &CompileOnly,
    exec: &ash::khr::pipeline_executable_properties::Device,
    einfo: &vk::PipelineExecutableInfoKHR<'_>,
) -> Result<String> {
    let fp = exec
        .fp()
        .get_pipeline_executable_internal_representations_khr;
    let handle = c.device.handle();
    let mut count = 0u32;
    // SAFETY: two-call idiom; null data pointer queries the count.
    unsafe { fp(handle, einfo, &mut count, std::ptr::null_mut()) }
        .result()
        .map_err(|e| vkerr("ir count", e))?;
    let mut reps = vec![vk::PipelineExecutableInternalRepresentationKHR::default(); count as usize];
    // SAFETY: `reps` holds `count` structs; second call fills data sizes.
    unsafe { fp(handle, einfo, &mut count, reps.as_mut_ptr()) }
        .result()
        .map_err(|e| vkerr("ir sizes", e))?;
    let mut bufs: Vec<Vec<u8>> = reps.iter().map(|r| vec![0u8; r.data_size]).collect();
    for (r, b) in reps.iter_mut().zip(bufs.iter_mut()) {
        r.p_data = b.as_mut_ptr().cast();
    }
    // SAFETY: each p_data points at a buffer of data_size bytes that outlives the call.
    unsafe { fp(handle, einfo, &mut count, reps.as_mut_ptr()) }
        .result()
        .map_err(|e| vkerr("ir data", e))?;
    let mut out = String::new();
    for (r, b) in reps.iter().zip(bufs.iter()) {
        let name = r
            .name_as_c_str()
            .map(|x| x.to_string_lossy().into_owned())
            .unwrap_or_default();
        out.push_str(&format!("=== {name}\n"));
        let end = b.iter().position(|x| *x == 0).unwrap_or(b.len());
        out.push_str(&String::from_utf8_lossy(&b[..end]));
        out.push('\n');
    }
    Ok(out)
}

/// Compiles every file and writes long-format statistics.
pub fn compile_files(out: &Path, real: bool, isa: Option<&Path>, files: &[PathBuf]) -> Result<()> {
    let c = CompileOnly::new(real)?;
    if !c.is_cpu && !real {
        return Err(GpustatError::Vulkan("non-CPU device without --real".into()));
    }
    if let Some(d) = isa {
        std::fs::create_dir_all(d)?;
    }
    let scratch = out
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(f, "file,stage,exe,exe_name,subgroup,stat,value")?;
    let mut vcache = HashMap::new();
    for p in files {
        let base = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("x")
            .to_string();
        let t0 = std::time::Instant::now();
        match compile_one(&c, p, isa, &scratch, &mut vcache) {
            Ok((stage, stats)) => {
                for s in stats {
                    writeln!(
                        f,
                        "{base},{stage},{},{},{},{},{}",
                        s.exe,
                        s.exe_name.replace(',', ";"),
                        s.subgroup,
                        s.name.replace(',', ";"),
                        s.value
                    )?;
                }
                writeln!(
                    f,
                    "{base},{stage},-1,,0,compile_ms,{:.1}",
                    t0.elapsed().as_secs_f64() * 1000.0
                )?;
            }
            Err(e) => {
                eprintln!("{base}: {e}");
                writeln!(
                    f,
                    "{base},error,-1,,0,error,{}",
                    e.to_string().replace(',', ";")
                )?;
            }
        }
        f.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    /// The probe must never record or submit work: none of these entry points may appear.
    #[test]
    fn no_command_or_submit_calls() {
        let src = include_str!("vkprobe.rs");
        let body = src.split("#[cfg(test)]").next().unwrap_or(src);
        for forbidden in [
            "create_command_pool",
            "allocate_command_buffers",
            "queue_submit",
            "get_device_queue",
            "cmd_draw",
            "cmd_dispatch",
            "queue_present",
            "begin_command_buffer",
        ] {
            assert!(!body.contains(forbidden), "{forbidden} must not be used");
        }
    }
}
