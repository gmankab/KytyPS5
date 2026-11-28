//! Lavapipe tests with validation: the compile device, layouts of every binding class, a compute
//! pipeline from hand-written SPIR-V and the driver cache round trip. Skips when no CPU Vulkan
//! device or no validation layer is available.

use std::sync::Arc;

use psvi_pipeline::device::{CompileDeviceConfig, PipelineDevice};
use psvi_pipeline::layout::*;
use psvi_pipeline::vk::*;

fn device() -> Option<Arc<PipelineDevice>> {
    match PipelineDevice::create_compile_device(&CompileDeviceConfig::default()) {
        Ok(d) => Some(d),
        Err(e) => {
            eprintln!("SKIP: no lavapipe device with validation: {e}");
            None
        }
    }
}

fn facts(stage: Stage, kinds: &[(u32, u32)], flags: u64) -> ModuleFacts {
    let mut counts = vec![0u32; BINDING_KIND_COUNT];
    let mut mask = 0u64;
    for &(k, n) in kinds {
        counts[k as usize] = n;
        mask |= 1 << k;
    }
    ModuleFacts {
        module_id: 7,
        shader_hash: 0,
        stage,
        wave_size: 64,
        descriptor_counts: counts,
        descriptor_mask: mask,
        info_flags: flags,
        mesh_task: false,
        vertex_fetch_components: vec![],
        param_export_mask: 0,
        rect_parameter_count: 0,
        push_data_start_dword: PUSH_NO_START,
        shader_data_dwords: 0,
    }
}

/// `#version 450; layout(local_size_x=1) in; void main() {}` as SPIR-V.
const EMPTY_COMPUTE: &[u32] = &[
    0x07230203, 0x00010000, 0x00080001, 0x00000006, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0005000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x00060010, 0x00000004, 0x00000011,
    0x00000001, 0x00000001, 0x00000001, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
    0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x000100fd,
    0x00010038,
];

#[test]
fn layouts_compute_and_cache() {
    let Some(dev) = device() else { return };
    let info = dev.info().clone();
    eprintln!(
        "{} / {} push={} heap={} sg={}..{}",
        info.device_name,
        info.driver_name,
        info.limits.max_push_descriptors,
        info.limits.image_heap_capacity,
        info.min_subgroup_size,
        info.max_subgroup_size
    );
    // Every binding kind once, in a graphics layout and a compute layout.
    let all: Vec<(u32, u32)> = (0..BINDING_KIND_COUNT as u32).map(|k| (k, 2)).collect();
    let vs = facts(Stage::Vertex, &all, info_bits::USES_IMAGE_HEAP);
    let ps = facts(Stage::Pixel, &all, 0);
    let d = PipelineLayoutDesc::build(&[&vs, &ps], &info.limits).unwrap();
    assert!(!d.push_descriptor);
    let l = Layout::new(&dev, d).unwrap();
    assert_ne!(l.raw(), ash::vk::PipelineLayout::null());
    let cs = facts(Stage::Compute, &[(0, 3), (53, 1), (54, 1), (56, 1)], 0);
    let d = PipelineLayoutDesc::build(&[&cs], &info.limits).unwrap();
    assert!(d.push_descriptor);
    let layout = Arc::new(Layout::new(&dev, d).unwrap());
    let m = ShaderModule::new(&dev, EMPTY_COMPUTE, cs.clone()).unwrap();
    let dir = std::env::temp_dir().join(format!("psvi-pipeline-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("cache.bin");
    let cache = DriverCache::open(&dev, Some(&path), 1 << 30).unwrap();
    assert_eq!(cache.loaded_bytes, 0);
    let (p, t) = create_compute(&dev, &layout, &m, cache.raw(), true).unwrap();
    assert_ne!(p.raw(), ash::vk::Pipeline::null());
    eprintln!("compute pipeline: {} us", t.driver_ns / 1000);
    let (p2, _) = create_compute(&dev, &layout, &m, cache.raw(), false).unwrap();
    assert!(p2.unoptimized);
    let n = cache.save(&path, 1 << 30).unwrap();
    assert!(n > 0);
    assert_eq!(cache.save(&path, 1).unwrap(), 0, "over budget: not written");
    let again = DriverCache::open(&dev, Some(&path), 1 << 30).unwrap();
    assert_eq!(again.loaded_bytes as u64, n);
    assert!(again.rejected.is_none());
    let small = DriverCache::open(&dev, Some(&path), 8).unwrap();
    assert!(small.rejected.is_some());
    drop((p, p2, m, layout, l, cache, again, small));
    let _ = std::fs::remove_dir_all(&dir);
    let v = dev.validation();
    assert_eq!(v.error_count(), 0, "{:?}", v.messages());
}

#[test]
fn adopted_device_defers_destruction() {
    // The compile device destroys at once (cannot submit); an adopted device defers pipelines and
    // layouts until sealed with a timeline value the GPU has passed.
    let Some(dev) = device() else { return };
    // SAFETY (test): adopt the compile device's own handle; `dev` outlives `ext`, and no GPU work
    // exists.
    let ext = unsafe { PipelineDevice::from_external_for_test(&dev) };
    let cs = facts(Stage::Compute, &[(0, 1)], 0);
    let layout = Arc::new(
        Layout::new(
            &ext,
            PipelineLayoutDesc::build(&[&cs], &ext.info().limits).unwrap(),
        )
        .unwrap(),
    );
    let m = ShaderModule::new(&ext, EMPTY_COMPUTE, cs).unwrap();
    let (p, _) = create_compute(&ext, &layout, &m, ash::vk::PipelineCache::null(), true).unwrap();
    drop((p, m, layout));
    assert_eq!(ext.retired_pending(), (3, 0));
    assert_eq!(
        ext.retire_before(100),
        0,
        "unsealed objects are never released"
    );
    ext.seal_retired(5);
    assert_eq!(ext.retired_pending(), (0, 3));
    assert_eq!(ext.retire_before(4), 0);
    assert_eq!(ext.retire_before(5), 3);
    assert_eq!(ext.retired_pending(), (0, 0));
    drop(ext);
    assert_eq!(
        dev.validation().error_count(),
        0,
        "{:?}",
        dev.validation().messages()
    );
}
