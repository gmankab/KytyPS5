//! Shared test harness: lavapipe-only contexts with validation, a deterministic RNG.
#![allow(dead_code)]

use psvi_vk::{Context, ContextConfig, DevicePolicy};

pub const LAVAPIPE_ICD: &str = "/usr/share/vulkan/icd.d/lvp_icd.json";

/// A context on lavapipe with validation, or `None` (skip) unless `VK_DRIVER_FILES` points at
/// the lavapipe ICD. No instance is created otherwise.
pub fn gpu_context(test: &str) -> Option<Context> {
    let icd = std::env::var("VK_DRIVER_FILES").unwrap_or_default();
    if !icd.contains("lvp_icd") {
        eprintln!(
            "SKIP {test}: set VK_DRIVER_FILES={LAVAPIPE_ICD} to run GPU tests (lavapipe only)"
        );
        return None;
    }
    assert!(
        std::env::var("PSVI_ALLOW_REAL_GPU").is_err(),
        "tests must never run with PSVI_ALLOW_REAL_GPU"
    );
    let ctx = Context::new(&ContextConfig {
        app_name: format!("psvi-cache-test-{test}"),
        policy: DevicePolicy::CpuOnly,
        validation: true,
        print_validation: true,
        sync_validation: false,
    })
    .expect("context on lavapipe");
    assert!(ctx.caps().is_cpu, "selected device must be a CPU device");
    Some(ctx)
}

pub fn assert_clean(ctx: &Context) {
    let v = ctx.validation();
    assert_eq!(v.error_count(), 0, "validation errors: {:#?}", v.messages());
}

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn fill(&mut self, b: &mut [u8]) {
        for c in b.chunks_mut(8) {
            let v = self.next().to_le_bytes();
            c.copy_from_slice(&v[..c.len()]);
        }
    }
}
