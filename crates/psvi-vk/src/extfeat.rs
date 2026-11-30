//! Extension feature structs the translated shaders need (the renderer's device feature set:
//! depth clip control/enable, provoking vertex, image view min LOD, 64-bit image atomics,
//! explicit workgroup memory layout, compute derivatives, shader clock, fragment barycentrics,
//! mesh shaders, attachment feedback loops, maintenance5/8).
//!
//! Every one of them is a header (`sType`, `pNext`) followed only by `VkBool32` members, so one
//! generic block type ([`RawFeatures`]) queries and enables all of them, including structs newer
//! than the `ash` version (maintenance8). Members not listed in a spec's `enable` mask stay off
//! (they need further features: transform feedback, fragment shading rate, sparse residency).

use std::ffi::{CStr, c_void};

use ash::vk;

/// One extension's feature struct.
pub(crate) struct ExtSpec {
    pub name: &'static str,
    /// Extension names, any of which provides the struct (first present one is enabled).
    pub exts: &'static [&'static CStr],
    pub s_type: i32,
    /// Bit i: enable member i when offered.
    pub enable: u32,
    /// Enabled only on request (`DeviceOptions::ray_query`), never by default.
    pub opt_in: bool,
}

pub(crate) const EXT_FEATURES: &[ExtSpec] = &[
    ExtSpec {
        name: "depth_clip_control",
        exts: &[c"VK_EXT_depth_clip_control"],
        s_type: 1_000_355_000,
        enable: 0b1,
        opt_in: false,
    },
    ExtSpec {
        name: "depth_clip_enable",
        exts: &[c"VK_EXT_depth_clip_enable"],
        s_type: 1_000_102_000,
        enable: 0b1,
        opt_in: false,
    },
    // provokingVertexLast only (the second member needs transform feedback).
    ExtSpec {
        name: "provoking_vertex_last",
        exts: &[c"VK_EXT_provoking_vertex"],
        s_type: 1_000_254_000,
        enable: 0b1,
        opt_in: false,
    },
    ExtSpec {
        name: "image_view_min_lod",
        exts: &[c"VK_EXT_image_view_min_lod"],
        s_type: 1_000_391_000,
        enable: 0b1,
        opt_in: false,
    },
    // shaderImageInt64Atomics only (the sparse variant needs sparse residency).
    ExtSpec {
        name: "image_int64_atomics",
        exts: &[c"VK_EXT_shader_image_atomic_int64"],
        s_type: 1_000_234_000,
        enable: 0b1,
        opt_in: false,
    },
    ExtSpec {
        name: "workgroup_memory_explicit_layout",
        exts: &[c"VK_KHR_workgroup_memory_explicit_layout"],
        s_type: 1_000_336_000,
        enable: 0b1111,
        opt_in: false,
    },
    ExtSpec {
        name: "compute_shader_derivatives",
        exts: &[
            c"VK_KHR_compute_shader_derivatives",
            c"VK_NV_compute_shader_derivatives",
        ],
        s_type: 1_000_201_000,
        enable: 0b11,
        opt_in: false,
    },
    ExtSpec {
        name: "shader_clock",
        exts: &[c"VK_KHR_shader_clock"],
        s_type: 1_000_181_000,
        enable: 0b11,
        opt_in: false,
    },
    ExtSpec {
        name: "fragment_shader_barycentric",
        exts: &[c"VK_KHR_fragment_shader_barycentric"],
        s_type: 1_000_203_000,
        enable: 0b1,
        opt_in: false,
    },
    // taskShader + meshShader (multiview / shading-rate / queries need more features).
    ExtSpec {
        name: "mesh_shader",
        exts: &[c"VK_EXT_mesh_shader"],
        s_type: 1_000_328_000,
        enable: 0b11,
        opt_in: false,
    },
    ExtSpec {
        name: "attachment_feedback_loop_layout",
        exts: &[c"VK_EXT_attachment_feedback_loop_layout"],
        s_type: 1_000_339_000,
        enable: 0b1,
        opt_in: false,
    },
    ExtSpec {
        name: "attachment_feedback_loop_dynamic_state",
        exts: &[c"VK_EXT_attachment_feedback_loop_dynamic_state"],
        s_type: 1_000_524_000,
        enable: 0b1,
        opt_in: false,
    },
    ExtSpec {
        name: "maintenance5",
        exts: &[c"VK_KHR_maintenance5"],
        s_type: 1_000_470_000,
        enable: 0b1,
        opt_in: false,
    },
    ExtSpec {
        name: "maintenance8",
        exts: &[c"VK_KHR_maintenance8"],
        s_type: 1_000_574_000,
        enable: 0b1,
        opt_in: false,
    },
    // Opt-in (DeviceOptions::ray_query): host acceleration structures for ray-query modules
    // (needs VK_KHR_deferred_host_operations, enabled with it, and core bufferDeviceAddress).
    // accelerationStructure only (capture/replay, indirect builds and host commands stay off).
    ExtSpec {
        name: "acceleration_structure",
        exts: &[c"VK_KHR_acceleration_structure"],
        s_type: 1_000_150_013,
        enable: 0b1,
        opt_in: true,
    },
    ExtSpec {
        name: "ray_query",
        exts: &[c"VK_KHR_ray_query"],
        s_type: 1_000_348_013,
        enable: 0b1,
        opt_in: true,
    },
];

/// A feature struct of only `VkBool32` members (16 slots; the driver touches only its own).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RawFeatures {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub b: [vk::Bool32; 16],
}

/// Per spec: the extension to enable (if any) and the offered members.
#[derive(Clone)]
pub(crate) struct ExtProbe {
    pub ext: Option<&'static CStr>,
    pub offered: [vk::Bool32; 16],
}

impl ExtProbe {
    /// Whether the feature the spec is named after (member 0) is offered.
    pub fn available(&self) -> bool {
        self.ext.is_some() && self.offered[0] == vk::TRUE
    }
}

/// Queries every spec's struct the device has the extension for.
///
/// # Safety
/// `pd` must be a physical device of `instance`.
pub(crate) unsafe fn probe(
    instance: &ash::Instance,
    pd: vk::PhysicalDevice,
    has: &dyn Fn(&CStr) -> bool,
) -> Vec<ExtProbe> {
    let exts: Vec<Option<&'static CStr>> = EXT_FEATURES
        .iter()
        .map(|s| s.exts.iter().copied().find(|e| has(e)))
        .collect();
    let mut blocks: Vec<RawFeatures> = EXT_FEATURES
        .iter()
        .map(|s| RawFeatures {
            s_type: vk::StructureType::from_raw(s.s_type),
            p_next: std::ptr::null_mut(),
            b: [vk::FALSE; 16],
        })
        .collect();
    let idx: Vec<usize> = (0..blocks.len()).filter(|&i| exts[i].is_some()).collect();
    let mut f2 = vk::PhysicalDeviceFeatures2::default();
    link(&mut blocks, &idx, &mut f2.p_next);
    // SAFETY: caller contract for the handles; the chain consists of blocks that live in
    // `blocks` (not moved during the call), each with the sType of an extension the device
    // offers and room for every member the driver writes.
    unsafe { instance.get_physical_device_features2(pd, &mut f2) };
    blocks
        .iter()
        .zip(exts)
        .map(|(b, ext)| ExtProbe {
            ext,
            offered: if ext.is_some() { b.b } else { [vk::FALSE; 16] },
        })
        .collect()
}

/// Links `blocks[idx[0]] -> blocks[idx[1]] -> ... -> *head` and makes `*head` point at the
/// first; with no indices `*head` is unchanged.
fn link(blocks: &mut [RawFeatures], idx: &[usize], head: &mut *mut c_void) {
    for (k, &i) in idx.iter().enumerate().rev() {
        let next = if k + 1 < idx.len() {
            (&raw mut blocks[idx[k + 1]]).cast()
        } else {
            *head
        };
        blocks[i].p_next = next;
    }
    if let Some(&first) = idx.first() {
        *head = (&raw mut blocks[first]).cast();
    }
}

/// The blocks to chain into `VkDeviceCreateInfo` (offered members masked by `enable`) and the
/// extensions to enable. `blocks` must not move until the device is created.
pub(crate) fn enable_blocks(
    probes: &[ExtProbe],
    blocks: &mut Vec<RawFeatures>,
    exts: &mut Vec<*const std::ffi::c_char>,
    opt_in: bool,
) -> Vec<usize> {
    blocks.clear();
    let mut idx = Vec::new();
    for (s, p) in EXT_FEATURES.iter().zip(probes) {
        if s.opt_in && !opt_in {
            continue;
        }
        let mut b = [vk::FALSE; 16];
        for (i, v) in b.iter_mut().enumerate() {
            if s.enable & (1 << i) != 0 && p.offered[i] == vk::TRUE {
                *v = vk::TRUE;
            }
        }
        if let (Some(e), true) = (p.ext, b.contains(&vk::TRUE)) {
            exts.push(e.as_ptr());
            idx.push(blocks.len());
            blocks.push(RawFeatures {
                s_type: vk::StructureType::from_raw(s.s_type),
                p_next: std::ptr::null_mut(),
                b,
            });
        }
    }
    idx
}

/// Chains the enabled blocks in front of `*head` (see [`enable_blocks`]).
pub(crate) fn chain(blocks: &mut [RawFeatures], idx: &[usize], head: &mut *const c_void) {
    let mut h = head.cast_mut();
    link(blocks, idx, &mut h);
    *head = h.cast_const();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn link_order_and_tail() {
        let mut b = vec![
            RawFeatures {
                s_type: vk::StructureType::from_raw(1),
                p_next: std::ptr::null_mut(),
                b: [0; 16]
            };
            3
        ];
        let mut tail = 7usize;
        let mut head: *mut c_void = (&raw mut tail).cast();
        let old = head;
        link(&mut b, &[0, 2], &mut head);
        let p0: *mut c_void = (&raw mut b[0]).cast();
        let p2: *mut c_void = (&raw mut b[2]).cast();
        assert_eq!(head, p0);
        assert_eq!(b[0].p_next, p2);
        assert_eq!(b[2].p_next, old);
        assert!(b[1].p_next.is_null());
        let names: Vec<_> = EXT_FEATURES.iter().map(|s| s.name).collect();
        let mut d = names.clone();
        d.sort_unstable();
        d.dedup();
        assert_eq!(d.len(), names.len());
    }
}
