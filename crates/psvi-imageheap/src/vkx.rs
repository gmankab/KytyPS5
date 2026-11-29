//! Raw Vulkan calls `psvi-vk` does not offer yet (requested there): descriptor writes of image
//! views created outside the wrapper (the texture cache's views) and binding set 1 into a
//! pipeline layout the wrapper did not create (the translated pipelines' layouts).
//!
//! # Safety contract (every `unsafe` block below)
//! - `device` is the device the set, views and layouts were created on.
//! - Descriptor writes go to an update-after-bind, partially bound array: writing an element that
//!   no pending command buffer selects is allowed while the set is bound (`UPDATE_UNUSED_WHILE_
//!   PENDING`). The heap guarantees that: written elements are fresh indices or indices whose
//!   last selecting batch the GPU completed. Host access to the set is serialised by the caller
//!   (one heap writer).
//! - Views written are kept alive by the heap until the GPU completed the last batch that could
//!   select them (or are null handles; the device has `nullDescriptor`).

use ash::vk;

/// One element write: array index, view (null = null descriptor), layout.
pub type ElementWrite = (u32, vk::ImageView, vk::ImageLayout);

/// Writes elements of binding 0 of `set` (sampled images).
pub fn write_elements(device: &ash::Device, set: vk::DescriptorSet, writes: &[ElementWrite]) {
    if writes.is_empty() {
        return;
    }
    let infos: Vec<[vk::DescriptorImageInfo; 1]> = writes
        .iter()
        .map(|&(_, view, layout)| {
            [vk::DescriptorImageInfo {
                sampler: vk::Sampler::null(),
                image_view: view,
                image_layout: layout,
            }]
        })
        .collect();
    let ws: Vec<vk::WriteDescriptorSet<'_>> = writes
        .iter()
        .zip(&infos)
        .map(|(&(index, _, _), info)| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .dst_array_element(index)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(info)
        })
        .collect();
    // SAFETY: module contract; `ws` and `infos` live for the call; indices were checked against
    // the binding's count by the caller.
    unsafe { device.update_descriptor_sets(&ws, &[]) };
}

/// Binds `set` as set `index` of `layout` on `cb`.
pub fn bind_set(
    device: &ash::Device,
    cb: vk::CommandBuffer,
    bind_point: vk::PipelineBindPoint,
    layout: vk::PipelineLayout,
    index: u32,
    set: vk::DescriptorSet,
) {
    // SAFETY: module contract; `cb` is recording (the caller's recorder) and `layout` declares a
    // set `index` compatible with the heap layout (identically defined).
    unsafe { device.cmd_bind_descriptor_sets(cb, bind_point, layout, index, &[set], &[]) };
}
