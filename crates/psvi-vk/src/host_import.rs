//! Guest memory the GPU reads in place: `VK_EXT_external_memory_host` imports a host range (a
//! guest mapping) as device memory, bound to a buffer the shaders address like any other. No
//! upload copy, no staging; the GPU reads the bytes over the bus when the work runs.
//!
//! Rules (Vulkan spec, `VkImportMemoryHostPointerInfoEXT`):
//! - pointer and size are multiples of `minImportedHostPointerAlignment`
//!   ([`crate::Limits::min_imported_host_pointer_alignment`]; 4 KiB on the RTX 2080 SUPER,
//!   driver 616.92, Windows);
//! - the memory types the range may be imported as come from
//!   `vkGetMemoryHostPointerPropertiesEXT` ([`host_pointer_type_bits`]); a host range the driver
//!   cannot pin (on some drivers: file-mapping views, protections it does not accept) fails
//!   there or at allocation, which is reported, never worked around;
//! - the range must stay mapped, at the same address, for as long as the import exists and
//!   any submitted work reads it ([`HostBuffer::import`]'s contract). The GPU sees CPU writes as
//!   they are when the work runs (host-coherent memory), not a copy taken at submission.
//!
//! What may be imported is the owner's decision: memory the GPU only reads (a GPU write would
//! land in guest memory) and whose CPU writes the GPU must see at execution time.

use std::sync::Arc;

use ash::vk;

use crate::context::{DeviceContext, DeviceShared};
use crate::error::{VkError, VkResultExt};
use crate::lifetime::Garbage;
use crate::memory::Buffer;

/// The handle type of an import of ordinary host memory.
pub const HANDLE_TYPE: vk::ExternalMemoryHandleTypeFlags =
    vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;

/// Why `[ptr, ptr + len)` cannot be imported with `alignment` (`None`: it can).
#[must_use]
pub fn import_range_error(ptr: u64, len: u64, alignment: u64) -> Option<&'static str> {
    if alignment == 0 {
        return Some("VK_EXT_external_memory_host not available");
    }
    if len == 0 {
        return Some("empty range");
    }
    if ptr == 0 {
        return Some("null pointer");
    }
    if !alignment.is_power_of_two() {
        return Some("alignment not a power of two");
    }
    if ptr % alignment != 0 {
        return Some("pointer not aligned to minImportedHostPointerAlignment");
    }
    if len % alignment != 0 {
        return Some("size not a multiple of minImportedHostPointerAlignment");
    }
    if ptr.checked_add(len).is_none() {
        return Some("range wraps");
    }
    None
}

/// The import alignment of the device, 0 when the extension is not enabled.
#[must_use]
pub fn import_alignment(ctx: &impl DeviceContext) -> u64 {
    let c = ctx.capabilities();
    if c.enabled.external_memory_host {
        c.limits.min_imported_host_pointer_alignment
    } else {
        0
    }
}

/// The memory types host pointer `ptr` may be imported as (`vkGetMemoryHostPointerPropertiesEXT`).
///
/// # Safety
/// `ptr` must point into memory of this process.
pub unsafe fn host_pointer_type_bits(ctx: &impl DeviceContext, ptr: u64) -> Result<u32, VkError> {
    let shared = ctx.shared();
    if !shared.caps.enabled.external_memory_host {
        return Err(VkError::Misuse("VK_EXT_external_memory_host not enabled"));
    }
    let f = ash::ext::external_memory_host::Device::new(&shared.instance, &shared.device);
    let mut props = vk::MemoryHostPointerPropertiesEXT::default();
    // SAFETY: valid device with the extension enabled; `ptr` is a host pointer of this process
    // (caller contract); `props` is a local out-struct.
    unsafe {
        (f.fp().get_memory_host_pointer_properties_ext)(
            shared.device.handle(),
            HANDLE_TYPE,
            ptr as *const std::ffi::c_void,
            &mut props,
        )
    }
    .result()
    .ctx("vkGetMemoryHostPointerPropertiesEXT")?;
    Ok(props.memory_type_bits)
}

/// Picks the memory type of an import: host-coherent preferred, then any allowed type.
#[must_use]
pub fn pick_type(type_bits: u32, types: &[vk::MemoryPropertyFlags]) -> Option<u32> {
    let allowed = |i: usize| type_bits & (1 << i) != 0;
    types
        .iter()
        .enumerate()
        .find(|(i, f)| allowed(*i) && f.contains(vk::MemoryPropertyFlags::HOST_COHERENT))
        .or_else(|| types.iter().enumerate().find(|(i, _)| allowed(*i)))
        .map(|(i, _)| i as u32)
}

/// A host range imported as device memory and bound to a buffer.
pub struct HostBuffer {
    buffer: Option<Buffer>,
    memory: vk::DeviceMemory,
    shared: Arc<DeviceShared>,
    host: u64,
    memory_type: u32,
}

impl HostBuffer {
    /// Imports `[ptr, ptr + len)` and binds it to a new buffer of `usage` (device address
    /// queried when `usage` has `SHADER_DEVICE_ADDRESS`).
    ///
    /// # Safety
    /// The range must be committed memory of this process and stay mapped at this address,
    /// unchanged in kind, until the buffer is dropped and no submitted work reads it any more
    /// (the drop defers destruction like every other object; the owner must not unmap earlier).
    pub unsafe fn import(
        ctx: &impl DeviceContext,
        name: &str,
        ptr: u64,
        len: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self, VkError> {
        let shared = ctx.shared();
        if let Some(why) = import_range_error(ptr, len, import_alignment(ctx)) {
            return Err(VkError::Misuse(why));
        }
        // SAFETY: caller contract.
        let bits = unsafe { host_pointer_type_bits(ctx, ptr) }?;
        // SAFETY: instance and physical device are valid for the device's lifetime.
        let mp = unsafe { shared.instance.get_physical_device_memory_properties(shared.physical) };
        let types: Vec<vk::MemoryPropertyFlags> =
            mp.memory_types_as_slice().iter().map(|t| t.property_flags).collect();
        let mut ext = vk::ExternalMemoryBufferCreateInfo::default().handle_types(HANDLE_TYPE);
        let ci = vk::BufferCreateInfo::default()
            .size(len)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut ext);
        // SAFETY: valid device; create info and chain are locals.
        let raw = unsafe { shared.device.create_buffer(&ci, None) }.ctx("vkCreateBuffer (host import)")?;
        // SAFETY: raw was just created on this device.
        let req = unsafe { shared.device.get_buffer_memory_requirements(raw) };
        let Some(memory_type) = pick_type(bits & req.memory_type_bits, &types) else {
            // SAFETY: unused buffer.
            unsafe { shared.device.destroy_buffer(raw, None) };
            return Err(VkError::Misuse("no memory type both the pointer and the buffer allow"));
        };
        let mut import = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(HANDLE_TYPE)
            .host_pointer(ptr as *mut std::ffi::c_void);
        let bda = usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut ai = vk::MemoryAllocateInfo::default()
            .allocation_size(len)
            .memory_type_index(memory_type)
            .push_next(&mut import);
        if bda {
            ai = ai.push_next(&mut flags);
        }
        // SAFETY: valid device; the import struct names a host range of this process that
        // satisfies the alignment (checked) and stays mapped (caller contract).
        let memory = match unsafe { shared.device.allocate_memory(&ai, None) } {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: unused buffer.
                unsafe { shared.device.destroy_buffer(raw, None) };
                return Err::<Self, _>(e).ctx("vkAllocateMemory (host import)");
            }
        };
        // SAFETY: the memory was imported for this buffer's size and an allowed type.
        if let Err(e) = unsafe { shared.device.bind_buffer_memory(raw, memory, 0) } {
            // SAFETY: unused objects.
            unsafe {
                shared.device.destroy_buffer(raw, None);
                shared.device.free_memory(memory, None);
            }
            return Err::<Self, _>(e).ctx("vkBindBufferMemory (host import)");
        }
        let address = bda.then(|| {
            let info = vk::BufferDeviceAddressInfo::default().buffer(raw);
            // SAFETY: bound buffer created with SHADER_DEVICE_ADDRESS usage.
            unsafe { shared.device.get_buffer_device_address(&info) }
        });
        shared.name(raw, name);
        Ok(Self {
            buffer: Some(Buffer::from_raw_unowned_memory(shared, raw, len, address)),
            memory,
            shared: Arc::clone(shared),
            host: ptr,
            memory_type,
        })
    }

    /// The buffer over the imported range (offset 0 = the host pointer).
    #[must_use]
    pub fn buffer(&self) -> &Buffer {
        self.buffer.as_ref().expect("buffer until drop")
    }

    #[must_use]
    pub fn host_address(&self) -> u64 {
        self.host
    }

    #[must_use]
    pub fn memory_type(&self) -> u32 {
        self.memory_type
    }

    /// Device address of host address `addr` inside the import.
    #[must_use]
    pub fn device_address_of(&self, addr: u64) -> Option<u64> {
        let b = self.buffer();
        let off = addr.checked_sub(self.host)?;
        (off < b.size()).then_some(b.device_address()? + off)
    }
}

impl Drop for HostBuffer {
    fn drop(&mut self) {
        // The buffer first, then its memory (both deferred past the work that may use them).
        drop(self.buffer.take());
        self.shared.retire(Garbage::Memory(self.memory));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn import_ranges() {
        assert_eq!(import_range_error(0x1000, 0x1000, 0x1000), None);
        assert_eq!(import_range_error(0x7_0000_0000, 64 << 20, 0x1000), None);
        assert!(import_range_error(0x1000, 0x1000, 0).is_some());
        assert!(import_range_error(0x1800, 0x1000, 0x1000).is_some());
        assert!(import_range_error(0x1000, 0x1800, 0x1000).is_some());
        assert!(import_range_error(0x1000, 0, 0x1000).is_some());
        assert!(import_range_error(0, 0x1000, 0x1000).is_some());
        assert!(import_range_error(0x1000, 0x1000, 0x1800).is_some());
        assert!(import_range_error(u64::MAX - 0xfff, 0x2000, 0x1000).is_some());
    }

    #[test]
    fn coherent_types_first() {
        use vk::MemoryPropertyFlags as F;
        // The RTX 2080 SUPER's types (vulkaninfo, driver 616.92).
        let t = [
            F::empty(),
            F::DEVICE_LOCAL,
            F::DEVICE_LOCAL,
            F::HOST_VISIBLE | F::HOST_COHERENT,
            F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED,
            F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT,
        ];
        assert_eq!(pick_type(0b11_1111, &t), Some(3));
        assert_eq!(pick_type(0b01_0001, &t), Some(4));
        assert_eq!(pick_type(0b00_0011, &t), Some(0));
        assert_eq!(pick_type(0b01_0000, &t), Some(4));
        assert_eq!(pick_type(0, &t), None);
    }
}
