//! Buffers on `gpu-allocator`, and the mirror buffer for class-A uploads (ARCHITECTURE §7).

use std::sync::Arc;

use ash::vk;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme};

use crate::context::{Context, DeviceContext, DeviceShared};
use crate::error::{VkError, VkResultExt};
use crate::indirect::check_buffer_range;
use crate::lifetime::Garbage;

/// Where a buffer lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryClass {
    /// Device-local, not mapped.
    GpuOnly,
    /// Host-visible, persistently mapped, written by the CPU (device-local if the heap allows).
    Upload,
    /// Host-visible, persistently mapped, read by the CPU (cached if available).
    Readback,
    /// As [`Self::Upload`], but in system RAM: a host-visible type of a heap that is not
    /// device-local, so the buffer takes no VRAM (staging written once by the CPU and read once
    /// by a copy, or data the GPU may read over the bus). `Upload` prefers device-local
    /// host-visible memory, which with Resizable BAR is the whole VRAM heap (NVIDIA type 4).
    /// Without such a type (UMA) the same choice as `Upload`.
    UploadSystem,
}

/// Memory types of `mp` that live in a heap that is not device-local (system RAM on a discrete
/// card) and have every flag of `need`, as a type-bit mask.
#[must_use]
pub fn system_ram_types(
    mp: &vk::PhysicalDeviceMemoryProperties,
    need: vk::MemoryPropertyFlags,
) -> u32 {
    let heaps = mp.memory_heaps_as_slice();
    mp.memory_types_as_slice()
        .iter()
        .enumerate()
        .take(32)
        .filter(|(_, t)| {
            t.property_flags.contains(need)
                && heaps
                    .get(t.heap_index as usize)
                    .is_some_and(|h| !h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        })
        .fold(0, |m, (i, _)| m | (1 << i))
}

/// Memory type for an optimal-tiling image allocated outside the allocator (raw
/// `vkAllocateMemory`): the first type of `type_bits` that is device-local, the lowest allowed
/// type when none is (software devices, where every type works). The lowest allowed bit alone
/// is not device-local everywhere: NVIDIA lists its plain system-RAM type (heap 1, no property
/// flags) as type 0 and allows optimal images in it. `types`: [`Context::memory_type_flags`].
#[must_use]
pub fn device_local_type_index(type_bits: u32, types: &[vk::MemoryPropertyFlags]) -> u32 {
    types
        .iter()
        .enumerate()
        .take(32)
        .find(|(i, f)| {
            type_bits & (1 << i) != 0 && f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        })
        .map_or(type_bits.trailing_zeros(), |(i, _)| i as u32)
}

/// How to create a buffer.
#[derive(Debug, Clone)]
pub struct BufferDesc<'a> {
    pub name: &'a str,
    pub size: u64,
    pub usage: vk::BufferUsageFlags,
    pub class: MemoryClass,
}

/// A buffer with its memory. Destruction is deferred until no recorded or in-flight work can
/// use it ([`crate::lifetime`]).
pub struct Buffer {
    shared: Arc<DeviceShared>,
    raw: vk::Buffer,
    alloc: Option<Allocation>,
    size: u64,
    address: Option<u64>,
    coherent: bool,
}

impl Buffer {
    /// Creates a buffer. `SHADER_DEVICE_ADDRESS` usage gets its device address queried.
    pub fn new(ctx: &impl DeviceContext, desc: &BufferDesc<'_>) -> Result<Self, VkError> {
        Self::create(ctx.shared(), desc)
    }

    pub(crate) fn create(
        shared: &Arc<DeviceShared>,
        desc: &BufferDesc<'_>,
    ) -> Result<Self, VkError> {
        if desc.size == 0 {
            return Err(VkError::Misuse("zero-sized buffer"));
        }
        let ci = vk::BufferCreateInfo::default()
            .size(desc.size)
            .usage(desc.usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: valid device; create info is a local.
        let raw = unsafe { shared.device.create_buffer(&ci, None) }.ctx("vkCreateBuffer")?;
        // SAFETY: raw was just created on this device.
        let mut req = unsafe { shared.device.get_buffer_memory_requirements(raw) };
        let location = match desc.class {
            MemoryClass::GpuOnly => MemoryLocation::GpuOnly,
            MemoryClass::Upload => MemoryLocation::CpuToGpu,
            MemoryClass::Readback => MemoryLocation::GpuToCpu,
            MemoryClass::UploadSystem => {
                // SAFETY: instance and physical device are valid for the device's lifetime.
                let mp = unsafe {
                    shared
                        .instance
                        .get_physical_device_memory_properties(shared.physical)
                };
                let sys = system_ram_types(
                    &mp,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                );
                if req.memory_type_bits & sys != 0 {
                    req.memory_type_bits &= sys;
                }
                MemoryLocation::CpuToGpu
            }
        };
        let alloc = shared.lock_allocator().allocate(&AllocationCreateDesc {
            name: desc.name,
            requirements: req,
            location,
            linear: true,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        });
        let alloc = match alloc {
            Ok(a) => a,
            Err(e) => {
                // SAFETY: unused buffer.
                unsafe { shared.device.destroy_buffer(raw, None) };
                return Err(VkError::Allocation(e.to_string()));
            }
        };
        // SAFETY: allocation satisfies `req`; memory and offset come from the allocator.
        let bound = unsafe {
            shared
                .device
                .bind_buffer_memory(raw, alloc.memory(), alloc.offset())
        };
        let coherent = alloc
            .memory_properties()
            .contains(vk::MemoryPropertyFlags::HOST_COHERENT);
        let mut buf = Self {
            shared: Arc::clone(shared),
            raw,
            alloc: Some(alloc),
            size: desc.size,
            address: None,
            coherent,
        };
        bound.ctx("vkBindBufferMemory")?;
        if desc
            .usage
            .contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
        {
            let info = vk::BufferDeviceAddressInfo::default().buffer(raw);
            // SAFETY: buffer bound to memory and created with SHADER_DEVICE_ADDRESS usage.
            buf.address = Some(unsafe { shared.device.get_buffer_device_address(&info) });
        }
        shared.name(raw, desc.name);
        Ok(buf)
    }

    /// A buffer bound to memory its owner manages (a host import, [`crate::host_import`]): the
    /// drop retires the buffer only.
    pub(crate) fn from_raw_unowned_memory(
        shared: &Arc<DeviceShared>,
        raw: vk::Buffer,
        size: u64,
        address: Option<u64>,
    ) -> Self {
        Self {
            shared: Arc::clone(shared),
            raw,
            alloc: None,
            size,
            address,
            coherent: true,
        }
    }

    #[inline]
    #[must_use]
    pub fn raw(&self) -> vk::Buffer {
        self.raw
    }
    #[inline]
    #[must_use]
    pub fn size(&self) -> u64 {
        self.size
    }
    /// Device address (only for buffers created with `SHADER_DEVICE_ADDRESS`).
    #[must_use]
    pub fn device_address(&self) -> Option<u64> {
        self.address
    }
    /// Whether the buffer is host-mapped.
    #[must_use]
    pub fn is_mapped(&self) -> bool {
        self.alloc
            .as_ref()
            .is_some_and(|a| a.mapped_slice().is_some())
    }

    /// Writes bytes at `offset` through the persistent mapping (flushes non-coherent memory).
    pub fn write(&mut self, offset: u64, bytes: &[u8]) -> Result<(), VkError> {
        check_buffer_range("buffer write", offset, bytes.len() as u64, self.size)?;
        let slice = self
            .alloc
            .as_mut()
            .and_then(Allocation::mapped_slice_mut)
            .ok_or(VkError::Misuse("buffer is not host-mapped"))?;
        let o = offset as usize;
        slice[o..o + bytes.len()].copy_from_slice(bytes);
        if !self.coherent {
            self.flush(offset, bytes.len() as u64)?;
        }
        Ok(())
    }

    /// Reads bytes at `offset` through the persistent mapping (invalidates non-coherent memory).
    pub fn read(&self, offset: u64, len: u64) -> Result<Vec<u8>, VkError> {
        check_buffer_range("buffer read", offset, len, self.size)?;
        if !self.coherent {
            self.invalidate(offset, len)?;
        }
        let slice = self
            .alloc
            .as_ref()
            .and_then(Allocation::mapped_slice)
            .ok_or(VkError::Misuse("buffer is not host-mapped"))?;
        let o = offset as usize;
        Ok(slice[o..o + len as usize].to_vec())
    }

    /// Mutable mapped bytes `[offset, offset + len)` (bounds-checked). Writes through the
    /// slice must be followed by [`Buffer::flush_range`] on non-coherent memory.
    pub fn mapped_mut(&mut self, offset: u64, len: u64) -> Result<&mut [u8], VkError> {
        check_buffer_range("buffer mapping", offset, len, self.size)?;
        let slice = self
            .alloc
            .as_mut()
            .and_then(Allocation::mapped_slice_mut)
            .ok_or(VkError::Misuse("buffer is not host-mapped"))?;
        let o = offset as usize;
        slice
            .get_mut(o..o + len as usize)
            .ok_or(VkError::Misuse("mapping shorter than the buffer"))
    }

    /// Mapped bytes for reading (invalidated first on non-coherent memory).
    pub fn mapped(&self, offset: u64, len: u64) -> Result<&[u8], VkError> {
        check_buffer_range("buffer mapping", offset, len, self.size)?;
        if !self.coherent {
            self.invalidate(offset, len)?;
        }
        let slice = self
            .alloc
            .as_ref()
            .and_then(Allocation::mapped_slice)
            .ok_or(VkError::Misuse("buffer is not host-mapped"))?;
        let o = offset as usize;
        slice
            .get(o..o + len as usize)
            .ok_or(VkError::Misuse("mapping shorter than the buffer"))
    }

    /// Makes CPU writes to `[offset, offset + len)` visible to the device (no-op on coherent
    /// memory).
    pub fn flush_range(&self, offset: u64, len: u64) -> Result<(), VkError> {
        check_buffer_range("buffer flush", offset, len, self.size)?;
        if self.coherent {
            return Ok(());
        }
        self.flush(offset, len)
    }

    /// Whether the mapping is host-coherent (no flushes needed).
    #[must_use]
    pub fn is_coherent(&self) -> bool {
        self.coherent
    }

    fn atom_range(&self, offset: u64, len: u64) -> Option<vk::MappedMemoryRange<'static>> {
        let a = self.alloc.as_ref()?;
        let atom = self.shared.caps.limits.non_coherent_atom_size.max(1);
        let start = (a.offset() + offset) / atom * atom;
        let end = (a.offset() + offset + len).div_ceil(atom) * atom;
        // SAFETY: memory() only reads the handle.
        let mem = unsafe { a.memory() };
        Some(
            vk::MappedMemoryRange::default()
                .memory(mem)
                .offset(start)
                .size(end - start),
        )
    }

    fn flush(&self, offset: u64, len: u64) -> Result<(), VkError> {
        let Some(r) = self.atom_range(offset, len) else {
            return Ok(());
        };
        // SAFETY: range lies within the mapped allocation, aligned to the atom size.
        unsafe { self.shared.device.flush_mapped_memory_ranges(&[r]) }
            .ctx("vkFlushMappedMemoryRanges")
    }

    fn invalidate(&self, offset: u64, len: u64) -> Result<(), VkError> {
        let Some(r) = self.atom_range(offset, len) else {
            return Ok(());
        };
        // SAFETY: as flush.
        unsafe { self.shared.device.invalidate_mapped_memory_ranges(&[r]) }
            .ctx("vkInvalidateMappedMemoryRanges")
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        self.shared
            .retire(Garbage::Buffer(self.raw, self.alloc.take()));
    }
}

/// A fixed-size, persistently mapped buffer that mirrors a guest address range 1:1 by offset:
/// guest address `base + o` is buffer offset `o` and device address `device_base + o`.
/// One mapped write per released segment (ARCHITECTURE §7 class A); no staging copies.
pub struct MirrorBuffer {
    buf: Buffer,
    guest_base: u64,
    device_base: u64,
    bytes_written: u64,
}

impl MirrorBuffer {
    /// Usage of mirror buffers: storage, device address, indirect, vertex/index, transfer.
    pub const USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
        vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw()
            | vk::BufferUsageFlags::INDIRECT_BUFFER.as_raw()
            | vk::BufferUsageFlags::VERTEX_BUFFER.as_raw()
            | vk::BufferUsageFlags::INDEX_BUFFER.as_raw()
            | vk::BufferUsageFlags::UNIFORM_BUFFER.as_raw()
            | vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
            | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
    );

    /// Mirrors guest range `[guest_base, guest_base + size)`.
    pub fn new(ctx: &Context, name: &str, guest_base: u64, size: u64) -> Result<Self, VkError> {
        if guest_base.checked_add(size).is_none() {
            return Err(VkError::Misuse("mirror range overflows the address space"));
        }
        let buf = Buffer::new(
            ctx,
            &BufferDesc {
                name,
                size,
                usage: Self::USAGE,
                class: MemoryClass::Upload,
            },
        )?;
        let device_base = buf
            .device_address()
            .ok_or(VkError::Unsupported("buffer device address".into()))?;
        if !buf.is_mapped() {
            return Err(VkError::Unsupported("host-mapped upload memory".into()));
        }
        Ok(Self {
            buf,
            guest_base,
            device_base,
            bytes_written: 0,
        })
    }

    fn offset_of(&self, guest_addr: u64, len: u64) -> Result<u64, VkError> {
        let off = guest_addr
            .checked_sub(self.guest_base)
            .ok_or(VkError::OutOfBounds {
                what: "mirror",
                offset: guest_addr,
                len,
                size: self.buf.size(),
            })?;
        check_buffer_range("mirror", off, len, self.buf.size())?;
        Ok(off)
    }

    /// Copies `bytes` to guest address `guest_addr` (bounds-checked).
    pub fn write(&mut self, guest_addr: u64, bytes: &[u8]) -> Result<(), VkError> {
        let off = self.offset_of(guest_addr, bytes.len() as u64)?;
        self.buf.write(off, bytes)?;
        self.bytes_written += bytes.len() as u64;
        Ok(())
    }

    /// Publishes `len` bytes at `guest_addr` by letting `fill` write straight into the mapping
    /// (no scratch copy). The range is bounds-checked before `fill` runs and flushed after it
    /// on non-coherent memory. `fill`'s result is returned.
    pub fn write_with<R>(
        &mut self,
        guest_addr: u64,
        len: u64,
        fill: impl FnOnce(&mut [u8]) -> R,
    ) -> Result<R, VkError> {
        let off = self.offset_of(guest_addr, len)?;
        let r = fill(self.buf.mapped_mut(off, len)?);
        self.buf.flush_range(off, len)?;
        self.bytes_written += len;
        Ok(r)
    }

    /// The mapped bytes of a guest range for direct writes (bounds-checked). On non-coherent
    /// memory call [`MirrorBuffer::flush`] afterwards; prefer [`MirrorBuffer::write_with`].
    pub fn mapped_mut(&mut self, guest_addr: u64, len: u64) -> Result<&mut [u8], VkError> {
        let off = self.offset_of(guest_addr, len)?;
        self.bytes_written += len;
        self.buf.mapped_mut(off, len)
    }

    /// Flushes a guest range written through [`MirrorBuffer::mapped_mut`].
    pub fn flush(&self, guest_addr: u64, len: u64) -> Result<(), VkError> {
        let off = self.offset_of(guest_addr, len)?;
        self.buf.flush_range(off, len)
    }

    /// The mapped bytes of a guest range for reading (bounds-checked, invalidated).
    pub fn mapped(&self, guest_addr: u64, len: u64) -> Result<&[u8], VkError> {
        let off = self.offset_of(guest_addr, len)?;
        self.buf.mapped(off, len)
    }

    /// Reads back bytes at a guest address (diagnostics, round-trip tests).
    pub fn read(&self, guest_addr: u64, len: u64) -> Result<Vec<u8>, VkError> {
        let off = self.offset_of(guest_addr, len)?;
        self.buf.read(off, len)
    }

    /// Device address of a guest address inside the mirror; `len` bytes must fit.
    pub fn device_address_of(&self, guest_addr: u64, len: u64) -> Result<u64, VkError> {
        Ok(self.device_base + self.offset_of(guest_addr, len)?)
    }

    /// Device address of the first byte.
    #[must_use]
    pub fn device_base(&self) -> u64 {
        self.device_base
    }
    /// First mirrored guest address.
    #[must_use]
    pub fn guest_base(&self) -> u64 {
        self.guest_base
    }
    /// Mirrored length.
    #[must_use]
    pub fn size(&self) -> u64 {
        self.buf.size()
    }
    /// Total bytes written so far (upload counter).
    #[must_use]
    pub fn bytes_written(&self) -> u64 {
        self.bytes_written
    }
    /// Buffer offset of a guest address (for indirect draws and copies).
    pub fn buffer_offset_of(&self, guest_addr: u64, len: u64) -> Result<u64, VkError> {
        self.offset_of(guest_addr, len)
    }
    /// The underlying buffer.
    #[must_use]
    pub fn buffer(&self) -> &Buffer {
        &self.buf
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk::MemoryPropertyFlags as F;

    /// RTX 4070 Ti / 5060 Ti (Windows, Resizable BAR): 0 system RAM (no flags), 1 VRAM,
    /// 2 and 3 host-visible system RAM, 4 host-visible VRAM.
    const NVIDIA: [F; 5] = [
        F::empty(),
        F::DEVICE_LOCAL,
        F::from_raw(F::HOST_VISIBLE.as_raw() | F::HOST_COHERENT.as_raw()),
        F::from_raw(F::HOST_VISIBLE.as_raw() | F::HOST_COHERENT.as_raw() | F::HOST_CACHED.as_raw()),
        F::from_raw(
            F::DEVICE_LOCAL.as_raw() | F::HOST_VISIBLE.as_raw() | F::HOST_COHERENT.as_raw(),
        ),
    ];
    /// RADV: 0 VRAM, 1 GTT, 2 host-visible VRAM, 3 cached GTT.
    const RADV: [F; 4] = [
        F::DEVICE_LOCAL,
        F::from_raw(F::HOST_VISIBLE.as_raw() | F::HOST_COHERENT.as_raw()),
        F::from_raw(
            F::DEVICE_LOCAL.as_raw() | F::HOST_VISIBLE.as_raw() | F::HOST_COHERENT.as_raw(),
        ),
        F::from_raw(F::HOST_VISIBLE.as_raw() | F::HOST_COHERENT.as_raw() | F::HOST_CACHED.as_raw()),
    ];

    fn props(
        types: &[(F, u32)],
        heaps: &[vk::MemoryHeapFlags],
    ) -> vk::PhysicalDeviceMemoryProperties {
        let mut mp = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: types.len() as u32,
            memory_heap_count: heaps.len() as u32,
            ..Default::default()
        };
        for (i, &(f, h)) in types.iter().enumerate() {
            mp.memory_types[i] = vk::MemoryType {
                property_flags: f,
                heap_index: h,
            };
        }
        for (i, &f) in heaps.iter().enumerate() {
            mp.memory_heaps[i] = vk::MemoryHeap {
                size: 1 << 30,
                flags: f,
            };
        }
        mp
    }

    #[test]
    fn system_ram_types_nvidia_radv_uma() {
        let hv = F::HOST_VISIBLE | F::HOST_COHERENT;
        let dl = vk::MemoryHeapFlags::DEVICE_LOCAL;
        let none = vk::MemoryHeapFlags::empty();
        let nv = props(
            &[
                (NVIDIA[0], 1),
                (NVIDIA[1], 0),
                (NVIDIA[2], 1),
                (NVIDIA[3], 1),
                (NVIDIA[4], 0),
            ],
            &[dl, none],
        );
        // Host-visible system RAM: types 2 and 3, not the BAR-mapped VRAM type 4.
        assert_eq!(system_ram_types(&nv, hv), 0b01100);
        assert_eq!(system_ram_types(&nv, F::empty()), 0b01101);
        let radv = props(
            &[(RADV[0], 0), (RADV[1], 1), (RADV[2], 0), (RADV[3], 1)],
            &[dl, none],
        );
        assert_eq!(system_ram_types(&radv, hv), 0b1010);
        // UMA: every heap device-local, nothing qualifies (UploadSystem keeps Upload's choice).
        let uma = props(&[(F::from_raw(0xf), 0)], &[dl]);
        assert_eq!(system_ram_types(&uma, hv), 0);
    }

    #[test]
    fn device_local_type_skips_nvidia_system_ram_type_0() {
        assert_eq!(device_local_type_index(0b00011, &NVIDIA), 1);
        assert_eq!(device_local_type_index(0b10011, &NVIDIA), 1);
        // Only system RAM allowed: the lowest allowed type, as before.
        assert_eq!(device_local_type_index(0b00001, &NVIDIA), 0);
    }

    #[test]
    fn device_local_type_unchanged_where_the_lowest_type_is_device_local() {
        assert_eq!(device_local_type_index(0b1111, &RADV), 0);
        assert_eq!(device_local_type_index(0b1110, &RADV), 2);
        // lavapipe: one type with every flag.
        let lvp = [F::from_raw(0xf)];
        assert_eq!(device_local_type_index(0b1, &lvp), 0);
        // No property list: the lowest allowed bit.
        assert_eq!(device_local_type_index(0b100, &[]), 2);
    }
}
