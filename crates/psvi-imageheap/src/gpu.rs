//! The device side: set 1 (the bindless sampled-image array), the slot-word arena, element
//! descriptor writes, slot uploads and the lifetime of everything the GPU may still read.
//!
//! Reference: `ImageHeap::ImageHeap` (imageHeap.cpp:283-316, set layout and pool),
//! `Rebind`/`WriteDescriptors` (`:1157-1218`), `Commit` (`:1222-1320`).
//!
//! Flow per batch `b` (see [`crate`] docs):
//! 1. resolve thread: walks acquire from the [`Mirror`]; [`Mirror::finish_batch`] gives packet
//!    `b`; [`GpuHeap::prepare`] resolves its new elements through a [`TextureSource`] and writes
//!    their descriptors (host side, legal while earlier batches are pending: fresh indices);
//! 2. record side: [`GpuHeap::record`] at the head of batch `b`'s first command buffer copies the
//!    packet's slot words into the arena (ordered after every earlier batch's reads), then each
//!    pass binds set 1 once ([`GpuHeap::bind`]);
//! 3. completion: [`GpuHeap::gpu_completed`] (the GPU finished batch `b`) nulls and releases the
//!    elements and slot ranges batch `b` retired, then lets the mirror recycle them.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Instant;

use psvi_vk::{
    BindingDesc, Buffer, BufferDesc, Context, Descriptor, DescriptorPool, DescriptorSet,
    DescriptorSetLayout, MemoryClass, MemoryDependency, Pin, Recorder, SetLayoutKind, vk,
};

use crate::Error;
use crate::arena::SlotArena;
use crate::mirror::{CAPACITY, Mirror, NewElement, Packet, TextureInfo};
use crate::vkx;

/// The view an element resolved to.
pub enum ElementView {
    /// A view created outside `psvi-vk` (the texture cache's); kept alive by `Resolved::keep`.
    Raw(vk::ImageView),
    /// A wrapper view (kept alive by the heap holding the `Arc`).
    Wrapped(Arc<psvi_vk::ImageView>),
}

/// What a [`TextureSource`] returns for an element.
pub struct Resolved {
    pub view: ElementView,
    pub layout: vk::ImageLayout,
    /// Keeps the view and its image alive while the heap may select it.
    pub keep: Option<Pin>,
    /// Guest range and device bytes (invalidation events, statistics).
    pub texture: TextureInfo,
}

/// Creates (or finds) the image view of an element: the texture of `e.key.dwords` seen through
/// the root's dimension (`TextureViewInfo`, descriptors.cpp:378-433: 3D -> 3D view; 1D/2D/MSAA
/// -> 2D view of layer BASE_ARRAY; arrays and cubes -> 2D-array view from BASE_ARRAY), levels
/// BASE_LEVEL..LAST_LEVEL, the T#'s component swizzle, the depth view format for depth-compare
/// roots of depth formats, the sampled view format (sRGB decode) and no skip-degamma.
/// `Err`: the element reads as the null image (counted); [`Unresolved::Later`] elements are
/// retried by [`GpuHeap::retry_unresolved`].
///
/// Before resolving, the source must honour `Packet::reread` (descriptor changes at the same
/// address: re-read those textures' bytes) and the invalidations it was told through the
/// mirror's events, so a key never maps to an image read before its bytes changed.
pub trait TextureSource {
    fn resolve(&self, e: &NewElement) -> Result<Resolved, Unresolved>;
}

/// Why an element has no texture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Unresolved {
    /// Cannot be represented (format, view): stays null until its descriptor changes.
    Permanent(String),
    /// Not available now (memory not mapped yet, another extent holds the address): retried.
    Later(String),
}

/// Heap configuration.
#[derive(Clone, Copy, Debug)]
pub struct HeapConfig {
    /// Bindless array length (0: the device maximum up to 2^18, as `ImageHeapCapacity`).
    pub capacity: u32,
    /// Bytes of the slot-word arena.
    pub arena_bytes: u64,
}

impl Default for HeapConfig {
    fn default() -> Self {
        Self {
            capacity: 0,
            arena_bytes: 64 << 20,
        }
    }
}

/// Device-side counters.
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuCounters {
    pub elements_written: u64,
    pub resolve_failures: u64,
    pub resolve_ns: u64,
    pub null_writes: u64,
    /// Device bytes of the textures the live elements hold (as the source reported them).
    pub texture_bytes: u64,
}

/// `ImageHeapCapacity` (imageHeap.cpp:274-281): the largest power of two the device's
/// update-after-bind limits allow, at most 2^18.
pub fn device_capacity(ctx: &Context) -> u32 {
    let l = &ctx.caps().limits;
    let limit = l
        .max_per_set_update_after_bind_sampled_images
        .min(l.max_per_stage_update_after_bind_sampled_images);
    if limit == 0 {
        0
    } else {
        CAPACITY.min(1 << (31 - limit.leading_zeros()))
    }
}

struct Live {
    keep: Option<Pin>,
    wrapped: Option<Arc<psvi_vk::ImageView>>,
    bytes: u64,
}

/// Set 1 and the slot arena.
pub struct GpuHeap {
    device: ash::Device,
    layout: Arc<DescriptorSetLayout>,
    _pool: DescriptorPool,
    set: DescriptorSet,
    arena: Buffer,
    capacity: u32,
    live: Vec<Option<Live>>,
    /// (batch, elements) released in that batch: nulled and dropped once it completed.
    retired: VecDeque<(u64, Vec<u32>)>,
    /// Elements that resolved to null for now (`Unresolved::Later`).
    later: Vec<u32>,
    pub counters: GpuCounters,
    uploads: std::sync::atomic::AtomicU64,
    upload_bytes: std::sync::atomic::AtomicU64,
}

impl GpuHeap {
    /// Creates set 1 and the arena. Returns the heap and the [`SlotArena`] for the mirror
    /// (`Mirror::new(classifier, Box::new(arena), heap.capacity())`).
    pub fn new(ctx: &Context, cfg: HeapConfig) -> Result<(Self, SlotArena), Error> {
        let f = ctx.features();
        if !f.null_descriptor
            || !f.sampled_image_update_after_bind
            || !f.descriptor_binding_partially_bound
            || !f.buffer_device_address
        {
            return Err(Error::Unsupported(
                "image heap needs nullDescriptor, sampled-image update-after-bind, partially bound bindings and buffer device addresses",
            ));
        }
        let max = device_capacity(ctx);
        let capacity = if cfg.capacity == 0 {
            max
        } else {
            cfg.capacity.min(max)
        };
        if capacity == 0 {
            return Err(Error::Unsupported("no update-after-bind sampled images"));
        }
        let vkerr = |e: psvi_vk::VkError| Error::Vulkan(e.to_string());
        let layout = Arc::new(
            DescriptorSetLayout::new(
                ctx,
                "imageheap.set1",
                SetLayoutKind::UpdateAfterBind,
                &[BindingDesc::new(
                    0,
                    vk::DescriptorType::SAMPLED_IMAGE,
                    vk::ShaderStageFlags::ALL,
                )
                .bindless(capacity)],
            )
            .map_err(vkerr)?,
        );
        let pool = DescriptorPool::new(
            ctx,
            "imageheap.pool",
            1,
            &[vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: capacity,
            }],
            true,
        )
        .map_err(vkerr)?;
        let set = pool.allocate(&layout, None).map_err(vkerr)?;
        let arena = Buffer::new(
            ctx,
            &BufferDesc {
                name: "imageheap.slots",
                size: cfg.arena_bytes.max(4096),
                usage: vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                class: MemoryClass::GpuOnly,
            },
        )
        .map_err(vkerr)?;
        let base = arena
            .device_address()
            .ok_or(Error::Unsupported("slot arena has no device address"))?;
        let slots = SlotArena::new(base, arena.size());
        let heap = Self {
            device: ctx.raw_device().clone(),
            layout,
            _pool: pool,
            set,
            arena,
            capacity,
            live: Vec::new(),
            retired: VecDeque::new(),
            later: Vec::new(),
            counters: GpuCounters::default(),
            uploads: Default::default(),
            upload_bytes: Default::default(),
        };
        // Element 0 stays the null image (imageHeap.cpp:290-292).
        vkx::write_elements(
            &heap.device,
            heap.set.raw(),
            &[(
                0,
                vk::ImageView::null(),
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            )],
        );
        Ok((heap, slots))
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// The set layout (identical to `psvi-pipeline`'s `image_heap_layout`, hence compatible).
    pub fn layout(&self) -> &Arc<DescriptorSetLayout> {
        &self.layout
    }

    /// Set 1, for binding.
    pub fn set(&self) -> &DescriptorSet {
        &self.set
    }

    /// The arena holding every view's slot words.
    pub fn arena(&self) -> &Buffer {
        &self.arena
    }

    /// Resolve thread, after `Mirror::finish_batch`: resolves the packet's new elements, writes
    /// their descriptors and tells the mirror their guest ranges.
    pub fn prepare(&mut self, packet: &Packet, mirror: &mut Mirror, src: &dyn TextureSource) {
        let t = Instant::now();
        let mut raw: Vec<vkx::ElementWrite> = Vec::new();
        let mut wrapped: Vec<(u32, Arc<psvi_vk::ImageView>, vk::ImageLayout)> = Vec::new();
        for e in &packet.new_elements {
            if e.index == 0 || e.index >= self.capacity {
                continue;
            }
            let i = e.index as usize;
            if self.live.len() <= i {
                self.live.resize_with(i + 1, || None);
            }
            match src.resolve(e) {
                Ok(r) => {
                    let bytes = r.texture.bytes;
                    mirror.set_texture(e.index, Some(r.texture));
                    let w = match r.view {
                        ElementView::Raw(v) => {
                            raw.push((e.index, v, r.layout));
                            None
                        }
                        ElementView::Wrapped(v) => {
                            wrapped.push((e.index, Arc::clone(&v), r.layout));
                            Some(v)
                        }
                    };
                    if let Some(old) = self.live[i].take() {
                        self.counters.texture_bytes -= old.bytes.min(self.counters.texture_bytes);
                    }
                    self.counters.texture_bytes += bytes;
                    self.live[i] = Some(Live {
                        keep: r.keep,
                        wrapped: w,
                        bytes,
                    });
                }
                Err(why) => {
                    self.counters.resolve_failures += 1;
                    if matches!(why, Unresolved::Later(_)) {
                        self.later.push(e.index);
                    }
                    mirror.set_texture(e.index, None);
                    raw.push((
                        e.index,
                        vk::ImageView::null(),
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    ));
                    self.live[i] = None;
                }
            }
        }
        self.counters.elements_written += (raw.len() + wrapped.len()) as u64;
        vkx::write_elements(&self.device, self.set.raw(), &raw);
        if !wrapped.is_empty() {
            let ds: Vec<Descriptor<'_>> = wrapped
                .iter()
                .map(|(i, v, l)| Descriptor::sampled(0, v, *l).at(*i))
                .collect();
            if self.set.write(&ds).is_err() {
                self.counters.resolve_failures += ds.len() as u64;
            }
        }
        if !packet.released.is_empty() {
            self.retired
                .push_back((packet.batch, packet.released.clone()));
        }
        self.counters.resolve_ns += t.elapsed().as_nanos() as u64;
    }

    /// Record side, at the head of batch `packet.batch` (outside rendering): copies the slot
    /// words into the arena, ordered after every earlier read of the arena and before every
    /// later shader read. Returns the bytes uploaded.
    pub fn record(
        &self,
        ctx: &Context,
        packet: &Packet,
        rec: &mut Recorder<'_>,
    ) -> Result<u64, Error> {
        let bytes = packet.upload_bytes();
        if bytes == 0 {
            return Ok(0);
        }
        let vkerr = |e: psvi_vk::VkError| Error::Vulkan(e.to_string());
        let mut staging = Buffer::new(
            ctx,
            &BufferDesc {
                name: "imageheap.staging",
                size: bytes,
                usage: vk::BufferUsageFlags::TRANSFER_SRC,
                class: MemoryClass::Upload,
            },
        )
        .map_err(vkerr)?;
        let mut off = 0u64;
        let mut copies = Vec::with_capacity(packet.uploads.len());
        for u in &packet.uploads {
            let n = u.words.len() as u64 * 4;
            let mut b = Vec::with_capacity(n as usize);
            for w in &u.words {
                b.extend_from_slice(&w.to_le_bytes());
            }
            staging.write(off, &b).map_err(vkerr)?;
            let dst = u
                .address
                .checked_sub(self.arena.device_address().unwrap_or(0))
                .ok_or(Error::Misuse("slot upload outside the arena"))?
                + u64::from(u.offset_words) * 4;
            copies.push((off, dst, n));
            off += n;
        }
        // Earlier batches' shader reads of the arena finish before the copies overwrite it.
        rec.memory_barrier(MemoryDependency {
            src_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
            src_access: vk::AccessFlags2::NONE,
            dst_stage: vk::PipelineStageFlags2::COPY,
            dst_access: vk::AccessFlags2::TRANSFER_WRITE,
        });
        for (s, d, n) in copies {
            rec.copy_buffer(&staging, s, &self.arena, d, n)
                .map_err(vkerr)?;
        }
        rec.memory_barrier(MemoryDependency {
            src_stage: vk::PipelineStageFlags2::COPY,
            src_access: vk::AccessFlags2::TRANSFER_WRITE,
            dst_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
            dst_access: vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_READ,
        });
        rec.pin(Arc::new(staging));
        self.uploads.fetch_add(
            packet.uploads.len() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        self.upload_bytes
            .fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        Ok(bytes)
    }

    /// Binds set 1 into a pipeline layout created elsewhere (once per pass and bind point).
    pub fn bind(
        &self,
        rec: &mut Recorder<'_>,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
    ) {
        vkx::bind_set(
            &self.device,
            rec.raw(),
            bind_point,
            layout,
            crate::SET_INDEX,
            self.set.raw(),
        );
    }

    /// The GPU completed every batch up to `batch`: elements and slot ranges those batches
    /// retired are nulled and released, then the mirror may recycle them.
    pub fn gpu_completed(&mut self, batch: u64, mirror: &mut Mirror) {
        let mut writes: Vec<vkx::ElementWrite> = Vec::new();
        while let Some((b, _)) = self.retired.front() {
            if *b > batch {
                break;
            }
            let Some((_, released)) = self.retired.pop_front() else {
                break;
            };
            for i in released {
                if let Some(slot) = self.live.get_mut(i as usize)
                    && let Some(old) = slot.take()
                {
                    self.counters.texture_bytes -= old.bytes.min(self.counters.texture_bytes);
                    drop(old.keep);
                    drop(old.wrapped);
                }
                writes.push((
                    i,
                    vk::ImageView::null(),
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                ));
            }
        }
        self.counters.null_writes += writes.len() as u64;
        vkx::write_elements(&self.device, self.set.raw(), &writes);
        mirror.gpu_completed(batch);
    }

    /// Frame boundary (resolve thread): elements that resolved to null for now get another
    /// chance. Their descriptors are never rewritten in place (pending batches select them):
    /// the mirror moves their slots to fresh elements, which the next packet resolves again
    /// (the reference retries "held" elements, imageHeap.cpp:1111-1150). At most `limit`.
    pub fn retry_unresolved(&mut self, mirror: &mut Mirror, limit: usize) -> usize {
        let n = self.later.len().min(limit);
        let retry: Vec<u32> = self.later.drain(..n).collect();
        for &i in &retry {
            if mirror
                .elements()
                .get(i as usize)
                .is_some_and(|e| e.refs != 0)
            {
                mirror.element_changed(i);
            }
        }
        retry.len()
    }

    /// (slot uploads, bytes) recorded so far.
    pub fn upload_counters(&self) -> (u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        (self.uploads.load(Relaxed), self.upload_bytes.load(Relaxed))
    }

    /// Live elements holding a texture.
    pub fn live_elements(&self) -> usize {
        self.live.iter().filter(|l| l.is_some()).count()
    }
}
