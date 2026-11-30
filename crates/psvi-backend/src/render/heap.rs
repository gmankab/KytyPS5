//! Image heap in the shared renderer.
//!
//! The heap's mirror (CPU half, `psvi-imageheap-core`) and its set 1 / slot-word arena (GPU half,
//! `psvi-imageheap`) belong to the host: both link the translator, which must not live in the
//! reloadable backend. The renderer owns what the heap shows:
//!
//! - CPU half ([`HeapCpu`], in [`super::Lowering`]): residency. Every element key the host
//!   hands over ([`super::Lowering::heap_admit`]) gets a texture of the persistent heap table
//!   (a render target's image, or a deferred upload of a seed image or guest memory, only the
//!   resident levels from BASE_LEVEL + MIN_LOD up) under a byte budget, ranked render targets
//!   first, then textures some op binds directly, then table order; the rest reads null and is
//!   counted. The rule is the offline harness's.
//! - device half ([`HeapDevice`], in [`super::DeviceHalf`]): creates the heap images and views,
//!   uploads deferred contents in bounded chunks (own submits, waited, logged before submit),
//!   then lets the host write the element descriptors and slot words of the unit's packets
//!   ([`HeapHost::before_unit`]) and binds set 1 for heap pipelines.
//!
//! Heap ops declare a sampled read of every render target the heap shows (the plan orders and
//! transitions them), except targets the op itself writes.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ash::vk;
use psvi_record::aspect;
use psvi_record::bind::GuestRead;
use psvi_record::upload::Arena;
use psvi_vk::{Buffer, BufferDesc, Context, Image, ImageView, MemoryClass};

use super::tex::{Deferred, Region, Retired, Seeds, TargetRef, TexImage, TexSource, Textures};

/// Identity of a bindless element (`ImageHeap::Key`): descriptor dwords as the root reads them,
/// root dimension, r128, depth view. Plain data mirror of `psvi_imageheap::ElementKey`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HeapKey {
    pub dwords: [u32; 8],
    pub dimension: u8,
    pub r128: bool,
    pub depth_view: bool,
}

impl HeapKey {
    /// Guest address of the texture (T# BASE).
    pub fn address(&self) -> u64 {
        (u64::from(self.dwords[0]) | (u64::from(self.dwords[1] & 0xff) << 32)) << 8
    }
}

/// The view an element resolved to on the device (what the host writes into set 1).
#[derive(Clone, Debug)]
pub struct HeapElementView {
    pub view: vk::ImageView,
    pub layout: vk::ImageLayout,
    /// Device bytes and guest range of the texture (the mirror's invalidation bookkeeping).
    pub bytes: u64,
    pub range: Range<u64>,
}

/// The host's heap slot: set 1, the element descriptors and the slot words of the packets the
/// host queued for the open unit.
pub trait HeapHost {
    /// Set 1 (bound by record for pipelines that use the heap).
    fn descriptor_set(&self) -> vk::DescriptorSet;
    /// Before the unit is submitted: resolve the queued packets' new elements through `views`,
    /// write their descriptors and upload the slot words (ordered after every earlier unit).
    /// `note` is the pre-submit log.
    fn before_unit(
        &mut self,
        ctx: &Context,
        views: &dyn Fn(&HeapKey) -> Option<HeapElementView>,
        note: &dyn Fn(&str),
    ) -> Result<(), String>;
    /// The unit's last batch was submitted with timeline value `value`.
    fn after_unit(&mut self, ctx: &Context, value: Option<u64>);
}

/// Residency counters.
#[derive(Clone, Debug, Default)]
pub struct HeapStats {
    pub admitted_keys: u64,
    pub on_target: u64,
    pub on_texture: u64,
    pub new_bytes: u64,
    /// Null elements per reason.
    pub refused: BTreeMap<String, u64>,
    pub admit_ns: u64,
    /// Elements evicted (released by the mirror, room needed) and the bytes they freed.
    pub evicted: u64,
    pub evicted_bytes: u64,
    /// Largest share of dropped mip levels a batch asked of its rank-2 elements.
    pub batch_drop_max: u32,
    /// [`HeapCpu::readmit`]: elements built from guest memory that took a render target which
    /// appeared later, the guest images retired for it, elements whose new resolution was not
    /// that target (kept on the guest image), surfaces left alone because their heap texture is
    /// shared with storage bindings.
    pub readmit_keys: u64,
    pub readmit_images: u64,
    pub readmit_kept: u64,
    pub readmit_shared: u64,
    /// Of `readmit_kept`: why the new resolution was not the target (the error's category, or
    /// "not a target").
    pub readmit_kept_why: BTreeMap<String, u64>,
}

/// CPU half: residency decisions and the persistent heap texture table.
pub struct HeapCpu {
    pub tex: Textures,
    /// Element key -> view index in `tex` (`Err`: reads null, why).
    pub elements: HashMap<HeapKey, Result<usize, String>>,
    /// Bytes the heap textures may hold.
    pub budget: u64,
    pub used: u64,
    /// Guest addresses some op binds directly (rank 1).
    pub direct: HashSet<u64>,
    /// Heap elements may show render targets (off: the offline single-pass mode, where heap
    /// elements take seed images).
    pub use_targets: bool,
    /// Device creation watermarks.
    pub(crate) images_made: usize,
    pub(crate) views_made: usize,
    scratch: Arena,
    pub stats: HeapStats,
    /// Surfaces (address, width, height) some op binds as a storage image (host hint, before
    /// [`Self::admit`]): their heap texture is created storage-capable in a colour format and
    /// shared with the direct bindings ([`TexSource::Heap`]).
    pub storage_hint: HashSet<(u64, u32, u32)>,
    /// Shared heap textures: slot -> heap-table image index.
    pub shared: Vec<usize>,
    /// Slots whose plan resource was defined (the renderer's bookkeeping).
    pub(crate) shared_defined: Vec<bool>,
    /// Storage-written surfaces whose heap texture could not be shared, per reason.
    pub shared_skipped: BTreeMap<String, u64>,
    /// Elements admitted with contents from guest memory ([`TexSource::Guest`]) since the
    /// host last took them (the live host's pre-start texture count).
    pub admitted_guest: Vec<super::tex::GuestSample>,
    /// Fill [`Self::admitted_guest`] (set by the lowering from its `record_sampled_guest`).
    pub record_admitted: bool,
    /// Re-admit elements built from guest memory when a render target of their surface
    /// appears ([`Self::readmit`]; default off, `PSVI_RENDER_HEAP_READMIT=1` on).
    pub readmit_targets: bool,
    /// Render target surfaces (address, width, height) of the last [`Self::readmit`], sorted.
    target_surfaces: Vec<(u64, u32, u32)>,
    /// Keys whose element changed to a render target since the host last took them: the
    /// host's mirror moves their slots to new elements (the descriptors written for the old
    /// ones are never rewritten in place).
    pub readmitted: Vec<HeapKey>,
    /// Mip levels an element over the budget may lose before it reads null (0: none;
    /// [`super::tex::HEAP_MAX_MIP_DROP`] by default).
    pub max_mip_drop: u32,
    /// Elements the host's mirror released (no slot uses them; oldest first, lazily pruned by
    /// `idle_set`): evicted when new elements need the room ([`Self::evict_idle`]).
    idle: std::collections::VecDeque<HeapKey>,
    idle_set: HashSet<HeapKey>,
    /// Resident elements per heap-table image (an image is retired when its last one goes).
    image_refs: HashMap<usize, u32>,
    /// Images and views evicted, for the lowering to hand to the device half one unit later.
    pub retire_open: Retired,
}

/// Most shared heap textures (plan resource ids `HEAP_SHARED_ID0 ..`).
pub const MAX_SHARED: usize = 400;

/// Colour format of the same texel bytes a storage binding of a depth texture uses (`None`:
/// no such format, e.g. a depth/stencil format).
pub(crate) fn storage_colour(f: vk::Format) -> Option<vk::Format> {
    Some(match f {
        vk::Format::D32_SFLOAT => vk::Format::R32_SFLOAT,
        vk::Format::X8_D24_UNORM_PACK32 => vk::Format::R32_UINT,
        vk::Format::D16_UNORM => vk::Format::R16_UNORM,
        vk::Format::D16_UNORM_S8_UINT
        | vk::Format::D24_UNORM_S8_UINT
        | vk::Format::D32_SFLOAT_S8_UINT
        | vk::Format::S8_UINT => return None,
        f => f,
    })
}

impl HeapCpu {
    pub fn new(budget: u64) -> Self {
        Self {
            tex: Textures::default(),
            elements: HashMap::new(),
            budget,
            used: 0,
            direct: HashSet::new(),
            use_targets: true,
            images_made: 0,
            views_made: 0,
            scratch: Arena::new(256),
            stats: HeapStats::default(),
            storage_hint: HashSet::new(),
            shared: Vec::new(),
            shared_defined: Vec::new(),
            shared_skipped: BTreeMap::new(),
            admitted_guest: Vec::new(),
            record_admitted: false,
            readmit_targets: false,
            target_surfaces: Vec::new(),
            readmitted: Vec::new(),
            max_mip_drop: super::tex::HEAP_MAX_MIP_DROP,
            idle: std::collections::VecDeque::new(),
            idle_set: HashSet::new(),
            image_refs: HashMap::new(),
            retire_open: Retired::default(),
        }
    }

    /// Elements built from guest memory ([`TexSource::Guest`]) before a render target of their
    /// address and extent existed take that target once it appears, as an element admitted with
    /// the target present does (the reference binds the image that holds the surface by then,
    /// descriptors.cpp:621-625). Runs only when the set of targets changed. Per new target
    /// surface: the elements whose binding a target holds ([`super::tex::target_holds`]) are
    /// resolved again after the surface's guest images leave the identity maps (retired, not
    /// released: descriptors of the old elements may still show them, and their bytes stay
    /// counted in `used`). Only a target result is taken, outside the budget: a target's image
    /// is the renderer's, not a heap texture (`HeapDevice::sync_table` takes it from the
    /// renderer, `HeapDevice::retire` does not count it), and the budget is spent at load
    /// (hra-on2: every re-resolution was refused on it). An element whose new resolution is not
    /// the target keeps its guest image (retired already or not) and is tried again when the
    /// target next appears. Surfaces whose heap texture is shared with storage bindings are left
    /// alone. The changed keys go to [`Self::readmitted`].
    pub fn readmit(&mut self, mem: &dyn GuestRead, targets: &[TargetRef], seeds: &dyn Seeds) {
        if !self.use_targets || !self.readmit_targets {
            return;
        }
        let mut now: Vec<(u64, u32, u32)> = targets
            .iter()
            .filter(|t| t.address != u64::MAX)
            .map(|t| (t.address, t.width, t.height))
            .collect();
        now.sort_unstable();
        now.dedup();
        if now == self.target_surfaces {
            return;
        }
        let new: HashSet<(u64, u32, u32)> = now
            .iter()
            .filter(|s| self.target_surfaces.binary_search(s).is_err())
            .copied()
            .collect();
        self.target_surfaces = now;
        if new.is_empty() {
            return;
        }
        // Guest images of the new target surfaces.
        let mut by_surface: HashMap<(u64, u32, u32), Vec<usize>> = HashMap::new();
        for (i, t) in self.tex.images.iter().enumerate() {
            let s = (t.address, t.extent[0], t.extent[1]);
            // Retired ones too: elements kept on them by an earlier try are candidates again.
            if t.source == TexSource::Guest && new.contains(&s) {
                by_surface.entry(s).or_default().push(i);
            }
        }
        if by_surface.is_empty() {
            return;
        }
        let storage = &self.tex.storage_form;
        let before = by_surface.len();
        by_surface.retain(|_, v| !v.iter().any(|i| storage.contains(i)));
        self.stats.readmit_shared += (before - by_surface.len()) as u64;
        let image_surface: HashMap<usize, (u64, u32, u32)> = by_surface
            .iter()
            .flat_map(|(s, v)| v.iter().map(move |&i| (i, *s)))
            .collect();
        let mut keys: Vec<(HeapKey, (u64, u32, u32))> = self
            .elements
            .iter()
            .filter_map(|(k, v)| {
                let ii = self.tex.views.get(*v.as_ref().ok()?)?.image;
                let s = *image_surface.get(&ii)?;
                takes_target(k).then_some((*k, s))
            })
            .collect();
        if keys.is_empty() {
            return;
        }
        keys.sort_unstable_by_key(|(k, _)| (k.dwords, k.dimension, k.r128, k.depth_view));
        let mut retire: Vec<(u64, u32, u32)> = keys.iter().map(|(_, s)| *s).collect();
        retire.sort_unstable();
        retire.dedup();
        for s in &retire {
            for &i in &by_surface[s] {
                if self.tex.retire_image(i) {
                    self.stats.readmit_images += 1;
                }
            }
        }
        for (k, _) in keys {
            let mark = self.tex.mark();
            let r = self.tex.heap_element(&k, &mut self.scratch, mem, targets, seeds, u64::MAX, (0, 0));
            let why = match r {
                Ok(h) if matches!(
                    self.tex.images[self.tex.views[h.view].image].source,
                    TexSource::Target(_)
                ) =>
                {
                    self.stats.on_target += 1;
                    self.stats.readmit_keys += 1;
                    self.elements.insert(k, Ok(h.view));
                    self.readmitted.push(k);
                    continue;
                }
                Ok(_) => "not a target".to_string(),
                Err(e) => e.split(':').next().unwrap_or("").chars().take(80).collect(),
            };
            self.tex.rollback_to(mark);
            self.stats.readmit_kept += 1;
            *self.stats.readmit_kept_why.entry(why).or_default() += 1;
        }
        self.scratch.reset();
    }

    /// Elements now built from guest memory although a live render target of their address
    /// and extent holds their binding (what [`Self::readmit`] leaves): (total, of them on a
    /// surface shared with storage bindings).
    pub fn guest_under_targets(&self, targets: &[TargetRef]) -> (u64, u64) {
        let surfaces: HashSet<(u64, u32, u32)> = targets
            .iter()
            .filter(|t| t.address != u64::MAX)
            .map(|t| (t.address, t.width, t.height))
            .collect();
        let (mut n, mut shared) = (0u64, 0u64);
        for (k, v) in &self.elements {
            let Some(tv) = v.as_ref().ok().and_then(|&v| self.tex.views.get(v)) else {
                continue;
            };
            let t = &self.tex.images[tv.image];
            if t.source == TexSource::Guest
                && surfaces.contains(&(t.address, t.extent[0], t.extent[1]))
                && takes_target(k)
            {
                n += 1;
                shared += u64::from(self.tex.storage_form.contains(&tv.image));
            }
        }
        (n, shared)
    }

    /// The element `key` resolved to `view`: when its image holds a surface some op binds as a
    /// storage image, the image becomes a shared texture (colour format of the same texel
    /// bytes, storage usage), unless it is on the device already, is not a texture of its own
    /// (a render target), or a depth-compare element samples it (a colour image has no compare).
    fn share_storage(&mut self, key: &HeapKey, view: usize) {
        let ii = self.tex.views[view].image;
        let t = &self.tex.images[ii];
        let surface = (t.address, t.extent[0], t.extent[1]);
        if !self.storage_hint.contains(&surface) || self.tex.storage_form.contains(&ii) {
            return;
        }
        let compare = key.depth_view
            || self.elements.iter().any(|(k, v)| {
                k.depth_view && v.as_ref().is_ok_and(|&w| self.tex.views[w].image == ii)
            });
        let colour = storage_colour(t.format);
        let why = if !matches!(t.source, TexSource::Seed | TexSource::Guest) {
            Some("not a texture of its own")
        } else if ii < self.tex.frozen {
            Some("on the device already")
        } else if compare {
            Some("a depth-compare element samples it")
        } else if colour.is_none() {
            Some("depth/stencil format")
        } else if self.shared.len() >= MAX_SHARED {
            Some("shared texture limit")
        } else {
            None
        };
        if let Some(w) = why {
            *self.shared_skipped.entry(w.into()).or_default() += 1;
            return;
        }
        let img = &mut self.tex.images[ii];
        img.format = colour.unwrap_or(img.format);
        img.aspect = aspect::COLOR;
        self.tex.storage_form.insert(ii);
        self.shared.push(ii);
        self.shared_defined.push(false);
    }

    /// The shared heap textures by surface: (slot, the image's shape without contents).
    pub fn shared_shapes(&self) -> HashMap<(u64, u32, u32), (u32, TexImage)> {
        self.shared
            .iter()
            .enumerate()
            .map(|(slot, &ii)| {
                let t = &self.tex.images[ii];
                let shape = TexImage {
                    address: t.address,
                    format: t.format,
                    aspect: t.aspect,
                    volume: t.volume,
                    extent: t.extent,
                    levels: t.levels,
                    layers: t.layers,
                    cube: t.cube,
                    regions: Vec::new(),
                    source: t.source.clone(),
                    deferred: None,
                };
                ((t.address, t.extent[0], t.extent[1]), (slot as u32, shape))
            })
            .collect()
    }

    /// Resolves the keys not seen before, in rank order (render targets, directly bound
    /// textures, the rest; stable within a rank), under the budget.
    pub fn admit(
        &mut self,
        keys: &[HeapKey],
        mem: &dyn GuestRead,
        targets: &[TargetRef],
        seeds: &dyn Seeds,
    ) {
        let t0 = Instant::now();
        self.readmit(mem, targets, seeds);
        let mut seen = HashSet::new();
        let mut todo: Vec<HeapKey> = keys
            .iter()
            .copied()
            .filter(|k| !self.elements.contains_key(k) && seen.insert(*k))
            .collect();
        let rank = |k: &HeapKey| {
            if targets.iter().any(|t| t.address == k.address()) {
                0
            } else if self.direct.contains(&k.address()) {
                1
            } else {
                2
            }
        };
        todo.sort_by_key(rank);
        // Room first from elements no slot uses any more ([`Self::evict_idle`]), then from
        // lower detail: when the batch's full-detail bytes (from the descriptors) exceed what
        // is left, every rank-2 element (not a render target, not bound directly) drops the
        // fewest levels `d` that make the batch fit (a level is ~a quarter of a 2D texture),
        // and one more per quarter of the budget used ([`Self::occupancy_drop`]): a burst
        // arrives over many batches, and the first ones must not take the whole budget.
        let (mut keep, mut low_bytes) = (0u64, 0u64);
        for k in &todo {
            let b = Textures::heap_element_bytes(k).unwrap_or(0);
            if rank(k) < 2 { keep += b } else { low_bytes += b }
        }
        let low: HashSet<HeapKey> = todo.iter().copied().filter(|k| rank(k) == 2).collect();
        self.evict_idle(keep.saturating_add(low_bytes));
        let left = self.budget.saturating_sub(self.used);
        let min_drop = (0..=self.max_mip_drop)
            .find(|&d| keep.saturating_add(low_bytes >> (2 * d)) <= left)
            .unwrap_or(self.max_mip_drop);
        self.stats.batch_drop_max = self.stats.batch_drop_max.max(min_drop);
        let no_targets: [TargetRef; 0] = [];
        let tg: &[TargetRef] = if self.use_targets { targets } else { &no_targets };
        for k in &todo {
            // Held: another image extent (a render target) at the element's address. The
            // reference keeps the element null until an image of its own extent exists
            // (descriptors.cpp:621-625, imageHeap.cpp "held"); building it from guest memory
            // reads the target's bytes as another surface (gold-1b frame 0: 600 elements).
            if self.use_targets && let Some(why) = held(k, targets) {
                *self.stats.refused.entry("held: another image extent at the address".into()).or_default() += 1;
                self.elements.insert(*k, Err(why));
                continue;
            }
            let occ = self.occupancy_drop();
            let r = self.tex.heap_element(
                k,
                &mut self.scratch,
                mem,
                tg,
                seeds,
                self.budget.saturating_sub(self.used),
                (if low.contains(k) { min_drop.max(occ) } else { 0 }, self.max_mip_drop),
            );
            match &r {
                Ok(h) => {
                    self.used += h.new_bytes;
                    self.stats.new_bytes += h.new_bytes;
                    if matches!(
                        self.tex.images[self.tex.views[h.view].image].source,
                        TexSource::Target(_)
                    ) {
                        self.stats.on_target += 1;
                    } else {
                        self.stats.on_texture += 1;
                    }
                    if self.record_admitted
                        && self.tex.images[self.tex.views[h.view].image].source == TexSource::Guest
                        && let Some(g) =
                            super::tex::GuestSample::of(&k.dwords, if k.r128 { 4 } else { 8 })
                                .map(|g| g.with_targets(targets))
                    {
                        self.admitted_guest.push(g);
                    }
                }
                Err(e) => {
                    let cat: String = e.split(':').next().unwrap_or("").chars().take(80).collect();
                    *self.stats.refused.entry(cat).or_default() += 1;
                }
            }
            if let Ok(h) = &r {
                self.share_storage(k, h.view);
                *self.image_refs.entry(self.tex.views[h.view].image).or_default() += 1;
            }
            self.elements.insert(*k, r.map(|h| h.view));
        }
        self.stats.admitted_keys += todo.len() as u64;
        self.scratch.reset();
        self.stats.admit_ns += t0.elapsed().as_nanos() as u64;
    }

    /// Levels a rank-2 element drops for how full the budget is: none under a quarter, then
    /// one more per quarter. At most `max_mip_drop`.
    fn occupancy_drop(&self) -> u32 {
        if self.budget == 0 {
            return 0;
        }
        let q = (u128::from(self.used) * 4 / u128::from(self.budget)) as u32;
        q.min(self.max_mip_drop)
    }

    /// The host's mirror wrote element `k` into the bindless array again (a new element of a
    /// key seen before): it is in use, not idle.
    pub fn element_used(&mut self, k: &HeapKey) {
        self.idle_set.remove(k);
    }

    /// The host's mirror released element `k` (no slot uses it; the batch that released it
    /// and earlier ones may still read it until their GPU work completed, which the deferred
    /// destruction of the device half covers): a candidate for eviction.
    pub fn element_released(&mut self, k: &HeapKey) {
        if self.elements.contains_key(k) && self.idle_set.insert(*k) {
            self.idle.push_back(*k);
        }
    }

    /// Evicts idle elements, oldest first, until `need` bytes are left under the budget or none
    /// is idle: the element is forgotten (a later use admits it again, a null one gets another
    /// try), its image retired once no resident element shows it. Render targets, seed images,
    /// images retired already and textures shared with storage bindings are not retired here.
    /// The reference never evicts images a heap element references (textureCache.cpp
    /// ReleaseIdleImages skips heap_refs != 0); a released element references nothing.
    pub fn evict_idle(&mut self, need: u64) {
        let mut retire = Vec::new();
        while self.budget.saturating_sub(self.used) < need {
            let Some(k) = self.idle.pop_front() else {
                break;
            };
            if !self.idle_set.remove(&k) {
                continue;
            }
            let Some(r) = self.elements.remove(&k) else {
                continue;
            };
            self.stats.evicted += 1;
            let Ok(v) = r else {
                continue;
            };
            let ii = self.tex.views[v].image;
            let refs = self.image_refs.entry(ii).or_default();
            *refs = refs.saturating_sub(1);
            if *refs > 0
                || !matches!(self.tex.images[ii].source, TexSource::Guest)
                || self.tex.is_retired(ii)
                || self.tex.storage_form.contains(&ii)
                || self.shared.contains(&ii)
            {
                continue;
            }
            self.image_refs.remove(&ii);
            let b = self.tex.images[ii].bytes();
            self.used = self.used.saturating_sub(b);
            self.stats.evicted_bytes += b;
            retire.push(ii);
        }
        if !retire.is_empty() {
            let mut r = self.tex.retire_images(&retire);
            self.retire_open.images.append(&mut r.images);
            self.retire_open.views.append(&mut r.views);
        }
    }

    /// Render targets (target-table indices) the heap shows.
    pub fn target_images(&self) -> Vec<(u32, u8)> {
        let mut v: Vec<(u32, u8)> = self
            .tex
            .images
            .iter()
            .filter_map(|t| match t.source {
                TexSource::Target(ti) => Some((ti, t.aspect)),
                _ => None,
            })
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    }
}

/// Whether a render target of the element's surface holds what it samples (one level).
fn takes_target(k: &HeapKey) -> bool {
    let td = psvi_desc::texture::TextureDescriptor::decode(&k.dwords, if k.r128 { 4 } else { 8 });
    !td.is_null()
        && td
            .binding(psvi_desc::texture::TextureUsage::default())
            .is_ok_and(|b| super::tex::target_holds(&b, false))
}

/// `Some(reason)` when a render target of another extent occupies the element's address.
fn held(k: &HeapKey, targets: &[TargetRef]) -> Option<String> {
    let td = psvi_desc::texture::TextureDescriptor::decode(&k.dwords, if k.r128 { 4 } else { 8 });
    if td.is_null() {
        return None;
    }
    let b = td.binding(psvi_desc::texture::TextureUsage::default()).ok()?;
    let (a, w, h) = (b.image.address, b.image.width, b.image.height);
    if targets.iter().any(|t| t.address == a && t.width == w && t.height == h) {
        return None;
    }
    let t = targets.iter().find(|t| t.address == a)?;
    Some(format!(
        "held: {a:#x} {w}x{h} is a render target of {}x{} (null until an image of its extent exists)",
        t.width, t.height
    ))
}

/// Bytes per staging chunk of the deferred uploads.
const UPLOAD_CHUNK: u64 = 256 << 20;
/// Smallest staging buffer the uploads allocate.
const STAGING_MIN: u64 = 16 << 20;
/// Largest staging buffer kept across [`HeapDevice::upload`] calls (larger ones, a load's
/// chunks, are released when the call returns: the staging memory is host-visible VRAM with
/// ReBAR).
const STAGING_KEEP: u64 = 64 << 20;

/// Staging bytes for a chunk whose next image needs `need` bytes, with about `left` bytes of
/// deferred uploads left in the call: `left` capped at [`UPLOAD_CHUNK`], at least `need`,
/// rounded up to a power of two, at least [`STAGING_MIN`] (an image over the chunk size gets
/// exactly its bytes).
fn staging_size(need: u64, left: u64) -> u64 {
    let s = left.min(UPLOAD_CHUNK).max(need);
    if s > UPLOAD_CHUNK {
        s
    } else {
        s.next_power_of_two().clamp(STAGING_MIN, UPLOAD_CHUNK)
    }
}

/// Approximate staging bytes of a deferred image (the chunk sizing estimate).
fn deferred_bytes(t: &TexImage) -> u64 {
    match &t.deferred {
        None => 0,
        Some(Deferred::Linear(l)) => (l.len() as u64).next_multiple_of(256) + 16,
        Some(Deferred::Bytes(b)) => {
            b.iter().map(|(_, x)| x.len() as u64).sum::<u64>().next_multiple_of(256) + 16 * b.len() as u64
        }
        Some(Deferred::Guest { .. }) => t.bytes().next_multiple_of(256) + 16,
    }
}

/// Device half: heap images and views.
#[derive(Default)]
pub struct HeapDevice {
    pub images: Vec<Option<Arc<Image>>>,
    pub views: Vec<Option<ImageView>>,
    /// Images whose bytes could not be read (their elements read null).
    pub failed: HashSet<usize>,
    pub uploaded_bytes: u64,
    pub upload_chunks: u64,
    pub upload_ns: u64,
    pub notes: Vec<String>,
    /// Device-local bytes the table's textures may take (0: no limit); textures created
    /// beyond it go to host memory ([`psvi_vk::Image::new_host_memory`]): a whole frame's
    /// bindless heap (~11 GiB on the reference captures) does not fit the VRAM next to the
    /// arena and the render targets, and an element left null changes what draws sample.
    pub vram_budget: u64,
    /// Bytes of the textures created device-local / in host memory.
    pub vram_bytes: u64,
    pub host_bytes: u64,
    pub host_images: u64,
    /// The upload staging buffer in system RAM ([`MemoryClass::UploadSystem`]).
    pub staging_system_ram: bool,
    /// Images created in host memory (their bytes count in `host_bytes`).
    pub(crate) host_resident: HashSet<usize>,
    /// Images destroyed by [`Self::retire`] (cumulative).
    pub retired_images: u64,
    /// The upload staging buffer kept across [`Self::upload`] calls (at most [`STAGING_KEEP`]
    /// bytes) and whether it is in system RAM. Idle between calls: every chunk's submit is
    /// waited before the call returns, and an error drops it (deferred destruction).
    pub(crate) staging: Option<(Buffer, bool)>,
    /// The upload command pool (its buffers are recycled against the timeline).
    pub(crate) upload_pool: Option<psvi_vk::CommandPool>,
    /// CPU ns of [`Self::sync_table`]'s parts (cumulative; `upload_ns` is the whole call):
    /// image and view creation, staging buffer allocation, staging fill (guest read, detile,
    /// copy into the mapping), recording + submit + wait of the upload chunks.
    pub create_ns: u64,
    pub staging_ns: u64,
    pub fill_ns: u64,
    pub submit_ns: u64,
    /// Staging buffers allocated (cumulative).
    pub staging_allocs: u64,
    /// Images that got bytes uploaded (cumulative).
    pub uploaded_images: u64,
}

/// Upload counters of a [`HeapDevice`] (cumulative; see its fields).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct UploadTimes {
    pub upload_ns: u64,
    pub create_ns: u64,
    pub staging_ns: u64,
    pub fill_ns: u64,
    pub submit_ns: u64,
    pub staging_allocs: u64,
    pub uploaded_images: u64,
    pub uploaded_bytes: u64,
    pub upload_chunks: u64,
    pub retired_images: u64,
}

impl UploadTimes {
    /// `self - earlier` per counter.
    pub fn since(&self, e: &Self) -> Self {
        Self {
            upload_ns: self.upload_ns.saturating_sub(e.upload_ns),
            create_ns: self.create_ns.saturating_sub(e.create_ns),
            staging_ns: self.staging_ns.saturating_sub(e.staging_ns),
            fill_ns: self.fill_ns.saturating_sub(e.fill_ns),
            submit_ns: self.submit_ns.saturating_sub(e.submit_ns),
            staging_allocs: self.staging_allocs.saturating_sub(e.staging_allocs),
            uploaded_images: self.uploaded_images.saturating_sub(e.uploaded_images),
            uploaded_bytes: self.uploaded_bytes.saturating_sub(e.uploaded_bytes),
            upload_chunks: self.upload_chunks.saturating_sub(e.upload_chunks),
            retired_images: self.retired_images.saturating_sub(e.retired_images),
        }
    }
}

impl HeapDevice {
    /// The upload counters.
    pub fn times(&self) -> UploadTimes {
        UploadTimes {
            upload_ns: self.upload_ns,
            create_ns: self.create_ns,
            staging_ns: self.staging_ns,
            fill_ns: self.fill_ns,
            submit_ns: self.submit_ns,
            staging_allocs: self.staging_allocs,
            uploaded_images: self.uploaded_images,
            uploaded_bytes: self.uploaded_bytes,
            upload_chunks: self.upload_chunks,
            retired_images: self.retired_images,
        }
    }

    /// Bytes of the staging buffer kept across uploads (0: none).
    pub fn staging_bytes(&self) -> u64 {
        self.staging.as_ref().map_or(0, |(b, _)| b.size())
    }

    /// The element view of `key` (`None`: null).
    pub fn element(&self, cpu: &HeapCpu, key: &HeapKey) -> Option<HeapElementView> {
        let v = *cpu.elements.get(key)?.as_ref().ok()?;
        let tv = cpu.tex.views.get(v)?;
        if self.failed.contains(&tv.image) {
            return None;
        }
        let img = &cpu.tex.images[tv.image];
        let view = self.views.get(v)?.as_ref()?;
        Some(HeapElementView {
            view: view.raw(),
            layout: if img.aspect == aspect::COLOR {
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            } else {
                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
            },
            bytes: img.bytes(),
            range: img.address..img.address + img.bytes().max(1),
        })
    }

    /// Creates the heap images and views made since the last call and uploads the deferred
    /// contents. `target_image(ti)`: the device image of render target `ti`.
    pub fn sync(
        &mut self,
        ctx: &Context,
        cpu: &mut HeapCpu,
        mem: &dyn GuestRead,
        target_image: &dyn Fn(u32) -> Option<Arc<Image>>,
        note: &dyn Fn(&str),
    ) -> Result<(), String> {
        let (mut im, mut vm) = (cpu.images_made, cpu.views_made);
        let r = self.sync_table(ctx, &mut cpu.tex, &mut im, &mut vm, mem, target_image, note);
        cpu.images_made = im;
        cpu.views_made = vm;
        r.map(|_| ())
    }

    /// Drops the device objects of retired table images and views (tombstones: the slots stay,
    /// view ids are positions). Destruction is deferred until submitted GPU work completed
    /// ([`psvi_vk::Image`]'s drop). `images_made` / `views_made`: the table's sync marks; slots
    /// not created yet are left to [`Self::sync_table`] (which skips released images).
    /// Returns the bytes freed.
    pub fn retire(&mut self, tex: &Textures, images: &[usize], views: &[usize]) -> u64 {
        for &v in views {
            if let Some(slot) = self.views.get_mut(v) {
                *slot = None;
            }
        }
        let mut freed = 0u64;
        for &i in images {
            let Some(img) = self.images.get_mut(i).and_then(Option::take) else {
                continue;
            };
            self.failed.remove(&i);
            self.retired_images += 1;
            // A target's image is the renderer's (not counted here).
            if matches!(tex.images.get(i).map(|t| &t.source), Some(TexSource::Target(_))) {
                continue;
            }
            let b = img.memory_bytes();
            if self.host_resident.remove(&i) {
                self.host_bytes = self.host_bytes.saturating_sub(b);
            } else {
                self.vram_bytes = self.vram_bytes.saturating_sub(b);
            }
            freed += b;
        }
        freed
    }

    /// [`Self::sync`] over any persistent table (the heap's, the texture cache): creates the
    /// images `[images_made..)` and views `[views_made..)`, uploads deferred contents (linear
    /// bytes are dropped once uploaded). Returns the first new view index.
    #[allow(clippy::too_many_arguments)]
    pub fn sync_table(
        &mut self,
        ctx: &Context,
        tex: &mut Textures,
        images_made: &mut usize,
        views_made: &mut usize,
        mem: &dyn GuestRead,
        target_image: &dyn Fn(u32) -> Option<Arc<Image>>,
        note: &dyn Fn(&str),
    ) -> Result<usize, String> {
        let t0 = Instant::now();
        let first = *images_made;
        for i in first..tex.images.len() {
            let t = &tex.images[i];
            if tex.is_released(i) {
                // Retired before its first sync (no unit to run binds it): never created.
                self.images.push(None);
                continue;
            }
            let img = match t.source {
                TexSource::Target(ti) => target_image(ti),
                _ => {
                    let host = self.vram_budget > 0 && self.vram_bytes + t.bytes() > self.vram_budget;
                    let storage = tex.storage_form.contains(&i);
                    let im = super::device::texture_image_in(ctx, t, storage, host).map_err(|e| e.to_string())?;
                    if storage {
                        note(&format!(
                            "heap texture {i} ({:#x} {}x{} {:?} levels {} layers {}) shared with storage bindings{}",
                            t.address, t.extent[0], t.extent[1], t.format, t.levels, t.layers,
                            if host { ", host memory" } else { "" }
                        ));
                    }
                    if host {
                        self.host_bytes += im.memory_bytes();
                        self.host_images += 1;
                        self.host_resident.insert(i);
                    } else {
                        self.vram_bytes += im.memory_bytes();
                    }
                    Some(Arc::new(im))
                }
            };
            self.images.push(img);
        }
        *images_made = tex.images.len();
        self.create_ns += t0.elapsed().as_nanos() as u64;
        self.upload(ctx, tex, first, mem, note)?;
        for t in tex.images.iter_mut().skip(first) {
            // Uploaded host bytes are dropped (seed images kept ~2.1 GiB of RSS on gold-1b
            // frame 0 after their upload); a later depth twin of such an image reads null
            // (counted) instead of re-uploading.
            if matches!(t.deferred, Some(Deferred::Linear(_) | Deferred::Bytes(_))) {
                t.deferred = None;
            }
        }
        let first_view = *views_made;
        let tv = Instant::now();
        for vi in *views_made..tex.views.len() {
            let v = &tex.views[vi];
            let t = &tex.images[v.image];
            let view = match self.images.get(v.image).and_then(|x| x.as_ref()) {
                Some(img) => Some(super::device::texture_view(ctx, img, t, v).map_err(|e| {
                    format!("heap view {vi} ({:#x} {:?} levels {} layers {} aspect {} {:?}): {v:?}: {e}", t.address, t.format, t.levels, t.layers, t.aspect, t.source)
                })?),
                None => None,
            };
            self.views.push(view);
        }
        *views_made = tex.views.len();
        self.create_ns += tv.elapsed().as_nanos() as u64;
        self.upload_ns += t0.elapsed().as_nanos() as u64;
        Ok(first_view)
    }

    /// Uploads deferred images `first..` through a staging buffer of at most [`UPLOAD_CHUNK`]
    /// bytes per submit (waited), leaving each in its read-only layout. The staging buffer
    /// ([`staging_size`]: power of two, grown, kept up to [`STAGING_KEEP`]) and the command pool
    /// are reused across calls.
    fn upload(
        &mut self,
        ctx: &Context,
        table: &Textures,
        first: usize,
        mem: &dyn GuestRead,
        note: &dyn Fn(&str),
    ) -> Result<(), String> {
        use psvi_detile::Detiler;
        let e = |w: &str, x: String| format!("heap upload {w}: {x}");
        let mut pending: Vec<(usize, Vec<vk::BufferImageCopy>)> = Vec::new();
        let texs = &table.images;
        // Nothing to upload: the kept staging buffer and pool stay as they are.
        if !texs
            .iter()
            .enumerate()
            .skip(first)
            .any(|(i, t)| t.deferred.is_some() && self.images.get(i).is_some_and(Option::is_some))
        {
            return Ok(());
        }
        let sys = self.staging_system_ram;
        // The kept staging buffer is idle (see the field); one of the other memory class is
        // released.
        let mut staging: Option<Buffer> = self
            .staging
            .take()
            .filter(|(_, s)| *s == sys)
            .map(|(b, _)| b);
        let mut pool = match self.upload_pool.take() {
            Some(p) => p,
            None => psvi_vk::CommandPool::new(ctx, "heap-upload")
                .map_err(|x| e("pool", x.to_string()))?,
        };
        let mut left: u64 = texs
            .iter()
            .enumerate()
            .skip(first)
            .filter(|(i, _)| self.images.get(*i).is_some_and(Option::is_some))
            .map(|(_, t)| deferred_bytes(t))
            .sum();
        let mut fill = 0u64;
        let images = &self.images;
        let mut chunks = 0u64;
        let mut submit_ns = 0u64;
        let (mut staging_ns, mut fill_ns, mut staging_allocs, mut uploaded_images) = (0u64, 0u64, 0u64, 0u64);
        let staging_class = if sys {
            MemoryClass::UploadSystem
        } else {
            MemoryClass::Upload
        };
        let mut flush = |staging: &Option<Buffer>,
                         pending: &mut Vec<(usize, Vec<vk::BufferImageCopy>)>,
                         fill: &mut u64|
         -> Result<(), String> {
            let Some(st) = staging.as_ref() else {
                return Ok(());
            };
            if pending.is_empty() {
                return Ok(());
            }
            let ts = Instant::now();
            let mut r = pool
                .begin_primary()
                .map_err(|x| e("begin", x.to_string()))?;
            let range = |i: usize| {
                let t = &texs[i];
                vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::from_raw(u32::from(t.aspect)),
                    base_mip_level: 0,
                    level_count: t.levels,
                    base_array_layer: 0,
                    layer_count: t.layers,
                }
            };
            let img = |i: usize| images[i].as_ref().expect("heap image");
            let to_dst: Vec<psvi_vk::ImageBarrier<'_>> = pending
                .iter()
                .map(|(i, _)| {
                    psvi_vk::ImageBarrier::new(
                        img(*i),
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        psvi_vk::MemoryDependency {
                            src_stage: vk::PipelineStageFlags2::NONE,
                            src_access: vk::AccessFlags2::NONE,
                            dst_stage: vk::PipelineStageFlags2::COPY,
                            dst_access: vk::AccessFlags2::TRANSFER_WRITE,
                        },
                    )
                    .range(range(*i))
                })
                .collect();
            r.barrier(&[], &[], &to_dst)
                .map_err(|x| e("barrier", x.to_string()))?;
            for (i, regions) in pending.iter() {
                if regions.is_empty() {
                    continue;
                }
                r.copy_buffer_to_image(st, img(*i), vk::ImageLayout::TRANSFER_DST_OPTIMAL, regions)
                    .map_err(|x| e("copy", format!("image {i}: {x}")))?;
            }
            let to_read: Vec<psvi_vk::ImageBarrier<'_>> = pending
                .iter()
                .map(|(i, _)| {
                    let depth = texs[*i].aspect != aspect::COLOR;
                    psvi_vk::ImageBarrier::new(
                        img(*i),
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        if depth {
                            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                        } else {
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                        },
                        psvi_vk::MemoryDependency {
                            src_stage: vk::PipelineStageFlags2::COPY,
                            src_access: vk::AccessFlags2::TRANSFER_WRITE,
                            dst_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
                            dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
                        },
                    )
                    .range(range(*i))
                })
                .collect();
            r.barrier(&[], &[], &to_read)
                .map_err(|x| e("barrier", x.to_string()))?;
            let list = r.finish().map_err(|x| e("finish", x.to_string()))?;
            note(&format!(
                "heap texture upload chunk {chunks}: {} images, {} KiB",
                pending.len(),
                *fill / 1024
            ));
            let v = ctx
                .queue()
                .submit(psvi_vk::Batch::new().with(list))
                .map_err(|x| e("submit", x.to_string()))?;
            ctx.queue()
                .wait(v, Some(Duration::from_secs(60)))
                .map_err(|x| e("wait", x.to_string()))?;
            submit_ns += ts.elapsed().as_nanos() as u64;
            chunks += 1;
            pending.clear();
            *fill = 0;
            Ok(())
        };
        let mut failed = Vec::new();
        let mut bytes_total = 0u64;
        for (i, t) in texs.iter().enumerate().skip(first) {
            let Some(d) = &t.deferred else { continue };
            if images.get(i).is_none_or(Option::is_none) {
                continue;
            }
            let tf = Instant::now();
            // The bytes to stage: borrowed from the image (no copy), or a guest surface read
            // now and detiled straight into the staging mapping below.
            let mut parts: Vec<(&[u8], Region)> = Vec::new();
            let mut guest: Option<(psvi_detile::SurfaceLayout, Vec<u8>)> = None;
            let whole = Region {
                arena_offset: 0,
                mip: 0,
                layer: 0,
                layers: 0,
                extent: [0; 3],
            };
            match d {
                Deferred::Guest { key, floor } => {
                    let r = (|| -> Result<(psvi_detile::SurfaceLayout, Vec<u8>), String> {
                        let desc =
                            psvi_cache::textures::surface_of(key).map_err(|x| x.to_string())?;
                        let layout =
                            psvi_detile::surface_layout(&desc).map_err(|x| x.to_string())?;
                        let (bytes, _) = psvi_cache::textures::read_resident(
                            &layout,
                            key.address,
                            *floor,
                            |a, o| mem.read(a, o),
                        )?;
                        Ok((layout, bytes))
                    })();
                    match r {
                        Ok(g) => guest = Some(g),
                        Err(why) => failed.push((i, t.address, why)),
                    }
                }
                Deferred::Bytes(blobs) => {
                    for (g, b) in blobs {
                        parts.push((&b[..], *g));
                    }
                }
                Deferred::Linear(l) => parts.push((&l[..], whole)),
            }
            let linear_first = guest.is_some() || matches!(d, Deferred::Linear(_));
            let total: u64 = match &guest {
                Some((layout, _)) => layout.linear().size,
                None => parts.iter().map(|(b, _)| b.len() as u64).sum(),
            };
            let nparts = if guest.is_some() { 1 } else { parts.len() as u64 };
            fill_ns += tf.elapsed().as_nanos() as u64;
            if total == 0 || failed.last().is_some_and(|f| f.0 == i) {
                // Transitioned only (the element reads null).
                pending.push((i, Vec::new()));
                continue;
            }
            let need = total.next_multiple_of(256) + 16 * nparts;
            left = left.saturating_sub(deferred_bytes(t));
            if fill + need > staging.as_ref().map_or(0, Buffer::size) {
                flush(&staging, &mut pending, &mut fill)?;
            }
            if fill == 0 {
                // A new chunk (the staging buffer is idle: every earlier chunk was waited):
                // grow the buffer to this image plus the uploads left, never shrink it here.
                let size = staging_size(need, left + need);
                if staging.as_ref().is_none_or(|s| s.size() < size) {
                    let ta = Instant::now();
                    drop(staging.take());
                    staging = Some(
                        Buffer::new(
                            ctx,
                            &BufferDesc {
                                name: "heap-staging",
                                size,
                                usage: vk::BufferUsageFlags::TRANSFER_SRC,
                                class: staging_class,
                            },
                        )
                        .map_err(|x| e("staging", x.to_string()))?,
                    );
                    staging_ns += ta.elapsed().as_nanos() as u64;
                    staging_allocs += 1;
                }
            }
            let tw = Instant::now();
            let st = staging.as_mut().expect("staging");
            let mut regions = Vec::new();
            let mut off = fill;
            if let Some((layout, bytes)) = &guest {
                let dst = st
                    .mapped_mut(off, total)
                    .map_err(|x| e("staging mapping", x.to_string()))?;
                if let Err(x) = psvi_detile::CpuDetiler::default().detile(layout, bytes, dst) {
                    failed.push((i, t.address, x.to_string()));
                    pending.push((i, Vec::new()));
                    fill_ns += tw.elapsed().as_nanos() as u64;
                    continue;
                }
                st.flush_range(off, total)
                    .map_err(|x| e("staging flush", x.to_string()))?;
            } else if linear_first {
                st.write(off, parts[0].0)
                    .map_err(|x| e("staging write", x.to_string()))?;
            } else {
                for (b, g) in &parts {
                    st.write(off, b)
                        .map_err(|x| e("staging write", x.to_string()))?;
                    regions.push(region(t, off, g));
                    off += (b.len() as u64).next_multiple_of(16);
                }
            }
            if linear_first {
                for g in &t.regions {
                    regions.push(region(t, off + g.arena_offset, g));
                }
                off += total;
            }
            fill = off.next_multiple_of(256);
            fill_ns += tw.elapsed().as_nanos() as u64;
            uploaded_images += 1;
            bytes_total += total;
            pending.push((i, regions));
        }
        flush(&staging, &mut pending, &mut fill)?;
        drop(flush);
        // Every chunk was waited: the staging buffer is idle and may be reused by the next call.
        self.staging = staging.filter(|s| s.size() <= STAGING_KEEP).map(|s| (s, sys));
        self.upload_pool = Some(pool);
        self.submit_ns += submit_ns;
        self.staging_ns += staging_ns;
        self.fill_ns += fill_ns;
        self.staging_allocs += staging_allocs;
        self.uploaded_images += uploaded_images;
        self.uploaded_bytes += bytes_total;
        self.upload_chunks += chunks;
        for (i, a, why) in failed {
            if self.notes.len() < 20 {
                self.notes.push(format!("heap texture {a:#x}: {why}"));
            }
            self.failed.insert(i);
        }
        Ok(())
    }
}

fn region(t: &TexImage, src: u64, g: &Region) -> vk::BufferImageCopy {
    vk::BufferImageCopy {
        buffer_offset: src,
        buffer_row_length: 0,
        buffer_image_height: 0,
        image_subresource: vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::from_raw(u32::from(t.aspect)),
            mip_level: g.mip,
            base_array_layer: g.layer,
            layer_count: g.layers.max(1),
        },
        image_offset: vk::Offset3D::default(),
        image_extent: vk::Extent3D {
            width: g.extent[0],
            height: g.extent[1],
            depth: g.extent[2].max(1),
        },
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staging_is_right_sized() {
        const MIB: u64 = 1 << 20;
        // One Bink frame (Y 3840x2160 + 2 x 1920x1080 R8 planes): 16 MiB, not a 256 MiB chunk.
        let bink = 12150 * 1024 + 3 * 16;
        assert_eq!(staging_size(8100 * 1024, bink), 16 * MIB);
        assert_eq!(staging_size(4 * 1024, 4 * 1024), STAGING_MIN);
        assert_eq!(staging_size(17 * MIB, 17 * MIB), 32 * MIB);
        // A load: capped at the chunk size; an image over it gets exactly its bytes.
        assert_eq!(staging_size(MIB, 3 << 30), UPLOAD_CHUNK);
        assert_eq!(staging_size(300 * MIB, 3 << 30), 300 * MIB);
        // Never below the next image.
        for need in [1, 255, 16 * MIB + 1, 200 * MIB, 256 * MIB] {
            assert!(staging_size(need, 0) >= need);
        }
        // A 16 MiB steady-state buffer is kept.
        assert!(staging_size(8100 * 1024, bink) <= STAGING_KEEP);
    }

    use super::super::tex::tests::{Zeros, req};
    use super::super::tex::NoSeeds;

    /// A heap key of the linear RGBA8 64x64 one-level T# at `address` (`dimension` 1: 2D, 5:
    /// 2D array).
    fn key(address: u64, w: u32, h: u32, dimension: u8) -> HeapKey {
        HeapKey {
            dwords: req(address, w, h).tsharp,
            dimension,
            r128: false,
            depth_view: false,
        }
    }

    fn target(address: u64, w: u32, h: u32) -> TargetRef {
        TargetRef {
            address,
            width: w,
            height: h,
            format: vk::Format::R8G8B8A8_UNORM,
            aspect: aspect::COLOR,
            layers: 1,
        }
    }

    /// A heap with re-admission on.
    fn heap(budget: u64) -> HeapCpu {
        let mut h = HeapCpu::new(budget);
        h.readmit_targets = true;
        h
    }

    fn source(h: &HeapCpu, k: &HeapKey) -> Option<TexSource> {
        let v = *h.elements.get(k)?.as_ref().ok()?;
        Some(h.tex.images[h.tex.views[v].image].source.clone())
    }

    /// An element built from guest memory before its render target existed takes the target
    /// once a target of its address and extent appears (the next admission), as an element
    /// admitted with the target present does; a later key of the same surface takes it too.
    #[test]
    fn guest_element_takes_a_later_same_extent_target() {
        let k = key(0x40_0000, 64, 64, 1);
        let mut h = heap(1 << 30);
        h.admit(&[k], &Zeros, &[], &NoSeeds);
        assert_eq!(source(&h, &k), Some(TexSource::Guest));
        let used = h.used;

        let t = [target(0x40_0000, 64, 64)];
        h.admit(&[], &Zeros, &t, &NoSeeds);
        assert_eq!(source(&h, &k), Some(TexSource::Target(0)), "kept the guest image");

        // The old guest image's bytes stay counted (retired, not destroyed); the target's image
        // is the renderer's and costs the heap nothing.
        assert_eq!(h.used, used);

        // Same image as an element admitted with the target present.
        let mut fresh = heap(1 << 30);
        fresh.admit(&[k], &Zeros, &t, &NoSeeds);
        let (a, b) = (h.elements[&k].clone().unwrap(), fresh.elements[&k].clone().unwrap());
        let (ia, ib) = (&h.tex.images[h.tex.views[a].image], &fresh.tex.images[fresh.tex.views[b].image]);
        assert_eq!((ia.source.clone(), ia.extent, ia.format, ia.levels), (ib.source.clone(), ib.extent, ib.format, ib.levels));

        // Another key of the surface admitted after the target: the guest image is not reused.
        let k2 = key(0x40_0000, 64, 64, 5);
        h.admit(&[k2], &Zeros, &t, &NoSeeds);
        assert_eq!(source(&h, &k2), Some(TexSource::Target(0)));
    }

    /// A target of another address or extent changes nothing.
    #[test]
    fn other_targets_leave_guest_elements_alone() {
        let k = key(0x40_0000, 64, 64, 1);
        let mut h = heap(1 << 30);
        h.admit(&[k], &Zeros, &[], &NoSeeds);
        let before = (h.elements[&k].clone(), h.tex.images.len(), h.tex.views.len(), h.used);
        h.admit(&[], &Zeros, &[target(0x80_0000, 64, 64), target(0x40_0000, 32, 64)], &NoSeeds);
        assert_eq!((h.elements[&k].clone(), h.tex.images.len(), h.tex.views.len(), h.used), before);
        assert_eq!(source(&h, &k), Some(TexSource::Guest));
    }

    /// A surface whose heap texture is shared with storage bindings keeps it.
    #[test]
    fn shared_heap_textures_are_not_readmitted() {
        let k = key(0x40_0000, 64, 64, 1);
        let mut h = heap(1 << 30);
        h.storage_hint.insert((0x40_0000, 64, 64));
        h.admit(&[k], &Zeros, &[], &NoSeeds);
        assert_eq!(h.shared.len(), 1);
        let before = (h.elements[&k].clone(), h.tex.images.len());
        h.admit(&[], &Zeros, &[target(0x40_0000, 64, 64)], &NoSeeds);
        assert_eq!((h.elements[&k].clone(), h.tex.images.len()), before);
        assert_eq!(source(&h, &k), Some(TexSource::Guest));
    }

    /// The heap's budget is spent (live: thousands of elements over it at load): an element
    /// still takes its target, which costs the heap nothing (hra-on2: 5 kept, 0 re-admitted).
    #[test]
    fn readmit_ignores_a_spent_budget() {
        let k = key(0x40_0000, 64, 64, 1);
        let mut h = heap(64 * 64 * 4);
        h.admit(&[k], &Zeros, &[], &NoSeeds);
        assert_eq!(source(&h, &k), Some(TexSource::Guest));
        assert_eq!(h.used, h.budget, "the budget is spent");
        h.admit(&[], &Zeros, &[target(0x40_0000, 64, 64)], &NoSeeds);
        assert_eq!(source(&h, &k), Some(TexSource::Target(0)));
        assert_eq!(h.used, h.budget);
        assert_eq!((h.stats.readmit_keys, h.stats.readmit_kept), (1, 0));
    }

    /// An element whose new resolution is not the target keeps its guest image, and is tried
    /// again the next time the target appears (its image was retired by the first try). A depth
    /// element of an R32_FLOAT surface over a colour target is such an element (no depth view of
    /// a colour image).
    #[test]
    fn kept_elements_are_tried_again() {
        let mut k = key(0x40_0000, 64, 64, 1);
        k.dwords[1] = (k.dwords[1] & !(0x1FF << 20)) | (22 << 20); // 32_FLOAT
        k.depth_view = true;
        let mut h = heap(1 << 30);
        h.admit(&[k], &Zeros, &[], &NoSeeds);
        assert_eq!(source(&h, &k), Some(TexSource::Guest));
        let mut t = target(0x40_0000, 64, 64);
        t.format = vk::Format::R32_SFLOAT;
        h.admit(&[], &Zeros, std::slice::from_ref(&t), &NoSeeds);
        assert_eq!(source(&h, &k), Some(TexSource::Guest), "kept on its guest image");
        assert_eq!(h.stats.readmit_kept, 1);
        // The target goes (another surface at its slot) and comes back.
        h.admit(&[], &Zeros, &[TargetRef { address: u64::MAX, ..t.clone() }], &NoSeeds);
        h.admit(&[], &Zeros, std::slice::from_ref(&t), &NoSeeds);
        assert_eq!(h.stats.readmit_kept, 2, "not tried again");
        assert_eq!(source(&h, &k), Some(TexSource::Guest));
    }

    /// A linear R8G8B8A8 2D heap element of `w`x`h` with mip levels 0..=`last` (T# dword 3
    /// LAST_LEVEL, dword 5 MAX_MIP), from the texture tests' T# layout.
    fn mip_key(address: u64, w: u32, h: u32, last: u32) -> HeapKey {
        let mut dwords = req(address, w, h).tsharp;
        dwords[3] |= last << 16;
        dwords[5] |= last << 4;
        HeapKey { dwords, dimension: 1, r128: false, depth_view: false }
    }

    /// Elements over the residency budget are admitted at lower detail (top mips dropped)
    /// instead of null: plain ones share the budget, a directly bound one keeps full detail;
    /// with the drop off the plain one reads null.
    #[test]
    fn over_budget_elements_drop_top_mips() {
        let full = mip_key(0x100_0000, 256, 256, 4);
        let other = mip_key(0x200_0000, 256, 256, 4);
        let mut h = HeapCpu::new(u64::MAX);
        h.admit(&[full], &Zeros, &[], &NoSeeds);
        let v = h.elements[&full].clone().expect("resident");
        let ti = &h.tex.images[h.tex.views[v].image];
        let full_bytes = ti.bytes();
        assert_eq!((ti.extent, ti.levels), ([256, 256, 1], 5));

        // Two plain elements, room for one and a quarter: the batch shares the budget, both
        // drop one level.
        let budget = full_bytes + full_bytes / 4 + full_bytes / 16;
        let mut h = HeapCpu::new(budget);
        h.admit(&[full, other], &Zeros, &[], &NoSeeds);
        for k in [full, other] {
            let t = &h.tex.images[h.tex.views[h.elements[&k].clone().expect("resident")].image];
            assert_eq!((t.extent, t.levels), ([128, 128, 1], 4));
        }
        assert_eq!((h.tex.mip_dropped, h.stats.batch_drop_max), (2, 1));

        // A directly bound texture (rank 1) keeps full detail; it fills over three quarters of
        // the budget, so the plain one drops three levels (occupancy share).
        let mut h = HeapCpu::new(budget);
        h.direct.insert(full.address());
        h.admit(&[full, other], &Zeros, &[], &NoSeeds);
        let a = &h.tex.images[h.tex.views[h.elements[&full].clone().expect("full")].image];
        assert_eq!((a.extent, a.levels), ([256, 256, 1], 5), "direct element keeps full detail");
        let vb = h.elements[&other].clone().expect("lower detail, not null");
        let b = &h.tex.images[h.tex.views[vb].image];
        assert_eq!((b.extent, b.levels), ([32, 32, 1], 2));
        assert!(b.regions.iter().all(|r| r.mip < 2) && !b.regions.is_empty());
        assert_eq!(b.regions.iter().find(|r| r.mip == 0).map(|r| r.extent), Some([32, 32, 1]));
        assert_eq!(h.tex.views[vb].base_level, 0);
        assert!(h.tex.views[vb].level_count <= 2);
        assert!(b.bytes() <= full_bytes / 64 + 64, "{} of {}", b.bytes(), full_bytes);
        assert_eq!(h.used, full_bytes + b.bytes());
        assert!(h.used <= h.budget);
        assert_eq!((h.tex.mip_dropped, h.tex.mip_dropped_levels), (1, 3));

        // Drop off: the same budget leaves the plain element null.
        let mut h = HeapCpu::new(budget);
        h.max_mip_drop = 0;
        h.direct.insert(full.address());
        h.admit(&[full, other], &Zeros, &[], &NoSeeds);
        assert!(h.elements[&other].is_err());
        assert_eq!(h.tex.mip_dropped, 0);
    }

    /// A released element is evicted when a new one needs its room: its image is retired (for
    /// the device half) and the bytes go back to the budget; one still in use is not.
    #[test]
    fn released_elements_make_room() {
        let (a, b, c) = (
            mip_key(0x100_0000, 256, 256, 0),
            mip_key(0x200_0000, 256, 256, 0),
            mip_key(0x300_0000, 256, 256, 0),
        );
        let one = 256 * 256 * 4;
        let mut h = HeapCpu::new(2 * one);
        h.max_mip_drop = 0;
        h.admit(&[a, b], &Zeros, &[], &NoSeeds);
        assert_eq!(h.used, 2 * one);
        // Full, nothing released: c reads null.
        h.admit(&[c], &Zeros, &[], &NoSeeds);
        assert!(h.elements[&c].is_err());
        // a released, then used again: still not evictable.
        h.element_released(&a);
        h.element_used(&a);
        h.elements.remove(&c);
        h.admit(&[c], &Zeros, &[], &NoSeeds);
        assert!(h.elements[&c].is_err());
        // b released: c takes its room.
        let ib = h.tex.views[h.elements[&b].clone().expect("b")].image;
        h.element_released(&b);
        h.elements.remove(&c);
        h.admit(&[c], &Zeros, &[], &NoSeeds);
        assert!(h.elements[&c].is_ok(), "{:?}", h.elements[&c]);
        assert!(!h.elements.contains_key(&b));
        assert_eq!((h.used, h.stats.evicted, h.stats.evicted_bytes), (2 * one, 1, one));
        assert_eq!(h.retire_open.images, vec![ib]);
        assert!(h.tex.is_retired(ib));
        // b seen again: admitted anew (a new image), not the retired one.
        h.element_released(&c);
        h.admit(&[b], &Zeros, &[], &NoSeeds);
        let ib2 = h.tex.views[h.elements[&b].clone().expect("b again")].image;
        assert_ne!(ib2, ib);
    }

    #[test]
    fn upload_times_difference() {
        let a = UploadTimes { upload_ns: 10, fill_ns: 4, uploaded_images: 3, ..Default::default() };
        let b = UploadTimes { upload_ns: 25, fill_ns: 4, uploaded_images: 6, staging_allocs: 1, ..Default::default() };
        let d = b.since(&a);
        assert_eq!((d.upload_ns, d.fill_ns, d.uploaded_images, d.staging_allocs), (15, 0, 3, 1));
        assert_eq!(a.since(&b).upload_ns, 0);
        let h = HeapDevice { submit_ns: 7, uploaded_bytes: 9, ..Default::default() };
        assert_eq!((h.times().submit_ns, h.times().uploaded_bytes, h.staging_bytes()), (7, 9, 0));
    }
}
