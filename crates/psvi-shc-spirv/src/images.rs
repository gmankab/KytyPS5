// GPL-2.0-only. Image and sampler declarations as the backend binds them (SHCBIND), and the image
// operations on them.
//
// Reference (KytyPS5 translator, GPL-2.0):
// - binding kind of an image: DescriptorBindingForImage, ir/ShaderIR.h:592-660 (float 1-7, uint
//   8-14, sint 15-21, depth-compare float 22-28, storage float 29-34, storage uint 35-40, atomic
//   uint 41-45, atomic64 46-50; base + dimension slot);
// - one array variable per kind, element type = the first image of the kind, length = the sum of
//   the mip counts, an image's element = running sum in resource order: DefineDescriptors /
//   DefineImageArray, backend/spirv/spirvEmitterModule.cpp:224-268, :388-404;
// - element type: ImageType, spirvEmitterAnalysis.cpp:109-143 (1D images are host 2D images one
//   texel high, all others 2D or 3D; Depth = depth compare; Sampled 1/2; format Unknown except
//   R32ui/R64ui for atomics), ImageDimensions table spirvEmitterInternal.h:51-59;
// - samplers: one array at kind 51, element = sampler index (spirvEmitterModule.cpp:366-372,
//   LoadSamplerDescriptor spirvEmitterAnalysis.cpp:178-192);
// - the image facts (numeric class, dimension, mip count, heap, conversion format) come from the
//   module's specialization (ApplyResourceSpecialization, ResourceMaterialization.cpp:2338-2367).

use crate::builder::{SpirvBuilder, deco, op, storage};
use crate::builder::glsl;
use psvi_shc_ir::{IrProgram, Stage};
use std::collections::{BTreeMap, HashMap};

/// `Decoder::ImageDimension` numbering (ShaderDecoder.h:845-854).
pub mod dim {
    pub const D1: u32 = 1;
    pub const D1_ARRAY: u32 = 2;
    pub const D2: u32 = 3;
    pub const D3: u32 = 4;
    pub const D2_ARRAY: u32 = 5;
    pub const D2_MSAA: u32 = 6;
    pub const D2_MSAA_ARRAY: u32 = 7;
}

/// `Prospero::TextureNumericClass` (gpu_format.h:35).
pub mod numeric {
    pub const FLOAT: u32 = 1;
    pub const UINT: u32 = 2;
    pub const SINT: u32 = 3;
}

/// Capabilities the image operations need.
pub mod cap {
    pub const IMAGE_GATHER_EXTENDED: u32 = 25;
    pub const STORAGE_IMAGE_MULTISAMPLE: u32 = 27;
    pub const STORAGE_IMAGE_READ_WITHOUT_FORMAT: u32 = 55;
    pub const STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: u32 = 56;
}

/// `ImageDimensionInfo` (spirvEmitterInternal.h:41-59).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DimInfo {
    /// SPIR-V Dim (1 = 2D, 2 = 3D)
    pub spirv_dim: u32,
    /// guest coordinate components (incl. the layer)
    pub coords: u32,
    /// guest spatial components (offsets, derivatives)
    pub spatial: u32,
    pub arrayed: bool,
    pub ms: bool,
    /// 1D: a host 2D image one texel high (a host row coordinate follows x)
    pub one_dim: bool,
}

pub const fn dim_info(d: u32) -> Option<DimInfo> {
    let (spirv_dim, coords, spatial, arrayed, ms, one_dim) = match d {
        dim::D1 => (1, 1, 1, false, false, true),
        dim::D1_ARRAY => (1, 2, 1, true, false, true),
        dim::D2 => (1, 2, 2, false, false, false),
        dim::D2_ARRAY => (1, 3, 2, true, false, false),
        dim::D3 => (2, 3, 3, false, false, false),
        dim::D2_MSAA => (1, 2, 2, false, true, false),
        dim::D2_MSAA_ARRAY => (1, 3, 2, true, true, false),
        _ => return None,
    };
    Some(DimInfo { spirv_dim, coords, spatial, arrayed, ms, one_dim })
}

impl DimInfo {
    /// host coordinate components (a 1D image gets its row)
    pub const fn host_coords(&self) -> u32 {
        self.coords + if self.one_dim { 1 } else { 0 }
    }
}

/// The reference's binding kind of an image (DescriptorBindingForImage, ShaderIR.h:592-660), or
/// `None` where the reference refuses the image.
pub fn binding_kind(numeric_class: u32, depth: bool, storage: bool, atomic: bool, atomic64: bool, d: u32) -> Option<u32> {
    const FIRST_COMPARE: u32 = 22;
    const STORAGE_FLOAT: u32 = 29;
    const STORAGE_UINT: u32 = STORAGE_FLOAT + 6;
    const ATOMIC_UINT: u32 = STORAGE_UINT + 6;
    let base = if !storage {
        if atomic || (depth && numeric_class != numeric::FLOAT) {
            return None;
        }
        match numeric_class {
            numeric::FLOAT => {
                if depth {
                    FIRST_COMPARE
                } else {
                    1
                }
            }
            numeric::UINT => 8,
            numeric::SINT => 15,
            _ => return None,
        }
    } else if atomic {
        if numeric_class != numeric::UINT {
            return None;
        }
        ATOMIC_UINT + if atomic64 { 5 } else { 0 }
    } else {
        match numeric_class {
            numeric::FLOAT => STORAGE_FLOAT,
            numeric::UINT => STORAGE_UINT,
            _ => return None,
        }
    };
    let slot = match d {
        dim::D1 => 0,
        dim::D1_ARRAY => 1,
        dim::D2 => 2,
        dim::D2_ARRAY => 3,
        dim::D2_MSAA if atomic => return None,
        dim::D2_MSAA => {
            if storage {
                5
            } else {
                4
            }
        }
        dim::D2_MSAA_ARRAY if storage => return None,
        dim::D2_MSAA_ARRAY => 5,
        dim::D3 => {
            if storage {
                4
            } else {
                6
            }
        }
        _ => return None,
    };
    Some(base + slot)
}

/// One image of the program as the reference declares and indexes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSlot {
    pub kind: u32,
    /// element of the kind's array (descriptor_index)
    pub index: u32,
    pub numeric_class: u32,
    pub dimension: u32,
    pub info: DimInfo,
    pub depth: bool,
    pub storage: bool,
    pub atomic: bool,
    pub cube: bool,
    pub mip_count: u32,
    pub mip_dynamic: bool,
    /// specialization conversion format (0: none); `Prospero::BufferFormat` numbering
    pub conversion_format: u32,
    /// specialization shader swizzle, 3 bits per component (0 or 0xfac: identity)
    pub shader_swizzle: u32,
    /// specialization sRGB decode format (0: none): 128 = k8Srgb, 129 = k8_8Srgb
    pub srgb_decode: u32,
}

/// Why an image has no slot (its operations give zero; recorded as a gap).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NoSlot {
    /// resident image heap (set 1), not lowered
    Heap,
    /// the reference refuses this combination
    Refused,
}

/// Plans the reference's slots of the program's images (pure; no SPIR-V).
pub fn plan(ir: &IrProgram) -> (Vec<Result<ImageSlot, NoSlot>>, BTreeMap<u32, u32>) {
    let spec = ir.specialization.as_ref();
    let mut counts: BTreeMap<u32, u32> = BTreeMap::new();
    let mut out = Vec::with_capacity(ir.resources.images.len());
    for (i, img) in ir.resources.images.iter().enumerate() {
        let s = spec.and_then(|s| s.images.get(i));
        let mut atomic = img.access.atomic;
        let storage = img.storage;
        // emulated 8-bit atomics bind the plain storage view (ShaderIR.h:318-330)
        if atomic && s.is_some_and(|s| s.conversion_format == 5) {
            atomic = false;
        }
        let numeric_class = s.map_or(if atomic { numeric::UINT } else { numeric::FLOAT }, |s| s.numeric_class);
        let dimension = s.map_or(crate::images::ref_dimension(img.dimension), |s| s.dimension);
        if s.is_some_and(|s| s.heap) {
            out.push(Err(NoSlot::Heap));
            continue;
        }
        let mip_count = s.map_or(1, |s| s.mip_count.max(1));
        let mip_count = if img.mip_dynamic { mip_count } else { 1 };
        let (Some(kind), Some(info)) =
            (binding_kind(numeric_class, img.is_depth_compare, storage, atomic, false, dimension), dim_info(dimension))
        else {
            out.push(Err(NoSlot::Refused));
            continue;
        };
        let c = counts.entry(kind).or_default();
        let index = *c;
        *c += mip_count;
        out.push(Ok(ImageSlot {
            kind,
            index,
            numeric_class,
            dimension,
            info,
            depth: img.is_depth_compare,
            storage,
            atomic,
            cube: s.map_or(img.is_cube, |s| s.cube),
            mip_count,
            mip_dynamic: img.mip_dynamic,
            conversion_format: s.map_or(0, |s| s.conversion_format),
            shader_swizzle: s.map_or(0, |s| s.shader_swizzle),
            srgb_decode: s.map_or(0, |s| s.srgb_decode),
        }));
    }
    (out, counts)
}

/// The decoder's dimension as the reference numbers it.
pub fn ref_dimension(d: psvi_shc_ir::ImageDimension) -> u32 {
    use psvi_shc_ir::ImageDimension as D;
    match d {
        D::Unknown => 0,
        D::Dim1D => dim::D1,
        D::Dim1DArray => dim::D1_ARRAY,
        D::Dim2D => dim::D2,
        D::Dim3D => dim::D3,
        D::Dim2DArray => dim::D2_ARRAY,
        D::Dim2DMsaa => dim::D2_MSAA,
        D::Dim2DMsaaArray => dim::D2_MSAA_ARRAY,
    }
}

/// Deduplicating cache of non-aggregate SPIR-V types (a second identical OpTypeVector etc. is
/// invalid), seeded with the emitter's core types.
#[derive(Default)]
pub struct TypeCache {
    map: HashMap<Vec<u32>, u32>,
}

impl TypeCache {
    pub fn seed(&mut self, opcode: u16, operands: &[u32], id: u32) {
        let mut k = vec![u32::from(opcode)];
        k.extend_from_slice(operands);
        self.map.insert(k, id);
    }
    pub fn get(&mut self, b: &mut SpirvBuilder, opcode: u16, operands: &[u32]) -> u32 {
        let mut k = vec![u32::from(opcode)];
        k.extend_from_slice(operands);
        if let Some(&id) = self.map.get(&k) {
            return id;
        }
        let id = b.alloc_id();
        let mut ops = vec![id];
        ops.extend_from_slice(operands);
        SpirvBuilder::emit_into(&mut b.types_globals, opcode, &ops);
        self.map.insert(k, id);
        id
    }
}

/// Core ids the image code needs from the emitter.
#[derive(Clone, Copy, Debug)]
pub struct Base {
    pub ty_u32: u32,
    pub ty_i32: u32,
    pub ty_f32: u32,
    pub ty_v4f32: u32,
    pub ty_v4u32: u32,
    pub ty_bool: u32,
    /// GLSL.std.450 extended instruction set import
    pub glsl: u32,
}

/// One declared kind array.
#[derive(Clone, Copy, Debug)]
pub struct KindDecl {
    pub var: u32,
    pub ty_img: u32,
    pub ty_ptr_elem: u32,
    pub ty_sampled: u32,
}

/// The declared images and samplers of one module.
pub struct ImageDecls {
    pub slots: Vec<Result<ImageSlot, NoSlot>>,
    pub kinds: BTreeMap<u32, KindDecl>,
    pub sampler_var: Option<u32>,
    pub ty_sampler: u32,
    pub ty_ptr_sampler: u32,
    pub base: Base,
    pub types: TypeCache,
    /// capabilities the operations need (added once by the emitter)
    pub caps: std::collections::BTreeSet<u32>,
    /// host exposes R8 sRGB views (no decode math needed for k8Srgb)
    pub r8_srgb_views: bool,
    /// host exposes R8G8 sRGB views (no decode math needed for k8_8Srgb)
    pub r8g8_srgb_views: bool,
}

pub fn native_binding(stage: Stage, kind: u32) -> u32 {
    crate::native_binding(stage, kind)
}

fn cu(b: &mut SpirvBuilder, cache: &mut HashMap<u32, u32>, ty_u32: u32, v: u32) -> u32 {
    if let Some(&id) = cache.get(&v) {
        return id;
    }
    let id = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT, &[ty_u32, id, v]);
    cache.insert(v, id);
    id
}

impl ImageDecls {
    /// Declares the kind arrays and the sampler array; updates the descriptor counts and mask.
    pub fn declare(
        b: &mut SpirvBuilder,
        ir: &IrProgram,
        base: Base,
        mut types: TypeCache,
        u32c: &mut HashMap<u32, u32>,
        descriptor_counts: &mut [u32],
        descriptor_mask: &mut u64,
    ) -> Self {
        let (slots, counts) = plan(ir);
        let mut kinds = BTreeMap::new();
        let mut caps = std::collections::BTreeSet::new();
        for (&kind, &count) in &counts {
            let Some(first) = slots.iter().filter_map(|s| s.as_ref().ok()).find(|s| s.kind == kind) else { continue };
            let sampled_ty = match first.numeric_class {
                numeric::UINT => base.ty_u32,
                numeric::SINT => base.ty_i32,
                _ => base.ty_f32,
            };
            let format = if first.atomic { 33 } else { 0 }; // R32ui / Unknown
            let i = first.info;
            if first.storage && i.ms {
                caps.insert(cap::STORAGE_IMAGE_MULTISAMPLE);
            }
            let ty_img = types.get(
                b,
                op::TYPE_IMAGE,
                &[sampled_ty, i.spirv_dim, u32::from(first.depth), u32::from(i.arrayed), u32::from(i.ms), if first.storage { 2 } else { 1 }, format],
            );
            let c = cu(b, u32c, base.ty_u32, count);
            let ty_arr = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_ARRAY, &[ty_arr, ty_img, c]);
            let ty_ptr_arr = types.get(b, op::TYPE_POINTER, &[storage::UNIFORM_CONSTANT, ty_arr]);
            let ty_ptr_elem = types.get(b, op::TYPE_POINTER, &[storage::UNIFORM_CONSTANT, ty_img]);
            let var = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::VARIABLE, &[ty_ptr_arr, var, storage::UNIFORM_CONSTANT]);
            b.decorate(var, deco::DESCRIPTOR_SET, &[0]);
            b.decorate(var, deco::BINDING, &[native_binding(ir.stage, kind)]);
            let ty_sampled = if first.storage { 0 } else { types.get(b, op::TYPE_SAMPLED_IMAGE, &[ty_img]) };
            if let Some(dc) = descriptor_counts.get_mut(kind as usize) {
                *dc = count;
            }
            *descriptor_mask |= 1u64 << kind;
            kinds.insert(kind, KindDecl { var, ty_img, ty_ptr_elem, ty_sampled });
        }
        let mut sampler_var = None;
        let (mut ty_sampler, mut ty_ptr_sampler) = (0, 0);
        let n_samplers = ir.resources.samplers.len() as u32;
        if n_samplers > 0 {
            ty_sampler = types.get(b, op::TYPE_SAMPLER, &[]);
            ty_ptr_sampler = types.get(b, op::TYPE_POINTER, &[storage::UNIFORM_CONSTANT, ty_sampler]);
            let c = cu(b, u32c, base.ty_u32, n_samplers);
            let ty_arr = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_ARRAY, &[ty_arr, ty_sampler, c]);
            let ty_ptr_arr = types.get(b, op::TYPE_POINTER, &[storage::UNIFORM_CONSTANT, ty_arr]);
            let var = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::VARIABLE, &[ty_ptr_arr, var, storage::UNIFORM_CONSTANT]);
            b.decorate(var, deco::DESCRIPTOR_SET, &[0]);
            b.decorate(var, deco::BINDING, &[native_binding(ir.stage, crate::KIND_SAMPLERS)]);
            if let Some(dc) = descriptor_counts.get_mut(crate::KIND_SAMPLERS as usize) {
                *dc = n_samplers;
            }
            *descriptor_mask |= 1u64 << crate::KIND_SAMPLERS;
            sampler_var = Some(var);
        }
        Self { slots, kinds, sampler_var, ty_sampler, ty_ptr_sampler, base, types, caps, r8_srgb_views: false, r8g8_srgb_views: false }
    }

    /// Gap classes of the declared images (operations the module does not compute as the
    /// reference does).
    pub fn gaps(&self, ir: &IrProgram) -> Vec<&'static str> {
        let mut g = Vec::new();
        // Heap images whose indirect candidates are missing cannot be lowered by the emitter.
        // Heap images with indirect candidates are lowered per operation in lib.rs; any
        // individual heap op that cannot be lowered (e.g. missing key or atomic) adds this gap.
        let unlowered_heap = self.slots.iter().enumerate().any(|(i, slot)| {
            *slot == Err(NoSlot::Heap)
                && !ir
                    .resources
                    .images
                    .get(i)
                    .and_then(|img| img.indirect.as_ref())
                    .is_some_and(|ind| ind.heap && ind.indirect_resources.len() >= 2)
        });
        if unlowered_heap {
            g.push("heap image (emitter)");
        }
        if self.slots.contains(&Err(NoSlot::Refused)) {
            g.push("image kind the reference refuses");
        }
        if self.slots.iter().filter_map(|s| s.as_ref().ok()).any(|s| s.mip_dynamic && s.mip_count > 1) {
            g.push("image with dynamic mip selection (mip 0 used)");
        }
        let spec = ir.specialization.as_ref();
        if spec.is_some_and(|s| {
            s.images.iter().take(ir.resources.images.len()).any(|i| {
                // non-packed uscaled conversions lower (texel_to_bits); packed formats, other
                // component types and sRGB decode do not
                match crate::format_info(i.conversion_format) {
                    Some(info) if i.conversion_format != 0 => info.kind != 4 || info.packed,
                    None => i.conversion_format != 0,
                    _ => false,
                }
            })
        }) {
            g.push("image format conversion (packed/non-uscaled) not lowered");
        }
        g
    }

    pub fn slot(&self, image: u32) -> Option<ImageSlot> {
        self.slots.get(image as usize).and_then(|s| s.as_ref().ok()).copied()
    }

    /// Loads the image descriptor of `image` (element `index + mip`).
    pub fn load_image(&mut self, b: &mut SpirvBuilder, u32c: &mut HashMap<u32, u32>, image: u32) -> Option<(u32, ImageSlot, KindDecl)> {
        let s = self.slot(image)?;
        let k = *self.kinds.get(&s.kind)?;
        let idx = cu(b, u32c, self.base.ty_u32, s.index);
        let ptr = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[k.ty_ptr_elem, ptr, k.var, idx]);
        let v = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[k.ty_img, v, ptr]);
        Some((v, s, k))
    }

    /// Pointer to the image element (for OpImageTexelPointer).
    pub fn image_pointer(&mut self, b: &mut SpirvBuilder, u32c: &mut HashMap<u32, u32>, image: u32) -> Option<(u32, ImageSlot)> {
        let s = self.slot(image)?;
        let k = *self.kinds.get(&s.kind)?;
        let idx = cu(b, u32c, self.base.ty_u32, s.index);
        let ptr = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[k.ty_ptr_elem, ptr, k.var, idx]);
        Some((ptr, s))
    }

    /// Loads sampler `sampler`.
    pub fn load_sampler(&mut self, b: &mut SpirvBuilder, u32c: &mut HashMap<u32, u32>, sampler: u32) -> Option<u32> {
        let var = self.sampler_var?;
        let idx = cu(b, u32c, self.base.ty_u32, sampler);
        let ptr = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::ACCESS_CHAIN, &[self.ty_ptr_sampler, ptr, var, idx]);
        let v = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[self.ty_sampler, v, ptr]);
        Some(v)
    }

    /// Vector type of `n` components of `scalar` (n = 1: the scalar).
    pub fn vec(&mut self, b: &mut SpirvBuilder, scalar: u32, n: u32) -> u32 {
        if n <= 1 {
            scalar
        } else {
            self.types.get(b, op::TYPE_VECTOR, &[scalar, n])
        }
    }

    /// The texel vector type of an image's numeric class.
    pub fn texel_type(&mut self, b: &mut SpirvBuilder, s: &ImageSlot) -> u32 {
        let scalar = match s.numeric_class {
            numeric::UINT => self.base.ty_u32,
            numeric::SINT => self.base.ty_i32,
            _ => self.base.ty_f32,
        };
        self.vec(b, scalar, 4)
    }

    /// Converts a texel of the image's class to the IR's `vec4<f32>` bits. A uscaled conversion
    /// format backed by a unorm view scales the filtered components to the guest's integer-valued
    /// floats and applies the shader swizzle (UnpackImageTexel, spirvEmitterImage.cpp:444-506);
    /// packed conversion formats and depth-bit reads are not lowered.
    pub fn texel_to_bits(
        &mut self,
        b: &mut SpirvBuilder,
        f32c: &mut HashMap<u32, u32>,
        s: &ImageSlot,
        texel: u32,
    ) -> u32 {
        if s.numeric_class == numeric::FLOAT && !s.depth {
            if let Some(info) = crate::format_info(s.conversion_format).filter(|i| i.kind == 4 && !i.packed) {
                return self.convert_uscaled_texel(b, f32c, s, texel, &info);
            }
            if s.srgb_decode != 0 && !(if s.srgb_decode == 128 { self.r8_srgb_views } else { self.r8g8_srgb_views }) {
                return self.decode_srgb(b, f32c, texel);
            }
            return texel;
        }
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[self.base.ty_v4f32, id, texel]);
        id
    }

    /// The non-packed uscaled conversion: filtered unorm components scaled by the format maximum,
    /// components past the format's count replicated modulo, then the shader swizzle with float
    /// constants (UnpackImageTexel, spirvEmitterImage.cpp:463-506).
    fn convert_uscaled_texel(
        &mut self,
        b: &mut SpirvBuilder,
        f32c: &mut HashMap<u32, u32>,
        s: &ImageSlot,
        texel: u32,
        info: &crate::FmtInfo,
    ) -> u32 {
        let tf = self.base.ty_f32;
        let mut components = [0u32; 4];
        for (c, slot) in components.iter_mut().enumerate() {
            let src = c % info.count as usize;
            let x = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_EXTRACT, &[tf, x, texel, src as u32]);
            let max = self.cf(b, f32c, ((1u32 << info.bits[src]) - 1) as f32);
            let scaled = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.functions, op::F_MUL, &[tf, scaled, x, max]);
            *slot = scaled;
        }
        let zero = self.cf(b, f32c, 0.0);
        let one = self.cf(b, f32c, 1.0);
        let mut selected = [zero; 4];
        for (c, slot) in selected.iter_mut().enumerate() {
            let selector = (s.shader_swizzle >> (c as u32 * 3)) & 7;
            *slot = if selector == 1 {
                one
            } else if selector >= 4 {
                components[(selector - 4) as usize]
            } else if s.shader_swizzle == 0 || s.shader_swizzle == 0xfac {
                components[c]
            } else {
                zero
            };
        }
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &[self.base.ty_v4f32, id, selected[0], selected[1], selected[2], selected[3]]);
        id
    }

    /// 8 and 8_8 sRGB decode after filtering where the device has no sRGB view of them
    /// (DecodeSrgb, spirvEmitterImage.cpp:401-432): the linear segment below 0.04045, the
    /// pow((x + 0.055) / 1.055, 2.4) curve above. Correctly rounded multiplies keep 0 and 1.
    fn decode_srgb(&mut self, b: &mut SpirvBuilder, f32c: &mut HashMap<u32, u32>, value: u32) -> u32 {
        let ty = self.base.ty_v4f32;
        let glsl = self.base.glsl;
        // scalar constants, the bool vector type and the splat composites first: after them no
        // ImageDecls state is needed inside the emission closures
        let scalars: Vec<u32> = [0.055f32, 1.0 / 1.055, 2.4, 0.04045, 1.0 / 12.92].into_iter().map(|x| self.cf(b, f32c, x)).collect();
        let ty_bv4 = self.types.get(b, op::TYPE_VECTOR, &[self.base.ty_bool, 4]);
        let splats: Vec<u32> = scalars
            .into_iter()
            .map(|s| {
                let id = b.alloc_id();
                SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT_COMPOSITE, &[ty, id, s, s, s, s]);
                id
            })
            .collect();
        let [c0055, c1055, c24, cth, clin] = splats.try_into().unwrap();
        let bin = |b: &mut SpirvBuilder, opc: u16, x: u32, y: u32| {
            let id = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.functions, opc, &[ty, id, x, y]);
            id
        };
        let sum = bin(b, op::F_ADD, value, c0055);
        let scaled = bin(b, op::F_MUL, sum, c1055);
        let curve = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::EXT_INST, &[ty, curve, glsl, glsl::POW, scaled, c24]);
        let low = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::F_ORD_LESS_THAN_EQUAL, &[ty_bv4, low, value, cth]);
        let linear = bin(b, op::F_MUL, value, clin);
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::SELECT, &[ty, id, low, linear, curve]);
        id
    }

    /// Integer coordinates for fetch/read/write/texel pointer: guest components (u32 bits) with a
    /// 1D image's row 0 inserted after x (CoordU32, spirvEmitterImage.cpp:181-196).
    pub fn coord_u32(&mut self, b: &mut SpirvBuilder, u32c: &mut HashMap<u32, u32>, s: &ImageSlot, guest: &[u32]) -> u32 {
        let zero = cu(b, u32c, self.base.ty_u32, 0);
        let mut v = vec![guest.first().copied().unwrap_or(zero)];
        if s.info.one_dim {
            v.push(zero);
        }
        for i in 1..s.info.coords as usize {
            v.push(guest.get(i).copied().unwrap_or(zero));
        }
        self.construct(b, self.base.ty_u32, &v)
    }

    /// Float coordinates for sampling (CoordF32, spirvEmitterImage.cpp:150-175): guest bits as
    /// f32, a 1D image's row centre 0.5 after x; cube images (2D arrays with the cube flag) take
    /// face coordinates minus one and the guest face as host layer.
    pub fn coord_f32(
        &mut self,
        b: &mut SpirvBuilder,
        u32c: &mut HashMap<u32, u32>,
        f32c: &mut HashMap<u32, u32>,
        s: &ImageSlot,
        guest: &[u32],
    ) -> u32 {
        let fz = self.cf(b, f32c, 0.0);
        let tf = self.base.ty_f32;
        let as_f = |b: &mut SpirvBuilder, v: Option<&u32>| match v {
            Some(&v) => {
                let id = b.alloc_id();
                SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[tf, id, v]);
                id
            }
            None => fz,
        };
        let mut v = vec![as_f(b, guest.first())];
        if s.info.one_dim {
            v.push(self.cf(b, f32c, 0.5));
        }
        for i in 1..s.info.coords as usize {
            v.push(as_f(b, guest.get(i)));
        }
        if s.cube && s.info.arrayed && v.len() == 3 {
            // CubeAxis / CubeLayer (spirvEmitterImage.cpp:126-148)
            let one = self.cf(b, f32c, 1.0);
            for c in v.iter_mut().take(2) {
                let id = b.alloc_id();
                SpirvBuilder::emit_into(&mut b.functions, op::F_SUB, &[tf, id, *c, one]);
                *c = id;
            }
            let tu = self.base.ty_u32;
            let guest_face = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.functions, op::CONVERT_F_TO_U, &[tu, guest_face, v[2]]);
            let c3 = cu(b, u32c, tu, 3);
            let c1 = cu(b, u32c, tu, 1);
            let sh = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[tu, sh, guest_face, c3]);
            let pad = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[tu, pad, sh, c1]);
            let host = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.functions, op::I_SUB, &[tu, host, guest_face, pad]);
            let hf = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.functions, op::CONVERT_U_TO_F, &[tf, hf, host]);
            v[2] = hf;
        }
        self.construct(b, tf, &v)
    }

    /// Texel offset operand (PackedOffset, spirvEmitterImage.cpp:328-363): signed six-bit offsets
    /// in the low bits of each byte, a 1D image's host row taking none. A constant becomes
    /// ConstOffset (0x8), else Offset (0x10, ImageGatherExtended).
    pub fn offset_operand(&mut self, b: &mut SpirvBuilder, u32c: &mut HashMap<u32, u32>, s: &ImageSlot, value: u32, constant: Option<u32>) -> (u32, u32) {
        let ti = self.base.ty_i32;
        let n = s.info.spatial as usize;
        let mut comps: Vec<u32> = Vec::with_capacity(n + 1);
        let const_i = |b: &mut SpirvBuilder, v: i32| {
            let id = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT, &[ti, id, v as u32]);
            id
        };
        if let Some(c) = constant {
            for i in 0..n {
                let bits = (c >> (i * 8)) & 0x3f;
                comps.push(const_i(b, (bits ^ 0x20) as i32 - 0x20));
            }
            if s.info.one_dim {
                comps.insert(1, const_i(b, 0));
            }
            let ty = self.vec(b, ti, comps.len() as u32);
            let id = b.alloc_id();
            let mut ops = vec![ty, id];
            ops.extend(&comps);
            SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT_COMPOSITE, &ops);
            return (0x8, id);
        }
        self.caps.insert(cap::IMAGE_GATHER_EXTENDED);
        let packed = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[ti, packed, value]);
        let six = cu(b, u32c, self.base.ty_u32, 6);
        for i in 0..n {
            let at = cu(b, u32c, self.base.ty_u32, 8 * i as u32);
            let id = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.functions, op::BIT_FIELD_S_EXTRACT, &[ti, id, packed, at, six]);
            comps.push(id);
        }
        if s.info.one_dim {
            comps.insert(1, const_i(b, 0));
        }
        (0x10, self.construct(b, ti, &comps))
    }

    /// Derivative operands (Grad, 0x4): d/dx and d/dy over the spatial components, a 1D image's
    /// host row with zero derivative.
    pub fn grad_operands(&mut self, b: &mut SpirvBuilder, f32c: &mut HashMap<u32, u32>, s: &ImageSlot, grad: &[u32]) -> (u32, u32) {
        let n = s.info.spatial as usize;
        let tf = self.base.ty_f32;
        let fz = self.cf(b, f32c, 0.0);
        let half = |b: &mut SpirvBuilder, this: &mut Self, first: usize| {
            let mut v: Vec<u32> = (0..n)
                .map(|i| match grad.get(first + i) {
                    Some(&g) => {
                        let id = b.alloc_id();
                        SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[tf, id, g]);
                        id
                    }
                    None => fz,
                })
                .collect();
            if s.info.one_dim {
                v.insert(1, fz);
            }
            this.construct(b, tf, &v)
        };
        let dx = half(b, self, 0);
        let dy = half(b, self, n);
        (dx, dy)
    }

    pub fn construct(&mut self, b: &mut SpirvBuilder, scalar: u32, v: &[u32]) -> u32 {
        if v.len() == 1 {
            return v[0];
        }
        let ty = self.vec(b, scalar, v.len() as u32);
        let id = b.alloc_id();
        let mut ops = vec![ty, id];
        ops.extend_from_slice(v);
        SpirvBuilder::emit_into(&mut b.functions, op::COMPOSITE_CONSTRUCT, &ops);
        id
    }

    pub fn cf(&mut self, b: &mut SpirvBuilder, f32c: &mut HashMap<u32, u32>, x: f32) -> u32 {
        let bits = x.to_bits();
        if let Some(&id) = f32c.get(&bits) {
            return id;
        }
        let id = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT, &[self.base.ty_f32, id, bits]);
        f32c.insert(bits, id);
        id
    }
}

/// Emits the slot word read for a heap image (EmitImageHeapEntry equivalent,
/// spirvEmitterMemoryHelpers.cpp:63-81). Returns the slot word value.
///
/// The slot word format is `kind << 20 | element`. Element 0 is the null descriptor.
///
/// Parameters:
/// - `var_flat_srt`: the flattened SRT variable
/// - `indirect_mapping_offset`: flattened-SRT word index of the mapping
/// - `key`: the byte key value
///
/// Reference: spirvEmitterMemoryHelpers.cpp:63-81
#[allow(clippy::too_many_arguments)]
pub fn emit_heap_slot_word(
    b: &mut SpirvBuilder,
    u32c: &mut HashMap<u32, u32>,
    var_flat_srt: u32,
    ty_bool: u32,
    ty_u32: u32,
    ty_u64: u32,
    ty_ptr_ssbo_u32: u32,
    ty_ptr_psb_u32: u32,
    c0: u32,
    indirect_mapping_offset: u32,
    key: u32,
) -> u32 {
    // mapping[0] = count (used for clamping)
    let c_offset0 = cu(b, u32c, ty_u32, indirect_mapping_offset);
    let count_ptr = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.functions,
        op::ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, count_ptr, var_flat_srt, c0, c_offset0],
    );
    let count = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, count, count_ptr]);

    // mapping[1] = address LOW, mapping[2] = address HIGH (PackU64(low, high) signature)
    let c_offset1 = cu(b, u32c, ty_u32, indirect_mapping_offset + 1);
    let addr_lo_ptr = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.functions,
        op::ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, addr_lo_ptr, var_flat_srt, c0, c_offset1],
    );
    let addr_lo = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, addr_lo, addr_lo_ptr]);

    let c_offset2 = cu(b, u32c, ty_u32, indirect_mapping_offset + 2);
    let addr_hi_ptr = b.alloc_id();
    SpirvBuilder::emit_into(
        &mut b.functions,
        op::ACCESS_CHAIN,
        &[ty_ptr_ssbo_u32, addr_hi_ptr, var_flat_srt, c0, c_offset2],
    );
    let addr_hi = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, addr_hi, addr_hi_ptr]);

    // index = min(key >> 2, count)
    let c2 = cu(b, u32c, ty_u32, 2);
    let key_shifted = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_RIGHT_LOGICAL, &[ty_u32, key_shifted, key, c2]);
    // Use OpSelect with comparison for min instead of GLSL extended instruction
    let cmp = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::U_LESS_THAN, &[ty_bool, cmp, key_shifted, count]);
    let index = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::SELECT, &[ty_u32, index, cmp, key_shifted, count]);

    // offset = (index << 2) as u64
    let index_shifted = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u32, index_shifted, index, c2]);
    let offset = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, offset, index_shifted]);

    // Pack address: (addr_hi << 32) | addr_lo
    let addr_hi_64 = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, addr_hi_64, addr_hi]);
    let c32 = cu(b, u32c, ty_u32, 32);
    let addr_hi_shifted = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::SHIFT_LEFT_LOGICAL, &[ty_u64, addr_hi_shifted, addr_hi_64, c32]);
    let addr_lo_64 = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[ty_u64, addr_lo_64, addr_lo]);
    let base_addr = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_OR, &[ty_u64, base_addr, addr_hi_shifted, addr_lo_64]);

    // Full address = base_addr + offset
    let full_addr = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[ty_u64, full_addr, base_addr, offset]);

    // Convert to pointer and load
    let psb_ptr = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::CONVERT_U_TO_PTR, &[ty_ptr_psb_u32, psb_ptr, full_addr]);
    let slot_word = b.alloc_id();
    SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[ty_u32, slot_word, psb_ptr, 0x2, 4]);

    slot_word
}

/// Extracts the element index and heap kind from a slot word.
///
/// Reference: spirvEmitterImage.cpp:689-702
///
/// With exactly one heap kind, the slot word is the element directly.
/// Otherwise, the slot word format is `kind << 20 | element`, where:
/// - element = entry & ELEMENT_MASK (lower 20 bits)
/// - kind = entry >> KIND_SHIFT (upper bits)
///
/// Returns (kind, element) where kind is the raw kind value (0 for single-kind case).
pub fn emit_heap_element(
    b: &mut SpirvBuilder,
    u32c: &mut HashMap<u32, u32>,
    ty_u32: u32,
    slot_word: u32,
    num_kinds: u32,
) -> (u32, u32) {
    use psvi_shc_ir::ir::image_heap;

    if num_kinds == 1 {
        // With exactly one kind, the slot word is the element directly
        (0, slot_word)
    } else {
        // Multiple kinds: extract element and kind
        let element_mask = cu(b, u32c, ty_u32, crate::heap::ELEMENT_MASK);
        let element = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.functions,
            op::BITWISE_AND,
            &[ty_u32, element, slot_word, element_mask],
        );

        let kind_shift = cu(b, u32c, ty_u32, image_heap::KIND_SHIFT);
        let kind = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.functions,
            op::SHIFT_RIGHT_LOGICAL,
            &[ty_u32, kind, slot_word, kind_shift],
        );

        // The kind value needs to be mapped to an index into the indirect_resources array.
        // The caller uses an index switch to select the appropriate array.
        (kind, element)
    }
}
