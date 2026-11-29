//! Fixed materialization rules: walked descriptor words to resources and the specialization that
//! selects the module. Port of the direct-descriptor paths of the reference's
//! `MaterializeResources` (ResourceMaterialization.cpp:2021-2267) and
//! `BuildResourceSpecialization` (:1313-1582).

use crate::exec::{Config, WalkError};
use crate::format::{self, BufferFormat as F, image_type};
use crate::program::{INVALID, Program, Walked as WalkedValue, image_class};

/// A descriptor as the reference hands it out (`DescriptorValue`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Descriptor {
    pub dwords: [u32; 8],
    pub count: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BufferSpec {
    pub packed_stride: u32,
    pub descriptor_format: u32,
    pub descriptor_swizzle: u32,
    pub zero_stride_oob: bool,
    pub scalar_empty: bool,
    pub indirect_root: u32,
    pub indirect_mapping_offset: u32,
    pub indirect_search_iterations: u32,
    pub heap_rows: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageSpec {
    pub numeric_class: u32,
    pub dimension: u32,
    pub mip_count: u32,
    pub conversion_format: u32,
    pub shader_swizzle: u32,
    pub srgb_decode: u32,
    pub indirect_root: u32,
    pub indirect_mapping_offset: u32,
    pub indirect_search_iterations: u32,
    pub cube: bool,
    pub skip_degamma: bool,
    pub fmask: bool,
    pub heap: bool,
    pub clamp_half_float: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SamplerSpec {
    pub indirect_root: u32,
    pub indirect_mapping_offset: u32,
    pub indirect_search_iterations: u32,
}

/// `ResourceSpecialization`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Specialization {
    pub buffers: Vec<BufferSpec>,
    pub images: Vec<ImageSpec>,
    pub samplers: Vec<SamplerSpec>,
}

impl Specialization {
    /// The reference's serialization (ir/Serialize.h: u32 counts, fields in order, bools as one
    /// byte, little endian).
    pub fn encode_into(&self, o: &mut Vec<u8>) {
        o.clear();
        let u = |o: &mut Vec<u8>, v: u32| o.extend_from_slice(&v.to_le_bytes());
        u(o, self.buffers.len() as u32);
        for b in &self.buffers {
            u(o, b.packed_stride);
            u(o, b.descriptor_format);
            u(o, b.descriptor_swizzle);
            o.push(u8::from(b.zero_stride_oob));
            o.push(u8::from(b.scalar_empty));
            u(o, b.indirect_root);
            u(o, b.indirect_mapping_offset);
            u(o, b.indirect_search_iterations);
            o.push(u8::from(b.heap_rows));
        }
        u(o, self.images.len() as u32);
        for i in &self.images {
            for v in [
                i.numeric_class,
                i.dimension,
                i.mip_count,
                i.conversion_format,
                i.shader_swizzle,
                i.srgb_decode,
                i.indirect_root,
                i.indirect_mapping_offset,
                i.indirect_search_iterations,
            ] {
                u(o, v);
            }
            for b in [i.cube, i.skip_degamma, i.fmask, i.heap, i.clamp_half_float] {
                o.push(u8::from(b));
            }
        }
        u(o, self.samplers.len() as u32);
        for s in &self.samplers {
            u(o, s.indirect_root);
            u(o, s.indirect_mapping_offset);
            u(o, s.indirect_search_iterations);
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UniformFillOut {
    pub kind: u32,
    pub resource: u32,
    pub group_stride: [u32; 3],
    pub words: u32,
    pub value: u32,
    pub bounded_elements: u32,
}

/// Materialized results (kept in the walk context, reused between walks).
#[derive(Default)]
pub struct Materialized {
    pub buffers: Vec<Descriptor>,
    pub images: Vec<Descriptor>,
    pub samplers: Vec<Descriptor>,
    pub spec: Specialization,
    pub spec_bytes: Vec<u8>,
    pub spec_reads: Vec<(u64, u64)>,
    pub uniform_fill: UniformFillOut,
}

/// What the walk body left for the rules.
pub struct Walked<'a> {
    /// sources, then images
    pub active: &'a [u8],
    pub desc: &'a [[u32; 8]],
    pub desc_known: &'a [bool],
    pub outputs: &'a [u64],
    pub flat: &'a [u32],
    /// coalesced loads in walk order (expanding them gives the load addresses in order)
    pub ranges: &'a [(u64, u32)],
    pub user_data: &'a [u32],
    /// Specialization reads are reported.
    pub capture: bool,
    /// The indirect-argument table read, when one was made.
    pub indirect_read: Option<(u64, u64)>,
}

const NO_INDIRECT: u32 = u32::MAX;
const RUNTIME_STRIDE: u32 = 1 << 31;
const IDENTITY_SWIZZLE: u32 = 0xfac;
const BUFFER_IDENTITY: u32 = 4 | (5 << 3) | (6 << 6) | (7 << 9);

fn fail(m: &'static str) -> WalkError {
    WalkError::Failed(m)
}

fn walked(w: &Walked<'_>, v: WalkedValue) -> Option<u32> {
    match v {
        WalkedValue::Empty => None,
        WalkedValue::Imm(x) => x,
        WalkedValue::Output(i) => {
            let b = w.outputs[i as usize];
            (b <= u64::from(u32::MAX)).then_some(b as u32)
        }
    }
}

fn evaluate(p: &Program, w: &Walked<'_>, source: u32) -> Result<Descriptor, WalkError> {
    let s = p
        .sources
        .get(source as usize)
        .ok_or(fail("descriptor source"))?;
    let mut d = Descriptor {
        dwords: [0; 8],
        count: s.count,
    };
    if w.active[source as usize] != 0 {
        if !w.desc_known[source as usize] {
            return Err(fail("descriptor evaluation"));
        }
        d.dwords[..s.count as usize].copy_from_slice(&w.desc[source as usize][..s.count as usize]);
    }
    Ok(d)
}

pub(crate) fn materialize(
    p: &Program,
    w: &Walked<'_>,
    cfg: &Config,
    out: &mut Materialized,
) -> Result<(), WalkError> {
    out.spec_reads.clear();
    if w.capture {
        out.spec_reads.extend_from_slice(&p.source_reads);
        for &(a, n) in w.ranges {
            out.spec_reads
                .extend((0..u64::from(n / 4)).map(|k| (a + 4 * k, 4)));
        }
        out.spec_reads.extend(w.indirect_read);
    }
    // Uniform fill (MaterializeResources :2052-2069).
    let fill = &p.uniform_fill;
    out.uniform_fill = UniformFillOut::default();
    let mut words = fill.words;
    let mut uf = words != 0;
    if uf && fill.pattern_size != WalkedValue::Empty {
        match walked(w, fill.pattern_size) {
            Some(x) if (1..=4).contains(&x) => words = x,
            _ => uf = false,
        }
    }
    let mut elements = 0;
    if uf && fill.element_count != WalkedValue::Empty {
        match walked(w, fill.element_count) {
            Some(x) if x != 0 => elements = x,
            _ => uf = false,
        }
    }
    if uf && words > 4 {
        return Err(WalkError::Uncovered("uniform fill wider than four words"));
    }
    let mut stored = [0u32; 4];
    for i in 0..words as usize {
        if !uf {
            break;
        }
        match walked(w, fill.values[i]) {
            Some(x) => {
                stored[i] = x;
                uf = x == stored[0];
            }
            None => uf = false,
        }
    }
    if uf {
        out.uniform_fill = UniformFillOut {
            kind: fill.kind,
            resource: fill.resource,
            group_stride: fill.group_stride,
            words: fill.words,
            value: stored[0],
            bounded_elements: elements,
        };
    }
    // Buffers (:2096-2156; direct sources only).
    out.buffers.clear();
    out.spec.buffers.clear();
    for b in &p.buffers {
        if b.source == INVALID {
            return Err(fail("buffer source"));
        }
        let mut d = evaluate(p, w, b.source)?;
        if d.count != 4 {
            return Err(fail("buffer descriptor has invalid width"));
        }
        if (d.dwords[3] >> 30) & 3 != 0 {
            d.dwords = [0; 8];
        }
        let w1 = d.dwords[1];
        let w3 = d.dwords[3];
        let stride = (w1 >> 16) & 0x3fff;
        let mut packed =
            stride | (((w1 >> 31) & 1) << 14) | (((w3 >> 21) & 3) << 16) | (((w3 >> 23) & 1) << 20);
        let swizzle = stride != 0 && (packed >> 14) & 1 != 0;
        if stride == 0 {
            packed &= !((1 << 14) | (3 << 16));
        } else if !swizzle {
            packed &= !(3 << 16);
        }
        let records = u64::from(d.dwords[2]);
        let size = if stride == 0 {
            records
        } else {
            u64::from(stride) * records
        };
        let oob = (w3 >> 28) & 3;
        out.spec.buffers.push(BufferSpec {
            packed_stride: (packed & !0x3fff) | RUNTIME_STRIDE,
            descriptor_format: if b.formatted { (w3 >> 12) & 0x7f } else { 0 },
            descriptor_swizzle: if b.formatted {
                w3 & 0xfff
            } else {
                BUFFER_IDENTITY
            },
            zero_stride_oob: oob == 0 && stride == 0 && !(!b.scalar && !b.written),
            scalar_empty: b.scalar && size == 0,
            indirect_root: NO_INDIRECT,
            indirect_mapping_offset: 0,
            indirect_search_iterations: 0,
            heap_rows: false,
        });
        out.buffers.push(d);
    }
    // Images (:2157-2211).
    out.images.clear();
    out.spec.images.clear();
    for (i, im) in p.images.iter().enumerate() {
        out.spec.images.push(ImageSpec {
            numeric_class: im.numeric_class,
            dimension: im.dimension,
            mip_count: im.mip_count,
            conversion_format: im.conversion_format,
            shader_swizzle: im.shader_swizzle,
            srgb_decode: 0,
            indirect_root: im.indirect_root,
            indirect_mapping_offset: im.indirect_mapping_offset,
            indirect_search_iterations: im.indirect_search_iterations,
            cube: im.cube,
            ..Default::default()
        });
        if im.source == INVALID {
            return Err(fail("image source"));
        }
        let mut d = evaluate(p, w, im.source)?;
        if w.active[p.sources.len() + i] == 0 || !valid_image(&d, im.r128) {
            d.dwords = [0; 8];
        }
        out.images.push(d);
    }
    // Samplers (:2212-2262).
    out.samplers.clear();
    out.spec.samplers.clear();
    for s in &p.samplers {
        if s.source == INVALID {
            return Err(fail("sampler source"));
        }
        let d = evaluate(p, w, s.source)?;
        if s.gather_lod {
            let control = d.dwords[2];
            let filter = (control >> 26) & 3;
            let perf_mip = (d.dwords[1] >> 24) & 15;
            if filter > 2
                || (filter != 0 && control & 0xfffff != 0)
                || (filter == 2 && perf_mip != 0)
            {
                return Err(fail("explicit-LOD gather sampler"));
            }
        }
        out.samplers.push(d);
        out.spec.samplers.push(SamplerSpec {
            indirect_root: NO_INDIRECT,
            ..Default::default()
        });
    }
    image_specialization(p, cfg, out)?;
    out.spec.encode_into(&mut out.spec_bytes);
    Ok(())
}

fn null_image(d: &Descriptor) -> bool {
    d.dwords[0] == 0 && d.dwords[1] & 0xff == 0
}

fn image_type_of(d: &Descriptor) -> u32 {
    (d.dwords[3] >> 28) & 0xf
}

/// ValidImageDescriptor (:115-150).
pub fn valid_image(d: &Descriptor, r128: bool) -> bool {
    let w = &d.dwords;
    if w[1] & 0x2000_0000 != 0
        || w[2] & 0x7000_3000 != 0
        || (!r128
            && (w[4] & 0xe000_e000 != 0 || w[5] & 0xf900_0000 != 0 || w[6] & 0x0000_7b00 != 0))
    {
        return false;
    }
    let ty = image_type_of(d);
    let fmt = (w[1] >> 20) & 0x1ff;
    if ty < image_type::COLOR_1D || fmt == 0 || fmt > F::Bc7Srgb as u32 {
        return false;
    }
    if r128
        && ty != image_type::COLOR_1D
        && ty != image_type::COLOR_2D
        && ty != image_type::COLOR_2D_MSAA
    {
        return false;
    }
    if !format::valid_image_swizzle(w[3] & 0xfff) {
        return false;
    }
    let array = matches!(
        ty,
        image_type::COLOR_1D_ARRAY
            | image_type::COLOR_2D_ARRAY
            | image_type::COLOR_2D_MSAA_ARRAY
            | image_type::CUBE
    );
    if array && ((w[4] >> 16) & 0x1fff) > (w[4] & 0x1fff) {
        return false;
    }
    let base = (w[3] >> 12) & 0xf;
    let last = (w[3] >> 16) & 0xf;
    if ty == image_type::COLOR_2D_MSAA || ty == image_type::COLOR_2D_MSAA_ARRAY {
        let max_mip = (w[5] >> 4) & 0xf;
        return base == 0 && (1..=3).contains(&last) && (r128 || max_mip == last);
    }
    base <= last
}

/// `Decoder::ImageDimension` values.
mod dim {
    pub const UNKNOWN: u32 = 0;
    pub const D1: u32 = 1;
    pub const D1_ARRAY: u32 = 2;
    pub const D2: u32 = 3;
    pub const D3: u32 = 4;
    pub const D2_ARRAY: u32 = 5;
    pub const D2_MSAA: u32 = 6;
    pub const D2_MSAA_ARRAY: u32 = 7;
}

/// DescriptorDimension (:72-100).
fn descriptor_dimension(d: &Descriptor, requested: u32) -> u32 {
    let is_array = matches!(
        requested,
        dim::D1_ARRAY | dim::D2_ARRAY | dim::D2_MSAA_ARRAY
    );
    match image_type_of(d) {
        image_type::COLOR_1D => dim::D1,
        image_type::COLOR_1D_ARRAY => {
            if is_array {
                dim::D1_ARRAY
            } else {
                dim::D1
            }
        }
        image_type::COLOR_3D => dim::D3,
        image_type::CUBE => dim::D2_ARRAY,
        image_type::COLOR_2D_ARRAY => {
            if is_array {
                dim::D2_ARRAY
            } else {
                dim::D2
            }
        }
        image_type::COLOR_2D_MSAA_ARRAY => {
            if is_array {
                dim::D2_MSAA_ARRAY
            } else {
                dim::D2_MSAA
            }
        }
        image_type::COLOR_2D => dim::D2,
        image_type::COLOR_2D_MSAA => dim::D2_MSAA,
        _ => dim::UNKNOWN,
    }
}

fn mip_count(dynamic: bool, d: &Descriptor) -> u32 {
    if !dynamic || null_image(d) {
        return 1;
    }
    let base = (d.dwords[3] >> 12) & 0xf;
    let last = (d.dwords[3] >> 16) & 0xf;
    last.wrapping_sub(base).wrapping_add(1)
}

/// `TextureNumericClass`
mod class {
    pub const UNSUPPORTED: u32 = 0;
    pub const FLOAT: u32 = 1;
    pub const UINT: u32 = 2;
    pub const SINT: u32 = 3;
}

/// ValidatePackedUnormSampling (:171-203).
fn packed_unorm_ok(p: &Program, out: &Materialized, image: usize) -> bool {
    let t = &out.images[image].dwords;
    let ty = (t[3] >> 28) & 0xf;
    let (base, last) = ((t[3] >> 12) & 0xf, (t[3] >> 16) & 0xf);
    if ty != image_type::COLOR_2D
        || base != last
        || (t[1] >> 8) & 0xfff != 0
        || (t[5] >> 23) & 1 != 0
    {
        return false;
    }
    for &(im, sm) in &p.sampled_pairs {
        if im as usize != image {
            continue;
        }
        let Some(s) = out.samplers.get(sm as usize) else {
            return false;
        };
        let f = &s.dwords;
        let (linear, clamp) = (1, 2);
        if (f[2] >> 20) & 3 != linear
            || (f[2] >> 22) & 3 != linear
            || f[0] & 7 != clamp
            || (f[0] >> 3) & 7 != clamp
            || (f[0] >> 15) & 1 != 0
            || (f[0] >> 9) & 7 != 0
            || (f[0] >> 29) & 3 != 0
            || f[1] & 0xfff != 0
            || (f[0] >> 20) & 1 != 0
            || (f[0] >> 27) & 1 != 0
            || f[0] & (1 << 19) != 0
        {
            return false;
        }
    }
    true
}

/// BuildResourceSpecialization, image part for direct images (:1313-1499; fmask compaction
/// :1580).
fn image_specialization(
    p: &Program,
    cfg: &Config,
    out: &mut Materialized,
) -> Result<(), WalkError> {
    let skips_degamma = |base: usize, out: &Materialized| {
        p.sampled_pairs.iter().any(|&(im, sm)| {
            im as usize == base
                && out
                    .samplers
                    .get(sm as usize)
                    .is_some_and(|s| s.dwords[0] >> 31 != 0)
        })
    };
    for i in 0..out.spec.images.len() {
        let d = out.images[i];
        let mut image = out.spec.images[i];
        if image.indirect_root != NO_INDIRECT {
            return Err(WalkError::Uncovered("indirect image root"));
        }
        let base = &p.images[i];
        if base.class == image_class::NONE || (base.atomic && base.class != image_class::STORAGE) {
            return Err(fail("image resource has an invalid class"));
        }
        image.mip_count = mip_count(base.mip_dynamic, &d);
        if null_image(&d) {
            image.numeric_class = if base.atomic {
                class::UINT
            } else {
                class::FLOAT
            };
            out.spec.images[i] = image;
            continue;
        }
        let ddim = descriptor_dimension(&d, base.dimension);
        if ddim == dim::UNKNOWN {
            return Err(fail("image descriptor has an unsupported type"));
        }
        let fmt = (d.dwords[1] >> 20) & 0x1ff;
        let emulated_atomic =
            base.atomic && !base.atomic64 && fmt == F::K8UInt as u32 && !image.heap;
        let atomic_format = if base.atomic64 {
            fmt == F::K32_32UInt as u32
                || fmt == F::K32_32SInt as u32
                || fmt == F::K32_32Float as u32
        } else {
            fmt == F::K32UInt as u32 || fmt == F::K32SInt as u32 || fmt == F::K32Float as u32
        };
        if base.atomic && !emulated_atomic && !atomic_format {
            out.images[i].dwords = [0; 8];
            image.mip_count = mip_count(base.mip_dynamic, &out.images[i]);
            image.numeric_class = class::UINT;
            out.spec.images[i] = image;
            continue;
        }
        image.dimension = ddim;
        image.cube = image_type_of(&d) == image_type::CUBE;
        let storage = base.class == image_class::STORAGE;
        image.fmask = format::is_fmask(fmt);
        if image.fmask
            && (storage
                || base.depth_compare
                || image.indirect_root != NO_INDIRECT
                || p.sampled_pairs.iter().any(|&(im, _)| im as usize == i))
        {
            return Err(fail("FMASK requires a direct image load"));
        }
        let depth_bits = !storage
            && base.unfiltered_access_only
            && fmt == F::K16UInt as u32
            && (d.dwords[3] >> 20) & 0x1f == format::TILE_DEPTH;
        image.conversion_format = if depth_bits || format::remap_texture(fmt) != fmt {
            fmt
        } else {
            0
        };
        image.skip_degamma = format::is_srgb(fmt) && skips_degamma(i, out);
        if !storage
            && !base.depth_compare
            && !image.skip_degamma
            && image.indirect_root == NO_INDIRECT
            && (fmt == F::K8Srgb as u32 || fmt == F::K8_8Srgb as u32)
        {
            image.srgb_decode = fmt;
        }
        // RawSignedStorageFormat
        let raw_sint =
            if base.class != image_class::STORAGE || !base.written || base.read || base.atomic {
                0
            } else if fmt == F::K32SInt as u32 {
                F::K32UInt as u32
            } else if fmt == F::K16SInt as u32 {
                F::K16UInt as u32
            } else {
                0
            };
        let raw_sint_storage = raw_sint != 0;
        if raw_sint == F::K16UInt as u32 {
            image.conversion_format = fmt;
        }
        let swizzle = d.dwords[3] & 0xfff;
        if image.conversion_format != 0
            || (storage
                && (image.indirect_root != NO_INDIRECT || swizzle != format::fill_swizzle(fmt)))
        {
            image.shader_swizzle = swizzle;
        }
        image.numeric_class = format::sampled_numeric_class(if depth_bits {
            F::K16UNorm as u32
        } else {
            format::remap_texture(fmt)
        });
        if !storage && fmt == F::K11_11_10UNorm as u32 {
            if image.indirect_root != NO_INDIRECT {
                return Err(fail("packed UNorm sampling requires a direct image"));
            }
            if p.sampled_pairs.iter().any(|&(im, _)| im as usize == i)
                && !packed_unorm_ok(p, out, i)
            {
                return Err(fail("packed UNorm sampling"));
            }
        }
        if emulated_atomic {
            image.conversion_format = fmt;
            image.shader_swizzle = IDENTITY_SWIZZLE;
        }
        if storage {
            if !base.atomic
                && ((!raw_sint_storage && image.numeric_class == class::SINT)
                    || image.numeric_class == class::UNSUPPORTED)
            {
                return Err(fail("storage image uses an unsupported format"));
            }
            if raw_sint_storage || base.atomic {
                image.numeric_class = class::UINT;
            }
            image.clamp_half_float = cfg.f16_store_clamp
                && base.written
                && !base.atomic
                && image.numeric_class == class::FLOAT
                && (fmt == F::K16Float as u32
                    || fmt == F::K16_16Float as u32
                    || fmt == F::K16_16_16_16Float as u32);
        } else if image.numeric_class == class::UNSUPPORTED
            || (base.depth_compare && image.numeric_class != class::FLOAT)
        {
            return Err(fail("sampled image uses an unsupported format"));
        }
        out.spec.images[i] = image;
    }
    if out.spec.images.iter().any(|s| s.fmask) {
        let mut k = 0;
        for i in 0..out.images.len() {
            if !out.spec.images[i].fmask {
                out.images[k] = out.images[i];
                k += 1;
            }
        }
        out.images.truncate(k);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_spec_bytes() {
        let mut b = Vec::new();
        Specialization::default().encode_into(&mut b);
        assert_eq!(b, [0u8; 12]);
    }
}
