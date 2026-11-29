// GPL-2.0-only. Ported from KytyPS5:
// src/graphics/shader/recompiler/frontend/decode/ImageOps.cpp

use crate::{
    DecodeError, Family, ImageDimension, Instruction, MAX_IMAGE_NSA_ADDRESS_COMPONENTS, Opcode,
    decode_scalar_source, decode_vector_gpr, image_sample_flag, set_raw_words, set_unsupported,
};

#[derive(Clone, Copy)]
struct MimgSampleInfo {
    name: &'static str,
    flags: u32,
}

#[derive(Clone, Copy)]
struct MimgAtomicInfo {
    decoded: Opcode,
    supports_64: bool,
}

/// Bit offset and width of one component in an MIMG address payload.
/// Ref: `ImageOps.h`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageAddressComponent {
    pub bit_offset: u32,
    pub bit_width: u32,
}

const fn decode_image_dimension(dim: u32) -> ImageDimension {
    match dim {
        0 => ImageDimension::Dim1D,
        1 => ImageDimension::Dim2D,
        2 => ImageDimension::Dim3D,
        3 | 5 => ImageDimension::Dim2DArray,
        4 => ImageDimension::Dim1DArray,
        6 => ImageDimension::Dim2DMsaa,
        7 => ImageDimension::Dim2DMsaaArray,
        _ => ImageDimension::Unknown,
    }
}

const fn image_coord_components(dimension: ImageDimension) -> u32 {
    match dimension {
        ImageDimension::Dim1D => 1,
        ImageDimension::Dim1DArray => 2,
        ImageDimension::Dim2DMsaa | ImageDimension::Dim3D | ImageDimension::Dim2DArray => 3,
        ImageDimension::Dim2DMsaaArray => 4,
        _ => 2,
    }
}

const fn image_gradient_components(dimension: ImageDimension) -> u32 {
    match dimension {
        ImageDimension::Dim1D | ImageDimension::Dim1DArray => 1,
        ImageDimension::Dim3D => 3,
        _ => 2,
    }
}

const fn image_sample_address_components(flags: u32, dimension: ImageDimension) -> u32 {
    let mut components = image_coord_components(dimension);
    if (flags & image_sample_flag::OFFSET) != 0 {
        components += 1;
    }
    if (flags & image_sample_flag::COMPARE) != 0 {
        components += 1;
    }
    if (flags & image_sample_flag::BIAS) != 0 {
        components += 1;
    }
    if (flags & (image_sample_flag::LOD | image_sample_flag::LOD_CLAMP)) != 0 {
        components += 1;
    }
    if (flags & image_sample_flag::DERIVATIVE) != 0 {
        components += image_gradient_components(dimension) * 2;
    }
    components
}

/// Ref: `ImageOps.cpp:L79-L176`.
const fn lookup_mimg_sample(enc: u32) -> Option<MimgSampleInfo> {
    use image_sample_flag as f;
    let (name, flags) = match enc {
        0x20 => ("image_sample", 0),
        0x21 => ("image_sample_cl", f::LOD_CLAMP),
        0x22 => ("image_sample_d", f::DERIVATIVE),
        0x23 => ("image_sample_d_cl", f::DERIVATIVE | f::LOD_CLAMP),
        0x24 => ("image_sample_l", f::LOD),
        0x25 => ("image_sample_b", f::BIAS),
        0x26 => ("image_sample_b_cl", f::BIAS | f::LOD_CLAMP),
        0x27 => ("image_sample_lz", f::LEVEL_ZERO),
        0x28 => ("image_sample_c", f::COMPARE),
        0x29 => ("image_sample_c_cl", f::COMPARE | f::LOD_CLAMP),
        0x2a => ("image_sample_c_d", f::COMPARE | f::DERIVATIVE),
        0x2b => ("image_sample_c_d_cl", f::COMPARE | f::DERIVATIVE | f::LOD_CLAMP),
        0x2c => ("image_sample_c_l", f::COMPARE | f::LOD),
        0x2d => ("image_sample_c_b", f::COMPARE | f::BIAS),
        0x2e => ("image_sample_c_b_cl", f::COMPARE | f::BIAS | f::LOD_CLAMP),
        0x2f => ("image_sample_c_lz", f::COMPARE | f::LEVEL_ZERO),
        0x30 => ("image_sample_o", f::OFFSET),
        0x31 => ("image_sample_cl_o", f::LOD_CLAMP | f::OFFSET),
        0x32 => ("image_sample_d_o", f::DERIVATIVE | f::OFFSET),
        0x33 => ("image_sample_d_cl_o", f::DERIVATIVE | f::LOD_CLAMP | f::OFFSET),
        0x34 => ("image_sample_l_o", f::LOD | f::OFFSET),
        0x35 => ("image_sample_b_o", f::BIAS | f::OFFSET),
        0x36 => ("image_sample_b_cl_o", f::BIAS | f::LOD_CLAMP | f::OFFSET),
        0x37 => ("image_sample_lz_o", f::LEVEL_ZERO | f::OFFSET),
        0x38 => ("image_sample_c_o", f::COMPARE | f::OFFSET),
        0x39 => ("image_sample_c_cl_o", f::COMPARE | f::LOD_CLAMP | f::OFFSET),
        0x3a => ("image_sample_c_d_o", f::COMPARE | f::DERIVATIVE | f::OFFSET),
        0x3b => (
            "image_sample_c_d_cl_o",
            f::COMPARE | f::DERIVATIVE | f::LOD_CLAMP | f::OFFSET,
        ),
        0x3c => ("image_sample_c_l_o", f::COMPARE | f::LOD | f::OFFSET),
        0x3d => ("image_sample_c_b_o", f::COMPARE | f::BIAS | f::OFFSET),
        0x3e => ("image_sample_c_b_cl_o", f::COMPARE | f::BIAS | f::LOD_CLAMP | f::OFFSET),
        0x3f => ("image_sample_c_lz_o", f::COMPARE | f::LEVEL_ZERO | f::OFFSET),
        0x68 => ("image_sample_cd", f::DERIVATIVE | f::CD),
        0x69 => ("image_sample_cd_cl", f::DERIVATIVE | f::CD | f::LOD_CLAMP),
        0x6a => ("image_sample_c_cd", f::COMPARE | f::DERIVATIVE | f::CD),
        0x6b => ("image_sample_c_cd_cl", f::COMPARE | f::DERIVATIVE | f::CD | f::LOD_CLAMP),
        0x6c => ("image_sample_cd_o", f::DERIVATIVE | f::CD | f::OFFSET),
        0x6d => ("image_sample_cd_cl_o", f::DERIVATIVE | f::CD | f::LOD_CLAMP | f::OFFSET),
        0x6e => ("image_sample_c_cd_o", f::COMPARE | f::DERIVATIVE | f::CD | f::OFFSET),
        0x6f => (
            "image_sample_c_cd_cl_o",
            f::COMPARE | f::DERIVATIVE | f::CD | f::LOD_CLAMP | f::OFFSET,
        ),
        0xa0 => ("image_sample_a", f::ADJUST),
        0xa1 => ("image_sample_cl_a", f::LOD_CLAMP | f::ADJUST),
        0xa5 => ("image_sample_b_a", f::BIAS | f::ADJUST),
        0xa6 => ("image_sample_b_cl_a", f::BIAS | f::LOD_CLAMP | f::ADJUST),
        0xa8 => ("image_sample_c_a", f::COMPARE | f::ADJUST),
        0xa9 => ("image_sample_c_cl_a", f::COMPARE | f::LOD_CLAMP | f::ADJUST),
        0xad => ("image_sample_c_b_a", f::COMPARE | f::BIAS | f::ADJUST),
        0xae => ("image_sample_c_b_cl_a", f::COMPARE | f::BIAS | f::LOD_CLAMP | f::ADJUST),
        0xb0 => ("image_sample_o_a", f::OFFSET | f::ADJUST),
        0xb1 => ("image_sample_cl_o_a", f::LOD_CLAMP | f::OFFSET | f::ADJUST),
        0xb5 => ("image_sample_b_o_a", f::BIAS | f::OFFSET | f::ADJUST),
        0xb6 => ("image_sample_b_cl_o_a", f::BIAS | f::LOD_CLAMP | f::OFFSET | f::ADJUST),
        0xb8 => ("image_sample_c_o_a", f::COMPARE | f::OFFSET | f::ADJUST),
        0xb9 => ("image_sample_c_cl_o_a", f::COMPARE | f::LOD_CLAMP | f::OFFSET | f::ADJUST),
        0xbd => ("image_sample_c_b_o_a", f::COMPARE | f::BIAS | f::OFFSET | f::ADJUST),
        0xbe => (
            "image_sample_c_b_cl_o_a",
            f::COMPARE | f::BIAS | f::LOD_CLAMP | f::OFFSET | f::ADJUST,
        ),
        _ => return None,
    };
    Some(MimgSampleInfo { name, flags })
}

/// Ref: `ImageOps.cpp:L178-L244`.
const fn lookup_mimg_gather(enc: u32) -> Option<MimgSampleInfo> {
    use image_sample_flag as f;
    let (name, flags) = match enc {
        0x40 => ("image_gather4", 0),
        0x41 => ("image_gather4_cl", f::LOD_CLAMP),
        0x44 => ("image_gather4_l", f::LOD),
        0x45 => ("image_gather4_b", f::BIAS),
        0x46 => ("image_gather4_b_cl", f::BIAS | f::LOD_CLAMP),
        0x47 => ("image_gather4_lz", f::LEVEL_ZERO),
        0x48 => ("image_gather4_c", f::COMPARE),
        0x49 => ("image_gather4_c_cl", f::COMPARE | f::LOD_CLAMP),
        0x4c => ("image_gather4_c_l", f::COMPARE | f::LOD),
        0x4d => ("image_gather4_c_b", f::COMPARE | f::BIAS),
        0x4e => ("image_gather4_c_b_cl", f::COMPARE | f::BIAS | f::LOD_CLAMP),
        0x4f => ("image_gather4_c_lz", f::COMPARE | f::LEVEL_ZERO),
        0x50 => ("image_gather4_o", f::OFFSET),
        0x51 => ("image_gather4_cl_o", f::LOD_CLAMP | f::OFFSET),
        0x54 => ("image_gather4_l_o", f::LOD | f::OFFSET),
        0x55 => ("image_gather4_b_o", f::BIAS | f::OFFSET),
        0x56 => ("image_gather4_b_cl_o", f::BIAS | f::LOD_CLAMP | f::OFFSET),
        0x57 => ("image_gather4_lz_o", f::LEVEL_ZERO | f::OFFSET),
        0x58 => ("image_gather4_c_o", f::COMPARE | f::OFFSET),
        0x59 => ("image_gather4_c_cl_o", f::COMPARE | f::LOD_CLAMP | f::OFFSET),
        0x5c => ("image_gather4_c_l_o", f::COMPARE | f::LOD | f::OFFSET),
        0x5d => ("image_gather4_c_b_o", f::COMPARE | f::BIAS | f::OFFSET),
        0x5e => ("image_gather4_c_b_cl_o", f::COMPARE | f::BIAS | f::LOD_CLAMP | f::OFFSET),
        0x5f => ("image_gather4_c_lz_o", f::COMPARE | f::LEVEL_ZERO | f::OFFSET),
        0x61 => ("image_gather4h", f::GATHER_HORIZONTAL),
        0xc0 => ("image_gather4_a", f::ADJUST),
        0xc1 => ("image_gather4_cl_a", f::LOD_CLAMP | f::ADJUST),
        0xc5 => ("image_gather4_b_a", f::BIAS | f::ADJUST),
        0xc6 => ("image_gather4_b_cl_a", f::BIAS | f::LOD_CLAMP | f::ADJUST),
        0xc8 => ("image_gather4_c_a", f::COMPARE | f::ADJUST),
        0xc9 => ("image_gather4_c_cl_a", f::COMPARE | f::LOD_CLAMP | f::ADJUST),
        0xcd => ("image_gather4_c_b_a", f::COMPARE | f::BIAS | f::ADJUST),
        0xce => ("image_gather4_c_b_cl_a", f::COMPARE | f::BIAS | f::LOD_CLAMP | f::ADJUST),
        0xd0 => ("image_gather4_o_a", f::OFFSET | f::ADJUST),
        0xd1 => ("image_gather4_cl_o_a", f::LOD_CLAMP | f::OFFSET | f::ADJUST),
        0xd5 => ("image_gather4_b_o_a", f::BIAS | f::OFFSET | f::ADJUST),
        0xd6 => ("image_gather4_b_cl_o_a", f::BIAS | f::LOD_CLAMP | f::OFFSET | f::ADJUST),
        0xd8 => ("image_gather4_c_o_a", f::COMPARE | f::OFFSET | f::ADJUST),
        0xd9 => ("image_gather4_c_cl_o_a", f::COMPARE | f::LOD_CLAMP | f::OFFSET | f::ADJUST),
        0xdd => ("image_gather4_c_b_o_a", f::COMPARE | f::BIAS | f::OFFSET | f::ADJUST),
        0xde => (
            "image_gather4_c_b_cl_o_a",
            f::COMPARE | f::BIAS | f::LOD_CLAMP | f::OFFSET | f::ADJUST,
        ),
        _ => return None,
    };
    Some(MimgSampleInfo { name, flags })
}

/// Ref: `ImageOps.cpp:L246-L259`.
const fn lookup_mimg_atomic(enc: u32) -> Option<MimgAtomicInfo> {
    let (decoded, supports_64) = match enc {
        0x0f => (Opcode::ImageAtomicSwap, true),
        0x10 => (Opcode::ImageAtomicCmpswap, false),
        0x11 => (Opcode::ImageAtomicAdd, true),
        0x14 => (Opcode::ImageAtomicSmin, false),
        0x15 => (Opcode::ImageAtomicUmin, true),
        0x16 => (Opcode::ImageAtomicSmax, false),
        0x17 => (Opcode::ImageAtomicUmax, true),
        0x18 => (Opcode::ImageAtomicAnd, true),
        0x19 => (Opcode::ImageAtomicOr, true),
        0x1a => (Opcode::ImageAtomicXor, true),
        0x1e => (Opcode::ImageAtomicFmin, false),
        0x1f => (Opcode::ImageAtomicFmax, false),
        _ => return None,
    };
    Some(MimgAtomicInfo {
        decoded,
        supports_64,
    })
}

const fn decode_mimg_opcode(
    opcode: u32,
    sample: Option<MimgSampleInfo>,
    gather: Option<MimgSampleInfo>,
    atomic: Option<MimgAtomicInfo>,
) -> Opcode {
    if sample.is_some() {
        return Opcode::ImageSample;
    }
    if gather.is_some() {
        return Opcode::ImageGather4;
    }
    if let Some(a) = atomic {
        return a.decoded;
    }
    match opcode {
        0x00 => Opcode::ImageLoad,
        0x01 => Opcode::ImageLoadMip,
        0x08 => Opcode::ImageStore,
        0x09 => Opcode::ImageStoreMip,
        0x0e => Opcode::ImageGetResinfo,
        0x60 => Opcode::ImageGetLod,
        0xe5 => Opcode::ImageBvh8IntersectRay,
        0xe6 | 0xe7 => Opcode::ImageBvhIntersectRay,
        _ => Opcode::Unsupported,
    }
}

const fn decode_mimg_address_components(
    opcode: u32,
    dimension: ImageDimension,
    sampled: Option<MimgSampleInfo>,
    atomic: Option<MimgAtomicInfo>,
) -> u32 {
    if let Some(s) = sampled {
        return image_sample_address_components(s.flags, dimension);
    }
    if atomic.is_some() {
        return image_coord_components(dimension);
    }
    match opcode {
        0xe5 | 0xe6 => 11,
        0xe7 => 12,
        0x0e => 1,
        0x01 | 0x09 => image_coord_components(dimension) + 1,
        0x00 | 0x08 | 0x60 => image_coord_components(dimension),
        _ => 0,
    }
}

const fn count_dmask_components(dmask: u32) -> u32 {
    let count = (dmask & 0xf).count_ones();
    if count != 0 { count } else { 1 }
}

/// Ref: `ImageOps.cpp:L324-L344`.
pub fn image_address_component_layout(
    flags: u32,
    dimension: ImageDimension,
    component: u32,
) -> ImageAddressComponent {
    if (flags & image_sample_flag::A16) == 0 {
        return ImageAddressComponent {
            bit_offset: component * 32,
            bit_width: 32,
        };
    }
    let has_bias = (flags & image_sample_flag::BIAS) != 0;
    let bias_index = u32::from((flags & image_sample_flag::OFFSET) != 0);
    let whole_vgprs = (flags
        & (image_sample_flag::OFFSET | image_sample_flag::BIAS | image_sample_flag::COMPARE))
        .count_ones();
    if component < whole_vgprs {
        return ImageAddressComponent {
            bit_offset: component * 32,
            bit_width: if has_bias && component == bias_index {
                16
            } else {
                32
            },
        };
    }
    let axes = if (flags & image_sample_flag::DERIVATIVE) != 0 {
        image_gradient_components(dimension)
    } else {
        0
    };
    let unpaired = (axes % 2) * 2;
    let paired = axes * 2 - unpaired;
    let index = component - whole_vgprs;
    let half = index + index.clamp(paired, paired + unpaired) - paired;
    ImageAddressComponent {
        bit_offset: whole_vgprs * 32 + half * 16,
        bit_width: 16,
    }
}

/// Ref: `ImageOps.cpp:L346-L350`.
pub fn image_address_dword_count(flags: u32, dimension: ImageDimension, components: u32) -> u32 {
    if components == 0 {
        return 0;
    }
    let last = image_address_component_layout(flags, dimension, components - 1);
    (last.bit_offset + last.bit_width).div_ceil(32)
}

/// Ref: `ImageOps.cpp:L470-L474`.
pub const fn mimg_sampled_opcode_name(opcode: u32) -> Option<&'static str> {
    if let Some(s) = lookup_mimg_sample(opcode) {
        return Some(s.name);
    }
    if let Some(g) = lookup_mimg_gather(opcode) {
        return Some(g.name);
    }
    None
}

/// Ref: `ImageOps.cpp:L352-L468`.
pub(crate) fn decode_mimg(
    pc: u32,
    code: &[u32],
    word_index: usize,
) -> Result<Instruction, DecodeError> {
    let avail = code.len().saturating_sub(word_index);
    if avail < 2 {
        return Err(DecodeError::Truncated {
            pc,
            needed: 2,
            available: avail,
        });
    }
    let word0 = code[word_index];
    let word1 = code[word_index + 1];
    let opcode = ((word0 >> 18) & 0x7f) | ((word0 & 1) << 7);
    let nsa_dwords = (word0 >> 1) & 0x3;
    let dimension = decode_image_dimension((word0 >> 3) & 0x7);
    let word_count = 2 + nsa_dwords;

    if avail < word_count as usize {
        return Err(DecodeError::Truncated {
            pc,
            needed: word_count,
            available: avail,
        });
    }

    let vdata = (word1 >> 8) & 0xff;
    let vaddr = word1 & 0xff;
    let srsrc = (word1 >> 16) & 0x1f;
    let ssamp = (word1 >> 21) & 0x1f;
    let r128 = ((word0 >> 15) & 1) != 0;
    let a16 = ((word1 >> 30) & 1) != 0;
    let d16 = ((word1 >> 31) & 1) != 0;
    let sample = lookup_mimg_sample(opcode);
    let gather = lookup_mimg_gather(opcode);
    let atomic = lookup_mimg_atomic(opcode);
    let sampled = sample.or(gather);

    let dmask = (word0 >> 8) & 0xf;
    let data_components = if gather.is_some() {
        4
    } else {
        count_dmask_components(dmask)
    };
    let mut image_sample_flags = sampled.map_or(0, |s| s.flags);
    if a16 {
        image_sample_flags |= image_sample_flag::A16;
    }
    if sampled.is_some() && (word0 & (1 << 12)) != 0 {
        image_sample_flags |= image_sample_flag::UNNORMALIZED;
    }

    let mut inst = Instruction {
        pc,
        word_count,
        family: Family::Mimg,
        opcode_id: opcode,
        opcode: decode_mimg_opcode(opcode, sample, gather, atomic),
        dmask,
        data_components,
        data_bits: if d16 { 16 } else { 32 },
        data_dwords: if d16 {
            data_components.div_ceil(2)
        } else {
            data_components
        },
        glc: ((word0 >> 13) & 1) != 0,
        slc: ((word0 >> 25) & 1) != 0,
        image_sample_flags,
        image_dimension: dimension,
        image_r128: r128,
        image_cube: ((word0 >> 3) & 0x7) == 3,
        image_nsa_dwords: nsa_dwords,
        image_address_components: decode_mimg_address_components(opcode, dimension, sampled, atomic),
        ..Instruction::default()
    };
    for i in 0..(nsa_dwords as usize * 4).min(MAX_IMAGE_NSA_ADDRESS_COMPONENTS) {
        inst.image_nsa_addr[i] = (code[word_index + 2 + i / 4] >> ((i % 4) * 8)) & 0xff;
    }
    set_raw_words(&mut inst, code, word_index, word_count)?;

    if inst.opcode == Opcode::Unsupported {
        set_unsupported(&mut inst, Family::Mimg, opcode, "MIMG opcode is not implemented");
    }
    if gather.is_some() && !inst.dmask.is_power_of_two() {
        set_unsupported(
            &mut inst,
            Family::Mimg,
            opcode,
            "MIMG image gather requires exactly one dmask bit",
        );
    }
    if let Some(a) = atomic {
        let compare_swap = inst.opcode == Opcode::ImageAtomicCmpswap;
        let mask32 = if compare_swap { 0x3 } else { 0x1 };
        let mask64 = if compare_swap { 0xf } else { 0x3 };
        if inst.dmask != mask32 && inst.dmask != mask64 {
            set_unsupported(
                &mut inst,
                Family::Mimg,
                opcode,
                "MIMG image atomic has invalid DMASK",
            );
        } else if inst.dmask == mask64 {
            inst.data_bits = 64;
            if !a.supports_64 {
                set_unsupported(
                    &mut inst,
                    Family::Mimg,
                    opcode,
                    "MIMG 64-bit image atomic opcode is not implemented",
                );
            }
        }
    }
    let supports_d16 = sampled.is_some() || matches!(opcode, 0x00 | 0x01 | 0x08 | 0x09);
    if d16 && !supports_d16 {
        set_unsupported(
            &mut inst,
            Family::Mimg,
            opcode,
            "MIMG opcode does not support D16 data",
        );
    }
    if inst.opcode == Opcode::ImageBvhIntersectRay
        && (a16 || !r128 || inst.dmask != 0xf || (nsa_dwords != 0 && nsa_dwords != 3))
    {
        set_unsupported(
            &mut inst,
            Family::Mimg,
            opcode,
            "BVH intersection requires full-float ray DWORDs and R128/dmask:0xf",
        );
    }

    if opcode == 0xe5 {
        inst.data_components = 10;
        inst.data_dwords = 10;
        if a16
            || d16
            || !r128
            || inst.dmask != 0xf
            || (nsa_dwords != 0 && nsa_dwords != 2)
            || vdata > 246
            || (nsa_dwords == 0 && vaddr > 245)
        {
            set_unsupported(
                &mut inst,
                Family::Mimg,
                opcode,
                "invalid BVH8 ray or destination encoding",
            );
        }
        if nsa_dwords == 2 {
            let origin = inst.image_nsa_addr[3];
            let direction = inst.image_nsa_addr[4];
            let node = inst.image_nsa_addr[5];
            if origin > 253 || direction > 253 {
                set_unsupported(
                    &mut inst,
                    Family::Mimg,
                    opcode,
                    "BVH8 ray registers exceed VGPR range",
                );
            }
            for i in 0..3 {
                inst.image_nsa_addr[3 + i] = origin + i as u32;
                inst.image_nsa_addr[6 + i] = direction + i as u32;
            }
            inst.image_nsa_addr[9] = node;
        }
        let origin = if nsa_dwords != 0 {
            inst.image_nsa_addr[3]
        } else {
            vaddr + 4
        };
        let direction = if nsa_dwords != 0 {
            inst.image_nsa_addr[6]
        } else {
            vaddr + 7
        };
        let mut overlapping = origin < direction + 3 && direction < origin + 3;
        for output in [2u32, 3, 6, 7] {
            let reg = vdata + output;
            overlapping |= (reg >= origin && reg < origin + 3)
                || (reg >= direction && reg < direction + 3);
        }
        if overlapping {
            set_unsupported(
                &mut inst,
                Family::Mimg,
                opcode,
                "overlapping BVH8 instance outputs are unsupported",
            );
        }
    }

    inst.dst = decode_vector_gpr(vdata);
    inst.src0 = decode_vector_gpr(vaddr);
    inst.src1 = decode_scalar_source(srsrc * 4, pc)?;
    inst.src2 = decode_scalar_source(ssamp * 4, pc)?;
    inst.src_count = 3;
    Ok(inst)
}
