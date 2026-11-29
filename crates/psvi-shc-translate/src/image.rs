// GPL-2.0-only. MIMG address operands (SHCBIND): which address VGPR holds which operand of an
// image instruction, as the reference reads them.
//
// Reference: Layout (backend/spirv/spirvEmitterImage.cpp:68-85: offset, bias, compare, derivatives
// x then y over the spatial components, coordinates, LOD, LOD clamp), AddressU32/AddressF32
// (:40-66: 16-bit components under A16, ImageAddressComponentLayout), CoordU32/LodU32 for
// loads and stores (:181-203: the coordinates, then the mip of the *_MIP forms; a multisampled
// image's fragment index follows its coordinates).

use crate::Translator;
use psvi_shc_decode::{ImageDimension, Instruction, Opcode, image_address_component_layout, image_sample_flag as f};
use psvi_shc_ir::{IrOp, IrType, Uniformity, ValueId};

/// The address operands of one MIMG instruction (32-bit values; 16-bit components converted).
#[derive(Clone, Debug, Default)]
pub(crate) struct MimgAddress {
    /// guest coordinates incl. the layer (and, for loads/stores of multisampled images, the
    /// fragment index after them)
    pub coords: Vec<ValueId>,
    pub offset: Option<ValueId>,
    pub bias: Option<ValueId>,
    pub dref: Option<ValueId>,
    /// derivatives: d/dx components then d/dy components (spatial components each)
    pub grad: Vec<ValueId>,
    pub lod: Option<ValueId>,
    pub clamp: Option<ValueId>,
}

/// Guest coordinate components of a dimension (ImageDimensions, spirvEmitterInternal.h:51-59).
pub(crate) const fn coordinate_components(d: ImageDimension) -> u32 {
    match d {
        ImageDimension::Dim1D => 1,
        ImageDimension::Dim1DArray | ImageDimension::Dim2D | ImageDimension::Dim2DMsaa | ImageDimension::Unknown => 2,
        ImageDimension::Dim2DArray | ImageDimension::Dim3D | ImageDimension::Dim2DMsaaArray => 3,
    }
}

/// Spatial components (offsets, derivatives).
pub(crate) const fn spatial_components(d: ImageDimension) -> u32 {
    match d {
        ImageDimension::Dim1D | ImageDimension::Dim1DArray => 1,
        ImageDimension::Dim3D => 3,
        _ => 2,
    }
}

impl Translator<'_> {
    /// Gaps every MIMG instruction can carry.
    fn mimg_gaps(&mut self, inst: &Instruction) {
        if inst.data_bits == 16 {
            self.ir.gaps.insert("image D16 data not packed".into());
        }
    }

    /// The VGPR holding address dword `d` (NSA: the listed registers).
    fn mimg_address_vgpr(inst: &Instruction, d: u32) -> u32 {
        if inst.image_nsa_dwords > 0 && d > 0 {
            inst.image_nsa_addr.get(d as usize - 1).copied().unwrap_or(inst.src0.reg + d)
        } else {
            inst.src0.reg + d
        }
    }

    /// Address component `c` as 32 bits: a whole dword, or (A16) its 16-bit half, converted to
    /// f32 bits when `float`, else zero-extended.
    fn mimg_component(&mut self, inst: &Instruction, c: u32, float: bool) -> ValueId {
        let l = image_address_component_layout(inst.image_sample_flags, inst.image_dimension, c);
        let v = self.read_vgpr(Self::mimg_address_vgpr(inst, l.bit_offset / 32));
        if l.bit_width == 32 {
            return v;
        }
        let bb = self.cur_bb;
        let shift = self.const_u32(l.bit_offset % 32);
        let shifted = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::LShr(v, shift));
        let mask = self.const_u32(0xffff);
        let half = self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitAnd(shifted, mask));
        if !float {
            return half;
        }
        let fv = self.ir.emit(bb, IrType::F32, Uniformity::Varying, IrOp::F16ToF32(half));
        self.ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::BitcastF32ToU32(fv))
    }

    /// Operands of a sample / gather / LOD query (Layout, spirvEmitterImage.cpp:68-85).
    pub(crate) fn mimg_sample_address(&mut self, inst: &Instruction) -> MimgAddress {
        let flags = inst.image_sample_flags;
        self.mimg_gaps(inst);
        // UNNORMALIZED is decoded but not used by the reference's emitter, CD samples as a
        // derivative sample (spirvEmitterImage.cpp Layout :68-85): neither is a gap
        if flags & (f::LOD_CLAMP | f::ADJUST | f::GATHER_HORIZONTAL) != 0 {
            self.ir.gaps.insert("image sample flag not lowered (LOD clamp / adjust / horizontal gather)".into());
        }
        let dim = inst.image_dimension;
        let mut a = MimgAddress::default();
        let mut c = 0u32;
        let mut next = |t: &mut Self, float: bool| {
            let v = t.mimg_component(inst, c, float);
            c += 1;
            v
        };
        if flags & f::OFFSET != 0 {
            a.offset = Some(next(self, false));
        }
        if flags & f::BIAS != 0 {
            a.bias = Some(next(self, true));
        }
        if flags & f::COMPARE != 0 {
            a.dref = Some(next(self, false));
        }
        if flags & f::DERIVATIVE != 0 {
            for _ in 0..2 * spatial_components(dim) {
                let g = next(self, true);
                a.grad.push(g);
            }
        }
        for _ in 0..coordinate_components(dim) {
            let v = next(self, true);
            a.coords.push(v);
        }
        if flags & f::LOD != 0 {
            a.lod = Some(next(self, true));
        }
        if flags & f::LOD_CLAMP != 0 {
            a.clamp = Some(next(self, true));
        }
        if flags & f::LEVEL_ZERO != 0 {
            a.lod = Some(self.const_u32(0));
        }
        a
    }

    /// Operands of a load / store / atomic: coordinates (the fragment index of a multisampled
    /// image after them) and the mip of the *_MIP forms (CoordU32/LodU32, :181-203).
    pub(crate) fn mimg_texel_address(&mut self, inst: &Instruction, mip: bool) -> MimgAddress {
        let dim = inst.image_dimension;
        self.mimg_gaps(inst);
        if matches!(inst.opcode, Opcode::ImageAtomicFmin | Opcode::ImageAtomicFmax) {
            self.ir.gaps.insert("float image atomic min/max (integer used)".into());
        }
        let mut n = coordinate_components(dim);
        if matches!(dim, ImageDimension::Dim2DMsaa | ImageDimension::Dim2DMsaaArray) {
            n += 1;
        }
        let mut a = MimgAddress::default();
        for c in 0..n {
            let v = self.mimg_component(inst, c, false);
            a.coords.push(v);
        }
        if mip {
            a.lod = Some(self.mimg_component(inst, n, false));
        }
        a
    }
}
