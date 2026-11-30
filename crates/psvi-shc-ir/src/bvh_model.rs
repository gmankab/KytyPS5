// GPL-2.0-only.
//! CPU model of the reference's 4-wide BVH node intersection (IMAGE_BVH_INTERSECT_RAY op 0xe6
//! and IMAGE_BVH64_INTERSECT_RAY op 0xe7): `DefineBvhIntersect`, `Boxes`, `Box`, `Triangle` and
//! `EmitBvhTriangle` of the reference translator
//! (`src/graphics/shader/recompiler/backend/spirv/spirvEmitterBvh.cpp`; line numbers below are
//! of that file). Every function here follows the SPIR-V the reference emits operation by
//! operation, in the same order, with IEEE f32 arithmetic (round to nearest even; the reference
//! decorates the triangle arithmetic `NoContraction`, :69-73), so its results are what a device
//! computes bit for bit, with two exceptions a device may differ on:
//!
//! - GLSL `FMin`/`FMax` (:202-205) leave the result of a NaN operand undefined; this model
//!   returns the other operand (IEEE minNum/maxNum, `f32::min`/`f32::max`), as NVIDIA does.
//!   A NaN reaches them only through `0 * inf` (a box face exactly at the ray origin on an axis
//!   whose inverse direction is infinite).
//! - a device may flush denormal f32 results to zero (no `DenormPreserve` mode is declared).
//!
//! TEST-COMMIT SKELETON: the API only; every function returns a placeholder.
//!
//! Used by the semantic interpreter (`psvi-shc-sem`) and by the tests of the SPIR-V lowering.

/// The T# fields the intersection reads (:276-300).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Descriptor {
    /// Byte address of node 0: `{w0, w1 & 0xff} << 8` (:283-284).
    pub base: u64,
    /// Highest node index the BVH holds: `{w2, w3 & 0x3ff}` (:298-299).
    pub size: u64,
    /// `w3 >> 28 == 8` (:293): the T# is a BVH resource.
    pub bvh_type: bool,
    /// `w1 & 0x8000_0000` (:281): box children are returned nearest first.
    pub sort: bool,
    /// `(w1 >> 23) & 0xff` (:282): ULPs the box exit distance grows by before the entry test.
    pub grow: u32,
    /// `w3 & 0x0100_0000` (:280): triangle results carry barycentrics instead of the triangle id.
    pub bary: bool,
}

impl Descriptor {
    pub fn decode(w: [u32; 4]) -> Self {
        let _ = w;
        Self { base: 0, size: 0, bvh_type: false, sort: false, grow: 0, bary: false }
    }
}

/// The ray operands (address dwords `node_words..node_words + 10`, EmitBvhIntersect :362-373).
#[derive(Clone, Copy, Debug)]
pub struct Ray {
    pub extent: f32,
    pub origin: [f32; 3],
    pub dir: [f32; 3],
    pub inv_dir: [f32; 3],
}

impl Ray {
    /// From the raw address dwords (each bitcast to f32, :365).
    pub fn from_bits(extent: u32, origin: [u32; 3], dir: [u32; 3], inv_dir: [u32; 3]) -> Self {
        Self {
            extent: f32::from_bits(extent),
            origin: origin.map(f32::from_bits),
            dir: dir.map(f32::from_bits),
            inv_dir: inv_dir.map(f32::from_bits),
        }
    }
}

/// Node type: the low three bits of the node pointer (:276).
pub fn node_kind(node: u64) -> u32 {
        let _ = node;
    0
    }

/// The result of a node the intersection does not fetch (:307-314): a triangle slot (kinds
/// 0-3) misses at t = +inf with denominator 1.0, id ~0 and hit 0; any other kind returns ~0 for
/// all four children.
pub fn invalid_result(kind: u32) -> [u32; 4] {
        let _ = kind;
    [0; 4]
    }

/// What the intersection fetches for a valid node: the byte address of its first 64-byte block,
/// and for a full-precision box node (kind 5) the second block (`first + 64`) (:285-292,
/// :322-325).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fetch {
    pub first: u64,
    pub second: Option<u64>,
}

/// The node's blocks when the node passes every validity test (:293-306), else `None` (the
/// result is then [`invalid_result`] and no memory is touched).
pub fn node_fetch(descriptor: [u32; 4], node: u64, ray: &Ray) -> Option<Fetch> {
        let _ = (descriptor, node, ray);
    None
    }

/// `EmitBvhTriangle` (:64-147): the watertight ray/triangle test. `positions` are the three
/// vertices, `remap` selects the barycentric slots (:134-140), `triangle_id` is reported when
/// `bary` is off. Returns {t numerator, t denominator, id or barycentric, hit or barycentric}.
pub fn triangle(
    positions: [[f32; 3]; 3],
    origin: [f32; 3],
    direction: [f32; 3],
    remap: u32,
    triangle_id: u32,
    bary: bool,
) -> [u32; 4] {
        let _ = (positions, origin, direction, remap, triangle_id, bary);
    [0; 4]
    }

/// `Triangle` (:22-46): triangle `kind` (0-3) of a triangle node, whose 16 dwords are `words`
/// (five vertices at dwords 0-14, dword 15 the id base and barycentric remap bytes).
pub fn triangle_node(words: &[u32; 16], kind: u32, bary: bool, origin: [f32; 3], direction: [f32; 3]) -> [u32; 4] {
        let _ = (words, kind, bary, origin, direction);
    [0; 4]
    }

/// `Box` (:151-181): the six bounds (min xyz, max xyz) of child `child` of a box node whose two
/// 64-byte blocks are `words` (dwords 16-31 are the second block, read only for a full box).
pub fn box_bounds(words: &[u32; 32], half: bool, child: u32) -> [f32; 6] {
        let _ = (words, half, child);
    [0.0; 6]
    }

/// `Boxes` (:183-241): the four children of a box node, missed children ~0, sorted nearest first
/// when `sort` is set.
pub fn boxes(words: &[u32; 32], half: bool, grow: u32, sort: bool, extent: f32, origin: [f32; 3], inverse: [f32; 3]) -> [u32; 4] {
        let _ = (words, half, grow, sort, extent, origin, inverse);
    [0; 4]
    }

/// `DefineBvhIntersect` (:245-353) for one lane inside EXEC: `read` returns the guest dword at
/// a byte address, or `None` when its page is not mapped (the reference's `GetBdaPointer`
/// returns 0 there, :1806-1811 / :1877-1939 of spirvEmitterMemory.cpp). Only the first dword of
/// each 64-byte block decides whether the block is present (:326-329); its other dwords are read
/// through the same pointer (a missing one reads 0 here).
pub fn intersect(descriptor: [u32; 4], node: u64, ray: &Ray, read: &mut dyn FnMut(u64) -> Option<u32>) -> [u32; 4] {
        let _ = (descriptor, node, ray, read);
    [0; 4]
    }

/// The full instruction for one lane (EmitBvhIntersect :374-380): zero outside EXEC.
pub fn intersect_lane(
    exec: bool,
    descriptor: [u32; 4],
    node: u64,
    ray: &Ray,
    read: &mut dyn FnMut(u64) -> Option<u32>,
) -> [u32; 4] {
        let _ = (exec, descriptor, node, ray, read);
    [0; 4]
    }

/// IEEE half to single (exact, as GLSL `UnpackHalf2x16`).
pub fn f16_to_f32(h: u16) -> f32 {
        let _ = h;
    0.0
    }
