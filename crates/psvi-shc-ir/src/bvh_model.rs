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
        Self {
            base: ((u64::from(w[1] & 0xff) << 32) | u64::from(w[0])) << 8,
            size: (u64::from(w[3] & 0x3ff) << 32) | u64::from(w[2]),
            bvh_type: w[3] >> 28 == 8,
            sort: w[1] & 0x8000_0000 != 0,
            grow: (w[1] >> 23) & 0xff,
            bary: w[3] & 0x0100_0000 != 0,
        }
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
    (node as u32) & 7
}

/// The result of a node the intersection does not fetch (:307-314): a triangle slot (kinds
/// 0-3) misses at t = +inf with denominator 1.0, id ~0 and hit 0; any other kind returns ~0 for
/// all four children.
pub fn invalid_result(kind: u32) -> [u32; 4] {
    if kind < 4 { [0x7f80_0000, 0x3f80_0000, u32::MAX, 0] } else { [u32::MAX; 4] }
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
    let d = Descriptor::decode(descriptor);
    let kind = node_kind(node);
    let full = kind == 5;
    let index = node >> 3;
    let last_index = index.wrapping_add(u64::from(full));
    let address = d.base.wrapping_add(index << 6);
    let last_address = d.base.wrapping_add(last_index << 6);
    let mut valid = d.bvh_type && kind <= 5 && last_index <= d.size && last_address < (1u64 << 48);
    valid &= !ray.extent.is_nan();
    for i in 0..3 {
        valid &= !ray.origin[i].is_nan() && !ray.dir[i].is_nan() && !ray.inv_dir[i].is_nan();
        valid &= !ray.origin[i].is_infinite();
    }
    valid.then(|| Fetch { first: address, second: full.then(|| address.wrapping_add(64)) })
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
    // :78-89: the largest direction axis becomes z
    let y_largest = direction[0].abs() < direction[1].abs();
    let z_largest = (if y_largest { direction[1].abs() } else { direction[0].abs() }) < direction[2].abs();
    let rotate = |v: [f32; 3]| -> [f32; 3] {
        std::array::from_fn(|i| {
            if z_largest {
                v[i]
            } else if y_largest {
                v[(i + 2) % 3]
            } else {
                v[(i + 1) % 3]
            }
        })
    };
    let origin = rotate(origin);
    let direction = rotate(direction);
    // :90-100: vertices relative to the origin, sheared along the direction
    let projected: [[f32; 3]; 3] = std::array::from_fn(|i| {
        let position = rotate(positions[i]);
        let relative: [f32; 3] = std::array::from_fn(|axis| position[axis] - origin[axis]);
        [
            relative[0] * direction[2] - direction[0] * relative[2],
            relative[1] * direction[2] - direction[1] * relative[2],
            relative[2],
        ]
    });
    // :101-108: edge functions and their direction-weighted values
    let mut edge = [0f32; 3];
    let mut weighted = [0f32; 3];
    for i in 0..3 {
        let first = projected[(i + 1) % 3];
        let second = projected[(i + 2) % 3];
        edge[i] = second[0] * first[1] - second[1] * first[0];
        weighted[i] = edge[i] * direction[2];
    }
    // :109-112
    let numerator = (edge[0] * projected[0][2] + edge[1] * projected[1][2]) + edge[2] * projected[2][2];
    let denominator = (weighted[0] + weighted[1]) + weighted[2];
    // :113-122
    let negative = edge.iter().any(|&e| e < 0.0);
    let positive = edge.iter().any(|&e| e > 0.0);
    let winding = denominator > 0.0;
    let mut missed = (negative && positive) || denominator == 0.0;
    missed |= numerator.is_nan();
    missed |= (if winding { numerator } else { -numerator }) < 0.0;
    // :123-133: top-left rule for edges through the ray
    for i in 0..3 {
        let first = projected[(i + 1) % 3][1];
        let second = projected[(i + 2) % 3][1];
        let first_zero = first == 0.0;
        let horizontal = first_zero && second == 0.0;
        let below = first < 0.0 || (first_zero && second > 0.0);
        let right = below != winding;
        let excluded = if horizontal { projected[i][1] > 0.0 } else { right };
        missed |= edge[i] == 0.0 && excluded;
    }
    // :134-145
    let coordinate = |shift: u32| -> u32 {
        let index = (remap >> shift) & 3;
        (if index == 1 {
            weighted[1]
        } else if index == 2 {
            weighted[2]
        } else {
            weighted[0]
        })
        .to_bits()
    };
    [
        if missed { 0x7f80_0000 } else { numerator.to_bits() },
        if missed { 1.0f32.to_bits() } else { denominator.to_bits() },
        if bary { coordinate(0) } else { triangle_id },
        if bary {
            coordinate(2)
        } else if missed {
            0
        } else {
            1
        },
    ]
}

/// `Triangle` (:22-46): triangle `kind` (0-3) of a triangle node, whose 16 dwords are `words`
/// (five vertices at dwords 0-14, dword 15 the id base and barycentric remap bytes).
pub fn triangle_node(words: &[u32; 16], kind: u32, bary: bool, origin: [f32; 3], direction: [f32; 3]) -> [u32; 4] {
    // :27-33: the four triangles are (0,1,2), (1,3,2), (2,3,4), (2,4,0)
    let vertices = [
        kind.min(2),
        if kind == 0 {
            1
        } else if kind == 3 {
            4
        } else {
            3
        },
        if kind == 2 {
            4
        } else if kind == 3 {
            0
        } else {
            2
        },
    ];
    let positions = vertices.map(|v| std::array::from_fn(|axis| f32::from_bits(words[(v * 3) as usize + axis])));
    let flag = words[15];
    // :41-45: OpShiftRightLogical by kind * 8 (< 32) and OpIAdd
    triangle(positions, origin, direction, flag >> (kind * 8), flag.wrapping_add(kind), bary)
}

/// `Box` (:151-181): the six bounds (min xyz, max xyz) of child `child` of a box node whose two
/// 64-byte blocks are `words` (dwords 16-31 are the second block, read only for a full box).
pub fn box_bounds(words: &[u32; 32], half: bool, child: u32) -> [f32; 6] {
    let mut out = [0f32; 6];
    if half {
        // :160-165: UnpackHalf2x16 of dwords 4 + child * 3 + pair, low half first
        for pair in 0..3u32 {
            let word = words[(4 + child * 3 + pair) as usize];
            out[(pair * 2) as usize] = f16_to_f32(word as u16);
            out[(pair * 2 + 1) as usize] = f16_to_f32((word >> 16) as u16);
        }
    } else {
        // :168-172
        for (component, o) in out.iter_mut().enumerate() {
            *o = f32::from_bits(words[4 + child as usize * 6 + component]);
        }
    }
    out
}

/// `Boxes` (:183-241): the four children of a box node, missed children ~0, sorted nearest first
/// when `sort` is set.
pub fn boxes(words: &[u32; 32], half: bool, grow: u32, sort: bool, extent: f32, origin: [f32; 3], inverse: [f32; 3]) -> [u32; 4] {
    let forward = inverse.map(|v| v >= 0.0);
    let mut depths = [0u32; 4];
    let mut indices = [0u32; 4];
    for child in 0..4u32 {
        let b = box_bounds(words, half, child);
        let mut near = [0f32; 3];
        let mut far = [0f32; 3];
        for axis in 0..3 {
            let lo = (b[axis] - origin[axis]) * inverse[axis];
            let hi = (b[axis + 3] - origin[axis]) * inverse[axis];
            near[axis] = if forward[axis] { lo } else { hi };
            far[axis] = if forward[axis] { hi } else { lo };
        }
        // :202-205 (GLSL FMax/FMin; see the module comment for NaN operands)
        let entry = near[0].max(near[1]).max(near[2]);
        let exit = far[0].min(far[1]).min(far[2]);
        // :206-211: -0 exit counts as +0; ULP growth saturates at +inf
        let bits = (if exit == 0.0 { 0.0f32 } else { exit }).to_bits();
        let grown = f32::from_bits(bits.wrapping_add(grow).min(0x7f80_0000));
        let hit = exit >= 0.0 && entry < extent && entry <= grown;
        depths[child as usize] = if hit { (if entry > 0.0 { entry } else { 0.0 }).to_bits() } else { 0x7f80_0000 };
        indices[child as usize] = if hit { words[child as usize] } else { u32::MAX };
    }
    // :223-239: sorting network, unsigned compare of the depth bits
    for (a, c) in [(0usize, 1usize), (2, 3), (0, 2), (1, 3), (1, 2)] {
        if sort && depths[a] > depths[c] {
            depths.swap(a, c);
            indices.swap(a, c);
        }
    }
    indices
}

/// `DefineBvhIntersect` (:245-353) for one lane inside EXEC: `read` returns the guest dword at
/// a byte address, or `None` when its page is not mapped (the reference's `GetBdaPointer`
/// returns 0 there, :1806-1811 / :1877-1939 of spirvEmitterMemory.cpp). Only the first dword of
/// each 64-byte block decides whether the block is present (:326-329); its other dwords are read
/// through the same pointer (a missing one reads 0 here).
pub fn intersect(descriptor: [u32; 4], node: u64, ray: &Ray, read: &mut dyn FnMut(u64) -> Option<u32>) -> [u32; 4] {
    let kind = node_kind(node);
    let invalid = invalid_result(kind);
    let Some(fetch) = node_fetch(descriptor, node, ray) else {
        return invalid;
    };
    let first_present = read(fetch.first).is_some();
    let second_present = fetch.second.is_none_or(|a| read(a).is_some());
    if !(first_present && second_present) {
        return invalid;
    }
    let mut words = [0u32; 32];
    for (i, w) in words.iter_mut().enumerate().take(16) {
        *w = read(fetch.first + 4 * i as u64).unwrap_or(0);
    }
    if let Some(second) = fetch.second {
        for i in 0..16 {
            words[16 + i] = read(second + 4 * i as u64).unwrap_or(0);
        }
    }
    let d = Descriptor::decode(descriptor);
    if kind < 4 {
        let block: [u32; 16] = std::array::from_fn(|i| words[i]);
        triangle_node(&block, kind, d.bary, ray.origin, ray.dir)
    } else {
        boxes(&words, kind == 4, d.grow, d.sort, ray.extent, ray.origin, ray.inv_dir)
    }
}

/// The full instruction for one lane (EmitBvhIntersect :374-380): zero outside EXEC.
pub fn intersect_lane(
    exec: bool,
    descriptor: [u32; 4],
    node: u64,
    ray: &Ray,
    read: &mut dyn FnMut(u64) -> Option<u32>,
) -> [u32; 4] {
    if exec { intersect(descriptor, node, ray, read) } else { [0; 4] }
}

/// IEEE half to single (exact, as GLSL `UnpackHalf2x16`).
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1f);
    let mant = u32::from(h & 0x3ff);
    let bits = match (exp, mant) {
        (0, 0) => sign,
        (0, m) => {
            // subnormal half: normalise
            let shift = m.leading_zeros() - 21; // bits above the 10-bit field
            let m = (m << shift) & 0x3ff;
            sign | ((127 - 15 + 1 - shift) << 23) | (m << 13)
        }
        (0x1f, m) => sign | 0x7f80_0000 | (m << 13),
        (e, m) => sign | ((e + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}
