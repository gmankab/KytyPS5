// GPL-2.0-only. The CPU model of the 4-wide BVH node intersection (`psvi_shc_ir::bvh_model`)
// against values worked out by hand from the reference's rules
// (src/graphics/shader/recompiler/backend/spirv/spirvEmitterBvh.cpp, cited by line). Every
// input is a short binary fraction, so each step of the hand calculation is exact in f32.

use psvi_shc_ir::bvh_model::{
    Descriptor, Fetch, Ray, box_bounds, boxes, f16_to_f32, intersect, intersect_lane, invalid_result, node_fetch,
    triangle, triangle_node,
};
use std::collections::HashMap;

const INF: u32 = 0x7f80_0000;
const ONE: u32 = 0x3f80_0000;
const NONE: u32 = u32::MAX;

fn f(x: f32) -> u32 {
    x.to_bits()
}

/// A valid BVH T#: base 0x10_0000 (bytes; base field 0x1000), 0x100 nodes; extra w1/w3 bits.
fn tsharp(w1_extra: u32, w3_extra: u32) -> [u32; 4] {
    [0x1000, w1_extra, 0x100, (8 << 28) | w3_extra]
}

fn ray(origin: [f32; 3], dir: [f32; 3]) -> Ray {
    Ray { extent: 100.0, origin, dir, inv_dir: dir.map(|d| 1.0 / d) }
}

#[test]
fn descriptor_fields() {
    // :280-284, :293, :298-299
    let d = Descriptor::decode([0x1234_5678, 0x8000_0000 | (0x5a << 23) | 0xab, 0x9abc_def0, (8 << 28) | 0x0100_0000 | 0x3ff]);
    assert_eq!(d.base, 0xab_1234_5678 << 8);
    assert_eq!(d.size, 0x3ff_9abc_def0);
    assert!(d.bvh_type && d.sort && d.bary);
    assert_eq!(d.grow, 0x5a);
    let d = Descriptor::decode([0, 0x7f, 0, 7 << 28]);
    assert!(!d.bvh_type && !d.sort && !d.bary);
    assert_eq!(d.grow, 0);
    assert_eq!(d.base, 0x7f_0000_0000 << 8);
}

#[test]
fn invalid_results_by_kind() {
    // :307-313: kinds 0-3 a triangle miss, 4-7 four missing children
    for kind in 0..4 {
        assert_eq!(invalid_result(kind), [INF, ONE, NONE, 0]);
    }
    for kind in 4..8 {
        assert_eq!(invalid_result(kind), [NONE; 4]);
    }
}

#[test]
fn node_fetch_addresses_and_validity() {
    let r = ray([0.0; 3], [1.0; 3]);
    let t = tsharp(0, 0);
    // :285-292: address = base + (node >> 3) * 64; a full box (kind 5) also reads the next block
    assert_eq!(node_fetch(t, (7 << 3) | 4, &r), Some(Fetch { first: 0x10_0000 + 7 * 64, second: None }));
    assert_eq!(node_fetch(t, (7 << 3) | 5, &r), Some(Fetch { first: 0x10_01c0, second: Some(0x10_0200) }));
    assert_eq!(node_fetch(t, (7 << 3) | 2, &r), Some(Fetch { first: 0x10_01c0, second: None }));
    // :297: kinds 6 and 7 are invalid
    assert_eq!(node_fetch(t, (7 << 3) | 6, &r), None);
    assert_eq!(node_fetch(t, (7 << 3) | 7, &r), None);
    // :293: the T# type must be 8
    assert_eq!(node_fetch([0x1000, 0, 0x100, 9 << 28], 4, &r), None);
    // :298-299: last index <= size; a full box at the last index is out
    assert!(node_fetch(t, (0x100 << 3) | 4, &r).is_some());
    assert_eq!(node_fetch(t, (0x101 << 3) | 4, &r), None);
    assert_eq!(node_fetch(t, (0x100 << 3) | 5, &r), None);
    assert!(node_fetch(t, (0xff << 3) | 5, &r).is_some());
    // :301-306: no NaN in extent, origin, dir, inverse dir; no infinite origin
    let base = ray([1.0, 2.0, 3.0], [1.0, 2.0, 4.0]);
    let mut x = base;
    x.extent = f32::NAN;
    assert_eq!(node_fetch(t, 4, &x), None);
    x = base;
    x.extent = f32::INFINITY;
    assert!(node_fetch(t, 4, &x).is_some(), "an infinite extent is valid");
    for axis in 0..3 {
        let mut x = base;
        x.origin[axis] = f32::NAN;
        assert_eq!(node_fetch(t, 4, &x), None);
        let mut x = base;
        x.origin[axis] = f32::NEG_INFINITY;
        assert_eq!(node_fetch(t, 4, &x), None);
        let mut x = base;
        x.dir[axis] = f32::NAN;
        assert_eq!(node_fetch(t, 4, &x), None);
        let mut x = base;
        x.inv_dir[axis] = f32::NAN;
        assert_eq!(node_fetch(t, 4, &x), None);
        let mut x = base;
        x.dir[axis] = f32::INFINITY;
        x.inv_dir[axis] = f32::INFINITY;
        assert!(node_fetch(t, 4, &x).is_some(), "infinite dir / inverse dir are valid");
    }
}

#[test]
fn node_fetch_high_address_bound() {
    // last_address = base + last_index * 64 < 2^48 (:290-292, :300), exactly at the bound
    let r = ray([0.0; 3], [1.0; 3]);
    // base = 2^48 - 256: node index 3 -> 2^48 - 64 (valid), index 4 -> 2^48 (invalid)
    let t = [0xffff_ffff, 0xff, 0x100, 8 << 28];
    assert_eq!(node_fetch(t, (3 << 3) | 4, &r), Some(Fetch { first: (1u64 << 48) - 64, second: None }));
    assert_eq!(node_fetch(t, (4 << 3) | 4, &r), None);
    assert_eq!(node_fetch(t, (3 << 3) | 5, &r), None, "a full box's second block at 2^48");
    assert!(node_fetch(t, (2 << 3) | 5, &r).is_some());
}

/// Unit triangle (0,0,0), (1,0,0), (0,1,0); rays along +z from z = -1.
fn unit_triangle() -> [[f32; 3]; 3] {
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
}

#[test]
fn triangle_hit_inside() {
    // origin (0.25, 0.5, -1), dir +z: z is the largest axis, no rotation (:78-89).
    // relative vertices: (-0.25,-0.5,1), (0.75,-0.5,1), (-0.25,0.5,1); projected = (x, y, 1).
    // edges (:102-106): e0 = (-0.25)(-0.5) - (0.5)(0.75) = -0.25,
    //                   e1 = (-0.25)(0.5) - (-0.5)(-0.25) = -0.25,
    //                   e2 = (0.75)(-0.5) - (-0.5)(-0.25) = -0.5; weighted = edges * 1.
    // numerator = (e0 + e1) + e2 = -1, denominator = -1 (:109-112): t = 1, no miss (:113-122).
    let r = triangle(unit_triangle(), [0.25, 0.5, -1.0], [0.0, 0.0, 1.0], 9, 0x55, false);
    assert_eq!(r, [f(-1.0), f(-1.0), 0x55, 1]);
    // barycentrics (:134-145): remap 9 -> slot 0 takes weighted[1], slot 2 takes weighted[2]
    let r = triangle(unit_triangle(), [0.25, 0.5, -1.0], [0.0, 0.0, 1.0], 9, 0x55, true);
    assert_eq!(r, [f(-1.0), f(-1.0), f(-0.25), f(-0.5)]);
    // remap 0 -> both slots weighted[0]
    let r = triangle(unit_triangle(), [0.25, 0.5, -1.0], [0.0, 0.0, 1.0], 0, 0x55, true);
    assert_eq!(r, [f(-1.0), f(-1.0), f(-0.25), f(-0.25)]);
}

#[test]
fn triangle_miss_outside_and_behind() {
    // (1, 1): e0 = 0*0 - 1*1... mixed signs -> miss (:119), the miss values (:142-145)
    let r = triangle(unit_triangle(), [1.0, 1.0, -1.0], [0.0, 0.0, 1.0], 0, 7, false);
    assert_eq!(r, [INF, ONE, 7, 0]);
    // behind: origin z = +1 going +z: numerator = +1 with denominator -1 (:121-122)
    let r = triangle(unit_triangle(), [0.25, 0.5, 1.0], [0.0, 0.0, 1.0], 0, 7, false);
    assert_eq!(r, [INF, ONE, 7, 0]);
    // parallel: dir +x has z = 0 weight -> denominator 0 (:119)
    let r = triangle(unit_triangle(), [-1.0, 0.25, 0.0], [1.0, 0.0, 0.0], 0, 7, false);
    // dir x largest: rotation (i+1)%3 makes the x axis z (:84-85); the ray lies in the plane
    assert_eq!(r[3], 0);
    assert_eq!(r[0], INF);
}

#[test]
fn triangle_edge_top_left_rule() {
    // origin (0.5, 0, -1) on edge v0-v1: relative (-0.5,0,1), (0.5,0,1), (-0.5,1,1).
    // e0 = (-0.5)(0) - (1)(0.5) = -0.5, e1 = (-0.5)(1) - (0)(-0.5) = -0.5, e2 = 0.5*0 - 0*(-0.5) = 0.
    // edge 2 is horizontal (both projected y 0) and excluded when projected[2].y = 1 > 0 (:123-133)
    let r = triangle(unit_triangle(), [0.5, 0.0, -1.0], [0.0, 0.0, 1.0], 0, 3, false);
    assert_eq!(r, [INF, ONE, 3, 0]);
    // mirrored third vertex (0,-1,0): projected[2].y = -1 -> the edge is kept, e0 = e1 = 0.5,
    // numerator = denominator = 1
    let tri = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]];
    let r = triangle(tri, [0.5, 0.0, -1.0], [0.0, 0.0, 1.0], 0, 3, false);
    assert_eq!(r, [ONE, ONE, 3, 1]);
}

#[test]
fn triangle_rotation_picks_largest_axis() {
    // dir -y largest (:78-80): y_largest, not z_largest -> rotate (i+2)%3: (x,y,z) -> (z,x,y);
    // the triangle in the xz plane at y = 0, ray from y = +2 going -y through (0.25, 0.5).
    let tri = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let r = triangle(tri, [0.25, 2.0, 0.5], [0.0, -1.0, 0.0], 0, 0, false);
    // rotated origin (0.5, 0.25, 2), dir (0, 0, -1); vertices (0,0,0), (0,1,0), (1,0,0).
    // relative: (-0.5,-0.25,-2), (-0.5,0.75,-2), (0.5,-0.25,-2); projected x = rx*(-1) - 0 = -rx,
    // y = -ry: p0 (0.5,0.25,-2), p1 (0.5,-0.75,-2), p2 (-0.5,0.25,-2).
    // e0 = p2.x*p1.y - p2.y*p1.x = (-0.5)(-0.75) - (0.25)(0.5) = 0.25
    // e1 = p0.x*p2.y - p0.y*p2.x = (0.5)(0.25) - (0.25)(-0.5) = 0.25
    // e2 = p1.x*p0.y - p1.y*p0.x = (0.5)(0.25) - (-0.75)(0.5) = 0.5
    // numerator = (0.25*-2 + 0.25*-2) + 0.5*-2 = -2; denominator = (e * -1) sum = -1
    assert_eq!(r, [f(-2.0), f(-1.0), 0, 1]);
}

#[test]
fn triangle_node_vertex_selection() {
    // five vertices at dwords 0-14 (:35-40): v0 (0,0,0) v1 (1,0,0) v2 (0,1,0) v3 (1,1,0) v4 (-1,1,0)
    let v = [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]];
    let mut words = [0u32; 16];
    for (i, p) in v.iter().enumerate() {
        for a in 0..3 {
            words[i * 3 + a] = p[a].to_bits();
        }
    }
    words[15] = 0x0403_0200; // id base; remap byte k for triangle k (:41-43)
    let dir = [0.0, 0.0, 1.0];
    // kind 0 (0,1,2) contains (0.25, 0.5); id = flag + 0 (:44-45)
    assert_eq!(triangle_node(&words, 0, false, [0.25, 0.5, -1.0], dir)[2..], [0x0403_0200, 1]);
    // kind 1 (1,3,2) contains (0.75, 0.75) but not (0.25, 0.5)
    assert_eq!(triangle_node(&words, 1, false, [0.75, 0.75, -1.0], dir)[2..], [0x0403_0201, 1]);
    assert_eq!(triangle_node(&words, 1, false, [0.25, 0.5, -1.0], dir)[3], 0);
    // kind 2 (2,3,4): the segment y = 1 only -> (0.25, 0.5) misses
    assert_eq!(triangle_node(&words, 2, false, [0.25, 0.5, -1.0], dir)[3], 0);
    // kind 3 (2,4,0) contains (-0.25, 0.5)
    assert_eq!(triangle_node(&words, 3, false, [-0.25, 0.5, -1.0], dir)[2..], [0x0403_0203, 1]);
    // barycentric remap of kind 1 is byte 1 of the flag (0x02): slot 0 = weighted[2]
    let hit = triangle_node(&words, 1, true, [0.75, 0.75, -1.0], dir);
    let plain = triangle(
        [v[1], v[3], v[2]],
        [0.75, 0.75, -1.0],
        dir,
        0x0403_0200 >> 8,
        0,
        true,
    );
    assert_eq!(hit, plain);
}

/// A box node's 32 dwords: child indices 0-3 = 0x100 + i; full bounds (:168-172).
fn full_box(bounds: [[f32; 6]; 4]) -> [u32; 32] {
    let mut w = [0u32; 32];
    for (i, b) in bounds.iter().enumerate() {
        w[i] = 0x100 + i as u32;
        for (k, x) in b.iter().enumerate() {
            w[4 + i * 6 + k] = x.to_bits();
        }
    }
    w
}

#[test]
fn box_bounds_full_and_half() {
    let w = full_box([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [0.0; 6], [0.0; 6], [-1.0, -2.0, -3.0, 7.0, 8.0, 9.0]]);
    assert_eq!(box_bounds(&w, false, 0), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    // child 3 spans dwords 22-27, in the second block (:171)
    assert_eq!(box_bounds(&w, false, 3), [-1.0, -2.0, -3.0, 7.0, 8.0, 9.0]);
    // half: three dwords per child at 4 + child * 3, low half first (:160-165)
    let mut h = [0u32; 32];
    h[4 + 3] = 0xbc00_3c00; // child 1: (1, -1)
    h[4 + 4] = 0x4000_c000; // (-2, 2)
    h[4 + 5] = 0x3800_7c00; // (+inf, 0.5)
    assert_eq!(box_bounds(&h, true, 1), [1.0, -1.0, -2.0, 2.0, f32::INFINITY, 0.5]);
    assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
    assert_eq!(f16_to_f32(0x0200), 2f32.powi(-15));
    assert_eq!(f16_to_f32(0x8000).to_bits(), 0x8000_0000);
    assert_eq!(f16_to_f32(0x7bff), 65504.0);
}

#[test]
fn boxes_hits_depths_and_sort() {
    // ray from (0,0,-5) along +z; inverse (inf, inf, 1).
    // child 0 z [-1,1]: entry 4, exit 6 -> hit at depth 4
    // child 1 z [10,12]: entry 15 -> hit at depth 15
    // child 2 z [-10,-8]: exit -3 < 0 -> miss
    // child 3 z [1,2]: entry 6 -> hit at depth 6  (:191-221)
    let w = full_box([
        [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0],
        [-1.0, -1.0, 10.0, 1.0, 1.0, 12.0],
        [-1.0, -1.0, -10.0, 1.0, 1.0, -8.0],
        [-1.0, -1.0, 1.0, 1.0, 1.0, 2.0],
    ]);
    let o = [0.0, 0.0, -5.0];
    let inv = [f32::INFINITY, f32::INFINITY, 1.0];
    assert_eq!(boxes(&w, false, 0, false, 100.0, o, inv), [0x100, 0x101, NONE, 0x103]);
    // network (0,1) (2,3) (0,2) (1,3) (1,2) on depths [4, 15, inf, 6] (:224-239)
    assert_eq!(boxes(&w, false, 0, true, 100.0, o, inv), [0x100, 0x103, 0x101, NONE]);
    // extent 5: only child 0's entry (4) is below it (:214)
    assert_eq!(boxes(&w, false, 0, true, 5.0, o, inv), [0x100, NONE, NONE, NONE]);
    // entry == extent is a miss (OpFOrdLessThan)
    assert_eq!(boxes(&w, false, 0, false, 4.0, o, inv), [NONE; 4]);
    // the ray starts inside child 0 when origin z = 0: entry -1 is clamped to depth 0
    let r = boxes(&w, false, 0, true, 100.0, [0.0, 0.0, 0.0], inv);
    assert_eq!(r, [0x100, 0x103, 0x101, NONE]);
    // backward ray: inverse z = -1 swaps near and far (:189-201)
    let r = boxes(&w, false, 0, true, 100.0, [0.0, 0.0, 20.0], [f32::INFINITY, f32::INFINITY, -1.0]);
    // depths: c0 19, c1 8, c2 28, c3 18 -> sorted c1, c3, c0, c2
    assert_eq!(r, [0x101, 0x103, 0x100, 0x102]);
}

#[test]
fn boxes_grow_ulps() {
    // origin 0, inverse 1: child 0 entry max(2, 0, 0) = 2, exit min(3, 2 - 1 ulp, 5).
    // grow 0: 2 <= 1.99999988 fails; grow 1: exit bits + 1 = 2.0 -> hit (:206-216)
    let just_below_two = f32::from_bits(0x3fff_ffff);
    let w = full_box([[2.0, 0.0, 0.0, 3.0, just_below_two, 5.0], [9.0; 6], [9.0; 6], [9.0; 6]]);
    let o = [0.0; 3];
    let inv = [1.0; 3];
    assert_eq!(boxes(&w, false, 0, false, 100.0, o, inv)[0], NONE);
    assert_eq!(boxes(&w, false, 1, false, 100.0, o, inv)[0], 0x100);
    // growth saturates at +inf: grow 255 on a huge exit still compares against +inf
    let big = f32::from_bits(0x7f7f_ffff);
    let w = full_box([[2.0, 0.0, 0.0, big, big, big], [9.0; 6], [9.0; 6], [9.0; 6]]);
    assert_eq!(boxes(&w, false, 255, false, f32::INFINITY, o, inv)[0], 0x100);
    // an empty box (min > max on x) misses without growth
    let w = full_box([[3.0, 0.0, 0.0, 2.0, 1.0, 1.0], [9.0; 6], [9.0; 6], [9.0; 6]]);
    assert_eq!(boxes(&w, false, 0, false, 100.0, o, inv)[0], NONE);
}

#[test]
fn boxes_half_precision() {
    // child 0 of a half box: (-1,-1,-1) .. (1,1,1); ray from (0,0,-5) along +z -> depth 4
    let mut w = [0u32; 32];
    w[0] = 0x200;
    w[4] = 0xbc00_bc00;
    w[5] = 0x3c00_bc00;
    w[6] = 0x3c00_3c00;
    // children 1-3: bounds all +0 -> x/y slab [0,0] at origin 0 with inverse inf: 0*inf = NaN.
    // Use origin x = 0.5 instead so they miss cleanly (exit -inf).
    let r = boxes(&w, true, 0, false, 100.0, [0.5, 0.5, -5.0], [f32::INFINITY, f32::INFINITY, 1.0]);
    assert_eq!(r, [0x200, NONE, NONE, NONE]);
}

/// Guest memory for `intersect`: mapped 16 KiB pages of dwords.
struct Mem(HashMap<u64, u32>, Vec<u64>);

impl Mem {
    fn new(pages: &[u64]) -> Self {
        Mem(HashMap::new(), pages.to_vec())
    }
    fn put(&mut self, addr: u64, words: &[u32]) {
        for (i, w) in words.iter().enumerate() {
            self.0.insert(addr + 4 * i as u64, *w);
        }
    }
    fn read(&self, addr: u64) -> Option<u32> {
        self.1.contains(&(addr >> 14)).then(|| self.0.get(&addr).copied().unwrap_or(0))
    }
}

#[test]
fn intersect_end_to_end() {
    let t = tsharp(0x8000_0000, 0); // sorted
    let base = 0x10_0000u64;
    // full box node at index 2 (blocks 0x10_0080, 0x10_00c0), page 0x40 mapped
    let w = full_box([
        [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0],
        [-1.0, -1.0, 10.0, 1.0, 1.0, 12.0],
        [-1.0, -1.0, -10.0, 1.0, 1.0, -8.0],
        [-1.0, -1.0, 1.0, 1.0, 1.0, 2.0],
    ]);
    let mut m = Mem::new(&[base >> 14]);
    m.put(base + 2 * 64, &w);
    let r = Ray { extent: 100.0, origin: [0.0, 0.0, -5.0], dir: [0.0, 0.0, 1.0], inv_dir: [f32::INFINITY, f32::INFINITY, 1.0] };
    let mut rd = |a| m.read(a);
    assert_eq!(intersect(t, (2 << 3) | 5, &r, &mut rd), [0x100, 0x103, 0x101, NONE]);
    // the same dwords read as a half box: child 0 from dwords 4-6 (bit patterns of -1.0 f32)
    let half = intersect(t, (2 << 3) | 4, &r, &mut rd);
    assert_eq!(half, boxes(&w, true, 0, true, 100.0, r.origin, r.inv_dir));
    // EXEC off: zero (:374-375)
    assert_eq!(intersect_lane(false, t, (2 << 3) | 5, &r, &mut rd), [0; 4]);
    // an unmapped node: the invalid result (:326-330)
    let mut m2 = Mem::new(&[]);
    m2.put(base + 2 * 64, &w);
    assert_eq!(intersect(t, (2 << 3) | 5, &r, &mut |a| m2.read(a)), [NONE; 4]);
    assert_eq!(intersect(t, (2 << 3) | 1, &r, &mut |a| m2.read(a)), [INF, ONE, NONE, 0]);
    // a full box whose second block is on an unmapped page: invalid
    let last = (1u64 << 14) / 64 - 1; // the last block of page 0x40
    let mut m3 = Mem::new(&[base >> 14]);
    m3.put(base + last * 64, &w[..16]);
    assert_eq!(intersect(t, (last << 3) | 5, &r, &mut |a| m3.read(a)), [NONE; 4]);
    assert_ne!(intersect(t, (last << 3) | 4, &r, &mut |a| m3.read(a)), [0; 4]);
    // a triangle node: the unit triangle in kind 0, hit at t = 1 from z = -1
    let mut tri = [0u32; 16];
    for (i, p) in unit_triangle().iter().enumerate() {
        for a in 0..3 {
            tri[i * 3 + a] = p[a].to_bits();
        }
    }
    tri[15] = 0x40;
    let mut m4 = Mem::new(&[base >> 14]);
    m4.put(base + 64, &tri);
    let r = ray([0.25, 0.5, -1.0], [0.0, 0.0, 1.0]);
    assert_eq!(intersect(t, 1 << 3, &r, &mut |a| m4.read(a)), [f(-1.0), f(-1.0), 0x40, 1]);
    // the 64-bit node pointer's high dword moves the index (node >> 3, :285)
    assert_eq!(intersect(t, (1u64 << 35) | (1 << 3), &r, &mut |a| m4.read(a)), [INF, ONE, NONE, 0]);
}
