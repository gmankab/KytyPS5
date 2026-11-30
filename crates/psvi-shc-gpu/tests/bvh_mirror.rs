// GPL-2.0-only. psvi_shc_gpu::bvh_mirror on the reference's test BVH: the fan BLAS and TLAS of
// tests/BvhMirrorGpuTests.inc (GuestBvh :1-64, WriteFanBlas :66-89, CheckBvhMirror :107-136) in
// header formats 1, 3 and 10. CPU only.

use std::collections::HashMap;

use psvi_shc_gpu::bvh_mirror::{GuestWords, Invalid, ROOT_LINK, mirror};

#[derive(Default)]
struct Mem(HashMap<u64, u32>);

impl GuestWords for Mem {
    fn word(&self, address: u64) -> Option<u32> {
        // every word of the two test pages is present (zero unless written)
        (BLAS..TLAS + PAGE).contains(&address).then(|| self.0.get(&address).copied().unwrap_or(0))
    }
}

const PAGE: u64 = 0x10000;
const BLAS: u64 = 0x1_0000_0000;
const TLAS: u64 = BLAS + PAGE;
const EMPTY: u32 = !0;

fn link(index: u32, kind: u32) -> u32 {
    index << 3 | kind
}

/// GuestBvh of the reference test, writing into `mem` at `base`.
struct Bvh<'a> {
    mem: &'a mut Mem,
    base: u64,
    format: u32,
}

impl Bvh<'_> {
    fn w(&mut self, word: u64, v: u32) {
        self.mem.0.insert(self.base + 4 * word, v);
    }
    fn header(&mut self, properties: u32, size: u32) {
        self.w(0, 0x5f52_5350);
        self.w(1, 0x4c48_5642);
        self.w(0x10 / 4, size);
        let extra = if self.format == 10 { 0x0202_0000 } else { 0 };
        self.w(0x18 / 4, properties | extra);
        self.w(0xfc / 4, self.format);
    }
    fn records(&mut self, nodes: u32, begin: u32, end: u32) {
        let at = if self.format == 10 { 2 } else { 0 };
        self.w(at + 0x50 / 4, nodes);
        self.w(at + 0x58 / 4, end);
        self.w(at + 0x84 / 4, begin);
    }
    fn instances(&mut self, offset: u32, count: u32) {
        self.w(if self.format == 10 { 0x30 } else { 0x28 } / 4, offset);
        self.w(if self.format == 3 { 0x74 } else { 0x70 } / 4, count);
    }
    fn children(&mut self, unit: u64, links: [u32; 4]) {
        for (i, l) in links.into_iter().enumerate() {
            self.w(unit * 16 + i as u64, l);
        }
    }
    fn fan(&mut self, unit: u64, xy: [f32; 10], remap: u32) {
        for v in 0..5u64 {
            self.w(unit * 16 + v * 3, xy[2 * v as usize].to_bits());
            self.w(unit * 16 + v * 3 + 1, xy[2 * v as usize + 1].to_bits());
            self.w(unit * 16 + v * 3 + 2, 5.0f32.to_bits());
        }
        self.w(unit * 16 + 15, remap);
    }
    fn record(&mut self, index: u32, unit: u32, triangle: u32, last: bool) {
        self.w(u64::from(index) * 2, link(unit, triangle));
        self.w(u64::from(index) * 2 + 1, index | if last { 1 << 31 } else { 0 });
    }
    /// Flags: mask in bits 8..15; object-to-world columns. Format 10: BLAS >> 3 at +48 under
    /// the low flags at bit 54, mask in bits 24..31, rows.
    fn instance(&mut self, offset: u64, blas: u64, root: u32, flags: u32, columns: [f32; 12]) {
        let at = offset / 4;
        let v10 = self.format == 10;
        let encoded = if v10 { blas >> 3 | u64::from(flags & 0xff) << 54 } else { blas };
        self.w(at + if v10 { 12 } else { 0 }, encoded as u32);
        self.w(at + if v10 { 13 } else { 1 }, (encoded >> 32) as u32);
        self.w(at + 56 / 4, root);
        self.w(at + 60 / 4, if v10 { ((flags >> 8) & 0xff) << 24 } else { flags });
        for (i, c) in columns.into_iter().enumerate() {
            let i = i as u64;
            self.w(at + 64 / 4 + if v10 { i % 3 * 4 + i / 3 } else { i }, c.to_bits());
        }
    }
}

const IDENTITY: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];

/// WriteFanBlas plus the CheckBvhMirror TLAS: A (records 96, 97) and B (98, 99) scaled and
/// moved, the whole BLAS with an empty mask, and an empty root.
fn scene(format: u32) -> Mem {
    let mut mem = Mem::default();
    {
        let mut b = Bvh { mem: &mut mem, base: BLAS, format };
        b.header(0x40, 100 * 8);
        b.records(12, 96, 100);
        b.children(4, [link(6, 5), link(8, 5), EMPTY, EMPTY]);
        b.children(6, [link(96, 0), EMPTY, EMPTY, EMPTY]);
        b.children(8, [link(98, 0), link(99, 0), EMPTY, EMPTY]);
        // the guest's u and v weigh fan vertices (2, 0), (0, 1), (1, 2) and (2, 1)
        b.fan(10, [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 9.0, 9.0], 0x02 | 0x04 << 8);
        b.fan(11, [3.0, 0.0, 9.0, 9.0, 3.0, 2.0, 5.0, 2.0, 4.0, 4.0], 0x09 << 16 | 0x06 << 24);
        b.record(96, 10, 0, false);
        b.record(97, 10, 1, true);
        b.record(98, 11, 2, true);
        b.record(99, 11, 3, true);
    }
    {
        let mut t = Bvh { mem: &mut mem, base: TLAS, format };
        t.header(0x2c, 0x100 + 4 * 128);
        t.instances(0x100, 4);
        t.instance(0x100, BLAS, link(6, 5), 0xff01, IDENTITY);
        t.instance(0x180, BLAS, link(8, 5), 0xff02, [2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 10.0, 0.0, 1.0]);
        t.instance(0x200, BLAS, link(4, 5), 0x0001, IDENTITY);
        t.instance(0x280, BLAS, EMPTY, 0xff01, IDENTITY);
    }
    mem
}

fn v(x: f32, y: f32) -> [f32; 3] {
    [x, y, 5.0]
}

#[test]
fn mirrors_the_reference_fan_scene_in_every_format() {
    for format in [1, 3, 10] {
        let m = mirror(&scene(format), TLAS, 8);
        assert_eq!(m.invalid, None, "format {format}");
        assert_eq!((m.instances, m.records), (4, TLAS + 0x100), "format {format}");
        // the empty mask (slot 2) and the empty root (slot 3) are never hit: no host instance
        let slots: Vec<u32> = m.hosts.iter().map(|h| h.slot).collect();
        assert_eq!(slots, vec![0, 1], "format {format}");
        let a = &m.pairs[m.hosts[0].pair];
        let b = &m.pairs[m.hosts[1].pair];
        assert_eq!((a.root, a.first, a.count), (link(6, 5), 96, 2), "format {format}");
        assert_eq!((b.root, b.first, b.count), (link(8, 5), 98, 2), "format {format}");
        assert_eq!(m.hosts[0].mask, 0xff);
        // IDENTITY is in the guest's column form; the host transform is rows
        assert_eq!(m.hosts[0].transform, [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        // columns (2,0,0) (0,1,0) (0,0,1) (10,0,1) as rows
        assert_eq!(m.hosts[1].transform, [2.0, 0.0, 0.0, 10.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0], "format {format}");
        // Vulkan order (other, u vertex, v vertex) of fan triangles 0..3
        assert_eq!(a.vertices, vec![v(1.0, 0.0), v(0.0, 1.0), v(0.0, 0.0), v(0.0, 1.0), v(1.0, 0.0), v(1.0, 1.0)], "format {format}");
        assert_eq!(b.vertices, vec![v(3.0, 2.0), v(5.0, 2.0), v(4.0, 4.0), v(3.0, 2.0), v(3.0, 0.0), v(4.0, 4.0)], "format {format}");
    }
}

#[test]
fn whole_blas_root_mirrors_the_header_range() {
    let mut mem = scene(1);
    // give slot 2 (the BLAS root) a mask: it mirrors records [begin, end) without a walk
    Bvh { mem: &mut mem, base: TLAS, format: 1 }.instance(0x200, BLAS, link(4, 5), 0xff01, IDENTITY);
    let m = mirror(&mem, TLAS, 8);
    assert_eq!(m.invalid, None);
    let whole = &m.pairs[m.hosts[2].pair];
    assert_eq!(whole.root & !1, ROOT_LINK);
    assert_eq!((whole.first, whole.count, whole.vertices.len()), (96, 4, 12));
}

#[test]
fn invalid_mirrors_say_why() {
    // an AABB instance (+112 bit 31) has no mirror
    let mut mem = scene(1);
    mem.0.insert(TLAS + 0x100 + 112, 1 << 31);
    assert_eq!(mirror(&mem, TLAS, 8).invalid, Some(Invalid::Unmirrored { slot: 0 }));
    // a remap naming one vertex twice (u = v = 1) is malformed
    let mut mem = scene(1);
    mem.0.insert(BLAS + 10 * 64 + 60, 0x05 | 0x04 << 8);
    assert!(matches!(mirror(&mem, TLAS, 8).invalid, Some(Invalid::Malformed { slot: 0, .. })));
    // more guest instances than slots
    assert_eq!(mirror(&scene(1), TLAS, 3).invalid, Some(Invalid::TooManyInstances { guest: 4, slots: 3 }));
    // a BLAS outside the present pages reads absent
    let mut mem = scene(1);
    Bvh { mem: &mut mem, base: TLAS, format: 1 }.instance(0x100, 0x7_0000_0000, link(6, 5), 0xff01, IDENTITY);
    assert!(matches!(mirror(&mem, TLAS, 8).invalid, Some(Invalid::Malformed { slot: 0, .. }) | Some(Invalid::Absent)));
    // not a TLAS header
    assert_eq!(mirror(&scene(1), BLAS, 8).invalid, Some(Invalid::TlasHeader));
}
