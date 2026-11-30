//! Real-GPU differential test of the 4-wide BVH node intersection (IMAGE_BVH_INTERSECT_RAY /
//! IMAGE_BVH64_INTERSECT_RAY, `IrOp::BvhIntersectRay`) as `psvi-shc-spirv` lowers it, against
//! the CPU model of the reference (`psvi_shc_ir::bvh_model`, a line-by-line model of
//! `ref/src/graphics/shader/recompiler/backend/spirv/spirvEmitterBvh.cpp`).
//!
//! GPL-2.0-only.
//!
//! A synthetic BVH (triangle, half-box and full-box nodes, including a full box whose two blocks
//! sit on separately mapped pages and one whose second block is on an unmapped page) is placed
//! in guest memory behind a Layout v0 page table. 4096 rays, each with its own T# variant
//! (sort, grow, barycentrics, wrong type, base near 2^48), node pointer (all kinds, out of
//! range, unmapped, 64-bit) and ray (NaN and infinite components, axis-parallel directions),
//! are read from a ray table in guest memory; every lane runs the emitted intersection and
//! writes its four result dwords. The result must equal the model bit for bit, and the fault
//! bitmap must hold exactly the pages the reference's `GetBdaPointer` would record.
//!
//! Bit-exact because the emitted triangle arithmetic is `NoContraction` and the box arithmetic
//! is a subtraction followed by a multiplication (nothing to fuse). The inputs avoid the two
//! places a device may differ from the model (see the model's module comment): no input is a
//! denormal and no box bound equals a ray origin component (no `0 * inf` NaN into FMin/FMax).
//!
//! Run: `PSVI_ALLOW_REAL_GPU=1 cargo test -p psvi-shc --test bvh_intersect_gpu -- --ignored --nocapture`

#![forbid(unsafe_code)]

use psvi_shc::ir::bvh_model::{self, Ray};
use psvi_shc::ir::{
    AccessFlags, DeviceAddressAccess, HostProfile, IrOp, IrProgram, IrType, LayoutVersion, ResourceSource, Stage,
    Uniformity,
};
use psvi_shc::spirv::{
    EmittedModule, KIND_BDA_PAGETABLE, KIND_BUFFERS, KIND_FAULT_BUFFER, emit_spirv, native_binding, page_table,
    verify_spirv_structure,
};
use psvi_vk::{
    Batch, BindingDesc, Buffer, BufferDesc, CommandPool, ComputePipeline, Context, ContextConfig, Descriptor,
    DescriptorSetLayout, DevicePolicy, Layout, MemoryClass, MemoryDependency, SetLayoutKind, vk,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;
use std::time::Duration;

const WAIT: Option<Duration> = Some(Duration::from_secs(30));
const PAGE: u64 = page_table::CACHING_PAGE_SIZE; // 16 KiB
const PAGE_DWORDS: usize = (PAGE / 4) as usize;
const FAULT_BUFFER_BYTES: u64 = page_table::WRITE_BITMAP_OFFSET + page_table::CACHING_NUM_PAGES.div_ceil(128) * 16;
/// Page-table entries the test allocates (every page the test touches is below this).
const PT_PAGES: u64 = 1024;

/// Node pages: T# base = page 16. Pages 16 and 17 mapped (to non-adjacent backing slots),
/// 18 unmapped, 19 mapped. Node index i is at base + 64 i: 256 nodes per page.
const NODE_PAGE: u64 = 16;
const NODE_BASE: u64 = NODE_PAGE * PAGE;
const MAPPED_NODE_PAGES: [(u64, u64); 3] = [(16, 1), (17, 0), (19, 2)];
const UNMAPPED_NODE_PAGE: u64 = 18;
const NODE_COUNT: u64 = 1024; // T# size field: last valid index 1023
/// Ray table: 32 dwords per ray, from page 64.
const RAY_PAGE: u64 = 64;
const RAY_DWORDS: usize = 32;
const WORKGROUPS: u32 = 64;
const RAYS: usize = WORKGROUPS as usize * 64;
const RAY_PAGES: u64 = (RAYS * RAY_DWORDS * 4) as u64 / PAGE;

fn gpu_context(name: &str) -> Option<Context> {
    if std::env::var("PSVI_ALLOW_REAL_GPU").ok().as_deref() != Some("1") {
        eprintln!("SKIP {name}: set PSVI_ALLOW_REAL_GPU=1 to run the real-GPU BVH differential");
        return None;
    }
    let ctx = Context::new(&ContextConfig {
        app_name: format!("psvi-shc-bvh-{name}"),
        policy: DevicePolicy::RealGpuIfAllowed,
        validation: false,
        print_validation: false,
        sync_validation: false,
    })
    .expect("create Vulkan context");
    eprintln!("{name}: running on {} ({})", ctx.caps().device_name, ctx.caps().device_type);
    Some(ctx)
}

/// Deterministic generator (xorshift64*).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as u32
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
    /// k / 64 for |k| <= 64 * limit: exact in f16 and f32.
    fn grid(&mut self, limit: u32) -> f32 {
        let k = self.below(128 * limit + 1) as i32 - 64 * limit as i32;
        k as f32 / 64.0
    }
    /// A float in [-r, r) with a full mantissa (never on the k/64 grid in practice).
    fn wide(&mut self, r: f32) -> f32 {
        let x = (self.next() >> 8) as f32 / (1u32 << 24) as f32; // [0, 1)
        let v = (x * 2.0 - 1.0) * r;
        // keep it off the bound grid
        if (v * 64.0).fract() == 0.0 { v + 1.0 / 4096.0 + 1.0 / 1_000_000.0 } else { v }
    }
}

/// f32 -> f16 for values on the k/64 grid (exact).
fn half(x: f32) -> u16 {
    if x == 0.0 {
        return if x.is_sign_negative() { 0x8000 } else { 0 };
    }
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    assert!((1..31).contains(&exp), "{x} outside normal f16");
    assert_eq!(b & 0x1fff, 0, "{x} not exact in f16");
    sign | ((exp as u16) << 10) | ((b >> 13) & 0x3ff) as u16
}

/// Guest memory of the test: page -> dwords.
#[derive(Default)]
struct Guest {
    pages: BTreeMap<u64, Vec<u32>>,
}

impl Guest {
    fn map(&mut self, page: u64) {
        self.pages.entry(page).or_insert_with(|| vec![0; PAGE_DWORDS]);
    }
    fn write(&mut self, addr: u64, words: &[u32]) {
        for (i, &w) in words.iter().enumerate() {
            let a = addr + 4 * i as u64;
            self.pages.get_mut(&(a / PAGE)).expect("write to an unmapped test page")[((a % PAGE) / 4) as usize] = w;
        }
    }
    fn read(&self, addr: u64) -> Option<u32> {
        // the emitted lookup covers pages below the lower-address limit only; the test stays far below it
        self.pages.get(&(addr / PAGE)).map(|p| p[((addr % PAGE) / 4) as usize])
    }
}

/// Node block contents by index: i % 4 == 0 triangle block (five vertices, flag), 1 half box,
/// 2 the first block of a full box, 3 its second block.
fn build_nodes(rng: &mut Rng, g: &mut Guest) {
    for &(page, _) in &MAPPED_NODE_PAGES {
        g.map(page);
    }
    let block = |rng: &mut Rng, index: u64| -> Vec<u32> {
        match index % 4 {
            0 => {
                let mut w: Vec<u32> = (0..15).map(|_| rng.grid(3).to_bits()).collect();
                w.push(rng.next());
                w
            }
            1 => {
                let mut w: Vec<u32> = (0..4).map(|_| if rng.below(8) == 0 { u32::MAX } else { rng.below(4096) << 3 }).collect();
                for _ in 0..4 {
                    let (lo, hi) = bounds(rng);
                    let h = [lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]].map(half);
                    for p in 0..3 {
                        w.push(u32::from(h[p * 2]) | (u32::from(h[p * 2 + 1]) << 16));
                    }
                }
                w
            }
            _ => Vec::new(),
        }
    };
    for index in 0..NODE_COUNT {
        let addr = NODE_BASE + index * 64;
        if (addr / PAGE) == UNMAPPED_NODE_PAGE {
            continue;
        }
        match index % 4 {
            0 | 1 => {
                let w = block(rng, index);
                g.write(addr, &w);
            }
            2 if matches!(index, 254 | 510) => {}
            2 => {
                // full box over this block and the next (32 dwords)
                let mut w: Vec<u32> = (0..4).map(|_| if rng.below(8) == 0 { u32::MAX } else { rng.below(4096) << 3 }).collect();
                for _ in 0..4 {
                    let (lo, hi) = bounds(rng);
                    w.extend([lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]].map(f32::to_bits));
                }
                w.resize(32, 0);
                g.write(addr, &w[..16]);
                if ((addr + 64) / PAGE) != UNMAPPED_NODE_PAGE {
                    g.write(addr + 64, &w[16..]);
                }
            }
            _ => {}
        }
    }
    // full boxes across page boundaries: index 255 (pages 16 -> 17, both mapped) and 511
    // (17 -> 18, the second block unmapped); index 1023 is the last node.
    for index in [255u64, 511] {
        let mut w: Vec<u32> = (0..4).map(|i| 0x7000 + i).collect();
        for _ in 0..4 {
            let (lo, hi) = bounds(rng);
            w.extend([lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]].map(f32::to_bits));
        }
        w.resize(32, 0);
        let addr = NODE_BASE + index * 64;
        g.write(addr, &w[..16]);
        if g.pages.contains_key(&((addr + 64) / PAGE)) {
            g.write(addr + 64, &w[16..]);
        }
    }
}

/// Child box bounds on the k/64 grid in [-4, 4]; one in eight is empty (min > max on an axis).
fn bounds(rng: &mut Rng) -> ([f32; 3], [f32; 3]) {
    let mut lo = [0f32; 3];
    let mut hi = [0f32; 3];
    for a in 0..3 {
        let x = rng.grid(4);
        let y = rng.grid(4);
        (lo[a], hi[a]) = if x <= y { (x, y) } else { (y, x) };
    }
    if rng.below(8) == 0 {
        let a = rng.below(3) as usize;
        std::mem::swap(&mut lo[a], &mut hi[a]);
    }
    (lo, hi)
}

/// One ray record: T#, node pointer (lo, hi), extent, origin, dir, inverse dir, EXEC flag.
#[derive(Clone, Copy, Debug)]
struct Rec {
    tsharp: [u32; 4],
    node: [u32; 2],
    extent: u32,
    origin: [u32; 3],
    dir: [u32; 3],
    inv: [u32; 3],
    exec: bool,
}

impl Rec {
    fn words(&self) -> [u32; RAY_DWORDS] {
        let mut w = [0u32; RAY_DWORDS];
        w[..4].copy_from_slice(&self.tsharp);
        w[4..6].copy_from_slice(&self.node);
        w[6] = self.extent;
        w[7..10].copy_from_slice(&self.origin);
        w[10..13].copy_from_slice(&self.dir);
        w[13..16].copy_from_slice(&self.inv);
        w[16] = u32::from(self.exec);
        w
    }
    fn ray(&self) -> Ray {
        Ray::from_bits(self.extent, self.origin, self.dir, self.inv)
    }
    fn node64(&self) -> u64 {
        u64::from(self.node[0]) | (u64::from(self.node[1]) << 32)
    }
}

fn tsharp(base: u64, size: u64, sort: bool, grow: u32, bary: bool, ty: u32) -> [u32; 4] {
    let field = base >> 8;
    [
        field as u32,
        ((field >> 32) as u32 & 0xff) | (grow << 23) | (u32::from(sort) << 31),
        size as u32,
        ((size >> 32) as u32 & 0x3ff) | (u32::from(bary) << 24) | (ty << 28),
    ]
}

fn build_rays(rng: &mut Rng) -> Vec<Rec> {
    let mut out = Vec::with_capacity(RAYS);
    for i in 0..RAYS {
        let sort = rng.below(2) == 1;
        let grow = [0, 1, 7, 255][rng.below(4) as usize];
        let bary = rng.below(2) == 1;
        let mut t = tsharp(NODE_BASE, NODE_COUNT - 1, sort, grow, bary, 8);
        // the node: a block designed for its kind, mostly on mapped pages
        let mut index = loop {
            let x = u64::from(rng.below(NODE_COUNT as u32));
            // 254..=255 and 510..=511 hold the special cross-page full boxes (see build_nodes)
            if (NODE_BASE + x * 64) / PAGE != UNMAPPED_NODE_PAGE && !matches!(x, 254 | 255 | 510 | 511) {
                break x;
            }
        };
        let kind = match index % 4 {
            0 => rng.below(4),
            1 => 4,
            2 => 5,
            _ => {
                index -= 1; // the second block of a full box
                5
            }
        };
        let mut node = [((index << 3) as u32) | kind, (index >> 29) as u32];
        let origin = [rng.wide(6.0), rng.wide(6.0), rng.wide(6.0)];
        let target = [rng.wide(2.0), rng.wide(2.0), rng.wide(2.0)];
        let mut dir: [f32; 3] = std::array::from_fn(|a| target[a] - origin[a]);
        if rng.below(6) == 0 {
            dir[rng.below(3) as usize] = if rng.below(2) == 0 { 0.0 } else { -0.0 };
        }
        let mut inv = dir.map(|d| 1.0 / d);
        let mut extent = match rng.below(4) {
            0 => f32::INFINITY,
            1 => rng.wide(4.0).abs(),
            _ => 2.0 + rng.wide(30.0).abs(),
        };
        let mut origin = origin;
        // special cases, one in two rays
        match i % 32 {
            1 => node[0] = (node[0] & !7) | (6 + rng.below(2)),          // kinds 6, 7
            3 => node[0] = ((1100 + rng.below(100)) << 3) | rng.below(6), // index past the size
            5 => node[1] = 1 + rng.below(3),                               // 64-bit pointer, far
            7 => {
                // a node on the unmapped page (first block)
                let x = 512 + u64::from(rng.below(256));
                node = [((x << 3) as u32) | rng.below(6), 0];
            }
            9 => node = [(511 << 3) | 5, 0],  // full box: second block unmapped
            11 => node = [(255 << 3) | 5, 0], // full box over two mapped pages
            13 => node = [(511 << 3) | 4, 0], // half box on the last block of page 17
            15 => t[3] = (t[3] & 0x0fff_ffff) | (9 << 28), // not a BVH T#
            17 => {
                // base 2^48 - 256, node index 4: its address is 2^48, invalid (:300), nothing fetched
                t = tsharp((1u64 << 48) - 256, NODE_COUNT - 1, sort, grow, bary, 8);
                node = [(4 << 3) | (rng.below(2) * 4), 0];
            }
            19 => extent = f32::NAN,
            21 => origin[rng.below(3) as usize] = f32::NAN,
            23 => dir[rng.below(3) as usize] = f32::NAN,
            25 => inv[rng.below(3) as usize] = f32::NAN,
            27 => origin[rng.below(3) as usize] = if rng.below(2) == 0 { f32::INFINITY } else { f32::NEG_INFINITY },
            29 => node = [(1023 << 3) | rng.below(5), 0], // the last node (kinds 0-4)
            31 => node = [(1023 << 3) | 5, 0],            // a full box past the last node
            _ => {}
        }
        out.push(Rec {
            tsharp: t,
            node,
            extent: extent.to_bits(),
            origin: origin.map(f32::to_bits),
            dir: dir.map(f32::to_bits),
            inv: inv.map(f32::to_bits),
            exec: i % 7 != 3,
        });
    }
    out
}

/// out[gid * 4 + c] = BvhIntersectRay(record gid)[c]; the record at u4:u5 + gid * 128.
fn build_ir() -> IrProgram {
    let mut ir = IrProgram::new(Stage::Compute, 0xb4b4, 64);
    ir.compute.workgroup_size = [64, 1, 1];
    ir.resources.device_address_access = DeviceAddressAccess::ReadOnly;
    let bb = ir.add_block();
    let out = ir.resources.get_or_insert_buffer(ResourceSource::UserData { start_sgpr: 8, dwords: 4 }, AccessFlags::WRITE, false, false);
    let lo = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(4));
    let hi = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::GetUserData(5));
    let gid = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::GetGlobalInvocationId(0));
    let seven = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(7));
    let two = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(2));
    let zero = ir.emit(bb, IrType::U32, Uniformity::Uniform, IrOp::ConstU32(0));
    let off = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(gid, seven));
    let rec = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::IAdd(lo, off));
    let w: Vec<_> = (0..17)
        .map(|k| {
            ir.emit(
                bb,
                IrType::U32,
                Uniformity::Varying,
                IrOp::DeviceAddrLoad { addr_lo: rec, addr_hi: hi, byte_offset: 4 * k, count: 1 },
            )
        })
        .collect();
    let exec = ir.emit(bb, IrType::Bool, Uniformity::Varying, IrOp::CmpNe(w[16], zero));
    let x = ir.emit(
        bb,
        IrType::Vec4U32,
        Uniformity::Varying,
        IrOp::BvhIntersectRay {
            descriptor: [w[0], w[1], w[2], w[3]],
            node_ptr_lo: w[4],
            node_ptr_hi: w[5],
            ray_extent: w[6],
            ray_origin: [w[7], w[8], w[9]],
            ray_dir: [w[10], w[11], w[12]],
            ray_inv_dir: [w[13], w[14], w[15]],
            exec,
        },
    );
    let values: Vec<_> =
        (0..4u8).map(|i| ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::ExtractElement { composite: x, index: i })).collect();
    let at = ir.emit(bb, IrType::U32, Uniformity::Varying, IrOp::Shl(gid, two));
    ir.emit(bb, IrType::Void, Uniformity::Varying, IrOp::BufferStore { buffer: out, dword_offset: at, values });
    ir
}

fn submit(ctx: &Context, pool: &mut CommandPool, f: impl FnOnce(&mut psvi_vk::Recorder<'_>)) {
    let mut rec = pool.begin_primary().expect("begin");
    f(&mut rec);
    let list = rec.finish().expect("finish");
    let t = ctx.queue().submit(Batch::new().with(list)).expect("submit");
    ctx.queue().wait(t, WAIT).expect("wait");
}

fn barrier(rec: &mut psvi_vk::Recorder<'_>, src: vk::PipelineStageFlags2, dst: vk::PipelineStageFlags2) {
    rec.memory_barrier(MemoryDependency {
        src_stage: src,
        src_access: vk::AccessFlags2::MEMORY_WRITE,
        dst_stage: dst,
        dst_access: vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
    });
}

fn buffer(ctx: &Context, name: &'static str, size: u64, usage: vk::BufferUsageFlags, class: MemoryClass) -> Buffer {
    Buffer::new(ctx, &BufferDesc { name, size, usage, class }).expect(name)
}

#[test]
#[ignore = "real-GPU test; run with PSVI_ALLOW_REAL_GPU=1 cargo test -p psvi-shc --test bvh_intersect_gpu -- --ignored --nocapture"]
fn gpu_bvh_intersect_matches_reference_model() {
    let Some(ctx) = gpu_context("bvh_intersect") else {
        return;
    };
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut guest = Guest::default();
    build_nodes(&mut rng, &mut guest);
    let rays = build_rays(&mut rng);
    for p in 0..RAY_PAGES {
        guest.map(RAY_PAGE + p);
    }
    for (i, r) in rays.iter().enumerate() {
        guest.write(RAY_PAGE * PAGE + (i * RAY_DWORDS * 4) as u64, &r.words());
    }

    // expected results and faults (the model reads only node blocks; ray records are mapped)
    let mut expected = Vec::with_capacity(RAYS * 4);
    let mut expected_faults: BTreeSet<u64> = BTreeSet::new();
    let mut stats: HashMap<&str, usize> = HashMap::new();
    for r in &rays {
        let ray = r.ray();
        let res = bvh_model::intersect_lane(r.exec, r.tsharp, r.node64(), &ray, &mut |a| guest.read(a));
        if r.exec {
            let mut fetched = false;
            if let Some(f) = bvh_model::node_fetch(r.tsharp, r.node64(), &ray) {
                fetched = true;
                for a in std::iter::once(f.first).chain(f.second) {
                    if guest.read(a).is_none() {
                        assert!(a / PAGE < PT_PAGES, "test fault page {:#x} beyond the test page table", a / PAGE);
                        expected_faults.insert(a / PAGE);
                        fetched = false;
                    }
                }
            }
            let kind = bvh_model::node_kind(r.node64());
            let key = if !fetched {
                "invalid"
            } else if kind < 4 {
                if res[0] == 0x7f80_0000 && res[1] == 0x3f80_0000 { "triangle miss" } else { "triangle hit" }
            } else if res.iter().any(|&c| c != u32::MAX) {
                "box with a hit child"
            } else {
                "box all missed"
            };
            *stats.entry(key).or_default() += 1;
        } else {
            *stats.entry("outside EXEC").or_default() += 1;
        }
        expected.extend(res);
    }
    let mut keys: Vec<_> = stats.iter().collect();
    keys.sort();
    eprintln!("cases: {keys:?}; expected fault pages {expected_faults:?}");
    for k in ["invalid", "triangle hit", "triangle miss", "box with a hit child", "box all missed", "outside EXEC"] {
        assert!(stats.get(k).copied().unwrap_or(0) >= 10, "too few '{k}' cases: {stats:?}");
    }

    // module
    let ir = build_ir();
    let module: EmittedModule = emit_spirv(&ir, &HostProfile::default()).expect("emit");
    verify_spirv_structure(&module.spirv).expect("structure");
    assert_eq!(module.layout_version, LayoutVersion::V0);
    assert!(module.gaps.is_empty(), "gaps: {:?}", module.gaps);

    // device memory: page table, fault buffer, backing pages (one slot per mapped page)
    let mut pool = CommandPool::new(&ctx, "bvh").expect("pool");
    let usage_rw = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
    let pt = buffer(&ctx, "bvh.pagetable", PT_PAGES * 8, usage_rw, MemoryClass::GpuOnly);
    let fault = buffer(&ctx, "bvh.fault", FAULT_BUFFER_BYTES, usage_rw, MemoryClass::GpuOnly);
    let fault_rb = buffer(&ctx, "bvh.fault_rb", FAULT_BUFFER_BYTES, vk::BufferUsageFlags::TRANSFER_DST, MemoryClass::Readback);
    let slots = MAPPED_NODE_PAGES.len() as u64 + RAY_PAGES;
    let backing = buffer(
        &ctx,
        "bvh.backing",
        slots * PAGE,
        usage_rw | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        MemoryClass::GpuOnly,
    );
    let bda = backing.device_address().expect("backing device address");
    let out_bytes = (RAYS * 4 * 4) as u64;
    let out = buffer(&ctx, "bvh.out", out_bytes, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST, MemoryClass::Readback);
    let mut slot_of: Vec<(u64, u64)> = MAPPED_NODE_PAGES.to_vec();
    for p in 0..RAY_PAGES {
        slot_of.push((RAY_PAGE + p, MAPPED_NODE_PAGES.len() as u64 + p));
    }
    submit(&ctx, &mut pool, |rec| {
        rec.fill_buffer(&pt, 0, PT_PAGES * 8, 0).expect("fill pt");
        rec.fill_buffer(&fault, 0, FAULT_BUFFER_BYTES, 0).expect("fill fault");
        rec.fill_buffer(&out, 0, out_bytes, 0xcccd_cccd).expect("poison out");
        barrier(rec, vk::PipelineStageFlags2::TRANSFER, vk::PipelineStageFlags2::TRANSFER);
        for &(page, slot) in &slot_of {
            let words = &guest.pages[&page];
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            for (c, chunk) in bytes.chunks(65536).enumerate() {
                rec.update_buffer(&backing, slot * PAGE + (c * 65536) as u64, chunk).expect("upload page");
            }
            rec.update_buffer(&pt, page * 8, &(bda + slot * PAGE).to_le_bytes()).expect("page-table entry");
        }
        barrier(rec, vk::PipelineStageFlags2::TRANSFER, vk::PipelineStageFlags2::COMPUTE_SHADER);
    });

    // pipeline: buffer 0, page table, fault buffer; 128-byte push block
    let bindings = [KIND_BUFFERS, KIND_BDA_PAGETABLE, KIND_FAULT_BUFFER]
        .map(|k| BindingDesc::new(native_binding(Stage::Compute, k), vk::DescriptorType::STORAGE_BUFFER, vk::ShaderStageFlags::COMPUTE));
    let set_layout = Arc::new(DescriptorSetLayout::new(&ctx, "bvh", SetLayoutKind::Push, &bindings).expect("set layout"));
    let pc_range = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 128 }];
    let layout = Arc::new(Layout::with_sets(&ctx, "bvh", &[set_layout], &pc_range).expect("layout"));
    let spirv: Vec<u8> = module.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
    let pipe = ComputePipeline::new(&ctx, layout, "bvh", &spirv).expect("pipeline");
    // push data: the user-data registers the program reads, in order (u4:u5 the ray table;
    // shader_data_user_registers), then buffer 0 offset and size
    let table = RAY_PAGE * PAGE;
    let mut pc_words = [0u32; 32];
    for (j, reg) in psvi_shc::ir::shader_data_user_registers(&ir).into_iter().enumerate() {
        pc_words[j] = match reg {
            4 => table as u32,
            5 => (table >> 32) as u32,
            r => panic!("unexpected user-data register {r}"),
        };
    }
    let mo = module.memory_offset_dword as usize;
    assert_eq!(module.push_data_start_dword, 0);
    pc_words[mo] = 0;
    pc_words[mo + 1] = out_bytes as u32;
    let pc: Vec<u8> = pc_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let descs = [
        Descriptor::storage(native_binding(Stage::Compute, KIND_BUFFERS), &out, 0, vk::WHOLE_SIZE),
        Descriptor::storage(native_binding(Stage::Compute, KIND_BDA_PAGETABLE), &pt, 0, vk::WHOLE_SIZE),
        Descriptor::storage(native_binding(Stage::Compute, KIND_FAULT_BUFFER), &fault, 0, vk::WHOLE_SIZE),
    ];
    submit(&ctx, &mut pool, |rec| {
        rec.bind_compute(&pipe);
        rec.push_descriptor_slice(vk::PipelineBindPoint::COMPUTE, pipe.layout(), 0, &descs).expect("descriptors");
        rec.push_constants(pipe.layout(), 0, &pc).expect("push constants");
        rec.dispatch(WORKGROUPS, 1, 1).expect("dispatch");
        barrier(rec, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::PipelineStageFlags2::TRANSFER | vk::PipelineStageFlags2::HOST);
        rec.copy_buffer(&fault, 0, &fault_rb, 0, FAULT_BUFFER_BYTES).expect("copy faults");
        barrier(rec, vk::PipelineStageFlags2::TRANSFER, vk::PipelineStageFlags2::HOST);
    });
    let got: Vec<u32> =
        out.mapped(0, out_bytes).expect("out").chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let faults: BTreeSet<u64> = fault_rb
        .mapped(0, FAULT_BUFFER_BYTES)
        .expect("faults")
        .chunks_exact(4)
        .enumerate()
        .flat_map(|(i, c)| {
            let w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            (0..32).filter(move |b| w >> b & 1 != 0).map(move |b| (i as u64) * 32 + b)
        })
        .collect();

    let mut mismatches = 0usize;
    for (i, r) in rays.iter().enumerate() {
        let (g, e) = (&got[i * 4..i * 4 + 4], &expected[i * 4..i * 4 + 4]);
        if g != e {
            if mismatches < 12 {
                eprintln!("ray {i}: got {g:08x?} expected {e:08x?} rec {r:?}");
            }
            mismatches += 1;
        }
    }
    assert_eq!(mismatches, 0, "{mismatches} of {RAYS} rays differ from the reference model");
    assert_eq!(faults, expected_faults, "fault pages");
    println!(
        "PASS gpu_bvh_intersect_matches_reference_model: {RAYS} rays bit-exact ({:?}), fault pages {:?}",
        {
            let mut v: Vec<_> = stats.into_iter().collect();
            v.sort();
            v
        },
        faults
    );
}
