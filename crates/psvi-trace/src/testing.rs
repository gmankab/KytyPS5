//! A small synthetic KytyPS5 capture with a real command chain, for tests here and in other
//! crates (no real capture needed).
//!
//! Layout: range A (direct, physical 0) holds a DCB, a REWIND stub and three segments;
//! range B (direct) aliases A's physical pages 4..7; range C (flexible) holds an indirect
//! register table. The second segment is written by the CPU through the alias B (so only the
//! physical-alias rules make it visible at A). Two frames, two releases, deltas on walked and
//! unwalked pages, a changed register table between frames.

use psvi_capture::RangeInfo;
use psvi_capture::format::RangeType;
use psvi_capture::synth::{SynthCall, SynthCapture, direct_range};
use psvi_pm4::encode::Builder;
use psvi_pm4::{Packet, RegSpace};
use std::path::Path;

pub const A: u64 = 0x10_0010_0000;
pub const B: u64 = 0x10_0020_0000;
pub const C: u64 = 0x10_0030_0000;

/// Addresses inside the synthetic capture.
#[derive(Clone, Copy, Debug)]
pub struct SynthLayout {
    pub dcb: u64,
    pub dcb_dwords: u32,
    pub rewind1: u64,
    pub rewind2: u64,
    pub table: u64,
    /// Draws and dispatches over the whole chain.
    pub draws: u32,
    pub dispatches: u32,
}

fn put(mem: &mut [u8], off: usize, b: &Builder) {
    for (i, d) in b.dw.iter().enumerate() {
        mem[off + i * 4..off + i * 4 + 4].copy_from_slice(&d.to_le_bytes());
    }
}

fn bytes(b: &Builder) -> Vec<u8> {
    b.dw.iter().flat_map(|d| d.to_le_bytes()).collect()
}

/// Writes the capture into `dir` and returns its layout.
pub fn write_synth_capture(dir: &Path) -> std::io::Result<SynthLayout> {
    let mut a = vec![0u8; 0x8000];
    let mut c = vec![0u8; 0x4000];
    let table = C + 0x100;
    // Register table: two (offset, value) pairs.
    for (i, v) in [0x0cu32, 0xaaaa, 0x0d, 0xbbbb].iter().enumerate() {
        c[0x100 + i * 4..0x104 + i * 4].copy_from_slice(&v.to_le_bytes());
    }
    // DCB @A+0: state, a draw, chain to the stub.
    let stub = A + 0x1000;
    let seg2 = A + 0x5000; // = B + 0x1000
    let seg3 = A + 0x2000;
    let mut stub_b = Builder::new();
    stub_b.push(Packet::PfpSyncMe);
    let rewind1 = stub + stub_b.pos() as u64 * 4;
    stub_b.push(Packet::Rewind {
        released: false,
        offload: false,
    });
    stub_b.push(Packet::IndirectBuffer {
        address: seg2,
        dwords: 0,
        chain: true,
        control: 0,
    });
    let mut seg2_b = Builder::new();
    seg2_b.push(Packet::DispatchDirect {
        x: 4,
        y: 1,
        z: 1,
        initiator: 1,
    });
    seg2_b.push(Packet::SetReg {
        space: RegSpace::Sh,
        index_form: false,
        offset: 0x240,
        values: &[7, 8],
    });
    let rewind2_off = seg2_b.pos();
    seg2_b.push(Packet::Rewind {
        released: false,
        offload: false,
    });
    let mut seg3_b = Builder::new();
    seg3_b.push(Packet::DrawIndexAuto {
        vertex_count: 3,
        initiator: 2,
    });
    seg3_b.push(Packet::SetRegIndirect {
        space: RegSpace::Sh,
        table,
        count: 2,
    });
    seg3_b.push(Packet::DrawIndexAuto {
        vertex_count: 6,
        initiator: 2,
    });
    seg2_b.push(Packet::IndirectBuffer {
        address: seg3,
        dwords: seg3_b.dw.len() as u32,
        chain: true,
        control: 0,
    });
    // Fix the stub's chain length now that seg2 is complete.
    let mut stub_b2 = Builder::new();
    stub_b2.push(Packet::PfpSyncMe);
    stub_b2.push(Packet::Rewind {
        released: false,
        offload: false,
    });
    stub_b2.push(Packet::IndirectBuffer {
        address: seg2,
        dwords: seg2_b.dw.len() as u32,
        chain: true,
        control: 0,
    });
    let stub_b = stub_b2;
    let mut dcb = Builder::new();
    dcb.push(Packet::SetRegIndirect {
        space: RegSpace::Sh,
        table,
        count: 2,
    });
    dcb.push(Packet::SetReg {
        space: RegSpace::Sh,
        index_form: false,
        offset: 0x10,
        values: &[1, 2],
    });
    dcb.push(Packet::DrawIndexAuto {
        vertex_count: 3,
        initiator: 2,
    });
    dcb.push(Packet::IndirectBuffer {
        address: stub,
        dwords: stub_b.dw.len() as u32,
        chain: true,
        control: 0,
    });
    put(&mut a, 0, &dcb);
    put(&mut a, 0x1000, &stub_b);
    put(&mut a, 0x2000, &seg3_b);
    a[0x3000..0x3010].fill(0x5a); // an unwalked page with data
    let rewind2 = seg2 + rewind2_off as u64 * 4;

    let mut s = SynthCapture {
        chunk_bytes: 0x2000,
        frames: 2,
        ..Default::default()
    };
    s.add_range(direct_range(A, 0x8000, 0), a);
    s.add_range(direct_range(B, 0x4000, 0x4000), vec![0u8; 0x4000]);
    s.add_range(
        RangeInfo {
            start: C,
            size: 0x4000,
            offset: 0,
            protection: 0x33,
            memory_type: 0,
            kind: RangeType::Flexible,
        },
        c,
    );
    s.push(SynthCall::Start(1));
    s.push(SynthCall::Shader([0x10_0040_0000, 1, 0, 0, 0, 256, 0]));
    // The CPU writes segment 2 through the alias.
    s.push(SynthCall::Memory(vec![(B + 0x1000, bytes(&seg2_b))]));
    s.push(SynthCall::SuspendPoint);
    s.push(SynthCall::Submit {
        queue: 0,
        address: A,
        dwords: dcb.dw.len() as u32,
    });
    // Release rewind 1 (bit 31 of its body), and change the register table.
    let mut rel1 = (0x8000_0000u32).to_le_bytes().to_vec();
    rel1.truncate(4);
    s.push(SynthCall::Memory(vec![
        (rewind1 + 4, rel1.clone()),
        (table + 4, 0xcccc_u32.to_le_bytes().to_vec()),
    ]));
    s.push(SynthCall::ReleaseRewind(rewind1));
    s.push(SynthCall::SuspendPoint);
    s.push(SynthCall::Memory(vec![
        (rewind2 + 4, rel1),
        (A + 0x3008, vec![1, 2, 3, 4]),
    ]));
    s.push(SynthCall::ReleaseRewind(rewind2));
    s.push(SynthCall::FrameEnd(2));
    s.push(SynthCall::Memory(vec![(
        table,
        0x0e_u32.to_le_bytes().to_vec(),
    )]));
    s.push(SynthCall::End);
    s.write(dir)?;
    Ok(SynthLayout {
        dcb: A,
        dcb_dwords: dcb.dw.len() as u32,
        rewind1,
        rewind2,
        table,
        draws: 3,
        dispatches: 1,
    })
}

/// A synthetic pass: (pass number, first op, last op, raw bytes per target, None = no data).
pub type SynthPass = (u32, i64, i64, Vec<Option<Vec<u8>>>);

/// Golden data written by [`write_synth_gold`] (what a reader must find).
#[derive(Clone, Debug, Default)]
pub struct SynthGold {
    /// Selected gpu-state images: (source id, guest address, raw bytes per stored subresource).
    pub images: Vec<(u32, u64, Vec<Vec<u8>>)>,
    /// Passes: (pass number, first op, last op, raw bytes per stored target).
    pub passes: Vec<SynthPass>,
    pub final_pass: u32,
}

/// A deterministic texel pattern.
pub fn pattern(len: usize, seed: u32) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9e37_79b9) | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 8) as u8
        })
        .collect()
}

struct BlobOut {
    data: Vec<u8>,
}

impl BlobOut {
    /// Appends a blob (chunked zstd container, `chunk` raw bytes per chunk); returns its offset
    /// and xxh3 hex.
    fn put(&mut self, raw: &[u8], chunk: usize) -> (u64, String) {
        let off = self.data.len() as u64;
        let chunks: Vec<&[u8]> = raw.chunks(chunk.max(1)).collect();
        self.data.extend_from_slice(&0x424C_474Bu32.to_le_bytes());
        self.data
            .extend_from_slice(&(chunks.len() as u32).to_le_bytes());
        self.data
            .extend_from_slice(&(raw.len() as u64).to_le_bytes());
        for c in chunks {
            let packed = zstd::bulk::compress(c, 1).unwrap_or_default();
            self.data.extend_from_slice(&(c.len() as u32).to_le_bytes());
            self.data
                .extend_from_slice(&(packed.len() as u32).to_le_bytes());
            self.data.extend_from_slice(&packed);
        }
        (off, format!("{:016x}", crate::format::hash(raw)))
    }
}

fn sub_json(
    aspect: &str,
    level: u32,
    w: u32,
    h: u32,
    tb: u32,
    blob: Option<(u64, String)>,
    raw: usize,
) -> String {
    let (status, off, x) = match blob {
        Some((o, x)) => ("ok", o, x),
        None => ("msaa", 0, String::new()),
    };
    format!(
        r#"{{"aspect":"{aspect}","level":{level},"base_layer":0,"layers":1,"width":{w},"height":{h},"depth":1,"texel_bytes":{tb},"block_w":1,"block_h":1,"row_bytes":{},"raw_bytes":{raw},"offset":{off},"packed_bytes":0,"xxh3":"{x}","status":"{status}"}}"#,
        w * tb
    )
}

#[allow(clippy::too_many_arguments)]
fn image_json(
    id: u32,
    addr: u64,
    size: u64,
    fmt: u32,
    guest_fmt: u32,
    w: u32,
    h: u32,
    levels: u32,
    selected: bool,
    depth: bool,
    subs: &[String],
) -> String {
    format!(
        r#"{{"id":{id},"serial":{},"selected":{selected},"reason":"gpu_modified","flags":{{"gpu_modified":true,"buffer_modified":false,"cpu_dirty":false,"render_target":true,"video_out":false,"registered":true,"depth":{depth}}},"key":{{"address":"{addr:#x}","size":{size},"stencil_address":"0x0","stencil_size":0,"meta_kind":0,"meta_address":"0x0","meta_size":0,"pixel_format":{fmt},"pixel_format_name":"X","guest_format":{guest_fmt},"type":9,"width":{w},"height":{h},"depth":1,"levels":{levels},"layers":1,"pitch":{w},"bytes_per_block":4,"samples":1,"tile_mode":27,"bgra16":false,"tiled_slice_stride":{size},"first_tail_level":1}},"backing":{{"format":{fmt},"format_name":"X","image_type":1,"width":{w},"height":{h},"depth":1,"levels":{levels},"layers":1,"samples":1}},"subresources":[{}]}}"#,
        id + 100,
        subs.join(",")
    )
}

#[allow(clippy::too_many_arguments)]
fn target_json(
    role: &str,
    aspect: &str,
    addr: u64,
    fmt: u32,
    w: u32,
    h: u32,
    tb: u32,
    blob: Option<(u64, String)>,
    raw: usize,
    dedup: bool,
) -> String {
    match blob {
        Some((off, x)) => format!(
            r#"{{"role":"{role}","slot":0,"aspect":"{aspect}","guest_address":"{addr:#x}","stencil_address":"0x0","guest_format":10,"view_format":{fmt},"view_format_name":"X","format":{fmt},"format_name":"X","id":7,"serial":8,"level":0,"base_layer":0,"layers":1,"guest_width":{w},"guest_height":{h},"width":{w},"height":{h},"depth":1,"texel_bytes":{tb},"block_w":1,"block_h":1,"row_bytes":{},"raw_bytes":{raw},"offset":{off},"packed_bytes":0,"xxh3":"{x}","dedup":{dedup},"status":"ok"}}"#,
            w * tb
        ),
        None => format!(
            r#"{{"role":"{role}","slot":0,"aspect":"{aspect}","guest_address":"{addr:#x}","stencil_address":"0x0","guest_format":10,"view_format":{fmt},"view_format_name":"X","id":7,"serial":8,"level":0,"base_layer":0,"layers":1,"guest_width":{w},"guest_height":{h},"width":{w},"height":{h},"depth":1,"texel_bytes":0,"block_w":1,"block_h":1,"row_bytes":0,"raw_bytes":0,"status":"lost"}}"#
        ),
    }
}

/// Writes `gpu-state/` and `golden/` (the reference emulator's golden format, version 1) into
/// `dir` (a capture directory or any directory): 4 selected gpu-state images (one a byte copy
/// of another, one with two mips, one with an MSAA subresource without data) plus one not
/// selected; 3 passes (no targets; colour + depth + stencil; a source-deduplicated colour target
/// and a lost one) and a flip with a display target, which `final.json` names.
pub fn write_synth_gold(dir: &Path) -> std::io::Result<SynthGold> {
    let mut sg = SynthGold::default();
    std::fs::create_dir_all(dir.join("gpu-state"))?;
    std::fs::create_dir_all(dir.join("golden"))?;
    let mut sb = BlobOut { data: Vec::new() };
    let mut lines = Vec::new();
    let c0 = pattern(64 * 64 * 4, 1);
    let b0 = sb.put(&c0, 5000);
    lines.push(image_json(
        0,
        0x1000_0000,
        0x10000,
        37,
        10,
        64,
        64,
        1,
        true,
        false,
        &[sub_json("color", 0, 64, 64, 4, Some(b0), c0.len())],
    ));
    sg.images.push((0, 0x1000_0000, vec![c0.clone()]));
    let d0 = pattern(32 * 32 * 4, 2);
    let d1 = pattern(16 * 16 * 4, 3);
    let (bd0, bd1) = (sb.put(&d0, 1 << 20), sb.put(&d1, 1 << 20));
    lines.push(image_json(
        1,
        0x2000_0000,
        0x8000,
        126,
        15,
        32,
        32,
        2,
        true,
        true,
        &[
            sub_json("depth", 0, 32, 32, 4, Some(bd0), d0.len()),
            sub_json("depth", 1, 16, 16, 4, Some(bd1), d1.len()),
        ],
    ));
    sg.images.push((1, 0x2000_0000, vec![d0, d1]));
    // Same bytes as image 0, stored again by the source: the trace stores them once.
    let b2 = sb.put(&c0, 3000);
    lines.push(image_json(
        2,
        0x3000_0000,
        0x10000,
        37,
        10,
        64,
        64,
        1,
        true,
        false,
        &[sub_json("color", 0, 64, 64, 4, Some(b2), c0.len())],
    ));
    sg.images.push((2, 0x3000_0000, vec![c0.clone()]));
    lines.push(image_json(
        3,
        0x4000_0000,
        0x100,
        37,
        10,
        8,
        8,
        1,
        false,
        false,
        &[],
    ));
    lines.push(image_json(
        4,
        0x1000_4000,
        0x1000,
        9,
        1,
        16,
        16,
        1,
        true,
        false,
        &[sub_json("color", 0, 16, 16, 1, None, 256)],
    ));
    sg.images.push((4, 0x1000_4000, vec![]));
    std::fs::write(dir.join("gpu-state/images.jsonl"), lines.join("\n") + "\n")?;
    std::fs::write(dir.join("gpu-state/data.bin"), &sb.data)?;
    std::fs::write(
        dir.join("flushed.txt"),
        "0x8000000 0x2000\n0x9000000 0x1000\n",
    )?;
    std::fs::write(
        dir.join("gpu-state/summary.json"),
        "{\"format\":\"kyty-psvi-gold-state\",\"format_version\":1}",
    )?;

    let mut gb = BlobOut { data: Vec::new() };
    let mut pl = Vec::new();
    pl.push(r#"{"pass":0,"frame":0,"frame_pass":0,"kind":"pass","first_op":0,"last_op":2,"opening_op":-1,"end":"targets","selected":true,"signature":"0000000000000000","targets":[]}"#.to_string());
    sg.passes.push((0, 0, 2, vec![]));
    let col = pattern(64 * 64 * 4, 10);
    let dep = pattern(64 * 64 * 4, 11);
    let sten = pattern(64 * 64, 12);
    let (bc, bdp, bst) = (gb.put(&col, 7000), gb.put(&dep, 7000), gb.put(&sten, 7000));
    pl.push(format!(
        r#"{{"pass":1,"frame":0,"frame_pass":1,"kind":"pass","first_op":3,"last_op":9,"opening_op":3,"end":"targets","selected":true,"signature":"00000000000000aa","targets":[{},{},{}]}}"#,
        target_json("color", "color", 0x5000_0000, 37, 64, 64, 4, Some(bc.clone()), col.len(), false),
        target_json("depth", "depth", 0x6000_0000, 130, 64, 64, 4, Some(bdp), dep.len(), false),
        target_json("stencil", "stencil", 0x6000_0000, 130, 64, 64, 1, Some(bst), sten.len(), false),
    ));
    sg.passes
        .push((1, 3, 9, vec![Some(col.clone()), Some(dep), Some(sten)]));
    pl.push(format!(
        r#"{{"pass":2,"frame":1,"frame_pass":0,"kind":"pass","first_op":10,"last_op":12,"opening_op":10,"end":"suspend","selected":true,"signature":"00000000000000bb","targets":[{},{}]}}"#,
        target_json("color", "color", 0x5000_0000, 37, 64, 64, 4, Some(bc), col.len(), true),
        target_json("color", "color", 0x5100_0000, 70, 64, 64, 2, None, 0, false),
    ));
    sg.passes.push((2, 10, 12, vec![Some(col), None]));
    let disp = pattern(32 * 16 * 4, 20);
    let bdisp = gb.put(&disp, 1 << 20);
    pl.push(format!(
        r#"{{"pass":3,"frame":1,"frame_pass":1,"kind":"flip","first_op":13,"last_op":12,"opening_op":-1,"end":"flip","selected":true,"signature":"0000000000000000","handle":1,"index":0,"flip":1,"targets":[{}]}}"#,
        target_json("display", "color", 0x7000_0000, 37, 32, 16, 4, Some(bdisp), disp.len(), false),
    ));
    sg.passes.push((3, 13, 12, vec![Some(disp)]));
    sg.final_pass = 3;
    std::fs::write(dir.join("golden/passes.jsonl"), pl.join("\n") + "\n")?;
    std::fs::write(dir.join("golden/data.bin"), &gb.data)?;
    let last = pl.last().cloned().unwrap_or_default();
    std::fs::write(dir.join("golden/final.json"), last)?;
    std::fs::write(
        dir.join("golden/summary.json"),
        "{\"format\":\"kyty-psvi-gold-golden\",\"format_version\":1}",
    )?;
    Ok(sg)
}
