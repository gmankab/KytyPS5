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
