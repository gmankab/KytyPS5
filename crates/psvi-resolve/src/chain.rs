//! The command-chain walk over a capture, in call order: each Submit starts a walk at its command
//! buffer, each ReleaseRewind resumes at the released REWIND, with guest memory as of that call
//! (the same reconstruction the capture tools use). For every draw/dispatch packet it records
//! where it was found (call ordinal, queue) and the SH registers the resolve stage needs from the
//! raw register state; optionally it records every guest page the walk read (memory census).

use psvi_capture::{Call, Capture, GuestMemory, MemError};
use psvi_pm4::{
    CommandMemory, DecodeOptions, Decoded, Flow, MemFault, Packet, PacketCtx, RegSpace,
    RegisterShadow, Visitor, WalkEnd, Walker,
};
use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

/// SH user-data bases (dword offsets in the SH space).
pub const SH_USER_DATA_PS: u32 = 0x0C;
pub const SH_USER_DATA_GS: u32 = 0x8C;
pub const SH_USER_DATA_HS: u32 = 0x10C;
pub const SH_USER_DATA_CS: u32 = 0x240;
pub const SH_COMPUTE_NUM_THREAD_X: u32 = 0x207;

/// Registers captured per op: PS user data (32), GS (32), HS (32), CS (16), num_thread x/y/z.
#[derive(Clone, Debug)]
pub struct OpRegs {
    pub ps: [u32; 32],
    pub gs: [u32; 32],
    pub hs: [u32; 32],
    pub cs: [u32; 16],
    pub num_thread: [u32; 3],
}

impl OpRegs {
    fn from_shadow(s: &RegisterShadow) -> Self {
        let get = |o: u32| s.get(RegSpace::Sh, o);
        let mut r = OpRegs {
            ps: [0; 32],
            gs: [0; 32],
            hs: [0; 32],
            cs: [0; 16],
            num_thread: [0; 3],
        };
        for i in 0..32u32 {
            r.ps[i as usize] = get(SH_USER_DATA_PS + i);
            r.gs[i as usize] = get(SH_USER_DATA_GS + i);
            r.hs[i as usize] = get(SH_USER_DATA_HS + i);
        }
        for i in 0..16u32 {
            r.cs[i as usize] = get(SH_USER_DATA_CS + i);
        }
        for i in 0..3u32 {
            r.num_thread[i as usize] = get(SH_COMPUTE_NUM_THREAD_X + i);
        }
        r
    }
}

/// Where one draw/dispatch packet was found.
#[derive(Clone, Debug)]
pub struct OpSite {
    pub packet_addr: u64,
    pub call: u32,
    pub queue: u32,
    /// Packets this queue's walks visited before this one (since the capture start).
    pub packets_before: u64,
    pub regs: OpRegs,
}

/// A guest-memory write the command processor makes (in stream order).
#[derive(Clone, Debug)]
pub enum CpWrite {
    /// WRITE_DATA / RELEASE_MEM data: bytes at an address.
    Data { address: u64, bytes: Vec<u8> },
    /// DMA_DATA / COPY_DATA memory-to-memory copy.
    Copy { dst: u64, src: u64, bytes: u32 },
    /// DMA_DATA with an immediate source: fill with a dword.
    Fill { dst: u64, value: u32, bytes: u32 },
}

/// A CP write, positioned before site index `before_site`.
#[derive(Clone, Debug)]
pub struct CpEvent {
    pub before_site: usize,
    pub write: CpWrite,
}

fn cp_write(p: &Packet<'_>) -> Option<CpWrite> {
    let mem = |sel: u32| sel == 0 || sel == 3;
    match *p {
        Packet::WriteData {
            dst_sel: 2 | 5,
            address,
            data,
            ..
        } => Some(CpWrite::Data {
            address,
            bytes: data.iter().flat_map(|d| d.to_le_bytes()).collect(),
        }),
        Packet::ReleaseMem {
            data_sel,
            address,
            data,
            ..
        } if address != 0 && matches!(data_sel, 1 | 2) => {
            let n = if data_sel == 1 { 4 } else { 8 };
            Some(CpWrite::Data {
                address,
                bytes: data.to_le_bytes()[..n].to_vec(),
            })
        }
        Packet::DmaData {
            src_sel,
            dst_sel,
            src,
            dst,
            bytes,
            ..
        } if mem(dst_sel) && bytes > 0 => {
            if src_sel == 2 {
                Some(CpWrite::Fill {
                    dst,
                    value: src as u32,
                    bytes,
                })
            } else if mem(src_sel) {
                Some(CpWrite::Copy { dst, src, bytes })
            } else {
                None
            }
        }
        Packet::CopyData {
            src_sel,
            dst_sel: 2 | 4,
            src,
            dst,
            control,
        } => {
            let bytes = if (control >> 16) & 1 != 0 { 8 } else { 4 };
            match src_sel {
                2 | 4 | 5 => Some(CpWrite::Copy { dst, src, bytes }),
                10 | 11 => Some(CpWrite::Fill {
                    dst,
                    value: src as u32,
                    bytes: 4,
                }),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Result of the chain walk.
#[derive(Debug, Default)]
pub struct ChainScan {
    /// Sites in execution (discovery) order.
    pub sites: Vec<OpSite>,
    /// Guest pages read by the walk for calls in the census window.
    pub read_pages: BTreeSet<u64>,
    /// Command-processor memory writes in stream order (all queues).
    pub cp_writes: Vec<CpEvent>,
    pub problems: Vec<String>,
}

impl ChainScan {
    /// Per packet address, the sites in order (for matching oracle ops).
    pub fn by_address(&self) -> HashMap<u64, VecDeque<usize>> {
        let mut m: HashMap<u64, VecDeque<usize>> = HashMap::new();
        for (i, s) in self.sites.iter().enumerate() {
            m.entry(s.packet_addr).or_default().push_back(i);
        }
        m
    }
}

struct Mem<'a> {
    mem: GuestMemory<'a>,
    record: Option<&'a RefCell<BTreeSet<u64>>>,
}

impl CommandMemory for Mem<'_> {
    fn read_dwords(&self, addr: u64, out: &mut [u32]) -> Result<(), MemFault> {
        if let Some(r) = self.record
            && !out.is_empty()
        {
            let mut r = r.borrow_mut();
            let last = addr.saturating_add(out.len() as u64 * 4 - 1);
            let mut p = addr & !0xfff;
            while p <= last {
                r.insert(p);
                p += 0x1000;
            }
        }
        self.mem.read_dwords(addr, out).map_err(|e| match e {
            MemError::Unmapped { addr } => MemFault { addr },
            MemError::Corrupt(_) => MemFault { addr },
        })
    }
}

struct V<'s, 'm> {
    shadow: &'s mut RegisterShadow,
    mem: &'s Mem<'m>,
    passed: &'s mut HashSet<u64>,
    release_start: Option<u64>,
    out: &'s mut Vec<OpSite>,
    cp: &'s mut Vec<CpEvent>,
    call: u32,
    queue: u32,
    packets: &'s mut u64,
}

impl Visitor for V<'_, '_> {
    fn packet(&mut self, ctx: &PacketCtx, d: &Decoded<'_>) -> Flow {
        // Counted like KytyPS5's ExecutedPackets: one-dword fillers and predicated packets are not.
        let before = *self.packets;
        if !matches!(d.packet, Packet::Filler) && !d.predicated && d.size > 1 {
            *self.packets += 1;
        }
        if let Packet::Rewind { released: true, .. } = d.packet
            && self.release_start != Some(ctx.address)
        {
            self.passed.insert(ctx.address);
        }
        if !d.predicated
            && let Some(w) = cp_write(&d.packet)
        {
            self.cp.push(CpEvent {
                before_site: self.out.len(),
                write: w,
            });
        }
        if (d.packet.is_draw() || d.packet.is_dispatch()) && !d.predicated {
            self.out.push(OpSite {
                packet_addr: ctx.address,
                call: self.call,
                queue: self.queue,
                packets_before: before,
                regs: OpRegs::from_shadow(self.shadow),
            });
        }
        self.shadow
            .apply(&d.packet, Some(self.mem as &dyn CommandMemory));
        Flow::Continue
    }
}

/// Walks every call with index < `end_call`; pages read by walks of calls in `census` are recorded.
pub fn scan(
    cap: &Capture,
    end_call: u32,
    census: Option<std::ops::Range<u32>>,
) -> Result<ChainScan, psvi_capture::Error> {
    let mut shadows: HashMap<u32, RegisterShadow> = HashMap::new();
    let mut walkers: HashMap<bool, Walker> = HashMap::new();
    let mut pending: HashMap<u64, u32> = HashMap::new();
    let mut passed: HashSet<u64> = HashSet::new();
    let mut packets: HashMap<u32, u64> = HashMap::new();
    let mut out = ChainScan::default();
    let recorded = RefCell::new(BTreeSet::new());
    for i in 0..end_call.min(cap.num_calls()) {
        let rec = cap.call(i)?;
        let (queue, start, dwords, release) = match rec.call() {
            Call::Submit {
                queue,
                address,
                dwords,
            } => (queue, address, dwords, false),
            Call::ReleaseRewind { rewind } => {
                if passed.remove(&rewind) {
                    continue;
                }
                let q = pending.remove(&rewind).unwrap_or(0);
                (q, rewind, 6, true)
            }
            _ => continue,
        };
        let in_census = census.as_ref().is_some_and(|r| r.contains(&i));
        let mem = Mem {
            mem: cap.memory_at(i),
            record: in_census.then_some(&recorded),
        };
        let walker = walkers.entry(queue != 0).or_insert_with(|| {
            Walker::new(DecodeOptions {
                compute_queue: queue != 0,
            })
        });
        let shadow = shadows.entry(queue).or_default();
        let packets = packets.entry(queue).or_default();
        let mut v = V {
            packets,
            shadow,
            mem: &mem,
            passed: &mut passed,
            release_start: release.then_some(start),
            out: &mut out.sites,
            cp: &mut out.cp_writes,
            call: i,
            queue,
        };
        let summary = walker.walk(&mem, start, dwords, &mut v);
        match summary.end {
            WalkEnd::Suspended { rewind } => {
                pending.insert(rewind, queue);
            }
            WalkEnd::Done => {}
            e => {
                if out.problems.len() < 8 {
                    out.problems
                        .push(format!("call {i} q{queue:#x} at {start:#x}: {e:?}"));
                }
            }
        }
    }
    out.read_pages = recorded.into_inner();
    Ok(out)
}
