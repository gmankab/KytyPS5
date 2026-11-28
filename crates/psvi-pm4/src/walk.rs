//! Walks a command buffer the way KytyPS5's command processor does (`ProcessPm4`): a stack of
//! buffers, INDIRECT_BUFFER chains replace the current buffer and calls push one, the 14-dword
//! branch form chains to its taken side, COND_EXEC skips dwords when its dword is 0, and an
//! unreleased REWIND suspends the walk. Guest memory is read through [`CommandMemory`] in
//! windows into one reusable buffer; packets are decoded in place (no allocation per packet).

use crate::decode::{DecodeError, DecodeOptions, Decoded, Packet, decode};

/// A guest memory read failed at `addr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemFault {
    pub addr: u64,
}

/// Guest memory as the command processor sees it.
pub trait CommandMemory {
    fn read_dwords(&self, addr: u64, out: &mut [u32]) -> Result<(), MemFault>;

    fn read_u32(&self, addr: u64) -> Result<u32, MemFault> {
        let mut v = [0u32; 1];
        self.read_dwords(addr, &mut v)?;
        Ok(v[0])
    }

    fn read_u64(&self, addr: u64) -> Result<u64, MemFault> {
        let mut v = [0u32; 2];
        self.read_dwords(addr, &mut v)?;
        Ok(u64::from(v[0]) | (u64::from(v[1]) << 32))
    }
}

impl<T: CommandMemory + ?Sized> CommandMemory for &T {
    fn read_dwords(&self, addr: u64, out: &mut [u32]) -> Result<(), MemFault> {
        (**self).read_dwords(addr, out)
    }
}

/// A flat test memory: dwords from a base address.
#[derive(Clone, Debug, Default)]
pub struct FlatMemory {
    pub base: u64,
    pub dw: Vec<u32>,
}

impl CommandMemory for FlatMemory {
    fn read_dwords(&self, addr: u64, out: &mut [u32]) -> Result<(), MemFault> {
        if addr < self.base || (addr - self.base) % 4 != 0 {
            return Err(MemFault { addr });
        }
        let i = ((addr - self.base) / 4) as usize;
        let src = i
            .checked_add(out.len())
            .and_then(|end| self.dw.get(i..end))
            .ok_or(MemFault { addr: addr.max(self.base + self.dw.len() as u64 * 4) })?;
        out.copy_from_slice(src);
        Ok(())
    }
}

/// `(value & mask) <function> reference` as WAIT_REG_MEM / branches compare (KytyPS5
/// `TestWaitRegMemValue`): 0 always, 1 <, 2 <=, 3 ==, 4 !=, 5 >=, 6 >, 7 always.
pub fn compare(function: u32, value: u64, mask: u64, reference: u64) -> bool {
    let v = value & mask;
    match function & 7 {
        1 => v < reference,
        2 => v <= reference,
        3 => v == reference,
        4 => v != reference,
        5 => v >= reference,
        6 => v > reference,
        _ => true,
    }
}

/// How a buffer was entered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferKind {
    Start,
    Chain,
    Call,
    Branch,
}

/// Where a packet was found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PacketCtx {
    /// Guest address of the packet header.
    pub address: u64,
    /// Call depth (0 = the started buffer or what it chained to).
    pub depth: usize,
    /// Start address of the buffer holding the packet.
    pub buffer: u64,
}

/// What the visitor wants next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flow {
    Continue,
    Stop,
}

pub trait Visitor {
    /// Every packet in execution order, before the walker acts on it (an unreleased REWIND that
    /// suspends the walk is not visited; it is visited when the walk resumes there).
    fn packet(&mut self, ctx: &PacketCtx, packet: &Decoded<'_>) -> Flow;

    /// A buffer was entered.
    fn buffer(&mut self, _kind: BufferKind, _address: u64, _dwords: u32, _depth: usize) {}

    /// A COND_EXEC was evaluated.
    fn cond_exec(&mut self, _ctx: &PacketCtx, _executed: bool) {}
}

/// Why a walk ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WalkEnd {
    /// Every buffer ran to its end.
    Done,
    /// An unreleased REWIND at this address.
    Suspended { rewind: u64 },
    /// The visitor stopped at the packet at this address.
    Stopped { at: u64 },
    /// Guest memory at `addr` could not be read (for the packet at `at`).
    Fault { at: u64, addr: u64 },
    /// The stream did not decode at `at`.
    Error { at: u64, error: DecodeError },
    /// A COND_EXEC at `at` skips past its buffer's end.
    CondExecOverrun { at: u64 },
    /// A configured limit was hit at `at` (runaway chain, call depth).
    Limit { at: u64 },
}

#[derive(Clone, Copy, Debug)]
pub struct WalkLimits {
    /// Packets visited.
    pub max_packets: u64,
    /// Dwords of visited packets.
    pub max_dwords: u64,
    /// Call (IB) nesting depth.
    pub max_depth: usize,
    /// Buffers entered (chains, calls, branches): bounds chain loops.
    pub max_buffers: u64,
}

impl Default for WalkLimits {
    fn default() -> Self {
        Self { max_packets: 100_000_000, max_dwords: 1 << 32, max_depth: 16, max_buffers: 10_000_000 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WalkSummary {
    pub end: WalkEnd,
    pub packets: u64,
    /// Dwords of the visited packets (skipped COND_EXEC ranges excluded).
    pub dwords: u64,
    pub buffers: u64,
    pub max_depth: usize,
}

#[derive(Clone, Copy, Debug)]
struct Cursor {
    base: u64,
    dwords: u32,
    pos: u32,
}

const WINDOW_DW: usize = 16 * 1024;

/// A reusable walker (keeps its window buffer and stack between walks).
pub struct Walker {
    pub opts: DecodeOptions,
    pub limits: WalkLimits,
    window: Vec<u32>,
    /// Guest address of `window[0]`; the window is valid for `window.len()` dwords.
    window_addr: u64,
    stack: Vec<Cursor>,
}

impl Default for Walker {
    fn default() -> Self {
        Self::new(DecodeOptions::default())
    }
}

impl Walker {
    pub fn new(opts: DecodeOptions) -> Self {
        Self {
            opts,
            limits: WalkLimits::default(),
            window: Vec::with_capacity(WINDOW_DW),
            window_addr: 0,
            stack: Vec::with_capacity(16),
        }
    }

    /// Fills the window with `len` dwords from `addr`.
    fn fill<M: CommandMemory>(&mut self, mem: &M, addr: u64, len: usize) -> Result<(), MemFault> {
        self.window.clear();
        self.window.resize(len, 0);
        let r = mem.read_dwords(addr, &mut self.window);
        if r.is_err() {
            self.window.clear();
        }
        self.window_addr = addr;
        r
    }

    /// Resumes a suspended walk: walks from the packet at `at` (normally the released REWIND)
    /// to `end`, the exclusive end of the buffer that holds it, so callers keep the buffer end
    /// from the suspension instead of re-deriving a dword count. `end <= at` walks nothing
    /// (`Done`); a range longer than `u32::MAX` dwords ends in `Limit` before any packet; a
    /// partial last dword is ignored.
    pub fn resume<M: CommandMemory, V: Visitor>(&mut self, mem: &M, at: u64, end: u64, visitor: &mut V) -> WalkSummary {
        let dwords = end.saturating_sub(at) / 4;
        match u32::try_from(dwords) {
            Ok(n) => self.walk(mem, at, n, visitor),
            Err(_) => WalkSummary { end: WalkEnd::Limit { at }, packets: 0, dwords: 0, buffers: 0, max_depth: 0 },
        }
    }

    /// Walks the buffer at `start` (`dwords` long).
    pub fn walk<M: CommandMemory, V: Visitor>(
        &mut self,
        mem: &M,
        start: u64,
        dwords: u32,
        visitor: &mut V,
    ) -> WalkSummary {
        self.stack.clear();
        self.window.clear();
        let mut s = WalkSummary { end: WalkEnd::Done, packets: 0, dwords: 0, buffers: 1, max_depth: 0 };
        if dwords == 0 {
            return s;
        }
        self.stack.push(Cursor { base: start, dwords, pos: 0 });
        visitor.buffer(BufferKind::Start, start, dwords, 0);
        s.end = loop {
            let Some(&cur) = self.stack.last() else { break WalkEnd::Done };
            if cur.pos >= cur.dwords {
                self.stack.pop();
                continue;
            }
            let depth = self.stack.len() - 1;
            let addr = cur.base + u64::from(cur.pos) * 4;
            let remaining = (cur.dwords - cur.pos) as usize;
            // The packet's dwords in the window (refilled from the packet when needed).
            let mut rel = addr.wrapping_sub(self.window_addr) / 4;
            if addr < self.window_addr || rel as usize >= self.window.len() || (addr - self.window_addr) % 4 != 0 {
                if let Err(f) = self.fill(mem, addr, remaining.min(WINDOW_DW)) {
                    break WalkEnd::Fault { at: addr, addr: f.addr };
                }
                rel = 0;
            }
            let avail = (self.window.len() - rel as usize).min(remaining);
            let decoded = match decode(&self.window[rel as usize..rel as usize + avail], self.opts) {
                Err(DecodeError::Truncated { needed, .. }) if avail < remaining && needed <= remaining => {
                    if let Err(f) = self.fill(mem, addr, remaining.min(needed.max(WINDOW_DW))) {
                        break WalkEnd::Fault { at: addr, addr: f.addr };
                    }
                    let avail = self.window.len().min(remaining);
                    decode(&self.window[..avail], self.opts)
                }
                d => d,
            };
            let d = match decoded {
                Ok(d) => d,
                Err(error) => break WalkEnd::Error { at: addr, error },
            };
            if let Packet::Rewind { released: false, .. } = d.packet {
                break WalkEnd::Suspended { rewind: addr };
            }
            if s.packets >= self.limits.max_packets
                || s.dwords + d.size as u64 > self.limits.max_dwords
            {
                break WalkEnd::Limit { at: addr };
            }
            s.packets += 1;
            s.dwords += d.size as u64;
            let ctx = PacketCtx { address: addr, depth, buffer: cur.base };
            if visitor.packet(&ctx, &d) == Flow::Stop {
                break WalkEnd::Stopped { at: addr };
            }
            let top = self.stack.len() - 1;
            self.stack[top].pos += d.size as u32;
            // Control flow.
            let next = match d.packet {
                Packet::IndirectBuffer { address, dwords, chain, .. } if dwords != 0 => {
                    Some((if chain { BufferKind::Chain } else { BufferKind::Call }, address, dwords))
                }
                Packet::Branch {
                    mode,
                    function,
                    compare_address,
                    mask,
                    reference,
                    then_address,
                    then_dwords,
                    else_address,
                    else_dwords,
                } => {
                    let value = match mem.read_u64(compare_address) {
                        Ok(v) => v,
                        Err(f) => break WalkEnd::Fault { at: addr, addr: f.addr },
                    };
                    if compare(function, value, mask, reference) {
                        (then_dwords != 0).then_some((BufferKind::Branch, then_address, then_dwords))
                    } else if mode == 2 && else_dwords != 0 {
                        Some((BufferKind::Branch, else_address, else_dwords))
                    } else {
                        None
                    }
                }
                Packet::CondExec { address, exec_dwords } => {
                    let v = match mem.read_u32(address) {
                        Ok(v) => v,
                        Err(f) => break WalkEnd::Fault { at: addr, addr: f.addr },
                    };
                    let executed = v != 0;
                    visitor.cond_exec(&ctx, executed);
                    if !executed {
                        let c = &mut self.stack[top];
                        if c.pos + exec_dwords > c.dwords {
                            break WalkEnd::CondExecOverrun { at: addr };
                        }
                        c.pos += exec_dwords;
                    }
                    None
                }
                _ => None,
            };
            if let Some((kind, address, dwords)) = next {
                s.buffers += 1;
                if s.buffers > self.limits.max_buffers {
                    break WalkEnd::Limit { at: addr };
                }
                let c = Cursor { base: address, dwords, pos: 0 };
                if kind == BufferKind::Call {
                    if self.stack.len() >= self.limits.max_depth {
                        break WalkEnd::Limit { at: addr };
                    }
                    self.stack.push(c);
                } else {
                    self.stack[top] = c;
                }
                let depth = self.stack.len() - 1;
                s.max_depth = s.max_depth.max(depth);
                visitor.buffer(kind, address, dwords, depth);
            }
        };
        s
    }
}
