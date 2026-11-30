//! The renderer as the pipeline's render slot ([`crate::chain::RenderSlot`]): the chain hands
//! every resolved segment over; ops are lowered as they arrive and the open unit is flushed
//! (planned, recorded, submitted) at flush points, so labels complete only after the GPU work
//! that precedes them.
//!
//! Planning unit (a deliberate choice, see the README): released batches accumulate until a
//! flush point: a flip, a wait the GPU must honour (WAIT_REG_MEM / flip wait), an urgent label,
//! a frame end, or `max_unit_ops` prepared ops. Planning per released batch (~45 ops) costs
//! 38-60% more passes and ~18% more barrier commands than planning a frame at once; the
//! accumulation bounds that cost while a label the title waits on is never held back longer
//! than the next flush point.

use psvi_ir::resolved::{ResolvedKind, ResolvedSegment};
use psvi_ir::{Op, SegmentOutput};
use psvi_record::bind::GuestRead;
use psvi_record::pipelines::PipelineSource;

use super::{ModuleSource, OpIn, PipelineRequests, RegFacts, Renderer, Seeds};
use crate::Error;
use crate::chain::RenderSlot;
use crate::stage::StageCx;

/// Registers the renderer needs besides the contract (until the contract carries them).
pub trait RegSource {
    fn regs(&self, scan: &SegmentOutput, op: &Op) -> RegFacts;
}

/// No registers (all zero): DB clear draws / HTile clears are not recognised.
pub struct NoRegs;
impl RegSource for NoRegs {
    fn regs(&self, _: &SegmentOutput, _: &Op) -> RegFacts {
        RegFacts::default()
    }
}

/// The host side the slot needs.
pub struct SlotHost<'a> {
    pub mem: &'a dyn GuestRead,
    pub modules: &'a dyn ModuleSource,
    pub requests: &'a dyn PipelineRequests,
    pub pipelines: &'a dyn PipelineSource,
    pub seeds: &'a dyn Seeds,
    pub regs: &'a dyn RegSource,
}

/// The render slot.
pub struct ChainRender<'c, 'a> {
    pub renderer: Renderer<'c>,
    host: SlotHost<'a>,
    pub max_unit_ops: usize,
    frame: Option<u32>,
    /// A flush point was seen since the last flush.
    flush_point: bool,
    /// Value of a flush made inside `render` (frame change) not yet reported.
    pending_value: Option<u64>,
    unit_seq: u64,
    /// Last completion value handed out (non-decreasing).
    last: u64,
}

impl<'c, 'a> ChainRender<'c, 'a> {
    pub fn new(renderer: Renderer<'c>, host: SlotHost<'a>) -> Self {
        Self {
            renderer,
            host,
            max_unit_ops: 4096,
            frame: None,
            flush_point: false,
            pending_value: None,
            unit_seq: 0,
            last: 0,
        }
    }

    fn flush(&mut self) -> Result<Option<u64>, Error> {
        if self.renderer.pending() == 0 {
            return Ok(None);
        }
        self.unit_seq += 1;
        let label = format!(
            "unit {} (frame {}, {} ops)",
            self.unit_seq,
            self.frame.unwrap_or(0),
            self.renderer.pending()
        );
        let r = self
            .renderer
            .flush_mem(
                self.host.seeds,
                self.host.pipelines,
                &label,
                Some(self.host.mem),
            )
            .map_err(|e| Error::Stage {
                stage: "render",
                msg: e.to_string(),
            })?;
        self.flush_point = false;
        Ok(r.and_then(|r| r.last_value()))
    }
}

impl RenderSlot for ChainRender<'_, '_> {
    fn render(
        &mut self,
        _cx: &StageCx<'_>,
        scan: &SegmentOutput,
        seg: &ResolvedSegment,
    ) -> Result<(), Error> {
        let mut reserved = false;
        for op in &seg.ops {
            if self.frame != Some(op.id.frame) {
                if let Some(v) = self.flush()? {
                    self.pending_value = Some(v);
                }
                self.renderer.begin_frame(op.id.frame);
                self.frame = Some(op.id.frame);
            }
            match op.kind {
                ResolvedKind::Draw(_) | ResolvedKind::Dispatch(_) => {
                    let Some(sop) = scan.ops.get(op.id.op as usize) else {
                        continue;
                    };
                    // The segment's buffer ranges mapped into the arena's extents first (one
                    // GPU place per guest byte); a merge of extents flushes the open unit.
                    if !reserved {
                        reserved = true;
                        let mut ranges = Vec::new();
                        // Ops refused before they bind anything get no arena place.
                        let low = &self.renderer.lower;
                        for w in seg
                            .ops
                            .iter()
                            .filter(|o| !low.refused_up_front(o))
                            .filter_map(|o| o.kind.shader_work())
                        {
                            super::Lowering::bound_ranges(seg, w, &mut ranges);
                        }
                        if self.renderer.lower.reserve_would_retire(&ranges)
                            && let Some(v) = self.flush()?
                        {
                            self.pending_value = Some(v);
                        }
                        self.renderer
                            .lower
                            .reserve_ranges(&mut ranges, self.host.mem);
                    }
                    let inp = OpIn {
                        tag: (u64::from(op.id.segment) << 32) | u64::from(op.id.op),
                        seg,
                        op,
                        scan: sop,
                        regs: self.host.regs.regs(scan, sop),
                        fill: None,
                    };
                    // A refusal is counted by the renderer (safe lane); the op is not rendered.
                    let _ = self.renderer.push(
                        &inp,
                        self.host.mem,
                        self.host.modules,
                        self.host.requests,
                        self.host.seeds,
                    );
                }
                ResolvedKind::Flip(_)
                | ResolvedKind::Wait(_)
                | ResolvedKind::WaitFlipDone { .. } => {
                    self.flush_point = true;
                }
                ResolvedKind::Label(l) | ResolvedKind::Drain(l) if l.urgent => {
                    self.flush_point = true;
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn end_batch(&mut self, force: bool) -> Result<Option<u64>, Error> {
        let mut v = self.pending_value.take();
        if force || self.flush_point || self.renderer.pending() >= self.max_unit_ops {
            if let Some(x) = self.flush()? {
                v = Some(v.map_or(x, |y| y.max(x)));
            }
        }
        if self.renderer.pending() == 0 {
            if let Some(x) = v {
                self.last = self.last.max(x);
            }
            return Ok(Some(self.last));
        }
        self.pending_value = v;
        Ok(None)
    }
}
