//! The host interfaces implemented by a PSVI trace (the replay server's host).

use crate::{GuestMemory, IntakeEvent, IntakeSource, MemError, MemoryTimeline};
use psvi_trace::{Event, Trace, TraceMemory};
use std::borrow::Cow;

fn not_recorded(e: psvi_trace::NotRecorded) -> MemError {
    MemError::NotRecorded { addr: e.addr }
}

impl GuestMemory for TraceMemory<'_> {
    fn read(&self, addr: u64, out: &mut [u8]) -> Result<(), MemError> {
        TraceMemory::read(self, addr, out).map_err(not_recorded)
    }
    fn view(&self, addr: u64, len: usize) -> Result<Cow<'_, [u8]>, MemError> {
        TraceMemory::view(self, addr, len).map_err(not_recorded)
    }
}

impl MemoryTimeline for Trace {
    fn read_at(&self, seq: u64, addr: u64, out: &mut [u8]) -> Result<(), MemError> {
        self.memory_at(seq).read(addr, out).map_err(not_recorded)
    }
    fn view_at(&self, seq: u64, addr: u64, len: usize) -> Result<Cow<'_, [u8]>, MemError> {
        self.memory_at(seq).view(addr, len).map_err(not_recorded)
    }
}

/// The intake event of a trace event.
pub fn intake_event(e: &Event<'_>) -> IntakeEvent {
    IntakeEvent {
        seq: e.seq,
        kind: e.kind,
        queue: e.queue,
        flags: e.flags,
        frame: e.frame,
        origin: e.source,
        addr: e.addr,
        dwords: e.dwords,
        aux: e.aux,
    }
}

/// Intake events of a trace, events `[next, end)`.
pub struct TraceIntake<'t> {
    pub trace: &'t Trace,
    pub next: u64,
    pub end: u64,
}

impl<'t> TraceIntake<'t> {
    /// Events of frames `[a, b)`; `None` if the range is not in the trace.
    pub fn frames(trace: &'t Trace, a: usize, b: usize) -> Option<Self> {
        let f = trace.frames();
        if a >= b || b > f.len() {
            return None;
        }
        Some(Self {
            trace,
            next: f[a].first_seq,
            end: f[b - 1].end_seq,
        })
    }
}

impl IntakeSource for TraceIntake<'_> {
    fn next_event(&mut self) -> Option<IntakeEvent> {
        if self.next >= self.end {
            return None;
        }
        let e = self.trace.event(self.next)?;
        self.next += 1;
        Some(intake_event(&e))
    }
}

#[cfg(test)]
mod tests {
    use crate::EventKind;
    use psvi_trace::format::kind;

    #[test]
    fn kind_numbers_match_trace_format() {
        for (k, raw) in [
            (EventKind::Submit, kind::SUBMIT),
            (EventKind::ComputeSubmit, kind::COMPUTE_SUBMIT),
            (EventKind::Release, kind::RELEASE),
            (EventKind::Flip, kind::FLIP),
            (EventKind::SuspendPoint, kind::SUSPEND_POINT),
            (EventKind::ShaderRegistration, kind::SHADER),
            (EventKind::VideoOut, kind::VIDEO_OUT),
            (EventKind::Start, kind::START),
            (EventKind::End, kind::END),
        ] {
            assert_eq!(k.raw(), raw);
        }
    }
}
