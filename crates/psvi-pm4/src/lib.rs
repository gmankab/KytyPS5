//! PM4 command streams as KytyPS5 executes them: a zero-copy packet [`decode`]r for the type-3
//! packets the captured title's AGC helpers write (including AGC's driver encodings), a [`walk`]er that
//! follows INDIRECT_BUFFER chains, branches, COND_EXEC and REWIND through any
//! [`CommandMemory`], and a [`RegisterShadow`] of the context / SH / user-config register files.
//!
//! Opcode numbers, packet layouts, register numbers and AGC encodings follow KytyPS5
//! (GPL-2.0, `src/graphics/guest_gpu`, `src/libs/agc.cpp`); see NOTICE.

pub mod decode;
pub mod encode;
pub mod opcodes;
pub mod regs;
pub mod shadow;
pub mod walk;

pub use decode::{AgcMarker, DecodeError, DecodeOptions, Decoded, DispatchArgs, Packet, decode, packets};
pub use regs::{RegSpace, Stage};
pub use shadow::{ApplyStats, RegChange, RegisterShadow};
pub use walk::{
    BufferKind, CommandMemory, FlatMemory, Flow, MemFault, PacketCtx, Visitor, WalkEnd, WalkLimits,
    WalkSummary, Walker,
};
