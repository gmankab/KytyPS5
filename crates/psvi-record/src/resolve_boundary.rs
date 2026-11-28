//! The boundary to the resolve stage, in one place so it can follow the psvi-ir contract.
//!
//! Assumed of resolve's output (psvi-resolve `output.rs`, committed state): per draw/dispatch
//! the stages with module id, binding snapshot (V#/T#/S# raw words with guest ranges, flattened
//! SRT words, user data, push-data window, image-heap uses), access set and uploads. What the
//! record input ([`crate::input::RecordInput`]) needs on top, and nobody produces yet:
//! - op identity carried through the plan (plan op k -> resolved op), REVIEW-1 B1/S4;
//! - label address/value per sync op (taken here as `RecOp::Label`), S5;
//! - graphics pipeline key inputs and the Vulkan-shaped dynamic state from the register
//!   snapshot (renderDraw.cpp:320-435), S6;
//! - descriptors as resource ids: V# ranges -> guest buffer cache entries, T# -> image views,
//!   S# -> samplers, flattened SRT / shader data uploads -> ranges in the per-frame upload
//!   buffer (psvi-cache's class-A mirror), page table and fault buffer bindings.
//!
//! Until the contract lands this module holds no adapter: the first-pixels harness reports
//! these as its blockers instead of faking inputs.
