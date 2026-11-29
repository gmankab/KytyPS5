// GPL-2.0-only.
//! CPU-side semantic test suite for the experimental `psvi-shc` compiler (dev-only, hosts/tools
//! layer). Guest instructions (encodings from `llvm-mc`) are translated by `psvi-shc-translate`,
//! the resulting IR is executed on the CPU by [`interp`], and results are compared with
//! independent per-instruction models ([`model`]) written from the reference translator's
//! definitions (cited by file:line). No GPU, no Vulkan.
//!
//! - [`cases::all`]: the instruction tables; [`harness::run`] runs one case.
//! - [`bugs::EXPECTED`]: cases that fail today, each with its bug-report number; the test
//!   `tests/semantics.rs` fails when a marked case starts passing (un-mark it) or an unmarked
//!   case fails.
//! - bins: `shc-sem-enc` (regenerate encodings), `shc-sem-report` (results table and failure
//!   details), `shc-sem-whole` (whole-program invariants on corpus compute programs).
#![forbid(unsafe_code)]
// Unordered float compares (`!(a < b)`) are the guest semantics being modelled; case builders
// take many table columns.
#![allow(clippy::neg_cmp_op_on_partial_ord, clippy::too_many_arguments)]

pub mod asm;
pub mod bugs;
pub mod cases;
pub mod harness;
pub mod interp;
pub mod mesh; // mesh/primitive stage cases (SHCMESH)
pub mod model;
