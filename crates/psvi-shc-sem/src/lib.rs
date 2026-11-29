// GPL-2.0-only.
//! CPU-side semantic test suite for the experimental `psvi-shc` compiler (dev-only, hosts/tools
//! layer). Guest instructions (encodings from `llvm-mc`) are translated by `psvi-shc-translate`,
//! the resulting IR is executed on the CPU by [`interp`], and results are compared with
//! independent per-instruction models ([`model`]) written from the reference translator's
//! definitions (cited by file:line). No GPU, no Vulkan.
#![forbid(unsafe_code)]

pub mod interp;
pub mod model;
