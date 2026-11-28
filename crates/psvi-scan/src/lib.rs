//! The SCAN stage (ARCHITECTURE §4.1): one serial pass over released command ranges in publish
//! order. See [`scan::Scanner`]. [`capture`] reconstructs intake events from a KytyPS5 capture
//! and drives the scan over it; [`verify`] compares per-op register hashes with an oracle file.

#![forbid(unsafe_code)]

pub mod capture;
pub mod counters;
pub mod kinds;
pub mod mem;
pub mod regfile;
pub mod scan;
pub mod tables;
pub mod verify;

pub use counters::{C, Counters};
pub use scan::{Budgets, ScanConfig, ScanError, Scanner};
