//! The RESOLVE stage of ARCHITECTURE §4.1 for milestone M3, driven by the oracle's op list: for
//! each executed draw/dispatch and stage, the program (store plan or recipe translation), the walk
//! over guest memory as of that op ([`resolve::resolve_stage`]), and the resolved binding snapshot,
//! specialization and module id; [`verify`] compares them with the oracle; [`census`] classifies
//! the guest memory one frame reads.

#![forbid(unsafe_code)]

pub mod aliasdep;
pub mod census;
pub mod chain;
pub mod derive;
pub mod dirty;
pub mod emitted;
pub mod factscache;
pub mod draw_state;
pub mod fill;
pub mod firstsight;
pub mod heap;
pub mod live;
pub mod merge;
pub mod oracle;
pub mod output;
pub mod overlay;
pub mod post;
pub mod prewarm;
pub mod programs;
pub mod regs;
pub mod resolve;
pub mod run;
pub mod rwalk;
pub mod stage;
pub mod storewrite;
pub mod targets;
pub mod variant;
pub mod verify;
pub mod walkcache;
pub mod why;
pub mod work;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}: {1}")]
    Io(String, std::io::Error),
    #[error("oracle: {0}")]
    Oracle(String),
    #[error("input: {0}")]
    Input(String),
    #[error(transparent)]
    Shader(#[from] psvi_shader::Error),
    #[error(transparent)]
    GuestMap(#[from] psvi_guestmap::Error),
    #[error("capture: {0}")]
    Capture(String),
}

pub type Result<T> = std::result::Result<T, Error>;
