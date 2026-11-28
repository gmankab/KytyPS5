//! Parameters of one present step.

use serde::{Deserialize, Serialize};

use crate::fit::{Filter, ScaleMode};

/// What the scale/convert step needs to know about a frame and the window.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PresentParams {
    pub mode: ScaleMode,
    pub filter: Filter,
    /// The window image is HDR10 (PQ, BT.2020); the reference switches to it while the main
    /// frame is PQ and the surface offers it.
    pub hdr_target: bool,
    /// `crate::format::source_flags` of the display buffer.
    pub source_flags: u32,
    /// `VIDEO_OUT_BUFFER_ATTRIBUTE_OPTION_ALPHA_PREMULTIPLIED`.
    pub premultiplied_alpha: bool,
    /// Main bus: alpha is ignored (forced to 1).
    pub opaque: bool,
}

impl Default for PresentParams {
    fn default() -> Self {
        Self {
            mode: ScaleMode::Fit,
            filter: Filter::Linear,
            hdr_target: false,
            source_flags: 0,
            premultiplied_alpha: false,
            opaque: true,
        }
    }
}
