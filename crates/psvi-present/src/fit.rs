//! Where the guest frame lands in the window image.

use serde::{Deserialize, Serialize};

/// A destination rectangle in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl Rect {
    pub fn full(width: u32, height: u32) -> Self {
        Self {
            x: 0,
            y: 0,
            width,
            height,
        }
    }
}

/// How the frame is fitted into the window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScaleMode {
    /// Keep the aspect ratio, centre, black bars (the reference default: `FitAspect`).
    #[default]
    Fit,
    /// Fill the whole window (the reference with `Config::StretchEnabled()`).
    Stretch,
}

/// Sampling filter of the scale step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Filter {
    /// Bilinear (the reference: `vkCmdBlitImage(..., VK_FILTER_LINEAR)` and a linear sampler in
    /// the conversion draw).
    #[default]
    Linear,
    /// Nearest texel (not in the reference; for pixel inspection).
    Nearest,
}

/// `FitAspect` of the reference presenter (swapchain.cpp, `FitAspect`): integer arithmetic,
/// the longer side fills the target, the other is `src_other * target / src` rounded down
/// (at least 1), centred with the offset rounded down.
pub fn fit_aspect(src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Rect {
    let sw = u64::from(src_w.max(1));
    let sh = u64::from(src_h.max(1));
    let mut w = dst_w;
    let mut h = dst_h;
    if sw * u64::from(h) > sh * u64::from(w) {
        h = ((sh * u64::from(w) / sw) as u32).max(1);
    } else {
        w = ((sw * u64::from(h) / sh) as u32).max(1);
    }
    Rect {
        x: (dst_w.wrapping_sub(w) / 2) as i32,
        y: (dst_h.wrapping_sub(h) / 2) as i32,
        width: w,
        height: h,
    }
}

/// The destination rectangle for a mode.
pub fn target_rect(mode: ScaleMode, src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Rect {
    match mode {
        ScaleMode::Fit => fit_aspect(src_w, src_h, dst_w, dst_h),
        ScaleMode::Stretch => Rect::full(dst_w, dst_h),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit() {
        assert_eq!(fit_aspect(3840, 2160, 1920, 1080), Rect::full(1920, 1080));
        assert_eq!(
            fit_aspect(3840, 2160, 1920, 1200),
            Rect {
                x: 0,
                y: 60,
                width: 1920,
                height: 1080
            }
        );
        assert_eq!(
            fit_aspect(3840, 2160, 1000, 1000),
            Rect {
                x: 0,
                y: 219,
                width: 1000,
                height: 562
            }
        );
        assert_eq!(
            fit_aspect(1920, 1080, 2560, 1080),
            Rect {
                x: 320,
                y: 0,
                width: 1920,
                height: 1080
            }
        );
        // 9 * 1 / 16 rounds to 0; the reference keeps at least one row.
        assert_eq!(fit_aspect(16, 9, 1, 1000).height, 1);
        assert_eq!(
            target_rect(ScaleMode::Stretch, 16, 9, 7, 7),
            Rect::full(7, 7)
        );
    }
}
