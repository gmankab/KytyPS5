//! The diagnostic frame: a small RGBA canvas drawn on the CPU, blitted (nearest) to the window.
//!
//! Layout (canvas 256 x 144; every element scales with the window):
//! - top band (rows 6-37): a white vertical bar sweeping left to right, 4 canvas pixels per
//!   title flip (one sweep every 64 flips), over a grey track; it moves at the title's flip rate;
//! - row 42-49: the flip counter in binary, 24 squares, least significant bit on the right
//!   (white = 1); the rightmost square blinks every flip;
//! - five horizontal bars, labelled by colour, length proportional to the value (full width =
//!   the scale given): green fps (0-120), blue releases per frame (0-400), orange draws +
//!   dispatches per frame (0-10,000), yellow label writes per frame (0-1,500), red
//!   command-chunk pool stalls per frame (guest usleep(1000), 0-30), magenta release-to-label
//!   lag p50 (0-20 ms); a thin white tick marks 1/4, 1/2 and 3/4 of each scale;
//! - bottom-right square: the display buffer index of the flip (cyan 0, magenta 1, yellow 2,
//!   grey other).

use serde::{Deserialize, Serialize};

pub const CANVAS_W: u32 = 256;
pub const CANVAS_H: u32 = 144;

/// What one diagnostic frame shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DiagFrame {
    pub flip: u64,
    pub buffer_index: i32,
    pub fps: f32,
    pub releases_per_frame: f32,
    pub ops_per_frame: f32,
    pub labels_per_frame: f32,
    pub pool_stalls_per_frame: f32,
    pub lag_ms: f32,
}

type Rgba = [u8; 4];

fn rect(px: &mut [u8], x0: u32, y0: u32, w: u32, h: u32, c: Rgba) {
    for y in y0..(y0 + h).min(CANVAS_H) {
        for x in x0..(x0 + w).min(CANVAS_W) {
            let i = ((y * CANVAS_W + x) * 4) as usize;
            if let Some(p) = px.get_mut(i..i + 4) {
                p.copy_from_slice(&c);
            }
        }
    }
}

/// Draws `f` into `px` (CANVAS_W x CANVAS_H RGBA8, row-major).
pub fn draw(f: &DiagFrame, px: &mut [u8]) {
    rect(px, 0, 0, CANVAS_W, CANVAS_H, [18, 18, 22, 255]);
    // Sweeping bar.
    rect(px, 0, 6, CANVAS_W, 32, [50, 50, 56, 255]);
    let x = ((f.flip * 4) % u64::from(CANVAS_W)) as u32;
    rect(px, x, 6, 4, 32, [255, 255, 255, 255]);
    // Binary flip counter.
    for bit in 0..24u32 {
        let on = (f.flip >> bit) & 1 == 1;
        let x = CANVAS_W - 10 - bit * 10;
        rect(px, x, 42, 8, 8, if on { [235, 235, 235, 255] } else { [60, 60, 66, 255] });
    }
    // Value bars.
    let bars: [(f32, f32, Rgba); 6] = [
        (f.fps, 120.0, [60, 220, 90, 255]),
        (f.releases_per_frame, 400.0, [70, 130, 255, 255]),
        (f.ops_per_frame, 10_000.0, [255, 150, 40, 255]),
        (f.labels_per_frame, 1_500.0, [240, 220, 50, 255]),
        (f.pool_stalls_per_frame, 30.0, [235, 50, 50, 255]),
        (f.lag_ms, 20.0, [220, 70, 220, 255]),
    ];
    let width = CANVAS_W - 40;
    for (k, (v, scale, c)) in bars.iter().enumerate() {
        let y = 58 + k as u32 * 13;
        rect(px, 8, y, width, 9, [36, 36, 42, 255]);
        let frac = if v.is_finite() { (v / scale).clamp(0.0, 1.0) } else { 0.0 };
        rect(px, 8, y, (frac * width as f32) as u32, 9, *c);
        for q in 1..4 {
            rect(px, 8 + width * q / 4, y, 1, 9, [200, 200, 200, 255]);
        }
    }
    let bc = match f.buffer_index {
        0 => [40, 220, 230, 255],
        1 => [230, 60, 230, 255],
        2 => [240, 230, 40, 255],
        _ => [128, 128, 128, 255],
    };
    rect(px, CANVAS_W - 26, CANVAS_H - 26, 18, 18, bc);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bar_moves_with_the_flip_and_values_fill_bars() {
        let mut a = vec![0u8; (CANVAS_W * CANVAS_H * 4) as usize];
        let mut b = a.clone();
        let f = DiagFrame {
            flip: 1,
            fps: 60.0,
            ..Default::default()
        };
        draw(&f, &mut a);
        draw(&DiagFrame { flip: 2, ..f }, &mut b);
        assert_ne!(a, b, "frames differ per flip");
        let px = |p: &[u8], x: u32, y: u32| {
            let i = ((y * CANVAS_W + x) * 4) as usize;
            [p[i], p[i + 1], p[i + 2]]
        };
        assert_eq!(px(&a, 4, 10), [255, 255, 255], "bar at x = 4 for flip 1");
        assert_eq!(px(&b, 8, 10), [255, 255, 255]);
        // fps 60 of 120: the green bar fills half.
        assert_eq!(px(&a, 8 + 50, 60), [60, 220, 90]);
        assert_eq!(px(&a, 8 + 150, 60), [36, 36, 42]);
    }
}
