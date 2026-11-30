//! The render-target set of a draw (`psvi_ir::resolved::RenderTargets`) from its register file:
//! enabled colour slots with image identity, rendered window and host view format, and the
//! depth/stencil attachment with its read-only flags. A pure function of the registers.

use crate::derive::reg;
use crate::regs::RegFile;
use psvi_desc::target::{ColorTarget, DepthTarget};
use psvi_ir::plan::input::aspect;
use psvi_ir::resolved::{ColorAttachment, DepthAttachment, ImageKey, ImageWindow, RenderTargets};

const DB_DEPTH_CONTROL: u32 = psvi_pm4::regs::DB_DEPTH_CONTROL;

/// `None` when the draw has no attachment. `z16_s8`: the host's format for Z16 with S8
/// (`HostConfig::z16_stencil_format`); `r4g4b4a4`: the host renders 4_4_4_4 targets
/// (`HostConfig::r4g4b4a4_render_targets`; else they render as 5_5_5_1).
pub fn render_targets(
    f: &RegFile,
    z16_s8: ash::vk::Format,
    r4g4b4a4: bool,
) -> Option<RenderTargets> {
    let mut rt = RenderTargets::default();
    let mut extent = [u32::MAX; 2];
    let mask = f.cx(reg::CB_TARGET_MASK);
    for (slot, color) in rt.color.iter_mut().enumerate() {
        if (mask >> (slot * 4)) & 0xf == 0 {
            continue;
        }
        let Some(t) = ColorTarget::decode(&f.cx, slot) else {
            continue;
        };
        if t.is_disabled() || t.base == 0 {
            continue;
        }
        let fmt = t.format(r4g4b4a4);
        let layers = t.depth.max(1);
        let image = ImageKey {
            address: t.base,
            format: fmt.map_or(0, |(_, g)| u32::from(g.0)),
            width: t.width,
            height: t.height,
            layers,
            mips: (t.max_mip + 1).min(255) as u8,
            samples: 1u8 << t.num_samples_log2.min(4),
            tile_mode: t.tile_mode.0,
        };
        let window = ImageWindow {
            mip_base: t.mip_level.min(255) as u8,
            mip_count: 1,
            layer_base: t.slice_start.min(0xffff) as u16,
            layer_count: (t.slice_max.saturating_sub(t.slice_start) + 1).min(0xffff) as u16,
            aspects: aspect::COLOR,
        };
        extent[0] = extent[0].min(t.width);
        extent[1] = extent[1].min(t.height);
        *color = Some(ColorAttachment {
            slot: slot as u8,
            image,
            window,
            view_format: fmt.map_or(0, |(h, _)| h.format.as_raw()),
            resolve: None,
        });
    }
    let d = DepthTarget::decode(&f.cx);
    if !d.is_disabled() {
        let ctl = f.cx(DB_DEPTH_CONTROL);
        let (stencil_enable, z_enable, z_write) = (ctl & 1 != 0, ctl & 2 != 0, ctl & 4 != 0);
        let has_depth = d.z_format != 0;
        let has_stencil = d.stencil_format != 0;
        let address = if d.z_read != 0 { d.z_read } else { d.z_write };
        let image = ImageKey {
            address,
            format: u32::from(d.z_format) | (u32::from(d.stencil_format) << 8),
            width: d.width,
            height: d.height,
            layers: d.slice_max + 1,
            mips: d.max_mip.saturating_add(1),
            samples: 1u8 << d.num_samples_log2.min(4),
            tile_mode: 0,
        };
        let window = ImageWindow {
            mip_base: d.mip_level,
            mip_count: 1,
            layer_base: d.slice_start.min(0xffff) as u16,
            layer_count: (d.slice_max.saturating_sub(d.slice_start) + 1).min(0xffff) as u16,
            aspects: (if has_depth { aspect::DEPTH } else { 0 })
                | (if has_stencil { aspect::STENCIL } else { 0 }),
        };
        extent[0] = extent[0].min(d.width);
        extent[1] = extent[1].min(d.height);
        rt.depth = Some(DepthAttachment {
            image,
            window,
            stencil_address: if has_stencil { d.stencil_read } else { 0 },
            view_format: d.host_format(z16_s8).as_raw(),
            has_depth,
            has_stencil,
            depth_read_only: d.z_read_only || !(z_enable && z_write),
            stencil_read_only: d.stencil_read_only || !stencil_enable,
        });
    }
    if extent[0] == u32::MAX {
        return None;
    }
    rt.extent = extent;
    Some(rt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_attachments_without_targets() {
        let f = ash::vk::Format::D16_UNORM_S8_UINT;
        assert_eq!(render_targets(&RegFile::default(), f, true), None);
    }

    #[test]
    fn z16_stencil_view_format_is_the_hosts() {
        use ash::vk::Format as F;
        let mut r = RegFile::default();
        // DB_Z_INFO (0x10) Z16, DB_STENCIL_INFO (0x11) S8, a 64x64 target.
        r.cx[0x10] = 1;
        r.cx[0x11] = 1;
        r.cx[0x7] = 63 | (63 << 16);
        for host in [F::D16_UNORM_S8_UINT, F::D24_UNORM_S8_UINT] {
            let d = render_targets(&r, host, true).unwrap().depth.unwrap();
            assert_eq!(d.view_format, host.as_raw());
            assert!(d.has_depth && d.has_stencil);
        }
    }
}
