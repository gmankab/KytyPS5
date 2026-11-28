//! Samplers as a plain builder, checked against the enabled features, with an explicit
//! fallback step for callers that map guest state (anisotropy, mirror-once, min/max filters,
//! LOD bias).

use std::sync::Arc;

use ash::vk;

use crate::caps::{Features, Limits};
use crate::context::{DeviceContext, DeviceShared};
use crate::error::{VkError, VkResultExt};
use crate::lifetime::Garbage;

/// How to create a [`Sampler`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplerDesc {
    pub mag_filter: vk::Filter,
    pub min_filter: vk::Filter,
    pub mipmap_mode: vk::SamplerMipmapMode,
    pub address_u: vk::SamplerAddressMode,
    pub address_v: vk::SamplerAddressMode,
    pub address_w: vk::SamplerAddressMode,
    pub mip_lod_bias: f32,
    /// `None` = anisotropic filtering off.
    pub max_anisotropy: Option<f32>,
    pub compare: Option<vk::CompareOp>,
    pub min_lod: f32,
    pub max_lod: f32,
    pub border_color: vk::BorderColor,
    pub unnormalized_coordinates: bool,
    /// `None` = weighted average (the default reduction).
    pub reduction: Option<vk::SamplerReductionMode>,
}

impl Default for SamplerDesc {
    fn default() -> Self {
        Self {
            mag_filter: vk::Filter::LINEAR,
            min_filter: vk::Filter::LINEAR,
            mipmap_mode: vk::SamplerMipmapMode::LINEAR,
            address_u: vk::SamplerAddressMode::REPEAT,
            address_v: vk::SamplerAddressMode::REPEAT,
            address_w: vk::SamplerAddressMode::REPEAT,
            mip_lod_bias: 0.0,
            max_anisotropy: None,
            compare: None,
            min_lod: 0.0,
            max_lod: vk::LOD_CLAMP_NONE,
            border_color: vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
            unnormalized_coordinates: false,
            reduction: None,
        }
    }
}

/// What [`SamplerDesc::adapt`] changed.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SamplerFallbacks {
    pub anisotropy_disabled: bool,
    pub anisotropy_clamped: bool,
    pub mirror_clamp_replaced: bool,
    pub reduction_dropped: bool,
    pub lod_bias_clamped: bool,
}

impl SamplerFallbacks {
    #[must_use]
    pub fn any(&self) -> bool {
        self.anisotropy_disabled
            || self.anisotropy_clamped
            || self.mirror_clamp_replaced
            || self.reduction_dropped
            || self.lod_bias_clamped
    }
}

impl SamplerDesc {
    /// Nearest filtering, clamp to edge.
    #[must_use]
    pub fn nearest() -> Self {
        Self {
            mag_filter: vk::Filter::NEAREST,
            min_filter: vk::Filter::NEAREST,
            mipmap_mode: vk::SamplerMipmapMode::NEAREST,
            ..Self::default()
        }
        .address(vk::SamplerAddressMode::CLAMP_TO_EDGE)
    }
    /// Linear filtering, clamp to edge.
    #[must_use]
    pub fn linear() -> Self {
        Self::default().address(vk::SamplerAddressMode::CLAMP_TO_EDGE)
    }
    /// Same address mode on all axes.
    #[must_use]
    pub fn address(mut self, m: vk::SamplerAddressMode) -> Self {
        self.address_u = m;
        self.address_v = m;
        self.address_w = m;
        self
    }
    #[must_use]
    pub fn anisotropy(mut self, max: f32) -> Self {
        self.max_anisotropy = (max > 1.0).then_some(max);
        self
    }
    #[must_use]
    pub fn reduction(mut self, r: vk::SamplerReductionMode) -> Self {
        self.reduction = Some(r);
        self
    }
    #[must_use]
    pub fn lod_bias(mut self, b: f32) -> Self {
        self.mip_lod_bias = b;
        self
    }

    /// Returns a description the device accepts, and what had to change: anisotropy is turned
    /// off without the feature and clamped to the limit, mirror-clamp-to-edge becomes mirrored
    /// repeat, min/max reduction becomes the weighted average, the LOD bias is clamped.
    #[must_use]
    pub fn adapt(&self, f: &Features, l: &Limits) -> (SamplerDesc, SamplerFallbacks) {
        let mut d = *self;
        let mut fb = SamplerFallbacks::default();
        if let Some(a) = d.max_anisotropy {
            if !f.sampler_anisotropy {
                d.max_anisotropy = None;
                fb.anisotropy_disabled = true;
            } else if a > l.max_sampler_anisotropy {
                d.max_anisotropy = Some(l.max_sampler_anisotropy);
                fb.anisotropy_clamped = true;
            }
        }
        if !f.sampler_mirror_clamp_to_edge {
            for m in [&mut d.address_u, &mut d.address_v, &mut d.address_w] {
                if *m == vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE {
                    *m = vk::SamplerAddressMode::MIRRORED_REPEAT;
                    fb.mirror_clamp_replaced = true;
                }
            }
        }
        if d.reduction
            .is_some_and(|r| r != vk::SamplerReductionMode::WEIGHTED_AVERAGE)
            && !f.sampler_filter_minmax
        {
            d.reduction = None;
            fb.reduction_dropped = true;
        }
        let max = l.max_sampler_lod_bias;
        if d.mip_lod_bias.abs() > max {
            d.mip_lod_bias = d.mip_lod_bias.clamp(-max, max);
            fb.lod_bias_clamped = true;
        }
        (d, fb)
    }

    fn check(&self, f: &Features, l: &Limits) -> Result<(), VkError> {
        let (_, fb) = self.adapt(f, l);
        if fb.any() {
            return Err(VkError::Unsupported(format!(
                "sampler needs fallbacks {fb:?} (use SamplerDesc::adapt)"
            )));
        }
        if self.min_lod > self.max_lod || self.min_lod.is_nan() || self.max_lod.is_nan() {
            return Err(VkError::Misuse("sampler min_lod > max_lod"));
        }
        Ok(())
    }
}

/// A sampler. Destruction is deferred until the GPU can no longer use it.
pub struct Sampler {
    shared: Arc<DeviceShared>,
    raw: vk::Sampler,
    desc: SamplerDesc,
}

impl Sampler {
    /// Creates the sampler; descriptions needing fallbacks are refused (adapt them first).
    pub fn new(ctx: &impl DeviceContext, name: &str, d: &SamplerDesc) -> Result<Self, VkError> {
        let shared = ctx.shared();
        d.check(&shared.caps.enabled, &shared.caps.limits)?;
        let mut red = vk::SamplerReductionModeCreateInfo::default().reduction_mode(
            d.reduction
                .unwrap_or(vk::SamplerReductionMode::WEIGHTED_AVERAGE),
        );
        let mut ci = vk::SamplerCreateInfo::default()
            .mag_filter(d.mag_filter)
            .min_filter(d.min_filter)
            .mipmap_mode(d.mipmap_mode)
            .address_mode_u(d.address_u)
            .address_mode_v(d.address_v)
            .address_mode_w(d.address_w)
            .mip_lod_bias(d.mip_lod_bias)
            .anisotropy_enable(d.max_anisotropy.is_some())
            .max_anisotropy(d.max_anisotropy.unwrap_or(1.0))
            .compare_enable(d.compare.is_some())
            .compare_op(d.compare.unwrap_or(vk::CompareOp::NEVER))
            .min_lod(d.min_lod)
            .max_lod(d.max_lod)
            .border_color(d.border_color)
            .unnormalized_coordinates(d.unnormalized_coordinates);
        if d.reduction.is_some() {
            ci = ci.push_next(&mut red);
        }
        // SAFETY: valid device; the description was checked against the enabled features.
        let raw = unsafe { shared.device.create_sampler(&ci, None) }.ctx("vkCreateSampler")?;
        shared.name(raw, name);
        Ok(Self {
            shared: Arc::clone(shared),
            raw,
            desc: *d,
        })
    }

    #[inline]
    #[must_use]
    pub fn raw(&self) -> vk::Sampler {
        self.raw
    }
    #[must_use]
    pub fn desc(&self) -> &SamplerDesc {
        &self.desc
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        self.shared.retire(Garbage::Sampler(self.raw));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapt_falls_back() {
        let d = SamplerDesc::default()
            .anisotropy(16.0)
            .address(vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE)
            .reduction(vk::SamplerReductionMode::MIN)
            .lod_bias(20.0);
        let lim = Limits {
            max_sampler_anisotropy: 8.0,
            max_sampler_lod_bias: 15.0,
            ..Limits::default()
        };
        let (a, fb) = d.adapt(&Features::default(), &lim);
        assert!(fb.anisotropy_disabled && fb.mirror_clamp_replaced && fb.reduction_dropped);
        assert!(fb.lod_bias_clamped);
        assert_eq!(a.max_anisotropy, None);
        assert_eq!(a.address_u, vk::SamplerAddressMode::MIRRORED_REPEAT);
        assert_eq!(a.mip_lod_bias, 15.0);
        let all = Features {
            sampler_anisotropy: true,
            sampler_mirror_clamp_to_edge: true,
            sampler_filter_minmax: true,
            ..Features::default()
        };
        let (b, fb) = d.adapt(&all, &lim);
        assert!(fb.anisotropy_clamped && !fb.anisotropy_disabled && !fb.reduction_dropped);
        assert_eq!(b.max_anisotropy, Some(8.0));
        assert!(b.check(&all, &lim).is_ok());
        assert!(d.check(&all, &lim).is_err());
    }
}
