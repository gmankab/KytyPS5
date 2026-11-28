//! The renderer's 548-byte `GraphicsPipelineKey` (`pipelineCache.h`, `#pragma pack(1)`), as a
//! plain data model with an exact byte encoding.
//!
//! The renderer compares and hashes keys as bytes (`memcmp`, XXH3 of all 548 bytes), and the
//! oracle records `XXH3(key bytes)` per draw. [`GraphicsPipelineKey::to_bytes`] reproduces the
//! byte image field by field (little endian, packed, bools as 0/1, Vulkan enums as their i32
//! values), so `xxh3_64(key.to_bytes())` equals the oracle's `pipeline_key_hash`.
//! [`GraphicsPipelineKey::from_bytes`] is its exact inverse and rejects images the renderer
//! could not have produced (non-0/1 bools), so stored keys round-trip byte for byte.
//!
//! Byte map (offsets in the 548-byte image):
//! - 0: `stage_ids[4]` u64 (VS/LS/mesh, HS, TES, PS; 0 = absent)
//! - 32: rendering: `color_formats[8]` i32, `depth_format` i32, `stencil_format` i32,
//!   `color_count` u32
//! - 76: vertex input: `bindings[32]` {u32 stride, u8 instance}, `attributes[32]` {u32 offset,
//!   u8 binding, u8 guest format}, u8 `binding_count`, u8 `attribute_count`
//! - 430: static parameters (118 bytes, see [`StaticParams`]).
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

/// Size of the key image.
pub const KEY_SIZE: usize = 548;
/// `RENDER_COLOR_ATTACHMENTS_MAX`.
pub const COLOR_ATTACHMENTS: usize = 8;
/// `ShaderVertexInputInfo::RES_MAX`.
pub const VERTEX_RES_MAX: usize = 32;

const OFF_RENDERING: usize = 32;
const OFF_VERTEX: usize = 76;
const OFF_STATIC: usize = 430;
const STATIC_SIZE: usize = 118;

/// `PipelineRenderingState`. Formats are `VkFormat` values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RenderingState {
    pub color_formats: [i32; COLOR_ATTACHMENTS],
    pub depth_format: i32,
    pub stencil_format: i32,
    pub color_count: u32,
}

/// `PipelineVertexInputState::Binding`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VertexBinding {
    pub stride: u32,
    pub instance: bool,
}

/// `PipelineVertexInputState::Attribute`. `format` is the guest buffer format number.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VertexAttribute {
    pub offset: u32,
    pub binding: u8,
    pub format: u8,
}

/// `PipelineVertexInputState`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VertexInputState {
    pub bindings: [VertexBinding; VERTEX_RES_MAX],
    pub attributes: [VertexAttribute; VERTEX_RES_MAX],
    pub binding_count: u8,
    pub attribute_count: u8,
}

/// `PipelineStaticParameters` (118 packed bytes). Topology and polygon mode are
/// `VkPrimitiveTopology` / `VkPolygonMode` values; blend factors and ops are guest
/// (`Prospero::BlendFactor` / `BlendOp`) numbers; `color_mask` holds RGBA write bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StaticParams {
    pub negative_one_to_one: bool,
    pub depth_clip_enable: bool,
    pub topology: i32,
    /// 0 without tessellation, 3 for a rectangle list, else the input control points.
    pub patch_control_points: u32,
    pub primitive_restart_enable: bool,
    pub samples: u32,
    pub sample_shading_enable: bool,
    pub alpha_to_coverage_enable: bool,
    pub color_mask: [u32; COLOR_ATTACHMENTS],
    pub provoking_vtx_last: bool,
    pub polygon_mode: i32,
    pub color_srcblend: [u8; COLOR_ATTACHMENTS],
    pub color_comb_fcn: [u8; COLOR_ATTACHMENTS],
    pub color_destblend: [u8; COLOR_ATTACHMENTS],
    pub alpha_srcblend: [u8; COLOR_ATTACHMENTS],
    pub alpha_comb_fcn: [u8; COLOR_ATTACHMENTS],
    pub alpha_destblend: [u8; COLOR_ATTACHMENTS],
    pub separate_alpha_blend: [bool; COLOR_ATTACHMENTS],
    pub blend_enable: [bool; COLOR_ATTACHMENTS],
}

impl Default for StaticParams {
    /// The renderer's member initialisers: depth clip on, point list, 1 sample, fill.
    fn default() -> Self {
        Self {
            negative_one_to_one: false,
            depth_clip_enable: true,
            topology: 0,
            patch_control_points: 0,
            primitive_restart_enable: false,
            samples: 1,
            sample_shading_enable: false,
            alpha_to_coverage_enable: false,
            color_mask: [0; COLOR_ATTACHMENTS],
            provoking_vtx_last: false,
            polygon_mode: 0,
            color_srcblend: [0; COLOR_ATTACHMENTS],
            color_comb_fcn: [0; COLOR_ATTACHMENTS],
            color_destblend: [0; COLOR_ATTACHMENTS],
            alpha_srcblend: [0; COLOR_ATTACHMENTS],
            alpha_comb_fcn: [0; COLOR_ATTACHMENTS],
            alpha_destblend: [0; COLOR_ATTACHMENTS],
            separate_alpha_blend: [false; COLOR_ATTACHMENTS],
            blend_enable: [false; COLOR_ATTACHMENTS],
        }
    }
}

/// `GraphicsPipelineKey`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GraphicsPipelineKey {
    /// VS/LS/mesh, HS, TES, PS module ids; 0 = absent.
    pub stage_ids: [u64; 4],
    pub rendering: RenderingState,
    pub vertex_input: VertexInputState,
    pub static_params: StaticParams,
}

/// Why a byte image is not a key.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error, Serialize, Deserialize)]
pub enum KeyError {
    #[error("key image has {0} bytes, expected 548")]
    Size(usize),
    #[error("byte {offset} is a bool with value {value}")]
    Bool { offset: usize, value: u8 },
}

struct W<'a>(&'a mut [u8; KEY_SIZE], usize);
impl W<'_> {
    fn bytes(&mut self, b: &[u8]) {
        self.0[self.1..self.1 + b.len()].copy_from_slice(b);
        self.1 += b.len();
    }
    fn u8(&mut self, v: u8) {
        self.bytes(&[v]);
    }
    fn b(&mut self, v: bool) {
        self.u8(u8::from(v));
    }
    fn u32(&mut self, v: u32) {
        self.bytes(&v.to_le_bytes());
    }
    fn i32(&mut self, v: i32) {
        self.bytes(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }
}

struct R<'a>(&'a [u8], usize);
impl R<'_> {
    fn take<const N: usize>(&mut self) -> [u8; N] {
        let mut a = [0u8; N];
        a.copy_from_slice(&self.0[self.1..self.1 + N]);
        self.1 += N;
        a
    }
    fn u8(&mut self) -> u8 {
        self.take::<1>()[0]
    }
    fn b(&mut self) -> Result<bool, KeyError> {
        let offset = self.1;
        match self.u8() {
            0 => Ok(false),
            1 => Ok(true),
            value => Err(KeyError::Bool { offset, value }),
        }
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take())
    }
    fn i32(&mut self) -> i32 {
        i32::from_le_bytes(self.take())
    }
    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take())
    }
}

impl GraphicsPipelineKey {
    /// The renderer's byte image.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; KEY_SIZE] {
        let mut out = [0u8; KEY_SIZE];
        let mut w = W(&mut out, 0);
        for id in self.stage_ids {
            w.u64(id);
        }
        debug_assert_eq!(w.1, OFF_RENDERING);
        let r = &self.rendering;
        for f in r.color_formats {
            w.i32(f);
        }
        w.i32(r.depth_format);
        w.i32(r.stencil_format);
        w.u32(r.color_count);
        debug_assert_eq!(w.1, OFF_VERTEX);
        let v = &self.vertex_input;
        for b in &v.bindings {
            w.u32(b.stride);
            w.b(b.instance);
        }
        for a in &v.attributes {
            w.u32(a.offset);
            w.u8(a.binding);
            w.u8(a.format);
        }
        w.u8(v.binding_count);
        w.u8(v.attribute_count);
        debug_assert_eq!(w.1, OFF_STATIC);
        let s = &self.static_params;
        w.b(s.negative_one_to_one);
        w.b(s.depth_clip_enable);
        w.i32(s.topology);
        w.u32(s.patch_control_points);
        w.b(s.primitive_restart_enable);
        w.u32(s.samples);
        w.b(s.sample_shading_enable);
        w.b(s.alpha_to_coverage_enable);
        for m in s.color_mask {
            w.u32(m);
        }
        w.b(s.provoking_vtx_last);
        w.i32(s.polygon_mode);
        for arr in [
            &s.color_srcblend,
            &s.color_comb_fcn,
            &s.color_destblend,
            &s.alpha_srcblend,
            &s.alpha_comb_fcn,
            &s.alpha_destblend,
        ] {
            w.bytes(arr);
        }
        for x in s.separate_alpha_blend {
            w.b(x);
        }
        for x in s.blend_enable {
            w.b(x);
        }
        debug_assert_eq!(w.1, OFF_STATIC + STATIC_SIZE);
        debug_assert_eq!(w.1, KEY_SIZE);
        out
    }

    /// Parses a byte image (exact inverse of [`Self::to_bytes`]).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, KeyError> {
        if bytes.len() != KEY_SIZE {
            return Err(KeyError::Size(bytes.len()));
        }
        let mut r = R(bytes, 0);
        let mut k = Self::default();
        for id in &mut k.stage_ids {
            *id = r.u64();
        }
        for f in &mut k.rendering.color_formats {
            *f = r.i32();
        }
        k.rendering.depth_format = r.i32();
        k.rendering.stencil_format = r.i32();
        k.rendering.color_count = r.u32();
        for b in &mut k.vertex_input.bindings {
            b.stride = r.u32();
            b.instance = r.b()?;
        }
        for a in &mut k.vertex_input.attributes {
            a.offset = r.u32();
            a.binding = r.u8();
            a.format = r.u8();
        }
        k.vertex_input.binding_count = r.u8();
        k.vertex_input.attribute_count = r.u8();
        let s = &mut k.static_params;
        s.negative_one_to_one = r.b()?;
        s.depth_clip_enable = r.b()?;
        s.topology = r.i32();
        s.patch_control_points = r.u32();
        s.primitive_restart_enable = r.b()?;
        s.samples = r.u32();
        s.sample_shading_enable = r.b()?;
        s.alpha_to_coverage_enable = r.b()?;
        for m in &mut s.color_mask {
            *m = r.u32();
        }
        s.provoking_vtx_last = r.b()?;
        s.polygon_mode = r.i32();
        s.color_srcblend = r.take();
        s.color_comb_fcn = r.take();
        s.color_destblend = r.take();
        s.alpha_srcblend = r.take();
        s.alpha_comb_fcn = r.take();
        s.alpha_destblend = r.take();
        for x in &mut s.separate_alpha_blend {
            *x = r.b()?;
        }
        for x in &mut s.blend_enable {
            *x = r.b()?;
        }
        Ok(k)
    }

    /// `XXH3_64(key bytes)`: the renderer's map hash and the oracle's `pipeline_key_hash`.
    #[must_use]
    pub fn hash(&self) -> u64 {
        xxhash_rust::xxh3::xxh3_64(&self.to_bytes())
    }

    /// Whether the key describes a rectangle list expanded by generated tessellation stages
    /// (`patch_control_points != 0` without an HS module).
    #[must_use]
    pub fn is_rect_list(&self) -> bool {
        self.static_params.patch_control_points != 0 && self.stage_ids[1] == 0
    }

    /// Whether depth or stencil attachments are present.
    #[must_use]
    pub fn has_depth_stencil(&self) -> bool {
        self.rendering.depth_format != 0 || self.rendering.stencil_format != 0
    }
}

/// Vulkan enum values used by the key builder (kept as numbers to stay binding-free).
pub mod vkconst {
    pub const TOPOLOGY_PATCH_LIST: i32 = 10;
    pub const FORMAT_UNDEFINED: i32 = 0;
}

/// One resolved colour target, as `GetGraphicsPipeline` sees it after render-target resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColorTargetInput {
    /// `colors[i].target_slot` (CB slot, < 8).
    pub slot: u32,
    /// Host view format (`VkFormat`).
    pub view_format: i32,
    pub samples: u32,
    /// Final write mask (`export_mapping.ApplyMask(render target mask)`, or 1 for the
    /// 11_11_10 UNORM special case) - derived by resolve.
    pub write_mask: u32,
    /// Blending after the renderer's checks (`bc.enable && !blend_bypass`, unsupported
    /// mappings disabled) - derived by resolve.
    pub blend_enable: bool,
    /// Blend factors / ops after the alpha-source remap - derived by resolve.
    pub color_srcblend: u8,
    pub color_comb_fcn: u8,
    pub color_destblend: u8,
    pub separate_alpha_blend: bool,
    pub alpha_srcblend: u8,
    pub alpha_comb_fcn: u8,
    pub alpha_destblend: u8,
}

/// The resolved depth target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DepthTargetInput {
    pub view_format: i32,
    pub has_depth_aspect: bool,
    pub has_stencil_aspect: bool,
    pub samples: u32,
}

/// One vertex fetch buffer (`vs_input_info.buffers[i]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VertexBufferInput {
    pub address: u64,
    pub stride: u32,
    pub instance: bool,
}

/// One vertex fetch resource (`vs_input_info.resources[i]` + `resources_dst[i]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VertexResourceInput {
    /// `Base48()` of the V#.
    pub address: u64,
    pub buffer_index: u32,
    /// `RawFormat()` (guest buffer format).
    pub format: u8,
}

/// Everything the key is built from, after resolve. Mirrors the inputs of the renderer's
/// `GetGraphicsPipeline` (pipelineCache.cpp).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphicsKeyInputs {
    pub stage_ids: [u64; 4],
    pub mesh: bool,
    /// Three vertex stages (LS/HS/ES).
    pub tessellation: bool,
    pub input_control_points: u32,
    pub colors: Vec<ColorTargetInput>,
    pub depth: Option<DepthTargetInput>,
    /// Sample count from `AA_CONFIG.msaa_num_samples` (used without attachments).
    pub msaa_samples: u32,
    /// `!clip_control.dx_clip_space`.
    pub negative_one_to_one: bool,
    pub depth_clip_enable: bool,
    pub topology: i32,
    pub primitive_restart_enable: bool,
    /// `ps_active && attachment_samples > 1 && ps_sample_shading` needs these two.
    pub ps_active: bool,
    pub ps_sample_shading: bool,
    /// `ps_active && AlphaToMask()`.
    pub alpha_to_mask: bool,
    pub provoking_vtx_last: bool,
    /// `ResolvePolygonMode(...)` result (`VkPolygonMode`).
    pub polygon_mode: i32,
    pub vertex_buffers: Vec<VertexBufferInput>,
    pub vertex_resources: Vec<VertexResourceInput>,
}

/// Why inputs cannot form a key (the renderer EXITs on these).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error, Serialize, Deserialize)]
pub enum KeyBuildError {
    #[error("colour target slot {0} >= 8")]
    Slot(u32),
    #[error("colour target without a format")]
    NoFormat,
    #[error("mixed sample counts {0} and {1}")]
    MixedSamples(u32, u32),
    #[error("zero sample count")]
    ZeroSamples,
    #[error("vertex input: {0}")]
    VertexInput(&'static str),
}

impl GraphicsKeyInputs {
    /// Builds the key exactly as `GetGraphicsPipeline` fills it.
    pub fn build(&self) -> Result<GraphicsPipelineKey, KeyBuildError> {
        let mut key = GraphicsPipelineKey {
            stage_ids: self.stage_ids,
            ..Default::default()
        };
        let s = &mut key.static_params;
        let r = &mut key.rendering;
        let mut samples = 0u32;
        for c in &self.colors {
            let slot = c.slot as usize;
            if slot >= COLOR_ATTACHMENTS {
                return Err(KeyBuildError::Slot(c.slot));
            }
            if c.view_format == vkconst::FORMAT_UNDEFINED {
                return Err(KeyBuildError::NoFormat);
            }
            r.color_count = r.color_count.max(c.slot + 1);
            s.color_mask[slot] = c.write_mask;
            r.color_formats[slot] = c.view_format;
            if samples == 0 {
                samples = c.samples;
            } else if samples != c.samples {
                return Err(KeyBuildError::MixedSamples(samples, c.samples));
            }
            s.blend_enable[slot] = c.blend_enable;
            if c.blend_enable {
                s.color_srcblend[slot] = c.color_srcblend;
                s.color_comb_fcn[slot] = c.color_comb_fcn;
                s.color_destblend[slot] = c.color_destblend;
                s.separate_alpha_blend[slot] = c.separate_alpha_blend;
                if c.separate_alpha_blend {
                    s.alpha_srcblend[slot] = c.alpha_srcblend;
                    s.alpha_comb_fcn[slot] = c.alpha_comb_fcn;
                    s.alpha_destblend[slot] = c.alpha_destblend;
                }
            }
        }
        if let Some(d) = &self.depth {
            if d.view_format != vkconst::FORMAT_UNDEFINED {
                r.depth_format = if d.has_depth_aspect { d.view_format } else { 0 };
                r.stencil_format = if d.has_stencil_aspect {
                    d.view_format
                } else {
                    0
                };
                if samples == 0 {
                    samples = d.samples;
                } else if samples != d.samples {
                    return Err(KeyBuildError::MixedSamples(samples, d.samples));
                }
            }
        }
        let with_depth = self.depth.is_some_and(|d| d.view_format != 0);
        if self.colors.is_empty() && !with_depth {
            samples = self.msaa_samples;
        }
        if samples == 0 {
            return Err(KeyBuildError::ZeroSamples);
        }
        s.negative_one_to_one = self.negative_one_to_one;
        s.depth_clip_enable = self.depth_clip_enable;
        s.topology = self.topology;
        s.primitive_restart_enable = self.primitive_restart_enable;
        s.samples = samples;
        s.sample_shading_enable = self.ps_active && samples > 1 && self.ps_sample_shading;
        s.alpha_to_coverage_enable = self.ps_active && self.alpha_to_mask;
        s.provoking_vtx_last = self.provoking_vtx_last;
        s.polygon_mode = self.polygon_mode;
        if self.tessellation {
            s.patch_control_points = self.input_control_points;
        } else if !self.mesh && s.topology == vkconst::TOPOLOGY_PATCH_LIST {
            s.patch_control_points = 3;
        }
        if !self.mesh {
            let nb = self.vertex_buffers.len();
            let nr = self.vertex_resources.len();
            if nb > VERTEX_RES_MAX || nr > VERTEX_RES_MAX {
                return Err(KeyBuildError::VertexInput(
                    "more than 32 buffers or resources",
                ));
            }
            let v = &mut key.vertex_input;
            v.binding_count = nb as u8;
            v.attribute_count = nr as u8;
            for (i, b) in self.vertex_buffers.iter().enumerate() {
                v.bindings[i] = VertexBinding {
                    stride: b.stride,
                    instance: b.instance,
                };
            }
            for (i, a) in self.vertex_resources.iter().enumerate() {
                let bi = a.buffer_index as usize;
                let buf = self
                    .vertex_buffers
                    .get(bi)
                    .ok_or(KeyBuildError::VertexInput(
                        "resource names a missing buffer",
                    ))?;
                v.attributes[i] = VertexAttribute {
                    // The renderer truncates the 48-bit difference to u32.
                    offset: a.address.wrapping_sub(buf.address) as u32,
                    binding: bi as u8,
                    format: a.format,
                };
            }
        }
        Ok(key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_key() -> GraphicsPipelineKey {
        let mut k = GraphicsPipelineKey {
            stage_ids: [0x1111, 0, 0, 0x4444],
            ..Default::default()
        };
        k.rendering.color_formats[0] = 97; // R16G16B16A16_SFLOAT
        k.rendering.color_count = 1;
        k.rendering.depth_format = 130;
        k.vertex_input.bindings[0] = VertexBinding {
            stride: 16,
            instance: true,
        };
        k.vertex_input.attributes[0] = VertexAttribute {
            offset: 8,
            binding: 0,
            format: 77,
        };
        k.vertex_input.binding_count = 1;
        k.vertex_input.attribute_count = 1;
        k.static_params.topology = 3;
        k.static_params.color_mask[0] = 0xf;
        k.static_params.blend_enable[0] = true;
        k.static_params.color_srcblend[0] = 4;
        k.static_params.blend_enable[7] = true;
        k
    }

    #[test]
    fn layout_offsets() {
        let k = sample_key();
        let b = k.to_bytes();
        assert_eq!(&b[0..8], &0x1111u64.to_le_bytes());
        assert_eq!(&b[24..32], &0x4444u64.to_le_bytes());
        assert_eq!(&b[32..36], &97i32.to_le_bytes());
        assert_eq!(&b[64..68], &130i32.to_le_bytes());
        assert_eq!(&b[72..76], &1u32.to_le_bytes());
        assert_eq!(&b[76..80], &16u32.to_le_bytes());
        assert_eq!(b[80], 1);
        assert_eq!(&b[236..240], &8u32.to_le_bytes());
        assert_eq!(b[241], 77);
        assert_eq!((b[428], b[429]), (1, 1));
        assert_eq!(b[430], 0); // negative_one_to_one
        assert_eq!(b[431], 1); // depth_clip_enable default
        assert_eq!(&b[432..436], &3i32.to_le_bytes());
        assert_eq!(&b[441..445], &1u32.to_le_bytes()); // samples
        assert_eq!(&b[447..451], &0xfu32.to_le_bytes());
        assert_eq!(b[484], 4); // color_srcblend[0]
        assert_eq!(b[540], 1); // blend_enable[0]
        assert_eq!(b[547], 1); // blend_enable[7]
    }

    #[test]
    fn round_trip_and_errors() {
        let k = sample_key();
        let b = k.to_bytes();
        assert_eq!(GraphicsPipelineKey::from_bytes(&b).unwrap(), k);
        assert_eq!(
            GraphicsPipelineKey::from_bytes(&b[..10]),
            Err(KeyError::Size(10))
        );
        let mut bad = b;
        bad[540] = 2;
        assert_eq!(
            GraphicsPipelineKey::from_bytes(&bad),
            Err(KeyError::Bool {
                offset: 540,
                value: 2
            })
        );
        let js = serde_json::to_string(&k).unwrap();
        let back: GraphicsPipelineKey = serde_json::from_str(&js).unwrap();
        assert_eq!(back, k);
        assert_eq!(k.hash(), xxhash_rust::xxh3::xxh3_64(&b));
        assert!(!k.is_rect_list());
        assert!(k.has_depth_stencil());
    }

    #[test]
    fn arbitrary_images_round_trip() {
        // Deterministic pseudo-random images with bool bytes forced to 0/1.
        let bools: Vec<usize> = {
            let mut v: Vec<usize> = (0..32).map(|i| 76 + i * 5 + 4).collect();
            v.extend([430, 431, 440, 445, 446, 479]);
            v.extend(532..548);
            v
        };
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..200 {
            let mut img = [0u8; KEY_SIZE];
            for byte in &mut img {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                *byte = x as u8;
            }
            for &o in &bools {
                img[o] &= 1;
            }
            let k = GraphicsPipelineKey::from_bytes(&img).unwrap();
            assert_eq!(k.to_bytes(), img);
        }
    }

    #[test]
    fn builder_matches_renderer_rules() {
        let inputs = GraphicsKeyInputs {
            stage_ids: [1, 0, 0, 4],
            colors: vec![ColorTargetInput {
                slot: 2,
                view_format: 44,
                samples: 1,
                write_mask: 0xf,
                blend_enable: true,
                color_srcblend: 4,
                color_comb_fcn: 0,
                color_destblend: 5,
                separate_alpha_blend: false,
                alpha_srcblend: 9,
                alpha_comb_fcn: 9,
                alpha_destblend: 9,
            }],
            depth: Some(DepthTargetInput {
                view_format: 130,
                has_depth_aspect: true,
                has_stencil_aspect: false,
                samples: 1,
            }),
            depth_clip_enable: true,
            topology: vkconst::TOPOLOGY_PATCH_LIST,
            ps_active: true,
            ps_sample_shading: true,
            vertex_buffers: vec![VertexBufferInput {
                address: 0x1000,
                stride: 24,
                instance: false,
            }],
            vertex_resources: vec![VertexResourceInput {
                address: 0x100c,
                buffer_index: 0,
                format: 3,
            }],
            ..Default::default()
        };
        let k = inputs.build().unwrap();
        assert_eq!(k.rendering.color_count, 3);
        assert_eq!(k.rendering.color_formats[2], 44);
        assert_eq!(
            k.static_params.alpha_srcblend[2], 0,
            "non-separate alpha stays zero"
        );
        assert_eq!(k.static_params.patch_control_points, 3, "rect list");
        assert!(k.is_rect_list());
        assert!(!k.static_params.sample_shading_enable, "1 sample");
        assert_eq!(k.vertex_input.attributes[0].offset, 12);
        let mut bad = inputs.clone();
        bad.depth.as_mut().unwrap().samples = 4;
        assert_eq!(bad.build(), Err(KeyBuildError::MixedSamples(1, 4)));
        let mut none = inputs;
        none.colors.clear();
        none.depth = None;
        none.msaa_samples = 0;
        assert_eq!(none.build(), Err(KeyBuildError::ZeroSamples));
    }
}
