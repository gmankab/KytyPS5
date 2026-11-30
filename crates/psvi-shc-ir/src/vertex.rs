// GPL-2.0-only. The vertex stage's LDS size from the vertex input info: the reference sizes the
// per-invocation array from `ShaderVertexInputInfo::lds_size_dwords` (shader.h:163,
// LdsDwordCount spirvEmitterMemoryHelpers.cpp:306-317). Untrusted bytes: parsing never panics.

use serde::{Deserialize, Serialize};

/// The fields of `ShaderVertexInputInfo` (shader.h:147-175) the emitter needs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VertexInputInfo {
    /// `lds_size_dwords`: LDS_SIZE of the GS stage a non-NGG vertex shader runs on; usually zero.
    pub lds_size_dwords: u32,
}

/// Size of the reference's struct (shader.h:147-175) as this build lays it out; the mesh /
/// tessellation sub-structs share this vertex input info blob.
pub const VERTEX_INPUT_INFO_SIZE: usize = 2112;

/// `lds_size_dwords`: after `logical_stage` (1936, mesh.rs) and the four ints following it,
/// `wave_size`, `float_mode` and `scratch_size_dwords`; before `pa_cl_vs_out_cntl` (1972).
const LDS_SIZE_DWORDS: usize = 1968;

impl VertexInputInfo {
    /// Parses the field from the reference's bytes. `None` when the blob is not this build's
    /// layout.
    pub fn parse(b: &[u8]) -> Option<Self> {
        if b.len() != VERTEX_INPUT_INFO_SIZE {
            return None;
        }
        Some(Self {
            lds_size_dwords: u32::from_le_bytes([
                b[LDS_SIZE_DWORDS],
                b[LDS_SIZE_DWORDS + 1],
                b[LDS_SIZE_DWORDS + 2],
                b[LDS_SIZE_DWORDS + 3],
            ]),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_vertex_lds_size() {
        let mut b = vec![0u8; VERTEX_INPUT_INFO_SIZE];
        b[LDS_SIZE_DWORDS..LDS_SIZE_DWORDS + 4].copy_from_slice(&640u32.to_le_bytes());
        let v = VertexInputInfo::parse(&b).unwrap();
        assert_eq!(v.lds_size_dwords, 640);
        assert!(VertexInputInfo::parse(&b[..100]).is_none());
    }
}
