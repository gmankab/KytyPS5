//! Input model of the RECORD stage: what every op of a planned frame needs to become Vulkan
//! commands, as plain data (serde), aligned 1:1 with the plan input's op list.
//!
//! The plan (psvi-plan) says *where* ops go (nodes, passes, barriers, batches); this model says
//! *what* each op records: pipeline slot, Vulkan-shaped dynamic state, set-0 descriptors, push
//! data, vertex/index buffers, draw/dispatch arguments, copy regions, clear values, label
//! addresses. Everything is referenced by index into flat tables so a frame is a handful of
//! vectors, consecutive draws share state blocks, and the hot loop compares indices before
//! contents (state deduplication).
//!
//! Resources are referenced by the plan's [`ResourceId`]s (buffers and images) plus view and
//! sampler ids; the runtime table that turns them into Vulkan handles is
//! [`crate::resources::ResourceTable`]. This model is the boundary the resolve stage fills (see
//! [`crate::resolve_boundary`] for what is assumed of psvi-resolve's output).

use psvi_ir::plan::input::ResourceId;
use serde::{Deserialize, Serialize};

/// "None" marker for optional `u32` indices.
pub const NONE: u32 = u32::MAX;

/// A range `[start, start + len)` into one of the frame's flat tables.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Span {
    pub start: u32,
    pub len: u32,
}

impl Span {
    pub const EMPTY: Span = Span { start: 0, len: 0 };
    #[inline]
    pub fn get<'a, T>(&self, v: &'a [T]) -> Option<&'a [T]> {
        let s = self.start as usize;
        v.get(s..s.checked_add(self.len as usize)?)
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// A Vulkan viewport (`VkViewport`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Viewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

/// A scissor rectangle (`VkRect2D`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

/// Stencil face state (raw `VkStencilOp` / `VkCompareOp` values).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StencilFace {
    pub fail_op: u8,
    pub pass_op: u8,
    pub depth_fail_op: u8,
    pub compare_op: u8,
    pub compare_mask: u32,
    pub write_mask: u32,
    pub reference: u32,
}

/// The dynamic state of a draw: exactly the list psvi-pipeline creates graphics pipelines with
/// (`graphics_dynamic_states`), values already in Vulkan terms. Conversion from the guest's
/// registers follows the reference renderer (renderDraw.cpp:320-435
/// `UpdateGraphicsDynamicState`), see [`crate::regs`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DrawState {
    /// Viewports and scissors (same count) in the frame's `viewports` / `scissors` tables.
    pub viewports: Span,
    /// Raw `VkCullModeFlags`.
    pub cull_mode: u8,
    /// Raw `VkFrontFace`.
    pub front_face: u8,
    pub depth_test: bool,
    pub depth_write: bool,
    /// Raw `VkCompareOp`.
    pub depth_compare: u8,
    pub depth_bias_enable: bool,
    /// constant, clamp, slope.
    pub depth_bias: [f32; 3],
    pub depth_bounds_enable: bool,
    pub depth_bounds: [f32; 2],
    pub stencil_enable: bool,
    pub stencil_front: StencilFace,
    pub stencil_back: StencilFace,
    pub blend_constants: [f32; 4],
    pub line_width: f32,
}

impl Default for DrawState {
    fn default() -> Self {
        DrawState {
            viewports: Span::EMPTY,
            cull_mode: 0,
            front_face: 0,
            depth_test: false,
            depth_write: false,
            depth_compare: 7, // ALWAYS
            depth_bias_enable: false,
            depth_bias: [0.0; 3],
            depth_bounds_enable: false,
            depth_bounds: [0.0, 1.0],
            stencil_enable: false,
            stencil_front: StencilFace::default(),
            stencil_back: StencilFace::default(),
            blend_constants: [0.0; 4],
            line_width: 1.0,
        }
    }
}

/// One set-0 descriptor (pushed with `VK_KHR_push_descriptor`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Desc {
    /// Set-0 binding (`NativeBinding(stage, kind)`).
    pub binding: u16,
    /// Array element.
    pub element: u16,
    pub kind: DescKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DescKind {
    /// Storage buffer range (every buffer kind of the translator's scheme is a storage buffer).
    Buffer {
        res: ResourceId,
        offset: u64,
        range: u64,
    },
    /// Null storage buffer descriptor (`VK_EXT_robustness2` `nullDescriptor`: `VK_NULL_HANDLE`,
    /// offset 0, range `VK_WHOLE_SIZE`; reads return 0, writes are discarded; reference
    /// `descriptors.cpp:125-128`).
    NullBuffer,
    /// Sampled image view, in `SHADER_READ_ONLY` / depth read-only / general layout as named.
    SampledImage {
        view: u32,
        layout: ImageUseLayout,
    },
    /// Storage image view (always `GENERAL`).
    StorageImage {
        view: u32,
    },
    Sampler {
        sampler: u32,
    },
}

/// The layout a sampled descriptor names (must match the plan's layout for the access).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ImageUseLayout {
    ShaderReadOnly,
    DepthReadOnly,
    General,
    FeedbackLoop,
}

/// A vertex buffer binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VertexBuffer {
    pub res: ResourceId,
    pub offset: u64,
}

/// An index buffer binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct IndexBuffer {
    pub res: ResourceId,
    pub offset: u64,
    /// 2 or 4 bytes per index (8-bit indices are widened by resolve).
    pub index_size: u8,
}

/// Draw arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DrawArgs {
    Direct {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    Indexed {
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    },
    /// Quad list without indices: drawn indexed through the shared quad index buffer
    /// (6 indices per quad), the way the reference avoids its per-quad fan loop
    /// (renderDraw.cpp:1289-1300 draws one 4-vertex fan per quad).
    Quads {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    /// `vkCmdDraw(Indexed)Indirect`: `count` records of `stride` bytes at `res + offset`.
    Indirect {
        res: ResourceId,
        offset: u64,
        count: u32,
        stride: u32,
        indexed: bool,
    },
    /// `vkCmdDraw(Indexed)IndirectCount`: at most `max_count` records, count read at
    /// `count_res + count_offset` (needs `drawIndirectCount`).
    IndirectCount {
        res: ResourceId,
        offset: u64,
        count_res: ResourceId,
        count_offset: u64,
        max_count: u32,
        stride: u32,
        indexed: bool,
    },
    /// Mesh-shader draw (the title's primitive-shader draws as the reference converts them,
    /// renderDraw.cpp:1749-1764 `drawMeshTasksEXT(mesh_groups, instances, 1)`).
    Mesh { x: u32, y: u32, z: u32 },
    /// Mesh-shader draw whose launch (`VkDrawMeshTasksIndirectCommandEXT`) is read at
    /// `res + offset`; `res` must be a guard buffer (the launch is clamped on the GPU).
    MeshIndirect { res: ResourceId, offset: u64 },
    /// Mesh-shader draw through the pipeline's task stage (task-payload mesh modules,
    /// renderDraw.cpp `drawMeshTasksEXT(records, 1, 1)`): one task workgroup, recorded as
    /// `vkCmdDrawMeshTasksEXT(1, 1, 1)`, launches the groups of the guard slot at
    /// `res + offset` (read by device address from the draw's push words); `res` must be a guard
    /// buffer, as for [`DrawArgs::MeshIndirect`].
    MeshTask { res: ResourceId, offset: u64 },
}

/// A draw.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Draw {
    /// Slot in the frame's `pipelines` table.
    pub pipeline: u32,
    /// Index into `states`.
    pub state: u32,
    /// Set-0 descriptors (into `descs`).
    pub descs: Span,
    /// Push data words (into `push`), written at dword `push_offset` of the 128-byte block.
    pub push: Span,
    pub push_offset: u8,
    /// Vertex buffers (into `vertex_buffers`), bound from binding 0.
    pub vertex: Span,
    pub index: Option<IndexBuffer>,
    pub args: DrawArgs,
    /// Program hash for GPU timing attribution (0 = unknown).
    pub program: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DispatchArgs {
    Direct { x: u32, y: u32, z: u32 },
    Indirect { res: ResourceId, offset: u64 },
}

/// A dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Dispatch {
    pub pipeline: u32,
    pub descs: Span,
    pub push: Span,
    pub push_offset: u8,
    pub args: DispatchArgs,
    pub program: u64,
}

/// One copy region.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CopyRegion {
    Buffer {
        src_offset: u64,
        dst_offset: u64,
        size: u64,
    },
    /// Buffer -> image (tightly packed rows unless `row_length` is set, in texels).
    BufferToImage {
        buffer_offset: u64,
        row_length: u32,
        aspect: u8,
        mip: u8,
        layer: u16,
        layers: u16,
        offset: [i32; 3],
        extent: [u32; 3],
    },
    ImageToBuffer {
        buffer_offset: u64,
        row_length: u32,
        aspect: u8,
        mip: u8,
        layer: u16,
        layers: u16,
        offset: [i32; 3],
        extent: [u32; 3],
    },
    Image {
        aspect: u8,
        src_mip: u8,
        dst_mip: u8,
        src_layer: u16,
        dst_layer: u16,
        layers: u16,
        src_offset: [i32; 3],
        dst_offset: [i32; 3],
        extent: [u32; 3],
    },
}

/// A copy (an upload through the mirror buffer is a copy from the mirror resource).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Copy {
    pub src: ResourceId,
    pub dst: ResourceId,
    pub region: CopyRegion,
}

/// A clear value.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ClearValue {
    ColorF32([f32; 4]),
    ColorU32([u32; 4]),
    DepthStencil {
        depth: f32,
        stencil: u32,
    },
    /// Buffer fill word.
    Fill(u32),
}

/// A clear of `res` (image: the subresource range of the op's access; buffer: `[offset,
/// offset + size)`). Folded clears (a pass load op) are not recorded; in-pass clears become
/// `vkCmdClearAttachments` on the attachment that is `res`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Clear {
    pub res: ResourceId,
    pub value: ClearValue,
    pub aspects: u8,
    pub mip_base: u8,
    pub mip_count: u8,
    pub layer_base: u16,
    pub layer_count: u16,
    pub offset: u64,
    pub size: u64,
}

/// What one op records.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum RecOp {
    /// Nothing (sync markers, define/retire, presents handled by the presenter).
    None,
    Draw(Draw),
    Dispatch(Dispatch),
    Copy(Copy),
    Clear(Clear),
    /// A label write (`SyncKind::Label` / `Drain` of the plan input): guest address and value.
    Label {
        address: u64,
        value: u64,
    },
}

/// Identity of a pipeline slot (resolved per frame by a [`crate::pipelines::PipelineSource`]).
pub type PipelineKey = u64;

/// The frame's record input.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RecordInput {
    /// One entry per plan-input op, same index.
    pub ops: Vec<RecOp>,
    pub pipelines: Vec<PipelineKey>,
    pub states: Vec<DrawState>,
    pub viewports: Vec<Viewport>,
    pub scissors: Vec<Rect>,
    pub descs: Vec<Desc>,
    pub push: Vec<u32>,
    pub vertex_buffers: Vec<VertexBuffer>,
}

impl RecordInput {
    pub fn clear(&mut self) {
        self.ops.clear();
        self.pipelines.clear();
        self.states.clear();
        self.viewports.clear();
        self.scissors.clear();
        self.descs.clear();
        self.push.clear();
        self.vertex_buffers.clear();
    }

    /// Structural validation: every index is inside its table. Guest-derived content
    /// (argument values, ranges) is checked when recording against the resource table.
    pub fn validate(&self, plan_ops: usize) -> Result<(), crate::RecordError> {
        let bad = |op: usize, what: &'static str| {
            Err(crate::RecordError::Input {
                op: op as u32,
                what,
            })
        };
        if self.ops.len() != plan_ops {
            return bad(self.ops.len(), "op count differs from the plan input");
        }
        for (i, op) in self.ops.iter().enumerate() {
            match op {
                RecOp::Draw(d) => {
                    if d.pipeline as usize >= self.pipelines.len() {
                        return bad(i, "pipeline slot");
                    }
                    let Some(st) = self.states.get(d.state as usize) else {
                        return bad(i, "state index");
                    };
                    if st.viewports.get(&self.viewports).is_none()
                        || st.viewports.get(&self.scissors).is_none()
                    {
                        return bad(i, "viewport span");
                    }
                    if st.viewports.len == 0 || st.viewports.len > 16 {
                        return bad(i, "viewport count");
                    }
                    if d.descs.get(&self.descs).is_none() {
                        return bad(i, "descriptor span");
                    }
                    if d.push.get(&self.push).is_none() || d.push_offset as u32 + d.push.len > 32 {
                        return bad(i, "push span");
                    }
                    if d.vertex.get(&self.vertex_buffers).is_none() || d.vertex.len > 32 {
                        return bad(i, "vertex span");
                    }
                }
                RecOp::Dispatch(d) => {
                    if d.pipeline as usize >= self.pipelines.len() {
                        return bad(i, "pipeline slot");
                    }
                    if d.descs.get(&self.descs).is_none() {
                        return bad(i, "descriptor span");
                    }
                    if d.push.get(&self.push).is_none() || d.push_offset as u32 + d.push.len > 32 {
                        return bad(i, "push span");
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
}
