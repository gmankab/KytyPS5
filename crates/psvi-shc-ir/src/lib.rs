//! Control-flow graph, typed SSA IR, resource discovery, and optimization passes (`psvi-shc-ir`).
//!
//! GPL-2.0-only. Pure crate with no Vulkan and no host dependencies (`#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

pub mod bvh_model; // CPU model of the 4-wide BVH node intersection
pub mod bvh_walk; // BVH walk recognition (perf-hw-raytracing step 1)
pub mod ray_query; // BVH walk -> RayQueryKHR lowering (shc-rt-ray-query-step2)
pub mod cfg;
pub mod descriptor; // SHC5: descriptor equivalence and runtime validity
pub mod indirect; // SHC7: heap / descriptor-table facts for the emitter
pub mod ir;
pub mod mesh; // mesh stage (SHCMESH)
pub mod opt;
pub mod pixel; // pixel input info (SHCBIND)
pub mod refplan; // SHC6: resources from the reference plan
pub mod spec;
pub mod srt;
pub mod structurize;
pub mod types;
pub mod vertex; // vertex input info: the LDS size

pub use cfg::{BackEdge, BasicBlock, BranchCondition, FailureKind, Graph, NaturalLoop, Terminator, TerminatorKind, build_graph};
pub use structurize::{Assignment, ConditionExpression, ExprOp, structurize};
pub use ir::{
    AtomicOp, BufferResource, ComputeInputs, ComputeMeta, F64Cmp, F64Op, ImageResource, IndirectCandidate, IndirectImage, IndirectSampler, IrBlock, IrInst, IrOp, IrProgram,
    IrTerminator, ResourceRef, ResourceSource, ResourceTable, SamplerResource, SrtBufferRead, SrtExpr, SrtSlot,
};
pub use opt::{
    OptStats, coalesce_constant_loads, compact_resources, eliminate_dead_code, fold_constants,
    merge_equivalent_resources, optimize, propagate_uniformity, shader_data_user_registers,
};
pub use types::{
    AccessFlags, BlockId, BufferId, DeviceAddressAccess, HostProfile, ImageId, IrType,
    LayoutVersion, ModeSemantics, SafeReason, SamplerId, Stage, Uniformity, ValueId,
};
pub use mesh::MeshInputInfo; // mesh stage (SHCMESH)
pub use pixel::PixelInputInfo; // pixel input info (SHCBIND)
pub use vertex::VertexInputInfo;
pub use psvi_shc_decode::ImageDimension; // SHCBIND: the emitter names image dimensions
