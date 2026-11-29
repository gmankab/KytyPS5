# PSVI Shader Binding Layout v1 Specification (Proposal)

Status: Draft (coexists with Layout v0 via `HostProfile::layout = LayoutVersion::V1`).

## Motivation

Measured bottlenecks of Layout v0 (ARCHITECTURE §10):
1. All buffers share a single storage-buffer descriptor array (`set = 0, binding = NativeBinding(stage, 0)`), hiding read-only-ness from the Vulkan driver and preventing scalar/constant cache optimizations.
2. Every 64-bit device-address access goes through a software page-table helper (`KIND_BDA_PAGETABLE`) with a null guard (4.4% of ops overall, 23-43% in ray-traversal shaders).
3. Scalar constant loads expand into per-dword bounds-checked loads and compare-and-branch pairs.

## Layout v1 Contract

- **Push Constants**: unchanged 128-byte block (`[u32; 32]`) shared across stages.
- **Set 0, Bindings `0..N-1` (Buffers)**:
  - Each buffer resource gets its own binding (`binding = buffer_id`).
  - Buffers with `!access.written && !access.atomic` are decorated with `OpDecorate %var NonWritable`, exposing read-only semantics directly to the driver (enabling scalar/constant cache loads and eliminating unnecessary memory barriers).
  - Adjacent uniform loads from read-only buffers are coalesced in `psvi-shc-ir::opt::coalesce_constant_loads` into wide 2-dword / 4-dword loads without per-dword bounds branches (relying on `VK_EXT_robustness2` / `robustBufferAccess`).
- **Device Addresses (BDA)**:
  - Uses `SPV_KHR_physical_storage_buffer` (`PhysicalStorageBuffer64` memory model + `PhysicalStorageBufferAddresses` capability) directly instead of `KIND_BDA_PAGETABLE`.
- **Set 1, Binding 0 (Image Heap)**:
  - Retained for bindless image tables with minimal specialization (fewer pipeline variants per §4a).

## Downstream Impact

Adopting Layout v1 requires matching updates in:
- `psvi-pipeline`: build per-buffer descriptor set layout bindings when `layout_version == V1`.
- `psvi-cache` / `psvi-record`: bind buffers per binding index and skip `KIND_BDA_PAGETABLE` updates when `layout_version == V1`.
