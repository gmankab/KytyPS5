//! Lowering of one resolved draw/dispatch into record terms, the parts that need no device:
//! CPU caps of guest-derived counts, mesh launches and their push data, indirect records through
//! the indirect guard, index copies with the vertex-range check, draw offsets, and the
//! depth/stencil clear facts the reference derives from state (DB_RENDER_CONTROL clear draws,
//! HTile fast clears, uniform plane fills).
//!
//! Moved from the offline harness (psvi-firstpix frame.rs / safety.rs / drive.rs), behaviour
//! unchanged; guest arithmetic is checked here (REVIEW-2 G5).

use psvi_ir::resolved::MeshLaunch;
use psvi_pipeline::bind_facts::BindFacts;
use psvi_pipeline::key::VertexInputState;

use crate::bind::{GuestRead, MAX_BUFFER};
use crate::guard::{GuardJob, MAX_TOTAL_ELEMENTS};
use crate::input::DrawArgs;
use crate::upload::Arena;

/// Largest vertex/index count of one draw accepted for submission.
pub const MAX_VERTICES: u32 = 1 << 24;
/// Largest instance count.
pub const MAX_INSTANCES: u32 = 1 << 16;
/// Largest workgroup count in y and z (the Vulkan minimum; RADV allows 2^32-1 in x).
pub const MAX_GROUPS: u32 = 65_535;
/// Largest workgroup count in x.
pub const MAX_GROUPS_X: u32 = 1 << 22;
/// Largest total workgroups of one dispatch / mesh launch.
pub const MAX_TOTAL_GROUPS: u64 = 1 << 22;

/// Push dword of the object id (renderDraw.cpp:1630-1655).
pub const PUSH_OBJECT_ID: usize = 31;
/// First push dword of the user clip planes.
pub const PUSH_CLIP_PLANES: usize = 5;
/// User-config GE_INDX_OFFSET.
pub const GE_INDX_OFFSET: u32 = 0x24A;

/// Why an op is refused before submission.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum LowerError {
    #[error("refused before submission: {0}")]
    Cap(String),
    #[error("guest memory: {0}")]
    Memory(String),
    #[error("not wired: {0}")]
    NotWired(String),
}

fn cap(s: String) -> LowerError {
    LowerError::Cap(s)
}

/// CPU caps of a direct draw (guarded indirect draws are clamped on the GPU).
pub fn check_draw(a: &DrawArgs) -> Result<(), LowerError> {
    match *a {
        DrawArgs::Direct {
            vertex_count: v,
            instance_count: i,
            ..
        }
        | DrawArgs::Quads {
            vertex_count: v,
            instance_count: i,
            ..
        } => {
            if v > MAX_VERTICES || i > MAX_INSTANCES {
                return Err(cap(format!(
                    "vertex count {v} / instances {i} over the cap"
                )));
            }
        }
        DrawArgs::Indexed {
            index_count: v,
            instance_count: i,
            ..
        } => {
            if v > MAX_VERTICES || i > MAX_INSTANCES {
                return Err(cap(format!("index count {v} / instances {i} over the cap")));
            }
        }
        DrawArgs::Mesh { x, y, z } => {
            if u64::from(x) * u64::from(y) * u64::from(z) > MAX_TOTAL_GROUPS {
                return Err(cap(format!("mesh groups {x}x{y}x{z} over the cap")));
            }
        }
        DrawArgs::MeshIndirect { .. } | DrawArgs::MeshTask { .. } => {}
        DrawArgs::Indirect { .. } | DrawArgs::IndirectCount { .. } => {
            return Err(cap("unguarded indirect draw".into()));
        }
    }
    Ok(())
}

/// CPU caps of a direct dispatch.
pub fn check_dispatch(g: &[u32; 3]) -> Result<(), LowerError> {
    // Guest-derived counts (thread dimensions read from memory): no overflow panic.
    let total = u64::from(g[0]).saturating_mul(u64::from(g[1])).saturating_mul(u64::from(g[2]));
    if g[0] > MAX_GROUPS_X || g[1] > MAX_GROUPS || g[2] > MAX_GROUPS || total > MAX_TOTAL_GROUPS {
        return Err(cap(format!("dispatch {g:?} over the cap")));
    }
    Ok(())
}

/// Bytes per guest index (`VGT_INDEX_TYPE`).
#[must_use]
pub fn index_elem(index_type: u32) -> u32 {
    match index_type & 3 {
        1 => 4,
        2 => 1,
        _ => 2,
    }
}

/// Mesh launch arithmetic of the translator's `ShaderMeshInputInfo` (renderDraw.cpp:1391-1433).
pub mod mesh {
    use super::MeshLaunch;

    #[must_use]
    pub fn input_primitive_size(m: &MeshLaunch) -> u32 {
        match m.input_primitive {
            1 => 1, // point list
            2 => 2, // line list
            _ => 3,
        }
    }
    #[must_use]
    pub fn input_primitive_step(m: &MeshLaunch) -> u32 {
        match m.input_primitive {
            5 | 6 => 1, // tri fan, tri strip
            _ => input_primitive_size(m),
        }
    }
    #[must_use]
    pub fn input_primitive_count(m: &MeshLaunch, vertices: u32) -> u32 {
        let s = input_primitive_size(m);
        if vertices < s {
            0
        } else {
            (vertices - s) / input_primitive_step(m) + 1
        }
    }
    /// Mesh workgroups for `vertices` input vertices (indices).
    #[must_use]
    pub fn groups(m: &MeshLaunch, vertices: u32) -> u32 {
        let p = input_primitive_count(m, vertices);
        if p == 0 || m.primitives_per_group == 0 {
            0
        } else {
            (p - 1) / m.primitives_per_group + 1
        }
    }
}

/// Push data of a mesh draw: (index or vertex count, vertex offset, guest index size, index
/// address = arena device address + `index`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshPush {
    pub count: u32,
    pub vertex_offset: u32,
    pub elem: u32,
    pub index: Option<u64>,
}

impl MeshPush {
    /// Push dwords 0..5 with the arena's device address.
    #[must_use]
    pub fn words(&self, arena_address: u64) -> [u32; 5] {
        let a = self.index.map_or(0, |o| arena_address + o);
        [
            self.count,
            self.vertex_offset,
            self.elem,
            a as u32,
            (a >> 32) as u32,
        ]
    }
}

/// Push dwords 0..1 pointing at a parameter block (device address).
#[must_use]
pub fn address_words(address: u64) -> [u32; 5] {
    [address as u32, (address >> 32) as u32, 0, 0, 0]
}

/// Push dwords 0..3 of a task-stage mesh draw (psvi-pipeline `task`): the guard slot at
/// `slot_address`, its mesh parameters (the task payload) in dwords 0..1, its launch (groups,
/// instances) in dwords 2..3.
#[must_use]
pub fn task_words(slot_address: u64) -> [u32; 5] {
    let p = slot_address + crate::guard::MESH_PARAMS_OFFSET;
    [
        p as u32,
        (p >> 32) as u32,
        slot_address as u32,
        (slot_address >> 32) as u32,
        0,
    ]
}

/// One indirect mesh record's launch and draw parameters, with the clamps of the reference's
/// gpu_mesh_indirect_prepass.comp (and the CPU path's SanitizeIndirectRecord it mirrors).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshParams {
    pub vertices: u32,
    pub base: u32,
    pub first_instance: u32,
    /// (groups, instances).
    pub launch: (u32, u32),
}

impl MeshParams {
    #[must_use]
    pub fn from_record(ml: &MeshLaunch, rec: &[u32; 5], indexed: bool, index_limit: u32) -> Self {
        let mut vertices = rec[0];
        let mut instances = rec[1];
        let mut base = 2;
        if indexed {
            let first = rec[2];
            vertices = vertices.min(index_limit - first.min(index_limit));
            base = 3;
        }
        if rec[2] >= 1 << 28 {
            vertices = 0;
        }
        vertices = vertices.min(1 << 24);
        if vertices != 0 && u64::from(vertices) * u64::from(instances) > 1 << 26 {
            instances = (1 << 26) / vertices;
        }
        let mut groups = mesh::groups(ml, vertices);
        if groups > MAX_GROUPS
            || instances > MAX_GROUPS
            || u64::from(groups) * u64::from(instances) > MAX_TOTAL_GROUPS
        {
            groups = 0;
        }
        MeshParams {
            vertices,
            base: rec[base],
            first_instance: rec[base + 1],
            launch: (groups, if groups == 0 { 0 } else { instances }),
        }
    }

    /// The 6-dword parameter block of indirect-buffer mesh modules ([vertices, base, index
    /// size, index address lo/hi (patched at device time), first instance]).
    #[must_use]
    pub fn block(&self, elem: u32) -> [u32; 6] {
        [self.vertices, self.base, elem, 0, 0, self.first_instance]
    }
}

/// Byte offset of the index address inside a [`MeshParams::block`].
pub const MESH_BLOCK_INDEX_ADDRESS: usize = 12;

/// Reads a CPU-checkable indirect mesh record. `written_earlier`: an earlier op of the frame
/// writes the record's range (then only the GPU guard may read it: refused here).
pub fn mesh_indirect_record(
    mem: &dyn GuestRead,
    address: u64,
    indexed: bool,
    written_earlier: bool,
) -> Result<[u32; 5], LowerError> {
    let len = if indexed { 20 } else { 16 };
    let mut raw = [0u8; 20];
    if !mem.read(address, &mut raw[..len]) {
        return Err(LowerError::Memory(format!(
            "indirect mesh record at {address:#x} unreadable"
        )));
    }
    if written_earlier {
        return Err(LowerError::Cap(format!(
            "indirect mesh record at {address:#x} is written by an earlier op (GPU-written: guard path only)"
        )));
    }
    let w =
        |i: usize| u32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]);
    Ok([w(0), w(1), w(2), w(3), w(4)])
}

/// Copies guest index data in whole dwords (mesh shaders read indices by device address):
/// returns the arena offset of `address`.
pub fn mesh_indices(
    arena: &mut Arena,
    mem: &dyn GuestRead,
    address: u64,
    count: u32,
    elem: u32,
) -> Result<u64, LowerError> {
    let bytes = u64::from(count)
        .checked_mul(u64::from(elem))
        .filter(|&b| b <= MAX_BUFFER)
        .ok_or_else(|| cap(format!("mesh index range of {count} indices over the cap")))?;
    let begin = address & !3;
    let end = address
        .checked_add(bytes)
        .and_then(|x| x.checked_add(3))
        .ok_or_else(|| LowerError::Memory(format!("mesh index range {address:#x} overflows")))?
        & !3;
    let n = (end - begin).max(4);
    if mem.readable_len(begin, n) < n {
        return Err(LowerError::Memory(format!(
            "mesh index buffer {address:#x}+{n:#x} unreadable"
        )));
    }
    let (off, _, _) = arena.guest(begin, n, &mut |a, o| mem.read(a, o));
    Ok(off + (address & 3))
}

/// First vertex / instance of direct draws (renderDraw.cpp `ResolveDrawOffsets`):
/// GE_INDX_OFFSET, or with a rewritten vertex fetch the VS's vertex/instance offset SGPRs from
/// its user data.
#[must_use]
pub fn draw_offsets(
    index_offset: u32,
    dynamic_fetch: bool,
    vs: Option<&BindFacts>,
    user_data: &[u32],
) -> (i32, u32) {
    let mut vertex = index_offset as i32;
    let mut instance = 0;
    let Some(m) = vs.filter(|_| dynamic_fetch) else {
        return (vertex, instance);
    };
    let ud = |sgpr: i32| -> Option<u32> {
        let i = u32::try_from(sgpr).ok()?.checked_sub(m.user_data_base)?;
        user_data.get(i as usize).copied()
    };
    if index_offset == 0
        && let Some(v) = ud(m.vertex_offset_sgpr)
    {
        vertex = v as i32;
    }
    if let Some(v) = ud(m.instance_offset_sgpr) {
        instance = v;
    }
    (vertex, instance)
}

/// Copies a draw's guest indices into the arena (8-bit indices widened to 16 bits) and checks
/// on the CPU that no index fetches a vertex beyond its binding's guest range. Returns (arena
/// offset, index size).
pub fn indices(
    arena: &mut Arena,
    mem: &dyn GuestRead,
    address: u64,
    count: u32,
    index_type: u32,
    vi: &VertexInputState,
    vertex_bytes: &[u64],
) -> Result<(u64, u8), LowerError> {
    if count > MAX_VERTICES {
        return Err(cap(format!("{count} indices over the cap")));
    }
    let elem = index_elem(index_type) as usize;
    let mut raw = vec![0u8; count as usize * elem];
    if !mem.read(address, &mut raw) {
        return Err(LowerError::Memory(format!(
            "index buffer {address:#x}+{:#x} unreadable",
            raw.len()
        )));
    }
    let (restart, max) = match elem {
        4 => (
            u32::MAX,
            raw.chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .filter(|&v| v != u32::MAX)
                .max(),
        ),
        2 => (
            0xffff,
            raw.chunks_exact(2)
                .map(|c| u32::from(u16::from_le_bytes([c[0], c[1]])))
                .filter(|&v| v != 0xffff)
                .max(),
        ),
        _ => (
            0xff,
            raw.iter()
                .map(|&b| u32::from(b))
                .filter(|&v| v != 0xff)
                .max(),
        ),
    };
    let _ = restart;
    let max = max.unwrap_or(0);
    for (b, (vb, &bytes)) in vi
        .bindings
        .iter()
        .zip(vertex_bytes)
        .take(vi.binding_count as usize)
        .enumerate()
    {
        if vb.instance || vb.stride == 0 {
            continue;
        }
        let need = (u64::from(max) + 1) * u64::from(vb.stride);
        if need > bytes + 64 {
            return Err(cap(format!(
                "index {max} reads vertex binding {b} past its {bytes} bytes (stride {})",
                vb.stride
            )));
        }
    }
    if elem == 1 {
        let (off, dst) = arena.put_zeroed(raw.len() * 2);
        for (d, &v) in dst.chunks_exact_mut(2).zip(&raw) {
            d.copy_from_slice(&u16::from(v).to_le_bytes());
        }
        Ok((off, 2))
    } else {
        Ok((arena.put(&raw).0, elem as u8))
    }
}

/// An indirect record's bytes, copied into the arena (sharing the bytes of a buffer an earlier
/// op binds, so a producing op writes them on the GPU). Never validated from these CPU bytes:
/// the indirect guard clamps the record on the GPU. Returns the arena offset.
pub fn indirect_source(
    arena: &mut Arena,
    mem: &dyn GuestRead,
    address: u64,
    len: usize,
) -> Result<u64, LowerError> {
    if address % 4 != 0 {
        return Err(LowerError::Memory(format!(
            "indirect record at {address:#x} is not dword aligned"
        )));
    }
    let len = len.min(20) as u64;
    if mem.readable_len(address, len) < len {
        return Err(LowerError::Memory(format!(
            "indirect record at {address:#x} unreadable"
        )));
    }
    let (off, _, _) = arena.guest(address, len, &mut |a, o| mem.read(a, o));
    if off % 4 != 0 {
        return Err(LowerError::Memory(format!(
            "indirect record at {address:#x}: arena copy not dword aligned"
        )));
    }
    Ok(off)
}

/// An indirect record executed through the indirect guard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuardUse {
    pub slot: u32,
    /// The job (a mesh job's index address is relative to the arena until device time).
    pub job: GuardJob,
    /// Arena offset of the index data of an indexed mesh record.
    pub index_arena: Option<u64>,
    /// Guest range of the record (ordering against writers in the same pass).
    pub source: (u64, u64),
    /// Indirect-buffer mesh module: its parameter block is the slot's mesh parameters.
    pub mesh_params: bool,
    /// The record's guest words at lowering (zero past the record): what the guard reads
    /// unless a GPU op wrote the record after the CPU did (pre-submit log, `guard::predict`).
    pub guest_words: [u32; 5],
    /// The caller's tag of the op (0 until the caller sets it; pre-submit log).
    pub tag: u64,
}

/// The guest words of an indirect record of `len` bytes (at most 5 words; zero if unreadable).
fn guest_words(mem: &dyn GuestRead, address: u64, len: usize) -> [u32; 5] {
    let mut b = [0u8; 20];
    let n = len.min(20);
    if !mem.read(address, &mut b[..n]) {
        return [0; 5];
    }
    let mut w = [0u32; 5];
    for (d, c) in w.iter_mut().zip(b.chunks_exact(4)) {
        *d = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
    }
    w
}

impl GuardUse {
    /// The job with its device addresses filled in.
    #[must_use]
    pub fn job_at(&self, arena_address: u64) -> GuardJob {
        let mut job = self.job;
        if let (GuardJob::Mesh { index_address, .. }, Some(o)) = (&mut job, self.index_arena) {
            *index_address = arena_address + o;
        }
        job
    }
}

/// A guarded indirect dispatch.
pub fn dispatch_guard(
    arena: &mut Arena,
    mem: &dyn GuestRead,
    address: u64,
    slots: &mut u32,
) -> Result<GuardUse, LowerError> {
    let off = indirect_source(arena, mem, address, 12)?;
    let slot = *slots;
    *slots += 1;
    Ok(GuardUse {
        slot,
        job: GuardJob::Dispatch {
            source_word: (off / 4) as u32,
            max: [MAX_GROUPS_X, MAX_GROUPS, MAX_GROUPS],
            max_total: MAX_TOTAL_GROUPS as u32,
        },
        index_arena: None,
        source: (address, 12),
        mesh_params: false,
        guest_words: guest_words(mem, address, 12),
        tag: 0,
    })
}

/// A guarded indirect dispatch whose three argument words are THREAD counts
/// (DISPATCH_INITIATOR.USE_THREAD_DIMENSIONS): the guard turns them into the work groups
/// `ceil(threads / num_threads)` on the GPU, under the caps of [`check_dispatch`], and keeps
/// the counts as the thread extent of the slot (`guard::thread_extent_binding`). With the
/// group size not known (`num_threads` all zero) every thread is a group, as the readback path
/// launches them. No host wait: the words are whatever the GPU holds when the guard runs.
pub fn thread_dims_guard(
    arena: &mut Arena,
    mem: &dyn GuestRead,
    address: u64,
    num_threads: [u32; 3],
    slots: &mut u32,
) -> Result<GuardUse, LowerError> {
    let mut g = dispatch_guard(arena, mem, address, slots)?;
    if let GuardJob::Dispatch { source_word, max, max_total } = g.job {
        g.job = GuardJob::ThreadDims {
            source_word,
            group_size: num_threads,
            max,
            max_total,
        };
    }
    Ok(g)
}

/// A guarded indirect (indexed) draw. `capacity`: vertices (or indices) addressable by the bound
/// buffers; `instance_capacity`: instances.
#[allow(clippy::too_many_arguments)]
pub fn draw_guard(
    arena: &mut Arena,
    mem: &dyn GuestRead,
    address: u64,
    indexed: bool,
    capacity: u32,
    instance_capacity: u32,
    slots: &mut u32,
) -> Result<GuardUse, LowerError> {
    let len = if indexed { 20 } else { 16 };
    let off = indirect_source(arena, mem, address, len)?;
    let slot = *slots;
    *slots += 1;
    Ok(GuardUse {
        slot,
        job: GuardJob::Draw {
            source_word: (off / 4) as u32,
            indexed,
            capacity,
            max_count: MAX_VERTICES,
            max_instances: MAX_INSTANCES,
            max_total: MAX_TOTAL_ELEMENTS,
            instance_capacity,
        },
        index_arena: None,
        source: (address, len as u64),
        mesh_params: false,
        guest_words: guest_words(mem, address, len),
        tag: 0,
    })
}

/// Input vertices one mesh work group consumes (renderDraw.cpp MeshTaskParams::group_step:
/// `primitives_per_group * InputPrimitiveStep()`). The guard computes a record's groups as
/// `(vertices - primitive_size) / group_step + 1`, which equals [`mesh::groups`].
#[must_use]
pub fn mesh_group_step(ml: &MeshLaunch) -> u32 {
    ml.primitives_per_group
        .saturating_mul(mesh::input_primitive_step(ml))
        .max(1)
}

/// An indirect mesh record of an indirect-buffer mesh module: launch and parameters from the
/// guard (task-less prepass). `index`: (index base, index buffer size in indices, index bytes);
/// the whole index buffer goes into the arena.
pub fn mesh_guard(
    arena: &mut Arena,
    mem: &dyn GuestRead,
    ml: &MeshLaunch,
    address: u64,
    index: Option<(u64, u32, u32)>,
    slots: &mut u32,
) -> Result<GuardUse, LowerError> {
    if ml.primitives_per_group == 0 {
        // renderDraw.cpp ExecutePreparedDraw: "unsupported mesh draw" (the reference exits).
        return Err(cap("indirect mesh draw without primitives per group".into()));
    }
    let len = if index.is_some() { 20 } else { 16 };
    let off = indirect_source(arena, mem, address, len)?;
    let (index_limit, index_size, index_arena) = match index {
        Some((base, size, e)) => {
            let o = mesh_indices(arena, mem, base, size, e)?;
            (size, e, Some(o))
        }
        None => (0, 0, None),
    };
    let slot = *slots;
    *slots += 1;
    Ok(GuardUse {
        slot,
        job: GuardJob::Mesh {
            source_word: (off / 4) as u32,
            index_limit,
            index_size,
            primitive_size: mesh::input_primitive_size(ml),
            group_step: mesh_group_step(ml),
            max_groups: MAX_GROUPS,
            max_instances: MAX_GROUPS,
            max_total: MAX_TOTAL_GROUPS as u32,
            index_address: 0,
        },
        index_arena,
        source: (address, len as u64),
        mesh_params: true,
        guest_words: guest_words(mem, address, len),
        tag: 0,
    })
}

/// (vertices, instances) addressable by the bound vertex buffers (`u32::MAX`: no limit).
#[must_use]
pub fn vertex_capacities(vi: &VertexInputState, bytes: &[u64]) -> (u32, u32) {
    let (mut v, mut i) = (u32::MAX, u32::MAX);
    for (b, &n) in vi
        .bindings
        .iter()
        .zip(bytes)
        .take(vi.binding_count as usize)
    {
        if b.stride == 0 {
            continue;
        }
        let c = u32::try_from(n / u64::from(b.stride)).unwrap_or(u32::MAX);
        if b.instance {
            i = i.min(c);
        } else {
            v = v.min(c);
        }
    }
    (v, i)
}

/// Depth-block facts of a draw the reference turns into clears (registers of the draw's state
/// snapshot: DB_RENDER_CONTROL, DB_DEPTH_CLEAR / DB_STENCIL_CLEAR, DB_Z_INFO / DB_STENCIL_INFO,
/// DB_HTILE_DATA_BASE(_HI), DB_Z/STENCIL_READ_BASE(_HI)). Raw register values; decoded by the
/// methods below exactly as the harness did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DbRegs {
    pub render_control: u32,
    pub stencil_clear: u32,
    pub depth_clear: u32,
    pub z_info: u32,
    pub stencil_info: u32,
    pub htile_base: u32,
    pub htile_base_hi: u32,
    pub z_read_base: u32,
    pub z_read_base_hi: u32,
    pub stencil_read_base: u32,
    pub stencil_read_base_hi: u32,
}

/// Context register offsets of [`DbRegs`].
pub mod db_regs {
    pub const RENDER_CONTROL: u32 = 0x000;
    pub const HTILE_DATA_BASE: u32 = 0x005;
    pub const STENCIL_CLEAR: u32 = 0x00A;
    pub const DEPTH_CLEAR: u32 = 0x00B;
    pub const Z_INFO: u32 = 0x010;
    pub const STENCIL_INFO: u32 = 0x011;
    pub const Z_READ_BASE: u32 = 0x012;
    pub const STENCIL_READ_BASE: u32 = 0x013;
    pub const Z_READ_BASE_HI: u32 = 0x01A;
    pub const STENCIL_READ_BASE_HI: u32 = 0x01B;
    pub const HTILE_DATA_BASE_HI: u32 = 0x01E;
}

impl DbRegs {
    /// From a context-register reader (`cx(offset)`).
    pub fn from_cx(cx: impl Fn(u32) -> u32) -> Self {
        use db_regs as r;
        DbRegs {
            render_control: cx(r::RENDER_CONTROL),
            stencil_clear: cx(r::STENCIL_CLEAR),
            depth_clear: cx(r::DEPTH_CLEAR),
            z_info: cx(r::Z_INFO),
            stencil_info: cx(r::STENCIL_INFO),
            htile_base: cx(r::HTILE_DATA_BASE),
            htile_base_hi: cx(r::HTILE_DATA_BASE_HI),
            z_read_base: cx(r::Z_READ_BASE),
            z_read_base_hi: cx(r::Z_READ_BASE_HI),
            stencil_read_base: cx(r::STENCIL_READ_BASE),
            stencil_read_base_hi: cx(r::STENCIL_READ_BASE_HI),
        }
    }

    /// DB_RENDER_CONTROL bits 0/1 (depth/stencil clear enable): (aspects, depth, stencil). The
    /// reference turns such a draw's attachment load into a clear (renderDraw.cpp:563-633).
    #[must_use]
    pub fn clear(&self) -> Option<(u8, f32, u32)> {
        let mut a = 0u8;
        if self.render_control & 1 != 0 {
            a |= crate::aspect::DEPTH;
        }
        if self.render_control & 2 != 0 {
            a |= crate::aspect::STENCIL;
        }
        (a != 0).then(|| self.values()).map(|(d, s)| (a, d, s))
    }

    /// (DB_DEPTH_CLEAR as float, DB_STENCIL_CLEAR & 0xff).
    #[must_use]
    pub fn values(&self) -> (f32, u32) {
        (f32::from_bits(self.depth_clear), self.stencil_clear & 0xff)
    }

    /// HTile (address, stencil compressed) when DB_Z_INFO bit 29 is set.
    #[must_use]
    pub fn htile(&self) -> Option<(u64, bool)> {
        (self.z_info & (1 << 29) != 0).then(|| {
            (
                (u64::from(self.htile_base) << 8) | (u64::from(self.htile_base_hi & 0xff) << 40),
                self.stencil_info & (1 << 29) == 0,
            )
        })
    }

    /// Guest bases of the depth and stencil planes.
    #[must_use]
    pub fn planes(&self) -> (u64, u64) {
        (
            (u64::from(self.z_read_base) << 8) | (u64::from(self.z_read_base_hi & 0xff) << 40),
            (u64::from(self.stencil_read_base) << 8)
                | (u64::from(self.stencil_read_base_hi & 0xff) << 40),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caps_refuse_huge_counts() {
        assert!(
            check_draw(&DrawArgs::Direct {
                vertex_count: MAX_VERTICES + 1,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0
            })
            .is_err()
        );
        assert!(check_dispatch(&[1, 1, 1]).is_ok());
        assert!(check_dispatch(&[MAX_GROUPS_X, 2, 1]).is_err());
        assert!(check_dispatch(&[u32::MAX, u32::MAX, u32::MAX]).is_err(), "no overflow");
        assert!(
            check_draw(&DrawArgs::Mesh {
                x: 1 << 12,
                y: 1 << 11,
                z: 1
            })
            .is_err()
        );
    }

    #[test]
    fn mesh_groups_and_params() {
        let ml = MeshLaunch {
            input_primitive: 4,
            primitives_per_group: 64,
            ..Default::default()
        };
        assert_eq!(mesh::groups(&ml, 3), 1);
        assert_eq!(mesh::groups(&ml, 3 * 64), 1);
        assert_eq!(mesh::groups(&ml, 3 * 65), 2);
        let p = MeshParams::from_record(&ml, &[300, 2, 7, 9, 0], false, 0);
        assert_eq!(p.launch, (2, 2));
        assert_eq!((p.base, p.first_instance), (7, 9));
        // Indexed: the count is limited by the index buffer from the first index.
        let p = MeshParams::from_record(&ml, &[300, 1, 250, 4, 5], true, 256);
        assert_eq!(p.vertices, 6);
        assert_eq!((p.base, p.first_instance), (4, 5));
    }

    #[test]
    fn mesh_guard_group_step_matches_cpu_groups() {
        // The guard's formula (indirect_guard.comp / gpu_mesh_indirect_prepass.comp) with the job's
        // group step must launch exactly the groups the CPU path launches.
        let guard_groups = |ml: &MeshLaunch, v: u32| {
            let size = mesh::input_primitive_size(ml);
            if v < size { 0 } else { (v - size) / mesh_group_step(ml) + 1 }
        };
        for (prim, ppg) in [(4u32, 64u32), (4, 1), (6, 32), (5, 7), (2, 128), (1, 64)] {
            let ml = MeshLaunch {
                input_primitive: prim,
                primitives_per_group: ppg,
                ..Default::default()
            };
            for v in [0u32, 1, 2, 3, 4, 63, 64, 191, 192, 193, 1000, 65_536, 1 << 24] {
                assert_eq!(guard_groups(&ml, v), mesh::groups(&ml, v), "prim {prim} ppg {ppg} v {v}");
            }
        }
        let mut a = Arena::new(16);
        let mut slots = 0;
        let ml = MeshLaunch {
            input_primitive: 4,
            primitives_per_group: 64,
            ..Default::default()
        };
        let g = mesh_guard(&mut a, &Mem, &ml, 0x1000, None, &mut slots).unwrap();
        assert!(matches!(g.job, GuardJob::Mesh { group_step: 192, primitive_size: 3, .. }));
        let none = MeshLaunch {
            primitives_per_group: 0,
            ..ml
        };
        assert!(mesh_guard(&mut a, &Mem, &none, 0x1000, None, &mut slots).is_err());
    }

    /// A task-stage mesh draw: one task workgroup (no CPU launch to cap), its push words name
    /// the guard slot's mesh parameters (the payload, dwords 0..1) and launch (dwords 2..3).
    #[test]
    fn task_draw_push_words_name_the_guard_slot() {
        assert!(check_draw(&DrawArgs::MeshTask { res: 7, offset: 96 }).is_ok());
        let slot = 0x1_2345_6780u64;
        let w = task_words(slot);
        let p = u64::from(w[0]) | (u64::from(w[1]) << 32);
        let l = u64::from(w[2]) | (u64::from(w[3]) << 32);
        assert_eq!(p, slot + crate::guard::MESH_PARAMS_OFFSET);
        assert_eq!(l, slot);
        assert_eq!(w[4], 0);
        // The parameters lie in the slot: 6 words from MESH_PARAMS_OFFSET.
        assert!(crate::guard::MESH_PARAMS_OFFSET + 24 <= crate::guard::SLOT_BYTES);
    }

    #[test]
    fn db_regs_decode() {
        let r = DbRegs {
            render_control: 3,
            depth_clear: 1.0f32.to_bits(),
            stencil_clear: 0x1ff,
            z_info: 1 << 29,
            htile_base: 0x10,
            htile_base_hi: 1,
            ..Default::default()
        };
        assert_eq!(
            r.clear(),
            Some((crate::aspect::DEPTH | crate::aspect::STENCIL, 1.0, 0xff))
        );
        assert_eq!(r.htile(), Some(((0x10 << 8) | (1 << 40), true)));
    }

    struct Mem;
    impl GuestRead for Mem {
        fn read(&self, addr: u64, out: &mut [u8]) -> bool {
            out.fill(0);
            if !out.is_empty() {
                out[0] = 9;
            }
            addr >= 0x1000
        }
    }

    #[test]
    fn indices_check_vertex_range_and_widen() {
        let mut vi = VertexInputState {
            binding_count: 1,
            ..Default::default()
        };
        vi.bindings[0].stride = 16;
        let mut a = Arena::new(16);
        // 8-bit indices (type 2): max index 9 needs 160 bytes.
        let (off, size) = indices(&mut a, &Mem, 0x1000, 4, 2, &vi, &[160]).unwrap();
        assert_eq!(size, 2);
        assert_eq!(&a.bytes[off as usize..off as usize + 4], &[9, 0, 0, 0]);
        assert!(indices(&mut a, &Mem, 0x1000, 4, 2, &vi, &[32]).is_err());
    }
}
