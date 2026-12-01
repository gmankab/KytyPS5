//! Raw FFI bindings to the shader translator's C interface (`kyty_shader.h`, ABI 1.0).
//!
//! Hand-written from the header (no bindgen, so the crate builds without libclang). Layouts are
//! `#[repr(C)]` mirrors of the header's structs; `tests` checks their sizes against the C layout
//! rules. The header documents every function: thread safety, guest-memory assumptions, error
//! behaviour. Read it before calling anything here; the safe wrapper is `psvi-shader`.
//!
//! Linking: the build script links the static bundle from `KYTY_SHADER_LIB_DIR`. Without it the
//! crate is a STUB: [`AVAILABLE`] is false and every function returns
//! [`KYTY_SHADER_ERROR_UNSUPPORTED`] (or a null/zero value), so dependants compile and their tests
//! can skip with a clear message.
//!
//! Process-global state of the library (the one sanctioned exception to "no global state" in the
//! workspace, owned by the C library, not by us): the walker guard table and callbacks, the walker
//! value-capture switch, the ballot-guard default, environment code-generation switches, the
//! branch-word registry, the optional fault handler. See the header's top comment.
#![allow(non_camel_case_types)]
#![allow(clippy::missing_safety_doc)]

use core::ffi::{c_char, c_int, c_void};

/// True when the real library is linked, false in stub mode.
#[cfg(not(kyty_shader_stub))]
pub const AVAILABLE: bool = true;
/// True when the real library is linked, false in stub mode.
#[cfg(kyty_shader_stub)]
pub const AVAILABLE: bool = false;

pub const KYTY_SHADER_ABI_MAJOR: u32 = 1;
pub const KYTY_SHADER_ABI_MINOR: u32 = 3;
/// Bit 31 of `kyty_shader_image_heap_request::root_key`: the key is valid (ABI 1.1).
pub const KYTY_SHADER_HEAP_ROOT_VALID: u32 = 1 << 31;
pub const KYTY_SHADER_ABI_VERSION: u32 = (KYTY_SHADER_ABI_MAJOR << 16) | KYTY_SHADER_ABI_MINOR;

/// `kyty_shader_status` (C enum, int-sized).
pub type kyty_shader_status = c_int;
pub const KYTY_SHADER_OK: kyty_shader_status = 0;
pub const KYTY_SHADER_ERROR_INVALID_ARGUMENT: kyty_shader_status = 1;
pub const KYTY_SHADER_ERROR_ABI: kyty_shader_status = 2;
pub const KYTY_SHADER_ERROR_TRANSLATOR_FATAL: kyty_shader_status = 3;
pub const KYTY_SHADER_ERROR_WALK_FAILED: kyty_shader_status = 4;
pub const KYTY_SHADER_ERROR_DECODE: kyty_shader_status = 5;
pub const KYTY_SHADER_ERROR_IO: kyty_shader_status = 6;
pub const KYTY_SHADER_ERROR_NOT_FOUND: kyty_shader_status = 7;
pub const KYTY_SHADER_ERROR_UNSUPPORTED: kyty_shader_status = 8;
pub const KYTY_SHADER_ERROR_INPUT_LAYOUT: kyty_shader_status = 9;
/// ABI 1.6: another writer holds the store (its `<file>.lock`).
pub const KYTY_SHADER_ERROR_BUSY: kyty_shader_status = 10;

pub const KYTY_SHADER_ERROR_MESSAGE_SIZE: usize = 512;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct kyty_shader_error {
    pub code: i32,
    pub message: [c_char; KYTY_SHADER_ERROR_MESSAGE_SIZE],
}
impl Default for kyty_shader_error {
    fn default() -> Self {
        Self {
            code: 0,
            message: [0; KYTY_SHADER_ERROR_MESSAGE_SIZE],
        }
    }
}

pub const KYTY_SHADER_CAP_TRANSLATE: u64 = 1 << 0;
pub const KYTY_SHADER_CAP_EMIT: u64 = 1 << 1;
pub const KYTY_SHADER_CAP_WALK: u64 = 1 << 2;
pub const KYTY_SHADER_CAP_STORE_READER: u64 = 1 << 3;
pub const KYTY_SHADER_CAP_RECIPES_READER: u64 = 1 << 4;
pub const KYTY_SHADER_CAP_FAULT_HANDLER: u64 = 1 << 5;
/// ABI 1.6: `kyty_shader_store_writer_open` and friends.
pub const KYTY_SHADER_CAP_STORE_WRITER: u64 = 1 << 6;
/// ABI 1.7: `kyty_shader_vertex_input_info` / `kyty_shader_pixel_input_info`.
pub const KYTY_SHADER_CAP_GRAPHICS_INPUT_INFO: u64 = 1 << 7;
/// ABI 1.8: `kyty_shader_set_walk_loop_iteration_limit_default` and its getters.
pub const KYTY_SHADER_CAP_WALK_LOOP_LIMIT: u64 = 1 << 8;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct kyty_shader_version_info {
    pub struct_size: u32,
    pub abi_version: u32,
    pub capabilities: u64,
    pub store_format_version: u64,
    pub vertex_input_info_size: u32,
    pub pixel_input_info_size: u32,
    pub compute_input_info_size: u32,
    pub reserved0: u32,
    pub build_label: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct kyty_shader_init_options {
    pub struct_size: u32,
    pub ballot_guards_default: u8,
    pub quiet_log: u8,
    pub reserved: [u8; 2],
}

pub const KYTY_SHADER_FLOAT_MIN_MAX_CASCADE: u8 = 0;
pub const KYTY_SHADER_FLOAT_MIN_MAX_OTHER_NAN_SELECT: u8 = 1;
pub const KYTY_SHADER_FLOAT_MIN_MAX_EXACT: u8 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct kyty_shader_host_profile {
    pub struct_size: u32,
    pub maintenance8: u8,
    pub float_min_max: u8,
    pub robust_buffer_access: u8,
    pub r8_srgb_views: u8,
    pub r8g8_srgb_views: u8,
    pub relaxed_float: u8,
    pub ray_query: u8,
    pub compute_derivative_quads: u8,
    pub compute_derivative_linear: u8,
    pub lds_lane_sync: u8,
    pub reserved: [u8; 2],
    pub device_clock_period_ps: u32,
    pub image_heap_capacity: u32,
}

pub type kyty_shader_stage = u32;
pub const KYTY_SHADER_STAGE_UNKNOWN: u32 = 0;
pub const KYTY_SHADER_STAGE_VERTEX: u32 = 1;
pub const KYTY_SHADER_STAGE_PIXEL: u32 = 2;
pub const KYTY_SHADER_STAGE_COMPUTE: u32 = 3;
pub const KYTY_SHADER_STAGE_MESH: u32 = 4;
pub const KYTY_SHADER_STAGE_LOCAL: u32 = 5;
pub const KYTY_SHADER_STAGE_TESSELLATION_CONTROL: u32 = 6;
pub const KYTY_SHADER_STAGE_TESSELLATION_EVALUATION: u32 = 7;

/// Opaque handles.
#[repr(C)]
pub struct kyty_shader_blob {
    _p: [u8; 0],
}
#[repr(C)]
pub struct kyty_shader_program {
    _p: [u8; 0],
}
#[repr(C)]
pub struct kyty_shader_plan {
    _p: [u8; 0],
}
#[repr(C)]
pub struct kyty_shader_walk_scratch {
    _p: [u8; 0],
}
#[repr(C)]
pub struct kyty_shader_module {
    _p: [u8; 0],
}
#[repr(C)]
pub struct kyty_shader_store {
    _p: [u8; 0],
}
#[repr(C)]
pub struct kyty_shader_recipes {
    _p: [u8; 0],
}
/// ABI 1.6: appends module records to a shader store.
#[repr(C)]
pub struct kyty_shader_store_writer {
    _p: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct kyty_shader_program_key {
    pub stage: u32,
    pub user_data_count: u32,
    pub hash: u64,
    pub static_state: *const u32,
    pub static_state_count: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct kyty_shader_translate_input {
    pub struct_size: u32,
    pub stage: u32,
    pub code: *const u32,
    pub code_dwords: u32,
    pub back_code_dwords: u32,
    pub back_code: *const u32,
    pub input_info: *const c_void,
    pub input_info_size: u32,
    pub user_data_count: u32,
    pub user_data: *const u32,
    pub user_data_base: u32,
    pub wave_size: u32,
    pub shader_hash: u64,
    pub static_state: *const u32,
    pub static_state_count: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct kyty_shader_plan_info {
    pub struct_size: u32,
    pub stage: u32,
    pub shader_hash: u64,
    pub user_data_base: u32,
    pub user_data_count: u32,
    pub walker_user_data: u32,
    pub srt_read_count: u32,
    pub buffer_count: u32,
    pub image_count: u32,
    pub sampler_count: u32,
    pub descriptor_source_count: u32,
    pub has_walker: u8,
    pub srt_plan_complete: u8,
    pub resource_tracking_complete: u8,
    pub uses_image_heap: u8,
    pub uses_heap_rows: u8,
    pub reserved: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct kyty_shader_descriptor {
    pub dwords: [u32; 8],
    pub dword_count: u32,
}

pub type kyty_shader_read_fn = Option<
    unsafe extern "C" fn(user: *mut c_void, address: u64, values: *mut u32, count: u32) -> c_int,
>;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct kyty_shader_image_heap_request {
    pub base: u64,
    pub size: u64,
    pub step: u64,
    pub first: u64,
    pub count: u64,
    pub root_image: u32,
    /// ABI 1.1: the root as heap views key it (see `KYTY_SHADER_HEAP_ROOT_VALID`).
    pub root_key: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct kyty_shader_image_heap_view {
    pub slots: u64,
    pub slot_count: u32,
    pub kind_count: u32,
    pub kinds: *const kyty_shader_descriptor,
}

pub type kyty_shader_image_heap_fn = Option<
    unsafe extern "C" fn(
        user: *mut c_void,
        request: *const kyty_shader_image_heap_request,
        view: *mut kyty_shader_image_heap_view,
    ) -> c_int,
>;
pub type kyty_shader_heap_rows_fn = Option<
    unsafe extern "C" fn(
        user: *mut c_void,
        shader: u64,
        source: u32,
        count: u64,
        first: *mut u32,
        rows: *mut *const u32,
        row_count: *mut u32,
    ) -> c_int,
>;
pub type kyty_shader_heap_row_reject_fn = Option<
    unsafe extern "C" fn(
        user: *mut c_void,
        shader: u64,
        source: u32,
        row: u32,
        value: *const kyty_shader_descriptor,
        reason: *const c_char,
        reason_size: usize,
    ),
>;

pub const KYTY_SHADER_WALK_DIRECT_TABLE_READS: u32 = 1 << 0;
pub const KYTY_SHADER_WALK_CAPTURE_SPECIALIZATION_READS: u32 = 1 << 1;
pub const KYTY_SHADER_WALK_SPECULATIVE: u32 = 1 << 2;
/// ABI 1.2: leave `walker_loads` empty (the count is still set).
pub const KYTY_SHADER_WALK_SKIP_LOADS: u32 = 1 << 3;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct kyty_shader_walk_input {
    pub struct_size: u32,
    pub flags: u32,
    pub user_data: *const u32,
    pub user_data_count: u32,
    pub reserved0: u32,
    pub shader_base: u64,
    pub memory_user: *mut c_void,
    pub read_memory: kyty_shader_read_fn,
    pub workgroup_counts: *const u32,
    pub indirect_args_address: u64,
    pub image_heap_user: *mut c_void,
    pub image_heap: kyty_shader_image_heap_fn,
    pub heap_rows_user: *mut c_void,
    pub heap_rows: kyty_shader_heap_rows_fn,
    pub heap_row_reject: kyty_shader_heap_row_reject_fn,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct kyty_shader_indirect_table {
    pub root_resource: u32,
    pub header_word: u32,
    pub entries: *const kyty_shader_descriptor,
    pub entry_count: u32,
    pub class_index_count: u32,
    pub class_index: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct kyty_shader_uniform_fill {
    pub kind: u32,
    pub resource: u32,
    pub group_stride: [u32; 3],
    pub words: u32,
    pub value: u32,
    pub bounded_elements: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct kyty_shader_gpu_forward {
    pub word: u32,
    pub reserved: u32,
    pub address: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct kyty_shader_walk_output {
    pub buffers: *const kyty_shader_descriptor,
    pub images: *const kyty_shader_descriptor,
    pub samplers: *const kyty_shader_descriptor,
    pub buffer_count: u32,
    pub image_count: u32,
    pub sampler_count: u32,
    pub flattened_srt_count: u32,
    pub flattened_srt: *const u32,
    pub indirect_tables: *const kyty_shader_indirect_table,
    pub indirect_table_count: u32,
    pub specialization_read_count: u32,
    pub specialization_reads: *const u64,
    pub gpu_forward: *const kyty_shader_gpu_forward,
    pub gpu_forward_count: u32,
    pub branch_union: u32,
    pub uniform_fill: kyty_shader_uniform_fill,
    pub specialization: *const u8,
    pub specialization_size: usize,
    pub specialization_hash: u64,
    pub walker_loads: *const u64,
    pub walker_load_count: u32,
    pub reserved: u32,
}

pub type kyty_shader_guard_load_fn =
    Option<unsafe extern "C" fn(address: u64, value: *mut u32) -> c_int>;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct kyty_shader_push_window {
    pub begin: u32,
    pub end: u32,
}

pub const KYTY_SHADER_BINDING_KIND_COUNT: usize = 58;
pub const KYTY_SHADER_NO_START: u32 = 0xffff_ffff;

pub const KYTY_SHADER_INFO_HAS_BITWISE_XOR: u64 = 1 << 0;
pub const KYTY_SHADER_INFO_USES_DMA: u64 = 1 << 1;
pub const KYTY_SHADER_INFO_USES_HEAP_ROWS: u64 = 1 << 2;
pub const KYTY_SHADER_INFO_USES_SWIZZLE: u64 = 1 << 3;
pub const KYTY_SHADER_INFO_USES_LDS: u64 = 1 << 4;
pub const KYTY_SHADER_INFO_USES_GDS: u64 = 1 << 5;
pub const KYTY_SHADER_INFO_USES_FLATTENED_SRT: u64 = 1 << 6;
pub const KYTY_SHADER_INFO_USES_IMAGE_HEAP: u64 = 1 << 7;
pub const KYTY_SHADER_INFO_USES_DEVICE_ADDRESS: u64 = 1 << 8;
pub const KYTY_SHADER_INFO_USES_DISPATCH_THREADS: u64 = 1 << 9;
pub const KYTY_SHADER_INFO_BVH: u64 = 1 << 10;
pub const KYTY_SHADER_INFO_BVH8: u64 = 1 << 11;
pub const KYTY_SHADER_INFO_BVH_STACK: u64 = 1 << 12;
pub const KYTY_SHADER_INFO_RAY_QUERY: u64 = 1 << 13;
pub const KYTY_SHADER_INFO_SUBGROUP_BALLOT: u64 = 1 << 14;
pub const KYTY_SHADER_INFO_SUBGROUP_VOTE: u64 = 1 << 15;
pub const KYTY_SHADER_INFO_SUBGROUP_BARRIER: u64 = 1 << 16;
pub const KYTY_SHADER_INFO_SUBGROUP_SHUFFLE: u64 = 1 << 17;
pub const KYTY_SHADER_INFO_SUBGROUP_ARITHMETIC: u64 = 1 << 18;
pub const KYTY_SHADER_INFO_SUBGROUP_LOCAL_INVOCATION_ID: u64 = 1 << 19;
pub const KYTY_SHADER_INFO_HELPER_INVOCATION: u64 = 1 << 20;
pub const KYTY_SHADER_INFO_COMPUTE_DERIVATIVES: u64 = 1 << 21;
pub const KYTY_SHADER_INFO_IMAGE_GATHER_EXTENDED: u64 = 1 << 22;
pub const KYTY_SHADER_INFO_FUNCTION_LDS: u64 = 1 << 23;
pub const KYTY_SHADER_INFO_FUNCTION_SCRATCH: u64 = 1 << 24;
pub const KYTY_SHADER_INFO_PIXEL_VALID_MASK: u64 = 1 << 25;
pub const KYTY_SHADER_INFO_BUFFER_INT64_ATOMICS: u64 = 1 << 26;
pub const KYTY_SHADER_INFO_BUFFER_U8: u64 = 1 << 27;
pub const KYTY_SHADER_INFO_BUFFER_U16: u64 = 1 << 28;
pub const KYTY_SHADER_INFO_SHARED_INT64_ATOMICS: u64 = 1 << 29;
pub const KYTY_SHADER_INFO_COHERENT_BUFFERS: u64 = 1 << 30;
pub const KYTY_SHADER_INFO_FLOAT64: u64 = 1 << 31;
pub const KYTY_SHADER_INFO_READS_QUEUE_ID: u64 = 1 << 32;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct kyty_shader_module_info {
    pub struct_size: u32,
    pub stage: u32,
    pub shader_hash: u64,
    pub module_id: u64,
    pub wave_size: u32,
    pub user_data_base: u32,
    pub param_export_mask: u32,
    pub has_address_writes: u8,
    pub mesh_task: u8,
    pub reserved0: [u8; 2],
    pub info_flags: u64,
    pub vertex_offset_sgpr: i32,
    pub instance_offset_sgpr: i32,
    pub vertex_fetch_components: [u8; 32],
    pub descriptor_counts: [u32; KYTY_SHADER_BINDING_KIND_COUNT],
    pub descriptor_mask: u64,
    pub push_data_start_dword: u32,
    pub dispatch_thread_dword: u32,
    pub ray_query_dword: u32,
    pub memory_offset_dword: u32,
    pub memory_size_dword: u32,
    pub buffer_stride_dword: u32,
    pub shader_data_dwords: u32,
    pub buffer_count: u32,
    pub image_count: u32,
    pub sampler_count: u32,
    pub sampled_pair_count: u32,
    pub address_base_count: u32,
    pub user_address_base_count: u32,
    pub ray_query_tlas_count: u32,
    pub user_data_register_count: u32,
    pub input_count: u32,
    pub output_count: u32,
    pub rect_parameter_count: u32,
    pub reserved1: u32,
}

/// ABI 1.3: one stage output of a module (`IR::StageOutput`; `kind` = `IR::StageOutputKind`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct kyty_shader_stage_output {
    pub kind: u32,
    pub index: u32,
    pub location: u32,
}

pub const KYTY_SHADER_BUFFER_READ: u32 = 1 << 0;
pub const KYTY_SHADER_BUFFER_WRITTEN: u32 = 1 << 1;
pub const KYTY_SHADER_BUFFER_ATOMIC: u32 = 1 << 2;
pub const KYTY_SHADER_BUFFER_FORMATTED: u32 = 1 << 3;
pub const KYTY_SHADER_BUFFER_SCALAR: u32 = 1 << 4;
pub const KYTY_SHADER_BUFFER_LIVE: u32 = 1 << 5;
pub const KYTY_SHADER_BUFFER_RAW: u32 = 1 << 6;
pub const KYTY_SHADER_BUFFER_HEAP_ROWS: u32 = 1 << 7;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct kyty_shader_buffer_resource {
    pub source: u32,
    pub descriptor_index: u32,
    pub first_use_pc: u32,
    pub max_byte_extent: u32,
    pub packed_stride: u32,
    pub descriptor_format: u32,
    pub descriptor_swizzle: u32,
    pub flags: u32,
    pub indirect_root: u32,
    pub indirect_mapping_offset: u32,
    pub indirect_search_iterations: u32,
    pub indirect_resource_count: u32,
    pub indirect_resources: *const u32,
}

pub const KYTY_SHADER_IMAGE_READ: u32 = 1 << 0;
pub const KYTY_SHADER_IMAGE_WRITTEN: u32 = 1 << 1;
pub const KYTY_SHADER_IMAGE_ATOMIC: u32 = 1 << 2;
pub const KYTY_SHADER_IMAGE_ATOMIC64: u32 = 1 << 3;
pub const KYTY_SHADER_IMAGE_UNFILTERED_ACCESS_ONLY: u32 = 1 << 4;
pub const KYTY_SHADER_IMAGE_SAMPLE_ACCESS_ONLY: u32 = 1 << 5;
pub const KYTY_SHADER_IMAGE_DEPTH_COMPARE: u32 = 1 << 6;
pub const KYTY_SHADER_IMAGE_SKIP_DEGAMMA: u32 = 1 << 7;
pub const KYTY_SHADER_IMAGE_CUBE: u32 = 1 << 8;
pub const KYTY_SHADER_IMAGE_R128: u32 = 1 << 9;
pub const KYTY_SHADER_IMAGE_HEAP: u32 = 1 << 10;
pub const KYTY_SHADER_IMAGE_CLAMP_HALF_FLOAT: u32 = 1 << 11;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct kyty_shader_image_resource {
    pub source: u32,
    pub descriptor_index: u32,
    pub first_use_pc: u32,
    pub resource_class: u32,
    pub numeric_class: u32,
    pub dimension: u32,
    pub mip_mode: u32,
    pub mip_count: u32,
    pub conversion_format: u32,
    pub shader_swizzle: u32,
    pub srgb_decode: u32,
    pub flags: u32,
    pub binding_kind: u32,
    pub indirect_root: u32,
    pub indirect_mapping_offset: u32,
    pub indirect_search_iterations: u32,
    pub indirect_resource_count: u32,
    pub reserved: u32,
    pub indirect_resources: *const u32,
}

pub const KYTY_SHADER_SAMPLER_FORCE_POINT_FILTERING: u32 = 1 << 0;
pub const KYTY_SHADER_SAMPLER_DEPTH_COMPARE: u32 = 1 << 1;
pub const KYTY_SHADER_SAMPLER_INTEGER_BORDER: u32 = 1 << 2;
pub const KYTY_SHADER_SAMPLER_GATHER_LOD: u32 = 1 << 3;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct kyty_shader_sampler_resource {
    pub source: u32,
    pub first_use_pc: u32,
    pub snapshot_index: u32,
    pub flags: u32,
    pub indirect_root: u32,
    pub indirect_mapping_offset: u32,
    pub indirect_search_iterations: u32,
    pub indirect_resource_count: u32,
    pub indirect_resources: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct kyty_shader_sampled_pair {
    pub image: u32,
    pub sampler: u32,
    pub first_use_pc: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct kyty_shader_rect_parameter {
    pub input_location: u32,
    pub output_location: u32,
    pub flat: u8,
    pub reserved: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct kyty_shader_store_info {
    pub struct_size: u32,
    pub max_compute_shared_memory: u32,
    pub keyed_stamp: u64,
    pub profile: kyty_shader_host_profile,
    pub file_size: u64,
    pub valid_bytes: u64,
    pub record_count: u32,
    pub module_count: u32,
    pub pipeline_count: u32,
    pub layout_count: u32,
    pub failed_count: u32,
    pub reserved: u32,
}

pub const KYTY_SHADER_RECORD_MODULE: u32 = 0;
pub const KYTY_SHADER_RECORD_GRAPHICS_PIPELINE: u32 = 1;
pub const KYTY_SHADER_RECORD_TESSELLATION_LAYOUT: u32 = 2;
pub const KYTY_SHADER_RECORD_FAILED_PROGRAM: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct kyty_shader_store_record {
    pub type_: u32,
    pub spirv_words: u32,
    pub key: kyty_shader_program_key,
    pub module_id: u64,
    pub plan_size: u32,
    pub reserved: u32,
    pub pipeline_key: *const u8,
    pub pipeline_key_size: u32,
    pub reserved2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct kyty_shader_recipe {
    pub key: kyty_shader_program_key,
    pub wave_size: u32,
    pub user_data_base: u32,
    pub user_data: *const u32,
    pub user_data_count: u32,
    pub code_dwords: u32,
    pub code: *const u32,
    pub back_code: *const u32,
    pub back_code_dwords: u32,
    pub window: kyty_shader_push_window,
    pub specialization_size: u32,
    pub specialization: *const u8,
    pub module_id: u64,
    pub input_info: *const u8,
    pub input_info_size: u32,
    pub input_info_usable: u8,
    pub reserved: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct kyty_shader_recipes_info {
    pub struct_size: u32,
    pub code_count: u32,
    pub variant_count: u32,
    pub pipeline_count: u32,
    pub file_size: u64,
    pub valid_bytes: u64,
}

/// ABI 1.1: ShaderComputeInputInfo fields (`kyty_shader_compute_input_info`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct kyty_shader_compute_input_fields {
    pub struct_size: u32,
    pub threads_num: [u32; 3],
    pub lds_size_dwords: u32,
    pub scratch_size_dwords: u32,
    pub host_subgroup_size: u32,
    pub wave_size: u32,
    pub workgroup_counts: [u32; 3],
    pub reserved0: u32,
    pub indirect_args_address: u64,
    pub thread_ids_num: i32,
    pub workgroup_register: i32,
    pub async_compute: u8,
    pub float_mode: u8,
    pub group_id: [u8; 3],
    pub dispatch_thread_dimensions: u8,
    pub lds_storage: u8,
    pub tg_size_en: u8,
}

/// ABI 1.1: a program with GPU-selected call targets.
#[repr(C)]
pub struct kyty_shader_call_program {
    _private: [u8; 0],
}

/// Neutral return value of a stub function.
#[cfg(kyty_shader_stub)]
trait StubDefault {
    fn stub() -> Self;
}
#[cfg(kyty_shader_stub)]
mod stub_defaults {
    use super::*;
    impl StubDefault for () {
        fn stub() {}
    }
    impl StubDefault for i32 {
        fn stub() -> i32 {
            KYTY_SHADER_ERROR_UNSUPPORTED
        }
    }
    impl StubDefault for u32 {
        fn stub() -> u32 {
            0
        }
    }
    impl StubDefault for u64 {
        fn stub() -> u64 {
            0
        }
    }
    impl<T> StubDefault for *const T {
        fn stub() -> *const T {
            core::ptr::null()
        }
    }
    impl StubDefault for kyty_shader_host_profile {
        fn stub() -> Self {
            Self {
                struct_size: core::mem::size_of::<Self>() as u32,
                ..Default::default()
            }
        }
    }
}

/// Declares the C entry points, or (stub mode) Rust functions with identical signatures that
/// return the neutral value, so callers compile unchanged.
macro_rules! ffi {
    ($( pub fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)?; )*) => {
        #[cfg(not(kyty_shader_stub))]
        unsafe extern "C" {
            $( pub fn $name($($arg: $ty),*) $(-> $ret)?; )*
        }
        #[cfg(kyty_shader_stub)]
        mod stub_fns {
            #[allow(unused_imports)]
            use super::*;
            $(
                #[allow(unused_variables)]
                pub unsafe extern "C" fn $name($($arg: $ty),*) $(-> $ret)? {
                    StubDefault::stub()
                }
            )*
        }
        #[cfg(kyty_shader_stub)]
        pub use stub_fns::*;
    };
}

ffi! {
    pub fn kyty_shader_abi_version() -> u32;
    pub fn kyty_shader_get_version(out: *mut kyty_shader_version_info) -> kyty_shader_status;
    pub fn kyty_shader_init(options: *const kyty_shader_init_options) -> kyty_shader_status;
    pub fn kyty_shader_default_profile() -> kyty_shader_host_profile;

    pub fn kyty_shader_blob_data(blob: *const kyty_shader_blob, size: *mut usize) -> *const u8;
    pub fn kyty_shader_blob_release(blob: *mut kyty_shader_blob);

    pub fn kyty_shader_program_key_serialize(key: *const kyty_shader_program_key, out: *mut *mut kyty_shader_blob) -> kyty_shader_status;
    pub fn kyty_shader_program_key_digest(key: *const kyty_shader_program_key) -> u64;
    pub fn kyty_shader_module_id(
        key: *const kyty_shader_program_key,
        push_data_start_dword: u32,
        specialization: *const u8,
        specialization_size: usize,
        function_code: *const u32,
        function_code_dwords: usize,
        out_id: *mut u64,
        error: *mut kyty_shader_error,
    ) -> kyty_shader_status;
    pub fn kyty_shader_codegen_switches() -> u64;
    pub fn kyty_shader_store_variant(variant_out: *mut c_char, variant_capacity: usize) -> kyty_shader_status;
    pub fn kyty_shader_keyed_stamp(stamp: u64) -> u64;

    pub fn kyty_shader_translate(
        input: *const kyty_shader_translate_input,
        profile: kyty_shader_host_profile,
        out: *mut *mut kyty_shader_program,
        error: *mut kyty_shader_error,
    ) -> kyty_shader_status;
    pub fn kyty_shader_program_release(program: *mut kyty_shader_program);
    pub fn kyty_shader_program_get_plan(program: *const kyty_shader_program, out: *mut *mut kyty_shader_plan) -> kyty_shader_status;

    pub fn kyty_shader_plan_get_info(plan: *const kyty_shader_plan, out: *mut kyty_shader_plan_info) -> kyty_shader_status;
    pub fn kyty_shader_plan_serialize(plan: *const kyty_shader_plan, out: *mut *mut kyty_shader_blob, error: *mut kyty_shader_error) -> kyty_shader_status;
    pub fn kyty_shader_plan_deserialize(bytes: *const u8, size: usize, out: *mut *mut kyty_shader_plan, error: *mut kyty_shader_error) -> kyty_shader_status;
    pub fn kyty_shader_plan_release(plan: *mut kyty_shader_plan);

    pub fn kyty_shader_walk_scratch_create(out: *mut *mut kyty_shader_walk_scratch) -> kyty_shader_status;
    pub fn kyty_shader_walk_scratch_release(scratch: *mut kyty_shader_walk_scratch);
    pub fn kyty_shader_walk(
        plan: *const kyty_shader_plan,
        input: *const kyty_shader_walk_input,
        scratch: *mut kyty_shader_walk_scratch,
        out: *mut kyty_shader_walk_output,
        error: *mut kyty_shader_error,
    ) -> kyty_shader_status;
    pub fn kyty_shader_set_walker_guard(counts: *const u16, slot_count: u64, load: kyty_shader_guard_load_fn, enabled: u8) -> kyty_shader_status;
    pub fn kyty_shader_walker_fault_load_length(rip: u64) -> u32;
    pub fn kyty_shader_image_heap_kind(root_key: u32, value: *mut kyty_shader_descriptor) -> u32;
    pub fn kyty_shader_vertex_fetch_format(raw_format: u32) -> u32;
    pub fn kyty_shader_compute_input_info(fields: *const kyty_shader_compute_input_fields, out: *mut c_void, out_size: u32) -> kyty_shader_status;
    pub fn kyty_shader_call_program_create(
        input: *const kyty_shader_translate_input,
        profile: kyty_shader_host_profile,
        out: *mut *mut kyty_shader_call_program,
        error: *mut kyty_shader_error,
    ) -> kyty_shader_status;
    pub fn kyty_shader_call_program_link(
        program: *mut kyty_shader_call_program,
        input: *const kyty_shader_walk_input,
        plan_out: *mut *mut kyty_shader_plan,
        link_id: *mut u64,
        function_code: *mut *const u32,
        function_code_dwords: *mut u32,
        error: *mut kyty_shader_error,
    ) -> kyty_shader_status;
    pub fn kyty_shader_call_program_release(program: *mut kyty_shader_call_program);
    pub fn kyty_shader_install_walker_fault_handler() -> kyty_shader_status;

    pub fn kyty_shader_emit(
        program: *mut kyty_shader_program,
        specialization: *const u8,
        specialization_size: usize,
        window: kyty_shader_push_window,
        profile: kyty_shader_host_profile,
        out: *mut *mut kyty_shader_module,
        error: *mut kyty_shader_error,
    ) -> kyty_shader_status;
    pub fn kyty_shader_module_release(module: *mut kyty_shader_module);
    pub fn kyty_shader_module_spirv(module: *const kyty_shader_module, word_count: *mut usize) -> *const u32;
    pub fn kyty_shader_module_get_info(module: *const kyty_shader_module, out: *mut kyty_shader_module_info) -> kyty_shader_status;
    pub fn kyty_shader_module_buffers(module: *const kyty_shader_module, count: *mut u32) -> *const kyty_shader_buffer_resource;
    pub fn kyty_shader_plan_buffers(plan: *const kyty_shader_plan, count: *mut u32) -> *const kyty_shader_buffer_resource;
    pub fn kyty_shader_plan_images(plan: *const kyty_shader_plan, count: *mut u32) -> *const kyty_shader_image_resource;
    pub fn kyty_shader_module_images(module: *const kyty_shader_module, count: *mut u32) -> *const kyty_shader_image_resource;
    pub fn kyty_shader_module_samplers(module: *const kyty_shader_module, count: *mut u32) -> *const kyty_shader_sampler_resource;
    pub fn kyty_shader_module_sampled_pairs(module: *const kyty_shader_module, count: *mut u32) -> *const kyty_shader_sampled_pair;
    pub fn kyty_shader_module_address_bases(module: *const kyty_shader_module, pair_count: *mut u32) -> *const u32;
    pub fn kyty_shader_module_user_address_bases(module: *const kyty_shader_module, pair_count: *mut u32) -> *const u32;
    pub fn kyty_shader_module_ray_query_tlases(module: *const kyty_shader_module, pair_count: *mut u32) -> *const u32;
    pub fn kyty_shader_module_user_data_registers(module: *const kyty_shader_module, count: *mut u32) -> *const u32;
    pub fn kyty_shader_module_rect_parameters(module: *const kyty_shader_module, count: *mut u32) -> *const kyty_shader_rect_parameter;
    pub fn kyty_shader_module_get_outputs(module: *const kyty_shader_module, out: *mut kyty_shader_stage_output, capacity: u32, count: *mut u32) -> kyty_shader_status;
    pub fn kyty_shader_module_info_blob(module: *const kyty_shader_module, size: *mut usize) -> *const u8;
    pub fn kyty_shader_module_specialization(module: *const kyty_shader_module, size: *mut usize) -> *const u8;

    pub fn kyty_shader_store_open(path: *const c_char, out: *mut *mut kyty_shader_store, error: *mut kyty_shader_error) -> kyty_shader_status;
    pub fn kyty_shader_store_close(store: *mut kyty_shader_store);
    pub fn kyty_shader_store_get_info(store: *const kyty_shader_store, out: *mut kyty_shader_store_info) -> kyty_shader_status;
    pub fn kyty_shader_store_get_record(store: *const kyty_shader_store, index: u32, out: *mut kyty_shader_store_record) -> kyty_shader_status;
    pub fn kyty_shader_store_find_module(store: *const kyty_shader_store, module_id: u64, index: *mut u32) -> kyty_shader_status;
    pub fn kyty_shader_store_find_program(store: *const kyty_shader_store, key: *const kyty_shader_program_key, index: *mut u32) -> kyty_shader_status;
    pub fn kyty_shader_store_load_module(store: *const kyty_shader_store, index: u32, out: *mut *mut kyty_shader_module, error: *mut kyty_shader_error) -> kyty_shader_status;
    pub fn kyty_shader_store_load_plan(store: *const kyty_shader_store, index: u32, out: *mut *mut kyty_shader_plan, error: *mut kyty_shader_error) -> kyty_shader_status;

    pub fn kyty_shader_recipes_open(path: *const c_char, out: *mut *mut kyty_shader_recipes, error: *mut kyty_shader_error) -> kyty_shader_status;
    pub fn kyty_shader_recipes_close(recipes: *mut kyty_shader_recipes);
    pub fn kyty_shader_recipes_get_info(recipes: *const kyty_shader_recipes, out: *mut kyty_shader_recipes_info) -> kyty_shader_status;
    pub fn kyty_shader_recipes_get(recipes: *const kyty_shader_recipes, index: u32, out: *mut kyty_shader_recipe) -> kyty_shader_status;
    pub fn kyty_shader_recipes_get_pipeline(recipes: *const kyty_shader_recipes, index: u32, key: *mut *const u8, key_size: *mut u32) -> kyty_shader_status;
    pub fn kyty_shader_recipe_translate_input(recipe: *const kyty_shader_recipe, out: *mut kyty_shader_translate_input) -> kyty_shader_status;
}

/// ABI 1.5 additions: bound when the header (KYTY_SHADER_INCLUDE_DIR) declares ABI >= 1.5 or the
/// `abi-1-5` feature forces it (cfg `kyty_abi_1_5`, set by build.rs); otherwise stubs that return
/// KYTY_SHADER_ERROR_UNSUPPORTED, so older bundles still build.
pub mod abi_1_5 {
    use super::{
        kyty_shader_error, kyty_shader_host_profile, kyty_shader_module, kyty_shader_plan,
        kyty_shader_push_window, kyty_shader_status, kyty_shader_translate_input,
    };

    #[cfg(all(kyty_abi_1_5, not(kyty_shader_stub)))]
    unsafe extern "C" {
        pub fn kyty_shader_call_link_emit(
            input: *const kyty_shader_translate_input,
            profile: kyty_shader_host_profile,
            function_code: *const u32,
            function_code_dwords: u32,
            callee_addresses: *const u64,
            callee_count: u32,
            specialization: *const u8,
            specialization_size: usize,
            window: kyty_shader_push_window,
            module_out: *mut *mut kyty_shader_module,
            plan_out: *mut *mut kyty_shader_plan,
            error: *mut kyty_shader_error,
        ) -> kyty_shader_status;
    }

    #[cfg(all(kyty_abi_1_5, not(kyty_shader_stub)))]
    unsafe extern "C" {
        /// ABI 1.4: module id of a program translated with `translate_flags` (pure).
        pub fn kyty_shader_module_id_variant(id: u64, translate_flags: u32) -> u64;
        /// ABI 1.5: static FORWARDED flattened-SRT words of a plan (pointer valid while the plan
        /// lives).
        pub fn kyty_shader_plan_forwarded_words(
            plan: *const kyty_shader_plan,
            count: *mut u32,
        ) -> *const u32;
    }

    /// Stub mode or an older bundle: the id itself for flags 0, else 0 (unknown).
    #[cfg(any(not(kyty_abi_1_5), kyty_shader_stub))]
    pub unsafe extern "C" fn kyty_shader_module_id_variant(id: u64, translate_flags: u32) -> u64 {
        if translate_flags == 0 { id } else { 0 }
    }

    /// Stub mode or an older bundle: none (count 0, null).
    #[cfg(any(not(kyty_abi_1_5), kyty_shader_stub))]
    pub unsafe extern "C" fn kyty_shader_plan_forwarded_words(
        plan: *const kyty_shader_plan,
        count: *mut u32,
    ) -> *const u32 {
        let _ = plan;
        if !count.is_null() {
            // SAFETY: the caller passes a writable count.
            unsafe { *count = 0 };
        }
        core::ptr::null()
    }

    /// Stub mode or an older bundle: unsupported.
    #[cfg(any(not(kyty_abi_1_5), kyty_shader_stub))]
    #[allow(unused_variables, clippy::too_many_arguments)]
    pub unsafe extern "C" fn kyty_shader_call_link_emit(
        input: *const kyty_shader_translate_input,
        profile: kyty_shader_host_profile,
        function_code: *const u32,
        function_code_dwords: u32,
        callee_addresses: *const u64,
        callee_count: u32,
        specialization: *const u8,
        specialization_size: usize,
        window: kyty_shader_push_window,
        module_out: *mut *mut kyty_shader_module,
        plan_out: *mut *mut kyty_shader_plan,
        error: *mut kyty_shader_error,
    ) -> kyty_shader_status {
        super::KYTY_SHADER_ERROR_UNSUPPORTED
    }
}

/// ABI 1.6 additions (the shader store writer): bound when the header (KYTY_SHADER_INCLUDE_DIR)
/// declares ABI >= 1.6 or the `abi-1-6` feature forces it (cfg `kyty_abi_1_6`, set by build.rs);
/// otherwise stubs that return KYTY_SHADER_ERROR_UNSUPPORTED, so older bundles still build (and
/// nothing is written).
pub mod abi_1_6 {
    use super::{
        kyty_shader_error, kyty_shader_module, kyty_shader_plan, kyty_shader_program_key,
        kyty_shader_status, kyty_shader_store, kyty_shader_store_writer,
    };

    #[cfg(all(kyty_abi_1_6, not(kyty_shader_stub)))]
    unsafe extern "C" {
        pub fn kyty_shader_store_writer_open(
            store: *const kyty_shader_store,
            out: *mut *mut kyty_shader_store_writer,
            error: *mut kyty_shader_error,
        ) -> kyty_shader_status;
        pub fn kyty_shader_store_append_module(
            writer: *mut kyty_shader_store_writer,
            key: *const kyty_shader_program_key,
            plan: *const kyty_shader_plan,
            module: *const kyty_shader_module,
            error: *mut kyty_shader_error,
        ) -> kyty_shader_status;
        pub fn kyty_shader_store_writer_appended(writer: *const kyty_shader_store_writer) -> u32;
        pub fn kyty_shader_store_writer_close(writer: *mut kyty_shader_store_writer);
    }

    /// Stub mode or an older bundle: unsupported (no writer).
    #[cfg(any(not(kyty_abi_1_6), kyty_shader_stub))]
    pub unsafe extern "C" fn kyty_shader_store_writer_open(
        store: *const kyty_shader_store,
        out: *mut *mut kyty_shader_store_writer,
        error: *mut kyty_shader_error,
    ) -> kyty_shader_status {
        let _ = (store, out, error);
        super::KYTY_SHADER_ERROR_UNSUPPORTED
    }

    /// Stub mode or an older bundle: unsupported.
    #[cfg(any(not(kyty_abi_1_6), kyty_shader_stub))]
    pub unsafe extern "C" fn kyty_shader_store_append_module(
        writer: *mut kyty_shader_store_writer,
        key: *const kyty_shader_program_key,
        plan: *const kyty_shader_plan,
        module: *const kyty_shader_module,
        error: *mut kyty_shader_error,
    ) -> kyty_shader_status {
        let _ = (writer, key, plan, module, error);
        super::KYTY_SHADER_ERROR_UNSUPPORTED
    }

    /// Stub mode or an older bundle: nothing appended.
    #[cfg(any(not(kyty_abi_1_6), kyty_shader_stub))]
    pub unsafe extern "C" fn kyty_shader_store_writer_appended(
        writer: *const kyty_shader_store_writer,
    ) -> u32 {
        let _ = writer;
        0
    }

    /// Stub mode or an older bundle: there is no writer to close.
    #[cfg(any(not(kyty_abi_1_6), kyty_shader_stub))]
    pub unsafe extern "C" fn kyty_shader_store_writer_close(writer: *mut kyty_shader_store_writer) {
        let _ = writer;
    }
}

/// ABI 1.8 additions (the memory-walk loop limit default as C entry points): bound when the header
/// (KYTY_SHADER_INCLUDE_DIR) declares ABI >= 1.8 or the `abi-1-8` feature forces it (cfg
/// `kyty_abi_1_8`, set by build.rs); otherwise [`AVAILABLE`](abi_1_8::AVAILABLE) is false, the
/// setter does nothing and the getters return 0 (callers fall back to [`walk_limit`]).
pub mod abi_1_8 {
    /// True when the C entry points are linked.
    pub const AVAILABLE: bool = cfg!(all(kyty_abi_1_8, not(kyty_shader_stub)));

    #[cfg(all(kyty_abi_1_8, not(kyty_shader_stub)))]
    unsafe extern "C" {
        /// `Spirv::SetWalkLoopIterationLimitDefault` (an atomic store; thread-safe).
        pub fn kyty_shader_set_walk_loop_iteration_limit_default(limit: u32);
        /// The limit translations use now (`KYTY_SHADER_WALK_LIMIT` when set, else the default).
        pub fn kyty_shader_walk_loop_iteration_limit() -> u32;
        /// The emulator's value (`Spirv::EmulatorWalkLoopIterationLimit`).
        pub fn kyty_shader_emulator_walk_loop_iteration_limit() -> u32;
    }

    /// Stub mode or an older bundle: nothing to set.
    #[cfg(any(not(kyty_abi_1_8), kyty_shader_stub))]
    pub unsafe extern "C" fn kyty_shader_set_walk_loop_iteration_limit_default(limit: u32) {
        let _ = limit;
    }

    /// Stub mode or an older bundle: 0 (unknown; check [`AVAILABLE`]).
    #[cfg(any(not(kyty_abi_1_8), kyty_shader_stub))]
    pub unsafe extern "C" fn kyty_shader_walk_loop_iteration_limit() -> u32 {
        0
    }

    /// Stub mode or an older bundle: 0 (unknown; check [`AVAILABLE`]).
    #[cfg(any(not(kyty_abi_1_8), kyty_shader_stub))]
    pub unsafe extern "C" fn kyty_shader_emulator_walk_loop_iteration_limit() -> u32 {
        0
    }
}

/// The memory-walk guard's default for bundles before ABI 1.8 (`Spirv::SetWalkLoopIterationLimitDefault`,
/// a C++ function without a C entry point there; ABI 1.8 has one, [`abi_1_8`], which callers
/// prefer; `KYTY_SHADER_WALK_LIMIT` overrides it in the library). The emulator
/// sets it at device creation (`EmulatorWalkLoopIterationLimit`); the library's default is 0. It
/// is a constant in modules with a walk loop and part of the store's switch key, so a library
/// running inside the emulator must set the same value. Bound by its Itanium name when build.rs
/// found it in the archive (cfg `kyty_walk_limit_setter`; never on MSVC, whose mangling differs);
/// otherwise [`AVAILABLE`](walk_limit::AVAILABLE) is false and the setter does nothing.
pub mod walk_limit {
    /// The emulator's value (`Spirv::EmulatorWalkLoopIterationLimit`, SpirvEmitter.h).
    pub const EMULATOR: u32 = 1 << 18;

    /// True when the setter is linked.
    pub const AVAILABLE: bool = cfg!(all(kyty_walk_limit_setter, not(kyty_shader_stub)));

    #[cfg(all(kyty_walk_limit_setter, not(kyty_shader_stub)))]
    unsafe extern "C" {
        #[link_name = "_ZN4Libs8Graphics16ShaderRecompiler5Spirv32SetWalkLoopIterationLimitDefaultEj"]
        fn set_walk_loop_iteration_limit_default_cpp(limit: u32);
    }

    /// Sets the library's walk-loop limit default (stores an atomic; thread-safe). No effect
    /// when [`AVAILABLE`] is false.
    pub fn set_default(limit: u32) {
        #[cfg(all(kyty_walk_limit_setter, not(kyty_shader_stub)))]
        // SAFETY: `void f(uint32_t)` with the Itanium C++ ABI, which for this signature is the C
        // calling convention; the function only stores an atomic.
        unsafe {
            set_walk_loop_iteration_limit_default_cpp(limit)
        };
        let _ = limit;
    }
}

/// ABI 1.7 additions (graphics stage input info): bound when the header (KYTY_SHADER_INCLUDE_DIR)
/// declares ABI >= 1.7 or the `abi-1-7` feature forces it (cfg `kyty_abi_1_7`, set by build.rs);
/// otherwise stubs that return KYTY_SHADER_ERROR_UNSUPPORTED, so older bundles still build (and
/// graphics stages are not translated live).
pub mod abi_1_7 {
    use super::kyty_shader_status;
    use core::ffi::c_void;

    /// One fetched vertex attribute (`kyty_shader_vertex_attribute`).
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct kyty_shader_vertex_attribute {
        pub descriptor: [u32; 4],
        pub register_start: i32,
        pub registers_num: i32,
        pub attr_id: i32,
        pub fetch_index: u32,
    }

    /// `ShaderVertexInputInfo` fields (`kyty_shader_vertex_input_fields`).
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct kyty_shader_vertex_input_fields {
        pub struct_size: u32,
        pub logical_stage: u32,
        pub wave_size: u32,
        pub float_mode: u32,
        pub scratch_size_dwords: u32,
        pub lds_size_dwords: u32,
        pub pa_cl_vs_out_cntl: u32,
        pub user_clip_planes: u32,
        pub has_dynamic_vertex_fetch: u8,
        pub indirect_vertex_slot: u8,
        pub indirect_instance_slot: u8,
        pub indirect_draw: u8,
        pub fetch_attrib_reg: i32,
        pub fetch_buffer_reg: i32,
        pub attribute_count: u32,
        pub attributes: [kyty_shader_vertex_attribute; 32],
        pub clip_space_enabled: u8,
        pub mesh_fast_launch: u8,
        pub mesh_input_primitive_id: u8,
        pub mesh_output_primitive_id: u8,
        pub mesh_indirect_buffer: u8,
        pub reserved0: [u8; 3],
        pub clip_scale: [f32; 2],
        pub clip_offset: [f32; 2],
        pub clip_half_extent: [f32; 2],
        pub mesh_threads_num: [u32; 3],
        pub mesh_lds_size_dwords: u32,
        pub mesh_scratch_size_dwords: u32,
        pub mesh_host_subgroup_size: u32,
        pub mesh_wave_size: u32,
        pub mesh_input_primitive: u32,
        pub mesh_output_primitive_size: u32,
        pub mesh_primitives_per_group: u32,
        pub mesh_vertices_per_group: u32,
        pub mesh_max_vertices: u32,
        pub mesh_max_primitives: u32,
        pub mesh_provoking_vertex: u32,
        pub tess_input_control_points: u32,
        pub tess_output_control_points: u32,
        pub tess_ls_stride: u32,
        pub tess_hs_stride: u32,
        pub tess_patch_base: u32,
        pub tess_patch_size: u32,
        pub tess_domain: u32,
        pub tess_partitioning: u32,
        pub tess_output_topology: u32,
        pub reserved1: u32,
    }

    /// `ShaderPixelInputInfo` fields (`kyty_shader_pixel_input_fields`).
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct kyty_shader_pixel_input_fields {
        pub struct_size: u32,
        pub interpolator_settings: [u32; 32],
        pub input_num: u32,
        pub wave_size: u32,
        pub float_mode: u32,
        pub ps_system_input_base: u32,
        pub custom_interpolation_mask: u32,
        pub perspective_center_vgpr: u32,
        pub perspective_sample_vgpr: u32,
        pub perspective_centroid_vgpr: u32,
        pub target_shader_mask: u32,
        pub scratch_size_dwords: u32,
        pub lds_size_dwords: u32,
        pub target_output_mode: [u8; 8],
        pub target_export_mapping: [u8; 8],
        pub target_packed_unorm_mask: u8,
        pub target_uint_mask: u8,
        pub target_sint_mask: u8,
        pub target_round_mode: u8,
        pub pos_x: u8,
        pub pos_y: u8,
        pub pos_z: u8,
        pub pos_w: u8,
        pub front_face: u8,
        pub front_face_all_bits: u8,
        pub ancillary: u8,
        pub no_perspective: u8,
        pub parameter_mode: u8,
        pub pixel_kill_enable: u8,
        pub depth_export_enable: u8,
        pub sample_mask_export_enable: u8,
        pub sample_shading: u8,
        pub dual_source_blending: u8,
        pub object_primitive_id: u8,
        pub alpha_blend_source: u8,
        pub early_z: u8,
        pub reserved: [u8; 3],
    }

    #[cfg(all(kyty_abi_1_7, not(kyty_shader_stub)))]
    unsafe extern "C" {
        pub fn kyty_shader_vertex_input_info(
            fields: *const kyty_shader_vertex_input_fields,
            out: *mut c_void,
            out_size: u32,
        ) -> kyty_shader_status;
        pub fn kyty_shader_pixel_input_info(
            fields: *const kyty_shader_pixel_input_fields,
            out: *mut c_void,
            out_size: u32,
        ) -> kyty_shader_status;
    }

    /// Stub mode or an older bundle: unsupported.
    #[cfg(any(not(kyty_abi_1_7), kyty_shader_stub))]
    pub unsafe extern "C" fn kyty_shader_vertex_input_info(
        fields: *const kyty_shader_vertex_input_fields,
        out: *mut c_void,
        out_size: u32,
    ) -> kyty_shader_status {
        let _ = (fields, out, out_size);
        super::KYTY_SHADER_ERROR_UNSUPPORTED
    }

    /// Stub mode or an older bundle: unsupported.
    #[cfg(any(not(kyty_abi_1_7), kyty_shader_stub))]
    pub unsafe extern "C" fn kyty_shader_pixel_input_info(
        fields: *const kyty_shader_pixel_input_fields,
        out: *mut c_void,
        out_size: u32,
    ) -> kyty_shader_status {
        let _ = (fields, out, out_size);
        super::KYTY_SHADER_ERROR_UNSUPPORTED
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::size_of;

    /// Sizes and offsets as clang reports them for kyty_shader.h (x86-64 SysV, LP64).
    #[test]
    fn struct_sizes_match_c_layout() {
        assert_eq!(size_of::<kyty_shader_error>(), 516);
        assert_eq!(size_of::<kyty_shader_version_info>(), 48);
        assert_eq!(size_of::<kyty_shader_init_options>(), 8);
        assert_eq!(size_of::<kyty_shader_host_profile>(), 24);
        assert_eq!(size_of::<kyty_shader_program_key>(), 32);
        assert_eq!(size_of::<kyty_shader_translate_input>(), 88);
        assert_eq!(size_of::<kyty_shader_plan_info>(), 56);
        assert_eq!(size_of::<kyty_shader_descriptor>(), 36);
        assert_eq!(size_of::<kyty_shader_image_heap_request>(), 48);
        assert_eq!(size_of::<kyty_shader_image_heap_view>(), 24);
        assert_eq!(size_of::<kyty_shader_walk_input>(), 104);
        assert_eq!(size_of::<kyty_shader_indirect_table>(), 32);
        assert_eq!(size_of::<kyty_shader_uniform_fill>(), 32);
        assert_eq!(size_of::<kyty_shader_walk_output>(), 160);
        assert_eq!(size_of::<kyty_shader_store_info>(), 80);
        assert_eq!(size_of::<kyty_shader_store_record>(), 72);
        assert_eq!(size_of::<kyty_shader_recipe>(), 120);
        assert_eq!(size_of::<kyty_shader_module_info>(), 408);
        assert_eq!(size_of::<kyty_shader_buffer_resource>(), 56);
        assert_eq!(size_of::<kyty_shader_compute_input_fields>(), 72);
        assert_eq!(size_of::<kyty_shader_image_resource>(), 80);
        assert_eq!(size_of::<kyty_shader_sampler_resource>(), 40);
        assert_eq!(size_of::<kyty_shader_rect_parameter>(), 12);
        assert_eq!(size_of::<kyty_shader_recipes_info>(), 32);
        assert_eq!(size_of::<kyty_shader_gpu_forward>(), 16);
        assert_eq!(size_of::<abi_1_7::kyty_shader_vertex_attribute>(), 32);
        assert_eq!(size_of::<abi_1_7::kyty_shader_vertex_input_fields>(), 1200);
        assert_eq!(
            core::mem::offset_of!(abi_1_7::kyty_shader_vertex_input_fields, attributes),
            48
        );
        assert_eq!(
            core::mem::offset_of!(abi_1_7::kyty_shader_vertex_input_fields, clip_scale),
            1080
        );
        assert_eq!(size_of::<abi_1_7::kyty_shader_pixel_input_fields>(), 216);
        assert_eq!(
            core::mem::offset_of!(abi_1_7::kyty_shader_pixel_input_fields, target_output_mode),
            176
        );
        assert_eq!(
            core::mem::offset_of!(kyty_shader_walk_output, uniform_fill),
            88
        );
        assert_eq!(
            core::mem::offset_of!(kyty_shader_walk_output, specialization),
            120
        );
        assert_eq!(
            core::mem::offset_of!(kyty_shader_walk_output, walker_loads),
            144
        );
        assert_eq!(core::mem::offset_of!(kyty_shader_recipe, module_id), 96);
        assert_eq!(core::mem::offset_of!(kyty_shader_recipe, input_info), 104);
        assert_eq!(
            core::mem::offset_of!(kyty_shader_module_info, descriptor_mask),
            320
        );
    }

    #[test]
    fn abi_version_or_stub() {
        // SAFETY: no arguments; thread-safe per header.
        let v = unsafe { kyty_shader_abi_version() };
        if AVAILABLE {
            assert_eq!(v >> 16, KYTY_SHADER_ABI_MAJOR);
        } else {
            eprintln!("psvi-shader-sys: stub build (KYTY_SHADER_LIB_DIR unset), skipping");
            assert_eq!(v, 0);
        }
    }
}
