//! Safe wrapper over the shader translator's C interface (`psvi-shader-sys`).
//!
//! What it offers: [`translate`] (guest code -> [`Program`] with a resource [`Plan`]), plan
//! (de)serialization, the per-draw walk ([`WalkScratch::walk`], one scratch per thread),
//! emission ([`Program::emit`] -> [`Module`]), the read-only [`Store`] and [`Recipes`] readers,
//! and key helpers ([`ProgramKey`]).
//!
//! `unsafe` is confined to the FFI edge: every block calls one C function whose contract
//! (`kyty_shader.h`) is restated next to it. Handles own their C object and release it on drop.
//! `Send`/`Sync` follow the header exactly:
//! - [`Program`], [`Plan`], [`Module`], [`Store`], [`Recipes`], [`Blob`]: immutable after creation
//!   (a program's cached translation is handed out under a lock), usable from any thread
//!   concurrently: `Send + Sync`.
//! - [`WalkScratch`]: single-threaded state, may move between threads: `Send`, not `Sync`.
//!
//! Process-global state (the one sanctioned exception to "no global state", owned by the C
//! library): the walker guard ([`WalkerGuard`]), the walker fault handler
//! ([`install_walker_fault_handler`]), value capture, the ballot-guard default and log switch
//! ([`init`]), environment code-generation switches, and the never-freed branch-word registry.
//! [`WalkerGuard`] keeps the one Rust-side global (a pointer the guard trampoline needs because
//! the C guard callback has no user pointer); see its docs.
//!
//! Errors: the library catches translator fatal errors with setjmp/longjmp and LEAKS what that
//! translation held; after very many [`Status::TranslatorFatal`] errors restart the process.

use psvi_shader_sys as sys;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::marker::PhantomData;
use std::path::Path;
use std::ptr;

pub mod files;
mod guard;
mod spec;

mod resources;
pub use guard::{GUARD_SLOTS, WalkerGuard, install_walker_fault_handler};
pub use resources::*;
pub use spec::{BufferSpec, ImageSpec, SamplerSpec, Specialization};
pub use sys::{
    kyty_shader_descriptor as Descriptor, kyty_shader_host_profile as HostProfile,
    kyty_shader_module_info as ModuleInfo, kyty_shader_plan_info as PlanInfo,
    kyty_shader_push_window as PushWindow, kyty_shader_uniform_fill as UniformFill,
};

/// Whether the real library is linked (false: stub build, every call fails with `Unavailable`).
pub const fn available() -> bool {
    sys::AVAILABLE
}

/// Library status codes (`kyty_shader_status`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    InvalidArgument,
    Abi,
    TranslatorFatal,
    WalkFailed,
    Decode,
    Io,
    NotFound,
    Unsupported,
    InputLayout,
    /// ABI 1.6: another writer holds the store.
    Busy,
    Other(i32),
}

impl Status {
    fn from_raw(v: i32) -> Self {
        match v {
            sys::KYTY_SHADER_ERROR_INVALID_ARGUMENT => Self::InvalidArgument,
            sys::KYTY_SHADER_ERROR_ABI => Self::Abi,
            sys::KYTY_SHADER_ERROR_TRANSLATOR_FATAL => Self::TranslatorFatal,
            sys::KYTY_SHADER_ERROR_WALK_FAILED => Self::WalkFailed,
            sys::KYTY_SHADER_ERROR_DECODE => Self::Decode,
            sys::KYTY_SHADER_ERROR_IO => Self::Io,
            sys::KYTY_SHADER_ERROR_NOT_FOUND => Self::NotFound,
            sys::KYTY_SHADER_ERROR_UNSUPPORTED => Self::Unsupported,
            sys::KYTY_SHADER_ERROR_INPUT_LAYOUT => Self::InputLayout,
            sys::KYTY_SHADER_ERROR_BUSY => Self::Busy,
            o => Self::Other(o),
        }
    }
}

/// The crate's error type.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("shader translator library not linked (stub build: set KYTY_SHADER_LIB_DIR)")]
    Unavailable,
    #[error("shader translator: {status:?}: {message}")]
    Library { status: Status, message: String },
    #[error("invalid argument: {0}")]
    Argument(String),
    #[error("malformed specialization blob: {0}")]
    Specialization(String),
    #[error("walker guard already installed")]
    GuardBusy,
}

pub type Result<T> = std::result::Result<T, Error>;

fn check(status: c_int, err: Option<&sys::kyty_shader_error>) -> Result<()> {
    if status == sys::KYTY_SHADER_OK {
        return Ok(());
    }
    if !sys::AVAILABLE {
        return Err(Error::Unavailable);
    }
    let message = err
        .map(|e| {
            let bytes: Vec<u8> = e
                .message
                .iter()
                .take_while(|&&c| c != 0)
                .map(|&c| c as u8)
                .collect();
            String::from_utf8_lossy(&bytes).into_owned()
        })
        .unwrap_or_default();
    Err(Error::Library {
        status: Status::from_raw(status),
        message,
    })
}

fn need_lib() -> Result<()> {
    if sys::AVAILABLE {
        Ok(())
    } else {
        Err(Error::Unavailable)
    }
}

/// Library version and capabilities.
#[derive(Clone, Debug)]
pub struct VersionInfo {
    pub abi_version: u32,
    pub capabilities: u64,
    pub store_format_version: u64,
    pub vertex_input_info_size: u32,
    pub pixel_input_info_size: u32,
    pub compute_input_info_size: u32,
    pub build_label: String,
}

pub fn version() -> Result<VersionInfo> {
    need_lib()?;
    let mut v = sys::kyty_shader_version_info {
        struct_size: std::mem::size_of::<sys::kyty_shader_version_info>() as u32,
        abi_version: 0,
        capabilities: 0,
        store_format_version: 0,
        vertex_input_info_size: 0,
        pixel_input_info_size: 0,
        compute_input_info_size: 0,
        reserved0: 0,
        build_label: ptr::null(),
    };
    // SAFETY: `v` is a valid, writable version struct with struct_size set; thread-safe.
    check(unsafe { sys::kyty_shader_get_version(&mut v) }, None)?;
    let build_label = if v.build_label.is_null() {
        String::new()
    } else {
        // SAFETY: the header documents build_label as a static NUL-terminated string.
        unsafe { CStr::from_ptr(v.build_label) }
            .to_string_lossy()
            .into_owned()
    };
    if v.abi_version >> 16 != sys::KYTY_SHADER_ABI_MAJOR {
        return Err(Error::Library {
            status: Status::Abi,
            message: format!(
                "library ABI {:#x}, bindings major {}",
                v.abi_version,
                sys::KYTY_SHADER_ABI_MAJOR
            ),
        });
    }
    Ok(VersionInfo {
        abi_version: v.abi_version,
        capabilities: v.capabilities,
        store_format_version: v.store_format_version,
        vertex_input_info_size: v.vertex_input_info_size,
        pixel_input_info_size: v.pixel_input_info_size,
        compute_input_info_size: v.compute_input_info_size,
        build_label,
    })
}

/// Process-global setup (ballot-guard default, silent log). Optional; call once before the first
/// translation and never concurrently with translations (header: `kyty_shader_init`).
pub fn init(ballot_guards_default: bool, quiet_log: bool) -> Result<()> {
    need_lib()?;
    let o = sys::kyty_shader_init_options {
        struct_size: std::mem::size_of::<sys::kyty_shader_init_options>() as u32,
        ballot_guards_default: ballot_guards_default as u8,
        quiet_log: quiet_log as u8,
        reserved: [0; 2],
    };
    // SAFETY: `o` is a valid options struct; the caller upholds "not concurrently with
    // translations" (documented above).
    check(unsafe { sys::kyty_shader_init(&o) }, None)
}

/// The emulator's memory-walk loop limit (`Spirv::EmulatorWalkLoopIterationLimit`).
pub const EMULATOR_WALK_LOOP_LIMIT: u32 = sys::walk_limit::EMULATOR;

/// How [`set_walk_loop_limit_default`] reaches the translator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WalkLimitBinding {
    /// `kyty_shader_set_walk_loop_iteration_limit_default` (ABI 1.8).
    CEntryPoint,
    /// The C++ setter by its Itanium name (bundles before ABI 1.8, not on MSVC).
    MangledName,
}

impl std::fmt::Display for WalkLimitBinding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            WalkLimitBinding::CEntryPoint => "C entry point, ABI 1.8",
            WalkLimitBinding::MangledName => "C++ setter by its Itanium name",
        })
    }
}

/// The binding [`set_walk_loop_limit_default`] uses: the ABI 1.8 C entry point when this build
/// has it, else the C++ setter by its mangled name, else `None` (stub build, or an older bundle
/// on MSVC).
pub fn walk_loop_limit_binding() -> Option<WalkLimitBinding> {
    if !sys::AVAILABLE {
        None
    } else if sys::abi_1_8::AVAILABLE {
        Some(WalkLimitBinding::CEntryPoint)
    } else if sys::walk_limit::AVAILABLE {
        Some(WalkLimitBinding::MangledName)
    } else {
        None
    }
}

/// Sets the translator's memory-walk loop limit default as the emulator does at device creation
/// ([`EMULATOR_WALK_LOOP_LIMIT`]; the library's own default is 0, and `KYTY_SHADER_WALK_LIMIT`
/// still overrides both). A process translating for the emulator's shader store must call it
/// before the first translation: the limit is a constant in modules with a walk loop and part of
/// the store's keyed stamp. Uses [`walk_loop_limit_binding`]; `Err(Unsupported)` when the bundle
/// has no such setter.
pub fn set_walk_loop_limit_default(limit: u32) -> Result<()> {
    need_lib()?;
    match walk_loop_limit_binding() {
        // SAFETY: stores an atomic; thread-safe, no pointers.
        Some(WalkLimitBinding::CEntryPoint) => unsafe {
            sys::abi_1_8::kyty_shader_set_walk_loop_iteration_limit_default(limit)
        },
        Some(WalkLimitBinding::MangledName) => sys::walk_limit::set_default(limit),
        None => {
            return Err(Error::Library {
                status: Status::Unsupported,
                message: "the translator bundle has no SetWalkLoopIterationLimitDefault                           (C entry point from ABI 1.8)"
                    .into(),
            });
        }
    }
    Ok(())
}

/// The memory-walk loop limit translations use now (`KYTY_SHADER_WALK_LIMIT` when set, else the
/// default). `None` without the ABI 1.8 entry points (the C++ fallback has no getter).
pub fn walk_loop_limit() -> Option<u32> {
    // SAFETY: an atomic load (and a once-read environment variable); thread-safe.
    (sys::AVAILABLE && sys::abi_1_8::AVAILABLE)
        .then(|| unsafe { sys::abi_1_8::kyty_shader_walk_loop_iteration_limit() })
}

/// The emulator's memory-walk loop limit as the library knows it
/// (`Spirv::EmulatorWalkLoopIterationLimit`). `None` without the ABI 1.8 entry points.
pub fn library_emulator_walk_loop_limit() -> Option<u32> {
    // SAFETY: returns a constant.
    (sys::AVAILABLE && sys::abi_1_8::AVAILABLE)
        .then(|| unsafe { sys::abi_1_8::kyty_shader_emulator_walk_loop_iteration_limit() })
}

/// The translator's default host profile.
pub fn default_profile() -> HostProfile {
    // SAFETY: no arguments, returns by value, thread-safe.
    unsafe { sys::kyty_shader_default_profile() }
}

/// Owned bytes returned by the library.
pub struct Blob(*mut sys::kyty_shader_blob);
// SAFETY: blobs are immutable owned bytes; the header says they are thread-safe to read and may be
// released from any thread.
unsafe impl Send for Blob {}
unsafe impl Sync for Blob {}
impl Blob {
    pub fn bytes(&self) -> &[u8] {
        let mut n = 0usize;
        // SAFETY: self.0 is a live blob; data lives as long as the blob.
        let p = unsafe { sys::kyty_shader_blob_data(self.0, &mut n) };
        if p.is_null() || n == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(p, n) }
        }
    }
}
impl Drop for Blob {
    fn drop(&mut self) {
        // SAFETY: we own the blob; release accepts it exactly once.
        unsafe { sys::kyty_shader_blob_release(self.0) }
    }
}

// ------------------------------------------------------------------------------------------
// Keys

/// `PipelineCache::ProgramKey`: one guest shader under one register-derived static state.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ProgramKey {
    pub stage: u32,
    pub user_data_count: u32,
    pub hash: u64,
    pub static_state: Vec<u32>,
}

impl ProgramKey {
    fn raw(&self) -> sys::kyty_shader_program_key {
        sys::kyty_shader_program_key {
            stage: self.stage,
            user_data_count: self.user_data_count,
            hash: self.hash,
            static_state: if self.static_state.is_empty() {
                ptr::null()
            } else {
                self.static_state.as_ptr()
            },
            static_state_count: self.static_state.len() as u32,
            reserved: 0,
        }
    }

    /// # Safety
    /// `k.static_state` must point to `static_state_count` readable u32 (or be null with count 0).
    unsafe fn from_raw(k: &sys::kyty_shader_program_key) -> Self {
        let static_state = if k.static_state.is_null() || k.static_state_count == 0 {
            Vec::new()
        } else {
            // SAFETY: guaranteed by the caller.
            unsafe { std::slice::from_raw_parts(k.static_state, k.static_state_count as usize) }
                .to_vec()
        };
        Self {
            stage: k.stage,
            user_data_count: k.user_data_count,
            hash: k.hash,
            static_state,
        }
    }

    /// The oracle's / emulator's program key hash: XXH3_64 over the packed little-endian
    /// `{u32 stage, u64 hash, u32 user_data_count, u32 static_state[n]}`. Pure Rust.
    pub fn packed_hash(&self) -> u64 {
        Self::packed_hash_of(
            self.stage,
            self.hash,
            self.user_data_count,
            &self.static_state,
        )
    }

    /// [`ProgramKey::packed_hash`] of the parts, without building a key (no allocation).
    pub fn packed_hash_of(
        stage: u32,
        hash: u64,
        user_data_count: u32,
        static_state: &[u32],
    ) -> u64 {
        // One-shot hash over a stack buffer (the streaming hasher costs more for short keys).
        let mut buf = [0u8; 16 + 4 * 64];
        let n = 16 + 4 * static_state.len();
        let mut heap;
        let b: &mut [u8] = if n <= buf.len() {
            &mut buf[..n]
        } else {
            heap = vec![0u8; n];
            &mut heap
        };
        b[0..4].copy_from_slice(&stage.to_le_bytes());
        b[4..12].copy_from_slice(&hash.to_le_bytes());
        b[12..16].copy_from_slice(&user_data_count.to_le_bytes());
        for (c, w) in b[16..].chunks_exact_mut(4).zip(static_state) {
            c.copy_from_slice(&w.to_le_bytes());
        }
        xxhash_rust::xxh3::xxh3_64(b)
    }

    /// XXH3 of the store's IoKey bytes (the library's digest).
    pub fn digest(&self) -> Result<u64> {
        need_lib()?;
        let k = self.raw();
        // SAFETY: `k` borrows self.static_state for the duration of the call.
        Ok(unsafe { sys::kyty_shader_program_key_digest(&k) })
    }

    /// The store's IoKey bytes.
    pub fn serialize(&self) -> Result<Blob> {
        let k = self.raw();
        let mut out = ptr::null_mut();
        // SAFETY: `k` valid for the call; `out` receives an owned blob on success.
        check(
            unsafe { sys::kyty_shader_program_key_serialize(&k, &mut out) },
            None,
        )?;
        Ok(Blob(out))
    }

    /// Module id (`PipelineCache::CompileModule`) of this program under `specialization` (the
    /// serialized ResourceSpecialization; empty = empty specialization) and push-data start.
    pub fn module_id(&self, push_data_start_dword: u32, specialization: &[u8]) -> Result<u64> {
        let k = self.raw();
        let mut id = 0u64;
        let mut err = sys::kyty_shader_error::default();
        // SAFETY: all pointers valid for the call; function code absent (null/0).
        let st = unsafe {
            sys::kyty_shader_module_id(
                &k,
                push_data_start_dword,
                specialization.as_ptr(),
                specialization.len(),
                ptr::null(),
                0,
                &mut id,
                &mut err,
            )
        };
        check(st, Some(&err))?;
        Ok(id)
    }
}

// ------------------------------------------------------------------------------------------
// Translation

/// Inputs of one translation (see `kyty_shader_translate_input`). All buffers are copied.
#[derive(Clone, Copy, Debug)]
pub struct TranslateInput<'a> {
    pub stage: u32,
    pub code: &'a [u32],
    pub back_code: &'a [u32],
    /// Raw bytes of this build's stage input-info struct (recipes' `input` field).
    pub input_info: &'a [u8],
    pub user_data: &'a [u32],
    pub user_data_count: u32,
    pub user_data_base: u32,
    pub wave_size: u32,
    pub shader_hash: u64,
    pub static_state: &'a [u32],
}

fn ptr_or_null<T>(s: &[T]) -> *const T {
    if s.is_empty() {
        ptr::null()
    } else {
        s.as_ptr()
    }
}

/// Translates guest code to a program + resource plan. Thread-safe; reads only the given buffers.
pub fn translate(input: &TranslateInput<'_>, profile: HostProfile) -> Result<Program> {
    need_lib()?;
    let raw = raw_translate_input(input);
    translate_raw(&raw, profile)
}

/// [`translate`] with translate flags (`KYTY_SHADER_TRANSLATE_*`, library ABI >= 1.4; 0 = the
/// reference's translation, identical to [`translate`]). Unknown bits are rejected by the library.
pub fn translate_flags(
    input: &TranslateInput<'_>,
    flags: u32,
    profile: HostProfile,
) -> Result<Program> {
    need_lib()?;
    let mut raw = raw_translate_input(input);
    raw.reserved = flags; // ABI >= 1.4: `flags`.
    translate_raw(&raw, profile)
}

/// `KYTY_SHADER_TRANSLATE_GPU_DESCRIPTORS`: buffer loads through V#s the shader loads resolve on
/// the GPU (library ABI >= 1.4).
pub const TRANSLATE_GPU_DESCRIPTORS: u32 = 1 << 0;
/// `KYTY_SHADER_TRANSLATE_GPU_DESCRIPTOR_WRITES` (with GPU_DESCRIPTORS only).
pub const TRANSLATE_GPU_DESCRIPTOR_WRITES: u32 = 1 << 1;

/// Module id of a program translated with `flags` from the default formula's id (the id itself
/// for flags 0). `Err(Unavailable)` / `Unsupported` without an ABI >= 1.5 bundle and flags != 0.
pub fn module_id_variant(id: u64, flags: u32) -> Result<u64> {
    if flags == 0 {
        return Ok(id);
    }
    need_lib()?;
    // SAFETY: pure function of two integers.
    let v = unsafe { sys::abi_1_5::kyty_shader_module_id_variant(id, flags) };
    if v == 0 {
        Err(Error::Library {
            status: Status::Unsupported,
            message: "kyty_shader_module_id_variant needs library ABI >= 1.4".into(),
        })
    } else {
        Ok(v)
    }
}

fn raw_translate_input(input: &TranslateInput<'_>) -> sys::kyty_shader_translate_input {
    sys::kyty_shader_translate_input {
        struct_size: std::mem::size_of::<sys::kyty_shader_translate_input>() as u32,
        stage: input.stage,
        code: ptr_or_null(input.code),
        code_dwords: input.code.len() as u32,
        back_code_dwords: input.back_code.len() as u32,
        back_code: ptr_or_null(input.back_code),
        input_info: ptr_or_null(input.input_info) as *const c_void,
        input_info_size: input.input_info.len() as u32,
        user_data_count: input.user_data_count,
        user_data: ptr_or_null(input.user_data),
        user_data_base: input.user_data_base,
        wave_size: input.wave_size,
        shader_hash: input.shader_hash,
        static_state: ptr_or_null(input.static_state),
        static_state_count: input.static_state.len() as u32,
        reserved: 0,
    }
}

fn translate_raw(raw: &sys::kyty_shader_translate_input, profile: HostProfile) -> Result<Program> {
    let mut out = ptr::null_mut();
    let mut err = sys::kyty_shader_error::default();
    // SAFETY: `raw` points to buffers that outlive the call (the library copies them).
    let st = unsafe { sys::kyty_shader_translate(raw, profile, &mut out, &mut err) };
    check(st, Some(&err))?;
    Ok(Program(out))
}

/// The fields of `ShaderComputeInputInfo` (library ABI 1.1).
pub use sys::kyty_shader_compute_input_fields as ComputeInputFields;
/// `kyty_shader_module_info.info_flags` bit: the module reaches guest memory through device addresses.
pub const INFO_USES_DEVICE_ADDRESS: u64 = sys::KYTY_SHADER_INFO_USES_DEVICE_ADDRESS;

/// This build's `ShaderComputeInputInfo` bytes (a translation's `input_info`) from its fields.
pub fn compute_input_info(fields: &ComputeInputFields) -> Result<Vec<u8>> {
    let v = version()?;
    let mut f = *fields;
    f.struct_size = std::mem::size_of::<ComputeInputFields>() as u32;
    let mut out = vec![0u8; v.compute_input_info_size as usize];
    // SAFETY: `f` valid; `out` holds `out.len()` writable bytes as declared.
    check(
        unsafe {
            sys::kyty_shader_compute_input_info(
                &f,
                out.as_mut_ptr() as *mut c_void,
                out.len() as u32,
            )
        },
        None,
    )?;
    Ok(out)
}

/// The fields of `ShaderVertexInputInfo` (library ABI 1.7).
pub use sys::abi_1_7::kyty_shader_vertex_input_fields as VertexInputFields;
/// One fetched vertex attribute of [`VertexInputFields`].
pub use sys::abi_1_7::kyty_shader_vertex_attribute as VertexAttribute;
/// The fields of `ShaderPixelInputInfo` (library ABI 1.7).
pub use sys::abi_1_7::kyty_shader_pixel_input_fields as PixelInputFields;
/// [`VersionInfo::capabilities`] bit: the library builds graphics input info
/// ([`vertex_input_info`], [`pixel_input_info`]; ABI 1.7).
pub const CAP_GRAPHICS_INPUT_INFO: u64 = sys::KYTY_SHADER_CAP_GRAPHICS_INPUT_INFO;

/// This build's `ShaderVertexInputInfo` bytes (the translation input of a vertex, mesh or other
/// vertex-side stage) from its fields, as the emulator fills them at draw time. With a bundle older
/// than ABI 1.7: `Status::Unsupported`.
pub fn vertex_input_info(fields: &VertexInputFields) -> Result<Vec<u8>> {
    let v = version()?;
    let mut f = *fields;
    f.struct_size = std::mem::size_of::<VertexInputFields>() as u32;
    let mut out = vec![0u8; v.vertex_input_info_size as usize];
    // SAFETY: `f` valid; `out` holds `out.len()` writable bytes as declared.
    check(
        unsafe {
            sys::abi_1_7::kyty_shader_vertex_input_info(
                &f,
                out.as_mut_ptr() as *mut c_void,
                out.len() as u32,
            )
        },
        None,
    )?;
    Ok(out)
}

/// This build's `ShaderPixelInputInfo` bytes (the translation input of a pixel stage) from its
/// fields. With a bundle older than ABI 1.7: `Status::Unsupported`.
pub fn pixel_input_info(fields: &PixelInputFields) -> Result<Vec<u8>> {
    let v = version()?;
    let mut f = *fields;
    f.struct_size = std::mem::size_of::<PixelInputFields>() as u32;
    let mut out = vec![0u8; v.pixel_input_info_size as usize];
    // SAFETY: `f` valid; `out` holds `out.len()` writable bytes as declared.
    check(
        unsafe {
            sys::abi_1_7::kyty_shader_pixel_input_info(
                &f,
                out.as_mut_ptr() as *mut c_void,
                out.len() as u32,
            )
        },
        None,
    )?;
    Ok(out)
}

/// A program with GPU-selected call targets (library ABI 1.1): translated per callee set.
pub struct CallProgram(*mut sys::kyty_shader_call_program);
// SAFETY: the handle owns its state; `link` takes &mut self (not thread-safe per program, as the
// header says); release from any thread.
unsafe impl Send for CallProgram {}

/// One callee set of a [`CallProgram`].
pub struct CallLink {
    pub plan: Plan,
    pub link_id: u64,
    /// The linked function code (module ids take it).
    pub function_code: Vec<u32>,
}

impl CallProgram {
    /// `Err(Status::Unsupported)` when the code has no (supported) GPU-selected call.
    pub fn new(input: &TranslateInput<'_>, profile: HostProfile) -> Result<Self> {
        need_lib()?;
        let raw = raw_translate_input(input);
        let mut out = ptr::null_mut();
        let mut err = sys::kyty_shader_error::default();
        // SAFETY: `raw` points to buffers that outlive the call (copied by the library).
        check(
            unsafe { sys::kyty_shader_call_program_create(&raw, profile, &mut out, &mut err) },
            Some(&err),
        )?;
        Ok(Self(out))
    }

    /// [`CallProgram::new`] with translate flags (library ABI >= 1.5; 0 = as `new`).
    pub fn new_flags(input: &TranslateInput<'_>, flags: u32, profile: HostProfile) -> Result<Self> {
        need_lib()?;
        let mut raw = raw_translate_input(input);
        raw.reserved = flags; // ABI >= 1.5 for call programs: `flags`.
        let mut out = ptr::null_mut();
        let mut err = sys::kyty_shader_error::default();
        // SAFETY: `raw` points to buffers that outlive the call (copied by the library).
        check(
            unsafe { sys::kyty_shader_call_program_create(&raw, profile, &mut out, &mut err) },
            Some(&err),
        )?;
        Ok(Self(out))
    }

    /// Resolves the callees for these inputs and returns that link's plan.
    ///
    /// GUEST MEMORY: as [`WalkScratch::walk`] (the x86 walker reads the SRT at guest addresses).
    pub fn link(
        &mut self,
        user_data: &[u32],
        shader_base: u64,
        memory: &dyn GuestReader,
    ) -> Result<CallLink> {
        let mem_ref: &dyn GuestReader = memory;
        // SAFETY: zeroed is a valid bit pattern (null pointers, zeros).
        let mut raw: sys::kyty_shader_walk_input = unsafe { std::mem::zeroed() };
        raw.struct_size = std::mem::size_of::<sys::kyty_shader_walk_input>() as u32;
        raw.user_data = ptr_or_null(user_data);
        raw.user_data_count = user_data.len() as u32;
        raw.shader_base = shader_base;
        raw.memory_user = &mem_ref as *const &dyn GuestReader as *mut c_void;
        raw.read_memory = Some(read_tramp);
        let mut plan = ptr::null_mut();
        let mut link = 0u64;
        let mut code: *const u32 = ptr::null();
        let mut n = 0u32;
        let mut err = sys::kyty_shader_error::default();
        // SAFETY: handle live and exclusively borrowed; `raw` and the reader reference on this
        // stack frame outlive the synchronous call; out pointers are writable.
        let st = unsafe {
            sys::kyty_shader_call_program_link(
                self.0, &raw, &mut plan, &mut link, &mut code, &mut n, &mut err,
            )
        };
        check(st, Some(&err))?;
        let function_code = if code.is_null() {
            Vec::new()
        } else {
            // SAFETY: `n` dwords valid until the next link call (we copy now).
            unsafe { std::slice::from_raw_parts(code, n as usize) }.to_vec()
        };
        Ok(CallLink {
            plan: Plan(plan, PlanAccess::default()),
            link_id: link,
            function_code,
        })
    }
}

impl Drop for CallProgram {
    fn drop(&mut self) {
        // SAFETY: owned handle released once.
        unsafe { sys::kyty_shader_call_program_release(self.0) }
    }
}

impl ProgramKey {
    /// Module id with the linked function code of a call program.
    pub fn module_id_with_code(
        &self,
        push_data_start_dword: u32,
        specialization: &[u8],
        function_code: &[u32],
    ) -> Result<u64> {
        let k = self.raw();
        let mut id = 0u64;
        let mut err = sys::kyty_shader_error::default();
        // SAFETY: all pointers valid for the call.
        let st = unsafe {
            sys::kyty_shader_module_id(
                &k,
                push_data_start_dword,
                specialization.as_ptr(),
                specialization.len(),
                ptr_or_null(function_code),
                function_code.len(),
                &mut id,
                &mut err,
            )
        };
        check(st, Some(&err))?;
        Ok(id)
    }
}

/// Emits a call program's module from a known link (library ABI 1.5, feature `call-link-emit`):
/// `input` as for [`CallProgram::new`], `function_code` the link's linked function code
/// ([`CallLink::function_code`], resolve's call link), `specialization` the walk of that link's plan,
/// `flags` the translate flags (0 = the reference's module and id). The module id equals
/// [`ProgramKey::module_id_with_code`] with that code (for flags 0). `callee_addresses` (optional,
/// one per call site) only name the plan's code reads; `want_plan` also returns the link's plan.
/// Reads no guest memory; thread-safe. With a bundle older than ABI 1.5 it returns
/// `Status::Unsupported` (see psvi-shader-sys `abi_1_5`).
#[allow(clippy::too_many_arguments)]
pub fn call_link_emit(
    input: &TranslateInput<'_>,
    flags: u32,
    profile: HostProfile,
    function_code: &[u32],
    callee_addresses: &[u64],
    specialization: &[u8],
    window: PushWindow,
    want_plan: bool,
) -> Result<(Module, Option<Plan>)> {
    need_lib()?;
    let mut raw = raw_translate_input(input);
    raw.reserved = flags; // ABI >= 1.4: `flags`.
    let mut module = ptr::null_mut();
    let mut plan = ptr::null_mut();
    let mut err = sys::kyty_shader_error::default();
    // SAFETY: every pointer references a live slice or local for the duration of the synchronous
    // call; the library copies what it keeps and writes only the out pointers.
    let st = unsafe {
        sys::abi_1_5::kyty_shader_call_link_emit(
            &raw,
            profile,
            ptr_or_null(function_code),
            function_code.len() as u32,
            ptr_or_null(callee_addresses),
            callee_addresses.len() as u32,
            ptr_or_null(specialization),
            specialization.len(),
            window,
            &mut module,
            if want_plan { &mut plan } else { ptr::null_mut() },
            &mut err,
        )
    };
    check(st, Some(&err))?;
    let plan = (!plan.is_null()).then(|| Plan(plan, PlanAccess::default()));
    Ok((Module(module), plan))
}

/// A translated program with its resource plan.
pub struct Program(*mut sys::kyty_shader_program);
// SAFETY: header: translate/emit are safe concurrently on the same program; release from any thread.
unsafe impl Send for Program {}
unsafe impl Sync for Program {}

impl Program {
    /// A plan handle sharing the program's plan.
    pub fn plan(&self) -> Result<Plan> {
        let mut out = ptr::null_mut();
        // SAFETY: self.0 live; out receives a new plan handle.
        check(
            unsafe { sys::kyty_shader_program_get_plan(self.0, &mut out) },
            None,
        )?;
        Ok(Plan(out, PlanAccess::default()))
    }

    /// Emits SPIR-V for one specialization (a later emit re-translates first; see header).
    pub fn emit(
        &self,
        specialization: &[u8],
        window: PushWindow,
        profile: HostProfile,
    ) -> Result<Module> {
        let mut out = ptr::null_mut();
        let mut err = sys::kyty_shader_error::default();
        // SAFETY: the header allows concurrent emits on one program; the C side takes a non-const
        // pointer only to hand out its cached translation under its own lock.
        let st = unsafe {
            sys::kyty_shader_emit(
                self.0,
                specialization.as_ptr(),
                specialization.len(),
                window,
                profile,
                &mut out,
                &mut err,
            )
        };
        check(st, Some(&err))?;
        Ok(Module(out))
    }
}
impl Drop for Program {
    fn drop(&mut self) {
        // SAFETY: owned handle, released once, no other user (we have &mut).
        unsafe { sys::kyty_shader_program_release(self.0) }
    }
}

/// A resource plan (the walker).
pub struct Plan(*mut sys::kyty_shader_plan, PlanAccess);

/// Per-plan cache of the resource access views (built on first use).
#[derive(Default)]
struct PlanAccess {
    buffers: std::sync::OnceLock<Vec<Access>>,
    images: std::sync::OnceLock<Vec<Access>>,
}
// SAFETY: header: plans are immutable; concurrent walks of one plan are safe with distinct scratches.
unsafe impl Send for Plan {}
unsafe impl Sync for Plan {}

/// What a plan's resource root is accessed for (library ABI 1.1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Access {
    pub read: bool,
    pub written: bool,
    pub atomic: bool,
}

impl Plan {
    /// Access of each buffer root as translated, in walk index order (library ABI 1.1; empty in
    /// stub builds). Walk-appended buffers take their `indirect_root`'s access.
    pub fn buffer_access(&self) -> &[Access] {
        self.1.buffers.get_or_init(|| self.compute_buffer_access())
    }

    /// Access of each image root as translated (see [`Plan::buffer_access`]).
    pub fn image_access(&self) -> &[Access] {
        self.1.images.get_or_init(|| self.compute_image_access())
    }

    fn compute_buffer_access(&self) -> Vec<Access> {
        let mut n = 0u32;
        // SAFETY: plan live; the returned array lives as long as the plan and `n` entries are
        // readable per the header (null when empty).
        let p = unsafe { sys::kyty_shader_plan_buffers(self.0, &mut n) };
        if p.is_null() {
            return Vec::new();
        }
        // SAFETY: see above.
        let s = unsafe { std::slice::from_raw_parts(p, n as usize) };
        s.iter()
            .map(|b| Access {
                read: b.flags & sys::KYTY_SHADER_BUFFER_READ != 0,
                written: b.flags & sys::KYTY_SHADER_BUFFER_WRITTEN != 0,
                atomic: b.flags & sys::KYTY_SHADER_BUFFER_ATOMIC != 0,
            })
            .collect()
    }

    fn compute_image_access(&self) -> Vec<Access> {
        let mut n = 0u32;
        // SAFETY: as buffer_access.
        let p = unsafe { sys::kyty_shader_plan_images(self.0, &mut n) };
        if p.is_null() {
            return Vec::new();
        }
        // SAFETY: as buffer_access.
        let s = unsafe { std::slice::from_raw_parts(p, n as usize) };
        s.iter()
            .map(|m| Access {
                read: m.flags & sys::KYTY_SHADER_IMAGE_READ != 0,
                written: m.flags & sys::KYTY_SHADER_IMAGE_WRITTEN != 0,
                atomic: m.flags & sys::KYTY_SHADER_IMAGE_ATOMIC != 0,
            })
            .collect()
    }

    /// Static FORWARDED flattened-SRT words (dword offsets; library ABI >= 1.5, empty before).
    pub fn forwarded_words(&self) -> Vec<u32> {
        let mut n = 0u32;
        // SAFETY: self.0 live; the returned array lives as long as the plan and is copied now.
        let p = unsafe { sys::abi_1_5::kyty_shader_plan_forwarded_words(self.0, &mut n) };
        module_slice(p, n as usize).to_vec()
    }

    pub fn info(&self) -> Result<PlanInfo> {
        let mut i = PlanInfo {
            struct_size: std::mem::size_of::<PlanInfo>() as u32,
            ..Default::default()
        };
        // SAFETY: self.0 live, `i` writable with struct_size set.
        check(
            unsafe { sys::kyty_shader_plan_get_info(self.0, &mut i) },
            None,
        )?;
        Ok(i)
    }

    pub fn serialize(&self) -> Result<Blob> {
        let mut out = ptr::null_mut();
        let mut err = sys::kyty_shader_error::default();
        // SAFETY: self.0 live.
        check(
            unsafe { sys::kyty_shader_plan_serialize(self.0, &mut out, &mut err) },
            Some(&err),
        )?;
        Ok(Blob(out))
    }

    /// LoadResourcePlan: rebuilds the JIT walker.
    pub fn deserialize(bytes: &[u8]) -> Result<Plan> {
        need_lib()?;
        let mut out = ptr::null_mut();
        let mut err = sys::kyty_shader_error::default();
        // SAFETY: bytes valid for the call.
        check(
            unsafe {
                sys::kyty_shader_plan_deserialize(bytes.as_ptr(), bytes.len(), &mut out, &mut err)
            },
            Some(&err),
        )?;
        Ok(Plan(out, PlanAccess::default()))
    }
}
impl Drop for Plan {
    fn drop(&mut self) {
        // SAFETY: owned handle released once.
        unsafe { sys::kyty_shader_plan_release(self.0) }
    }
}

/// An emitted module (SPIR-V + compiled info).
pub struct Module(*mut sys::kyty_shader_module);
// SAFETY: immutable after creation, thread-safe accessors (header).
unsafe impl Send for Module {}
unsafe impl Sync for Module {}

fn module_slice<T>(p: *const T, n: usize) -> &'static [T] {
    if p.is_null() || n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(p, n) }
    }
}

/// One stage output of a module (`IR::StageOutput`).
pub use sys::kyty_shader_stage_output as StageOutput;

/// `IR::StageOutputKind` values of [`StageOutput::kind`].
pub mod output_kind {
    pub const POSITION: u32 = 0;
    pub const PARAMETER: u32 = 1;
    pub const MRT: u32 = 2;
    pub const OBJECT_PRIMITIVE_ID: u32 = 3;
    pub const DEPTH: u32 = 4;
    pub const SAMPLE_MASK: u32 = 5;
    pub const POINT_SIZE: u32 = 6;
    pub const CLIP_DISTANCE: u32 = 7;
    pub const CULL_DISTANCE: u32 = 8;
    pub const LAYER: u32 = 9;
    pub const VIEWPORT_INDEX: u32 = 10;
}

impl Module {
    /// The flattened-SRT slot pairs (low, high) holding the guest TLAS header address of each
    /// ray-query context, in context order (`program.info.ray_query_tlases`,
    /// RayQueryTraversal.cpp:1486-1493); empty unless the profile enabled ray queries and a walk
    /// was lowered.
    pub fn ray_query_tlases(&self) -> Vec<(u32, u32)> {
        let mut n = 0u32;
        // SAFETY: pointer lives as long as the module; copied before returning.
        let p = unsafe { sys::kyty_shader_module_ray_query_tlases(self.0, &mut n) };
        module_slice(p, 2 * n as usize).chunks_exact(2).map(|c| (c[0], c[1])).collect()
    }

    pub fn spirv(&self) -> &[u32] {
        let mut n = 0usize;
        // SAFETY: pointer lives as long as the module; the returned slice borrows self.
        let p = unsafe { sys::kyty_shader_module_spirv(self.0, &mut n) };
        module_slice(p, n)
    }

    pub fn info(&self) -> Result<ModuleInfo> {
        // SAFETY: ModuleInfo is plain old data (integers/arrays); zeroed is a valid value.
        let mut i: ModuleInfo = unsafe { std::mem::zeroed() };
        i.struct_size = std::mem::size_of::<ModuleInfo>() as u32;
        // SAFETY: self.0 live, `i` writable.
        check(
            unsafe { sys::kyty_shader_module_get_info(self.0, &mut i) },
            None,
        )?;
        Ok(i)
    }

    /// The serialized ResourceSpecialization of the module.
    pub fn specialization(&self) -> &[u8] {
        let mut n = 0usize;
        // SAFETY: as spirv().
        let p = unsafe { sys::kyty_shader_module_specialization(self.0, &mut n) };
        module_slice(p, n)
    }

    /// The module's stage outputs (ABI 1.3; `StageOutput::kind` is one of the `output_kind`
    /// constants).
    pub fn outputs(&self) -> Result<Vec<StageOutput>> {
        let mut n = 0u32;
        // SAFETY: self.0 live; a null buffer with capacity 0 only reports the count.
        check(
            unsafe { sys::kyty_shader_module_get_outputs(self.0, std::ptr::null_mut(), 0, &mut n) },
            None,
        )?;
        let mut v = vec![StageOutput::default(); n as usize];
        // SAFETY: `v` has room for `n` entries.
        check(
            unsafe { sys::kyty_shader_module_get_outputs(self.0, v.as_mut_ptr(), n, &mut n) },
            None,
        )?;
        v.truncate(n as usize);
        Ok(v)
    }

    /// The serialized CompiledShaderInfo.
    pub fn info_blob(&self) -> &[u8] {
        let mut n = 0usize;
        // SAFETY: as spirv().
        let p = unsafe { sys::kyty_shader_module_info_blob(self.0, &mut n) };
        module_slice(p, n)
    }
}
impl Drop for Module {
    fn drop(&mut self) {
        // SAFETY: owned handle released once.
        unsafe { sys::kyty_shader_module_release(self.0) }
    }
}

// ------------------------------------------------------------------------------------------
// Walk

/// Guest memory for the materializer's table reads (`read_memory`). May be called from the
/// library's fault handler (signal context) when that is installed: implementations must not
/// take locks the walking thread could already hold.
pub trait GuestReader: Sync {
    /// Fills `out` with the dwords at `address`; false when not readable.
    fn read(&self, address: u64, out: &mut [u32]) -> bool;
}

/// An image-heap request (`kyty_shader_image_heap_request`).
pub use sys::kyty_shader_image_heap_request as ImageHeapRequest;

/// The host side of the image heap (IR::ImageHeapSource::Acquire): keeps a big descriptor table
/// resident and answers with the device address of its slot words and one representative
/// descriptor per kind. Called synchronously during a walk.
pub trait ImageHeapSource: Sync {
    /// `None`: the table is not kept resident (the walk then treats the root as not resident).
    fn acquire(&self, request: &ImageHeapRequest) -> Option<ImageHeapView<'_>>;
}

/// The answer to an [`ImageHeapRequest`].
#[derive(Clone, Copy, Debug)]
pub struct ImageHeapView<'a> {
    pub slots: u64,
    pub slot_count: u32,
    pub kinds: &'a [Descriptor],
}

/// The host side of GPU-reported buffer heap rows (IR::HeapRowSource). Called synchronously.
pub trait HeapRowSource: Sync {
    /// The rows the GPU reported for a root selecting among `count` rows, and the report bit of
    /// row 0 (`first`); `None` when the root cannot report. The slice must borrow `self`.
    fn acquire(&self, shader: u64, source: u32, count: u64) -> Option<(u32, &[u32])>;
    /// A reported row that cannot be bound.
    fn reject(&self, _shader: u64, _source: u32, _row: u32, _value: &Descriptor, _reason: &str) {}
}

/// Per-walk inputs.
#[derive(Clone, Copy)]
pub struct WalkInput<'a> {
    pub flags: u32,
    pub user_data: &'a [u32],
    pub shader_base: u64,
    pub memory: Option<&'a dyn GuestReader>,
    pub workgroup_counts: Option<[u32; 3]>,
    pub indirect_args_address: u64,
    pub image_heap: Option<&'a dyn ImageHeapSource>,
    pub heap_rows: Option<&'a dyn HeapRowSource>,
}

/// Bit 31 of [`ImageHeapRequest::root_key`]: the key is valid (library ABI 1.1).
pub const HEAP_ROOT_VALID: u32 = sys::KYTY_SHADER_HEAP_ROOT_VALID;

/// The translator's classification of one image-heap table entry for a heap root
/// (`IR::ImageHeapKind`): 0 = reads as null (`value` is then zeroed, as the host heap does), else
/// `1 + 2 * numeric class + cube`. `root_key` comes from [`ImageHeapRequest::root_key`]. Pure;
/// returns 0 in stub builds and for an invalid key.
pub fn image_heap_kind(root_key: u32, value: &mut Descriptor) -> u32 {
    // SAFETY: `value` is a valid, writable descriptor for the duration of the call; the function
    // touches nothing else (pure, thread-safe per the header).
    unsafe { sys::kyty_shader_image_heap_kind(root_key, value) }
}

/// What a vertex module depends on of a raw buffer format (the program key's per-attribute format
/// word): `component count | component type << 3` (library ABI 1.1). 0 in stub builds.
pub fn vertex_fetch_format(raw_format: u32) -> u32 {
    // SAFETY: pure function of its argument.
    unsafe { sys::kyty_shader_vertex_fetch_format(raw_format) }
}

pub const WALK_DIRECT_TABLE_READS: u32 = sys::KYTY_SHADER_WALK_DIRECT_TABLE_READS;
pub const WALK_CAPTURE_SPECIALIZATION_READS: u32 =
    sys::KYTY_SHADER_WALK_CAPTURE_SPECIALIZATION_READS;
pub const WALK_SPECULATIVE: u32 = sys::KYTY_SHADER_WALK_SPECULATIVE;
/// ABI 1.2: no walker-load list in the output (saves a copy per walk); older libraries ignore it.
pub const WALK_SKIP_LOADS: u32 = sys::KYTY_SHADER_WALK_SKIP_LOADS;

unsafe extern "C" fn read_tramp(
    user: *mut c_void,
    address: u64,
    values: *mut u32,
    count: u32,
) -> c_int {
    if user.is_null() || values.is_null() {
        return 0;
    }
    // SAFETY: `user` is the address of a `&dyn GuestReader` on the stack of `WalkScratch::walk`,
    // which outlives the C walk call that invokes this callback synchronously; `values` points to
    // `count` writable dwords per the header.
    let reader: &&dyn GuestReader = unsafe { &*(user as *const &dyn GuestReader) };
    let out = unsafe { std::slice::from_raw_parts_mut(values, count as usize) };
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| reader.read(address, out)))
        .unwrap_or(false) as c_int
}

unsafe extern "C" fn heap_tramp(
    user: *mut c_void,
    request: *const sys::kyty_shader_image_heap_request,
    view: *mut sys::kyty_shader_image_heap_view,
) -> c_int {
    if user.is_null() || request.is_null() || view.is_null() {
        return 0;
    }
    // SAFETY: as read_tramp: `user` is a `&dyn ImageHeapSource` that outlives the walk; the
    // returned `kinds` borrow that source, so they stay valid until the walk returns as required.
    let src: &&dyn ImageHeapSource = unsafe { &*(user as *const &dyn ImageHeapSource) };
    let req = unsafe { &*request };
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| src.acquire(req)))
        .ok()
        .flatten();
    match r {
        Some(v) => {
            // SAFETY: `view` is writable per the header.
            unsafe {
                *view = sys::kyty_shader_image_heap_view {
                    slots: v.slots,
                    slot_count: v.slot_count,
                    kind_count: v.kinds.len() as u32,
                    kinds: ptr_or_null(v.kinds),
                };
            }
            1
        }
        None => 0,
    }
}

unsafe extern "C" fn rows_tramp(
    user: *mut c_void,
    shader: u64,
    source: u32,
    count: u64,
    first: *mut u32,
    rows: *mut *const u32,
    row_count: *mut u32,
) -> c_int {
    if user.is_null() || first.is_null() || rows.is_null() || row_count.is_null() {
        return 0;
    }
    // SAFETY: `user` is a `&dyn HeapRowSource` on the walk's stack frame (outlives the call); the
    // out pointers are writable per the header; the rows slice borrows the source, which outlives
    // the walk call as required.
    let src: &&dyn HeapRowSource = unsafe { &*(user as *const &dyn HeapRowSource) };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        src.acquire(shader, source, count)
    }))
    .ok()
    .flatten()
    {
        Some((f, r)) => {
            unsafe {
                *first = f;
                *rows = ptr_or_null(r);
                *row_count = r.len() as u32;
            }
            1
        }
        None => 0,
    }
}

unsafe extern "C" fn reject_tramp(
    user: *mut c_void,
    shader: u64,
    source: u32,
    row: u32,
    value: *const sys::kyty_shader_descriptor,
    reason: *const c_char,
    reason_size: usize,
) {
    if user.is_null() || value.is_null() {
        return;
    }
    // SAFETY: as rows_tramp; `reason` points to `reason_size` bytes (not NUL-terminated).
    let src: &&dyn HeapRowSource = unsafe { &*(user as *const &dyn HeapRowSource) };
    let text = if reason.is_null() {
        String::new()
    } else {
        String::from_utf8_lossy(unsafe {
            std::slice::from_raw_parts(reason as *const u8, reason_size)
        })
        .into_owned()
    };
    let v = unsafe { &*value };
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        src.reject(shader, source, row, v, &text)
    }));
}

/// Per-thread walk state. `Send` (may move between threads), not `Sync`.
pub struct WalkScratch {
    raw: *mut sys::kyty_shader_walk_scratch,
    _not_sync: PhantomData<std::cell::Cell<()>>,
}
// SAFETY: a scratch is used by one thread at a time (enforced by &mut self in walk); the header
// allows releasing handles from any thread.
unsafe impl Send for WalkScratch {}

impl WalkScratch {
    pub fn new() -> Result<Self> {
        need_lib()?;
        let mut out = ptr::null_mut();
        // SAFETY: out receives a new scratch.
        check(
            unsafe { sys::kyty_shader_walk_scratch_create(&mut out) },
            None,
        )?;
        Ok(Self {
            raw: out,
            _not_sync: PhantomData,
        })
    }

    /// Walks `plan` for one draw/dispatch.
    ///
    /// GUEST MEMORY: the x86 walker dereferences guest virtual addresses as host pointers. The
    /// caller must have guest memory mapped at the guest addresses in this process (or a
    /// [`WalkerGuard`] / fault handler serving the loads), otherwise the process faults. This is
    /// why this function is safe to call only in a process set up that way; see `psvi-guestmap`.
    pub fn walk<'s>(&'s mut self, plan: &Plan, input: &WalkInput<'_>) -> Result<WalkOutput<'s>> {
        let mem_ref: Option<&dyn GuestReader> = input.memory;
        let heap_ref: Option<&dyn ImageHeapSource> = input.image_heap;
        let rows_ref: Option<&dyn HeapRowSource> = input.heap_rows;
        let wg = input.workgroup_counts;
        let raw_in = sys::kyty_shader_walk_input {
            struct_size: std::mem::size_of::<sys::kyty_shader_walk_input>() as u32,
            flags: input.flags,
            user_data: ptr_or_null(input.user_data),
            user_data_count: input.user_data.len() as u32,
            reserved0: 0,
            shader_base: input.shader_base,
            memory_user: mem_ref.as_ref().map_or(ptr::null_mut(), |r| {
                r as *const &dyn GuestReader as *mut c_void
            }),
            read_memory: if mem_ref.is_some() {
                Some(read_tramp)
            } else {
                None
            },
            workgroup_counts: wg.as_ref().map_or(ptr::null(), |w| w.as_ptr()),
            indirect_args_address: input.indirect_args_address,
            image_heap_user: heap_ref.as_ref().map_or(ptr::null_mut(), |r| {
                r as *const &dyn ImageHeapSource as *mut c_void
            }),
            image_heap: if heap_ref.is_some() {
                Some(heap_tramp)
            } else {
                None
            },
            heap_rows_user: rows_ref.as_ref().map_or(ptr::null_mut(), |r| {
                r as *const &dyn HeapRowSource as *mut c_void
            }),
            heap_rows: if rows_ref.is_some() {
                Some(rows_tramp)
            } else {
                None
            },
            heap_row_reject: if rows_ref.is_some() {
                Some(reject_tramp)
            } else {
                None
            },
        };
        // SAFETY: zeroed is a valid bit pattern for the output struct (null pointers, zeros).
        let mut out: sys::kyty_shader_walk_output = unsafe { std::mem::zeroed() };
        let mut err = sys::kyty_shader_error::default();
        // SAFETY: plan and scratch are live; `raw_in` and everything it points to (user data,
        // workgroup counts, the reader/heap references on this stack frame) outlive the call;
        // the guest-memory precondition is documented on this function and is the caller's.
        let st = unsafe { sys::kyty_shader_walk(plan.0, &raw_in, self.raw, &mut out, &mut err) };
        check(st, Some(&err))?;
        Ok(WalkOutput {
            raw: out,
            _scratch: PhantomData,
        })
    }
}
impl Drop for WalkScratch {
    fn drop(&mut self) {
        // SAFETY: owned handle released once.
        unsafe { sys::kyty_shader_walk_scratch_release(self.raw) }
    }
}

/// An indirect descriptor table of a walk.
#[derive(Clone, Copy, Debug)]
pub struct IndirectTable<'a> {
    pub root_resource: u32,
    pub header_word: u32,
    pub entries: &'a [Descriptor],
    pub class_index: &'a [u32],
}

/// What one walk produced; borrows the scratch until its next walk.
pub struct WalkOutput<'s> {
    raw: sys::kyty_shader_walk_output,
    _scratch: PhantomData<&'s mut WalkScratch>,
}

fn out_slice<'s, T>(p: *const T, n: u32) -> &'s [T] {
    // SAFETY: the header says these arrays are owned by the scratch and valid until its next walk
    // or release; the 's borrow of the scratch enforces exactly that.
    if p.is_null() || n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(p, n as usize) }
    }
}

impl<'s> WalkOutput<'s> {
    pub fn buffers(&self) -> &'s [Descriptor] {
        out_slice(self.raw.buffers, self.raw.buffer_count)
    }
    pub fn images(&self) -> &'s [Descriptor] {
        out_slice(self.raw.images, self.raw.image_count)
    }
    pub fn samplers(&self) -> &'s [Descriptor] {
        out_slice(self.raw.samplers, self.raw.sampler_count)
    }
    pub fn flattened_srt(&self) -> &'s [u32] {
        out_slice(self.raw.flattened_srt, self.raw.flattened_srt_count)
    }
    pub fn indirect_tables(&self) -> Vec<IndirectTable<'s>> {
        out_slice(self.raw.indirect_tables, self.raw.indirect_table_count)
            .iter()
            .map(|t| IndirectTable {
                root_resource: t.root_resource,
                header_word: t.header_word,
                entries: out_slice(t.entries, t.entry_count),
                class_index: out_slice(t.class_index, t.class_index_count),
            })
            .collect()
    }
    /// (address, bytes) pairs.
    pub fn specialization_reads(&self) -> &'s [u64] {
        out_slice(
            self.raw.specialization_reads,
            self.raw.specialization_read_count.saturating_mul(2),
        )
    }
    pub fn branch_union(&self) -> u32 {
        self.raw.branch_union
    }
    pub fn uniform_fill(&self) -> UniformFill {
        self.raw.uniform_fill
    }
    pub fn gpu_forward_count(&self) -> u32 {
        self.raw.gpu_forward_count
    }
    /// The serialized ResourceSpecialization (selects the module).
    pub fn specialization(&self) -> &'s [u8] {
        if self.raw.specialization.is_null() || self.raw.specialization_size == 0 {
            &[]
        } else {
            // SAFETY: as out_slice.
            unsafe {
                std::slice::from_raw_parts(self.raw.specialization, self.raw.specialization_size)
            }
        }
    }
    pub fn specialization_hash(&self) -> u64 {
        self.raw.specialization_hash
    }
    /// Number of guest loads the walker made (also with [`WALK_SKIP_LOADS`]).
    pub fn walker_load_count(&self) -> u32 {
        self.raw.walker_load_count
    }
    /// Every walker load: (address, value) pairs flattened (value in the low 32 bits); empty
    /// with [`WALK_SKIP_LOADS`].
    pub fn walker_loads(&self) -> &'s [u64] {
        out_slice(
            self.raw.walker_loads,
            self.raw.walker_load_count.saturating_mul(2),
        )
    }
}

// ------------------------------------------------------------------------------------------
// Store

/// Kind of a store record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordKind {
    Module,
    GraphicsPipeline,
    TessellationLayout,
    FailedProgram,
    Other(u32),
}

/// One store record's index fields (owned copy).
#[derive(Clone, Debug)]
pub struct StoreRecord {
    pub kind: RecordKind,
    pub spirv_words: u32,
    pub key: ProgramKey,
    pub module_id: u64,
    pub plan_size: u32,
    pub pipeline_key: Vec<u8>,
}

/// Store header facts.
#[derive(Clone, Copy, Debug)]
pub struct StoreInfo {
    pub max_compute_shared_memory: u32,
    pub keyed_stamp: u64,
    pub profile: HostProfile,
    pub file_size: u64,
    pub valid_bytes: u64,
    pub record_count: u32,
    pub module_count: u32,
    pub pipeline_count: u32,
    pub layout_count: u32,
    pub failed_count: u32,
}

fn cpath(path: &Path) -> Result<CString> {
    CString::new(path.as_os_str().as_encoded_bytes())
        .map_err(|_| Error::Argument("path contains NUL".into()))
}

/// Read-only shader store (`.shaders`).
pub struct Store(*mut sys::kyty_shader_store);
// SAFETY: immutable after open, usable from any number of threads (header).
unsafe impl Send for Store {}
unsafe impl Sync for Store {}

impl Store {
    pub fn open(path: &Path) -> Result<Store> {
        need_lib()?;
        let c = cpath(path)?;
        let mut out = ptr::null_mut();
        let mut err = sys::kyty_shader_error::default();
        // SAFETY: c is a NUL-terminated path valid for the call.
        check(
            unsafe { sys::kyty_shader_store_open(c.as_ptr(), &mut out, &mut err) },
            Some(&err),
        )?;
        Ok(Store(out))
    }

    pub fn info(&self) -> Result<StoreInfo> {
        // SAFETY: plain-data struct; zeroed valid.
        let mut i: sys::kyty_shader_store_info = unsafe { std::mem::zeroed() };
        i.struct_size = std::mem::size_of::<sys::kyty_shader_store_info>() as u32;
        // SAFETY: self.0 live.
        check(
            unsafe { sys::kyty_shader_store_get_info(self.0, &mut i) },
            None,
        )?;
        Ok(StoreInfo {
            max_compute_shared_memory: i.max_compute_shared_memory,
            keyed_stamp: i.keyed_stamp,
            profile: i.profile,
            file_size: i.file_size,
            valid_bytes: i.valid_bytes,
            record_count: i.record_count,
            module_count: i.module_count,
            pipeline_count: i.pipeline_count,
            layout_count: i.layout_count,
            failed_count: i.failed_count,
        })
    }

    pub fn record(&self, index: u32) -> Result<StoreRecord> {
        // SAFETY: plain-data struct (null pointers valid).
        let mut r: sys::kyty_shader_store_record = unsafe { std::mem::zeroed() };
        // SAFETY: self.0 live, r writable.
        check(
            unsafe { sys::kyty_shader_store_get_record(self.0, index, &mut r) },
            None,
        )?;
        let kind = match r.type_ {
            sys::KYTY_SHADER_RECORD_MODULE => RecordKind::Module,
            sys::KYTY_SHADER_RECORD_GRAPHICS_PIPELINE => RecordKind::GraphicsPipeline,
            sys::KYTY_SHADER_RECORD_TESSELLATION_LAYOUT => RecordKind::TessellationLayout,
            sys::KYTY_SHADER_RECORD_FAILED_PROGRAM => RecordKind::FailedProgram,
            o => RecordKind::Other(o),
        };
        Ok(StoreRecord {
            kind,
            spirv_words: r.spirv_words,
            // SAFETY: static_state is owned by the store, valid while it is open.
            key: unsafe { ProgramKey::from_raw(&r.key) },
            module_id: r.module_id,
            plan_size: r.plan_size,
            pipeline_key: module_slice(r.pipeline_key, r.pipeline_key_size as usize).to_vec(),
        })
    }

    pub fn find_module(&self, module_id: u64) -> Result<u32> {
        let mut i = 0u32;
        // SAFETY: self.0 live.
        check(
            unsafe { sys::kyty_shader_store_find_module(self.0, module_id, &mut i) },
            None,
        )?;
        Ok(i)
    }

    pub fn find_program(&self, key: &ProgramKey) -> Result<u32> {
        let k = key.raw();
        let mut i = 0u32;
        // SAFETY: k borrows key for the call.
        check(
            unsafe { sys::kyty_shader_store_find_program(self.0, &k, &mut i) },
            None,
        )?;
        Ok(i)
    }

    pub fn load_module(&self, index: u32) -> Result<Module> {
        let mut out = ptr::null_mut();
        let mut err = sys::kyty_shader_error::default();
        // SAFETY: self.0 live.
        check(
            unsafe { sys::kyty_shader_store_load_module(self.0, index, &mut out, &mut err) },
            Some(&err),
        )?;
        Ok(Module(out))
    }

    pub fn load_plan(&self, index: u32) -> Result<Plan> {
        let mut out = ptr::null_mut();
        let mut err = sys::kyty_shader_error::default();
        // SAFETY: self.0 live.
        check(
            unsafe { sys::kyty_shader_store_load_plan(self.0, index, &mut out, &mut err) },
            Some(&err),
        )?;
        Ok(Plan(out, PlanAccess::default()))
    }
}
impl Drop for Store {
    fn drop(&mut self) {
        // SAFETY: owned handle closed once.
        unsafe { sys::kyty_shader_store_close(self.0) }
    }
}

/// [`VersionInfo::capabilities`] bit: the library has [`StoreWriter`] (ABI 1.6).
pub const CAP_STORE_WRITER: u64 = sys::KYTY_SHADER_CAP_STORE_WRITER;

/// Appends module records to the file of an open [`Store`] (library ABI 1.6), as the emulator
/// stores the modules it translates: the same records, frames and writer lock (`<file>.lock`),
/// so a reader that opens the store later (the emulator's warm-up, [`Store::open`]) sees them.
/// Holds the lock until dropped. With a bundle older than ABI 1.6 [`StoreWriter::open`] fails with
/// `Status::Unsupported` (see psvi-shader-sys `abi_1_6`).
pub struct StoreWriter(*mut sys::kyty_shader_store_writer);
// SAFETY: header: a writer may be used from any thread, its calls serialized by its own lock;
// closed from any thread.
unsafe impl Send for StoreWriter {}
unsafe impl Sync for StoreWriter {}

impl StoreWriter {
    /// Opens `store`'s file for appending. `Status::Busy`: another writer (an emulator run of
    /// this store, a precompile) holds it, try later; `Status::Decode`: the file was reset or
    /// replaced since `store` was opened.
    pub fn open(store: &Store) -> Result<StoreWriter> {
        need_lib()?;
        let mut out = ptr::null_mut();
        let mut err = sys::kyty_shader_error::default();
        // SAFETY: store.0 live for the call; the writer keeps no reference to it.
        check(
            unsafe { sys::abi_1_6::kyty_shader_store_writer_open(store.0, &mut out, &mut err) },
            Some(&err),
        )?;
        Ok(StoreWriter(out))
    }

    /// Appends one module of program `key` with the program's `plan` (synchronous: compression
    /// and one file write). A module the file holds already is skipped (`Ok`). Refused
    /// (`Status::InvalidArgument`): a module whose id is not the store formula's for `key`
    /// (variants, call links), or made with another host profile than the store header's.
    pub fn append_module(&self, key: &ProgramKey, plan: &Plan, module: &Module) -> Result<()> {
        let k = key.raw();
        let mut err = sys::kyty_shader_error::default();
        // SAFETY: all handles live for the synchronous call; k borrows key.
        check(
            unsafe {
                sys::abi_1_6::kyty_shader_store_append_module(self.0, &k, plan.0, module.0, &mut err)
            },
            Some(&err),
        )
    }

    /// Module records this writer appended (skipped duplicates not counted).
    pub fn appended(&self) -> u32 {
        // SAFETY: self.0 live.
        unsafe { sys::abi_1_6::kyty_shader_store_writer_appended(self.0) }
    }
}

impl Drop for StoreWriter {
    fn drop(&mut self) {
        // SAFETY: owned handle closed once (flushes, closes, releases the lock).
        unsafe { sys::abi_1_6::kyty_shader_store_writer_close(self.0) }
    }
}

// ------------------------------------------------------------------------------------------
// Recipes

/// Read-only recipes file (`.recipes`).
pub struct Recipes(*mut sys::kyty_shader_recipes);
// SAFETY: immutable after open (header).
unsafe impl Send for Recipes {}
unsafe impl Sync for Recipes {}

/// One recipe (borrowed from the recipes handle).
#[derive(Clone, Debug)]
pub struct Recipe<'a> {
    pub key: ProgramKey,
    pub wave_size: u32,
    pub user_data_base: u32,
    pub user_data: &'a [u32],
    pub code: &'a [u32],
    pub back_code: &'a [u32],
    pub window: PushWindow,
    pub specialization: &'a [u8],
    pub module_id: u64,
    pub input_info: &'a [u8],
    pub input_info_usable: bool,
    raw: sys::kyty_shader_recipe,
}

impl Recipe<'_> {
    /// Translates this recipe (the library fills the translate input from it).
    pub fn translate(&self, profile: HostProfile) -> Result<Program> {
        // SAFETY: plain-data struct; zeroed valid.
        let mut ti: sys::kyty_shader_translate_input = unsafe { std::mem::zeroed() };
        ti.struct_size = std::mem::size_of::<sys::kyty_shader_translate_input>() as u32;
        // SAFETY: raw recipe pointers alias the open recipes handle borrowed by 'a.
        check(
            unsafe { sys::kyty_shader_recipe_translate_input(&self.raw, &mut ti) },
            None,
        )?;
        translate_raw(&ti, profile)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RecipesInfo {
    pub code_count: u32,
    pub variant_count: u32,
    pub pipeline_count: u32,
    pub file_size: u64,
    pub valid_bytes: u64,
}

impl Recipes {
    pub fn open(path: &Path) -> Result<Recipes> {
        need_lib()?;
        let c = cpath(path)?;
        let mut out = ptr::null_mut();
        let mut err = sys::kyty_shader_error::default();
        // SAFETY: c valid for the call.
        check(
            unsafe { sys::kyty_shader_recipes_open(c.as_ptr(), &mut out, &mut err) },
            Some(&err),
        )?;
        Ok(Recipes(out))
    }

    pub fn info(&self) -> Result<RecipesInfo> {
        let mut i = sys::kyty_shader_recipes_info {
            struct_size: std::mem::size_of::<sys::kyty_shader_recipes_info>() as u32,
            ..Default::default()
        };
        // SAFETY: self.0 live.
        check(
            unsafe { sys::kyty_shader_recipes_get_info(self.0, &mut i) },
            None,
        )?;
        Ok(RecipesInfo {
            code_count: i.code_count,
            variant_count: i.variant_count,
            pipeline_count: i.pipeline_count,
            file_size: i.file_size,
            valid_bytes: i.valid_bytes,
        })
    }

    pub fn get(&self, index: u32) -> Result<Recipe<'_>> {
        // SAFETY: plain-data struct.
        let mut r: sys::kyty_shader_recipe = unsafe { std::mem::zeroed() };
        // SAFETY: self.0 live.
        check(
            unsafe { sys::kyty_shader_recipes_get(self.0, index, &mut r) },
            None,
        )?;
        Ok(Recipe {
            // SAFETY: static_state owned by the recipes handle.
            key: unsafe { ProgramKey::from_raw(&r.key) },
            wave_size: r.wave_size,
            user_data_base: r.user_data_base,
            user_data: module_slice(r.user_data, r.user_data_count as usize),
            code: module_slice(r.code, r.code_dwords as usize),
            back_code: module_slice(r.back_code, r.back_code_dwords as usize),
            window: r.window,
            specialization: module_slice(r.specialization, r.specialization_size as usize),
            module_id: r.module_id,
            input_info: module_slice(r.input_info, r.input_info_size as usize),
            input_info_usable: r.input_info_usable != 0,
            raw: r,
        })
    }

    pub fn pipeline(&self, index: u32) -> Result<&[u8]> {
        let mut p: *const u8 = ptr::null();
        let mut n = 0u32;
        // SAFETY: self.0 live; the key bytes live as long as the handle.
        check(
            unsafe { sys::kyty_shader_recipes_get_pipeline(self.0, index, &mut p, &mut n) },
            None,
        )?;
        Ok(module_slice(p, n as usize))
    }
}
impl Drop for Recipes {
    fn drop(&mut self) {
        // SAFETY: owned handle closed once.
        unsafe { sys::kyty_shader_recipes_close(self.0) }
    }
}

/// The store header's keyed stamp a store written by this translator with translator stamp
/// `stamp` (KYTY_SHADER_CACHE_STAMP) carries: stamp ^ switch key ^ format version term.
pub fn keyed_stamp(stamp: u64) -> Result<u64> {
    need_lib()?;
    // SAFETY: pure function of an integer (and the environment's code-generation switches).
    Ok(unsafe { sys::kyty_shader_keyed_stamp(stamp) })
}

/// The store variant suffix for the current environment's code-generation switches.
pub fn store_variant() -> Result<String> {
    need_lib()?;
    let mut buf = [0 as c_char; 64];
    // SAFETY: buf writable with the given capacity.
    check(
        unsafe { sys::kyty_shader_store_variant(buf.as_mut_ptr(), buf.len()) },
        None,
    )?;
    // SAFETY: the library NUL-terminates within the capacity.
    Ok(unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned())
}
