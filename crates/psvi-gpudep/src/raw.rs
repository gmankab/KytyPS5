//! Translations with `KYTY_SHADER_TRANSLATE_*` flags (library ABI >= 1.5), straight through the C
//! ABI: the `psvi-shader` wrapper predates the flags (its translate input passes 0), and the
//! analysis needs the default and the variant translation of the same code in one process (an
//! environment switch would turn both into variants).
//!
//! Plans cross into `psvi-shader` as serialized bytes ([`psvi_shader::Plan::deserialize`]), so the
//! walks run through the same code as every other plan.
#![allow(unsafe_code)]

use psvi_shader::{GuestReader, HostProfile, Plan, PushWindow, TranslateInput};
use psvi_shader_sys as sys;
use std::ffi::{CStr, CString, c_int, c_void};
use std::path::Path;
use std::ptr;

/// `KYTY_SHADER_TRANSLATE_GPU_DESCRIPTORS`.
pub const GPU_DESCRIPTORS: u32 = 1;
/// `KYTY_SHADER_TRANSLATE_GPU_DESCRIPTOR_WRITES` (with [`GPU_DESCRIPTORS`] only).
pub const GPU_DESCRIPTOR_WRITES: u32 = 2;

unsafe extern "C" {
    // ABI 1.4 / 1.5 additions, declared here (psvi-shader-sys is at ABI 1.3).
    fn kyty_shader_module_id_variant(id: u64, translate_flags: u32) -> u64;
    fn kyty_shader_specialization_project(
        base: *const sys::kyty_shader_plan,
        variant: *const sys::kyty_shader_plan,
        specialization: *const u8,
        specialization_size: usize,
        out: *mut *mut sys::kyty_shader_blob,
        error: *mut sys::kyty_shader_error,
    ) -> sys::kyty_shader_status;
    fn kyty_shader_call_program_emit(
        program: *mut sys::kyty_shader_call_program,
        link_id: u64,
        specialization: *const u8,
        specialization_size: usize,
        window: sys::kyty_shader_push_window,
        profile: sys::kyty_shader_host_profile,
        out: *mut *mut sys::kyty_shader_module,
        error: *mut sys::kyty_shader_error,
    ) -> sys::kyty_shader_status;
}

fn check(st: sys::kyty_shader_status, err: &sys::kyty_shader_error) -> Result<(), String> {
    if st == sys::KYTY_SHADER_OK {
        return Ok(());
    }
    // SAFETY: the library NUL-terminates the message within its fixed-size array (zeroed default).
    let m = unsafe { CStr::from_ptr(err.message.as_ptr()) }.to_string_lossy();
    Err(format!("status {st}: {m}"))
}

/// The id a variant module gets from the default formula's id.
pub fn module_id_variant(id: u64, flags: u32) -> u64 {
    // SAFETY: pure function of its arguments.
    unsafe { kyty_shader_module_id_variant(id, flags) }
}

fn blob_bytes(b: *mut sys::kyty_shader_blob) -> Vec<u8> {
    let mut n = 0usize;
    // SAFETY: `b` is a live blob handle; data stays valid until the release below.
    let p = unsafe { sys::kyty_shader_blob_data(b, &mut n) };
    let v = if p.is_null() {
        Vec::new()
    } else {
        // SAFETY: `n` bytes readable at `p` (header).
        unsafe { std::slice::from_raw_parts(p, n) }.to_vec()
    };
    // SAFETY: owned blob released once.
    unsafe { sys::kyty_shader_blob_release(b) };
    v
}

/// A raw plan handle (owned) and its `psvi-shader` copy.
pub struct RawPlan(*mut sys::kyty_shader_plan);
// SAFETY: plans are immutable after creation (header); release from any thread.
unsafe impl Send for RawPlan {}

impl RawPlan {
    /// The plan as a `psvi-shader` plan (serialized and read back).
    pub fn to_plan(&self) -> Result<Plan, String> {
        let mut b = ptr::null_mut();
        let mut err = sys::kyty_shader_error::default();
        // SAFETY: self.0 live; b receives a new blob.
        check(unsafe { sys::kyty_shader_plan_serialize(self.0, &mut b, &mut err) }, &err)?;
        Plan::deserialize(&blob_bytes(b)).map_err(|e| e.to_string())
    }

    /// `kyty_shader_specialization_project`: a specialization of `base`'s walk mapped onto this
    /// (variant) plan.
    pub fn project_from(&self, base: &RawPlan, specialization: &[u8]) -> Result<Vec<u8>, String> {
        let mut b = ptr::null_mut();
        let mut err = sys::kyty_shader_error::default();
        // SAFETY: both plans live; the specialization slice is valid for the call.
        check(
            unsafe {
                kyty_shader_specialization_project(
                    base.0,
                    self.0,
                    specialization.as_ptr(),
                    specialization.len(),
                    &mut b,
                    &mut err,
                )
            },
            &err,
        )?;
        Ok(blob_bytes(b))
    }
}

impl Drop for RawPlan {
    fn drop(&mut self) {
        // SAFETY: owned handle released once.
        unsafe { sys::kyty_shader_plan_release(self.0) }
    }
}

/// An emitted module: SPIR-V, id, whether it writes through device addresses.
pub struct Emitted {
    pub spirv: Vec<u32>,
    pub module_id: u64,
    pub address_writes: bool,
    pub buffers: u32,
    pub images: u32,
}

fn take_module(m: *mut sys::kyty_shader_module) -> Emitted {
    let mut n = 0usize;
    // SAFETY: `m` live; the words stay valid until the release below.
    let p = unsafe { sys::kyty_shader_module_spirv(m, &mut n) };
    let spirv = if p.is_null() {
        Vec::new()
    } else {
        // SAFETY: `n` words readable at `p`.
        unsafe { std::slice::from_raw_parts(p, n) }.to_vec()
    };
    // SAFETY: zeroed is a valid bit pattern for this plain-data struct.
    let mut info: sys::kyty_shader_module_info = unsafe { std::mem::zeroed() };
    info.struct_size = std::mem::size_of::<sys::kyty_shader_module_info>() as u32;
    // SAFETY: `m` live, `info` writable with its declared size.
    unsafe { sys::kyty_shader_module_get_info(m, &mut info) };
    // SAFETY: owned module released once.
    unsafe { sys::kyty_shader_module_release(m) };
    Emitted {
        spirv,
        module_id: info.module_id,
        address_writes: info.has_address_writes != 0,
        buffers: info.buffer_count,
        images: info.image_count,
    }
}

/// A recipes file opened through the C ABI (for its translate inputs).
pub struct RawRecipes(*mut sys::kyty_shader_recipes);
// SAFETY: immutable after open (header).
unsafe impl Send for RawRecipes {}
unsafe impl Sync for RawRecipes {}

impl RawRecipes {
    pub fn open(path: &Path) -> Result<Self, String> {
        let c = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
        let mut out = ptr::null_mut();
        let mut err = sys::kyty_shader_error::default();
        // SAFETY: c valid for the call.
        check(unsafe { sys::kyty_shader_recipes_open(c.as_ptr(), &mut out, &mut err) }, &err)?;
        Ok(Self(out))
    }

    /// Translates recipe `index` with `flags`.
    pub fn translate(&self, index: u32, flags: u32, profile: HostProfile) -> Result<RawProgram, String> {
        // SAFETY: plain-data structs; zeroed valid.
        let mut r: sys::kyty_shader_recipe = unsafe { std::mem::zeroed() };
        // SAFETY: self.0 live.
        let st = unsafe { sys::kyty_shader_recipes_get(self.0, index, &mut r) };
        check(st, &sys::kyty_shader_error::default())?;
        // SAFETY: as above.
        let mut ti: sys::kyty_shader_translate_input = unsafe { std::mem::zeroed() };
        ti.struct_size = std::mem::size_of::<sys::kyty_shader_translate_input>() as u32;
        // SAFETY: `r` points into the open recipes handle.
        check(
            unsafe { sys::kyty_shader_recipe_translate_input(&r, &mut ti) },
            &sys::kyty_shader_error::default(),
        )?;
        ti.reserved = flags; // ABI 1.4: `flags`.
        RawProgram::translate(&ti, profile, flags)
    }
}

impl Drop for RawRecipes {
    fn drop(&mut self) {
        // SAFETY: owned handle closed once.
        unsafe { sys::kyty_shader_recipes_close(self.0) }
    }
}

/// A translated program (any flags).
pub struct RawProgram {
    raw: *mut sys::kyty_shader_program,
    pub flags: u32,
}
// SAFETY: translate/emit are safe concurrently on one program (header); release from any thread.
unsafe impl Send for RawProgram {}

impl RawProgram {
    fn translate(
        ti: &sys::kyty_shader_translate_input,
        profile: HostProfile,
        flags: u32,
    ) -> Result<Self, String> {
        let mut out = ptr::null_mut();
        let mut err = sys::kyty_shader_error::default();
        // SAFETY: `ti` points to buffers that outlive the call (the library copies them).
        check(unsafe { sys::kyty_shader_translate(ti, profile, &mut out, &mut err) }, &err)?;
        Ok(Self { raw: out, flags })
    }

    pub fn plan(&self) -> Result<RawPlan, String> {
        let mut out = ptr::null_mut();
        // SAFETY: self.raw live.
        let st = unsafe { sys::kyty_shader_program_get_plan(self.raw, &mut out) };
        check(st, &sys::kyty_shader_error::default())?;
        Ok(RawPlan(out))
    }

    pub fn emit(&self, spec: &[u8], window: PushWindow, profile: HostProfile) -> Result<Emitted, String> {
        let mut m = ptr::null_mut();
        let mut err = sys::kyty_shader_error::default();
        // SAFETY: program live; spec valid for the call.
        check(
            unsafe {
                sys::kyty_shader_emit(self.raw, spec.as_ptr(), spec.len(), window, profile, &mut m, &mut err)
            },
            &err,
        )?;
        Ok(take_module(m))
    }
}

impl Drop for RawProgram {
    fn drop(&mut self) {
        // SAFETY: owned handle released once.
        unsafe { sys::kyty_shader_program_release(self.raw) }
    }
}

/// A call program (GPU-selected callees) translated with `flags`.
pub struct RawCall {
    raw: *mut sys::kyty_shader_call_program,
    pub flags: u32,
}
// SAFETY: the handle owns its state; `link`/`emit` take &mut self.
unsafe impl Send for RawCall {}

/// One link of a [`RawCall`].
pub struct RawLink {
    pub plan: RawPlan,
    pub link_id: u64,
    pub function_code: Vec<u32>,
}

unsafe extern "C" fn read_tramp(user: *mut c_void, address: u64, values: *mut u32, count: u32) -> c_int {
    if user.is_null() || values.is_null() {
        return 0;
    }
    // SAFETY: `user` is the address of a `&dyn GuestReader` on the stack of `RawCall::link`, which
    // outlives the synchronous library call; `values` holds `count` writable dwords (header).
    let reader: &&dyn GuestReader = unsafe { &*(user as *const &dyn GuestReader) };
    let out = unsafe { std::slice::from_raw_parts_mut(values, count as usize) };
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| reader.read(address, out))).unwrap_or(false)
        as c_int
}

fn ptr_or_null<T>(s: &[T]) -> *const T {
    if s.is_empty() { ptr::null() } else { s.as_ptr() }
}

impl RawCall {
    pub fn new(input: &TranslateInput<'_>, flags: u32, profile: HostProfile) -> Result<Self, String> {
        let ti = sys::kyty_shader_translate_input {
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
            reserved: flags,
        };
        let mut out = ptr::null_mut();
        let mut err = sys::kyty_shader_error::default();
        // SAFETY: `ti` points to buffers that outlive the call (copied by the library).
        check(unsafe { sys::kyty_shader_call_program_create(&ti, profile, &mut out, &mut err) }, &err)?;
        Ok(Self { raw: out, flags })
    }

    /// GUEST MEMORY: the x86 walker reads the SRT at guest addresses (run under a walker guard).
    pub fn link(&mut self, user_data: &[u32], shader_base: u64, memory: &dyn GuestReader) -> Result<RawLink, String> {
        let mem_ref: &dyn GuestReader = memory;
        // SAFETY: zeroed is valid (null pointers, zeros).
        let mut wi: sys::kyty_shader_walk_input = unsafe { std::mem::zeroed() };
        wi.struct_size = std::mem::size_of::<sys::kyty_shader_walk_input>() as u32;
        wi.user_data = ptr_or_null(user_data);
        wi.user_data_count = user_data.len() as u32;
        wi.shader_base = shader_base;
        wi.memory_user = &mem_ref as *const &dyn GuestReader as *mut c_void;
        wi.read_memory = Some(read_tramp);
        let (mut plan, mut link, mut code, mut n) = (ptr::null_mut(), 0u64, ptr::null::<u32>(), 0u32);
        let mut err = sys::kyty_shader_error::default();
        // SAFETY: handle live and exclusively borrowed; inputs outlive the synchronous call.
        check(
            unsafe {
                sys::kyty_shader_call_program_link(self.raw, &wi, &mut plan, &mut link, &mut code, &mut n, &mut err)
            },
            &err,
        )?;
        let function_code = if code.is_null() {
            Vec::new()
        } else {
            // SAFETY: `n` dwords valid until the next link call; copied now.
            unsafe { std::slice::from_raw_parts(code, n as usize) }.to_vec()
        };
        Ok(RawLink {
            plan: RawPlan(plan),
            link_id: link,
            function_code,
        })
    }

    /// Emits the current link's module (`kyty_shader_call_program_emit`, ABI 1.5).
    pub fn emit(&mut self, link_id: u64, spec: &[u8], window: PushWindow, profile: HostProfile) -> Result<Emitted, String> {
        let mut m = ptr::null_mut();
        let mut err = sys::kyty_shader_error::default();
        // SAFETY: handle live and exclusively borrowed; spec valid for the call.
        check(
            unsafe {
                kyty_shader_call_program_emit(
                    self.raw,
                    link_id,
                    spec.as_ptr(),
                    spec.len(),
                    window,
                    profile,
                    &mut m,
                    &mut err,
                )
            },
            &err,
        )?;
        Ok(take_module(m))
    }
}

impl Drop for RawCall {
    fn drop(&mut self) {
        // SAFETY: owned handle released once.
        unsafe { sys::kyty_shader_call_program_release(self.raw) }
    }
}

unsafe extern "C" {
    fn kyty_shader_plan_forwarded_words(plan: *const sys::kyty_shader_plan, count: *mut u32) -> *const u32;
}

/// `kyty_shader_plan_forwarded_words` of a `psvi-shader` plan (read through its serialized form).
pub fn plan_forwarded_words(plan: &Plan) -> Result<Vec<u32>, String> {
    let bytes = plan.serialize().map_err(|e| e.to_string())?;
    let mut raw = ptr::null_mut();
    let mut err = sys::kyty_shader_error::default();
    let b = bytes.bytes();
    // SAFETY: the byte slice is valid for the call; raw receives a new plan handle.
    check(unsafe { sys::kyty_shader_plan_deserialize(b.as_ptr(), b.len(), &mut raw, &mut err) }, &err)?;
    let p = RawPlan(raw);
    let mut n = 0u32;
    // SAFETY: p live; the array lives as long as p (copied before p drops).
    let w = unsafe { kyty_shader_plan_forwarded_words(p.0, &mut n) };
    Ok(if w.is_null() {
        Vec::new()
    } else {
        // SAFETY: n words readable at w while p lives.
        unsafe { std::slice::from_raw_parts(w, n as usize) }.to_vec()
    })
}

/// A store file opened through the C ABI (module address bases).
pub struct RawStore(*mut sys::kyty_shader_store);
// SAFETY: immutable after open (header).
unsafe impl Send for RawStore {}

impl RawStore {
    pub fn open(path: &Path) -> Result<Self, String> {
        let c = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
        let mut out = ptr::null_mut();
        let mut err = sys::kyty_shader_error::default();
        // SAFETY: c valid for the call.
        check(unsafe { sys::kyty_shader_store_open(c.as_ptr(), &mut out, &mut err) }, &err)?;
        Ok(Self(out))
    }

    /// The flattened-SRT words a stored module's host reads (address bases, acceleration-structure
    /// addresses): never deferred to a GPU copy.
    pub fn host_slots(&self, module_id: u64) -> Option<Vec<u32>> {
        let mut ix = 0u32;
        // SAFETY: self.0 live.
        if unsafe { sys::kyty_shader_store_find_module(self.0, module_id, &mut ix) } != sys::KYTY_SHADER_OK {
            return None;
        }
        let mut m = ptr::null_mut();
        let mut err = sys::kyty_shader_error::default();
        // SAFETY: self.0 live; m receives a new module.
        if unsafe { sys::kyty_shader_store_load_module(self.0, ix, &mut m, &mut err) } != sys::KYTY_SHADER_OK {
            return None;
        }
        let mut out = Vec::new();
        for f in [sys::kyty_shader_module_address_bases, sys::kyty_shader_module_ray_query_tlases] {
            let mut n = 0u32;
            // SAFETY: m live; n pairs readable at the result while m lives.
            let p = unsafe { f(m, &mut n) };
            if !p.is_null() {
                // SAFETY: as above.
                out.extend_from_slice(unsafe { std::slice::from_raw_parts(p, 2 * n as usize) });
            }
        }
        // SAFETY: owned module released once.
        unsafe { sys::kyty_shader_module_release(m) };
        Some(out)
    }
}

impl Drop for RawStore {
    fn drop(&mut self) {
        // SAFETY: owned handle closed once.
        unsafe { sys::kyty_shader_store_close(self.0) }
    }
}
