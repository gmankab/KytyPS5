//! A tiny backend implementing the psvi_host::abi (version 1) by hand, compiled by the reload
//! test with `rustc` in two variants (`--cfg variant_b`). It reads one dword per walk event
//! through the host's memory callback, so the vtable path is exercised too.
#![allow(clippy::missing_safety_doc)]

use std::ffi::c_void;

#[cfg(not(variant_b))]
const NAME: &str = "mini-A";
#[cfg(variant_b)]
const NAME: &str = "mini-B";

type ReadFn = unsafe extern "C" fn(*const c_void, u64, u64, *mut u8, usize, *mut u64) -> i32;

#[repr(C)]
pub struct HostVTable {
    size: u32,
    abi_version: u32,
    ctx: *const c_void,
    read: ReadFn,
    view: Option<unsafe extern "C" fn()>,
    log: Option<unsafe extern "C" fn()>,
}

struct Ctx {
    vt: *const HostVTable,
    events: u64,
    sum: u64,
    misses: u64,
    pending: Vec<[u8; 48]>,
    out: Vec<u8>,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_backend_abi_version() -> u32 {
    1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_backend_create(host: *const HostVTable, _c: *const u8, _n: usize) -> *mut c_void {
    Box::into_raw(Box::new(Ctx { vt: host, events: 0, sum: 0, misses: 0, pending: Vec::new(), out: Vec::new() })).cast()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_backend_destroy(ctx: *mut c_void) {
    drop(unsafe { Box::from_raw(ctx.cast::<Ctx>()) });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_backend_feed(ctx: *mut c_void, ev: *const u8, len: usize) -> i32 {
    let c = unsafe { &mut *ctx.cast::<Ctx>() };
    if len % 48 != 0 {
        return -1;
    }
    let b = unsafe { std::slice::from_raw_parts(ev, len) };
    for e in b.chunks_exact(48) {
        c.pending.push(e.try_into().unwrap());
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_backend_run(ctx: *mut c_void) -> i32 {
    let c = unsafe { &mut *ctx.cast::<Ctx>() };
    let vt = unsafe { &*c.vt };
    for e in c.pending.drain(..) {
        c.events += 1;
        let seq = u64::from_le_bytes(e[0..8].try_into().unwrap());
        let kind = u16::from_le_bytes(e[8..10].try_into().unwrap());
        let addr = u64::from_le_bytes(e[24..32].try_into().unwrap());
        let dwords = u64::from_le_bytes(e[32..40].try_into().unwrap());
        if (1..=3).contains(&kind) && dwords > 0 {
            let mut d = [0u8; 4];
            let mut fault = 0u64;
            let r = unsafe { (vt.read)(vt.ctx, seq, addr, d.as_mut_ptr(), 4, &mut fault) };
            if r == 0 { c.sum = c.sum.wrapping_mul(31).wrapping_add(u64::from(u32::from_le_bytes(d))) } else { c.misses += 1 }
        }
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_backend_step(ctx: *mut c_void, _max: u64) -> i64 {
    unsafe { psvi_backend_run(ctx) as i64 }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_backend_results(ctx: *mut c_void, out: *mut u8, cap: usize, needed: *mut usize) -> i32 {
    let c = unsafe { &mut *ctx.cast::<Ctx>() };
    let digest = c.sum ^ c.events.rotate_left(17) ^ if cfg!(variant_b) { 0xb } else { 0xa };
    c.out = format!(
        "{{\"backend\":\"{NAME}\",\"counters\":{{\"events\":{},\"sum\":{},\"misses\":{}}},\"stages\":[{{\"name\":\"mini\",\"calls\":1,\"items\":0,\"wall_ns\":1}}],\"digest\":\"{digest:016x}\"}}",
        c.events, c.sum, c.misses
    )
    .into_bytes();
    unsafe { *needed = c.out.len() };
    if c.out.len() > cap {
        return -2;
    }
    unsafe { std::ptr::copy_nonoverlapping(c.out.as_ptr(), out, c.out.len()) };
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn psvi_backend_reset(ctx: *mut c_void) -> i32 {
    let c = unsafe { &mut *ctx.cast::<Ctx>() };
    c.events = 0;
    c.sum = 0;
    0
}
