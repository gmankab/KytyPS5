//! Opt-in diagnostics of the live renderer (all off unless their switch is set):
//!
//! - `PSVI_DIAG_STALL=<seconds>`: a watchdog thread follows where the render thread is (a phase
//!   name the live entry sets at each step, [`phase`]). When the phase does not change for that
//!   long it logs `DIAG-STALL` and (Windows) every thread's stack of the process as raw
//!   `module+offset` frames (`DIAG-RAW` block; `scripts/symbolize-stacks.py` turns it into
//!   names with dbghelp). At most three dumps per run. The title's GPU watchdog ends GTA VI
//!   after about 30 s without GPU progress, so 5 to 10 s catches a stall before that.
//! - `PSVI_DIAG_PROFILE=<milliseconds>`: (Windows) samples the render thread's stack at that
//!   period; every 20 s the inclusive and leaf counts per address go to stderr as `DIAG-RAW`
//!   blocks (top 60).
//!
//! Stacks are taken with the thread suspended and nothing allocated while it is: only
//! `GetThreadContext` and the unwinder's function tables. A frame without unwind information
//! (JIT or guest code) ends the stack, apart from a leaf's return address.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};

/// Steps of the render thread ([`phase`]).
pub const PHASES: &[&str] = &[
    "idle",
    "cpu writes",
    "resolve",
    "segment",
    "frame change",
    "reserve",
    "op",
    "flip",
    "flush",
];

static ON: AtomicBool = AtomicBool::new(false);
static PHASE: AtomicUsize = AtomicUsize::new(0);
static BEAT: AtomicU64 = AtomicU64::new(0);
static RENDER_TID: AtomicU32 = AtomicU32::new(0);

/// The render thread enters step `i` of [`PHASES`] (no-op unless a diagnostic is on).
#[inline]
pub fn phase(i: usize) {
    if ON.load(Relaxed) {
        PHASE.store(i, Relaxed);
        BEAT.fetch_add(1, Relaxed);
    }
}

pub const IDLE: usize = 0;
pub const CPU_WRITES: usize = 1;
pub const RESOLVE: usize = 2;
pub const SEGMENT: usize = 3;
pub const FRAME_CHANGE: usize = 4;
pub const RESERVE: usize = 5;
pub const OP: usize = 6;
pub const FLIP: usize = 7;
pub const FLUSH: usize = 8;

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).filter(|&v| v > 0)
}

/// Starts the switched-on diagnostics; call once from the render thread.
pub fn start() {
    let stall = env_u64("PSVI_DIAG_STALL");
    let profile = env_u64("PSVI_DIAG_PROFILE");
    if stall.is_none() && profile.is_none() {
        return;
    }
    ON.store(true, Relaxed);
    RENDER_TID.store(sys::current_thread_id(), Relaxed);
    if let Some(s) = stall {
        eprintln!("PSVI-DIAG: stall watchdog on ({s} s; PSVI_DIAG_STALL)");
        std::thread::Builder::new()
            .name("psvi-diag-stall".into())
            .spawn(move || watchdog(s))
            .ok();
    }
    if let Some(ms) = profile {
        eprintln!("PSVI-DIAG: render-thread sampler on ({ms} ms; PSVI_DIAG_PROFILE)");
        let tid = RENDER_TID.load(Relaxed);
        std::thread::Builder::new()
            .name("psvi-diag-profile".into())
            .spawn(move || sys::profile(tid, ms))
            .ok();
    }
}

fn watchdog(secs: u64) {
    let mut last = BEAT.load(Relaxed);
    let mut since = std::time::Instant::now();
    let mut dumps = 0u32;
    loop {
        std::thread::sleep(std::time::Duration::from_millis(250));
        let b = BEAT.load(Relaxed);
        let p = PHASE.load(Relaxed);
        if b != last {
            last = b;
            since = std::time::Instant::now();
            continue;
        }
        // Waiting for work is not a stall.
        if p == IDLE || since.elapsed().as_secs() < secs {
            continue;
        }
        let name = PHASES.get(p).copied().unwrap_or("?");
        eprintln!(
            "DIAG-STALL render thread in phase '{name}' for {:.1} s",
            since.elapsed().as_secs_f64()
        );
        if dumps < 3 {
            dumps += 1;
            sys::dump_all(name);
        }
        since = std::time::Instant::now();
    }
}

/// Prints `(address, count)` pairs as a `DIAG-RAW` block of `module+offset` frames.
#[allow(dead_code)]
fn print_raw(title: &str, rows: &[(u64, Vec<u64>)]) {
    let mut mods: Vec<(u64, String)> = Vec::new();
    let mut out = format!("DIAG-RAW begin ({title}): {} entries\n", rows.len());
    for (label, frames) in rows {
        out.push_str(&format!("  thread {label}:"));
        for &a in frames {
            match sys::module_of(a) {
                Some((base, name)) => {
                    let i = match mods.iter().position(|m| m.0 == base) {
                        Some(i) => i,
                        None => {
                            mods.push((base, name));
                            mods.len() - 1
                        }
                    };
                    out.push_str(&format!(" m{i}+{:#x}", a - base));
                }
                None => out.push_str(&format!(" {a:#x}")),
            }
        }
        out.push('\n');
    }
    for (i, (b, n)) in mods.iter().enumerate() {
        out.push_str(&format!("  m{i} = {b:#x} {n}\n"));
    }
    out.push_str("DIAG-RAW end");
    eprintln!("{out}");
}

#[cfg(windows)]
#[allow(unsafe_code)]
mod sys {
    use super::{AtomicU64, print_raw};
    use std::collections::HashMap;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, HMODULE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        CONTEXT, CONTEXT_FULL_AMD64, GetThreadContext, RtlLookupFunctionEntry, RtlVirtualUnwind,
        UNW_FLAG_NHANDLER,
    };
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
    };
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleFileNameW, GetModuleHandleExW,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcessId, GetCurrentThreadId, OpenThread, ResumeThread, SuspendThread,
        THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME,
    };

    /// `CONTEXT` must be 16-byte aligned for `GetThreadContext` (the binding is `repr(C)` only).
    #[repr(C, align(16))]
    struct Ctx(CONTEXT);

    const MAX_FRAMES: usize = 48;

    pub fn current_thread_id() -> u32 {
        // SAFETY: no preconditions.
        unsafe { GetCurrentThreadId() }
    }

    /// The thread's stack (instruction pointer first), taken while it is suspended.
    pub(super) fn stack(h: HANDLE) -> ([u64; MAX_FRAMES], usize) {
        let mut frames = [0u64; MAX_FRAMES];
        let mut n = 0usize;
        // SAFETY: `h` is a thread handle with suspend/context rights; the context is aligned
        // and zeroed; the unwinder only reads the target's stack and the function tables, and
        // nothing here allocates while the thread is suspended.
        unsafe {
            if SuspendThread(h) == u32::MAX {
                return (frames, 0);
            }
            let mut c: Ctx = std::mem::zeroed();
            let ctx = &mut c.0;
            ctx.ContextFlags = CONTEXT_FULL_AMD64;
            if GetThreadContext(h, ctx) != 0 {
                while n < MAX_FRAMES && ctx.Rip != 0 {
                    frames[n] = ctx.Rip;
                    n += 1;
                    let mut base = 0u64;
                    let f = RtlLookupFunctionEntry(ctx.Rip, &mut base, std::ptr::null_mut());
                    if f.is_null() {
                        // A leaf without a frame: its return address is at the stack pointer
                        // (first frame only; deeper, the frame is unknown).
                        if n > 1 || ctx.Rsp == 0 {
                            break;
                        }
                        ctx.Rip = *(ctx.Rsp as *const u64);
                        ctx.Rsp += 8;
                        continue;
                    }
                    let mut handler = std::ptr::null_mut();
                    let mut establisher = 0u64;
                    RtlVirtualUnwind(
                        UNW_FLAG_NHANDLER,
                        base,
                        ctx.Rip,
                        f,
                        ctx,
                        &mut handler,
                        &mut establisher,
                        std::ptr::null_mut(),
                    );
                }
            }
            ResumeThread(h);
        }
        (frames, n)
    }

    pub(super) fn open(tid: u32) -> HANDLE {
        // SAFETY: plain handle request; null on failure.
        unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, tid) }
    }

    fn threads() -> Vec<u32> {
        let mut out = Vec::new();
        // SAFETY: snapshot API with a sized, zeroed entry; the handle is closed.
        unsafe {
            let pid = GetCurrentProcessId();
            let me = GetCurrentThreadId();
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
            if snap == INVALID_HANDLE_VALUE {
                return out;
            }
            let mut te: THREADENTRY32 = std::mem::zeroed();
            te.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
            if Thread32First(snap, &mut te) != 0 {
                loop {
                    if te.th32OwnerProcessID == pid && te.th32ThreadID != me {
                        out.push(te.th32ThreadID);
                    }
                    if Thread32Next(snap, &mut te) == 0 {
                        break;
                    }
                }
            }
            CloseHandle(snap);
        }
        out
    }

    pub fn module_of(a: u64) -> Option<(u64, String)> {
        let mut m: HMODULE = std::ptr::null_mut();
        // SAFETY: the flags make the address a lookup key only (no reference count taken).
        let ok = unsafe {
            GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                a as *const u16,
                &mut m,
            )
        };
        if ok == 0 {
            return None;
        }
        let mut name = [0u16; 520];
        // SAFETY: buffer and its length.
        let n = unsafe { GetModuleFileNameW(m, name.as_mut_ptr(), name.len() as u32) } as usize;
        Some((m as u64, String::from_utf16_lossy(&name[..n])))
    }

    /// Every thread's stack (raw frames).
    pub fn dump_all(why: &str) {
        let mut rows = Vec::new();
        for tid in threads() {
            let h = open(tid);
            if h.is_null() {
                continue;
            }
            let (f, n) = stack(h);
            // SAFETY: handle from OpenThread.
            unsafe { CloseHandle(h) };
            rows.push((u64::from(tid), f[..n].to_vec()));
        }
        print_raw(&format!("stall in {why}"), &rows);
    }

    /// Samples thread `tid` every `ms` and prints counts every 20 s.
    pub fn profile(tid: u32, ms: u64) {
        let h = open(tid);
        if h.is_null() {
            return;
        }
        let (mut incl, mut leaf): (HashMap<u64, u64>, HashMap<u64, u64>) = Default::default();
        let samples = AtomicU64::new(0);
        let mut last = std::time::Instant::now();
        loop {
            std::thread::sleep(std::time::Duration::from_millis(ms));
            let (f, n) = stack(h);
            samples.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n > 0 {
                *leaf.entry(f[0]).or_default() += 1;
                let mut seen: Vec<u64> = Vec::with_capacity(n);
                for &a in &f[..n] {
                    if !seen.contains(&a) {
                        seen.push(a);
                        *incl.entry(a).or_default() += 1;
                    }
                }
            }
            if last.elapsed().as_secs() >= 20 {
                last = std::time::Instant::now();
                let s = samples.swap(0, std::sync::atomic::Ordering::Relaxed);
                for (what, map) in [("inclusive", &mut incl), ("leaf", &mut leaf)] {
                    let mut v: Vec<(u64, u64)> = map.drain().collect();
                    v.sort_by_key(|&(_, c)| std::cmp::Reverse(c));
                    v.truncate(60);
                    // One "thread" row per address: its count, then the address.
                    let rows: Vec<(u64, Vec<u64>)> = v.into_iter().map(|(a, c)| (c, vec![a])).collect();
                    print_raw(&format!("profile {what} samples={s}"), &rows);
                }
            }
        }
    }
}

#[cfg(not(windows))]
mod sys {
    pub fn current_thread_id() -> u32 {
        0
    }
    pub fn module_of(_: u64) -> Option<(u64, String)> {
        None
    }
    pub fn dump_all(_: &str) {
        eprintln!("DIAG-STALL: stack dumps are Windows only (use gdb/eu-stack here)");
    }
    pub fn profile(_: u32, _: u64) {
        eprintln!("PSVI-DIAG: the sampler is Windows only (use perf here)");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phases_are_named_and_off_by_default() {
        assert_eq!(PHASES[RESOLVE], "resolve");
        assert_eq!(PHASES[FLUSH], "flush");
        let b = BEAT.load(Relaxed);
        phase(OP);
        // Off: nothing recorded (no diagnostic switched on in the test process).
        assert_eq!(BEAT.load(Relaxed), b);
    }

    #[cfg(windows)]
    #[test]
    fn a_thread_stack_unwinds_to_known_modules() {
        let (tx, rx) = std::sync::mpsc::channel::<u32>();
        let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
        let t = std::thread::spawn(move || {
            tx.send(sys::current_thread_id()).unwrap();
            let _ = stop_rx.recv();
        });
        let tid = rx.recv().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
        let h = sys_open_for_test(tid);
        let (f, n) = sys_stack_for_test(h);
        stop_tx.send(()).unwrap();
        t.join().unwrap();
        assert!(n >= 3, "a parked thread has a stack of several frames, got {n}");
        assert!(f[..n].iter().all(|&a| sys::module_of(a).is_some()), "every frame lies in a module");
    }

    #[cfg(windows)]
    fn sys_open_for_test(tid: u32) -> windows_sys::Win32::Foundation::HANDLE {
        sys::open(tid)
    }
    #[cfg(windows)]
    fn sys_stack_for_test(h: windows_sys::Win32::Foundation::HANDLE) -> ([u64; 48], usize) {
        sys::stack(h)
    }
}
