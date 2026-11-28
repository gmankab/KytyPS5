//! The C interface end to end, driven like the emulator drives it: a host with a guest memory
//! behind a read callback, hooks from the test thread, counters and the log afterwards.

use psvi_ffi::abi::{FFI_ABI_VERSION, HostVTable, PsviFfiCounters};
use psvi_pm4::Packet;
use psvi_pm4::encode::Builder;
use std::ffi::c_void;
use std::sync::Mutex;

unsafe extern "C" {
    fn psvi_ffi_abi_version() -> u32;
    fn psvi_ffi_create(host: *const HostVTable, config: *const u8, len: usize) -> *mut c_void;
    fn psvi_ffi_submit(ctx: *const c_void, queue: u32, addr: u64, dwords: u32);
    fn psvi_ffi_release(ctx: *const c_void, rewind: u64, exposed: u32);
    fn psvi_ffi_flip(ctx: *const c_void, flip: u64);
    fn psvi_ffi_suspend_point(ctx: *const c_void);
    fn psvi_ffi_shader(ctx: *const c_void, addr: u64, ty: u32, bytes: u32);
    fn psvi_ffi_set_enabled(ctx: *const c_void, on: i32);
    fn psvi_ffi_set_option(ctx: *const c_void, name: *const u8, len: usize, value: i64) -> i32;
    fn psvi_ffi_counters(ctx: *const c_void, out: *mut PsviFfiCounters) -> i32;
    fn psvi_ffi_report(ctx: *const c_void, out: *mut u8, cap: usize, needed: *mut usize) -> i32;
    fn psvi_ffi_shutdown(ctx: *const c_void);
    fn psvi_ffi_destroy(ctx: *mut c_void);
}

const BASE: u64 = 0x10_0000_0000;

struct Guest {
    dw: Mutex<Vec<u32>>,
    log: Mutex<Vec<String>>,
}

impl Guest {
    fn new() -> Box<Self> {
        Box::new(Self {
            dw: Mutex::new(vec![0; 1 << 16]),
            log: Mutex::new(Vec::new()),
        })
    }
    fn put(&self, at: usize, d: &[u32]) {
        self.dw.lock().unwrap()[at..at + d.len()].copy_from_slice(d);
    }
    fn lines(&self, prefix: &str) -> Vec<String> {
        let l = self.log.lock().unwrap();
        l.iter()
            .filter(|s| s.starts_with(prefix))
            .cloned()
            .collect()
    }
}

unsafe extern "C" fn read(
    ctx: *const c_void,
    _seq: u64,
    addr: u64,
    out: *mut u8,
    len: usize,
    fault: *mut u64,
) -> i32 {
    let r = read_now(ctx, addr, out, len);
    if r != 0 && !fault.is_null() {
        // SAFETY: valid slot (ABI).
        unsafe { *fault = addr };
    }
    r
}

fn read_now(ctx: *const c_void, addr: u64, out: *mut u8, len: usize) -> i32 {
    // SAFETY: ctx is the test's Guest; out is valid for len bytes (interface contract).
    let g = unsafe { &*(ctx as *const Guest) };
    let dw = g.dw.lock().unwrap();
    let Some(off) = addr.checked_sub(BASE).map(|o| o as usize) else {
        return 1;
    };
    let bytes: Vec<u8> = dw.iter().flat_map(|d| d.to_le_bytes()).collect();
    match bytes.get(off..off + len) {
        Some(s) => {
            // SAFETY: as above.
            unsafe { std::ptr::copy_nonoverlapping(s.as_ptr(), out, len) };
            0
        }
        None => 1,
    }
}

unsafe extern "C" fn log(ctx: *const c_void, msg: *const u8, len: usize) {
    // SAFETY: as above; msg is valid UTF-8 for len bytes.
    let g = unsafe { &*(ctx as *const Guest) };
    let s = unsafe { std::str::from_utf8(std::slice::from_raw_parts(msg, len)) }.unwrap();
    g.log.lock().unwrap().push(s.to_string());
}

fn host(g: &Guest) -> HostVTable {
    HostVTable {
        size: size_of::<HostVTable>() as u32,
        abi_version: psvi_host::abi::ABI_VERSION,
        ctx: g as *const Guest as *const c_void,
        read,
        view: None,
        log: Some(log),
    }
}

fn create(g: &Guest, cfg: &str) -> *mut c_void {
    let h = host(g);
    // SAFETY: valid host; cfg bytes valid.
    unsafe { psvi_ffi_create(&h, cfg.as_ptr(), cfg.len()) }
}

fn counters(ctx: *const c_void) -> PsviFfiCounters {
    let mut c = PsviFfiCounters::default();
    // SAFETY: live ctx, valid out.
    assert_eq!(unsafe { psvi_ffi_counters(ctx, &mut c) }, 0);
    c
}

/// Waits until the scan thread has taken every queued event (the scan reads memory "now", so a
/// deterministic test lets it catch up before changing guest memory).
fn drain(ctx: *const c_void) {
    for _ in 0..2000 {
        if counters(ctx).queue_depth == 0 {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    panic!("scan thread did not drain the queue");
}

fn a(dw: usize) -> u64 {
    BASE + dw as u64 * 4
}

fn draw() -> Packet<'static> {
    Packet::DrawIndexAuto {
        vertex_count: 3,
        initiator: 2,
    }
}

/// A buffer of `draws` draws ending in an unreleased REWIND + empty chain; returns (dwords,
/// dword index of the REWIND).
fn buffer(g: &Guest, at: usize, draws: usize) -> (u32, usize) {
    let mut b = Builder::new();
    b.push(Packet::SetReg {
        space: psvi_pm4::RegSpace::Sh,
        index_form: false,
        offset: 0x00B,
        values: &[4 << 1],
    });
    for _ in 0..draws {
        b.push(draw());
    }
    let rewind = at + b.pos();
    b.push(Packet::Rewind {
        released: false,
        offload: false,
    });
    b.push(Packet::IndirectBuffer {
        address: 0,
        dwords: 0,
        chain: true,
        control: 0,
    });
    g.put(at, &b.dw);
    (b.dw.len() as u32, rewind)
}

/// What the game does before `sceAgcRewindPatchSetRewindState(rewind, 1)`: patch the chain to
/// the next buffer, then set the release bit.
fn release_to(g: &Guest, rewind: usize, target: usize, dwords: u32) {
    let mut ib = Builder::new();
    ib.push(Packet::IndirectBuffer {
        address: a(target),
        dwords,
        chain: true,
        control: 0,
    });
    g.put(rewind + 2, &ib.dw);
    g.dw.lock().unwrap()[rewind + 1] |= 0x8000_0000;
}

#[test]
fn version_and_bad_arguments() {
    // SAFETY: no preconditions / null pointers are documented no-ops.
    unsafe {
        assert_eq!(psvi_ffi_abi_version(), FFI_ABI_VERSION);
        assert_eq!(
            psvi_ffi_set_option(std::ptr::null(), b"view".as_ptr(), 4, 1),
            -1
        );
        assert!(psvi_ffi_create(std::ptr::null(), std::ptr::null(), 0).is_null());
        psvi_ffi_submit(std::ptr::null(), 0, 0, 0);
        psvi_ffi_shutdown(std::ptr::null());
        psvi_ffi_destroy(std::ptr::null_mut());
        assert_eq!(
            psvi_ffi_counters(std::ptr::null(), std::ptr::null_mut()),
            -1
        );
    }
    let g = Guest::new();
    let mut h = host(&g);
    h.abi_version += 1;
    // SAFETY: valid host struct.
    assert!(unsafe { psvi_ffi_create(&h, std::ptr::null(), 0) }.is_null());
    assert!(create(&g, "{\"no_such_field\": 1}").is_null());
    assert_eq!(g.lines("PSVI: bad config").len(), 1);
}

#[test]
fn live_chain_is_scanned_on_the_scan_thread() {
    let g = Guest::new();
    let ctx = create(&g, r#"{"report_seconds": 60}"#);
    assert!(!ctx.is_null());
    let (n0, r0) = buffer(&g, 0, 1);
    let (n1, r1) = buffer(&g, 0x400, 2);
    let (n2, _r2) = buffer(&g, 0x800, 4);
    // SAFETY: live ctx throughout; destroy last.
    unsafe {
        psvi_ffi_shader(ctx, 0x1234_5600, 1, 256);
        psvi_ffi_submit(ctx, 0, a(0), n0);
        drain(ctx);
        release_to(&g, r0, 0x400, n1);
        psvi_ffi_release(ctx, a(r0), 6);
        psvi_ffi_suspend_point(ctx);
        psvi_ffi_flip(ctx, 1);
        drain(ctx);
        // Observer off: these events are not seen; on again: fresh state, resync at the release.
        psvi_ffi_set_enabled(ctx, 0);
        psvi_ffi_suspend_point(ctx);
        psvi_ffi_set_enabled(ctx, 1);
        drain(ctx);
        release_to(&g, r1, 0x800, n2);
        psvi_ffi_release(ctx, a(r1), 6);
        psvi_ffi_shutdown(ctx);
        psvi_ffi_shutdown(ctx); // idempotent
        psvi_ffi_suspend_point(ctx); // no-op after shutdown
        let c = counters(ctx);
        assert_eq!(c.events_dropped, 0);
        assert_eq!(c.events_enqueued, 6);
        assert_eq!(c.events_processed, 6);
        assert_eq!(c.frames, 1);
        assert_eq!(c.releases, 2);
        assert_eq!(c.draws, 1 + 2 + 4);
        assert_eq!(c.resyncs, 1);
        assert_eq!(c.segment_errors, 0);
        assert_eq!(c.unsupported_ops, 0);
        assert_eq!(c.queue_depth, 0);
        assert!(c.hook_samples >= 1);
        let mut needed = 0usize;
        assert_eq!(
            psvi_ffi_report(ctx, std::ptr::null_mut(), 0, &mut needed),
            -2
        );
        let mut buf = vec![0u8; needed];
        assert_eq!(
            psvi_ffi_report(ctx, buf.as_mut_ptr(), buf.len(), &mut needed),
            0
        );
        let v: serde_json::Value = serde_json::from_slice(&buf).unwrap();
        assert_eq!(v["final"], true);
        assert_eq!(v["resyncs"], 1);
        psvi_ffi_destroy(ctx);
    }
    let lines = g.lines("PSVI t=");
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].contains("rel_unmatched=1"), "{}", lines[0]);
    assert_eq!(g.lines("PSVI-JSON ").len(), 1);
}

#[test]
fn full_queue_drops_instead_of_blocking() {
    let g = Guest::new();
    let ctx = create(
        &g,
        r#"{"queue_capacity": 16, "wake_min_pending": 1000000, "report_seconds": 60}"#,
    );
    assert!(!ctx.is_null());
    // SAFETY: live ctx.
    unsafe {
        for i in 0..1000 {
            psvi_ffi_flip(ctx, i);
        }
        let c = counters(ctx);
        assert!(c.events_dropped > 0);
        assert_eq!(c.events_enqueued + c.events_dropped, 1000);
        psvi_ffi_destroy(ctx);
    }
}

#[test]
fn unreadable_guest_memory_is_counted_per_page() {
    let g = Guest::new();
    let ctx = create(&g, r#"{"report_seconds": 60}"#);
    assert!(!ctx.is_null());
    // SAFETY: live ctx.
    unsafe {
        psvi_ffi_submit(ctx, 0, 0x7000_1234_5000, 16);
        psvi_ffi_shutdown(ctx);
        let mut needed = 0usize;
        let mut buf = vec![0u8; 1 << 20];
        assert_eq!(
            psvi_ffi_report(ctx, buf.as_mut_ptr(), buf.len(), &mut needed),
            0
        );
        let v: serde_json::Value = serde_json::from_slice(&buf[..needed]).unwrap();
        assert_eq!(v["read_fault_pages"], 1);
        assert_eq!(v["read_fault_top"][0][0], "0x700012345000");
        assert_eq!(counters(ctx).segment_errors, 1);
        psvi_ffi_destroy(ctx);
    }
}
