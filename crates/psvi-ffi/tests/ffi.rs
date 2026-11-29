//! The C interface end to end, driven like the emulator drives it: a host with a guest memory
//! behind a read callback, hooks from the test thread, counters and the log afterwards.

use psvi_ffi::abi::{FFI_ABI_VERSION, HostVTable, PsviFfiCounters};
use psvi_pm4::Packet;
use psvi_pm4::encode::Builder;
use std::ffi::c_void;
use std::sync::Mutex;

unsafe extern "C" {
    fn psvi_ffi_abi_version() -> u32;
    fn psvi_ffi_create(host: *const HostVTable, drive: *const c_void, config: *const u8, len: usize) -> *mut c_void;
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
    fn psvi_ffi_attach_window(ctx: *const c_void, w: *const c_void) -> i32;
    fn psvi_ffi_shader_record(ctx: *const c_void, r: *const psvi_ffi::abi::PsviShaderRecord);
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
    unsafe { psvi_ffi_create(&h, std::ptr::null(), cfg.as_ptr(), cfg.len()) }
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
        assert!(psvi_ffi_create(std::ptr::null(), std::ptr::null(), std::ptr::null(), 0).is_null());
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
    assert!(unsafe { psvi_ffi_create(&h, std::ptr::null(), std::ptr::null(), 0) }.is_null());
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

// ---- drive mode (interface version 3) ----

use psvi_ffi::drive::{DRIVE_TABLE_VERSION, DriveVTable};

fn guest(ctx: *const c_void) -> &'static Guest {
    // SAFETY: the tests pass their boxed Guest, alive until destroy.
    unsafe { &*(ctx as *const Guest) }
}

fn store(g: &Guest, addr: u64, data: &[u8]) -> i32 {
    let Some(off) = addr.checked_sub(BASE).map(|o| o as usize) else {
        return 1;
    };
    let mut dw = g.dw.lock().unwrap();
    for (i, b) in data.iter().enumerate() {
        let k = off + i;
        let Some(w) = dw.get_mut(k / 4) else { return 1 };
        let mut x = w.to_le_bytes();
        x[k % 4] = *b;
        *w = u32::from_le_bytes(x);
    }
    0
}

unsafe extern "C" fn d_label(ctx: *const c_void, addr: u64, value: u64, bytes: u32) -> i32 {
    let g = guest(ctx);
    g.log.lock().unwrap().push(format!("drive label{} {addr:#x}={value}", bytes * 8));
    store(g, addr, &value.to_le_bytes()[..bytes as usize])
}
unsafe extern "C" fn d_write(ctx: *const c_void, addr: u64, data: *const u8, len: usize) -> i32 {
    let g = guest(ctx);
    // SAFETY: valid for len bytes (interface contract).
    let d = unsafe { std::slice::from_raw_parts(data, len) };
    g.log.lock().unwrap().push(format!("drive write {addr:#x}+{len}"));
    store(g, addr, d)
}
unsafe extern "C" fn d_clock(_: *const c_void) -> u64 {
    42
}
unsafe extern "C" fn d_flip(ctx: *const c_void, q: u32, h: u32, i: i32, m: u32, arg: u64) {
    guest(ctx)
        .log
        .lock()
        .unwrap()
        .push(format!("drive flip q{q} h{h} i{i} m{m} arg{arg}"));
}
unsafe extern "C" fn d_wait_flip(_: *const c_void, _: i32, _: u64) -> i32 {
    1
}

fn create_drive(g: &Guest, cfg: &str) -> *mut c_void {
    create_drive_v(g, cfg, DRIVE_TABLE_VERSION)
}

/// `version` 1: the interface-v4 table (72 bytes, no `flip_buffer`), as a v5 emulator passes it
/// to a v4 library and a v4 emulator passes it to this one.
fn create_drive_v(g: &Guest, cfg: &str, version: u32) -> *mut c_void {
    let h = host(g);
    let mut d = DriveVTable {
        size: size_of::<DriveVTable>() as u32,
        version: DRIVE_TABLE_VERSION,
        ctx: g as *const Guest as *const c_void,
        write_label: d_label,
        wake: None,
        write: d_write,
        gpu_clock: d_clock,
        interrupt: None,
        flip: d_flip,
        wait_flip_done: d_wait_flip,
        flip_buffer: None,
    };
    if version == 1 {
        d.size = psvi_ffi::drive::DRIVE_TABLE_V1_SIZE as u32;
        d.version = 1;
    }
    // SAFETY: valid tables; cfg bytes valid.
    unsafe {
        psvi_ffi_create(
            &h,
            &d as *const DriveVTable as *const c_void,
            cfg.as_ptr(),
            cfg.len(),
        )
    }
}

fn word(g: &Guest, addr: u64) -> u32 {
    g.dw.lock().unwrap()[((addr - BASE) / 4) as usize]
}

/// A buffer: label 64 (value), WRITE_DATA of two dwords, a wait on `wait_addr` == 1 (if any),
/// a second label, then an unreleased REWIND + empty chain.
fn drive_buffer(g: &Guest, at: usize, value: u64, wait_addr: Option<u64>) -> (u32, usize) {
    let mut b = Builder::new();
    let rel = |data: u64| Packet::ReleaseMem {
        event_type: 0x28,
        event_index: 5,
        gcr_cntl: 0,
        cache_policy: 0,
        dst_sel: 0,
        int_sel: 0,
        data_sel: 2,
        address: a(0x3000),
        data,
        int_ctx_id: 0,
    };
    b.push(draw());
    b.push(rel(value));
    b.push(Packet::WriteData {
        control: 2 << 8,
        dst_sel: 2,
        address: a(0x3100),
        data: &[value as u32, 0xabcd],
    });
    if let Some(w) = wait_addr {
        b.push(Packet::WaitRegMem {
            is64: false,
            control: 3 | (1 << 4),
            function: 3,
            address: w,
            reference: 1,
            mask: 0xffff_ffff,
            poll_interval: 10,
        });
    }
    b.push(rel(value + 1));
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

#[test]
fn drive_mode_completes_labels_writes_and_waits_in_order() {
    let g = Guest::new();
    // Observe-mode creation with a drive config but no table fails.
    assert!(create(&g, r#"{"mode": "drive"}"#).is_null());
    let ctx = create_drive(&g, r#"{"mode": "drive", "report_seconds": 60}"#);
    assert!(!ctx.is_null());
    let (n0, r0) = drive_buffer(&g, 0, 10, None);
    let (n1, r1) = drive_buffer(&g, 0x400, 20, Some(a(0x3200)));
    let (n2, _) = drive_buffer(&g, 0x800, 30, None);
    // SAFETY: live ctx throughout; destroy last.
    unsafe {
        psvi_ffi_submit(ctx, 0, a(0), n0);
        drain(ctx);
        let wait = |want: u32| {
            for _ in 0..2000 {
                if word(&g, a(0x3000)) == want {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            panic!("label {} != {want}", word(&g, a(0x3000)));
        };
        wait(11);
        assert_eq!(word(&g, a(0x3100)), 10);
        assert_eq!(word(&g, a(0x3101)), 0xabcd);
        // Buffer 1 waits for a CPU word; buffer 2 is released behind it.
        release_to(&g, r0, 0x400, n1);
        psvi_ffi_release(ctx, a(r0), 6);
        release_to(&g, r1, 0x800, n2);
        psvi_ffi_release(ctx, a(r1), 6);
        drain(ctx);
        wait(20);
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert_eq!(word(&g, a(0x3000)), 20, "nothing overtakes the blocked wait");
        // The CPU writes the word: the back-off retry releases the wait, everything runs.
        store(&g, a(0x3200), &1u32.to_le_bytes());
        wait(31);
        assert_eq!(word(&g, a(0x3100)), 30);
        // Suspend points: the second waits for the first to be completed (it is).
        psvi_ffi_suspend_point(ctx);
        psvi_ffi_suspend_point(ctx);
        psvi_ffi_shutdown(ctx);
        let c = counters(ctx);
        assert_eq!(c.events_dropped, 0);
        let mut needed = 0usize;
        let mut buf = vec![0u8; 1 << 20];
        assert_eq!(
            psvi_ffi_report(ctx, buf.as_mut_ptr(), buf.len(), &mut needed),
            0
        );
        let v: serde_json::Value = serde_json::from_slice(&buf[..needed]).unwrap();
        let d = &v["drive"];
        assert_eq!(d["complete"]["labels64"], 6, "{d}");
        assert_eq!(d["complete"]["write_data"], 3);
        assert_eq!(d["complete"]["waits_blocked"], 1);
        assert_eq!(d["drive"]["suspend_points"], 2);
        assert_eq!(d["suspend_timeouts"], 0);
        psvi_ffi_destroy(ctx);
    }
    let labels: Vec<String> = g.lines("drive label64");
    let values: Vec<u64> = labels
        .iter()
        .map(|l| l.rsplit('=').next().unwrap().parse().unwrap())
        .collect();
    assert_eq!(values, [10, 11, 20, 21, 30, 31], "in op order across batches");
    assert_eq!(g.lines("PSVI-DRIVE").len(), 1);
}

/// Interface v5 is additive: a version-1 drive table still creates a drive-mode context, a
/// wrong size/version does not, and the v5 registration record is accepted next to the plain
/// registration hook.
#[test]
fn drive_table_v1_still_loads_and_records_are_accepted() {
    let g = Guest::new();
    let ctx = create_drive_v(&g, r#"{"mode": "drive", "report_seconds": 60}"#, 1);
    assert!(!ctx.is_null(), "a v4 host's table must still load");
    let rec = psvi_ffi::abi::PsviShaderRecord {
        size: 48,
        shader_type: 1,
        code_address: a(0x2000),
        user_data: a(0x2100),
        input_semantics: 0,
        num_input_semantics: 0,
        code_size_bytes: 256,
        scratch_size_dwords: 0,
        reserved: 0,
    };
    let bad = psvi_ffi::abi::PsviShaderRecord { size: 40, ..rec };
    // SAFETY: live ctx; valid records; destroy last.
    unsafe {
        psvi_ffi_shader_record(ctx, &rec);
        psvi_ffi_shader_record(ctx, &bad);
        psvi_ffi_shader_record(ctx, std::ptr::null());
        psvi_ffi_shader(ctx, a(0x2400), 0, 64);
        drain(ctx);
        let c = counters(ctx);
        assert_eq!(c.events_dropped, 0);
        assert!(c.events_enqueued >= 2, "the record and the plain hook each enqueue one event");
        psvi_ffi_destroy(ctx);
    }
    let ctx = create_drive_v(&g, r#"{"mode": "drive"}"#, 2);
    assert!(!ctx.is_null());
    // SAFETY: live ctx.
    unsafe { psvi_ffi_destroy(ctx) };
}

#[test]
fn drive_mode_presents_into_a_headless_window_per_flip() {
    if std::env::var_os("VK_DRIVER_FILES").is_none() {
        eprintln!("SKIP: needs VK_DRIVER_FILES (lavapipe)");
        return;
    }
    let g = Guest::new();
    let ctx = create_drive(&g, r#"{"mode": "drive", "report_seconds": 60}"#);
    assert!(!ctx.is_null());
    #[repr(C)]
    struct W {
        size: u32,
        kind: u32,
        display: *mut c_void,
        window: u64,
        flags: u32,
        reserved: u32,
    }
    let w = W {
        size: 32,
        kind: 4,
        display: std::ptr::null_mut(),
        window: 0,
        flags: 3,
        reserved: 0,
    };
    // A flip buffer: FLIP block (uses the AGC encoding through the builder), then REWIND.
    let mut b = Builder::new();
    b.push(Packet::Flip {
        handle: 1,
        buffer_index: 1,
        flip_mode: 1,
        flip_arg: 5,
        label: a(0x3300),
    });
    let rewind = b.pos();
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
    g.put(0, &b.dw);
    let _ = rewind;
    // SAFETY: live ctx; valid struct.
    unsafe {
        let r = psvi_ffi_attach_window(ctx, &w as *const W as *const c_void);
        if r == -4 {
            eprintln!("SKIP: no headless surface");
            psvi_ffi_destroy(ctx);
            return;
        }
        assert_eq!(r, 0);
        assert_ne!(psvi_ffi_attach_window(ctx, &w as *const W as *const c_void), 0, "once");
        psvi_ffi_submit(ctx, 0, a(0), b.dw.len() as u32);
        drain(ctx);
        std::thread::sleep(std::time::Duration::from_millis(300));
        psvi_ffi_shutdown(ctx);
        let mut needed = 0usize;
        let mut buf = vec![0u8; 1 << 20];
        assert_eq!(psvi_ffi_report(ctx, buf.as_mut_ptr(), buf.len(), &mut needed), 0);
        let v: serde_json::Value = serde_json::from_slice(&buf[..needed]).unwrap();
        let win = &v["drive"]["window"];
        assert_eq!(win["frames_in"], 1, "{win}");
        assert_eq!(win["presented"], 1, "{win}");
        assert_eq!(win["validation_errors"], 0, "{win}");
        psvi_ffi_destroy(ctx);
    }
    assert_eq!(g.lines("drive flip").len(), 1);
}
