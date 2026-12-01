//! Can guest memory be read by the GPU in place on this machine? A capability probe for
//! `VK_EXT_external_memory_host` on the memory kinds the emulator uses (Windows): private memory,
//! a pagefile-backed section view, a view mapped into a placeholder (`MapViewOfFile3`, how the
//! emulator maps guest direct memory), pages write-protected the way PSVI's CPU-write source
//! arms them, and protection changes on pages already imported. For each: the memory types
//! `vkGetMemoryHostPointerPropertiesEXT` allows, whether the import works, and its cost. Then a
//! GPU copy out of an import checks that the GPU reads the bytes as they are when the work runs
//! (a CPU write after the import is seen) and measures the bus read rate.
//!
//! No rendering; one device, a few copies. Run on the reference machine:
//!
//! `PSVI_ALLOW_REAL_GPU=1 cargo run --release --locked -p psvi-vk --example host_import_probe`
//!
//! Prints one `HOST-IMPORT` line per case and a `HOST-IMPORT-SUMMARY` JSON line.

#[cfg(not(windows))]
fn main() {
    eprintln!("host_import_probe: Windows only (the emulator's memory kinds)");
}

#[cfg(windows)]
fn main() {
    win::main();
}

#[cfg(windows)]
#[allow(unsafe_code)]
mod win {
    use std::ffi::c_void;
    use std::time::{Duration, Instant};

    use psvi_vk::host_import::{HostBuffer, host_pointer_type_bits, import_alignment};
    use psvi_vk::{
        Batch, Buffer, BufferDesc, CommandPool, Context, ContextConfig, DevicePolicy, MemoryClass,
        MemoryDependency, vk,
    };

    type Handle = *mut c_void;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileMappingW(f: Handle, a: *mut c_void, p: u32, hi: u32, lo: u32, n: *const u16) -> Handle;
        fn MapViewOfFile(m: Handle, acc: u32, hi: u32, lo: u32, len: usize) -> *mut c_void;
        fn UnmapViewOfFile(base: *const c_void) -> i32;
        fn CloseHandle(h: Handle) -> i32;
        fn VirtualAlloc(a: *mut c_void, n: usize, ty: u32, p: u32) -> *mut c_void;
        fn VirtualFree(a: *mut c_void, n: usize, ty: u32) -> i32;
        fn VirtualProtect(a: *mut c_void, n: usize, new: u32, old: *mut u32) -> i32;
    }

    #[link(name = "kernelbase", kind = "raw-dylib")]
    unsafe extern "system" {
        fn VirtualAlloc2(p: Handle, b: *mut c_void, n: usize, ty: u32, prot: u32, x: *mut c_void, c: u32) -> *mut c_void;
        fn MapViewOfFile3(m: Handle, p: Handle, b: *mut c_void, off: u64, n: usize, ty: u32, prot: u32, x: *mut c_void, c: u32) -> *mut c_void;
    }

    const LEN: u64 = 16 << 20;
    const PAGE_READONLY: u32 = 0x02;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;
    const MEM_COMMIT_RESERVE: u32 = 0x3000;
    const MEM_RELEASE: u32 = 0x8000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_RESERVE_PLACEHOLDER: u32 = 0x4_0000;
    const MEM_REPLACE_PLACEHOLDER: u32 = 0x4000;
    const FILE_MAP_WRITE: u32 = 0x2;

    /// The memory of one case, freed on drop.
    enum Mem {
        Private(u64),
        View(Handle, u64),
    }

    impl Mem {
        fn base(&self) -> u64 {
            match *self {
                Mem::Private(b) | Mem::View(_, b) => b,
            }
        }
    }

    impl Drop for Mem {
        fn drop(&mut self) {
            // SAFETY: freeing our own allocations / views (no import outlives its case).
            unsafe {
                match *self {
                    Mem::Private(b) => {
                        VirtualFree(b as *mut c_void, 0, MEM_RELEASE);
                    }
                    Mem::View(h, b) => {
                        UnmapViewOfFile(b as *const c_void);
                        CloseHandle(h);
                    }
                }
            }
        }
    }

    fn private() -> Mem {
        // SAFETY: plain allocation.
        let p = unsafe { VirtualAlloc(std::ptr::null_mut(), LEN as usize, MEM_COMMIT_RESERVE, PAGE_READWRITE) };
        assert!(!p.is_null());
        Mem::Private(p as u64)
    }

    fn section() -> Handle {
        // SAFETY: pagefile-backed section, PAGE_EXECUTE_READWRITE like the emulator's direct memory.
        let h = unsafe {
            CreateFileMappingW(usize::MAX as Handle, std::ptr::null_mut(), PAGE_EXECUTE_READWRITE, 0, LEN as u32, std::ptr::null())
        };
        assert!(!h.is_null());
        h
    }

    fn view() -> Mem {
        let h = section();
        // SAFETY: mapping the whole section.
        let p = unsafe { MapViewOfFile(h, FILE_MAP_WRITE, 0, 0, LEN as usize) };
        assert!(!p.is_null());
        Mem::View(h, p as u64)
    }

    /// A view mapped into a placeholder (the emulator's GuestBackingStore).
    fn placeholder_view() -> Mem {
        let h = section();
        // SAFETY: placeholder reservation replaced by a view of the whole section.
        unsafe {
            let base = VirtualAlloc2(std::ptr::null_mut(), std::ptr::null_mut(), LEN as usize, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, 0x01, std::ptr::null_mut(), 0);
            assert!(!base.is_null());
            let v = MapViewOfFile3(h, usize::MAX as Handle, base, 0, LEN as usize, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0);
            assert_eq!(v, base);
            Mem::View(h, v as u64)
        }
    }

    fn protect(a: u64, n: u64, p: u32) -> bool {
        let mut old = 0;
        // SAFETY: our own memory.
        unsafe { VirtualProtect(a as *mut c_void, n as usize, p, &mut old) != 0 }
    }

    fn fill(m: &Mem, seed: u32) {
        let s = unsafe { std::slice::from_raw_parts_mut(m.base() as *mut u32, (LEN / 4) as usize) };
        for (i, w) in s.iter_mut().enumerate() {
            *w = (i as u32).wrapping_mul(2_654_435_761) ^ seed;
        }
    }

    struct Case {
        name: &'static str,
        type_bits: Result<u32, String>,
        import: Result<f64, String>,
        note: String,
    }

    fn try_case(ctx: &Context, name: &'static str, m: &Mem, off: u64, len: u64, after: impl FnOnce(&HostBuffer) -> String) -> Case {
        let a = m.base() + off;
        // SAFETY: our own memory.
        let type_bits = unsafe { host_pointer_type_bits(ctx, a) }.map_err(|e| e.to_string());
        let t0 = Instant::now();
        // SAFETY: the memory outlives the import (dropped at the end of this function, before `m`).
        let imp = unsafe { HostBuffer::import(ctx, name, a, len, vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::STORAGE_BUFFER) };
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let (import, note) = match imp {
            Ok(h) => {
                let note = after(&h);
                drop(h);
                ctx.queue().wait(ctx.queue().timeline().last_submitted(), Some(Duration::from_secs(10))).ok();
                (Ok(ms), note)
            }
            Err(e) => (Err(e.to_string()), String::new()),
        };
        Case { name, type_bits, import, note }
    }

    /// GPU copies out of an import: the bytes as they are when the work runs, and the bus rate.
    fn copy_check(ctx: &Context, m: &Mem, h: &HostBuffer) -> Result<String, String> {
        let e = |x: psvi_vk::VkError| x.to_string();
        let vram = Buffer::new(ctx, &BufferDesc { name: "probe-vram", size: LEN, usage: vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC, class: MemoryClass::GpuOnly }).map_err(e)?;
        let back = Buffer::new(ctx, &BufferDesc { name: "probe-back", size: LEN, usage: vk::BufferUsageFlags::TRANSFER_DST, class: MemoryClass::Readback }).map_err(e)?;
        let mut pool = CommandPool::new(ctx, "probe").map_err(e)?;
        let dep = MemoryDependency {
            src_stage: vk::PipelineStageFlags2::COPY,
            src_access: vk::AccessFlags2::TRANSFER_WRITE,
            dst_stage: vk::PipelineStageFlags2::COPY,
            dst_access: vk::AccessFlags2::TRANSFER_READ,
        };
        let mut run = |reps: u32| -> Result<f64, String> {
            let mut rec = pool.begin_primary().map_err(e)?;
            for _ in 0..reps {
                rec.copy_buffer(h.buffer(), 0, &vram, 0, LEN).map_err(e)?;
                rec.memory_barrier(dep);
            }
            rec.copy_buffer(&vram, 0, &back, 0, LEN).map_err(e)?;
            let mut b = Batch::new();
            b.push(rec.finish().map_err(e)?);
            let t0 = Instant::now();
            let v = ctx.queue().submit(b).map_err(e)?;
            ctx.queue().wait(v, Some(Duration::from_secs(20))).map_err(e)?;
            Ok(t0.elapsed().as_secs_f64())
        };
        let want = |seed: u32| -> Vec<u8> {
            (0..(LEN / 4) as u32).flat_map(|i| (i.wrapping_mul(2_654_435_761) ^ seed).to_le_bytes()).collect()
        };
        fill(m, 1);
        run(1)?;
        let first = back.read(0, LEN).map_err(e)? == want(1);
        // A CPU write after the import (and after the first GPU read): the next copy sees it.
        fill(m, 2);
        run(1)?;
        let second = back.read(0, LEN).map_err(e)? == want(2);
        // Bus read rate: 8 copies of 16 MiB host -> VRAM (plus one VRAM -> readback).
        let one = run(1)?;
        let nine = run(9)?;
        let gbps = (8 * LEN) as f64 / (nine - one).max(1e-6) / 1e9;
        Ok(format!("first_copy_exact={first} cpu_write_seen={second} bus_read_gbps={gbps:.2}"))
    }

    pub fn main() {
        if std::env::var("PSVI_ALLOW_REAL_GPU").as_deref() != Ok("1") {
            eprintln!("set PSVI_ALLOW_REAL_GPU=1");
            std::process::exit(2);
        }
        let ctx = Context::new(&ContextConfig { policy: DevicePolicy::RealGpuIfAllowed, ..ContextConfig::default() }).expect("context");
        let caps = ctx.caps();
        let align = import_alignment(&ctx);
        println!(
            "HOST-IMPORT device={:?} driver={:?} {:?} external_memory_host available={} enabled={} min_imported_host_pointer_alignment={:#x}",
            caps.device_name, caps.driver_name, caps.driver_info, caps.available.external_memory_host, caps.enabled.external_memory_host, align
        );
        if align == 0 {
            println!("HOST-IMPORT-SUMMARY {{\"supported\":false}}");
            return;
        }
        let mut cases = Vec::new();
        let p = private();
        cases.push(try_case(&ctx, "private", &p, 0, LEN, |_| String::new()));
        drop(p);
        let v = view();
        cases.push(try_case(&ctx, "section_view", &v, 0, LEN, |_| String::new()));
        drop(v);
        let v = placeholder_view();
        cases.push(try_case(&ctx, "placeholder_view", &v, 0, LEN, |h| match copy_check(&ctx, &v, h) {
            Ok(s) => s,
            Err(e) => format!("copy_check_error={e:?}"),
        }));
        // A 4 KiB-aligned piece inside a 64 KiB granule (the import alignment, not the view's).
        cases.push(try_case(&ctx, "placeholder_view_4k_piece", &v, 0x3000, 0x5000, |_| String::new()));
        // Pages armed by the CPU-write source (read-only) before the import.
        let armed = protect(v.base(), LEN, PAGE_READONLY);
        cases.push(try_case(&ctx, "readonly_pages", &v, 0, LEN, |_| String::new()));
        protect(v.base(), LEN, PAGE_READWRITE);
        // Imported first, then armed and disarmed (the source's VirtualProtect on imported pages).
        cases.push(try_case(&ctx, "protect_after_import", &v, 0, LEN, |_| {
            let ro = protect(v.base() + 0x10000, 0x4000, PAGE_READONLY);
            let rw = protect(v.base() + 0x10000, 0x4000, PAGE_READWRITE);
            format!("virtualprotect_ro_ok={ro} rw_ok={rw}")
        }));
        drop(v);
        // Import cost by size (pinning): 1, 16 MiB on a placeholder view.
        let v = placeholder_view();
        cases.push(try_case(&ctx, "import_1mib", &v, 0, 1 << 20, |_| String::new()));
        drop(v);
        let mut json = Vec::new();
        for c in &cases {
            println!(
                "HOST-IMPORT case={} type_bits={} import={} {}",
                c.name,
                match &c.type_bits { Ok(b) => format!("{b:#b}"), Err(e) => format!("error({e})") },
                match &c.import { Ok(ms) => format!("ok({ms:.3} ms)"), Err(e) => format!("error({e})") },
                c.note
            );
            json.push(format!(
                "{{\"case\":\"{}\",\"type_bits\":{},\"import_ok\":{},\"import_ms\":{},\"note\":\"{}\"}}",
                c.name,
                c.type_bits.as_ref().map_or(-1, |b| i64::from(*b)),
                c.import.is_ok(),
                c.import.as_ref().map_or(-1.0, |m| *m),
                c.note
            ));
        }
        println!(
            "HOST-IMPORT-SUMMARY {{\"supported\":true,\"alignment\":{align},\"armed_before\":{armed},\"cases\":[{}]}}",
            json.join(",")
        );
    }
}
