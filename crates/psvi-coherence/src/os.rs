//! Small OS helpers shared by the protection-based mechanisms (class E, and later the
//! protection-fault tracker on Windows): page protection and a fault-context-safe yield.
//!
//! Both helpers are plain system calls (no allocation, no lock), usable from a SIGSEGV handler
//! on unix and from a vectored exception handler on Windows.

// OS interface module: unsafe allowed for mprotect / VirtualProtect / VirtualQuery and the yield call; each block states its contract.
#![allow(unsafe_code)]

use std::ops::Range;

/// Sets `range` to no access (`rw == false`) or read/write (`rw == true`).
///
/// Windows: `VirtualProtect` cannot span separately mapped views (or allocations), so the range
/// is split at allocation boundaries with `VirtualQuery` and each piece is changed on its own.
/// The new protection cannot exceed a view's maximum protection: guest memory must be mapped
/// read/write (a pagefile-backed section view mapped with `FILE_MAP_WRITE` / `PAGE_READWRITE`);
/// making a view without write access inaccessible is refused (`InvalidInput`), since it could
/// never be given back. Only the error paths allocate (the read/write direction, used in fault
/// context, does not allocate on success). On an error the pieces already changed keep their new protection; the caller restores.
///
/// # Safety
/// `range` must be page-aligned memory the caller owns; no access to it may rely on the old
/// protection afterwards.
pub unsafe fn protect(range: Range<u64>, rw: bool) -> std::io::Result<()> {
    if range.is_empty() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        let prot = if rw {
            libc::PROT_READ | libc::PROT_WRITE
        } else {
            libc::PROT_NONE
        };
        // SAFETY: caller contract; async-signal-safe system call.
        let rc = unsafe {
            libc::mprotect(
                range.start as *mut libc::c_void,
                (range.end - range.start) as usize,
                prot,
            )
        };
        if rc != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{
            MEM_MAPPED, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS,
            PAGE_READWRITE, VirtualProtect, VirtualQuery,
        };
        let prot = if rw { PAGE_READWRITE } else { PAGE_NOACCESS };
        let mut a = range.start;
        while a < range.end {
            // SAFETY: zeroed MEMORY_BASIC_INFORMATION is valid (plain integers and pointers).
            let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: valid out pointer of the right size; querying never faults.
            let n = unsafe {
                VirtualQuery(
                    a as *const _,
                    &mut mbi,
                    std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                )
            };
            if n == 0 {
                return Err(std::io::Error::last_os_error());
            }
            // The region starts at `mbi.BaseAddress` (page of `a`) and has uniform attributes
            // inside one allocation (one view), so `a .. end` never crosses a view boundary.
            let region_end = (mbi.BaseAddress as u64).saturating_add(mbi.RegionSize as u64);
            let end = region_end.min(range.end);
            if end <= a {
                return Err(std::io::Error::other("VirtualQuery returned an empty region"));
            }
            // A view mapped without write access could be made inaccessible but never given
            // back read/write (the fetch would then fault forever): refuse it up front.
            if !rw
                && mbi.Type == MEM_MAPPED
                && mbi.AllocationProtect & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE) == 0
            {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!(
                        "view at {:#x} is not mapped read/write (protection {:#x})",
                        mbi.AllocationBase as u64, mbi.AllocationProtect
                    ),
                ));
            }
            let mut old = 0u32;
            // SAFETY: caller contract; `a .. end` lies inside one allocation (see above).
            let ok = unsafe { VirtualProtect(a as *const _, (end - a) as usize, prot, &mut old) };
            if ok == 0 {
                return Err(std::io::Error::last_os_error());
            }
            a = end;
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = rw;
        Err(std::io::Error::other("page protection unsupported"))
    }
}

/// Gives up the CPU (spin-wait in fault context: no futex, no lock).
pub fn yield_cpu() {
    #[cfg(unix)]
    // SAFETY: sched_yield is async-signal-safe and has no preconditions.
    unsafe {
        libc::sched_yield();
    }
    #[cfg(windows)]
    // SAFETY: SwitchToThread has no preconditions; safe in a vectored exception handler.
    unsafe {
        windows_sys::Win32::System::Threading::SwitchToThread();
    }
    #[cfg(not(any(unix, windows)))]
    std::hint::spin_loop();
}
