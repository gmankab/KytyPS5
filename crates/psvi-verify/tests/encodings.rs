//! Cross-check of the numeric encodings that are written down in more than one place:
//! intake event kinds (psvi-ir's `EventKind::raw`, psvi-trace's `format::kind`, psvi-ffi's
//! `abi::kind`) and the C header's constants (`include/psvi_ffi.h`) against the Rust values.

use psvi_ir::EventKind;
use std::collections::HashMap;

#[test]
fn event_kinds_agree_everywhere() {
    use psvi_trace::format::kind as t;
    let pairs = [
        (
            EventKind::Submit,
            t::SUBMIT,
            Some(psvi_ffi::abi::kind::SUBMIT),
        ),
        (
            EventKind::ComputeSubmit,
            t::COMPUTE_SUBMIT,
            Some(psvi_ffi::abi::kind::COMPUTE_SUBMIT),
        ),
        (
            EventKind::Release,
            t::RELEASE,
            Some(psvi_ffi::abi::kind::RELEASE),
        ),
        (EventKind::Flip, t::FLIP, Some(psvi_ffi::abi::kind::FLIP)),
        (
            EventKind::SuspendPoint,
            t::SUSPEND_POINT,
            Some(psvi_ffi::abi::kind::SUSPEND_POINT),
        ),
        (
            EventKind::ShaderRegistration,
            t::SHADER,
            Some(psvi_ffi::abi::kind::SHADER),
        ),
        (EventKind::VideoOut, t::VIDEO_OUT, None),
        (EventKind::Start, t::START, None),
        (EventKind::End, t::END, None),
    ];
    for (ir, trace, ffi) in pairs {
        assert_eq!(ir.raw(), trace, "{ir:?}: psvi-ir vs psvi-trace");
        assert_eq!(EventKind::from_raw(trace), ir);
        if let Some(f) = ffi {
            assert_eq!(ir.raw(), f, "{ir:?}: psvi-ir vs psvi-ffi");
        }
    }
}

fn header_defines() -> HashMap<String, i64> {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../psvi-ffi/include/psvi_ffi.h");
    let text = std::fs::read_to_string(&path).expect("psvi_ffi.h");
    let mut m = HashMap::new();
    for line in text.lines() {
        let mut f = line.split_whitespace();
        if f.next() != Some("#define") {
            continue;
        }
        let (Some(name), Some(val)) = (f.next(), f.next()) else {
            continue;
        };
        let v = val
            .trim_start_matches('(')
            .trim_end_matches(')')
            .trim_end_matches('u');
        if let Ok(n) = v.parse::<i64>() {
            m.insert(name.to_string(), n);
        }
    }
    m
}

#[test]
fn ffi_header_constants_match_rust() {
    let h = header_defines();
    let want: &[(&str, i64)] = &[
        (
            "PSVI_FFI_ABI_VERSION",
            i64::from(psvi_ffi::abi::FFI_ABI_VERSION),
        ),
        ("PSVI_FFI_OK", i64::from(psvi_ffi::abi::status::OK)),
        (
            "PSVI_FFI_BAD_ARG",
            i64::from(psvi_ffi::abi::status::BAD_ARG),
        ),
        (
            "PSVI_FFI_TOO_SMALL",
            i64::from(psvi_ffi::abi::status::TOO_SMALL),
        ),
        ("PSVI_FFI_PANIC", i64::from(psvi_ffi::abi::status::PANIC)),
        (
            "PSVI_FFI_UNKNOWN_OPTION",
            i64::from(psvi_ffi::abi::status::UNKNOWN_OPTION),
        ),
        ("PSVI_MEM_OK", i64::from(psvi_host::abi::mem_status::OK)),
        (
            "PSVI_MEM_UNMAPPED",
            i64::from(psvi_host::abi::mem_status::UNMAPPED),
        ),
        (
            "PSVI_MEM_NOT_RECORDED",
            i64::from(psvi_host::abi::mem_status::NOT_RECORDED),
        ),
        (
            "PSVI_MEM_NOT_CONTIGUOUS",
            i64::from(psvi_host::abi::mem_status::NOT_CONTIGUOUS),
        ),
    ];
    for (name, v) in want {
        assert_eq!(h.get(*name), Some(v), "{name} in psvi_ffi.h");
    }
}
