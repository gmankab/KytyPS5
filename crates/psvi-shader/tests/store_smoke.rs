//! Smoke test against the real library and warm store: needs KYTY_SHADER_LIB_DIR at build time and
//! PSVI_SHADER_STORE (a pipeline-cache directory or a .shaders file) at run time.

use psvi_shader::*;
use std::path::PathBuf;

fn store_dir() -> Option<PathBuf> {
    if !available() {
        eprintln!("SKIP: psvi-shader built against the stub (set KYTY_SHADER_LIB_DIR)");
        return None;
    }
    match std::env::var_os("PSVI_SHADER_STORE") {
        Some(p) => Some(PathBuf::from(p)),
        None => {
            eprintln!("SKIP: PSVI_SHADER_STORE unset");
            None
        }
    }
}

#[test]
fn stub_reports_unavailable() {
    if available() {
        assert!(version().is_ok());
    } else {
        assert!(matches!(version(), Err(Error::Unavailable)));
        assert!(matches!(WalkScratch::new(), Err(Error::Unavailable)));
    }
}

#[test]
fn store_read_translate_emit_identical() {
    let Some(dir) = store_dir() else { return };
    init(false, true).unwrap();
    let v = version().unwrap();
    eprintln!(
        "library {:#x} caps {:#x} label {}",
        v.abi_version, v.capabilities, v.build_label
    );
    let store = Store::open(&files::store_file(&dir).expect("no .shaders")).unwrap();
    let info = store.info().unwrap();
    eprintln!(
        "store: {} records, {} modules",
        info.record_count, info.module_count
    );
    assert!(info.module_count > 0);

    // A module record with a plan: plan loads and round-trips.
    let mut with_plan = None;
    for i in 0..info.record_count {
        let r = store.record(i).unwrap();
        if r.kind == RecordKind::Module && r.plan_size > 0 {
            with_plan = Some((i, r));
            break;
        }
    }
    let (idx, rec) = with_plan.expect("no module with a plan");
    let plan = store.load_plan(idx).unwrap();
    let pi = plan.info().unwrap();
    assert_eq!(pi.shader_hash, rec.key.hash);
    let bytes = plan.serialize().unwrap();
    let plan2 = Plan::deserialize(bytes.bytes()).unwrap();
    assert_eq!(plan2.serialize().unwrap().bytes(), bytes.bytes());
    assert_eq!(store.find_program(&rec.key).unwrap(), idx);

    // Recipes: translate + emit reproduces stored modules byte for byte.
    let recipes = Recipes::open(&files::recipes_file(&dir).expect("no .recipes")).unwrap();
    let ri = recipes.info().unwrap();
    let mut checked = 0;
    for i in 0..ri.variant_count {
        let r = recipes.get(i).unwrap();
        if r.code.is_empty() || !r.input_info_usable {
            continue;
        }
        let Ok(mi) = store.find_module(r.module_id) else {
            continue;
        };
        let stored = store.load_module(mi).unwrap();
        let prog = r.translate(info.profile).unwrap();
        let m = prog.emit(r.specialization, r.window, info.profile).unwrap();
        assert_eq!(m.info().unwrap().module_id, r.module_id);
        assert_eq!(m.spirv(), stored.spirv());
        assert_eq!(m.specialization(), stored.specialization());
        // Per-resource views: counts as in the compiled info, emitted == stored.
        let si = stored.info().unwrap();
        assert_eq!(stored.buffers().len() as u32, si.buffer_count);
        assert_eq!(stored.images().len() as u32, si.image_count);
        assert_eq!(stored.samplers().len() as u32, si.sampler_count);
        assert_eq!(stored.sampled_pairs().len() as u32, si.sampled_pair_count);
        assert_eq!(stored.address_bases().len() as u32, si.address_base_count);
        assert_eq!(
            stored.user_address_bases().len() as u32,
            si.user_address_base_count
        );
        assert_eq!(
            stored.user_data_registers().len() as u32,
            si.user_data_register_count
        );
        assert_eq!(
            stored.rect_parameters().len() as u32,
            si.rect_parameter_count
        );
        assert_eq!(m.buffers(), stored.buffers());
        assert_eq!(m.images(), stored.images());
        assert_eq!(m.samplers(), stored.samplers());
        assert_eq!(m.user_data_registers(), stored.user_data_registers());
        // Spec decode/encode round trip on real data.
        let s = Specialization::decode(r.specialization).unwrap();
        assert_eq!(s.encode(), r.specialization);
        let push = stored.info().unwrap().push_data_start_dword;
        assert_eq!(
            r.key.module_id(push, r.specialization).unwrap(),
            r.module_id
        );
        checked += 1;
        if checked == 3 {
            break;
        }
    }
    assert_eq!(checked, 3);
}
