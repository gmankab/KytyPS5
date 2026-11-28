//! The service over the real store on lavapipe with validation: compute and graphics requests
//! through every first-seen policy, de-duplication, driver cache save/load. Needs the translator
//! library at build time (KYTY_SHADER_LIB_DIR) and PSVI_SHADER_STORE at run time; skips
//! otherwise. Set VK_DRIVER_FILES to the lavapipe ICD.

use std::path::PathBuf;
use std::sync::Arc;

use psvi_compile::service::{DrawDecision, FirstSeenPolicy, Priority, Service, ServiceConfig};
use psvi_compile::store::{DriverCacheConfig, PipelineRequest, StoreCompiler};
use psvi_pipeline::device::{CompileDeviceConfig, PipelineDevice};
use psvi_pipeline::key::GraphicsPipelineKey;
use psvi_shader::{RecordKind, Store};

fn setup() -> Option<(Arc<PipelineDevice>, PathBuf)> {
    if !psvi_shader::available() {
        eprintln!("SKIP: translator library not linked");
        return None;
    }
    let Some(dir) = std::env::var_os("PSVI_SHADER_STORE").map(PathBuf::from) else {
        eprintln!("SKIP: PSVI_SHADER_STORE unset");
        return None;
    };
    let dev = match PipelineDevice::create_compile_device(&CompileDeviceConfig::default()) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("SKIP: {e}");
            return None;
        }
    };
    psvi_shader::init(false, true).unwrap();
    Some((
        dev,
        psvi_shader::files::store_file(&dir).expect("no .shaders"),
    ))
}

/// A few compute module ids and non-rect graphics keys whose stages are vertex+pixel without
/// subgroup ops in the vertex stage (lavapipe lacks those), picked deterministically.
fn pick(store: &Store, n: usize) -> (Vec<u64>, Vec<GraphicsPipelineKey>) {
    let info = store.info().unwrap();
    let mut cs = Vec::new();
    let mut gk = Vec::new();
    for i in 0..info.record_count {
        let r = store.record(i).unwrap();
        match r.kind {
            RecordKind::Module if r.key.stage == 3 && cs.len() < n && r.spirv_words < 20_000 => {
                cs.push(r.module_id)
            }
            RecordKind::GraphicsPipeline if gk.len() < 4 * n => {
                let k = GraphicsPipelineKey::from_bytes(&r.pipeline_key).unwrap();
                if !k.is_rect_list() && k.rendering.depth_format != 129 {
                    gk.push(k);
                }
            }
            _ => {}
        }
    }
    (cs, gk)
}

#[test]
fn service_over_store() {
    let Some((dev, path)) = setup() else { return };
    let store = Store::open(&path).unwrap();
    let (cs, gk) = pick(&store, 6);
    let tmp = std::env::temp_dir().join(format!("psvi-compile-cache-{}.bin", std::process::id()));
    let cc = DriverCacheConfig {
        path: Some(tmp.clone()),
        budget_bytes: 1 << 30,
    };
    let compiler = StoreCompiler::new(Arc::clone(&dev), store, cc.clone()).unwrap();
    for policy in [
        FirstSeenPolicy::Wait,
        FirstSeenPolicy::FastLink,
        FirstSeenPolicy::Skip,
    ] {
        let svc = Service::new(
            StoreCompiler::new(
                Arc::clone(&dev),
                Store::open(&path).unwrap(),
                DriverCacheConfig::default(),
            )
            .unwrap(),
            ServiceConfig { workers: 3, policy },
        );
        // Background requests first (as from registration / recipes), then the frame path.
        for &id in &cs {
            let _ = svc.request(
                PipelineRequest::Compute {
                    module_id: id,
                    translate: None,
                },
                Priority::Registered,
            );
        }
        let mut used = 0;
        let mut safe = 0;
        for &id in &cs {
            match svc.for_draw(PipelineRequest::Compute {
                module_id: id,
                translate: None,
            }) {
                DrawDecision::Use(p) => {
                    assert_eq!(p.modules[0].facts.module_id, id);
                    used += 1;
                }
                DrawDecision::SafeLane(r) => {
                    eprintln!("safe lane: {r}");
                    safe += 1;
                }
                DrawDecision::Skip => {}
            }
        }
        for k in gk.iter().take(6) {
            let req = PipelineRequest::Graphics {
                key: Box::new(*k),
                rect: vec![],
                translate: vec![],
            };
            let h = svc.request(req.clone(), Priority::NeededNow);
            match h.wait_final() {
                psvi_compile::service::Outcome::Ready(p) => {
                    assert_eq!(
                        p.modules.len(),
                        k.stage_ids.iter().filter(|&&i| i != 0).count()
                    );
                }
                psvi_compile::service::Outcome::SafeLane(r) => eprintln!("graphics safe lane: {r}"),
            }
            assert!(h.same(&svc.request(req, Priority::Predicted)));
        }
        let st = svc.stats();
        eprintln!(
            "{policy:?}: used {used} safe {safe} {}",
            serde_json::to_string(&st).unwrap()
        );
        assert!(st.dedup_hits >= cs.len() as u64);
        if policy != FirstSeenPolicy::Skip {
            assert_eq!(used + safe, cs.len());
        }
    }
    // Driver cache persistence through the compiler.
    use psvi_compile::service::{BuildMode, Compiler};
    let _ = compiler
        .compile(
            &PipelineRequest::Compute {
                module_id: cs[0],
                translate: None,
            },
            BuildMode::Optimized,
        )
        .unwrap();
    let n = compiler.save_driver_cache().unwrap();
    assert!(n > 0);
    let again = StoreCompiler::new(Arc::clone(&dev), Store::open(&path).unwrap(), cc).unwrap();
    assert_eq!(again.driver_cache_loaded().0 as u64, n);
    let _ = std::fs::remove_file(&tmp);
    let v = dev.validation();
    // Validation errors on lavapipe come only from its device gaps (see the sweep report).
    for m in v.messages().iter().filter(|m| m.starts_with("E: ")) {
        assert!(
            m.contains("06343")
                || m.contains("08740")
                || m.contains("08742")
                || m.contains("06585")
                || m.contains("06586"),
            "unexpected validation error: {m}"
        );
    }
}

#[test]
fn new_variant_is_translated_on_the_worker() {
    use psvi_compile::service::{BuildMode, Compiler};
    use psvi_compile::translate::{LibraryTranslator, TranslateRequest};
    let Some((dev, path)) = setup() else { return };
    let store = Store::open(&path).unwrap();
    let profile = store.info().unwrap().profile;
    let recipes = psvi_shader::Recipes::open(
        &psvi_shader::files::recipes_file(path.parent().unwrap()).unwrap(),
    )
    .unwrap();
    // A compute recipe with a stored module, small enough to translate quickly.
    let ri = recipes.info().unwrap();
    let mut req = None;
    for i in 0..ri.variant_count {
        let r = recipes.get(i).unwrap();
        if r.key.stage != 3 || !r.input_info_usable || r.code.is_empty() || r.code.len() > 4000 {
            continue;
        }
        if store.find_module(r.module_id).is_err() {
            continue;
        }
        req = Some(Arc::new(TranslateRequest {
            module_id: r.module_id,
            key: r.key.clone(),
            code: r.code.to_vec(),
            back_code: r.back_code.to_vec(),
            input_info: r.input_info.to_vec(),
            user_data: r.user_data.to_vec(),
            user_data_base: r.user_data_base,
            wave_size: r.wave_size,
            specialization: r.specialization.to_vec(),
            window: (r.window.begin, r.window.end),
        }));
        break;
    }
    let req = req.expect("no small compute recipe");
    let id = req.module_id;
    let mut c = StoreCompiler::new(Arc::clone(&dev), store, DriverCacheConfig::default())
        .unwrap()
        .with_translator(Box::new(LibraryTranslator { profile }));
    c.forget_stored_module(id);
    assert!(!c.has_module(id));
    // Without the translate request: safe lane (missing module).
    assert!(
        c.compile(
            &PipelineRequest::Compute {
                module_id: id,
                translate: None
            },
            BuildMode::Optimized
        )
        .is_err()
    );
    // With it: translated, emitted and compiled on the calling (worker) thread.
    let p = c
        .compile(
            &PipelineRequest::Compute {
                module_id: id,
                translate: Some(req),
            },
            BuildMode::Optimized,
        )
        .unwrap();
    assert_eq!(p.modules[0].facts.module_id, id);
}
