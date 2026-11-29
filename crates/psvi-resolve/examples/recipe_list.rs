//! Lists recipe variants of one code hash (exploration): key hash, window, specialization hash,
//! module id. `recipe_list <code hash hex>`; store dir from PSVI_SHADER_STORE.
fn main() {
    let code = u64::from_str_radix(&std::env::args().nth(1).unwrap(), 16).unwrap();
    let _ = psvi_shader::init(false, true);
    let dir = std::path::PathBuf::from(std::env::var("PSVI_SHADER_STORE").unwrap());
    let rc = psvi_shader::Recipes::open(&psvi_shader::files::recipes_file(&dir).unwrap()).unwrap();
    for i in 0..rc.info().unwrap().variant_count {
        let r = rc.get(i).unwrap();
        if r.key.hash == code {
            let profile = psvi_shader::default_profile();
            let tr = r.translate(profile).and_then(|p| p.plan().map(|_| ()));
            println!("  translate (default profile): {tr:?}");
            println!(
                "key {:016x} stage {} udc {} window {}..{} spec {:016x} ({} bytes) module {:016x} input info {} bytes usable {} code {} dwords static {:x?}",
                r.key.packed_hash(),
                r.key.stage,
                r.key.user_data_count,
                r.window.begin,
                r.window.end,
                xxhash_rust::xxh3::xxh3_64(r.specialization),
                r.specialization.len(),
                r.module_id,
                r.input_info.len(),
                r.input_info_usable,
                r.code.len(),
                r.key.static_state
            );
        }
    }
}
