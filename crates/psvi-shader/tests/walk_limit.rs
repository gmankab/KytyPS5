//! The memory-walk limit default (set as the emulator sets it) enters the store's keyed stamp
//! with the emulator's term (shaderStoreFormat.h CodegenSwitchKey). Own test binary: the setter
//! changes process-global translator state. Skips in stub builds, with bundles without the
//! setter, and when KYTY_SHADER_WALK_LIMIT overrides the default.

#[test]
fn walk_limit_default_keys_the_stamp_like_the_emulator() {
    if !psvi_shader::available() || std::env::var_os("KYTY_SHADER_WALK_LIMIT").is_some() {
        eprintln!("SKIP: stub build or KYTY_SHADER_WALK_LIMIT set");
        return;
    }
    let stamp = 783_651_960_052_516_993u64;
    psvi_shader::set_walk_loop_limit_default(0).ok();
    let off = psvi_shader::keyed_stamp(stamp).unwrap();
    match psvi_shader::set_walk_loop_limit_default(psvi_shader::EMULATOR_WALK_LOOP_LIMIT) {
        Ok(()) => {}
        Err(e) => {
            eprintln!("SKIP: {e}");
            return;
        }
    }
    let on = psvi_shader::keyed_stamp(stamp).unwrap();
    let term = 0x7761_6c6b_6c69_6d00u64
        ^ u64::from(psvi_shader::EMULATOR_WALK_LOOP_LIMIT).wrapping_mul(0x9fb2_1c65_1e98_df25);
    assert_eq!(off ^ on, term);
    psvi_shader::set_walk_loop_limit_default(0).unwrap();
    assert_eq!(psvi_shader::keyed_stamp(stamp).unwrap(), off);
}
