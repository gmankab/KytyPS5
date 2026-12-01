//! The memory-walk limit default through the ABI 1.8 C entry point (the binding PSVI prefers; the
//! only one on Windows): the setter changes the effective limit and the store's keyed stamp gains
//! the emulator's term (shaderStoreFormat.h CodegenSwitchKey). Own test binary: the setter changes
//! process-global translator state. Skips in stub builds, with bundles before ABI 1.8, and when
//! KYTY_SHADER_WALK_LIMIT overrides the default.

use psvi_shader::{EMULATOR_WALK_LOOP_LIMIT, WalkLimitBinding};

#[test]
fn c_entry_point_sets_the_walk_limit_default() {
    if !psvi_shader::available() || std::env::var_os("KYTY_SHADER_WALK_LIMIT").is_some() {
        eprintln!("SKIP: stub build or KYTY_SHADER_WALK_LIMIT set");
        return;
    }
    if psvi_shader::walk_loop_limit_binding() != Some(WalkLimitBinding::CEntryPoint) {
        eprintln!(
            "SKIP: bundle before ABI 1.8 ({:?})",
            psvi_shader::walk_loop_limit_binding()
        );
        return;
    }
    let caps = psvi_shader::version().unwrap().capabilities;
    assert_ne!(caps & psvi_shader_sys::KYTY_SHADER_CAP_WALK_LOOP_LIMIT, 0);
    // PSVI's copy of the emulator's value is the library's.
    assert_eq!(
        psvi_shader::library_emulator_walk_loop_limit(),
        Some(EMULATOR_WALK_LOOP_LIMIT)
    );

    let stamp = 783_651_960_052_516_993u64;
    psvi_shader::set_walk_loop_limit_default(0).unwrap();
    assert_eq!(psvi_shader::walk_loop_limit(), Some(0));
    let off = psvi_shader::keyed_stamp(stamp).unwrap();

    psvi_shader::set_walk_loop_limit_default(EMULATOR_WALK_LOOP_LIMIT).unwrap();
    assert_eq!(
        psvi_shader::walk_loop_limit(),
        Some(EMULATOR_WALK_LOOP_LIMIT)
    );
    let on = psvi_shader::keyed_stamp(stamp).unwrap();
    let term = 0x7761_6c6b_6c69_6d00u64
        ^ u64::from(EMULATOR_WALK_LOOP_LIMIT).wrapping_mul(0x9fb2_1c65_1e98_df25);
    assert_eq!(off ^ on, term);

    psvi_shader::set_walk_loop_limit_default(0).unwrap();
    assert_eq!(psvi_shader::walk_loop_limit(), Some(0));
    assert_eq!(psvi_shader::keyed_stamp(stamp).unwrap(), off);
}
