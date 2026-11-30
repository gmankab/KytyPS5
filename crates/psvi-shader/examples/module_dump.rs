//! Dumps stored modules and their recipes by module id (diagnostics).
//!
//! `module_dump <out dir> <module id hex>...`; the store directory (or `.shaders` file) comes
//! from `PSVI_SHADER_STORE`. Per module id: `<id>.spv` (the stored SPIR-V, what the renderer
//! hands to the driver), `<id>.info.txt` (module facts), and for every recipe variant that
//! names the id `<id>.<n>.guest.bin` (the guest program's dwords) with its key printed.
use std::io::Write;

fn main() {
    let mut args = std::env::args().skip(1);
    let out = std::path::PathBuf::from(args.next().expect("out dir"));
    let ids: Vec<u64> = args
        .map(|a| u64::from_str_radix(&a, 16).expect("module id (hex)"))
        .collect();
    std::fs::create_dir_all(&out).unwrap();
    let _ = psvi_shader::init(false, true);
    let dir = std::path::PathBuf::from(std::env::var(psvi_shader::files::STORE_ENV).unwrap());
    let store_path = psvi_shader::files::locate_store(&dir).unwrap();
    let store = psvi_shader::Store::open(&store_path).unwrap();
    let si = store.info().unwrap();
    println!(
        "store {}: {} records, {} modules, profile {:?}, max compute shared memory {}",
        store_path.display(),
        si.record_count,
        si.module_count,
        si.profile,
        si.max_compute_shared_memory
    );
    // Every module record of an id (a store may hold the id more than once).
    for i in 0..si.record_count {
        let r = store.record(i).unwrap();
        if r.kind != psvi_shader::RecordKind::Module || !ids.contains(&r.module_id) {
            continue;
        }
        let m = store.load_module(i).unwrap();
        let words = m.spirv();
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let name = format!("{:016x}", r.module_id);
        let first = store.find_module(r.module_id).unwrap();
        let file = if first == i {
            out.join(format!("{name}.spv"))
        } else {
            out.join(format!("{name}.record{i}.spv"))
        };
        std::fs::write(&file, &bytes).unwrap();
        let info = m.info().unwrap();
        let mut f = std::fs::File::create(out.join(format!("{name}.info.txt"))).unwrap();
        writeln!(f, "record {i} (first record of the id: {first})").unwrap();
        writeln!(f, "key {:x?}", r.key).unwrap();
        writeln!(f, "{info:#x?}").unwrap();
        writeln!(f, "specialization {:02x?}", m.specialization()).unwrap();
        for (n, b) in m.buffers().iter().enumerate() {
            writeln!(f, "buffer {n}: {b:x?}").unwrap();
        }
        for (n, b) in m.images().iter().enumerate() {
            writeln!(f, "image {n}: {b:x?}").unwrap();
        }
        writeln!(f, "user data registers {:?}", m.user_data_registers()).unwrap();
        writeln!(f, "address bases {:?}", m.address_bases()).unwrap();
        writeln!(f, "user address bases {:?}", m.user_address_bases()).unwrap();
        println!(
            "module {name}: record {i} (first {first}), {} words, xxh3 {:016x}, code hash {:016x}, wave {}, flags {:#x}, key hash {:016x}",
            words.len(),
            xxhash_rust::xxh3::xxh3_64(&bytes),
            info.shader_hash,
            info.wave_size,
            info.info_flags,
            r.key.packed_hash()
        );
    }
    let rc_path = psvi_shader::files::locate_recipes(&dir).unwrap();
    let rc = psvi_shader::Recipes::open(&rc_path).unwrap();
    let mut n = 0;
    for i in 0..rc.info().unwrap().variant_count {
        let r = rc.get(i).unwrap();
        if !ids.contains(&r.module_id) {
            continue;
        }
        let name = format!("{:016x}.{n}.guest.bin", r.module_id);
        n += 1;
        let bytes: Vec<u8> = r.code.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(out.join(&name), &bytes).unwrap();
        if !r.back_code.is_empty() {
            let b: Vec<u8> = r.back_code.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(out.join(format!("{name}.back")), &b).unwrap();
        }
        println!(
            "recipe {i}: module {:016x} key {:016x} code hash {:016x} stage {} udc {} wave {} user data base {} window {}..{} spec {} bytes {:02x?} input info {} bytes (usable {}) {:02x?} code {} dwords back {} static {:x?} user data {:x?} -> {name}",
            r.module_id,
            r.key.packed_hash(),
            r.key.hash,
            r.key.stage,
            r.key.user_data_count,
            r.wave_size,
            r.user_data_base,
            r.window.begin,
            r.window.end,
            r.specialization.len(),
            r.specialization,
            r.input_info.len(),
            r.input_info_usable,
            r.input_info,
            r.code.len(),
            r.back_code.len(),
            r.key.static_state,
            r.user_data
        );
    }
}
