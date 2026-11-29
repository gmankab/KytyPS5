//! `shc-modes --recipes <file>`: how the corpus sets the shader MODE register (float rounding,
//! denormals, IEEE, DX10 clamp): per stage, programs whose code has S_SETREG*/S_SETREG_IMM32 (with
//! the hardware register id), S_DENORM_MODE, S_ROUND_MODE, and the input info's float_mode values
//! (compute: byte 29, pixel: byte 136). CPU only, read-only.

use psvi_shc::decode::{Opcode, decode_program};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let Some(recipes) = a.iter().position(|x| x == "--recipes").and_then(|i| a.get(i + 1)) else {
        eprintln!("usage: shc-modes --recipes <file>");
        std::process::exit(2);
    };
    psvi_shader::init(true, true).ok();
    let rec = psvi_shader::Recipes::open(Path::new(recipes)).expect("recipes");
    let info = rec.info().expect("info");
    let mut seen = HashSet::new();
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for i in 0..info.variant_count {
        let Ok(r) = rec.get(i) else { continue };
        let stage = psvi_shc_review::stage_class(r.key.stage);
        let fm = match r.key.stage {
            3 => r.input_info.get(29).copied(),
            2 => r.input_info.get(136).copied(),
            _ => None,
        };
        if let Some(f) = fm {
            if seen.insert((r.key.hash, r.key.stage, 1u8, f)) {
                *counts.entry(format!("{stage} float_mode {f:#04x} (programs)")).or_default() += 1;
            }
        }
        if !seen.insert((r.key.hash, r.key.stage, 0u8, 0)) {
            continue;
        }
        *counts.entry(format!("{stage} programs")).or_default() += 1;
        let Ok(p) = decode_program(r.code) else { continue };
        let mut kinds: HashSet<String> = HashSet::new();
        for inst in &p.instructions {
            let name = format!("{:?}", inst.opcode);
            if inst.opcode == Opcode::SSetregB32 || name.contains("Setreg") {
                // simm16: hwreg id [5:0], offset [10:6], size-1 [15:11]
                kinds.insert(format!("{name} hwreg {} offset {} size {}", inst.src1.value & 0x3f, (inst.src1.value >> 6) & 0x1f, ((inst.src1.value >> 11) & 0x1f) + 1));
            } else if name.contains("DenormMode") || name.contains("RoundMode") {
                kinds.insert(name);
            }
        }
        for k in kinds {
            *counts.entry(format!("{stage} {k}")).or_default() += 1;
        }
    }
    for (k, n) in counts {
        println!("{n:7}  {k}");
    }
}
