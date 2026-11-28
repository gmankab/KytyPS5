//! Per op and stage comparison of a resolved stage with the oracle's snapshot record.

use crate::oracle::{Core, SnapRecord};
use crate::resolve::ResolvedStage;
use psvi_shader::Specialization;

/// One difference.
#[derive(Clone, Debug)]
pub struct Diff {
    pub class: &'static str,
    pub detail: String,
}

fn d(class: &'static str, detail: String) -> Diff {
    Diff { class, detail }
}

/// Flattened-SRT word positions that hold the image heap's slot device address (host specific).
fn heap_address_words(spec: &[u8]) -> Vec<usize> {
    let Ok(s) = Specialization::decode(spec) else {
        return Vec::new();
    };
    let mut v = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for i in s.images.iter().filter(|i| i.heap) {
        let o = i.indirect_mapping_offset as usize;
        if seen.insert(o) {
            v.extend([o + 1, o + 2]);
        }
    }
    v
}

fn desc_diff(kind: &'static str, ours: &[[u32; 9]], theirs: &[[u32; 9]], out: &mut Vec<Diff>) {
    for (i, (a, b)) in ours.iter().zip(theirs).enumerate() {
        if a != b {
            let words: Vec<String> = (0..9)
                .filter(|&k| a[k] != b[k])
                .map(|k| {
                    if k == 0 {
                        format!("count {}!={}", a[0], b[0])
                    } else {
                        format!("dw{} {:08x}!={:08x}", k - 1, a[k], b[k])
                    }
                })
                .collect();
            out.push(d(kind, format!("{kind}[{i}]: {}", words.join(" "))));
            return;
        }
    }
}

fn spec_diff(ours: &[u8], theirs_oracle: &[u8]) -> String {
    let w = |b: &[u8]| -> Vec<u32> {
        b.chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let o = Specialization::decode(ours)
        .map(|s| s.to_oracle_bytes())
        .unwrap_or_default();
    let (a, b) = (w(&o), w(theirs_oracle));
    if a.len() < 3 || b.len() < 3 {
        return "malformed".into();
    }
    if a[..3] != b[..3] {
        return format!("counts (b,i,s) ours {:?} oracle {:?}", &a[..3], &b[..3]);
    }
    let names_b = [
        "stride",
        "format",
        "swizzle",
        "zero_stride_oob",
        "scalar_empty",
        "ind_root",
        "ind_map",
        "ind_iter",
        "heap_rows",
    ];
    let names_i = [
        "numeric",
        "dim",
        "mips",
        "conv",
        "swizzle",
        "srgb",
        "ind_root",
        "ind_map",
        "ind_iter",
        "cube",
        "skip_degamma",
        "fmask",
        "heap",
        "clamp_half",
    ];
    let names_s = ["ind_root", "ind_map", "ind_iter"];
    let (nb, ni) = (a[0] as usize, a[1] as usize);
    for k in 3..a.len().min(b.len()) {
        if a[k] != b[k] {
            let r = k - 3;
            let (what, idx, field) = if r < nb * 9 {
                ("buffer", r / 9, names_b[r % 9])
            } else if r < nb * 9 + ni * 14 {
                let q = r - nb * 9;
                ("image", q / 14, names_i[q % 14])
            } else {
                let q = r - nb * 9 - ni * 14;
                ("sampler", q / 3, names_s[q % 3])
            };
            return format!("{what}[{idx}].{field}: ours {:#x} oracle {:#x}", a[k], b[k]);
        }
    }
    "length".into()
}

/// Compares; empty = exact match (modulo the heap slot device address).
pub fn compare(ours: &ResolvedStage, snap: &SnapRecord, oracle_module_id: u64) -> Vec<Diff> {
    let mut out = Vec::new();
    match ours.module_id {
        Some(id) if id != oracle_module_id => out.push(d("module_id", format!("ours {id:#x} oracle {oracle_module_id:#x}"))),
        None => out.push(d("module_not_compiled", format!("no compiled module for this program, specialization and push window (oracle {oracle_module_id:#x})"))),
        _ => {}
    }
    if ours.specialization_oracle != snap.specialization {
        out.push(d(
            "specialization",
            spec_diff(&ours.specialization, &snap.specialization),
        ));
    }
    if ours.core != snap.core {
        match (Core::decode(&ours.core), Core::decode(&snap.core)) {
            (Some(mut a), Some(mut b)) => {
                let counts = |c: &Core| {
                    (
                        c.buffers.len(),
                        c.images.len(),
                        c.samplers.len(),
                        c.flat.len(),
                    )
                };
                if counts(&a) != counts(&b) {
                    out.push(d(
                        "core_counts",
                        format!("(b,i,s,f) ours {:?} oracle {:?}", counts(&a), counts(&b)),
                    ));
                } else {
                    let masked = heap_address_words(&ours.specialization);
                    for &k in &masked {
                        if k < a.flat.len() {
                            a.flat[k] = 0;
                            b.flat[k] = 0;
                        }
                    }
                    let before = out.len();
                    desc_diff("buffer", &a.buffers, &b.buffers, &mut out);
                    desc_diff("image", &a.images, &b.images, &mut out);
                    desc_diff("sampler", &a.samplers, &b.samplers, &mut out);
                    if a.flat != b.flat {
                        let n = a.flat.iter().zip(&b.flat).filter(|(x, y)| x != y).count();
                        let k = a
                            .flat
                            .iter()
                            .zip(&b.flat)
                            .position(|(x, y)| x != y)
                            .unwrap_or(0);
                        out.push(d(
                            "flat_srt",
                            format!(
                                "{n} words differ, first [{k}] ours {:08x} oracle {:08x}",
                                a.flat[k], b.flat[k]
                            ),
                        ));
                    }
                    let _ = before;
                }
            }
            _ => out.push(d("core_malformed", String::new())),
        }
    }
    if ours.indirect_tables != snap.indirect_tables {
        out.push(d(
            "indirect_tables",
            format!(
                "ours {} bytes oracle {} bytes",
                ours.indirect_tables.len(),
                snap.indirect_tables.len()
            ),
        ));
    }
    if !snap.misc.is_empty() && ours.misc != snap.misc {
        out.push(d("misc", "branch_union / uniform fill differ".into()));
    }
    out
}
