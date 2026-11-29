// GPL-2.0-only. Mesh/primitive-stage semantic cases (psvi_shc_sem::mesh): every case must pass.
// CPU only, seconds.

use psvi_shc_ir::mesh::slot;
use psvi_shc_sem::mesh::{self, Draw, Slots, corpus_info, entry, epilogue};

#[test]
fn mesh_stage_semantics() {
    let all = mesh::cases();
    assert!(all.len() >= 10, "mesh case table shrank: {}", all.len());
    let mut failures = Vec::new();
    for c in &all {
        if let Err(m) = mesh::run(c) {
            failures.push(format!("{} ({}):\n  {}", c.name, c.cite, m.iter().take(4).cloned().collect::<Vec<_>>().join("\n  ")));
        }
    }
    assert!(failures.is_empty(), "mesh cases failing:\n{}", failures.join("\n"));
}

/// The models against values worked out by hand from the reference's definitions.
#[test]
fn mesh_model_spot_checks() {
    let m = corpus_info();
    let d = Draw { push: vec![3, 1000, 0, 0, 0], ..Draw::default() };
    // fast launch, group 7, wave 1: one vertex and one primitive per group, counted in wave 0
    let e = entry(&m, &d, 18, [7, 2], 64);
    assert_eq!(e.s2, (1 << 12) | (1 << 22));
    assert_eq!(e.s3, (1 << 24) | (2 << 28));
    assert_eq!(e.v[&5], 1007);
    assert_eq!(e.v[&6], 2);
    let e0 = entry(&m, &d, 18, [7, 2], 3);
    assert_eq!(e0.s3, (2 << 28) | (1 << 8) | 1);
    // general path, triangle list, 2 primitives per group: group 2 starts at vertex 12 of 16
    let g = mesh::general_info(4, 2);
    let d = Draw { push: vec![16, 0, 0, 0, 0], ..Draw::default() };
    let e = entry(&g, &d, 16, [2, 0], 1);
    assert_eq!(e.s2 >> 12 & 0x3ff, 4); // vertices = min(16 - 12, 6)
    assert_eq!(e.s2 >> 22, 1); // primitives = (4 - 3) / 3 + 1
    assert_eq!(e.v[&0], (3 << 2) | (4 << 18)); // ES offsets of local 1: 3 and 4
    assert_eq!(e.v[&1], 5 << 2);
    assert_eq!(e.v[&5], 13); // not indexed: input vertex 12 + 1
    // epilogue: allocation 5 vertices / 2 primitives, indices 9 bits at a 10-bit stride, bit 31 culls
    let mut inv = vec![Slots::new(); 8];
    inv[0].insert(slot::ALLOC, [5 | (2 << 12), 0, 0, 0]);
    inv[0].insert(slot::PRIMITIVE, [1 | (2 << 10) | (3 << 20) | (1 << 9), 0, 0, 0]);
    inv[1].insert(slot::PRIMITIVE, [0x8000_0000 | 4 | (5 << 10) | (6 << 20), 0, 0, 0]);
    let o = epilogue(&m, &inv);
    assert_eq!(o.vertices.len(), 5);
    assert_eq!(o.primitives, vec![([1, 2, 3], false), ([4, 5, 6], true)]);
}
