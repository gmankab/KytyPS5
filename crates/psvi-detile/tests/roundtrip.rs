//! Round trips on random data for every mode, element size and dimension class.

use psvi_detile::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn fill(&mut self, b: &mut [u8]) {
        for c in b.chunks_mut(8) {
            let v = self.next().to_le_bytes();
            c.copy_from_slice(&v[..c.len()]);
        }
    }
}

/// (name, volume, width, height, depth, levels, layers)
const CLASSES: &[(&str, bool, u32, u32, u32, u32, u32)] = &[
    ("2d-1x1", false, 1, 1, 1, 1, 1),
    ("2d-odd", false, 37, 19, 1, 1, 1),
    ("2d-mips", false, 300, 170, 1, 9, 1),
    ("2d-pow2-mips", false, 256, 256, 1, 9, 1),
    ("2d-wide", false, 1030, 3, 1, 3, 1),
    ("2d-array", false, 64, 48, 1, 4, 5),
    ("cube", false, 32, 32, 1, 6, 6),
    ("3d", true, 40, 24, 9, 4, 1),
    ("3d-cube-ish", true, 16, 16, 16, 5, 1),
];

fn modes() -> impl Iterator<Item = Mode> {
    Mode::ALL.into_iter()
}

#[test]
fn round_trip_all() {
    let mut rng = Rng(7);
    let cpu1 = CpuDetiler { threads: 1 };
    let cpu8 = CpuDetiler { threads: 8 };
    let mut tested = 0;
    for mode in modes() {
        for bpe in [1u32, 2, 4, 8, 16] {
            for texel in [1u32, 4] {
                if texel == 4 && !(bpe == 8 || bpe == 16) {
                    continue;
                }
                for &(name, volume, w, h, d, levels, layers) in CLASSES {
                    let desc = SurfaceDesc {
                        element_bytes: bpe,
                        texel_dim: texel,
                        mode,
                        volume,
                        width: w,
                        height: h,
                        depth: d,
                        levels,
                        layers,
                        samples: 1,
                    };
                    let Ok(layout) = surface_layout(&desc) else {
                        continue;
                    };
                    let lin = layout.linear();
                    // linear -> tiled -> linear
                    let mut a = vec![0u8; lin.size as usize];
                    rng.fill(&mut a);
                    let mut t = vec![0u8; layout.total_size as usize];
                    cpu1.tile(&layout, &a, &mut t).unwrap();
                    let mut b = vec![0u8; lin.size as usize];
                    cpu1.detile(&layout, &t, &mut b).unwrap();
                    assert!(
                        a == b,
                        "{mode:?} bpe {bpe} texel {texel} {name}: linear round trip"
                    );
                    // random tiled -> linear (1 and 8 threads agree) -> tiled at element addresses
                    let mut t2 = vec![0u8; layout.total_size as usize];
                    rng.fill(&mut t2);
                    let mut l1 = vec![0u8; lin.size as usize];
                    let mut l8 = vec![0u8; lin.size as usize];
                    cpu1.detile(&layout, &t2, &mut l1).unwrap();
                    cpu8.detile(&layout, &t2, &mut l8).unwrap();
                    assert!(l1 == l8, "{mode:?} {name}: thread count changes output");
                    let mut t3 = t2.clone();
                    cpu1.tile(&layout, &l1, &mut t3).unwrap();
                    assert!(t2 == t3, "{mode:?} {name}: tiled round trip");
                    // every element address is in range, aligned and distinct
                    let mut seen = std::collections::HashSet::new();
                    for l in 0..levels {
                        let (ew, eh, es) = desc.mip_elements(l);
                        for s in 0..es {
                            for y in 0..eh {
                                for x in 0..ew {
                                    let o = layout.element_offset(l, x, y, s).unwrap();
                                    assert!(o + u64::from(bpe) <= layout.total_size);
                                    assert_eq!(o % u64::from(bpe.min(4)), 0);
                                    assert!(
                                        seen.insert(o),
                                        "{mode:?} bpe {bpe} {name}: alias at l{l} ({x},{y},{s})"
                                    );
                                }
                            }
                        }
                    }
                    tested += 1;
                }
            }
        }
    }
    assert!(tested > 200, "only {tested} combinations");
    eprintln!("round-trip combinations: {tested}");
}

#[test]
fn short_buffers_are_errors() {
    let layout = surface_layout(&SurfaceDesc::new_2d(
        4,
        1,
        Mode::Standard64KB,
        100,
        100,
        3,
        1,
    ))
    .unwrap();
    let mut out = vec![0u8; layout.linear().size as usize];
    let r = CpuDetiler::default().detile(&layout, &[0u8; 100], &mut out);
    assert!(matches!(r, Err(Error::ShortBuffer { .. })));
}

#[test]
fn random_descriptions_never_panic() {
    let mut rng = Rng(9);
    for _ in 0..20_000 {
        let r = rng.next();
        let d = SurfaceDesc {
            element_bytes: 1 << (r % 6),
            texel_dim: if r & 64 != 0 { 4 } else { 1 },
            mode: Mode::ALL[(r >> 8) as usize % 7],
            volume: r & (1 << 12) != 0,
            width: (r >> 13) as u32 % 20000,
            height: (r >> 28) as u32 % 20000,
            depth: (r >> 43) as u32 % 9000,
            levels: (r >> 56) as u32 % 18,
            layers: (rng.next() % 9000) as u32,
            samples: 1 << (rng.next() % 5),
        };
        if let Ok(l) = surface_layout(&d) {
            assert!(l.total_size > 0);
            let _ = l.element_offset(0, 0, 0, 0);
            let _ = l.linear();
        }
    }
}
