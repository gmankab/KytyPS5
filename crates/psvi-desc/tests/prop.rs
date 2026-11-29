//! Property tests: every bit pattern decodes, derivations never panic, invariants hold.

use psvi_desc::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn w(&mut self) -> u32 {
        self.next() as u32
    }
}

#[test]
fn texture_random_words() {
    let mut r = Rng(1);
    let mut ok = 0;
    for i in 0..200_000 {
        let mut w = [0u32; 8];
        for x in &mut w {
            *x = r.w();
        }
        if i % 2 == 0 {
            // Bias towards plausible descriptors: known type, mode and format.
            w[3] = (w[3] & 0x0F0F_FFFF)
                | ([9u32, 10, 11, 13, 14][i % 5] << 28)
                | ([0u32, 5, 9, 0x1b, 0x18][(i / 5) % 5] << 20);
            w[1] = (w[1] & !(0x1FF << 20)) | ((1 + (r.w() % 182)) << 20);
            w[5] &= 0xFF;
        }
        let d = TextureDescriptor::decode(&w, if i % 7 == 0 { 4 } else { 8 });
        assert!(d.width >= 1 && d.width <= 1 << 14 && d.height >= 1 && d.height <= 1 << 14);
        assert_eq!(d.base & 0xFF, 0);
        if let Ok(b) = d.binding(TextureUsage {
            storage: i % 3 == 0,
            dynamic_mip: i % 5 == 0,
            skip_degamma: i % 11 == 0,
        }) {
            ok += 1;
            let im = b.image;
            let v = b.view;
            assert!(im.levels >= 1 && im.layers >= 1 && im.depth >= 1 && im.samples >= 1);
            assert!(im.levels <= 15);
            assert!(v.base_level + v.level_count <= im.levels, "{d:?} {b:?}");
            assert!(v.level_count >= 1);
            assert!(v.base_layer + v.layer_count <= im.layers);
            assert!((1u32 << (im.levels - 1)) <= im.width.max(im.height).max(im.depth));
        }
    }
    assert!(ok > 1000, "only {ok} bindings succeeded");
}

#[test]
fn buffer_random_words() {
    let mut r = Rng(2);
    for _ in 0..200_000 {
        let w = [r.w(), r.w(), r.w(), r.w()];
        let d = BufferDescriptor::decode(&w);
        assert!(d.base < 1 << 48);
        if let Some((b, s)) = d.range() {
            assert!(s > 0 && b + s <= 1 << 48);
        }
        assert_eq!(
            d.size(),
            if d.stride == 0 {
                u64::from(d.num_records)
            } else {
                u64::from(d.stride) * u64::from(d.num_records)
            }
        );
    }
}

#[test]
fn sampler_random_words() {
    let mut r = Rng(3);
    for _ in 0..200_000 {
        let w = [r.w(), r.w(), r.w(), r.w()];
        let d = SamplerDescriptor::decode(&w);
        let u = SamplerUsage {
            depth_compare: r.w() & 1 == 1,
            force_point: r.w() & 1 == 1,
            integer_border: r.w() & 1 == 1,
        };
        let p = d.params(u, 15.99);
        assert!(p.min_lod.is_finite() && p.max_lod.is_finite() && p.mip_lod_bias.abs() <= 15.99);
        assert!(p.min_lod >= 0.0 && p.max_lod < 16.0);
        if let Some(a) = p.anisotropy {
            assert!((1.0..=16.0).contains(&a));
        }
        let _ = p.to_vk();
        assert_eq!(p.key(), d.params(u, 15.99).key());
    }
}

#[test]
fn targets_random_registers() {
    let mut r = Rng(4);
    for _ in 0..2000 {
        let cx: Vec<u32> = (0..1024).map(|_| r.w()).collect();
        for s in 0..8 {
            let c = ColorTarget::decode(&cx, s).unwrap();
            let _ = c.format(r.w() & 1 == 1);
            assert!(c.width >= 1 && c.height >= 1);
            let _ = c.key();
        }
        let d = DepthTarget::decode(&cx);
        let _ = (
            d.host_format(ash::vk::Format::D16_UNORM_S8_UINT),
            d.key(),
        );
        // Short register files are fine too.
        let _ = ColorTarget::decode(&cx[..r.w() as usize % 1024], 3);
        let _ = DepthTarget::decode(&cx[..r.w() as usize % 64]);
    }
}

#[test]
fn oracle_parsers_reject_garbage() {
    let mut r = Rng(5);
    for n in 0..2000 {
        let b: Vec<u8> = (0..(n % 300)).map(|_| r.w() as u8).collect();
        let _ = psvi_desc::oracle::for_each_snapshot(&b, |_| {});
        let _ = psvi_desc::oracle::parse_ops(&b);
        // A valid magic with a garbage tail.
        let mut m = vec![0x4F, 0x53, 0x4E, 0x50];
        m.extend_from_slice(&b);
        let _ = psvi_desc::oracle::for_each_snapshot(&m, |_| {});
    }
}

#[test]
fn every_format_has_a_mapping_decision() {
    for v in 0..=511u16 {
        let f = BufferFormat(v);
        let h = vkmap::texture_host_format(f);
        if f.info().is_some_and(|i| i.texture) && !f.is_fmask() {
            assert_ne!(h.format, ash::vk::Format::UNDEFINED, "{}", f.name());
        }
    }
}
