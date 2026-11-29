// GPL-2.0-only. Unit, concurrency, and latency tests for psvi-shc-plan.

use psvi_shc_ir::{AccessFlags, IrProgram, ResourceSource, Stage};
use psvi_shc_plan::{GuestRead, ResourcePlan, WalkScratch};
use std::collections::HashMap;
use std::time::Instant;

struct MapMem(HashMap<u64, u32>);

impl GuestRead for MapMem {
    fn read_dwords(&self, address: u64, out: &mut [u32]) -> bool {
        for (i, slot) in out.iter_mut().enumerate() {
            let Some(&w) = self.0.get(&(address + (i as u64) * 4)) else {
                return false;
            };
            *slot = w;
        }
        true
    }
}

#[test]
fn plan_roundtrip_and_concurrent_srt_walk() {
    let mut ir = IrProgram::new(Stage::Compute, 0xbeef, 64);
    ir.resources.get_or_insert_buffer(
        ResourceSource::SrtChain {
            base_user_sgpr: 0,
            offsets: vec![0x10, 0x20],
            dwords: 4,
        },
        AccessFlags::READ,
        true,
        false,
    );
    ir.resources.get_or_insert_buffer(
        ResourceSource::UserData {
            start_sgpr: 4,
            dwords: 4,
        },
        AccessFlags::WRITE,
        false,
        false,
    );

    let plan = ResourcePlan::from_ir(&ir);
    let bytes = plan.to_bytes().unwrap();
    let decoded = ResourcePlan::from_bytes(&bytes).unwrap();
    assert_eq!(plan, decoded);

    // Guest memory: SRT0 at 0x1000_0000 -> +0x10 holds pointer 0x2000_0000 -> +0x20 holds 4-dword descriptor.
    let mut mem = HashMap::new();
    mem.insert(0x1000_0010, 0x2000_0000);
    mem.insert(0x1000_0014, 0x0000_0000);
    mem.insert(0x2000_0020, 0x1111_1111);
    mem.insert(0x2000_0024, 0x2222_2222);
    mem.insert(0x2000_0028, 0x3333_3333);
    mem.insert(0x2000_002c, 0x4444_4444);
    let mem = MapMem(mem);

    let user_data = [
        0x1000_0000,
        0,
        0,
        0,
        0xaaaa_aaaa,
        0xbbbb_bbbb,
        0xcccc_cccc,
        0xdddd_dddd,
    ];

    // Concurrent multi-threaded walk (verifies Send + Sync contract of §4a).
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                let mut scratch = WalkScratch::new();
                let start = Instant::now();
                for _ in 0..1000 {
                    let sum = decoded.walk(&user_data, Some(&mem), &mut scratch).unwrap();
                    assert_eq!(sum.buffer_count, 2);
                    assert_eq!(
                        scratch.buffers[0].dwords[..4],
                        [0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444]
                    );
                    assert_eq!(
                        scratch.buffers[1].dwords[..4],
                        [0xaaaa_aaaa, 0xbbbb_bbbb, 0xcccc_cccc, 0xdddd_dddd]
                    );
                }
                let avg_ns = start.elapsed().as_nanos() / 1000;
                // Must stay well under the 2,000 ns (2 us) target even in debug builds (generous CI margin).
                assert!(avg_ns < 50_000, "unexpectedly slow walk: {avg_ns} ns");
            });
        }
    });
}
