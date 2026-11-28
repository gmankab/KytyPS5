# psvi-scan

The SCAN stage (ARCHITECTURE §4.1): one serial pass over released command ranges in publish
order. Input: `psvi_ir::IntakeEvent`s plus guest memory as of each event (`psvi_pm4::CommandMemory`).
Output: one `psvi_ir::SegmentOutput` per segment (ops in stream order, new state-group versions and
snapshots, user data, verification data). Title facts come in as `psvi_title::ScanProfile`.

## What a segment is

A submit starts a walk on its queue; a release resumes the walk parked on that REWIND. The walk
runs until the next unreleased REWIND (or the buffer end). That range is one segment. Released
bytes are final (K1 §3, K2 §7), so the scan reads everything from them at that point:

- register payloads, including user data the game writes after the AGC call (K2 §2G);
- indirect register tables (K2 §2F); decoded tables are cached by (address, register file,
  exact contents), and the XXH3-64 content hash is part of each table's identity (K3 §2, E3 §2);
- the end-of-pipe label: the `RELEASE_MEM` right before the REWIND, with only NOPs between
  (K2 §2C, K4 §2.1). A placeholder value there is counted as an error (`labels.placeholder_value`).

Ops: draws and dispatches carry a snapshot handle and their user-data words. Sync ops are label
writes, drains, waits, event writes, acquire-mem, PFP sync, write-data, DMA, flips, state resets,
and `Unsupported{packet, dwords, reason}` for the safe lane. A drain is `RELEASE_MEM v` followed
by `WAIT_REG_MEM == v` on the same address; only AGC markers and NOPs may sit in between.

## Verification outputs (ARCHITECTURE §12)

- (a) Register-file hashes after every segment (`hash_segments`, on by default) and at every
  draw / dispatch (`hash_every_op`). `Scanner::register_file(queue)` gives the full file for dumps.
- (b) Self-containment (`self_containment`, on by default): `verify.read_before_write`. These are consumed registers that an op read
  before any packet of the same segment wrote them, and that an earlier segment had written.
  "Consumed" follows `psvi_ir::Consumed`. It leaves out colour-slot registers disabled by
  CB_TARGET_MASK, and user-data words beyond the bound shader's PGM_RSRC2.USER_SGPR count (K3 §3).
- (c) `Counters`: packets per kind, ops per kind, register writes by file and direct/indirect,
  table-cache hits/misses/content changes, unsupported ops by reason, unknown opcodes,
  expected-absent kinds seen, release bookkeeping.

## Comparison format (aligned with the KytyPS5 oracle, PSVIORACLE format v1)

The oracle worker's dump already defines the format, so the scan uses that format and adds no
second one. The `verify` module reads it.

- **Register files** per queue: raw arrays, context 0x400, SH 0x300, user config 0x4000 u32,
  offsets normalised as the CP does (`& ~0x70000000`; `SET_UCONFIG_REG_INDEX`: `& 0x0fffffff`).
  The NOP offsets (cx 0xDB, sh 0x280, uc 0xA2), table pairs with raw offset 0xFFFFFFFF, offsets
  beyond the file and the AGC user-data packets at 0x342 are skipped. CLEAR_STATE, context-state
  ops and queue resets do **not** reset the files (`ScanConfig::apply_resets = false`); they are
  emitted as ops so a consumer can apply them.
- **Hashes** (`psvi_ir::RegHashes`): XXH3-64, seed 0, of the context, SH and user-config arrays as
  little-endian bytes, and of the "written" flag bytes (0/1 per register, cx then sh then uc,
  18,176 bytes). Taken at each draw / dispatch after all packets before it.
- **ops.bin**: one 1024-byte record per draw / dispatch packet, in execution order. The scan
  compares `queue` (0x10), `opcode` (0x14), `packet_addr` (0x20) and the four hashes (0x40 to 0x58)
  per queue, in order. Oracle queue n >= 1 maps to the scan queue whose first op has the same packet
  address; in the captures, oracle queue n is guest queue 0x20 + (n - 1).
- **segments.bin**: 80-byte boundary records, followed by 90,880 bytes of full arrays when
  `full == 1`. A kind-1 record (REWIND passed, addr = REWIND) matches the scan segment that parked
  on that REWIND. A kind-2 record (submission end, addr = submission start) matches the segment that
  ended the walk of that submission.

`verify::Verifier` does the comparison incrementally from the segments the scan emits, so any
event source works: `verify_capture` (a capture), `verify_events` (any events + memory), and the
backend's in-loop verification over a PSVI trace (`psvi-replay verify <trace> --oracle <dir>`).
On the first mismatching op, a second scan pass (`rerun_for_diff`) captures its register file
at that op and at the op before it on the same queue. It then lists the registers that changed in
between, restricted to the files whose hash differs, with the oracle's value where a full boundary
dump exists. A boundary mismatch with full arrays gives a direct scan-vs-oracle diff.

## Tools

```
cargo run --release -p psvi-scan --example scan_capture -- <capture dir> [--frames N] [--hash] [--no-seg-hash] [--repeat N]
cargo run --release -p psvi-scan --example verify_oracle -- <capture dir> <oracle dir>
PSVI_CAPTURE=<dir>[:<dir>..] cargo test --release -p psvi-scan --test real_captures
PSVI_ORACLE=<capture>:<oracle>[:..] cargo test --release -p psvi-scan --test real_captures
```

`scan_capture` scans with the capture's guest-memory view while recording every page it reads.
It then replays the scan from the recorded pages to time the scan alone (fastest of `--repeat`).
Replay time therefore includes a page-lookup harness that production memory access does not have.

## Measured (2026-11-28, this machine, `nice -n 19`, other workers active)

| capture | frames | ops/frame | match E3 | oracle | scan ns/op, warm (cold frame) |
|---|---|---|---|---|---|
| bench-world | 2 | 9,827 / 7,708 | ops, reg writes, segments, drains, RT changes exact | 0 diffs, 17,535 ops, 508 boundaries | 309 (314) without segment hashes, 340 (364) with |
| rf-world-1 | 3 | 7,966 / 7,876 / 7,913 | exact | 0 diffs, 23,755 ops (8 queues), 735 boundaries | 309 (346) without, 348 (442) with |
| intro-4 | 2 | 6,057 / 5,988 | exact | no dump | ~330-450 (loaded machine) |

Packet counts are 2 to 4 per frame above E3's: the scan counts 1-dword fillers as packets.
