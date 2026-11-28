/* psvi_ffi.h - C interface of the PSVI observer (crate psvi-ffi). SPDX-License-Identifier: GPL-2.0-only
 *
 * Hand-written; the layouts match crates/psvi-ffi/src/abi.rs (layout test there, static asserts here).
 * Bump PSVI_FFI_ABI_VERSION with any change.
 *
 * Threading: create and destroy once each (no other call in flight during destroy). All other functions may be
 * called from any thread at any time. The hooks (submit/release/flip/suspend_point/shader) never read guest
 * memory, never block and take no lock: they enqueue one event into a bounded queue and return (a full queue drops
 * the event, counted in events_dropped). Guest memory is read only on PSVI's own scan thread, through
 * PsviFfiHost::read, which must be fault-free (KytyPS5: LibKernel::Memory::TryReadBacking).
 */
#ifndef PSVI_FFI_H_
#define PSVI_FFI_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PSVI_FFI_ABI_VERSION 1u

#define PSVI_FFI_OK 0
#define PSVI_FFI_BAD_ARG (-1)
#define PSVI_FFI_TOO_SMALL (-2)
#define PSVI_FFI_PANIC (-3)

/* Reads len bytes at guest address addr into out; 0 = success. Must not fault, must not wait for the emulator's
 * GPU thread. Called from PSVI's scan thread only. */
typedef int32_t (*PsviFfiReadFn)(const void* ctx, uint64_t addr, uint8_t* out, size_t len);
/* One UTF-8 log line without newline (not NUL-terminated). */
typedef void (*PsviFfiLogFn)(const void* ctx, const uint8_t* msg, size_t len);

typedef struct PsviFfiHost {
	uint32_t      size;        /* sizeof(PsviFfiHost) */
	uint32_t      abi_version; /* PSVI_FFI_ABI_VERSION */
	const void*   ctx;         /* passed back to the callbacks; valid until psvi_ffi_destroy returns */
	PsviFfiReadFn read;        /* required */
	PsviFfiLogFn  log;         /* optional (NULL: stderr) */
} PsviFfiHost;

typedef struct PsviFfiCounters {
	uint64_t events_enqueued;
	uint64_t events_dropped;
	uint64_t events_processed;
	uint64_t queue_depth;
	uint64_t queue_depth_max;
	uint64_t frames;
	uint64_t releases;
	uint64_t segments;
	uint64_t draws;
	uint64_t dispatches;
	uint64_t unsupported_ops;
	uint64_t unknown_opcodes;
	uint64_t releases_unmatched;
	uint64_t segment_errors;
	uint64_t resyncs;
	uint64_t hook_samples;
	uint64_t hook_ns_total;
	uint64_t hook_ns_max;
	uint64_t scan_thread_cpu_ns;
	uint64_t scan_busy_ns;
	uint64_t lag_us_max;
} PsviFfiCounters;

typedef struct PsviFfi PsviFfi;

uint32_t psvi_ffi_abi_version(void);
/* config: JSON object, every field optional (queue_capacity, poll_us, report_seconds, json_every,
 * hook_sample_shift, hash_segments, start_enabled); NULL/0 = defaults. Returns NULL on any mismatch or error. */
PsviFfi* psvi_ffi_create(const PsviFfiHost* host, const uint8_t* config, size_t config_len);

/* Hooks. queue 0 = graphics, else compute. */
void psvi_ffi_submit(const PsviFfi* ctx, uint32_t queue, uint64_t addr, uint32_t dwords);
/* The REWIND at rewind was released; exposed_dwords (normally 6: REWIND + chaining INDIRECT_BUFFER) are final. */
void psvi_ffi_release(const PsviFfi* ctx, uint64_t rewind, uint32_t exposed_dwords);
void psvi_ffi_flip(const PsviFfi* ctx, uint64_t flip);
void psvi_ffi_suspend_point(const PsviFfi* ctx);
void psvi_ffi_shader(const PsviFfi* ctx, uint64_t addr, uint32_t shader_type, uint32_t code_bytes);

/* Off: hooks return at once. On again: scan state starts over and resynchronises at the next release. */
void    psvi_ffi_set_enabled(const PsviFfi* ctx, int32_t on);
int32_t psvi_ffi_counters(const PsviFfi* ctx, PsviFfiCounters* out);
/* Last JSON snapshot (UTF-8, no NUL); *needed = its size; PSVI_FFI_TOO_SMALL if cap is short. */
int32_t psvi_ffi_report(const PsviFfi* ctx, uint8_t* out, size_t cap, size_t* needed);
/* Finish the queue, log the final report, join the scan thread. Idempotent; hooks become no-ops. */
void psvi_ffi_shutdown(const PsviFfi* ctx);
void psvi_ffi_destroy(PsviFfi* ctx);

#ifdef __cplusplus
} /* extern "C" */
static_assert(sizeof(PsviFfiHost) == 32, "PsviFfiHost layout");
static_assert(sizeof(PsviFfiCounters) == 21 * 8, "PsviFfiCounters layout");
#else
_Static_assert(sizeof(PsviFfiHost) == 32, "PsviFfiHost layout");
_Static_assert(sizeof(PsviFfiCounters) == 21 * 8, "PsviFfiCounters layout");
#endif

#endif /* PSVI_FFI_H_ */
