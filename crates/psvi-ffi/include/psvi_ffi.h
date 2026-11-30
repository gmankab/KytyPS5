/* psvi_ffi.h - C interface of the PSVI observer (crate psvi-ffi). SPDX-License-Identifier: GPL-2.0-only
 *
 * Hand-written; the layouts match crates/psvi-ffi/src/abi.rs (layout test there, static asserts here).
 * Bump PSVI_FFI_ABI_VERSION with any change.
 *
 * Threading: create and destroy once each (no other call in flight during destroy). All other functions may be
 * called from any thread at any time. The hooks (submit/release/flip/suspend_point/shader) never read guest
 * memory, never block and take no lock: they enqueue one event into a bounded queue and return (a full queue drops
 * the event, counted in events_dropped) and wake PSVI's scan thread only when it is parked. Guest memory is read
 * only on PSVI's own scan thread, through PsviHostVTable::view (zero-copy, optional) and ::read; both must be
 * fault-free.
 *
 * Version 4: coherence. psvi_ffi_lock_ring hands PSVI the emulator's dynamic-resource lock ring (PsviLockRing, filled
 * by a title hook on game threads with one atomic add per call); psvi_ffi_mem_region describes guest ranges for the
 * coherence audit; psvi_ffi_fault is called first by the emulator's fault handler (class-E ranges). Options
 * "coherence" 0-4 (3 = production tracking, 4 = production + audit net) and "coh_e" (synthetic class-E range).
 *
 * Version 3: drive mode. psvi_ffi_create(host, drive, config, len): with "mode": "drive" in the config, PSVI is
 * the title's GPU (null rendering): the emulator's command processor does not run for the title's submissions; PSVI
 * walks the released stream on its scan thread and performs what the guest observes through PsviDriveVTable (label
 * writes, command-stream memory writes, timer queries, occlusion dumps, interrupts, flips, safe-for-rendering
 * waits). In drive mode the hooks never drop an event (a full queue makes the hook wait) and psvi_ffi_suspend_point
 * waits (bounded, config suspend_wait_ms) until PSVI completed the previous suspend point, like the emulator's own
 * command thread hand-shake. The drive callbacks are called from PSVI's scan thread only.
 *
 * Version 2: psvi_ffi_create takes the PSVI backend's host table (PsviHostVTable, crate psvi-host, module abi,
 * table version 2), the same table the replay server hands the backend: the live and the replay path read guest
 * memory through the same adapter. psvi_ffi_set_option for run-time switches; counters grew.
 */
#ifndef PSVI_FFI_H_
#define PSVI_FFI_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 5 (additive over 4): psvi_ffi_shader_record (the full registration record resolve needs), psvi_ffi_phys_census
 * (direct-memory mappings: memory identity) and drive table
 * version 2 (flip_buffer: the display buffer behind a flip). A version-1 drive table (72 bytes) is still
 * accepted; a v5 host loads a v4 library by passing the version-1 table and psvi_ffi_shader. */
#define PSVI_FFI_ABI_VERSION 5u
#define PSVI_DRIVE_TABLE_VERSION 2u
#define PSVI_HOST_TABLE_VERSION 2u

#define PSVI_FFI_OK 0
#define PSVI_FFI_BAD_ARG (-1)
#define PSVI_FFI_TOO_SMALL (-2)
#define PSVI_FFI_PANIC (-3)
#define PSVI_FFI_UNKNOWN_OPTION (-5)

/* Status codes of the memory callbacks. */
#define PSVI_MEM_OK 0
#define PSVI_MEM_UNMAPPED 1
#define PSVI_MEM_NOT_RECORDED 2
#define PSVI_MEM_NOT_CONTIGUOUS 3

/* Reads len bytes at guest address addr (as of intake event seq; a live host ignores seq) into out. Returns a
 * PSVI_MEM_* code; on failure *fault_addr (if non-NULL) gets the failing address. Must not fault, must not wait
 * for the emulator's GPU thread. Called from PSVI's scan thread only. */
typedef int32_t (*PsviHostReadFn)(const void* ctx, uint64_t seq, uint64_t addr, uint8_t* out, size_t len,
                                  uint64_t* fault_addr);
/* Points *out at len contiguous bytes of guest addr that stay readable (without faulting) until psvi_ffi_destroy
 * returns, or returns PSVI_MEM_NOT_CONTIGUOUS (PSVI then uses read). */
typedef int32_t (*PsviHostViewFn)(const void* ctx, uint64_t seq, uint64_t addr, size_t len, const uint8_t** out,
                                  uint64_t* fault_addr);
/* One UTF-8 log line without newline (not NUL-terminated). */
typedef void (*PsviHostLogFn)(const void* ctx, const uint8_t* msg, size_t len);

typedef struct PsviHostVTable {
	uint32_t       size;        /* sizeof(PsviHostVTable) */
	uint32_t       abi_version; /* PSVI_HOST_TABLE_VERSION */
	const void*    ctx;         /* passed back to the callbacks; valid until psvi_ffi_destroy returns */
	PsviHostReadFn read;        /* required */
	PsviHostViewFn view;        /* optional (NULL: every read copies) */
	PsviHostLogFn  log;         /* optional (NULL: stderr) */
} PsviHostVTable;

/* Drive mode (version 3). All called from PSVI's scan thread; must not wait for the emulator's GPU thread except
 * wait_flip_done, which may block like the emulator's command processor blocks there. */
typedef int32_t (*PsviDriveWriteLabelFn)(const void* ctx, uint64_t addr, uint64_t value, uint32_t bytes); /* 4 or 8; 0 = ok */
typedef void (*PsviDriveWakeFn)(const void* ctx, uint64_t addr);
typedef int32_t (*PsviDriveWriteFn)(const void* ctx, uint64_t addr, const uint8_t* data, size_t len); /* 0 = ok */
typedef uint64_t (*PsviDriveClockFn)(const void* ctx); /* GPU reference clock */
typedef void (*PsviDriveInterruptFn)(const void* ctx, uint32_t queue, uint32_t context_id);
typedef void (*PsviDriveFlipFn)(const void* ctx, uint32_t queue, uint32_t handle, int32_t buffer_index, uint32_t flip_mode,
                                uint64_t flip_arg);
typedef int32_t (*PsviDriveWaitFlipFn)(const void* ctx, int32_t buffer_index, uint64_t label); /* 1 = safe */

/* Version 2 (interface v5): what the video-out registration says about display buffer (handle, index). */
typedef struct PsviFlipBuffer {
	uint32_t size;              /* sizeof(PsviFlipBuffer), set by the host */
	uint32_t vk_format;         /* VkFormat of the pixels as the presenter reads them */
	uint64_t address;           /* guest address of the pixels */
	uint64_t metadata_address;  /* DCC metadata, 0 = uncompressed */
	uint32_t width;
	uint32_t height;
	uint32_t guest_format;      /* the GPU's buffer format */
	uint32_t bytes_per_element;
	uint32_t flags;             /* bit 0: DCC-compressed */
	uint32_t reserved;
} PsviFlipBuffer;
/* Fills *out for the display buffer (handle, buffer_index); returns 1 when filled, 0 when unknown. */
typedef int32_t (*PsviDriveFlipBufferFn)(const void* ctx, uint32_t handle, int32_t buffer_index, PsviFlipBuffer* out);

typedef struct PsviDriveVTable {
	uint32_t              size;    /* sizeof(PsviDriveVTable) */
	uint32_t              version; /* PSVI_DRIVE_TABLE_VERSION */
	const void*           ctx;
	PsviDriveWriteLabelFn write_label;    /* required */
	PsviDriveWakeFn       wake;           /* optional */
	PsviDriveWriteFn      write;          /* required */
	PsviDriveClockFn      gpu_clock;      /* required */
	PsviDriveInterruptFn  interrupt;      /* optional */
	PsviDriveFlipFn       flip;           /* required */
	PsviDriveWaitFlipFn   wait_flip_done; /* required */
	PsviDriveFlipBufferFn flip_buffer;    /* version 2; optional (NULL: live rendering cannot present) */
} PsviDriveVTable;
#define PSVI_DRIVE_TABLE_V1_SIZE 72u

/* Interface v5: a shader registration (sceAgcCreateShader) with everything resolve needs. Replaces
 * psvi_ffi_shader for a v5 library (call one of the two per registration). Rare (shader creation), may take a
 * short lock. */
typedef struct PsviShaderRecord {
	uint32_t size;                /* sizeof(PsviShaderRecord) */
	uint32_t shader_type;         /* ShaderBinaryType */
	uint64_t code_address;        /* guest address of the code */
	uint64_t user_data;           /* guest pointer to the ShaderUserData header, 0 = none */
	uint64_t input_semantics;     /* guest pointer to the input semantics, 0 = none */
	uint32_t num_input_semantics;
	uint32_t code_size_bytes;
	uint32_t scratch_size_dwords;
	uint32_t reserved;
} PsviShaderRecord;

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
	uint64_t wakes;             /* hooks that woke the parked scan thread (one system call each) */
	uint64_t parks;             /* times the scan thread parked on an empty queue */
	uint64_t scan_instructions; /* user-space instructions of the scan thread (0 without a PMU counter) */
} PsviFfiCounters;

typedef struct PsviFfi PsviFfi;

uint32_t psvi_ffi_abi_version(void);
/* config: JSON object, every field optional (see crate psvi-ffi, struct Config: queue_capacity, report_seconds,
 * verify, view, engine, batch_max, wake_min_pending, record_dir, record_frames, ...); NULL/0 = defaults.
 * Returns NULL on any mismatch or error. */
PsviFfi* psvi_ffi_create(const PsviHostVTable* host, const PsviDriveVTable* drive /* drive mode only, else NULL */,
                         const uint8_t* config, size_t config_len);

/* Hooks. queue 0 = graphics, else compute. */
void psvi_ffi_submit(const PsviFfi* ctx, uint32_t queue, uint64_t addr, uint32_t dwords);
/* The REWIND at rewind was released; exposed_dwords (normally 6: REWIND + chaining INDIRECT_BUFFER) are final. */
void psvi_ffi_release(const PsviFfi* ctx, uint64_t rewind, uint32_t exposed_dwords);
void psvi_ffi_flip(const PsviFfi* ctx, uint64_t flip);
void psvi_ffi_suspend_point(const PsviFfi* ctx);
void psvi_ffi_shader(const PsviFfi* ctx, uint64_t addr, uint32_t shader_type, uint32_t code_bytes);
void psvi_ffi_shader_record(const PsviFfi* ctx, const PsviShaderRecord* record); /* v5 */
/* Interface v5: census of the guest's direct-memory mappings (memory identity of aliased memory: one physical
 * page mapped at several guest addresses). Each call replaces the previous census; send it once the title mapped
 * its pools and again when mappings change. Returns PSVI_FFI_OK. */
typedef struct PsviPhysRange {
	uint64_t va;          /* guest address */
	uint64_t len;
	uint64_t phys;        /* offset in direct memory */
	uint32_t prot;
	uint32_t memory_type;
} PsviPhysRange;
int32_t psvi_ffi_phys_census(const PsviFfi* ctx, const PsviPhysRange* ranges, size_t count);

/* Drive mode (version 3): PSVI's own Vulkan device presents into the emulator's window, one diagnostic frame per
 * title flip. The emulator releases its own swapchain on that window first (one live swapchain per native window).
 * kind: 1 Xlib (display = Display*, window = Window), 2 Wayland (wl_display*, wl_surface*), 3 Win32 (HINSTANCE, HWND),
 * 4 headless (tests). flags: bit 0 validation layer, bit 1 lavapipe instead of the real GPU (which needs
 * PSVI_ALLOW_REAL_GPU=1 in the environment). Handles must stay valid until psvi_ffi_destroy. 0 = ok, -4 = setup failed
 * (logged). */
typedef struct PsviWindow {
	uint32_t size; /* sizeof(PsviWindow) */
	uint32_t kind;
	void*    display;
	uint64_t window;
	uint32_t flags;
	uint32_t reserved;
} PsviWindow;
int32_t psvi_ffi_attach_window(const PsviFfi* ctx, const PsviWindow* window);
/* Drive mode: a cumulative host counter (id 0 = guest usleep(1000) calls: the title's command-chunk pool ran dry). */
void psvi_ffi_host_counter(const PsviFfi* ctx, uint32_t id, uint64_t value);
/* Drive mode: a guest memory event. 1 = unmapped / released, 2 = data landed (an AMPR read; on Windows also a file
 * read into guest memory), 3 = AMM map / unmap of streamed pages. Windows, handled synchronously on the calling thread
 * (the CPU-write source protects pages PSVI read): 4 = a mapping or protection change of [addr, addr + len) begins,
 * 5 = it ended (same range), 6 = the emulator sends 4 / 5 around every such change (once, before the guest runs;
 * nothing is protected before it). */
void psvi_ffi_mem_event(const PsviFfi* ctx, uint32_t kind, uint64_t addr, uint64_t len);

/* Version 4. The dynamic-resource lock ring: written by a hook in the title's lock function on game threads
 * (idx = atomic fetch_add(&write, 1); entry idx % capacity filled; tag = idx + 1 stored last); drained by PSVI's
 * coherence thread once per frame. Entries a writer lapped are counted as lost. */
typedef struct PsviLockEntry {
	uint64_t address;   /* the locked (sub)resource address */
	uint64_t size_type; /* low 32 bits: size in bytes; high 32 bits: the resource object's type bits (0x980 texture, 0x1600 buffer) */
	uint64_t base;      /* the resource's base address */
	uint64_t caller;    /* return address of the lock call */
	uint64_t tag;       /* write index + 1, stored last */
	uint64_t reserved[3];
} PsviLockEntry;
typedef struct PsviLockRing {
	uint64_t      write; /* next write index (atomic) */
	uint64_t      reserved[7];
	PsviLockEntry entries[]; /* capacity entries */
} PsviLockRing;
/* ring valid for the process lifetime; capacity a power of two >= 16. 0 = ok. */
int32_t psvi_ffi_lock_ring(const PsviFfi* ctx, const void* ring, uint32_t capacity);
/* A guest virtual range: prot = the guest protection bits (0x10/0x20 GPU read/write), type_kind = memory type | kind
 * bits << 16 (1 flexible, 2 direct, 4 stack, 8 pooled, 16 committed, 32 GPU PRT, 64 AMM), name = the range's name. */
void psvi_ffi_mem_region(const PsviFfi* ctx, uint64_t addr, uint64_t len, uint32_t prot, uint32_t type_kind,
                         const uint8_t* name, size_t name_len);
/* Called first by the emulator's fault handler, in signal context: 1 = PSVI resolved the fault (retry the access),
 * 0 = not PSVI's address. Async-signal-safe. */
int32_t psvi_ffi_fault(const PsviFfi* ctx, uint64_t addr, int32_t write);

/* Version 4, drive mode: 1 when PSVI hit a fatal error (scan-thread panic, scan error, lost release; the message is copied
 * to out, *needed = its length), else 0. Poll it (one atomic load) and stop the run with the message instead of hanging.
 * psvi_ffi_mem_event events are ordered with the other hooks (same sequence) from version 4 on. */
int32_t psvi_ffi_fatal(const PsviFfi* ctx, uint8_t* out, size_t cap, size_t* needed);

/* Off: hooks return at once. On again: scan state starts over and resynchronises at the next release. */
void    psvi_ffi_set_enabled(const PsviFfi* ctx, int32_t on);
/* Run-time switch, applied by the scan thread between events: "view" 0/1, "engine" 0/1 (1 = legacy), "verify" 0/1,
 * "record" >0 (record the configured frames from the next frame), "wake_min" n, "batch" n, "reset". */
int32_t psvi_ffi_set_option(const PsviFfi* ctx, const uint8_t* name, size_t len, int64_t value);
int32_t psvi_ffi_counters(const PsviFfi* ctx, PsviFfiCounters* out);
/* Last JSON snapshot (UTF-8, no NUL); *needed = its size; PSVI_FFI_TOO_SMALL if cap is short. */
int32_t psvi_ffi_report(const PsviFfi* ctx, uint8_t* out, size_t cap, size_t* needed);
/* Finish the queue, log the final report, join the scan thread. Idempotent; hooks become no-ops. */
void psvi_ffi_shutdown(const PsviFfi* ctx);
void psvi_ffi_destroy(PsviFfi* ctx);

#ifdef __cplusplus
} /* extern "C" */
static_assert(sizeof(PsviHostVTable) == 40, "PsviHostVTable layout");
static_assert(sizeof(PsviFfiCounters) == 24 * 8, "PsviFfiCounters layout");
static_assert(sizeof(PsviDriveVTable) == 80, "PsviDriveVTable layout");
static_assert(sizeof(PsviFlipBuffer) == 48, "PsviFlipBuffer layout");
static_assert(sizeof(PsviShaderRecord) == 48, "PsviShaderRecord layout");
static_assert(sizeof(PsviPhysRange) == 32, "PsviPhysRange layout");
static_assert(sizeof(PsviWindow) == 32, "PsviWindow layout");
static_assert(sizeof(PsviLockEntry) == 64, "PsviLockEntry layout");
#else
_Static_assert(sizeof(PsviHostVTable) == 40, "PsviHostVTable layout");
_Static_assert(sizeof(PsviFfiCounters) == 24 * 8, "PsviFfiCounters layout");
_Static_assert(sizeof(PsviDriveVTable) == 80, "PsviDriveVTable layout");
_Static_assert(sizeof(PsviFlipBuffer) == 48, "PsviFlipBuffer layout");
_Static_assert(sizeof(PsviShaderRecord) == 48, "PsviShaderRecord layout");
_Static_assert(sizeof(PsviPhysRange) == 32, "PsviPhysRange layout");
_Static_assert(sizeof(PsviWindow) == 32, "PsviWindow layout");
_Static_assert(sizeof(PsviLockEntry) == 64, "PsviLockEntry layout");
#endif

#endif /* PSVI_FFI_H_ */
