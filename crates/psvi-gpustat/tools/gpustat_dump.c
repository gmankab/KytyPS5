/*
 * gpustat_dump: read-only extraction of translated modules and guest code from the translator's
 * shader store (.shaders) and recipes (.recipes) through the translator's C library.
 *
 * SPDX-License-Identifier: GPL-2.0-only
 *
 * Build (by hand, see ../README.md):
 *   cc -O2 -std=c11 -I <translator src>/src/graphics/shader_capi gpustat_dump.c \
 *      <build>/libkyty_shader_bundle.a -lstdc++ -lm -ldl -lpthread -o gpustat_dump
 *
 * Usage:
 *   gpustat_dump index   STORE RECIPES OUT_DIR
 *       OUT_DIR/modules.tsv  one line per module record (no SPIR-V)
 *       OUT_DIR/recipes.tsv  one line per recipe (module id -> code size)
 *       OUT_DIR/code/<stage>_<hash>.bin  guest code dwords (one file per distinct program)
 *   gpustat_dump stream  STORE            binary stream of all modules on stdout:
 *       per module: u64 module_id, u64 hash, u32 stage, u32 words, words*u32
 *   gpustat_dump dump    STORE OUT_DIR HASH...   SPIR-V + descriptor counts of every module
 *       whose program hash matches: OUT_DIR/spv/<hash>_<module_id>.spv and .desc
 * Nothing is written to the store or recipes.
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "kyty_shader.h"

static int fail(const char* what, kyty_shader_status st, const kyty_shader_error* e) {
	fprintf(stderr, "gpustat_dump: %s failed: status %d %s\n", what, (int)st, e ? e->message : "");
	return 1;
}

static kyty_shader_store* open_store(const char* path) {
	kyty_shader_error   err = {0};
	kyty_shader_store*  s   = NULL;
	kyty_shader_status  st  = kyty_shader_store_open(path, &s, &err);
	if (st != KYTY_SHADER_OK) {
		fail("store_open", st, &err);
		return NULL;
	}
	return s;
}

static int write_file(const char* path, const void* data, size_t size) {
	FILE* f = fopen(path, "wb");
	if (!f) return 1;
	size_t n = fwrite(data, 1, size, f);
	fclose(f);
	return n == size ? 0 : 1;
}

static void init_lib(void) {
	kyty_shader_init_options o;
	memset(&o, 0, sizeof o);
	o.struct_size = sizeof o;
	o.quiet_log   = 1;
	kyty_shader_init(&o);
}

static int cmd_index(const char* store_path, const char* recipes_path, const char* out) {
	char path[4096];
	kyty_shader_store* s = open_store(store_path);
	if (!s) return 1;
	kyty_shader_store_info info;
	memset(&info, 0, sizeof info);
	info.struct_size = sizeof info;
	kyty_shader_store_get_info(s, &info);
	fprintf(stderr,
	        "profile: maintenance8=%u float_min_max=%u robust_buffer_access=%u relaxed_float=%u ray_query=%u "
	        "lds_lane_sync=%u derivative_quads=%u linear=%u\n",
	        info.profile.maintenance8, info.profile.float_min_max, info.profile.robust_buffer_access,
	        info.profile.relaxed_float, info.profile.ray_query, info.profile.lds_lane_sync,
	        info.profile.compute_derivative_quads, info.profile.compute_derivative_linear);
	mkdir(out, 0755);
	snprintf(path, sizeof path, "%s/modules.tsv", out);
	FILE* f = fopen(path, "w");
	if (!f) return 1;
	fprintf(f, "index\tmodule_id\tstage\thash\tuser_data_count\tspirv_words\twave\tbuffers\timages\tsamplers"
	           "\tinfo_flags\taddress_writes\tplan_size\n");
	for (uint32_t i = 0; i < info.record_count; i++) {
		kyty_shader_store_record r;
		if (kyty_shader_store_get_record(s, i, &r) != KYTY_SHADER_OK) continue;
		if (r.type != KYTY_SHADER_RECORD_MODULE) continue;
		kyty_shader_module* m   = NULL;
		kyty_shader_error   err = {0};
		uint32_t wave = 0, nb = 0, ni = 0, ns = 0, aw = 0;
		uint64_t flags = 0;
		if (kyty_shader_store_load_module(s, i, &m, &err) == KYTY_SHADER_OK) {
			kyty_shader_module_info mi;
			memset(&mi, 0, sizeof mi);
			mi.struct_size = sizeof mi;
			if (kyty_shader_module_get_info(m, &mi) == KYTY_SHADER_OK) {
				wave = mi.wave_size; nb = mi.buffer_count; ni = mi.image_count; ns = mi.sampler_count;
				flags = mi.info_flags; aw = mi.has_address_writes;
			}
			kyty_shader_module_release(m);
		}
		fprintf(f, "%u\t%016" PRIx64 "\t%u\t%016" PRIx64 "\t%u\t%u\t%u\t%u\t%u\t%u\t%" PRIx64 "\t%u\t%u\n", i,
		        r.module_id, r.key.stage, r.key.hash, r.key.user_data_count, r.spirv_words, wave, nb, ni, ns,
		        flags, aw, r.plan_size);
	}
	fclose(f);
	kyty_shader_store_close(s);

	kyty_shader_recipes* rc  = NULL;
	kyty_shader_error    err = {0};
	kyty_shader_status   st  = kyty_shader_recipes_open(recipes_path, &rc, &err);
	if (st != KYTY_SHADER_OK) return fail("recipes_open", st, &err);
	kyty_shader_recipes_info ri;
	memset(&ri, 0, sizeof ri);
	ri.struct_size = sizeof ri;
	kyty_shader_recipes_get_info(rc, &ri);
	snprintf(path, sizeof path, "%s/code", out);
	mkdir(path, 0755);
	snprintf(path, sizeof path, "%s/recipes.tsv", out);
	f = fopen(path, "w");
	if (!f) return 1;
	fprintf(f, "index\tmodule_id\tstage\thash\tcode_dwords\tback_code_dwords\twave\n");
	for (uint32_t i = 0; i < ri.variant_count; i++) {
		kyty_shader_recipe r;
		if (kyty_shader_recipes_get(rc, i, &r) != KYTY_SHADER_OK) continue;
		fprintf(f, "%u\t%016" PRIx64 "\t%u\t%016" PRIx64 "\t%u\t%u\t%u\n", i, r.module_id, r.key.stage, r.key.hash,
		        r.code ? r.code_dwords : 0, r.back_code_dwords, r.wave_size);
		if (r.code && r.code_dwords) {
			snprintf(path, sizeof path, "%s/code/%u_%016" PRIx64 ".bin", out, r.key.stage, r.key.hash);
			struct stat sb;
			if (stat(path, &sb) != 0) write_file(path, r.code, (size_t)r.code_dwords * 4);
		}
	}
	fclose(f);
	kyty_shader_recipes_close(rc);
	fprintf(stderr, "index: %u records, %u modules, %u recipes\n", info.record_count, info.module_count,
	        ri.variant_count);
	return 0;
}

static int cmd_stream(const char* store_path) {
	kyty_shader_store* s = open_store(store_path);
	if (!s) return 1;
	kyty_shader_store_info info;
	memset(&info, 0, sizeof info);
	info.struct_size = sizeof info;
	kyty_shader_store_get_info(s, &info);
	for (uint32_t i = 0; i < info.record_count; i++) {
		kyty_shader_store_record r;
		if (kyty_shader_store_get_record(s, i, &r) != KYTY_SHADER_OK) continue;
		if (r.type != KYTY_SHADER_RECORD_MODULE) continue;
		kyty_shader_module* m   = NULL;
		kyty_shader_error   err = {0};
		if (kyty_shader_store_load_module(s, i, &m, &err) != KYTY_SHADER_OK) continue;
		size_t          words = 0;
		const uint32_t* spv   = kyty_shader_module_spirv(m, &words);
		uint32_t        hdr32[2] = {r.key.stage, (uint32_t)words};
		fwrite(&r.module_id, 8, 1, stdout);
		fwrite(&r.key.hash, 8, 1, stdout);
		fwrite(hdr32, 4, 2, stdout);
		fwrite(spv, 4, words, stdout);
		kyty_shader_module_release(m);
	}
	fflush(stdout);
	kyty_shader_store_close(s);
	return 0;
}

static int cmd_dump(const char* store_path, const char* out, int nh, char** hashes) {
	char path[4096];
	kyty_shader_store* s = open_store(store_path);
	if (!s) return 1;
	uint64_t* want = calloc((size_t)nh, sizeof *want);
	for (int i = 0; i < nh; i++) want[i] = strtoull(hashes[i], NULL, 16);
	kyty_shader_store_info info;
	memset(&info, 0, sizeof info);
	info.struct_size = sizeof info;
	kyty_shader_store_get_info(s, &info);
	mkdir(out, 0755);
	snprintf(path, sizeof path, "%s/spv", out);
	mkdir(path, 0755);
	unsigned written = 0;
	for (uint32_t i = 0; i < info.record_count; i++) {
		kyty_shader_store_record r;
		if (kyty_shader_store_get_record(s, i, &r) != KYTY_SHADER_OK) continue;
		if (r.type != KYTY_SHADER_RECORD_MODULE) continue;
		int hit = 0;
		for (int k = 0; k < nh; k++) hit |= (want[k] == r.key.hash);
		if (!hit) continue;
		kyty_shader_module* m   = NULL;
		kyty_shader_error   err = {0};
		if (kyty_shader_store_load_module(s, i, &m, &err) != KYTY_SHADER_OK) continue;
		size_t          words = 0;
		const uint32_t* spv   = kyty_shader_module_spirv(m, &words);
		snprintf(path, sizeof path, "%s/spv/%016" PRIx64 "_%016" PRIx64 ".spv", out, r.key.hash, r.module_id);
		write_file(path, spv, words * 4);
		kyty_shader_module_info mi;
		memset(&mi, 0, sizeof mi);
		mi.struct_size = sizeof mi;
		if (kyty_shader_module_get_info(m, &mi) == KYTY_SHADER_OK) {
			snprintf(path, sizeof path, "%s/spv/%016" PRIx64 "_%016" PRIx64 ".desc", out, r.key.hash, r.module_id);
			FILE* f = fopen(path, "w");
			if (f) {
				fprintf(f, "stage %u\nwave %u\nflags %" PRIx64 "\npush_start %u\nmask %" PRIx64 "\ncounts", mi.stage,
				        mi.wave_size, mi.info_flags, mi.push_data_start_dword, mi.descriptor_mask);
				for (int k = 0; k < KYTY_SHADER_BINDING_KIND_COUNT; k++) fprintf(f, " %u", mi.descriptor_counts[k]);
				fprintf(f, "\n");
				fclose(f);
			}
		}
		kyty_shader_module_release(m);
		written++;
	}
	fprintf(stderr, "dump: %u modules written\n", written);
	free(want);
	kyty_shader_store_close(s);
	return 0;
}

int main(int argc, char** argv) {
	if (argc >= 5 && strcmp(argv[1], "index") == 0) { init_lib(); return cmd_index(argv[2], argv[3], argv[4]); }
	if (argc >= 3 && strcmp(argv[1], "stream") == 0) { init_lib(); return cmd_stream(argv[2]); }
	if (argc >= 5 && strcmp(argv[1], "dump") == 0) { init_lib(); return cmd_dump(argv[2], argv[3], argc - 4, argv + 4); }
	fprintf(stderr, "usage: gpustat_dump index STORE RECIPES OUT | stream STORE | dump STORE OUT HASH...\n");
	return 2;
}
