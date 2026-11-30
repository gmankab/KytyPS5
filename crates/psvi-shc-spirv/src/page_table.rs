// GPL-2.0-only. Inline + wave-hoisted Layout v0 BDA page-table lookup (`psvi-shc-spirv`).
//
// Reference (KytyPS5 C++ translator, GPL-2.0):
// - Page-table and bitmap geometry: `src/graphics/shader_capi/bufferCacheLayout.h:20-36`,
//   `src/graphics/host_gpu/renderer/cache/bufferCache.h:42-60`,
//   `src/graphics/shader/recompiler/ir/ShaderIR.h:47,397`.
// - Descriptor bindings: `spirvEmitterModule.cpp:285-289, 396-404`
//   (kind 53 = bda_pagetable u64[] NonWritable/Restrict, kind 54 = fault_buffer u32[]).
// - Lookup, fault, write-bitmap, and load/store semantics:
//   `spirvEmitterMemory.cpp:208-219` (RecordBdaFault),
//   `spirvEmitterMemory.cpp:241-276` (LoadBdaDword),
//   `spirvEmitterMemory.cpp:1251-1305` (RecordBdaWrite / StoreBdaDword),
//   `spirvEmitterMemory.cpp:1877-1939` (DefineGetBdaPointer).
//
// Unlike the C++ reference's `get_bda_pointer` helper (`OpFunctionCall`), every lookup is
// emitted inline, wave-uniform addresses perform a single page-table load per subgroup
// (`OpGroupNonUniformElect` + `OpGroupNonUniformBroadcastFirst`), and loop-invariant
// wave-uniform lookups are hoisted into their dominating pre-loop block while keeping fault
// recording at the access site so unexecuted loops never record spurious faults.

use crate::builder::{SpirvBuilder, cap, deco, op, storage};
use crate::{KIND_BDA_PAGETABLE, KIND_FAULT_BUFFER, native_binding};
use psvi_shc_ir::{IrOp, IrProgram, IrTerminator, Stage, Uniformity, ValueId};
use std::collections::{HashMap, HashSet, VecDeque};

// Reference BufferCacheLayout constants (bufferCacheLayout.h:20-36).
pub const LOWER_ADDRESS_SIZE: u64 = 1u64 << 40;
pub const EXTENDED_MEMORY_BASE: u64 = 0x0800_0000_0000;
pub const EXTENDED_MEMORY_SIZE: u64 = 512u64 << 30;
pub const EXTENDED_FOLD: u64 = EXTENDED_MEMORY_BASE - LOWER_ADDRESS_SIZE;
pub const CACHING_PAGE_BITS: u32 = 14;
pub const CACHING_PAGE_SIZE: u64 = 1u64 << CACHING_PAGE_BITS;
pub const CACHING_PAGE_MASK: u64 = CACHING_PAGE_SIZE - 1;
pub const CACHING_NUM_PAGES: u64 = (LOWER_ADDRESS_SIZE + EXTENDED_MEMORY_SIZE) >> CACHING_PAGE_BITS;
pub const HEAP_ROW_BITS: u64 = 1u64 << 24;
pub const FAULT_BITMAP_BYTES: u64 = (CACHING_NUM_PAGES + HEAP_ROW_BITS) / 8;
pub const IMAGE_ATOMIC_LOCK_WORDS: u64 = 4096;
pub const WRITE_BITMAP_OFFSET: u64 =
    (FAULT_BITMAP_BYTES + IMAGE_ATOMIC_LOCK_WORDS * 4 + 255) & !255;
pub const WRITE_BITMAP_DWORD_OFFSET: u32 = (WRITE_BITMAP_OFFSET / 4) as u32;

/// Declared SPIR-V globals, types, and constants for Layout v0 BDA page-table access.
pub struct PageTableDecls {
    pub var_pagetable: u32,
    pub var_fault_buffer: u32,
    pub ty_ptr_ssbo_u64: u32,
    pub ty_ptr_ssbo_u32: u32,
    pub ty_ptr_psb_u32: u32,
    pub ty_ptr_psb_elem_u32: u32,
    pub ty_u64: u32,
    pub ty_u32: u32,
    /// uvec2: a 64-bit entry is broadcast as two 32-bit lanes, because a u64 subgroup op
    /// needs shaderSubgroupExtendedTypes (VUID-RuntimeSpirv-None-06275), which not every device has.
    pub ty_v2u32: u32,
    pub ty_bool: u32,
    pub c0_u32: u32,
    pub c1_u32: u32,
    pub c3_u32: u32,
    pub c5_u32: u32,
    pub c14_u32: u32,
    pub c31_u32: u32,
    pub c32_u32: u32,
    pub c0_u64: u32,
    pub c_lower_size: u32,
    pub c_ext_base: u32,
    pub c_ext_fold: u32,
    pub c_num_pages: u32,
    pub c_page_mask: u32,
    pub c_align_mask: u32,
    pub is_fragment: bool,
    pub uses_bvh: bool,
    u64_consts: HashMap<u64, u32>,
}

/// Result of an inline (or hoisted) page-table translation of a 4-byte-aligned guest address.
#[derive(Clone, Copy, Debug)]
pub struct LookupResult {
    /// 64-bit host physical address, or 0 if unmapped or out-of-range.
    pub bda: u32,
    /// `in_range && entry != 0`.
    pub mapped: u32,
    /// Clamped 32-bit page index (`< CACHING_NUM_PAGES`).
    pub page: u32,
    /// `page64 < CACHING_NUM_PAGES`.
    pub in_range: u32,
    /// True if a dominating unpredicated access already emitted `RecordBdaFault` for this page.
    pub fault_emitted: bool,
    /// IR block index where these SSA IDs were defined.
    pub def_block: usize,
    /// True if the guest address was proven wave-uniform.
    pub uniform: bool,
}

/// Key identifying a translated 4-byte-aligned guest address for caching/hoisting.
pub type LookupKey = (u8, ValueId, ValueId, i64);

/// Key identifying a loop-invariant wave-uniform address scheduled for pre-loop hoisting.
pub type HoistKey = (ValueId, ValueId, i64);

impl PageTableDecls {
    /// Declares `bda_pagetable` (binding 53, `u64[]`, `NonWritable`, `Restrict`) and
    /// `fault_buffer` (binding 54, `u32[]`) in set 0 and caches all page-table constants.
    #[allow(clippy::too_many_arguments)]
    pub fn declare(
        b: &mut SpirvBuilder,
        stage: Stage,
        uses_bvh: bool,
        ty_bool: u32,
        ty_u32: u32,
        ty_u64: u32,
        ty_v2u32: u32,
        ty_ssbo_u32_struct: u32,
        ty_ptr_ssbo_u32: u32,
        ty_ptr_psb_u32: u32,
        ty_ptr_psb_elem_u32: u32,
        u32_consts: &mut HashMap<u32, u32>,
        descriptor_counts: &mut [u32],
        descriptor_mask: &mut u64,
    ) -> Self {
        let mut get_u32 = |b: &mut SpirvBuilder, v: u32| -> u32 {
            if let Some(&id) = u32_consts.get(&v) {
                return id;
            }
            let id = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT, &[ty_u32, id, v]);
            u32_consts.insert(v, id);
            id
        };
        let mut u64_consts: HashMap<u64, u32> = HashMap::new();
        let mut get_u64 = |b: &mut SpirvBuilder, v: u64| -> u32 {
            if let Some(&id) = u64_consts.get(&v) {
                return id;
            }
            let id = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.types_globals,
                op::CONSTANT,
                &[ty_u64, id, v as u32, (v >> 32) as u32],
            );
            u64_consts.insert(v, id);
            id
        };

        // bda_pagetable: runtime array of u64 (ArrayStride 8), NonWritable + Restrict
        // (spirvEmitterModule.cpp:396-400)
        let ty_rt_u64 = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_RUNTIME_ARRAY, &[ty_rt_u64, ty_u64]);
        b.decorate(ty_rt_u64, deco::ARRAY_STRIDE, &[8]);
        let ty_ssbo_u64_struct = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.types_globals, op::TYPE_STRUCT, &[ty_ssbo_u64_struct, ty_rt_u64]);
        b.decorate(ty_ssbo_u64_struct, deco::BLOCK, &[]);
        b.member_decorate(ty_ssbo_u64_struct, 0, deco::OFFSET, &[0]);
        let ty_ptr_ssbo_u64_block = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.types_globals,
            op::TYPE_POINTER,
            &[ty_ptr_ssbo_u64_block, storage::STORAGE_BUFFER, ty_ssbo_u64_struct],
        );
        let ty_ptr_ssbo_u64 = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.types_globals,
            op::TYPE_POINTER,
            &[ty_ptr_ssbo_u64, storage::STORAGE_BUFFER, ty_u64],
        );
        let var_pagetable = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.types_globals,
            op::VARIABLE,
            &[ty_ptr_ssbo_u64_block, var_pagetable, storage::STORAGE_BUFFER],
        );
        b.decorate(var_pagetable, deco::DESCRIPTOR_SET, &[0]);
        b.decorate(var_pagetable, deco::BINDING, &[native_binding(stage, KIND_BDA_PAGETABLE)]);
        b.decorate(var_pagetable, deco::NON_WRITABLE, &[]);
        b.decorate(var_pagetable, deco::RESTRICT, &[]);
        descriptor_counts[KIND_BDA_PAGETABLE as usize] = 1;
        *descriptor_mask |= 1u64 << KIND_BDA_PAGETABLE;

        // fault_buffer: runtime array of u32 (spirvEmitterModule.cpp:401-404)
        let ty_ptr_ssbo_u32_block = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.types_globals,
            op::TYPE_POINTER,
            &[ty_ptr_ssbo_u32_block, storage::STORAGE_BUFFER, ty_ssbo_u32_struct],
        );
        let var_fault_buffer = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.types_globals,
            op::VARIABLE,
            &[ty_ptr_ssbo_u32_block, var_fault_buffer, storage::STORAGE_BUFFER],
        );
        b.decorate(var_fault_buffer, deco::DESCRIPTOR_SET, &[0]);
        b.decorate(var_fault_buffer, deco::BINDING, &[native_binding(stage, KIND_FAULT_BUFFER)]);
        descriptor_counts[KIND_FAULT_BUFFER as usize] = 1;
        *descriptor_mask |= 1u64 << KIND_FAULT_BUFFER;

        let c0_u32 = get_u32(b, 0);
        let c1_u32 = get_u32(b, 1);
        let c3_u32 = get_u32(b, 3);
        let c5_u32 = get_u32(b, 5);
        let c14_u32 = get_u32(b, CACHING_PAGE_BITS);
        let c31_u32 = get_u32(b, 31);
        let c32_u32 = get_u32(b, 32);

        let c0_u64 = get_u64(b, 0);
        let c_lower_size = get_u64(b, LOWER_ADDRESS_SIZE);
        let c_ext_base = get_u64(b, EXTENDED_MEMORY_BASE);
        let c_ext_fold = get_u64(b, EXTENDED_FOLD);
        let c_num_pages = get_u64(b, CACHING_NUM_PAGES);
        let c_page_mask = get_u64(b, CACHING_PAGE_MASK);
        let c_align_mask = get_u64(b, !3u64);

        Self {
            var_pagetable,
            var_fault_buffer,
            ty_ptr_ssbo_u64,
            ty_ptr_ssbo_u32,
            ty_ptr_psb_u32,
            ty_ptr_psb_elem_u32,
            ty_u64,
            ty_u32,
            ty_v2u32,
            ty_bool,
            c0_u32,
            c1_u32,
            c3_u32,
            c5_u32,
            c14_u32,
            c31_u32,
            c32_u32,
            c0_u64,
            c_lower_size,
            c_ext_base,
            c_ext_fold,
            c_num_pages,
            c_page_mask,
            c_align_mask,
            is_fragment: stage == Stage::Pixel,
            uses_bvh,
            u64_consts,
        }
    }

    pub fn const_u64(&mut self, b: &mut SpirvBuilder, v: u64) -> u32 {
        if let Some(&id) = self.u64_consts.get(&v) {
            return id;
        }
        let id = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.types_globals,
            op::CONSTANT,
            &[self.ty_u64, id, v as u32, (v >> 32) as u32],
        );
        self.u64_consts.insert(v, id);
        id
    }

    /// Packs `(addr_lo, addr_hi)` into a 64-bit guest byte address and adds signed `byte_offset`
    /// (GuestAddress, spirvEmitterMemory.cpp:195-198).
    pub fn pack_guest_addr(
        &mut self,
        b: &mut SpirvBuilder,
        lo: u32,
        hi: u32,
        byte_offset: i64,
    ) -> u32 {
        let lo64 = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[self.ty_u64, lo64, lo]);
        let hi64 = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[self.ty_u64, hi64, hi]);
        let hi_sh = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.functions,
            op::SHIFT_LEFT_LOGICAL,
            &[self.ty_u64, hi_sh, hi64, self.c32_u32],
        );
        let base = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::BITWISE_OR, &[self.ty_u64, base, lo64, hi_sh]);
        if byte_offset == 0 {
            base
        } else {
            let off64 = self.const_u64(b, byte_offset as u64);
            let sum = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[self.ty_u64, sum, base, off64]);
            sum
        }
    }

    /// Pure inline page-table lookup of a 4-byte-aligned 64-bit guest address (zero side effects,
    /// zero `OpFunctionCall`s). When `uniform` is true, guards the `bda_pagetable` load with
    /// `OpGroupNonUniformElect` and broadcasts the 64-bit entry with
    /// `OpGroupNonUniformBroadcastFirst` so only one lane per wave queries the page table.
    ///
    /// Reference: `DefineGetBdaPointer`, `spirvEmitterMemory.cpp:1892-1938`.
    pub fn emit_pure_lookup(
        &self,
        b: &mut SpirvBuilder,
        aligned_addr: u32,
        uniform: bool,
        def_block: usize,
        cur_label: &mut u32,
    ) -> LookupResult {
        // extended = addr >= EXTENDED_MEMORY_BASE
        let extended = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.functions,
            op::U_GREATER_THAN_EQUAL,
            &[self.ty_bool, extended, aligned_addr, self.c_ext_base],
        );
        // folded = addr - (EXTENDED_MEMORY_BASE - LOWER_ADDRESS_SIZE)
        let folded = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.functions,
            op::I_SUB,
            &[self.ty_u64, folded, aligned_addr, self.c_ext_fold],
        );
        let packed = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.functions,
            op::SELECT,
            &[self.ty_u64, packed, extended, folded, aligned_addr],
        );
        let page64 = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.functions,
            op::SHIFT_RIGHT_LOGICAL,
            &[self.ty_u64, page64, packed, self.c14_u32],
        );
        // Out-of-range pages (including the hole [LOWER_ADDRESS_SIZE, EXTENDED_MEMORY_BASE)
        // matching PageTableLayout::page_index) clamp index to 0 and set in_range = false
        // (no fault, reads 0).
        let in_lower = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.functions,
            op::U_LESS_THAN,
            &[self.ty_bool, in_lower, aligned_addr, self.c_lower_size],
        );
        let page_ok = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.functions,
            op::U_LESS_THAN,
            &[self.ty_bool, page_ok, page64, self.c_num_pages],
        );
        let in_ext = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.functions,
            op::LOGICAL_AND,
            &[self.ty_bool, in_ext, extended, page_ok],
        );
        let in_range = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.functions,
            op::LOGICAL_OR,
            &[self.ty_bool, in_range, in_lower, in_ext],
        );
        let page32 = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::U_CONVERT, &[self.ty_u32, page32, page64]);
        let page = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.functions,
            op::SELECT,
            &[self.ty_u32, page, in_range, page32, self.c0_u32],
        );

        let entry = if uniform {
            b.capability(cap::GROUP_NON_UNIFORM);
            b.capability(cap::GROUP_NON_UNIFORM_BALLOT);
            let elect = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::GROUP_NON_UNIFORM_ELECT,
                &[self.ty_bool, elect, self.c3_u32],
            );
            let pre_label = *cur_label;
            let then_l = b.alloc_id();
            let merge_l = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.functions, op::SELECTION_MERGE, &[merge_l, 0]);
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::BRANCH_CONDITIONAL,
                &[elect, then_l, merge_l],
            );
            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[then_l]);
            let entry_ptr = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::ACCESS_CHAIN,
                &[self.ty_ptr_ssbo_u64, entry_ptr, self.var_pagetable, self.c0_u32, page],
            );
            let loaded = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[self.ty_u64, loaded, entry_ptr]);
            SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[merge_l]);
            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[merge_l]);
            *cur_label = merge_l;
            let entry_phi = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::PHI,
                &[self.ty_u64, entry_phi, loaded, then_l, self.c0_u64, pre_label],
            );
            // Broadcast as uvec2: a u64 OpGroupNonUniformBroadcastFirst needs
            // shaderSubgroupExtendedTypes (VUID-RuntimeSpirv-None-06275).
            let halves = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[self.ty_v2u32, halves, entry_phi]);
            let bcast_halves = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::GROUP_NON_UNIFORM_BROADCAST_FIRST,
                &[self.ty_v2u32, bcast_halves, self.c3_u32, halves],
            );
            let bcast = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.functions, op::BITCAST, &[self.ty_u64, bcast, bcast_halves]);
            bcast
        } else {
            let entry_ptr = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::ACCESS_CHAIN,
                &[self.ty_ptr_ssbo_u64, entry_ptr, self.var_pagetable, self.c0_u32, page],
            );
            let loaded = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.functions, op::LOAD, &[self.ty_u64, loaded, entry_ptr]);
            loaded
        };

        let is_zero = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.functions,
            op::I_EQUAL,
            &[self.ty_bool, is_zero, entry, self.c0_u64],
        );
        let not_zero = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::LOGICAL_NOT, &[self.ty_bool, not_zero, is_zero]);
        let mapped = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.functions,
            op::LOGICAL_AND,
            &[self.ty_bool, mapped, in_range, not_zero],
        );
        let offset = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.functions,
            op::BITWISE_AND,
            &[self.ty_u64, offset, aligned_addr, self.c_page_mask],
        );
        let resolved = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::I_ADD, &[self.ty_u64, resolved, entry, offset]);
        let bda = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.functions,
            op::SELECT,
            &[self.ty_u64, bda, mapped, resolved, self.c0_u64],
        );

        LookupResult {
            bda,
            mapped,
            page,
            in_range,
            fault_emitted: false,
            def_block,
            uniform,
        }
    }

    /// Emits `RecordBdaFault(page)` (spirvEmitterMemory.cpp:208-219): atomic OR of bit `page & 31`
    /// into `fault_buffer[page >> 5]`.
    pub fn emit_record_fault(&self, b: &mut SpirvBuilder, page: u32) {
        let word = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.functions,
            op::SHIFT_RIGHT_LOGICAL,
            &[self.ty_u32, word, page, self.c5_u32],
        );
        let bit_idx = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.functions,
            op::BITWISE_AND,
            &[self.ty_u32, bit_idx, page, self.c31_u32],
        );
        let bit = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.functions,
            op::SHIFT_LEFT_LOGICAL,
            &[self.ty_u32, bit, self.c1_u32, bit_idx],
        );
        let ptr = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.functions,
            op::ACCESS_CHAIN,
            &[self.ty_ptr_ssbo_u32, ptr, self.var_fault_buffer, self.c0_u32, word],
        );
        let old = b.alloc_id();
        SpirvBuilder::emit_into(
            &mut b.functions,
            op::ATOMIC_OR,
            &[self.ty_u32, old, ptr, self.c1_u32, self.c0_u32, bit],
        );
    }

    /// Emits the conditional fault check for an unmapped lookup (`if (in_range [& elect])
    /// RecordBdaFault(page)`). In fragment shaders lane 0 may be a helper invocation whose atomics
    /// are discarded, so fragment shaders skip the `elect` guard on fault recording.
    pub fn emit_fault_if_in_range(
        &self,
        b: &mut SpirvBuilder,
        lookup: LookupResult,
        cur_label: &mut u32,
    ) {
        let cond = if lookup.uniform && !self.is_fragment {
            b.capability(cap::GROUP_NON_UNIFORM);
            let elect = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::GROUP_NON_UNIFORM_ELECT,
                &[self.ty_bool, elect, self.c3_u32],
            );
            let both = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::LOGICAL_AND,
                &[self.ty_bool, both, lookup.in_range, elect],
            );
            both
        } else {
            lookup.in_range
        };
        let then_l = b.alloc_id();
        let merge_l = b.alloc_id();
        SpirvBuilder::emit_into(&mut b.functions, op::SELECTION_MERGE, &[merge_l, 0]);
        SpirvBuilder::emit_into(&mut b.functions, op::BRANCH_CONDITIONAL, &[cond, then_l, merge_l]);
        SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[then_l]);
        self.emit_record_fault(b, lookup.page);
        SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[merge_l]);
        SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[merge_l]);
        *cur_label = merge_l;
    }

    /// Emits `RecordBdaWrite(page)` (spirvEmitterMemory.cpp:1251-1282): sets the page's bit in the
    /// write bitmap at `WRITE_BITMAP_DWORD_OFFSET + (page >> 5)`, skipping the atomic OR when the
    /// bit is already set.
    pub fn emit_record_write(
        &self,
        b: &mut SpirvBuilder,
        u32_consts: &mut HashMap<u32, u32>,
        lookup: LookupResult,
        cur_label: &mut u32,
    ) {
        let c_wb = *u32_consts.entry(WRITE_BITMAP_DWORD_OFFSET).or_insert_with(|| {
            let id = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.types_globals,
                op::CONSTANT,
                &[self.ty_u32, id, WRITE_BITMAP_DWORD_OFFSET],
            );
            id
        });
        let emit_body = |b: &mut SpirvBuilder, cur_label: &mut u32| {
            let word_off = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::SHIFT_RIGHT_LOGICAL,
                &[self.ty_u32, word_off, lookup.page, self.c5_u32],
            );
            let word = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::I_ADD,
                &[self.ty_u32, word, word_off, c_wb],
            );
            let bit_idx = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::BITWISE_AND,
                &[self.ty_u32, bit_idx, lookup.page, self.c31_u32],
            );
            let bit = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::SHIFT_LEFT_LOGICAL,
                &[self.ty_u32, bit, self.c1_u32, bit_idx],
            );
            let ptr = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::ACCESS_CHAIN,
                &[self.ty_ptr_ssbo_u32, ptr, self.var_fault_buffer, self.c0_u32, word],
            );
            let cur = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::ATOMIC_LOAD,
                &[self.ty_u32, cur, ptr, self.c1_u32, self.c0_u32],
            );
            let masked = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::BITWISE_AND,
                &[self.ty_u32, masked, cur, bit],
            );
            let missing = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::I_EQUAL,
                &[self.ty_bool, missing, masked, self.c0_u32],
            );
            let then_l = b.alloc_id();
            let merge_l = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.functions, op::SELECTION_MERGE, &[merge_l, 0]);
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::BRANCH_CONDITIONAL,
                &[missing, then_l, merge_l],
            );
            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[then_l]);
            let old = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::ATOMIC_OR,
                &[self.ty_u32, old, ptr, self.c1_u32, self.c0_u32, bit],
            );
            SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[merge_l]);
            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[merge_l]);
            *cur_label = merge_l;
        };

        if lookup.uniform && !self.is_fragment {
            b.capability(cap::GROUP_NON_UNIFORM);
            let elect = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::GROUP_NON_UNIFORM_ELECT,
                &[self.ty_bool, elect, self.c3_u32],
            );
            let then_l = b.alloc_id();
            let merge_l = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.functions, op::SELECTION_MERGE, &[merge_l, 0]);
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::BRANCH_CONDITIONAL,
                &[elect, then_l, merge_l],
            );
            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[then_l]);
            *cur_label = then_l;
            emit_body(b, cur_label);
            SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[merge_l]);
            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[merge_l]);
            *cur_label = merge_l;
        } else {
            emit_body(b, cur_label);
        }
    }

    /// Guarded physical dword load with inline null/unmapped check (`LoadBdaDword`,
    /// spirvEmitterMemory.cpp:241-276). Missing pages return `missing_val` (`~0u` in BVH
    /// programs, `0` otherwise) and record a fault if `in_range` and not already recorded.
    pub fn emit_guarded_load_u32(
        &self,
        b: &mut SpirvBuilder,
        lookup: LookupResult,
        missing_val: u32,
        cur_label: &mut u32,
    ) -> u32 {
        let pre_l = *cur_label;
        let then_l = b.alloc_id();
        let merge_l = b.alloc_id();
        if lookup.fault_emitted {
            SpirvBuilder::emit_into(&mut b.functions, op::SELECTION_MERGE, &[merge_l, 0]);
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::BRANCH_CONDITIONAL,
                &[lookup.mapped, then_l, merge_l],
            );
            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[then_l]);
            let psb_ptr = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::CONVERT_U_TO_PTR,
                &[self.ty_ptr_psb_u32, psb_ptr, lookup.bda],
            );
            let elem_ptr = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::ACCESS_CHAIN,
                &[self.ty_ptr_psb_elem_u32, elem_ptr, psb_ptr, self.c0_u32],
            );
            let loaded = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::LOAD,
                &[self.ty_u32, loaded, elem_ptr, 0x2, 4],
            );
            SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[merge_l]);
            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[merge_l]);
            *cur_label = merge_l;
            let res = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::PHI,
                &[self.ty_u32, res, loaded, then_l, missing_val, pre_l],
            );
            res
        } else {
            let else_l = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.functions, op::SELECTION_MERGE, &[merge_l, 0]);
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::BRANCH_CONDITIONAL,
                &[lookup.mapped, then_l, else_l],
            );
            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[then_l]);
            let psb_ptr = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::CONVERT_U_TO_PTR,
                &[self.ty_ptr_psb_u32, psb_ptr, lookup.bda],
            );
            let elem_ptr = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::ACCESS_CHAIN,
                &[self.ty_ptr_psb_elem_u32, elem_ptr, psb_ptr, self.c0_u32],
            );
            let loaded = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::LOAD,
                &[self.ty_u32, loaded, elem_ptr, 0x2, 4],
            );
            SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[merge_l]);
            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[else_l]);
            *cur_label = else_l;
            self.emit_fault_if_in_range(b, lookup, cur_label);
            let else_exit = *cur_label;
            SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[merge_l]);
            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[merge_l]);
            *cur_label = merge_l;
            let res = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::PHI,
                &[self.ty_u32, res, loaded, then_l, missing_val, else_exit],
            );
            res
        }
    }

    /// Guarded physical dword store with write-bitmap update (`StoreBdaDword`,
    /// spirvEmitterMemory.cpp:1286-1305) and fault recording when unmapped.
    pub fn emit_guarded_store_u32(
        &self,
        b: &mut SpirvBuilder,
        u32_consts: &mut HashMap<u32, u32>,
        lookup: LookupResult,
        value: u32,
        cur_label: &mut u32,
    ) {
        let then_l = b.alloc_id();
        let merge_l = b.alloc_id();
        if lookup.fault_emitted {
            SpirvBuilder::emit_into(&mut b.functions, op::SELECTION_MERGE, &[merge_l, 0]);
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::BRANCH_CONDITIONAL,
                &[lookup.mapped, then_l, merge_l],
            );
            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[then_l]);
            *cur_label = then_l;
            let psb_ptr = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::CONVERT_U_TO_PTR,
                &[self.ty_ptr_psb_u32, psb_ptr, lookup.bda],
            );
            let elem_ptr = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::ACCESS_CHAIN,
                &[self.ty_ptr_psb_elem_u32, elem_ptr, psb_ptr, self.c0_u32],
            );
            SpirvBuilder::emit_into(&mut b.functions, op::STORE, &[elem_ptr, value, 0x2, 4]);
            self.emit_record_write(b, u32_consts, lookup, cur_label);
            SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[merge_l]);
            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[merge_l]);
            *cur_label = merge_l;
        } else {
            let else_l = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.functions, op::SELECTION_MERGE, &[merge_l, 0]);
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::BRANCH_CONDITIONAL,
                &[lookup.mapped, then_l, else_l],
            );
            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[then_l]);
            *cur_label = then_l;
            let psb_ptr = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::CONVERT_U_TO_PTR,
                &[self.ty_ptr_psb_u32, psb_ptr, lookup.bda],
            );
            let elem_ptr = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::ACCESS_CHAIN,
                &[self.ty_ptr_psb_elem_u32, elem_ptr, psb_ptr, self.c0_u32],
            );
            SpirvBuilder::emit_into(&mut b.functions, op::STORE, &[elem_ptr, value, 0x2, 4]);
            self.emit_record_write(b, u32_consts, lookup, cur_label);
            SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[merge_l]);
            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[else_l]);
            *cur_label = else_l;
            self.emit_fault_if_in_range(b, lookup, cur_label);
            SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[merge_l]);
            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[merge_l]);
            *cur_label = merge_l;
        }
    }

    /// Guarded sub-dword physical store via compare-exchange merge loop + barrier + write bitmap.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_guarded_store_subword(
        &self,
        b: &mut SpirvBuilder,
        u32_consts: &mut HashMap<u32, u32>,
        lookup: LookupResult,
        mask: u32,
        shifted_val: u32,
        cur_label: &mut u32,
    ) {
        let fsem = *u32_consts.entry(0x48).or_insert_with(|| {
            let id = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.types_globals, op::CONSTANT, &[self.ty_u32, id, 0x48]);
            id
        });
        let emit_cas = |b: &mut SpirvBuilder, u32_consts: &mut HashMap<u32, u32>, cur_label: &mut u32| {
            let psb_ptr = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::CONVERT_U_TO_PTR,
                &[self.ty_ptr_psb_u32, psb_ptr, lookup.bda],
            );
            let ptr = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::ACCESS_CHAIN,
                &[self.ty_ptr_psb_elem_u32, ptr, psb_ptr, self.c0_u32],
            );
            let store_label = *cur_label;
            let init = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::ATOMIC_LOAD,
                &[self.ty_u32, init, ptr, self.c1_u32, self.c0_u32],
            );
            let (header, body, cont, cas_merge) =
                (b.alloc_id(), b.alloc_id(), b.alloc_id(), b.alloc_id());
            SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[header]);
            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[header]);
            let (old_v, res) = (b.alloc_id(), b.alloc_id());
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::PHI,
                &[self.ty_u32, old_v, init, store_label, res, cont],
            );
            SpirvBuilder::emit_into(&mut b.functions, op::LOOP_MERGE, &[cas_merge, cont, 0]);
            SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[body]);
            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[body]);
            let nmask = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.functions, op::NOT, &[self.ty_u32, nmask, mask]);
            let keep = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::BITWISE_AND,
                &[self.ty_u32, keep, old_v, nmask],
            );
            let next = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::BITWISE_OR,
                &[self.ty_u32, next, keep, shifted_val],
            );
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::ATOMIC_COMPARE_EXCHANGE,
                &[self.ty_u32, res, ptr, self.c1_u32, self.c0_u32, self.c0_u32, next, old_v],
            );
            let done = b.alloc_id();
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::I_EQUAL,
                &[self.ty_bool, done, res, old_v],
            );
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::BRANCH_CONDITIONAL,
                &[done, cas_merge, cont],
            );
            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[cont]);
            SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[header]);
            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[cas_merge]);
            SpirvBuilder::emit_into(&mut b.functions, op::MEMORY_BARRIER, &[self.c1_u32, fsem]);
            *cur_label = cas_merge;
            self.emit_record_write(b, u32_consts, lookup, cur_label);
        };

        let then_l = b.alloc_id();
        let merge_l = b.alloc_id();
        if lookup.fault_emitted {
            SpirvBuilder::emit_into(&mut b.functions, op::SELECTION_MERGE, &[merge_l, 0]);
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::BRANCH_CONDITIONAL,
                &[lookup.mapped, then_l, merge_l],
            );
            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[then_l]);
            *cur_label = then_l;
            emit_cas(b, u32_consts, cur_label);
            SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[merge_l]);
            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[merge_l]);
            *cur_label = merge_l;
        } else {
            let else_l = b.alloc_id();
            SpirvBuilder::emit_into(&mut b.functions, op::SELECTION_MERGE, &[merge_l, 0]);
            SpirvBuilder::emit_into(
                &mut b.functions,
                op::BRANCH_CONDITIONAL,
                &[lookup.mapped, then_l, else_l],
            );
            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[then_l]);
            *cur_label = then_l;
            emit_cas(b, u32_consts, cur_label);
            SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[merge_l]);
            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[else_l]);
            *cur_label = else_l;
            self.emit_fault_if_in_range(b, lookup, cur_label);
            SpirvBuilder::emit_into(&mut b.functions, op::BRANCH, &[merge_l]);
            SpirvBuilder::emit_into(&mut b.functions, op::LABEL, &[merge_l]);
            *cur_label = merge_l;
        }
    }
}

/// Computes `dom[b][d] == true` iff block `d` dominates block `b`, and `in_loop[b] == true` iff
/// block `b` lies inside any loop headed by a block with `is_loop_header == true`.
pub fn compute_cfg_info(ir: &IrProgram) -> (Vec<Vec<bool>>, Vec<bool>) {
    let n = ir.blocks.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (bi, blk) in ir.blocks.iter().enumerate() {
        match blk.terminator {
            IrTerminator::Return => {}
            IrTerminator::Branch(t) => {
                if (t.0 as usize) < n {
                    preds[t.0 as usize].push(bi);
                }
            }
            IrTerminator::CondBranch { true_bb, false_bb, .. } => {
                if (true_bb.0 as usize) < n {
                    preds[true_bb.0 as usize].push(bi);
                }
                if (false_bb.0 as usize) < n && false_bb != true_bb {
                    preds[false_bb.0 as usize].push(bi);
                }
            }
        }
    }

    // Standard iterative dataflow dominators.
    let mut dom = vec![vec![true; n]; n];
    dom[0] = vec![false; n];
    dom[0][0] = true;
    let mut changed = true;
    while changed {
        changed = false;
        for b in 1..n {
            if preds[b].is_empty() {
                continue;
            }
            let mut next = vec![true; n];
            for &p in &preds[b] {
                for (d, cell) in next.iter_mut().enumerate() {
                    *cell &= dom[p][d];
                }
            }
            next[b] = true;
            if next != dom[b] {
                dom[b] = next;
                changed = true;
            }
        }
    }

    // Natural loops for every loop header.
    let mut in_loop = vec![false; n];
    for (h, blk) in ir.blocks.iter().enumerate() {
        if !blk.is_loop_header {
            continue;
        }
        in_loop[h] = true;
        let mut work = VecDeque::new();
        if let Some(cont) = blk.continue_bb {
            let c = cont.0 as usize;
            if c < n && dom[c][h] && !in_loop[c] {
                in_loop[c] = true;
                work.push_back(c);
            }
        }
        for &p in &preds[h] {
            if dom[p][h] && !in_loop[p] {
                in_loop[p] = true;
                work.push_back(p);
            }
        }
        while let Some(cur) = work.pop_front() {
            for &p in &preds[cur] {
                if p != h && dom[p][h] && !in_loop[p] {
                    in_loop[p] = true;
                    work.push_back(p);
                }
            }
        }
    }

    (dom, in_loop)
}

/// Sound wave-uniformity analysis: returns the set of `ValueId`s proven to hold the exact same
/// value across all active lanes of a wave/subgroup.
///
/// Conservatively rejects:
/// - any instruction whose IR `uniformity` is `Varying`,
/// - any inherently per-lane or atomic/side-effecting op,
/// - any instruction inside a `PredBegin(cond)..PredEnd` where `cond` is not uniform,
/// - any `Phi` in a block reachable from (or merging) a divergent `CondBranch`.
pub fn compute_uniform_values(ir: &IrProgram) -> HashSet<ValueId> {
    let n = ir.blocks.len();
    let mut uniform: HashSet<ValueId> = HashSet::new();

    // Start optimistically with all candidate instructions whose IR uniformity is Uniform and
    // whose opcode is not inherently per-lane, then iteratively prune anything whose operands or
    // control dependence become non-uniform (greatest fixed point).
    let inherently_varying = |op: &IrOp| -> bool {
        matches!(
            op,
            IrOp::GetLocalInvocationId(_)
                | IrOp::GetGlobalInvocationId(_)
                | IrOp::GetSubgroupLocalInvocationId
                | IrOp::GetVertexId
                | IrOp::GetInstanceId
                | IrOp::GetFragCoord(_)
                | IrOp::LoadInputAttr { .. }
                | IrOp::SharedLoad { .. }
                | IrOp::SharedAtomic { .. }
                | IrOp::SharedAtomic64 { .. }
                | IrOp::BufferAtomic { .. }
                | IrOp::BufferAtomic64 { .. }
                | IrOp::ImageLoad { .. }
                | IrOp::ImageSample { .. }
                | IrOp::ImageGather4 { .. }
                | IrOp::ImageQueryLod { .. }
                | IrOp::ImageAtomic { .. }
                | IrOp::BvhIntersectRay { .. }
                | IrOp::Bvh8IntersectRay { .. }
                | IrOp::DsBvhStackPushPop { .. }
                | IrOp::RealtimeClock
        )
    };

    for blk in &ir.blocks {
        for inst in &blk.insts {
            if inst.uniformity == Uniformity::Uniform && !inherently_varying(&inst.op) {
                uniform.insert(inst.id);
            }
        }
    }

    let mut changed = true;
    while changed {
        changed = false;

        // Mark all blocks inside or merging a divergent CondBranch.
        let mut div_phi_blocks = vec![false; n];
        for blk in &ir.blocks {
            if let IrTerminator::CondBranch { cond, true_bb, false_bb, merge_bb } = blk.terminator {
                if !uniform.contains(&cond) {
                    if let Some(m) = merge_bb {
                        if (m.0 as usize) < n {
                            div_phi_blocks[m.0 as usize] = true;
                        }
                    }
                    let stop = merge_bb.map(|m| m.0 as usize);
                    let mut q = VecDeque::new();
                    for start in [true_bb.0 as usize, false_bb.0 as usize] {
                        if start < n && Some(start) != stop && !div_phi_blocks[start] {
                            div_phi_blocks[start] = true;
                            q.push_back(start);
                        }
                    }
                    while let Some(cur) = q.pop_front() {
                        match ir.blocks[cur].terminator {
                            IrTerminator::Return => {}
                            IrTerminator::Branch(t) => {
                                let ti = t.0 as usize;
                                if ti < n && !div_phi_blocks[ti] {
                                    div_phi_blocks[ti] = true;
                                    if Some(ti) != stop {
                                        q.push_back(ti);
                                    }
                                }
                            }
                            IrTerminator::CondBranch { true_bb: t, false_bb: f, .. } => {
                                for ti in [t.0 as usize, f.0 as usize] {
                                    if ti < n && !div_phi_blocks[ti] {
                                        div_phi_blocks[ti] = true;
                                        if Some(ti) != stop {
                                            q.push_back(ti);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        for (bi, blk) in ir.blocks.iter().enumerate() {
            let mut pred_varying = false;
            for inst in &blk.insts {
                match &inst.op {
                    IrOp::PredBegin(c) => {
                        pred_varying = !uniform.contains(c);
                        continue;
                    }
                    IrOp::PredEnd => {
                        pred_varying = false;
                        continue;
                    }
                    _ => {}
                }
                if !uniform.contains(&inst.id) {
                    continue;
                }
                let mut ok = !pred_varying;
                if matches!(inst.op, IrOp::Phi { .. }) && div_phi_blocks[bi] {
                    ok = false;
                }
                if ok
                    && !matches!(
                        inst.op,
                        IrOp::SubgroupBallot(_) | IrOp::SubgroupReadFirstLane(_)
                    )
                {
                    inst.op.for_each_operand(|v| {
                        if !uniform.contains(&v) {
                            ok = false;
                        }
                    });
                }
                if !ok {
                    uniform.remove(&inst.id);
                    changed = true;
                }
            }
        }
    }

    uniform
}

/// Schedules loop-invariant wave-uniform BDA lookups to be hoisted to the end of their dominating
/// pre-loop block (`block_idx -> Vec<(addr_lo, addr_hi, aligned_byte_offset)>`).
pub fn plan_hoisted_lookups(
    ir: &IrProgram,
    uniform: &HashSet<ValueId>,
    dom: &[Vec<bool>],
    in_loop: &[bool],
) -> HashMap<usize, Vec<HoistKey>> {
    let mut def_block: HashMap<ValueId, usize> = HashMap::new();
    let mut pred_defined: HashSet<ValueId> = HashSet::new();
    for (bi, blk) in ir.blocks.iter().enumerate() {
        let mut in_pred = false;
        for inst in &blk.insts {
            match inst.op {
                IrOp::PredBegin(_) => {
                    in_pred = true;
                    continue;
                }
                IrOp::PredEnd => {
                    in_pred = false;
                    continue;
                }
                _ => {}
            }
            def_block.insert(inst.id, bi);
            if in_pred {
                pred_defined.insert(inst.id);
            }
        }
    }

    let mut plan: HashMap<usize, Vec<HoistKey>> = HashMap::new();
    let mut seen: HashSet<(usize, HoistKey)> = HashSet::new();

    let mut consider = |use_bb: usize, lo: ValueId, hi: ValueId, byte_offset: i64| {
        if !in_loop.get(use_bb).copied().unwrap_or(false) {
            return;
        }
        if !uniform.contains(&lo) || !uniform.contains(&hi) {
            return;
        }
        if pred_defined.contains(&lo) || pred_defined.contains(&hi) {
            return;
        }
        let (Some(&d_lo), Some(&d_hi)) = (def_block.get(&lo), def_block.get(&hi)) else {
            return;
        };
        let target_bb = if dom[d_lo][d_hi] {
            d_lo
        } else if dom[d_hi][d_lo] {
            d_hi
        } else {
            return;
        };
        if target_bb >= use_bb
            || !dom[use_bb][target_bb]
            || in_loop[target_bb]
            || ir.blocks[target_bb].is_loop_header
        {
            return;
        }
        let key = (lo, hi, byte_offset);
        if seen.insert((target_bb, key)) {
            plan.entry(target_bb).or_default().push(key);
        }
    };

    for (bi, blk) in ir.blocks.iter().enumerate() {
        for inst in &blk.insts {
            match &inst.op {
                IrOp::DeviceAddrLoad { addr_lo, addr_hi, byte_offset, count } => {
                    let n = i64::from((*count).max(1));
                    for lane in 0..n {
                        consider(bi, *addr_lo, *addr_hi, i64::from(*byte_offset) + lane * 4);
                    }
                }
                IrOp::DeviceAddrLoadSubword { addr_lo, addr_hi, byte_offset, .. }
                | IrOp::DeviceAddrStoreSubword { addr_lo, addr_hi, byte_offset, .. } => {
                    consider(bi, *addr_lo, *addr_hi, i64::from(*byte_offset));
                }
                IrOp::DeviceAddrStore { addr_lo, addr_hi, byte_offset, values } => {
                    for lane in 0..values.len() {
                        consider(bi, *addr_lo, *addr_hi, i64::from(*byte_offset) + (lane as i64) * 4);
                    }
                }
                IrOp::BvhIntersectRay { node_ptr_lo, node_ptr_hi, .. } => {
                    consider(bi, *node_ptr_lo, *node_ptr_hi, 0);
                }
                _ => {}
            }
        }
    }

    plan
}
