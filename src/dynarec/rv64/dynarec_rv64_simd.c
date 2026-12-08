// SPDX-License-Identifier: MIT
#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <errno.h>
#include <assert.h>
#include <string.h>

#include "bitutils.h"
#include "debug.h"
#include "box64context.h"
#include "box64cpu.h"
#include "emu/x64emu_private.h"
#include "rv64_emitter.h"
#include "x64emu.h"
#include "box64stack.h"
#include "callback.h"
#include "emu/x64run_private.h"
#include "x64trace.h"
#include "dynarec_native.h"
#include "../dynablock_private.h"
#include "custommem.h"

#include "rv64_printer.h"
#include "dynarec_rv64_private.h"
#include "dynarec_rv64_functions.h"
#include "../dynarec_helper.h"
#include "rv64_mov_imm.h"

static void simd_record_read(dynarec_rv64_t* dyn, int ninst, int a, unsigned regions)
{
#if STEP == 0
    if (a < 16 && ninst >= 0 && ninst < dyn->size) {
        dyn->simd_used = 1;
        regions &= SIMD_YMM;
        dyn->insts[ninst].simd_read |= (uint64_t)regions << (a * 4);
    }
#endif
}

static void simd_record_write(dynarec_rv64_t* dyn, int ninst, int a, unsigned regions)
{
#if STEP == 0
    if (a < 16 && ninst >= 0 && ninst < dyn->size) {
        dyn->simd_used = 1;
        regions &= SIMD_YMM;
        uint64_t bits = (uint64_t)regions << (a * 4);
        dyn->insts[ninst].simd_defs |= bits;
        dyn->insts[ninst].simd_zero_kill |= bits;
        dyn->insts[ninst].simd_zero_gen &= ~bits;
    }
#endif
}

static void rvv_note_requirement(dynarec_rv64_t* dyn, int ninst, int sew, int lmul, unsigned vl)
{
#if STEP == 0
    if (ninst >= 0 && ninst < dyn->size && !dyn->insts[ninst].rvv_hint.vl) {
        rvv_config_t hint = { .bits = 0 };
        hint.sew = sew;
        hint.lmul = lmul;
        hint.vl = vl;
        dyn->insts[ninst].rvv_hint = hint;
    }
#endif
}

static void simd_record_opaque(dynarec_rv64_t* dyn, int ninst)
{
#if STEP == 0
    if (ninst >= 0 && ninst < dyn->size) dyn->insts[ninst].simd_opaque = 1;
#endif
}

void simd_snapshot(dynarec_rv64_t* dyn, int a)
{
    simd_save_entry(&dyn->e, a);
    const sse_cache_t* s = &dyn->e.ssecache[a];
    if (s->v == -1) return;
    int idx = EXTIDX(s->reg);
    if (dyn->e.olds[idx].v || (dyn->e.news & (1u << idx))) return;
    dyn->e.olds[idx] = dyn->e.extcache[idx];
}

int simd_get_fp_reg(dynarec_rv64_t* dyn, int ninst, int s1, int a, int single)
{
    simd_record_opaque(dyn, ninst);
    if (dyn->e.ssecache[a].v != -1) {
        if (dyn->e.ssecache[a].vector == 1) {
            simd_forget_reg(dyn, ninst, s1, a);
            return simd_get_fp_reg(dyn, ninst, s1, a, single);
        }
        if (dyn->e.ssecache[a].single != single) {
            simd_forget_fp_reg(dyn, ninst, s1, a);
            return simd_get_fp_reg(dyn, ninst, s1, a, single);
        }
        return dyn->e.ssecache[a].reg;
    }
    if (dyn->e.simd[a].dirty) simd_forget_reg(dyn, ninst, s1, a);
    dyn->e.ssecache[a].reg = simd_alloc_reg(dyn, single ? EXT_CACHE_SS : EXT_CACHE_SD, a);
    int ret = dyn->e.ssecache[a].reg;
    dyn->e.ssecache[a].single = single;
    dyn->e.ssecache[a].vector = 0;
    if (dyn->e.ssecache[a].single)
        FLW(dyn->e.ssecache[a].reg, xEmu, XMMOFF(a));
    else
        FLD(dyn->e.ssecache[a].reg, xEmu, XMMOFF(a));
    return ret;
}

int simd_get_fp_reg_empty(dynarec_rv64_t* dyn, int ninst, int s1, int a, int single)
{
    simd_record_opaque(dyn, ninst);
    if (dyn->e.ssecache[a].v != -1) {
        if (dyn->e.ssecache[a].vector == 1) {
            simd_forget_reg(dyn, ninst, s1, a);
            return simd_get_fp_reg_empty(dyn, ninst, s1, a, single);
        }

        if (dyn->e.ssecache[a].single != single) {
            simd_snapshot(dyn, a);
            if (dyn->e.ssecache[a].single)
                FSW(dyn->e.ssecache[a].reg, xEmu, XMMOFF(a));
            else
                FSD(dyn->e.ssecache[a].reg, xEmu, XMMOFF(a));
            dyn->e.ssecache[a].single = single;
            dyn->e.ssecache[a].vector = 0;
            dyn->e.extcache[EXTIDX(dyn->e.ssecache[a].reg)].t = single ? EXT_CACHE_SS : EXT_CACHE_SD;
        }
        return dyn->e.ssecache[a].reg;
    }
    if (dyn->e.simd[a].dirty) simd_forget_reg(dyn, ninst, s1, a);
    dyn->e.ssecache[a].reg = simd_alloc_reg(dyn, single ? EXT_CACHE_SS : EXT_CACHE_SD, a);
    dyn->e.ssecache[a].single = single;
    dyn->e.ssecache[a].vector = 0;
    return dyn->e.ssecache[a].reg;
}

int simd_get_fp_reg_resized(dynarec_rv64_t* dyn, int ninst, int s1, int a, int single)
{
    simd_record_opaque(dyn, ninst);
    if (dyn->e.ssecache[a].v != -1) {
        if (dyn->e.ssecache[a].vector == 1) {
            simd_forget_reg(dyn, ninst, s1, a);
            return simd_get_fp_reg_resized(dyn, ninst, s1, a, single);
        }

        simd_forget_fp_reg(dyn, ninst, s1, a);
        return simd_get_fp_reg_resized(dyn, ninst, s1, a, single);
    }
    if (dyn->e.simd[a].dirty) simd_forget_reg(dyn, ninst, s1, a);
    dyn->e.ssecache[a].reg = simd_alloc_reg(dyn, single ? EXT_CACHE_SS : EXT_CACHE_SD, a);
    int ret = dyn->e.ssecache[a].reg;
    dyn->e.ssecache[a].single = single;
    dyn->e.ssecache[a].vector = 0;
    if (!single)
        FLW(dyn->e.ssecache[a].reg, xEmu, XMMOFF(a));
    else
        FLD(dyn->e.ssecache[a].reg, xEmu, XMMOFF(a));
    return ret;
}

void simd_forget_fp_reg(dynarec_rv64_t* dyn, int ninst, int s1, int a)
{
    simd_record_opaque(dyn, ninst);
    if (dyn->e.ssecache[a].v == -1) {
        simd_forget_reg(dyn, ninst, s1, a);
        return;
    }
    if (dyn->e.ssecache[a].vector == 1) return simd_forget_reg(dyn, ninst, s1, a);
    simd_snapshot(dyn, a);
    if (dyn->e.ssecache[a].single)
        FSW(dyn->e.ssecache[a].reg, xEmu, XMMOFF(a));
    else
        FSD(dyn->e.ssecache[a].reg, xEmu, XMMOFF(a));
    extcache_free_reg(dyn, dyn->e.ssecache[a].reg);
    dyn->e.ssecache[a].v = -1;
    return;
}

static void simd_check(const dynarec_rv64_t* dyn, int a)
{
    const simd_cache_t* c = &dyn->e.simd[a];
    assert(!((c->valid | c->zero | c->dirty) & ~SIMD_ZMM));
    assert(!(c->dirty & ~(c->valid | c->zero)));
    assert(!c->valid || (dyn->e.ssecache[a].v != -1 && dyn->e.ssecache[a].vector));
    assert(cpuext.vlen >= 32 || !(c->valid & SIMD_HI128));
    assert(cpuext.vlen >= 64 || !(c->valid & SIMD_HI256));
}

static unsigned simd_regions(unsigned bytes)
{
    assert(bytes == 4 || bytes == 8 || bytes == 16 || bytes == 32);
    return bytes == 4 ? SIMD_LO32 : bytes == 8 ? SIMD_LO64
        : bytes == 16                          ? SIMD_XMM
                                               : SIMD_YMM;
}

static unsigned simd_word_mask(unsigned regions)
{
    return (regions & SIMD_LO32 ? 1 : 0) | (regions & SIMD_HI32 ? 2 : 0) | (regions & SIMD_HI64 ? 12 : 0) | (regions & SIMD_HI128 ? 240 : 0);
}

static int simd_allocate(dynarec_rv64_t* dyn, int ninst, int s1, int a)
{
    if (dyn->e.ssecache[a].v != -1 && !dyn->e.ssecache[a].vector) simd_forget_fp_reg(dyn, ninst, s1, a);
    simd_snapshot(dyn, a);
    if (dyn->e.ssecache[a].v == -1) {
        dyn->e.ssecache[a].v = 0;
        dyn->e.ssecache[a].reg = simd_alloc_reg(dyn, EXT_CACHE_SIMD, a);
        dyn->e.ssecache[a].vector = 1;
    }
    return dyn->e.ssecache[a].reg;
}

static void simd_mask(dynarec_rv64_t* dyn, int ninst, int s1, unsigned regions, unsigned bytes)
{
    unsigned words = simd_word_mask(regions);
    if (cpuext.xtheadvector) {
        rvv_mask(dyn, ninst, VMASK, words, s1);
    } else {
        MOV32w(s1, words);
        VMV_S_X(VMASK, s1);
    }
}

static int simd_can_mask_e32(const dynarec_rv64_t* dyn, unsigned bytes)
{
    return dyn->rvv.vl && dyn->rvv.sew == VECTOR_SEW32 && dyn->rvv.lmul == VECTOR_LMUL1 && dyn->rvv.vl >= bytes / 4;
}

static int simd_memory_sew(const dynarec_rv64_t* dyn, unsigned bytes)
{
    if (cpuext.xtheadvector || !dyn->rvv.vl || dyn->rvv.lmul != VECTOR_LMUL1) return -1;
    for (int sew = VECTOR_SEW8; sew <= dyn->rvv.sew; ++sew)
        if ((dyn->rvv.vl << sew) == bytes) return sew;
    return -1;
}

static void simd_materialize_ymm(dynarec_rv64_t* dyn, int ninst, int s1, int a, unsigned missing)
{
    const simd_cache_t* c = &dyn->e.simd[a];
    int reg = dyn->e.ssecache[a].reg;
    unsigned memory = missing & ~c->zero;
    if (!cpuext.xtheadvector && memory == missing && (missing == SIMD_YMM || missing == SIMD_HI128)) {
        if (simd_memory_sew(dyn, 16) < 0 || (dyn->rvv.vl << dyn->rvv.sew) != 32)
            rvv_set_config(dyn, ninst, s1, VECTOR_SEW64, VECTOR_LMUL1, 4);
        int sew = dyn->rvv.sew - 1;
        int upper = vpu_get_scratch(dyn);
        if (missing == SIMD_YMM) {
            ADDI(s1, xEmu, XMMOFF(a));
            VLE_V(reg, s1, sew, VECTOR_UNMASKED, VECTOR_NFIELD1);
        }
        ADDI(s1, xEmu, YMMOFF(a));
        VLE_V(upper, s1, sew, VECTOR_UNMASKED, VECTOR_NFIELD1);
        VSLIDEUP_VI(reg, upper, 16 >> dyn->rvv.sew, VECTOR_UNMASKED);
        dyn->e.vpu_scratch &= ~(1u << upper);
    } else if (memory == missing && (missing == SIMD_LO32 || missing == SIMD_LO64 || missing == SIMD_XMM) && (!cpuext.xtheadvector || !c->valid)) {
        unsigned bytes = missing == SIMD_LO32 ? 4 : missing == SIMD_LO64 ? 8
                                                                         : 16;
        int memory_sew = simd_memory_sew(dyn, bytes);
        if (memory_sew >= 0) {
            ADDI(s1, xEmu, XMMOFF(a));
            VLE_V(reg, s1, memory_sew, VECTOR_UNMASKED, VECTOR_NFIELD1);
            return;
        }
        if (simd_can_mask_e32(dyn, bytes) && dyn->rvv.vl != bytes / 4) {
            simd_mask(dyn, ninst, s1, missing, bytes);
            ADDI(s1, xEmu, XMMOFF(a));
            VLE32_V(reg, s1, VECTOR_MASKED, VECTOR_NFIELD1);
            return;
        }
        int sew = bytes == 4 ? VECTOR_SEW32 : bytes == 8   ? VECTOR_SEW64
            : dyn->rvv.vl && dyn->rvv.lmul == VECTOR_LMUL1 ? dyn->rvv.sew
                                                           : VECTOR_SEW32;
        rvv_set_config(dyn, ninst, s1, sew, VECTOR_LMUL1, bytes >> sew);
        ADDI(s1, xEmu, XMMOFF(a));
        VLE_V(reg, s1, sew, VECTOR_UNMASKED, VECTOR_NFIELD1);
    } else {
        unsigned bytes = missing & SIMD_HI128 ? 32 : 16;
        rvv_set_config(dyn, ninst, s1, VECTOR_SEW32, VECTOR_LMUL1, bytes / 4);
        if (memory & SIMD_XMM) {
            simd_mask(dyn, ninst, s1, memory & SIMD_XMM, bytes);
            ADDI(s1, xEmu, XMMOFF(a));
            VLE32_V(reg, s1, VECTOR_MASKED, VECTOR_NFIELD1);
        }
        if (memory & SIMD_HI128) {
            simd_mask(dyn, ninst, s1, SIMD_HI128, bytes);
            ADDI(s1, xEmu, XMMOFF(a));
            VLE32_V(reg, s1, VECTOR_MASKED, VECTOR_NFIELD1);
        }
        if (missing & c->zero) {
            simd_mask(dyn, ninst, s1, missing & c->zero, bytes);
            VMERGE_VIM(reg, reg, 0);
        }
    }
}

static void simd_zmm_address(dynarec_rv64_t* dyn, int ninst, int s1, int a)
{
    size_t offset = a < 16 ? offsetof(x64emu_t, zmm_hi) + a * 32
                           : offsetof(x64emu_t, zmm_ext) + (a - 16) * 64;
    MOV64x(s1, offset);
    ADD(s1, xEmu, s1);
}

void simd_materialize(dynarec_rv64_t* dyn, int ninst, int s1, int a, unsigned regions)
{
    simd_record_read(dyn, ninst, a, regions);
    simd_cache_t* c = &dyn->e.simd[a];
    unsigned missing = regions & ~c->valid;
    if (!missing) return;
    simd_snapshot(dyn, a);
    int reg = dyn->e.ssecache[a].reg;
    if (a >= 16) {
        assert(missing == SIMD_ZMM && !c->zero);
        rvv_set_config(dyn, ninst, s1, VECTOR_SEW64, VECTOR_LMUL1, 8);
        simd_zmm_address(dyn, ninst, s1, a);
        VLE64_V(reg, s1, VECTOR_UNMASKED, 0);
    } else {
        if (missing == SIMD_ZMM && !c->zero) {
            rvv_set_config(dyn, ninst, s1, VECTOR_SEW64, VECTOR_LMUL1, 4);
            ADDI(s1, xEmu, XMMOFF(a));
            VLE64_V(reg, s1, VECTOR_UNMASKED, 0);
        } else if (missing & SIMD_YMM) {
            simd_materialize_ymm(dyn, ninst, s1, a, missing & SIMD_YMM);
        }
        if (missing & SIMD_HI256) {
            int upper = vpu_get_scratch(dyn);
            if (c->zero & SIMD_HI256) {
                rvv_set_config(dyn, ninst, s1, VECTOR_SEW64, VECTOR_LMUL1, 4);
                VMV_V_I(upper, 0);
            } else {
                rvv_set_config(dyn, ninst, s1, VECTOR_SEW64, VECTOR_LMUL1, 4);
                simd_zmm_address(dyn, ninst, s1, a);
                VLE64_V(upper, s1, VECTOR_UNMASKED, 0);
            }
            rvv_set_config(dyn, ninst, s1, VECTOR_SEW64, VECTOR_LMUL1, 8);
            VSLIDEUP_VI(reg, upper, 4, VECTOR_UNMASKED);
            dyn->e.vpu_scratch &= ~(1u << upper);
        }
    }
    c->valid |= missing;
    simd_check(dyn, a);
}

static void simd_preserve_tail(dynarec_rv64_t* dyn, int ninst, int s1, int a, unsigned regions)
{
    if (!cpuext.xtheadvector) return;
    simd_cache_t* c = &dyn->e.simd[a];
    unsigned tail = c->valid & ~regions;
    if (!tail) return;
    simd_flush(dyn, ninst, s1, a, tail & ~c->zero, 1);
    simd_snapshot(dyn, a);
    c->valid &= ~tail;
}

int simd_access(dynarec_rv64_t* dyn, int ninst, int s1, int a, unsigned regions, int write)
{
    int reg = simd_allocate(dyn, ninst, s1, a);
    simd_materialize(dyn, ninst, s1, a, regions);
    if (write) {
        simd_preserve_tail(dyn, ninst, s1, a, regions);
        simd_record_write(dyn, ninst, a, regions);
        simd_snapshot(dyn, a);
        dyn->e.simd[a].dirty |= regions;
        dyn->e.simd[a].zero &= ~regions;
    }
    return reg;
}

int simd_get(dynarec_rv64_t* dyn, int ninst, int s1, int a, unsigned bytes, int sew, int write)
{
    int reg = simd_access(dyn, ninst, s1, a, simd_regions(bytes), write);
    int fixed = sew != VECTOR_SEWANY;
    if (sew == VECTOR_SEWANY) sew = dyn->rvv.vl && dyn->rvv.lmul == VECTOR_LMUL1 && (dyn->rvv.vl << dyn->rvv.sew) == bytes ? dyn->rvv.sew : VECTOR_SEW8;
    if (fixed) rvv_note_requirement(dyn, ninst, sew, VECTOR_LMUL1, bytes >> sew);
    rvv_set_config(dyn, ninst, s1, sew, VECTOR_LMUL1, bytes >> sew);
    return reg;
}

int simd_write(dynarec_rv64_t* dyn, int ninst, int s1, int a, unsigned bytes, int sew)
{
    int reg = simd_allocate(dyn, ninst, s1, a);
    unsigned regions = simd_regions(bytes);
    simd_preserve_tail(dyn, ninst, s1, a, regions);
    simd_commit(dyn, ninst, a, regions, 0);
    rvv_note_requirement(dyn, ninst, sew, VECTOR_LMUL1, bytes >> sew);
    rvv_set_config(dyn, ninst, s1, sew, VECTOR_LMUL1, bytes >> sew);
    return reg;
}

void simd_copy(dynarec_rv64_t* dyn, int ninst, int s1, int dst, int src, unsigned bytes, int vex)
{
    unsigned regions = simd_regions(bytes);
    if (dst == src) {
        if (vex && bytes == 16) simd_commit(dyn, ninst, dst, 0, SIMD_HI128);
        return;
    }
    int from = simd_allocate(dyn, ninst, s1, src);
    simd_record_read(dyn, ninst, src, regions);
    simd_materialize(dyn, ninst, s1, src, regions & ~dyn->e.simd[src].zero);
    simd_cache_t value = dyn->e.simd[src];
    int to = simd_allocate(dyn, ninst, s1, dst);
    simd_cache_t* c = &dyn->e.simd[dst];
    if (cpuext.xtheadvector || (!vex && (c->valid & ~regions))) {
        rvv_set_vl_for_width(dyn, ninst, s1, VECTOR_SEWANY, VECTOR_LMUL1, bytes);
        VMV_V_V(to, from);
    } else {
        VMV1R_V(to, from);
    }
    unsigned cleared = vex && bytes == 16 ? SIMD_HI128 : 0;
    simd_record_write(dyn, ninst, dst, regions | cleared);
    c->valid = (c->valid & ~(regions | cleared)) | (value.valid & regions);
    c->zero = (c->zero & ~regions) | (value.zero & regions) | cleared;
    c->dirty |= regions | cleared;
    simd_check(dyn, dst);
}

int simd_seed_scalar(dynarec_rv64_t* dyn, int ninst, int s1, int dst, int src, int sew)
{
    if (dst != src) simd_copy(dyn, ninst, s1, dst, src, 16, 1);
    int reg = simd_allocate(dyn, ninst, s1, dst);
    simd_commit(dyn, ninst, dst, sew == VECTOR_SEW32 ? SIMD_LO32 : SIMD_LO64, SIMD_HI128);
    rvv_set_config(dyn, ninst, s1, sew, VECTOR_LMUL1, 1);
    return reg;
}

void simd_scalar_arith(dynarec_rv64_t* dyn, int ninst, int s1, int dst, int left, int right, int sew, int opcode)
{
    int nan = 0, ordered = 0;
    if (!BOX64ENV(dynarec_fastnan)) {
        nan = vpu_get_scratch(dyn);
        ordered = vpu_get_scratch(dyn);
        int mask = vpu_get_scratch(dyn);
        VMFEQ_VV(VMASK, left, left, VECTOR_UNMASKED);
        VMFEQ_VV(mask, right, right, VECTOR_UNMASKED);
        VMAND_MM(ordered, VMASK, mask);
        VMERGE_VVM(nan, left, right);
        if (sew == VECTOR_SEW32) {
            MOV32w(s1, 0x00400000);
        } else {
            MOV64x(s1, 0x0008000000000000ULL);
        }
        VOR_VX(nan, nan, s1, VECTOR_UNMASKED);
    }
    switch (opcode) {
        case 0x51: VFSQRT_V(dst, right, VECTOR_UNMASKED); break;
        case 0x58: VFADD_VV(dst, left, right, VECTOR_UNMASKED); break;
        case 0x59: VFMUL_VV(dst, left, right, VECTOR_UNMASKED); break;
        case 0x5c: VFSUB_VV(dst, left, right, VECTOR_UNMASKED); break;
        case 0x5e: VFDIV_VV(dst, left, right, VECTOR_UNMASKED); break;
    }
    if (!BOX64ENV(dynarec_fastnan)) {
        VMFNE_VV(VMASK, dst, dst, VECTOR_UNMASKED);
        VMAND_MM(VMASK, VMASK, ordered);
        VFSGNJN_VV(dst, dst, dst, VECTOR_MASKED);
        VMNAND_MM(VMASK, ordered, ordered);
        VMERGE_VVM(dst, dst, nan);
    }
}

void simd_packed_arith(dynarec_rv64_t* dyn, int ninst, int dst, int left, int right, int sew, int opcode, int branch_if_ordered)
{
    int j64;
    MAYUSE(j64);
    const int strict_nan = !BOX64ENV(dynarec_fastnan);
    int result = strict_nan && (dst == left || dst == right) ? vpu_get_scratch(dyn) : dst;
    switch (opcode) {
        case 0x58: VFADD_VV(result, left, right, VECTOR_UNMASKED); break;
        case 0x59: VFMUL_VV(result, left, right, VECTOR_UNMASKED); break;
        case 0x5C: VFSUB_VV(result, left, right, VECTOR_UNMASKED); break;
    }
    if (!strict_nan) return;

    const int same_source = left == right;
    VMFNE_VV(VMASK, result, result, VECTOR_UNMASKED);
    if (branch_if_ordered) {
        VFIRST_M(x4, VMASK, VECTOR_UNMASKED);
        BLT_MARK(x4, xZR);
    }
    if (!same_source || opcode == 0x5C) VFSGNJN_VV(result, result, result, VECTOR_MASKED);
    if (sew == VECTOR_SEW32) {
        MOV32w(x4, 0x00400000);
    } else {
        MOV64x(x4, 0x0008000000000000ULL);
    }
    if (!same_source) {
        VMFNE_VV(VMASK, right, right, VECTOR_UNMASKED);
        VOR_VX(result, right, x4, VECTOR_MASKED);
    }
    if (!same_source || opcode == 0x5C) VMFNE_VV(VMASK, left, left, VECTOR_UNMASKED);
    VOR_VX(result, left, x4, VECTOR_MASKED);
    if (branch_if_ordered) MARK;
    if (result != dst) {
        VMV_V_V(dst, result);
    }
}

void simd_packed_sqrt(dynarec_rv64_t* dyn, int ninst, int dst, int source, int sew, int branch_if_ordered)
{
    int j64;
    MAYUSE(j64);
    const int strict_nan = !BOX64ENV(dynarec_fastnan);
    const int result = strict_nan && dst == source ? vpu_get_scratch(dyn) : dst;
    VFSQRT_V(result, source, VECTOR_UNMASKED);
    if (!strict_nan) return;

    VMFNE_VV(VMASK, result, result, VECTOR_UNMASKED);
    if (branch_if_ordered) {
        VFIRST_M(x4, VMASK, VECTOR_UNMASKED);
        BLT_MARK(x4, xZR);
    }
    VFSGNJN_VV(result, result, result, VECTOR_MASKED);
    if (sew == VECTOR_SEW32) {
        MOV32w(x4, 0x00400000);
    } else {
        MOV64x(x4, 0x0008000000000000ULL);
    }
    VMFNE_VV(VMASK, source, source, VECTOR_UNMASKED);
    VOR_VX(result, source, x4, VECTOR_MASKED);
    if (branch_if_ordered) MARK;
    if (result != dst) {
        VMV_V_V(dst, result);
    }
}

void simd_compare(dynarec_rv64_t* dyn, int ninst, int dst, int left, int right, unsigned predicate)
{
    predicate &= 15;
    switch (predicate) {
        case 0: VMFEQ_VV(VMASK, left, right, VECTOR_UNMASKED); break;
        case 1: VMFLT_VV(VMASK, left, right, VECTOR_UNMASKED); break;
        case 2: VMFLE_VV(VMASK, left, right, VECTOR_UNMASKED); break;
        case 3:
        case 8: {
            VMFNE_VV(VMASK, left, left, VECTOR_UNMASKED);
            if (left != right) {
                int right_nan = vpu_get_scratch(dyn);
                VMFNE_VV(right_nan, right, right, VECTOR_UNMASKED);
                VMOR_MM(VMASK, VMASK, right_nan);
                if (predicate == 8) {
                    VMFEQ_VV(right_nan, left, right, VECTOR_UNMASKED);
                    VMOR_MM(VMASK, VMASK, right_nan);
                }
            } else if (predicate == 8) {
                VMV_V_I(dst, -1);
                return;
            }
            break;
        }
        case 4: VMFNE_VV(VMASK, left, right, VECTOR_UNMASKED); break;
        case 5:
        case 6:
        case 9:
        case 10:
            if (predicate == 5) {
                VMFLT_VV(VMASK, left, right, VECTOR_UNMASKED);
            } else if (predicate == 6) {
                VMFLE_VV(VMASK, left, right, VECTOR_UNMASKED);
            } else if (predicate == 9) {
                VMFLE_VV(VMASK, right, left, VECTOR_UNMASKED);
            } else {
                VMFLT_VV(VMASK, right, left, VECTOR_UNMASKED);
            }
            VMV_V_I(dst, -1);
            VMERGE_VIM(dst, dst, 0);
            return;
        case 7:
        case 12: {
            VMFEQ_VV(VMASK, left, left, VECTOR_UNMASKED);
            if (left != right) {
                int right_ordered = vpu_get_scratch(dyn);
                VMFEQ_VV(right_ordered, right, right, VECTOR_UNMASKED);
                VMAND_MM(VMASK, VMASK, right_ordered);
                if (predicate == 12) {
                    VMFNE_VV(right_ordered, left, right, VECTOR_UNMASKED);
                    VMAND_MM(VMASK, VMASK, right_ordered);
                }
            } else if (predicate == 12) {
                VMV_V_I(dst, 0);
                return;
            }
            break;
        }
        case 11: VMV_V_I(dst, 0); return;
        case 13: VMFLE_VV(VMASK, right, left, VECTOR_UNMASKED); break;
        case 14: VMFLT_VV(VMASK, right, left, VECTOR_UNMASKED); break;
        case 15: VMV_V_I(dst, -1); return;
    }
    VSBC_VVM(dst, left, left);
}

void simd_aeskeygenassist(dynarec_rv64_t* dyn, int ninst, int dst, int src, int source_in_scratch, unsigned round_constant)
{
    int substituted = src;
    if (!source_in_scratch) {
        substituted = vpu_get_scratch(dyn);
        VMV_V_V(substituted, src);
    }
    int indices = vpu_get_scratch(dyn);
    VMV_V_I(indices, 0);
    VAESEF_VV(substituted, indices);
    simd_set_width(dyn, ninst, x1, VECTOR_SEW64, 16);
    const uint64_t low_indices = 0x040b0e010b0e0104ULL;
    const uint64_t high_indices = 0x0c0306090306090cULL;
    TABLE64_(x4, high_indices);
    VMV_S_X(VMASK, x4);
    TABLE64_(x4, low_indices);
    VSLIDE1UP_VX(indices, VMASK, x4, VECTOR_UNMASKED);
    simd_set_width(dyn, ninst, x1, VECTOR_SEW8, 16);
    VRGATHER_VV(dst, substituted, indices, VECTOR_UNMASKED);
    if (round_constant) {
        simd_set_width(dyn, ninst, x1, VECTOR_SEW64, 16);
        ADDI(x4, xZR, round_constant);
        SLLI(x4, x4, 32);
        VXOR_VX(dst, dst, x4, VECTOR_UNMASKED);
    }
}

void simd_pcmpistri_negative_equal_each(dynarec_rv64_t* dyn, int ninst, int left, int right, unsigned lanes)
{
    CLEAR_FLAGS();
    SET_DFNONE();
    int left_zero = vpu_get_scratch(dyn);
    int right_zero = vpu_get_scratch(dyn);
    int compared_lanes = vpu_get_scratch(dyn);
    VMSEQ_VI(left_zero, left, 0, VECTOR_UNMASKED);
    VMSEQ_VI(right_zero, right, 0, VECTOR_UNMASKED);
    IFX (X_SF) {
        VFIRST_M(x4, left_zero, VECTOR_UNMASKED);
        SLTI(x4, x4, 0);
        XORI(x4, x4, 1);
        SLLI(x4, x4, F_SF);
        OR(xFlags, xFlags, x4);
    }
    IFX (X_ZF) {
        VFIRST_M(x4, right_zero, VECTOR_UNMASKED);
        SLTI(x4, x4, 0);
        XORI(x4, x4, 1);
        SLLI(x4, x4, F_ZF);
        OR(xFlags, xFlags, x4);
    }
    VMOR_MM(VMASK, left_zero, right_zero);
    VMSIF_M(compared_lanes, VMASK, VECTOR_UNMASKED);
    VMSNE_VV(VMASK, left, right, VECTOR_UNMASKED);
    VMAND_MM(VMASK, VMASK, compared_lanes);
    VFIRST_M(xRCX, VMASK, VECTOR_UNMASKED);
    IFX (X_CF) {
        SLTI(x4, xRCX, 0);
        XORI(x4, x4, 1);
        OR(xFlags, xFlags, x4);
    }
    IFX (X_OF) {
        SEQZ(x4, xRCX);
        SLLI(x4, x4, F_OF2);
        OR(xFlags, xFlags, x4);
    }
    BGE(xRCX, xZR, 8);
    ADDI(xRCX, xZR, lanes);
}

static void simd_equal_each_mask(dynarec_rv64_t* dyn, int ninst, int left, int right, int left_valid, int right_valid, unsigned control)
{
    int equal_valid = vpu_get_scratch(dyn);
    int both_invalid = vpu_get_scratch(dyn);
    VMAND_MM(equal_valid, left_valid, right_valid);
    VMSEQ_VV(both_invalid, left, right, VECTOR_UNMASKED);
    VMAND_MM(equal_valid, equal_valid, both_invalid);
    VMNOR_MM(both_invalid, left_valid, right_valid);
    if ((control & 0x30) == 0x10) {
        VMNOR_MM(VMASK, equal_valid, both_invalid);
    } else {
        VMOR_MM(VMASK, equal_valid, both_invalid);
        if ((control & 0x30) == 0x30) VMXOR_MM(VMASK, VMASK, right_valid);
    }
}

static void simd_finish_pcmpstr(dynarec_rv64_t* dyn, int ninst, int dst, unsigned control)
{
    if (dst >= 0 && (control & 0x40)) {
        IFX (X_CF | X_OF) {
            VFIRST_M(x4, VMASK, VECTOR_UNMASKED);
            IFX (X_CF) {
                ADDI(x5, x4, 1);
                SNEZ(x5, x5);
                OR(xFlags, xFlags, x5);
            }
            IFX (X_OF) {
                SEQZ(x5, x4);
                SLLI(x5, x5, F_OF2);
                OR(xFlags, xFlags, x5);
            }
        }
        VMV_V_I(dst, 0);
        VMERGE_VIM(dst, dst, -1);
    } else {
        simd_set_width(dyn, ninst, x1, VECTOR_SEW64, 16);
        VMV_X_S(x4, VMASK);
        if (control & 1) {
            ANDI(x4, x4, 0xff);
        } else {
            ZEXTH(x4, x4);
        }
        IFX (X_CF) {
            SNEZ(x5, x4);
            OR(xFlags, xFlags, x5);
        }
        IFX (X_OF) {
            ANDI(x5, x4, 1);
            SLLI(x5, x5, F_OF2);
            OR(xFlags, xFlags, x5);
        }
        if (dst >= 0) {
            VMV_V_I(dst, 0);
            VMV_S_X(dst, x4);
        } else {
            int lanes = (control & 1) ? 8 : 16;
            if (control & 0x40) {
                uint8_t u8;
                int j64;
                ADDI(xRCX, xZR, lanes);
                BEQZ_MARK(x4);
                CLZxw(x5, x4, 0, x1, x2, x3);
                ADDI(xRCX, xZR, 31);
                SUB(xRCX, xRCX, x5);
                MARK;
            } else {
                BSETI(x4, x4, lanes, x5);
                CTZxw(xRCX, x4, 0, x2, x3);
            }
        }
    }
}

static void simd_pcmpstr_search_mask(dynarec_rv64_t* dyn, int ninst, int left, int right, int right_valid, unsigned control)
{
    int64_t j64;
    int ranges = control & 0x04;
    int needle = vpu_get_scratch(dyn);
    int upper = ranges ? vpu_get_scratch(dyn) : -1;
    if (ranges) ANDI(x6, x6, -2);
    VMXOR_MM(VMASK, VMASK, VMASK);
    BEQZ_MARK2(x6);
    BEQZ_MARK2(x4);
    MARK3;
    ADDI(x6, x6, ranges ? -2 : -1);
    VRGATHER_VX(needle, left, x6, VECTOR_UNMASKED);
    if (ranges) {
        ADDI(x5, x6, 1);
        VRGATHER_VX(upper, left, x5, VECTOR_UNMASKED);
        if (control & 2) {
            VMSLE_VV(needle, needle, right, VECTOR_UNMASKED);
            VMSLE_VV(upper, right, upper, VECTOR_UNMASKED);
        } else {
            VMSLEU_VV(needle, needle, right, VECTOR_UNMASKED);
            VMSLEU_VV(upper, right, upper, VECTOR_UNMASKED);
        }
        VMAND_MM(needle, needle, upper);
    } else {
        VMSEQ_VV(needle, right, needle, VECTOR_UNMASKED);
    }
    VMOR_MM(VMASK, VMASK, needle);
    BNEZ_MARK3(x6);
    MARK2;
    if ((control & 0x30) == 0x10) {
        VMNAND_MM(VMASK, VMASK, right_valid);
    } else if ((control & 0x30) == 0x30) {
        VMANDN_MM(VMASK, right_valid, VMASK);
    } else {
        VMAND_MM(VMASK, VMASK, right_valid);
    }
}

static void simd_pcmpstr_ordered_mask(dynarec_rv64_t* dyn, int ninst, int left, int right, int right_valid, int indices, int lanes, unsigned control)
{
    int64_t j64;
    int needle = vpu_get_scratch(dyn);
    int shifted = vpu_get_scratch(dyn);
    VMXNOR_MM(VMASK, VMASK, VMASK);
    BEQZ_MARK2(x6);
    ADDI(x2, xZR, lanes);
    BGEU_MARK3(x4, x2);
    SUB(x5, x4, x6);
    ADDI(x5, x5, 1);
    BGE(x5, xZR, 8);
    MV(x5, xZR);
    VMSLTU_VX(VMASK, indices, x5, VECTOR_UNMASKED);
    BEQZ_MARK2(x5);
    MARK3;
    MV(x4, xZR);
    MARK4;
    VRGATHER_VX(needle, left, x4, VECTOR_UNMASKED);
    VSLIDEDOWN_VX(shifted, right, x4, VECTOR_UNMASKED);
    VMSEQ_VV(needle, needle, shifted, VECTOR_UNMASKED);
    VMSLTU_VX(shifted, indices, x2, VECTOR_UNMASKED);
    VMORN_MM(needle, needle, shifted);
    VMAND_MM(VMASK, VMASK, needle);
    VFIRST_M(x5, VMASK, VECTOR_UNMASKED);
    BLT_MARK2(x5, xZR);
    ADDI(x4, x4, 1);
    ADDI(x2, x2, -1);
    BNE_MARK4(x4, x6);
    MARK2;
    if ((control & 0x30) == 0x10) {
        VMNAND_MM(VMASK, VMASK, VMASK);
    } else if ((control & 0x30) == 0x30) {
        VMXOR_MM(VMASK, VMASK, right_valid);
    }
}

void simd_pcmpistr(dynarec_rv64_t* dyn, int ninst, int dst, int left, int right, unsigned control)
{
    CLEAR_FLAGS();
    SET_DFNONE();
    int lanes = (control & 1) ? 8 : 16;
    int mode = control & 0x0c;
    int left_zero = vpu_get_scratch(dyn);
    int right_zero = vpu_get_scratch(dyn);
    int right_valid = vpu_get_scratch(dyn);
    VMSEQ_VI(left_zero, left, 0, VECTOR_UNMASKED);
    VMSEQ_VI(right_zero, right, 0, VECTOR_UNMASKED);
    if (mode != 0x08 || (dyn->insts[ninst].x64.gen_flags & X_SF)) VFIRST_M(x6, left_zero, VECTOR_UNMASKED);
    if (mode != 0x08 || (dyn->insts[ninst].x64.gen_flags & X_ZF)) VFIRST_M(x4, right_zero, VECTOR_UNMASKED);
    IFX (X_SF) {
        SLTIU(x5, x6, lanes);
        SLLI(x5, x5, F_SF);
        OR(xFlags, xFlags, x5);
    }
    IFX (X_ZF) {
        SLTIU(x5, x4, lanes);
        SLLI(x5, x5, F_ZF);
        OR(xFlags, xFlags, x5);
    }
    VMSBF_M(right_valid, right_zero, VECTOR_UNMASKED);
    if (mode != 0x08) {
        BGE(x6, xZR, 8);
        ADDI(x6, xZR, lanes);
        if (mode == 0x0c) {
            int indices = vpu_get_scratch(dyn);
            VID_V(indices, VECTOR_UNMASKED);
            simd_pcmpstr_ordered_mask(dyn, ninst, left, right, right_valid, indices, lanes, control);
        } else {
            simd_pcmpstr_search_mask(dyn, ninst, left, right, right_valid, control);
        }
    } else {
        int left_valid = vpu_get_scratch(dyn);
        VMSBF_M(left_valid, left_zero, VECTOR_UNMASKED);
        simd_equal_each_mask(dyn, ninst, left, right, left_valid, right_valid, control);
    }
    simd_finish_pcmpstr(dyn, ninst, dst, control);
}

static void simd_explicit_length(dynarec_rv64_t* dyn, int ninst, int dst, int length, int wide, int lanes, unsigned flag, int flag_shift)
{
    if (wide) {
        SRAI(x5, length, 63);
        XOR(dst, length, x5);
        SUB(dst, dst, x5);
    } else {
        SRAIW(x5, length, 31);
        XOR(dst, length, x5);
        SUBW(dst, dst, x5);
    }
    SLTIU(x5, dst, lanes);
    IFX (flag) {
        SLLI(x1, x5, flag_shift);
        OR(xFlags, xFlags, x1);
    }
}

static void simd_explicit_valid_mask(dynarec_rv64_t* dyn, int ninst, int dst, int indices, int length, int wide, int lanes, unsigned flag, int flag_shift)
{
    simd_explicit_length(dyn, ninst, x4, length, wide, lanes, flag, flag_shift);
    ADDI(x5, x5, -1);
    OR(x4, x4, x5);
    VMSLTU_VX(dst, indices, x4, VECTOR_UNMASKED);
}

void simd_pcmpestr(dynarec_rv64_t* dyn, int ninst, int dst, int left, int right, unsigned control, int wide_lengths)
{
    CLEAR_FLAGS();
    SET_DFNONE();
    int lanes = (control & 1) ? 8 : 16;
    int indices = vpu_get_scratch(dyn);
    int right_valid = vpu_get_scratch(dyn);
    VID_V(indices, VECTOR_UNMASKED);
    if ((control & 0x0c) == 0x08) {
        int left_valid = vpu_get_scratch(dyn);
        simd_explicit_valid_mask(dyn, ninst, left_valid, indices, xRAX, wide_lengths, lanes, X_SF, F_SF);
        simd_explicit_valid_mask(dyn, ninst, right_valid, indices, xRDX, wide_lengths, lanes, X_ZF, F_ZF);
        simd_equal_each_mask(dyn, ninst, left, right, left_valid, right_valid, control);
    } else {
        simd_explicit_length(dyn, ninst, x6, xRAX, wide_lengths, lanes, X_SF, F_SF);
        BNE(x5, xZR, 8);
        ADDI(x6, xZR, lanes);
        simd_explicit_valid_mask(dyn, ninst, right_valid, indices, xRDX, wide_lengths, lanes, X_ZF, F_ZF);
        if ((control & 0x0c) == 0x0c) {
            simd_pcmpstr_ordered_mask(dyn, ninst, left, right, right_valid, indices, lanes, control);
        } else {
            simd_pcmpstr_search_mask(dyn, ninst, left, right, right_valid, control);
        }
    }
    simd_finish_pcmpstr(dyn, ninst, dst, control);
}

void simd_commit(dynarec_rv64_t* dyn, int ninst, int a, unsigned written, unsigned zero)
{
    simd_record_write(dyn, ninst, a, written | zero);
    simd_snapshot(dyn, a);
    simd_cache_t* c = &dyn->e.simd[a];
    c->valid = (c->valid | written) & ~zero;
    c->zero = (c->zero & ~written) | zero;
    c->dirty |= written | zero;
    simd_check(dyn, a);
#if STEP == 0
    if (a < 16 && ninst >= 0 && ninst < dyn->size) dyn->insts[ninst].simd_zero_gen |= (uint64_t)(zero & SIMD_YMM) << (a * 4);
#endif
}

void simd_flush(dynarec_rv64_t* dyn, int ninst, int s1, int a, unsigned regions, int clean)
{
    simd_cache_t* c = &dyn->e.simd[a];
    unsigned dirty = c->dirty & regions;
    unsigned zeros = dirty & c->zero;
    unsigned stored = dirty & ~zeros;
    assert(!(stored & ~c->valid));
    if (a >= 16 && dirty) {
        assert(stored == SIMD_ZMM);
        rvv_set_config(dyn, ninst, s1, VECTOR_SEW64, VECTOR_LMUL1, 8);
        simd_zmm_address(dyn, ninst, s1, a);
        VSE64_V(dyn->e.ssecache[a].reg, s1, VECTOR_UNMASKED, 0);
        if (clean) {
            simd_snapshot(dyn, a);
            c->dirty &= ~regions;
        }
        return;
    }
    if (zeros & SIMD_HI256) {
        simd_zmm_address(dyn, ninst, s1, a);
        for (int off = 0; off < 32; off += 8) SD(xZR, s1, off);
    }
    if (stored & SIMD_HI256) {
        int reg = dyn->e.ssecache[a].reg;
        if (stored == SIMD_ZMM) {
            rvv_set_config(dyn, ninst, s1, VECTOR_SEW64, VECTOR_LMUL1, 4);
            ADDI(s1, xEmu, XMMOFF(a));
            VSE64_V(reg, s1, VECTOR_UNMASKED, 0);
            stored = SIMD_HI256;
        }
        int upper = vpu_get_scratch(dyn);
        rvv_set_config(dyn, ninst, s1, VECTOR_SEW64, VECTOR_LMUL1, 8);
        VSLIDEDOWN_VI(upper, reg, 4, VECTOR_UNMASKED);
        rvv_set_config(dyn, ninst, s1, VECTOR_SEW64, VECTOR_LMUL1, 4);
        simd_zmm_address(dyn, ninst, s1, a);
        VSE64_V(upper, s1, VECTOR_UNMASKED, 0);
        dyn->e.vpu_scratch &= ~(1u << upper);
        stored &= ~SIMD_HI256;
    }
    for (int r = 0; r < 4; ++r) {
        if (!(zeros & (1u << r))) continue;
        int offset = r == 0 ? XMMOFF(a) : r == 1 ? XMMOFF(a) + 4 : r == 2 ? XMMOFF(a) + 8 : YMMOFF(a);
        if (r < 2) {
            SW(xZR, xEmu, offset);
        } else {
            SD(xZR, xEmu, offset);
        }
        if (r == 3) { SD(xZR, xEmu, offset + 8); }
    }
    if (stored) {
        int reg = dyn->e.ssecache[a].reg;
        if (stored == SIMD_YMM && !cpuext.xtheadvector) {
            if (simd_memory_sew(dyn, 16) < 0 || (dyn->rvv.vl << dyn->rvv.sew) != 32)
                rvv_set_config(dyn, ninst, s1, VECTOR_SEW64, VECTOR_LMUL1, 4);
            int sew = dyn->rvv.sew - 1;
            int upper = vpu_get_scratch(dyn);
            ADDI(s1, xEmu, XMMOFF(a));
            VSE_V(reg, s1, sew, VECTOR_UNMASKED, VECTOR_NFIELD1);
            VSLIDEDOWN_VI(upper, reg, 16 >> dyn->rvv.sew, VECTOR_UNMASKED);
            ADDI(s1, xEmu, YMMOFF(a));
            VSE_V(upper, s1, sew, VECTOR_UNMASKED, VECTOR_NFIELD1);
            dyn->e.vpu_scratch &= ~(1u << upper);
        } else if (stored == SIMD_XMM || stored == SIMD_LO32 || stored == SIMD_LO64) {
            unsigned bytes = stored == SIMD_LO32 ? 4 : stored == SIMD_LO64 ? 8 : 16;
            int sew = simd_memory_sew(dyn, bytes);
            if (sew < 0 && stored != SIMD_XMM && simd_can_mask_e32(dyn, bytes) && dyn->rvv.vl != bytes / 4) {
                simd_mask(dyn, ninst, s1, stored, bytes);
                ADDI(s1, xEmu, XMMOFF(a));
                VSE32_V(reg, s1, VECTOR_MASKED, VECTOR_NFIELD1);
            } else {
                if (sew < 0) {
                    sew = bytes == 4 ? VECTOR_SEW32 : bytes == 8 ? VECTOR_SEW64 : VECTOR_SEW8;
                    rvv_set_config(dyn, ninst, s1, sew, VECTOR_LMUL1, bytes >> sew);
                }
                ADDI(s1, xEmu, XMMOFF(a));
                VSE_V(reg, s1, sew, VECTOR_UNMASKED, VECTOR_NFIELD1);
            }
        } else {
            unsigned bytes = stored & SIMD_HI128 ? 32 : 16;
            rvv_set_config(dyn, ninst, s1, VECTOR_SEW32, VECTOR_LMUL1, bytes / 4);
            if (stored & SIMD_XMM) {
                simd_mask(dyn, ninst, s1, stored & SIMD_XMM, bytes);
                ADDI(s1, xEmu, XMMOFF(a));
                VSE32_V(reg, s1, VECTOR_MASKED, VECTOR_NFIELD1);
            }
            if (stored & SIMD_HI128) {
                simd_mask(dyn, ninst, s1, SIMD_HI128, bytes);
                ADDI(s1, xEmu, XMMOFF(a));
                VSE32_V(reg, s1, VECTOR_MASKED, VECTOR_NFIELD1);
            }
        }
    }
    if (clean && dirty) {
        simd_snapshot(dyn, a);
        c->dirty &= ~regions;
    }
    simd_check(dyn, a);
}

int simd_get_reg(dynarec_rv64_t* dyn, int ninst, int s1, int a, int forwrite, int sew)
{
    return simd_get(dyn, ninst, s1, a, 16, sew, forwrite);
}

int simd_get_reg_empty(dynarec_rv64_t* dyn, int ninst, int s1, int a)
{
    int reg = simd_allocate(dyn, ninst, s1, a);
    simd_commit(dyn, ninst, a, SIMD_XMM, 0);
    return reg;
}

void simd_forget_reg(dynarec_rv64_t* dyn, int ninst, int s1, int a)
{
    simd_snapshot(dyn, a);
    simd_flush(dyn, ninst, s1, a, SIMD_ZMM, 1);
    dyn->e.simd[a] = (simd_cache_t) { 0 };
    if (dyn->e.ssecache[a].v != -1) {
        extcache_free_reg(dyn, dyn->e.ssecache[a].reg);
        dyn->e.ssecache[a].v = -1;
    }
}

// Low guest registers retain their existing v16-v31 mapping. The high bank
// borrows the shared extcache slots for v8-v15 in an EVEX run.
int simd_acquire_zmm(dynarec_rv64_t* dyn, int ninst, int a, uint32_t* pins, int read, int write)
{
#if STEP == 0
    dyn->simd_used = 1;
    if (read) dyn->insts[ninst].zmm_read |= 1u << a;
    if (write) dyn->insts[ninst].zmm_defs |= 1u << a;
#endif
    int reg;
    if (a < 16) {
        reg = simd_allocate(dyn, ninst, x7, a);
    } else if (dyn->e.ssecache[a].v != -1) {
        reg = dyn->e.ssecache[a].reg;
    } else {
        int slot = -1;
        for (int i = 0; i < 8; ++i) {
            int idx = EMM0 + ((a + i) & 7);
            if (!dyn->e.extcache[idx].v) { slot = idx; break; }
        }
        if (slot < 0) {
            for (int i = 0; i < 8; ++i) {
                int idx = EMM0 + ((a + i) & 7);
                if (*pins & (1u << EXTREG(idx))) continue;
                if (dyn->e.extcache[idx].t != EXT_CACHE_SIMD) continue;
                slot = idx;
                simd_forget_reg(dyn, ninst, x7, dyn->e.extcache[idx].n);
                break;
            }
        }
        assert(slot >= 0);
        reg = EXTREG(slot);
        simd_snapshot(dyn, a);
        dyn->e.extcache[slot].t = EXT_CACHE_SIMD;
        dyn->e.extcache[slot].n = a;
        dyn->e.news |= 1u << slot;
        dyn->e.fpuused[slot] = 1;
        dyn->e.ssecache[a].v = 0;
        dyn->e.ssecache[a].reg = reg;
        dyn->e.ssecache[a].vector = 1;
    }
    if (read) simd_materialize(dyn, ninst, x7, a, SIMD_ZMM);
    if (write) simd_commit(dyn, ninst, a, SIMD_ZMM, 0);
    *pins |= 1u << reg;
    return reg;
}

// Stop a dirty run at the producing instruction. The fault metadata for
// its successor can then use backing state even if slots are repurposed.
void simd_finish_zmms(dynarec_rv64_t* dyn, int ninst)
{
#if STEP > 0
    if (ninst + 1 < dyn->size && !BOX64ENV(dynarec_test) && !BOX64ENV(dynarec_trace)) {
        const instruction_rv64_t* next = &dyn->insts[ninst + 1];
        int target = next->x64.jmp_insts;
        int supported_edge = !next->x64.jmp || (target >= 0 && dyn->insts[target].zmm_entry);
        if (next->zmm_entry || (supported_edge && next->zmm_live_in && !next->simd_entry && !(next->x64.barrier & BARRIER_FLOAT) &&
            next->pred_sz == 1 && next->pred[0] == ninst)) return;
    }
#endif
    for (int a = 0; a < 32; ++a)
        if (dyn->e.simd[a].dirty & SIMD_HI256) simd_flush(dyn, ninst, x7, a, SIMD_ZMM, 1);
}

void simd_forget_high_zmms(dynarec_rv64_t* dyn, int ninst, int s1)
{
    for (int i = EMM0; i < EMM0 + 8; ++i)
        if (dyn->e.extcache[i].t == EXT_CACHE_SIMD) simd_forget_reg(dyn, ninst, s1, dyn->e.extcache[i].n);
}

void simd_forget_zmms(dynarec_rv64_t* dyn, int ninst, int s1)
{
    simd_forget_high_zmms(dyn, ninst, s1);
    for (int a = 0; a < 16; ++a) {
        const simd_cache_t* c = &dyn->e.simd[a];
        if ((c->valid | c->zero | c->dirty) & SIMD_HI256) simd_forget_reg(dyn, ninst, s1, a);
    }
}

void simd_purge_low(dynarec_rv64_t* dyn, int ninst, int s1)
{
    for (int a = 0; a < 8; ++a) {
        if (dyn->e.ssecache[a].v != -1 && !dyn->e.ssecache[a].vector)
            simd_forget_fp_reg(dyn, ninst, s1, a);
        else
            simd_forget_reg(dyn, ninst, s1, a);
    }
}

static unsigned simd_flush_zero_uppers(dynarec_rv64_t* dyn, int ninst, int s1, int s2)
{
    if (cpuext.vlen < 32 || cpuext.xtheadvector) return 0;

    unsigned zeros = 0;
    for (int a = 0; a < 16; ++a)
        if (dyn->e.simd[a].dirty & dyn->e.simd[a].zero & SIMD_HI128) zeros |= 1u << a;

    unsigned used = dyn->e.vpu_scratch;
    for (int i = EMM0; i < EMM0 + 8; ++i)
        if (dyn->e.extcache[i].t == EXT_CACHE_SIMD) used |= 1u << EXTREG(i);
    for (int a = 0; a < 8; ++a)
        if (dyn->e.mmxcache[a].v != -1 && dyn->e.mmxcache[a].vector) used |= 1u << dyn->e.mmxcache[a].reg;

    unsigned flushed = 0;
    while (zeros) {
        int first = __builtin_ctz(zeros);
        int count = __builtin_ctz(~(zeros >> first));
        unsigned run = ((1u << count) - 1) << first;
        zeros &= ~run;
        if (count < 4) continue;

        int lmul = VECTOR_LMUL1, group = 1;
        while ((cpuext.vlen / 8) * group < count && group < 8) {
            lmul++;
            group *= 2;
        }
        if ((cpuext.vlen / 8) * group < count) continue;
        if (2 * group > 8) continue;

        unsigned need = (1u << (2 * group)) - 1;
        int reg = -1;
        for (int base = group; base + 2 * group <= 16; base += group)
            if (!(used & (need << base))) { reg = base; break; }
        if (reg < 0) continue;

        rvv_set_config(dyn, ninst, s1, VECTOR_SEW64, lmul, count);
        VMV_V_I(reg, 0);
        VMV_V_I(reg + group, 0);
        MOV32w(s2, sizeof(avx_regs_t));
        ADDI(s1, xEmu, YMMOFF(first));
        VSSE64_V(reg, s2, s1, VECTOR_UNMASKED, VECTOR_NFIELD2);
        flushed |= run;
    }
    return flushed;
}

void simd_purge(dynarec_rv64_t* dyn, int ninst, int next, int s1, int s2)
{
    if (next) {
        for (int a = 16; a < 32; ++a) simd_flush(dyn, ninst, s1, a, SIMD_ZMM, 0);
    } else {
        simd_forget_high_zmms(dyn, ninst, s1);
    }
    unsigned flushed = simd_flush_zero_uppers(dyn, ninst, s1, s2);
    for (int a = 0; a < 16; ++a) {
        if (dyn->e.ssecache[a].v != -1 && !dyn->e.ssecache[a].vector) {
            if (dyn->e.ssecache[a].single) {
                FSW(dyn->e.ssecache[a].reg, xEmu, XMMOFF(a));
            } else {
                FSD(dyn->e.ssecache[a].reg, xEmu, XMMOFF(a));
            }
        }
        simd_flush(dyn, ninst, s1, a, flushed & (1u << a) ? SIMD_ZMM & ~SIMD_HI128 : SIMD_ZMM, !next);
        if (!next) {
            simd_snapshot(dyn, a);
            if (dyn->e.ssecache[a].v != -1) extcache_free_reg(dyn, dyn->e.ssecache[a].reg);
            dyn->e.ssecache[a].v = -1;
            dyn->e.simd[a] = (simd_cache_t) { 0 };
        }
    }
}

void simd_reflect(dynarec_rv64_t* dyn, int ninst, int s1, int s2) { simd_purge(dyn, ninst, 1, s1, s2); }

void simd_reflect_fp_reg(dynarec_rv64_t* dyn, int ninst, int s1, int a)
{
    if (dyn->e.ssecache[a].v != -1 && !dyn->e.ssecache[a].vector) {
        if (dyn->e.ssecache[a].single) {
            FSW(dyn->e.ssecache[a].reg, xEmu, XMMOFF(a));
        } else {
            FSD(dyn->e.ssecache[a].reg, xEmu, XMMOFF(a));
        }
    }
    simd_flush(dyn, ninst, s1, a, SIMD_ZMM, 0);
}

static void simd_discard(dynarec_rv64_t* dyn, int a, unsigned regions)
{
    simd_cache_t* c = &dyn->e.simd[a];
    if (!((c->valid | c->zero | c->dirty) & regions)) return;
    simd_snapshot(dyn, a);
    c->valid &= ~regions;
    c->zero &= ~regions;
    c->dirty &= ~regions;
    if (!c->valid && dyn->e.ssecache[a].v != -1 && dyn->e.ssecache[a].vector) {
        extcache_free_reg(dyn, dyn->e.ssecache[a].reg);
        dyn->e.ssecache[a].v = -1;
    }
    simd_check(dyn, a);
}

void simd_discard_zmm_upper(dynarec_rv64_t* dyn, int a)
{
    simd_discard(dyn, a, SIMD_HI256);
}

// Canonical slots make the same architectural value addressable from every
// predecessor. Only displaced or unwanted dirty values need backing storage.
static void simd_align_zmms(dynarec_rv64_t* dyn, int ninst, int s1, uint32_t keep, uint32_t carry, int first, int emit)
{
    for (int a = first; a < 32; ++a) {
        sse_cache_t* slot = &dyn->e.ssecache[a];
        if (slot->v == -1 || !slot->vector) continue;
        if (a < 16 && !(dyn->e.simd[a].valid & SIMD_HI256)) continue;
        if ((keep & (1u << a)) && (a < 16 || slot->reg == 8 + (a & 7))) continue;
        if (emit) simd_forget_reg(dyn, ninst, s1, a);
        else {
            extcache_free_reg(dyn, slot->reg);
            slot->v = -1;
            dyn->e.simd[a] = (simd_cache_t){0};
        }
    }
    for (uint32_t mask = keep; mask; mask &= mask - 1) {
        int a = __builtin_ctz(mask);
        int idx = a < 16 ? XMM0 + a : EMM0 + (a & 7);
        if (emit && a < 16) simd_allocate(dyn, ninst, s1, a);
        if (emit) simd_snapshot(dyn, a);
        if (dyn->e.ssecache[a].v == -1 || !emit) {
            if (emit) {
                assert(!dyn->e.extcache[idx].v);
                dyn->e.news |= 1u << idx;
            }
            dyn->e.fpuused[idx] = 1;
            dyn->e.extcache[idx].t = EXT_CACHE_SIMD;
            dyn->e.extcache[idx].n = a;
            dyn->e.ssecache[a].v = 0;
            dyn->e.ssecache[a].reg = EXTREG(idx);
            dyn->e.ssecache[a].vector = 1;
        }
        int dirty = (carry & (1u << a)) != 0;
        if (emit) {
            simd_materialize(dyn, ninst, s1, a, SIMD_ZMM);
            if (!dirty) simd_flush(dyn, ninst, s1, a, SIMD_ZMM, 1);
        }
        dyn->e.simd[a] = (simd_cache_t){.valid = SIMD_ZMM, .dirty = dirty ? SIMD_ZMM : 0};
    }
}

void simd_prepare_entry(dynarec_rv64_t* dyn, int entry, int emit)
{
    int ninst = emit && entry ? entry - 1 : entry;
    if (entry < 0 || entry >= dyn->size || (dyn->insts[entry].x64.barrier & BARRIER_FLOAT)) return;
    instruction_rv64_t* inst = &dyn->insts[entry];
    if (!inst->simd_entry) return;
    int s1 = x1;
    if (inst->nat_flags_live & (1u << s1)) s1 = x2;
    if (inst->nat_flags_live & (1u << s1)) s1 = x3;
    assert(!(inst->nat_flags_live & (1u << s1)));
    if (!emit && inst->simd_kill)
        for (int a = 0; a < 16; ++a)
            simd_discard(dyn, a, (inst->simd_kill >> (a * 4)) & SIMD_YMM);
    uint64_t keep = inst->simd_zero_in;
    for (int a = 0; a < 16; ++a, keep >>= 4) {
        simd_cache_t* c = &dyn->e.simd[a];
        unsigned drop = c->zero & ~keep;
        if (!drop) continue;
        unsigned memory = drop & ~c->valid;
        if (emit) simd_flush(dyn, ninst, s1, a, memory, 1);
        simd_snapshot(dyn, a);
        c->dirty &= ~memory;
        c->zero &= ~drop;
    }
    uint64_t preload = inst->simd_live | inst->simd_carry;
    int fpu_scratch = dyn->e.fpu_scratch;
    uint16_t vector_scratch = dyn->e.vpu_scratch;
    dyn->e.fpu_scratch = 0;
    dyn->e.vpu_scratch = 0;
    for (int size = 32; preload && size >= 4; size >>= 1) {
        for (int a = 0; a < 16; ++a) {
            unsigned need = (preload >> (a * 4)) & SIMD_YMM;
            if (!need) continue;
            unsigned bytes = need & SIMD_HI128 ? 32 : need & SIMD_HI64 ? 16 : need & SIMD_HI32 ? 8 : 4;
            if (bytes != size) continue;
            preload &= ~((uint64_t)SIMD_YMM << (a * 4));
            simd_cache_t* c = &dyn->e.simd[a];
            unsigned resident = need & ~c->zero;
            if (emit) {
                simd_allocate(dyn, ninst, s1, a);
                simd_materialize(dyn, ninst, s1, a, resident);
            } else {
                int reg = VREG(a), idx = EXTIDX(reg);
                dyn->e.ssecache[a].v = 0;
                dyn->e.ssecache[a].reg = reg;
                dyn->e.ssecache[a].vector = 1;
                dyn->e.extcache[idx].t = EXT_CACHE_SIMD;
                dyn->e.extcache[idx].n = a;
                dyn->e.fpuused[idx] = 1;
                c->valid |= resident;
            }
            c->dirty |= ((inst->simd_carry >> (a * 4)) & SIMD_YMM) & (c->valid | c->zero);
            simd_check(dyn, a);
        }
    }
    if (inst->zmm_entry) simd_align_zmms(dyn, ninst, s1, inst->zmm_entry, inst->zmm_carry, 0, emit);
    dyn->e.fpu_scratch = fpu_scratch;
    dyn->e.vpu_scratch = vector_scratch;
    if (emit && inst->rvv_entry_config.vl)
        rvv_set_config(dyn, ninst, s1, inst->rvv_entry_config.sew, inst->rvv_entry_config.lmul, inst->rvv_entry_config.vl);
    else
        dyn->rvv = inst->rvv_entry_config;
}

void simd_transform(dynarec_rv64_t* dyn, int ninst, int s1, const extcache_t* target)
{
    int target_inst = dyn->insts[ninst].x64.jmp_insts;
    uint32_t high = dyn->insts[target_inst].zmm_entry & 0xffff0000u;
    if (high) simd_align_zmms(dyn, ninst, s1, high, dyn->insts[target_inst].zmm_carry, 16, 1);
    else simd_forget_high_zmms(dyn, ninst, s1);
    for (int a = 0; a < 16; ++a) {
        const sse_cache_t* dst = &target->ssecache[a];
        const simd_cache_t* want = &target->simd[a];
        sse_cache_t* src = &dyn->e.ssecache[a];
        int join = dyn->insts[ninst].x64.jmp_insts;
        if (join >= 0) simd_discard(dyn, a, (dyn->insts[join].simd_kill >> (a * 4)) & SIMD_YMM);
        unsigned proven = join >= 0 ? (dyn->insts[join].simd_zero_in >> (a * 4)) & SIMD_YMM : 0;
        assert(!(want->zero & ~(dyn->e.simd[a].zero | proven)));
        if (dst->v != -1 && dst->vector) {
            simd_allocate(dyn, ninst, s1, a);
            simd_flush(dyn, ninst, s1, a, SIMD_ZMM & ~want->dirty, 1);
            simd_materialize(dyn, ninst, s1, a, want->valid);
        } else {
            if (src->v != -1 && src->vector)
                simd_forget_reg(dyn, ninst, s1, a);
            else
                simd_flush(dyn, ninst, s1, a, SIMD_YMM, 1);
            if (dst->v != -1)
                simd_get_fp_reg(dyn, ninst, s1, a, dst->single);
            else if (src->v != -1)
                simd_forget_fp_reg(dyn, ninst, s1, a);
        }
        dyn->e.simd[a] = *want;
    }
}

void simd_flush_upper(dynarec_rv64_t* dyn, int ninst, int s1, int a)
{
    simd_flush(dyn, ninst, s1, a, SIMD_HI128, 1);
    simd_snapshot(dyn, a);
    dyn->e.simd[a].valid &= ~SIMD_HI128;
    dyn->e.simd[a].zero &= ~SIMD_HI128;
}

void simd_sync_upper(dynarec_rv64_t* dyn, int ninst, int s1, int next)
{
    simd_record_opaque(dyn, ninst);
    for (int a = 0; a < 16; ++a) {
        simd_flush(dyn, ninst, s1, a, SIMD_HI128, !next);
        if (!next) {
            simd_snapshot(dyn, a);
            dyn->e.simd[a].valid &= ~SIMD_HI128;
            dyn->e.simd[a].zero &= ~SIMD_HI128;
        }
    }
}

void simd_set_width(dynarec_rv64_t* dyn, int ninst, int s1, int sew, int width)
{
    rvv_note_requirement(dyn, ninst, sew, VECTOR_LMUL1, width >> sew);
    dyn->vector_eew = rvv_set_config(dyn, ninst, s1, sew, VECTOR_LMUL1, width >> sew);
}

void simd_cvtps2dq(dynarec_rv64_t* dyn, int ninst, int dst, int src, int truncate)
{
    int j64;
    MAYUSE(j64);
    const int strict = !BOX64ENV(dynarec_fastround);
    FSFLAGSI(0);
    if (truncate && !cpuext.xtheadvector) {
        VFCVT_RTZ_X_F_V(dst, src, VECTOR_UNMASKED);
    } else if (truncate) {
        ADDI(x4, xZR, RD_RTZ);
        FSRM(x4, x4);
        VFCVT_X_F_V(dst, src, VECTOR_UNMASKED);
        FSRM(xZR, x4);
    } else {
        VFCVT_X_F_V(dst, src, VECTOR_UNMASKED);
    }

    if (cpuext.xtheadvector) {
        MOV32w(x4, 0x7fffffff);
        VMSEQ_VX(VMASK, dst, x4, VECTOR_UNMASKED);
        MOV32w(x4, 0x80000000);
        VMERGE_VXM(dst, dst, x4);
        if (strict) {
            FRFLAGS(x5);
            ANDI(x5, x5, (1 << FR_NV) | (1 << FR_OF));
            BEQ_MARK(x5, xZR);
            emit_mxcsr_raise_invalid(x4);
            MARK;
            FRFLAGS(x5);
            ANDI(x5, x5, 1 << FR_NX);
            BEQ_MARK2(x5, xZR);
            emit_mxcsr_raise_precision(x4);
            MARK2;
        }
        return;
    }

    FRFLAGS(x5);
    ANDI(x5, x5, (1 << FR_NV) | (1 << FR_OF) | (1 << FR_NX));
    BEQ_MARK2(x5, xZR);
    ANDI(x6, x5, (1 << FR_NV) | (1 << FR_OF));
    if (strict) {
        BEQZ_MARK(x6);
    } else {
        BEQ_MARK2(x6, xZR);
    }
    MOV32w(x4, 0x7fffffff);
    VMSEQ_VX(VMASK, dst, x4, VECTOR_UNMASKED);
    VADD_VI(dst, dst, 1, VECTOR_MASKED);
    MARK;
    if (strict) {
        SNEZ(x6, x6);
        ANDI(x5, x5, 1 << FR_NX);
        SLLI(x5, x5, 5 - FR_NX);
        OR(x5, x5, x6);
        LW(x4, xEmu, offsetof(x64emu_t, mxcsr));
        OR(x4, x4, x5);
        SW(x4, xEmu, offsetof(x64emu_t, mxcsr));
    }
    MARK2;
}

void simd_load_reg(dynarec_rv64_t* dyn, int ninst, int s1, int vreg, int a, int width, int sew)
{
    int reg = simd_get(dyn, ninst, s1, a, width, sew, 0);
    if (reg != vreg) { VMV_V_V(vreg, reg); }
}

void simd_store_reg(dynarec_rv64_t* dyn, int ninst, int s1, int vreg, int a, int width, int sew)
{
    int reg = simd_allocate(dyn, ninst, s1, a);
    if (reg != vreg) {
        simd_set_width(dyn, ninst, s1, sew, width);
        VMV_V_V(reg, vreg);
    }
    simd_commit(dyn, ninst, a, simd_regions(width), width == 16 ? SIMD_HI128 : 0);
}

int rvv_set_config(dynarec_rv64_t* dyn, int ninst, int s1, int sew, int lmul, unsigned vl)
{
    assert(sew <= VECTOR_SEW64 && vl && vl <= 65535);
#if STEP == 0
    dyn->simd_used = 1;
#endif
    rvv_config_t next = { .bits = 0 };
    next.sew = sew;
    next.lmul = lmul;
    next.vl = vl;
    if (dyn->rvv.bits != next.bits) {
        unsigned type = (sew << (3 - !!cpuext.xtheadvector)) | lmul;
        int grouping = lmul < 4 ? lmul : lmul - 8;
        unsigned capacity = (cpuext.vlen >> sew);
        capacity = grouping >= 0 ? capacity << grouping : capacity >> -grouping;
        if (vl == capacity) {
            VSETVLI(s1, xZR, type);
        } else if (vl <= 31 && !cpuext.xtheadvector) {
            VSETIVLI(xZR, vl, type);
        } else {
            MOV32w(s1, vl);
            VSETVLI(xZR, s1, type);
        }
    }
    dyn->rvv = next;
    return sew;
}

static int rvv_branch_scratch(dynarec_rv64_t* dyn, int ninst, int condition_reg)
{
    instruction_rv64_t* inst = &dyn->insts[ninst];
    uint32_t live = inst->nat_flags_live;
    if (!inst->nat_flags_fusion && condition_reg >= 0 && condition_reg < 32) live |= 1u << condition_reg;
    if (inst->nat_flags_fusion) {
        if (inst->nat_flags_op1 < 32) live |= 1u << inst->nat_flags_op1;
        if (inst->nat_flags_op2 < 32) live |= 1u << inst->nat_flags_op2;
    }

    const uint8_t scratch[] = { x1, x2, x3, x4, x5 };
    for (unsigned i = 0; i < sizeof(scratch) / sizeof(scratch[0]); ++i)
        if (!(live & (1u << scratch[i]))) return scratch[i];
    assert(0 && "no dead GPR available for RVV branch setup");
    return x1;
}

void rvv_prepare_branch(dynarec_rv64_t* dyn, int ninst, int condition_reg)
{
    int target = dyn->insts[ninst].x64.jmp_insts;
    if (STEP < 2 || !dyn->insts[ninst].x64.jmp_cond || target < 0 || ninst + 1 >= dyn->size) return;

    rvv_config_t taken = dyn->insts[target].rvv_entry;
    rvv_config_t fallthrough = dyn->insts[ninst + 1].rvv_entry;
    if (!taken.vl || taken.bits != fallthrough.bits || dyn->rvv.bits == taken.bits) return;
    if (fpuCacheNeedsTransform(dyn, ninst)) return;

    int scratch = rvv_branch_scratch(dyn, ninst, condition_reg);
    rvv_set_config(dyn, ninst, scratch, taken.sew, taken.lmul, taken.vl);
}

int rvv_set_vl_for_width(dynarec_rv64_t* dyn, int ninst, int s1, int sew, int lmul, unsigned bytes)
{
    int fixed = sew != VECTOR_SEWANY;
    if (sew == VECTOR_SEWANY) sew = dyn->rvv.vl && dyn->rvv.lmul == lmul && (dyn->rvv.vl << dyn->rvv.sew) == bytes ? dyn->rvv.sew : VECTOR_SEW8;
    if (fixed) rvv_note_requirement(dyn, ninst, sew, lmul, bytes >> sew);
    return rvv_set_config(dyn, ninst, s1, sew, lmul, bytes >> sew);
}

void rvv_mask(dynarec_rv64_t* dyn, int ninst, int vreg, uint64_t imm, int s1)
{
    rvv_config_t saved = dyn->rvv;
    assert(saved.vl);
    unsigned bits = saved.vl < 64 ? saved.vl : 64;
    if (bits < 64) imm &= (1ULL << bits) - 1;
    if (cpuext.xtheadvector) {
        int grouping = saved.lmul < 4 ? saved.lmul : saved.lmul - 8;
        unsigned mlen = 8u << saved.sew;
        mlen = grouping >= 0 ? mlen >> grouping : mlen << -grouping;
        uint64_t low = 0, high = 0;
        for (unsigned i = 0; i < bits && i * mlen < 128; ++i) {
            if (!(imm & (1ULL << i))) continue;
            unsigned bit = i * mlen;
            if (bit < 64)
                low |= 1ULL << bit;
            else
                high |= 1ULL << (bit - 64);
        }
        rvv_set_config(dyn, ninst, s1, VECTOR_SEW64, VECTOR_LMUL1, 2);
        int temp = vpu_get_scratch(dyn);
        MOV64x(s1, high);
        VMV_S_X(temp, s1);
        MOV64x(s1, low);
        VSLIDE1UP_VX(vreg, temp, s1, VECTOR_UNMASKED);
        rvv_set_config(dyn, ninst, s1, saved.sew, saved.lmul, saved.vl);
    } else {
        int wrap = bits > (8u << saved.sew);
        if (wrap) rvv_set_config(dyn, ninst, s1, VECTOR_SEW64, VECTOR_LMUL1, 1);
        MOV64x(s1, imm);
        VMV_S_X(vreg, s1);
        if (wrap) rvv_set_config(dyn, ninst, s1, saved.sew, saved.lmul, saved.vl);
    }
}
