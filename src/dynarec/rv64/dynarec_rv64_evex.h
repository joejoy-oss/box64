// SPDX-License-Identifier: MIT
// RV64 DynaRec RVV 1.0 (VLEN=512, LMUL=1) translator for EVEX (AVX-512F/BW/DQ/VL).
// Features:
//  - 12-slot ZMM register cache (v16..v27) with LRU eviction. Published
//    values can stay cached across side-effect-free integer operations.
//  - Cross-instruction VSETIVLI/VSETVLI elision via dyn->evex_vl_cfg.
//  - Full 128/256/512-bit VL support with exact AVX-512 upper-bit zeroing.
//  - Register-form masked {k}/{z} translation via RVV v0 + vmerge.vvm.
//  - Native RVV 1.0 translation for vector moves, FP/int arithmetic, bitwise,
//    sqrt, integer mul/min/max, broadcasts (reg/mem/GPR), blends, and FP FMA.
#ifndef _DYNAREC_RV64_EVEX_H_
#define _DYNAREC_RV64_EVEX_H_

static inline int evex_rv64_sew(int esz)
{
    return (esz == 1) ? VECTOR_SEW8 : (esz == 2) ? VECTOR_SEW16 : (esz == 4) ? VECTOR_SEW32 : VECTOR_SEW64;
}

// Emit VSETIVLI (vl <= 31) or VSETVLI (vl == 32/64) only when (vl, sew) changes.
// Uses x6 as scratch when vl > 31 so x3/x4/x5 remain untouched.
static inline void evex_rv64_set_vl(dynarec_rv64_t* dyn, int ninst, int vl, int sew)
{
    int16_t cfg = (int16_t)((vl << 4) | sew);
    if (dyn->evex_vl_cfg != cfg) {
        if (vl <= 31) {
            VSETIVLI(xZR, vl, (sew << 3) | VECTOR_LMUL1);
        } else {
            ADDI(x6, xZR, vl);
            VSETVLI(xZR, x6, (sew << 3) | VECTOR_LMUL1);
        }
        dyn->evex_vl_cfg = cfg;
    }
}

// Compute 64-bit effective address with EVEX compressed disp8 * disp8_scale into `ed` (scratch x3).
static uintptr_t evex_rv64_geted_imm(dynarec_rv64_t* dyn, uintptr_t addr, int ninst,
                                     rex_t rex, uint8_t nextop, int ed, int disp8_scale, int imm_bytes)
{
    // A guest memory fault can expose the vector state from earlier instructions.
    evex_zmm_flush(dyn, ninst, 1);
    uint8_t mod = nextop >> 6;
    uint8_t m = nextop & 7;
    int64_t disp = 0;

    if (m == 4) {
        uint8_t sib = F8;
        uint8_t sibbase = sib & 7;
        uint8_t sibidx  = ((sib >> 3) & 7) + (rex.x << 3);
        uint8_t scale   = sib >> 6;
        if (sibbase == 5 && mod == 0) {
            disp = (int64_t)F32S;
            MOV64x(ed, disp);
        } else {
            MV(ed, TO_NAT(sibbase + (rex.b << 3)));
        }
        if (sibidx != 4) {
            int idx_reg = TO_NAT(sibidx);
            if (scale == 0) {
                ADD(ed, ed, idx_reg);
            } else {
                SLLI(x4, idx_reg, scale);
                ADD(ed, ed, x4);
            }
        }
        if (mod == 1)      disp = (int64_t)F8S * disp8_scale;
        else if (mod == 2) disp = (int64_t)F32S;
        else               disp = 0;
        if (disp) {
            if (disp >= -2048 && disp <= 2047) {
                ADDI(ed, ed, disp);
            } else {
                MOV64x(x4, disp);
                ADD(ed, ed, x4);
            }
        }
    } else if (mod == 0 && m == 5) {
        int32_t d32 = F32S;
        MOV64x(ed, (int64_t)addr + (int64_t)imm_bytes + (int64_t)d32);
    } else {
        MV(ed, TO_NAT(m + (rex.b << 3)));
        if (mod == 1)      disp = (int64_t)F8S * disp8_scale;
        else if (mod == 2) disp = (int64_t)F32S;
        if (disp) {
            if (disp >= -2048 && disp <= 2047) {
                ADDI(ed, ed, disp);
            } else {
                MOV64x(x4, disp);
                ADD(ed, ed, x4);
            }
        }
    }
    return addr;
}

static inline uintptr_t evex_rv64_geted(dynarec_rv64_t* dyn, uintptr_t addr, int ninst,
                                        rex_t rex, uint8_t nextop, int ed, int disp8_scale)
{
    return evex_rv64_geted_imm(dyn, addr, ninst, rex, nextop, ed, disp8_scale, 0);
}

// Raw memory load/store of ZMM `n` (0..31) between x64emu_t and RVV reg `vr`.
static void evex_rv64_raw_load_zmm(dynarec_rv64_t* dyn, int ninst, int n, int vd, int vtmp)
{
    if (n >= 16) {
        evex_rv64_set_vl(dyn, ninst, 8, VECTOR_SEW64);
        MOV64x(x5, offsetof(x64emu_t, zmm_ext) + (size_t)(n - 16) * 64);
        ADD(x5, xEmu, x5);
        VLE64_V(vd, x5, VECTOR_UNMASKED, 0);
    } else {
        evex_rv64_set_vl(dyn, ninst, 4, VECTOR_SEW64);
        MOV64x(x5, offsetof(x64emu_t, ymm256) + (size_t)n * 32);
        ADD(x5, xEmu, x5);
        VLE64_V(vd, x5, VECTOR_UNMASKED, 0);
        MOV64x(x5, offsetof(x64emu_t, zmm_hi) + (size_t)n * 32);
        ADD(x5, xEmu, x5);
        VLE64_V(vtmp, x5, VECTOR_UNMASKED, 0);
        evex_rv64_set_vl(dyn, ninst, 8, VECTOR_SEW64);
        VSLIDEUP_VI(vd, vtmp, 4, VECTOR_UNMASKED);
    }
}

static void evex_rv64_raw_store_zmm(dynarec_rv64_t* dyn, int ninst, int n, int vs, int vtmp)
{
    if (n >= 16) {
        evex_rv64_set_vl(dyn, ninst, 8, VECTOR_SEW64);
        MOV64x(x5, offsetof(x64emu_t, zmm_ext) + (size_t)(n - 16) * 64);
        ADD(x5, xEmu, x5);
        VSE64_V(vs, x5, VECTOR_UNMASKED, 0);
    } else {
        evex_rv64_set_vl(dyn, ninst, 4, VECTOR_SEW64);
        MOV64x(x5, offsetof(x64emu_t, ymm256) + (size_t)n * 32);
        ADD(x5, xEmu, x5);
        VSE64_V(vs, x5, VECTOR_UNMASKED, 0);
        evex_rv64_set_vl(dyn, ninst, 8, VECTOR_SEW64);
        VSLIDEDOWN_VI(vtmp, vs, 4, VECTOR_UNMASKED);
        evex_rv64_set_vl(dyn, ninst, 4, VECTOR_SEW64);
        MOV64x(x5, offsetof(x64emu_t, zmm_hi) + (size_t)n * 32);
        ADD(x5, xEmu, x5);
        VSE64_V(vtmp, x5, VECTOR_UNMASKED, 0);
    }
}

// Publish the completed instruction for signal handlers and keep its mapping.
static inline void evex_zmm_publish(dynarec_rv64_t* dyn, int ninst)
{
    for (int i = 0; i < 12; ++i) {
        if (!dyn->evex_zmm_dirty[i]) continue;
        evex_rv64_raw_store_zmm(dyn, ninst, dyn->evex_zmm_slot[i], 16 + i, 4);
        dyn->evex_zmm_dirty[i] = 0;
    }
}

// Initialize the 12-slot ZMM cache on entry to an EVEX run.
static inline void evex_zmm_cache_enter(dynarec_rv64_t* dyn, int ninst)
{
#if STEP == 0
    // Legacy SIMD dataflow must not preload into the EVEX vector slots.
    dyn->insts[ninst].simd_opaque = 1;
#endif
    if (!dyn->evex_zmm_active) {
        BARRIER(BARRIER_FLOAT);
        for (int i = 0; i < 12; ++i) {
            dyn->evex_zmm_slot[i] = -1;
            dyn->evex_zmm_dirty[i] = 0;
            dyn->evex_zmm_age[i] = 0;
        }
        dyn->evex_zmm_active = 1;
        dyn->evex_vl_cfg = -1;
    }
}

// Acquire an RVV register (v16..v27) caching ZMM `z` (0..31).
static int evex_zmm_acquire(dynarec_rv64_t* dyn, int ninst, int z,
                            uint32_t* pin_mask, int load_if_miss, int mark_dirty)
{
    for (int i = 0; i < 12; ++i)
        if (dyn->evex_zmm_slot[i] >= 0 && dyn->evex_zmm_age[i] < 250)
            dyn->evex_zmm_age[i]++;

    for (int i = 0; i < 12; ++i) {
        if (dyn->evex_zmm_slot[i] == z) {
            dyn->evex_zmm_age[i] = 0;
            if (mark_dirty) dyn->evex_zmm_dirty[i] = 1;
            *pin_mask |= (1U << i);
            return 16 + i;
        }
    }

    int victim = -1;
    for (int i = 0; i < 12; ++i) {
        if (dyn->evex_zmm_slot[i] < 0 && !(*pin_mask & (1U << i))) {
            victim = i;
            break;
        }
    }
    if (victim < 0) {
        int best_age = -1;
        for (int i = 0; i < 12; ++i) {
            if (*pin_mask & (1U << i)) continue;
            int score = (int)dyn->evex_zmm_age[i] * 2 + (dyn->evex_zmm_dirty[i] ? 0 : 1);
            if (score > best_age) {
                best_age = score;
                victim = i;
            }
        }
        if (dyn->evex_zmm_dirty[victim]) {
            evex_rv64_raw_store_zmm(dyn, ninst, dyn->evex_zmm_slot[victim], 16 + victim, 4);
        }
    }

    dyn->evex_zmm_slot[victim] = (int8_t)z;
    dyn->evex_zmm_dirty[victim] = (uint8_t)(mark_dirty ? 1 : 0);
    dyn->evex_zmm_age[victim] = 0;
    *pin_mask |= (1U << victim);

    if (load_if_miss)
        evex_rv64_raw_load_zmm(dyn, ninst, z, 16 + victim, 4);
    return 16 + victim;
}

// Load kreg[aaa] into RVV mask register v0.
static inline void evex_rv64_load_k0(dynarec_rv64_t* dyn, int ninst, int aaa)
{
    MOV64x(x5, offsetof(x64emu_t, kreg) + (size_t)aaa * 8);
    ADD(x5, xEmu, x5);
    LD(x5, x5, 0);
    evex_rv64_set_vl(dyn, ninst, 1, VECTOR_SEW64);
    VMV_S_X(0, x5);
}

// Set a temporary RVV predicate from an x86 lane pattern.
static inline void evex_rv64_mask_bits(dynarec_rv64_t* dyn, int ninst, uint64_t bits)
{
    MOV64x(x5, bits);
    evex_rv64_set_vl(dyn, ninst, 1, VECTOR_SEW64);
    VMV_S_X(0, x5);
}

// Apply optional AVX-512 {k}/{z} mask and VL upper-bit zeroing into cached ZMM `dst_reg`.
// `vres` must NOT be `v4` when `vlen < 64` and `aaa != 0`.
static void evex_rv64_commit_vl(dynarec_rv64_t* dyn, int ninst, int dst_reg, int vres,
                                int vlen, int esz, int aaa, int zeroing, uint32_t* pin_mask)
{
    int vdst = evex_zmm_acquire(dyn, ninst, dst_reg, pin_mask, (aaa && !zeroing) ? 1 : 0, 1);
    int vl  = vlen / esz;
    int sew = evex_rv64_sew(esz);

    if (!aaa) {
        if (vlen == 64) {
            if (vdst != vres) {
                evex_rv64_set_vl(dyn, ninst, 8, VECTOR_SEW64);
                VMV_V_V(vdst, vres);
            }
        } else {
            // Preserve low vlen bytes in v4 if vdst == vres, zero full 512b vdst, copy low vlen bytes.
            int vlow = vres;
            if (vdst == vres) {
                evex_rv64_set_vl(dyn, ninst, vlen / 8, VECTOR_SEW64);
                VMV_V_V(4, vres);
                vlow = 4;
            }
            evex_rv64_set_vl(dyn, ninst, 8, VECTOR_SEW64);
            VMV_V_I(vdst, 0);
            evex_rv64_set_vl(dyn, ninst, vlen / 8, VECTOR_SEW64);
            VMV_V_V(vdst, vlow);
        }
        return;
    }

    evex_rv64_load_k0(dyn, ninst, aaa);
    if (vlen == 64) {
        evex_rv64_set_vl(dyn, ninst, vl, sew);
        if (zeroing) {
            // Use v4 for the zero vector so vdst == vres (in-place masked move) is never clobbered.
            VMV_V_I(4, 0);
            VMERGE_VVM(vdst, 4, vres);
        } else {
            VMERGE_VVM(vdst, vdst, vres);
        }
    } else {
        // Compute masked low vlen bytes into v4, then zero-extend into vdst.
        evex_rv64_set_vl(dyn, ninst, vl, sew);
        if (zeroing)
            VMV_V_I(4, 0);
        else
            VMV_V_V(4, vdst);
        VMERGE_VVM(4, 4, vres);
        evex_rv64_set_vl(dyn, ninst, 8, VECTOR_SEW64);
        VMV_V_I(vdst, 0);
        evex_rv64_set_vl(dyn, ninst, vlen / 8, VECTOR_SEW64);
        VMV_V_V(vdst, 4);
    }
}

// Load vlen-byte src2 (cached reg, full-vector mem, or {1toN} broadcast mem).
static uintptr_t evex_rv64_get_src2_imm(dynarec_rv64_t* dyn, uintptr_t addr, int ninst,
                                        vex_t vex, uint8_t nextop, int vlen, int esz, int allow_bcast,
                                        int imm_bytes, int vscratch, uint32_t* pin_mask, int* out_vr)
{
    int mod = nextop >> 6;
    if (mod == 3) {
        if (vex.evex_b) return 0; // ER/SAE -> interpreter
        int rm = (nextop & 7) + (vex.rex.b << 3) + (vex.rex.x << 4);
        if (rm > 31) return 0;
        *out_vr = evex_zmm_acquire(dyn, ninst, rm, pin_mask, 1, 0);
        return addr;
    }
    if (vex.evex_b) {
        if (!allow_bcast) return 0;
        addr = evex_rv64_geted_imm(dyn, addr, ninst, vex.rex, nextop, x3, esz, imm_bytes);
        if (esz == 4) {
            LW(x5, x3, 0);
            evex_rv64_set_vl(dyn, ninst, vlen / 4, VECTOR_SEW32);
            VMV_V_X(vscratch, x5);
        } else {
            LD(x5, x3, 0);
            evex_rv64_set_vl(dyn, ninst, vlen / 8, VECTOR_SEW64);
            VMV_V_X(vscratch, x5);
        }
        *out_vr = vscratch;
        return addr;
    }
    addr = evex_rv64_geted_imm(dyn, addr, ninst, vex.rex, nextop, x3, vlen, imm_bytes);
    evex_rv64_set_vl(dyn, ninst, vlen / 8, VECTOR_SEW64);
    VLE64_V(vscratch, x3, VECTOR_UNMASKED, 0);
    *out_vr = vscratch;
    return addr;
}

static inline uintptr_t evex_rv64_get_src2(dynarec_rv64_t* dyn, uintptr_t addr, int ninst,
                                           vex_t vex, uint8_t nextop, int vlen, int esz, int allow_bcast,
                                           int vscratch, uint32_t* pin_mask, int* out_vr)
{
    return evex_rv64_get_src2_imm(dyn, addr, ninst, vex, nextop, vlen, esz, allow_bcast, 0, vscratch, pin_mask, out_vr);
}

// An exceptional operand or result must be handled before the destination
// becomes dirty. Publish prior guest state, then retry at the same guest RIP.
static void evex_rv64_exit_to_interpreter(dynarec_rv64_t* dyn, uintptr_t ip, int ninst)
{
    int16_t vector_config = dyn->evex_vl_cfg;
    fpu_exitcache(dyn, ninst, x3, x4, x5);
    dyn->evex_vl_cfg = vector_config;
    LW(x3, xEmu, offsetof(x64emu_t, error));
    ORI(x3, x3, ERR_INTERPRET_NEXT);
    SW(x3, xEmu, offsetof(x64emu_t, error));
    SKIPTEST(x3);
    jump_to_epilog(dyn, ip, 0, ninst);
    CLEARIP();
}

// Compare the MXCSR controls in x3 and x4, excluding sticky status bits.
static void evex_rv64_mxcsr_controls(dynarec_rv64_t* dyn, int ninst)
{
    LHU(x3, xEmu, offsetof(x64emu_t, mxcsr));
    SRLI(x3, x3, 6);
    ADDI(x4, xZR, 0x1f80 >> 6);
}

static void evex_rv64_check_fp_inputs(dynarec_rv64_t* dyn, uintptr_t ip, int ninst,
                                     int esz, int vlen, int mask, int v1, int v2, int v3,
                                     int register_form, int strict)
{
    int64_t j64;
    MAYUSE(j64);
    int reuse_mxcsr = 0;
#if STEP > 0
    // A successful guard dominates a straight-line run of register FP ops.
    // Other instructions, interpreter calls and alternate entries start a new run.
    if (register_form && !box64_is32bits &&
        BOX64ENV(avx) == 2 && (BOX64ENV(avx512) & 1) &&
        !BOX64ENV(dynarec_test) && !BOX64ENV(dynarec_trace)) {
        instruction_rv64_t* inst = &dyn->insts[ninst];
        inst->evex_mxcsr_checked = 1;
        reuse_mxcsr = ninst > 0 && inst->pred_sz == 1 && inst->pred[0] == ninst - 1 &&
            dyn->insts[ninst - 1].evex_mxcsr_checked;
    }
#endif
    // Keep the MXCSR side exit for non-default controls. Register-only
    // runs reuse the guard even when the operand checks are disabled.
    if (!strict) {
        if (reuse_mxcsr) return;
        evex_rv64_mxcsr_controls(dyn, ninst);
        BEQ_MARKi(x3, x4, 2);
    } else {
        if (!reuse_mxcsr) {
            evex_rv64_mxcsr_controls(dyn, ninst);
            BNE_MARKi(x3, x4, 1);
        }

        evex_rv64_set_vl(dyn, ninst, vlen / esz, evex_rv64_sew(esz));
        VFCLASS_V(5, v1, VECTOR_UNMASKED);
        if(v2) {
            VFCLASS_V(6, v2, VECTOR_UNMASKED);
            VOR_VV(5, 5, 6, VECTOR_UNMASKED);
        }
        if(v3) {
            VFCLASS_V(6, v3, VECTOR_UNMASKED);
            VOR_VV(5, 5, 6, VECTOR_UNMASKED);
        }
        // NaN payloads and subnormal operands still need x86 handling. The
        // reduction only asks whether any active lane has one of these classes.
        VMV_S_X(7, xZR);
        VREDOR_VS(7, 5, 7, mask ? VECTOR_MASKED : VECTOR_UNMASKED);
        VMV_X_S(x3, 7);
        ANDI(x3, x3, 0x324);
        BEQZ_MARKi(x3, 2);
    }
    MARKi(1);
    evex_rv64_exit_to_interpreter(dyn, ip, ninst);
    MARKi(2);
}

static void evex_rv64_check_fp_result(dynarec_rv64_t* dyn, uintptr_t ip, int ninst)
{
    int64_t j64;
    MAYUSE(j64);
    CSRRWI(x3, 0, 0x001); // Read and clear fflags together.
    BEQZ_MARKi(x3, 3);
    ANDI(x4, x3, 16);
    BEQZ_MARKi(x4, 4);
    // RVV's canonical NaN differs from the x86 indefinite result.
    evex_rv64_exit_to_interpreter(dyn, ip, ninst);
    MARKi(4);
    // Inexact alone is common in GEMM. PE is sticky, so repeated
    // inexact results need no new write once the guest can see it.
    ADDI(x4, xZR, 1 << FR_NX);
    BNE_MARKi(x3, x4, 5);
    LWU(x5, xEmu, offsetof(x64emu_t, mxcsr));
    ANDI(x4, x5, 0x20);
    BNEZ_MARKi(x4, 3);
    ORI(x5, x5, 0x20);
    SW(x5, xEmu, offsetof(x64emu_t, mxcsr));
    B_MARK4_nocond;
    MARKi(5);
    // NV, DZ, OF, UF, NX -> MXCSR IE, ZE, OE, UE, PE.
    SLLIW(x4, x3, 5);
    ANDI(x4, x4, 32);
    SLLIW(x5, x3, 3);
    ANDI(x5, x5, 16);
    OR(x4, x4, x5);
    SLLIW(x5, x3, 1);
    ANDI(x5, x5, 8);
    OR(x4, x4, x5);
    SRLIW(x5, x3, 1);
    ANDI(x5, x5, 4);
    OR(x4, x4, x5);
    LWU(x5, xEmu, offsetof(x64emu_t, mxcsr));
    OR(x5, x5, x4);
    SW(x5, xEmu, offsetof(x64emu_t, mxcsr));
    MARKi(3);
}

// Like upstream simd_cvtps2dq, turn positive saturation into x86
// integer indefinite when any active lane raised invalid or overflow.
static void evex_rv64_fix_ps2dq(dynarec_rv64_t* dyn, int ninst, int dst, int mask)
{
    int64_t j64;
    MAYUSE(j64);
    FRFLAGS(x5);
    ANDI(x5, x5, (1 << FR_NV) | (1 << FR_OF));
    BEQZ_MARK(x5);
    MOV32w(x4, 0x7fffffff);
    if (mask) VMAND_MM(6, 0, 0);
    VMSEQ_VX(0, dst, x4, VECTOR_UNMASKED);
    if (mask) VMAND_MM(0, 0, 6);
    VADD_VI(dst, dst, 1, VECTOR_MASKED);
    if (mask) VMAND_MM(0, 6, 6);
    MARK;
}

// Compare binary64 encodings so NaNs of either sign count as out of range.
// MXCSR is at its default: nearest-even for CVTPD2DQ, toward zero for CVTTPD2DQ.
static void evex_rv64_fix_pd2dq(dynarec_rv64_t* dyn, int ninst, int src, int dst,
                                int lanes, int trunc, int mask)
{
    evex_rv64_set_vl(dyn, ninst, lanes, VECTOR_SEW64);
    // Last valid positive double: below 2147483648 or 2147483647.5, respectively.
    MOV64x(x4, trunc ? 0x41dfffffffffffffULL : 0x41dfffffffdfffffULL);
    VMSGT_VX(5, src, x4, VECTOR_UNMASKED);
    // Last valid negative double: above -2147483649, or exactly -2147483648.5.
    MOV64x(x4, trunc ? 0xc1e00000001fffffULL : 0xc1e0000000100000ULL);
    VMSGTU_VX(6, src, x4, VECTOR_UNMASKED);
    VMOR_MM(5, 5, 6);
    if (mask) VMAND_MM(0, 0, 5);
    else      VMAND_MM(0, 5, 5);

    evex_rv64_set_vl(dyn, ninst, lanes, VECTOR_SEW32);
    MOV32w(x4, 0x80000000);
    VMERGE_VXM(dst, dst, x4);
}

// Translate hot 128/256/512-bit EVEX opcodes to native RVV 1.0 (VLEN=512, LMUL=1).
static uintptr_t dynarec64_EVEX(dynarec_rv64_t* dyn, uintptr_t addr, uintptr_t ip, int ninst,
                                vex_t vex, int* ok, int* need_epilog)
{
    (void)ok;
    (void)need_epilog;

    if (!cpuext.vector || cpuext.vlen < 64) return 0;
    if (vex.ll > 2 || vex.rex.is67 || vex.rex.is32bits || vex.rex.offset || vex.rex.seg)
        return 0;
    if (vex.evex_z && !vex.evex_aaa)
        return 0;

    const int strict_fp = !BOX64ENV(dynarec_fastnan) || !BOX64ENV(dynarec_fastround);
    int vlen = 16 << vex.ll; // 16, 32, or 64 bytes
    uint8_t opcode = PK(0);
    uint8_t nextop = PK(1);
    int is_reg_peek = ((nextop >> 6) == 3);
    int packed_zero_load = vex.m == VEX_M_0F && opcode == 0x10 && vex.evex_z &&
        ((vex.p == VEX_P_NONE && !vex.rex.w) || (vex.p == VEX_P_66 && vex.rex.w));
    int scalar_move = vex.m == VEX_M_0F && (opcode == 0x10 || opcode == 0x11) &&
        ((vex.p == VEX_P_F3 && !vex.rex.w) || (vex.p == VEX_P_F2 && vex.rex.w));
    // Only memory forms with explicit masked access handling are translated.
    int is_gather_scatter = (vex.m == VEX_M_0F38 && vex.p == VEX_P_66 &&
                             ((opcode >= 0x90 && opcode <= 0x93) || (opcode >= 0xA0 && opcode <= 0xA3)));
    if (vex.evex_aaa && !is_reg_peek && !is_gather_scatter && !packed_zero_load && !scalar_move)
        return 0;

    // Re-acquire per-instruction operands for forms that can fault on guest
    // memory. No cached host registers are carried into a fault retry.
    if (!is_reg_peek) evex_zmm_flush(dyn, ninst, 0);

    rex_t rex = vex.rex;
    (void)rex;
    int64_t j64;
    MAYUSE(j64);
    uint32_t pin = 0;

    // 1. 128/256/512-bit vector moves (0F: 10/11/28/29/6F/7F including vmovdqu8/16)
    if (vex.m == VEX_M_0F &&
        (((opcode == 0x10 || opcode == 0x11 || opcode == 0x28 || opcode == 0x29) &&
          ((vex.p == VEX_P_NONE && !vex.rex.w) || (vex.p == VEX_P_66 && vex.rex.w))) ||
         ((opcode == 0x6F || opcode == 0x7F) &&
          (vex.p == VEX_P_66 || vex.p == VEX_P_F3 || vex.p == VEX_P_F2)))) {
        if (vex.evex_b || vex.evex_v != 0) return 0;
        int store = (opcode == 0x11 || opcode == 0x29 || opcode == 0x7F);
        int aligned = (opcode == 0x28 || opcode == 0x29 || ((opcode == 0x6F || opcode == 0x7F) && vex.p == VEX_P_66));
        int esz = (vex.p == VEX_P_F2) ? (vex.rex.w ? 2 : 1) : (vex.rex.w ? 8 : 4);
        INST_NAME(vex.evex_aaa ? "EVEX VMOV {k}" : "EVEX VMOV");
        evex_zmm_cache_enter(dyn, ninst);
        addr++;
        nextop = F8;
        int mod = nextop >> 6;
        int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        if (!store) {
            if (mod == 3) {
                int rm = (nextop & 7) + (vex.rex.b << 3) + (vex.rex.x << 4);
                int vsrc = evex_zmm_acquire(dyn, ninst, rm, &pin, 1, 0);
                evex_rv64_commit_vl(dyn, ninst, reg, vsrc, vlen, esz, vex.evex_aaa, vex.evex_z, &pin);
            } else {
                addr = evex_rv64_geted(dyn, addr, ninst, vex.rex, nextop, x3, vlen);
                if (aligned) {
                    ANDI(x4, x3, vlen - 1);
                    BEQZ_MARK(x4);
                    evex_rv64_exit_to_interpreter(dyn, ip, ninst);
                    MARK;
                }
                if (packed_zero_load) {
                    // A host may require natural alignment even for VMOVUPx.
                    ANDI(x4, x3, esz - 1);
                    BEQZ_MARK(x4);
                    evex_rv64_exit_to_interpreter(dyn, ip, ninst);
                    MARK;
                    evex_rv64_load_k0(dyn, ninst, vex.evex_aaa);
                    evex_rv64_set_vl(dyn, ninst, vlen / esz, evex_rv64_sew(esz));
                    VMV_V_I(3, 0);
                    // RVV masks memory accesses themselves. Write the guest
                    // destination only after every active lane has loaded.
                    if (esz == 4) VLE32_V(3, x3, VECTOR_MASKED, 0);
                    else          VLE64_V(3, x3, VECTOR_MASKED, 0);
                } else {
                    evex_rv64_set_vl(dyn, ninst, vlen / 8, VECTOR_SEW64);
                    VLE64_V(3, x3, VECTOR_UNMASKED, 0);
                }
                evex_rv64_commit_vl(dyn, ninst, reg, 3, vlen, esz, 0, 0, &pin);
            }
        } else {
            int vsrc = evex_zmm_acquire(dyn, ninst, reg, &pin, 1, 0);
            if (mod == 3) {
                int rm = (nextop & 7) + (vex.rex.b << 3) + (vex.rex.x << 4);
                evex_rv64_commit_vl(dyn, ninst, rm, vsrc, vlen, esz, vex.evex_aaa, vex.evex_z, &pin);
            } else {
                addr = evex_rv64_geted(dyn, addr, ninst, vex.rex, nextop, x3, vlen);
                if (aligned) {
                    ANDI(x4, x3, vlen - 1);
                    BEQZ_MARK(x4);
                    evex_rv64_exit_to_interpreter(dyn, ip, ninst);
                    MARK;
                }
                evex_rv64_set_vl(dyn, ninst, vlen / 8, VECTOR_SEW64);
                VSE64_V(vsrc, x3, VECTOR_UNMASKED, 0);
            }
        }
        dyn->vector_eew = VECTOR_SEWNA;
        return addr;
    }

    if (scalar_move) {
        if (vex.evex_b || (!is_reg_peek && (vex.evex_v || (opcode == 0x11 && vex.evex_z))))
            return 0;
        int esz = vex.rex.w ? 8 : 4;
        int sew = evex_rv64_sew(esz);
        int store = opcode == 0x11;
        INST_NAME(esz == 8 ? "EVEX VMOVSD" : "EVEX VMOVSS");
        evex_zmm_cache_enter(dyn, ninst);
        ++addr;
        nextop = F8;
        int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        int rm = (nextop & 7) + (vex.rex.b << 3) + (vex.rex.x << 4);
        int dst = is_reg_peek && store ? rm : reg;
        if (is_reg_peek) {
            int upper = evex_zmm_acquire(dyn, ninst, vex.evex_v, &pin, 1, 0);
            int low = evex_zmm_acquire(dyn, ninst, store ? reg : rm, &pin, 1, 0);
            int old = vex.evex_aaa && !vex.evex_z ? evex_zmm_acquire(dyn, ninst, dst, &pin, 1, 0) : 0;
            evex_rv64_set_vl(dyn, ninst, 16 / esz, sew);
            VMV_V_V(3, upper);
            if (vex.evex_aaa) evex_rv64_load_k0(dyn, ninst, vex.evex_aaa);
            evex_rv64_set_vl(dyn, ninst, 1, sew);
            if (vex.evex_aaa) {
                if (old) VMV_V_V(3, old);
                else     VMV_V_I(3, 0);
                VMERGE_VVM(3, 3, low);
            } else {
                VMV_V_V(3, low);
            }
        } else {
            addr = evex_rv64_geted(dyn, addr, ninst, vex.rex, nextop, x3, esz);
            ANDI(x4, x3, esz - 1);
            BEQZ_MARK(x4);
            evex_rv64_exit_to_interpreter(dyn, ip, ninst);
            MARK;
            if (store) {
                // Acquire may use x5 but preserves the address in x3.
                int src = evex_zmm_acquire(dyn, ninst, reg, &pin, 1, 0);
                if (vex.evex_aaa) evex_rv64_load_k0(dyn, ninst, vex.evex_aaa);
                evex_rv64_set_vl(dyn, ninst, 1, sew);
                int vm = vex.evex_aaa ? VECTOR_MASKED : VECTOR_UNMASKED;
                if (esz == 4) VSE32_V(src, x3, vm, 0);
                else          VSE64_V(src, x3, vm, 0);
                dyn->vector_eew = VECTOR_SEWNA;
                return addr;
            }
            int old = vex.evex_aaa && !vex.evex_z ? evex_zmm_acquire(dyn, ninst, dst, &pin, 1, 0) : 0;
            evex_rv64_set_vl(dyn, ninst, 16 / esz, sew);
            VMV_V_I(3, 0);
            if (vex.evex_aaa) evex_rv64_load_k0(dyn, ninst, vex.evex_aaa);
            evex_rv64_set_vl(dyn, ninst, 1, sew);
            if (old) VMV_V_V(3, old);
            int vm = vex.evex_aaa ? VECTOR_MASKED : VECTOR_UNMASKED;
            if (esz == 4) VLE32_V(3, x3, vm, 0);
            else          VLE64_V(3, x3, vm, 0);
        }
        evex_rv64_commit_vl(dyn, ninst, dst, 3, 16, esz, 0, 0, &pin);
        dyn->vector_eew = VECTOR_SEWNA;
        return addr;
    }

    // Packed duplicate and interleave operate independently in each 128-bit lane.
    int dup = vex.m == VEX_M_0F &&
        (((opcode == 0x12 || opcode == 0x16) && vex.p == VEX_P_F3 && !vex.rex.w) ||
         (opcode == 0x12 && vex.p == VEX_P_F2 && vex.rex.w));
    int unpack = vex.m == VEX_M_0F && (opcode == 0x14 || opcode == 0x15) &&
        ((vex.p == VEX_P_NONE && !vex.rex.w) || (vex.p == VEX_P_66 && vex.rex.w));
    if (dup || unpack) {
        if ((dup && (vex.evex_b || vex.evex_v)) || (is_reg_peek && vex.evex_b)) return 0;
        int esz = vex.rex.w ? 8 : 4;
        int lanes = vlen / esz;
        int per_128 = 16 / esz;
        int sew = evex_rv64_sew(esz);
        INST_NAME(dup ? (esz == 8 ? "EVEX VMOVDDUP" : opcode == 0x12 ? "EVEX VMOVSLDUP" : "EVEX VMOVSHDUP") :
                        (opcode == 0x14 ? "EVEX VUNPCKL" : "EVEX VUNPCKH"));
        evex_zmm_cache_enter(dyn, ninst);
        ++addr;
        nextop = F8;
        int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        int vs2;
        if (dup && esz == 8 && vlen == 16 && !is_reg_peek) {
            addr = evex_rv64_geted(dyn, addr, ninst, vex.rex, nextop, x3, 8);
            evex_rv64_set_vl(dyn, ninst, 1, VECTOR_SEW64);
            VLE64_V(2, x3, VECTOR_UNMASKED, 0);
            vs2 = 2;
        } else {
            addr = evex_rv64_get_src2(dyn, addr, ninst, vex, nextop, vlen, esz, unpack, 2, &pin, &vs2);
        }
        int vs1 = unpack ? evex_zmm_acquire(dyn, ninst, vex.evex_v, &pin, 1, 0) : 0;
        if (unpack) evex_rv64_mask_bits(dyn, ninst, 0xaaaa);
        evex_rv64_set_vl(dyn, ninst, lanes, sew);
        VID_V(1, VECTOR_UNMASKED);
        if (dup || per_128 == 2) {
            VAND_VI(1, 1, -2, VECTOR_UNMASKED);
            if (opcode == 0x16 || opcode == 0x15) VADD_VI(1, 1, 1, VECTOR_UNMASKED);
        } else {
            VAND_VI(5, 1, 2, VECTOR_UNMASKED);
            VSRL_VI(5, 5, 1, VECTOR_UNMASKED);
            VAND_VI(1, 1, -4, VECTOR_UNMASKED);
            VOR_VV(1, 1, 5, VECTOR_UNMASKED);
            if (opcode == 0x15) VADD_VI(1, 1, 2, VECTOR_UNMASKED);
        }
        VRGATHER_VV(3, vs2, 1, VECTOR_UNMASKED);
        if (unpack) {
            VRGATHER_VV(5, vs1, 1, VECTOR_UNMASKED);
            VMERGE_VVM(3, 5, 3);
        }
        evex_rv64_commit_vl(dyn, ninst, reg, 3, vlen, esz, vex.evex_aaa, vex.evex_z, &pin);
        dyn->vector_eew = VECTOR_SEWNA;
        return addr;
    }

    // 2. Packed FP sqrt (NP 0F 51 W0 / 66 0F 51 W1)
    if (vex.m == VEX_M_0F && opcode == 0x51 && vex.evex_v == 0 &&
        ((vex.p == VEX_P_NONE && !vex.rex.w) || (vex.p == VEX_P_66 && vex.rex.w))) {
        if (is_reg_peek && vex.evex_b) return 0;
        int esz = vex.rex.w ? 8 : 4;
        INST_NAME(vex.evex_aaa ? "EVEX VSQRT {k}" : "EVEX VSQRT");
        evex_zmm_cache_enter(dyn, ninst);
        addr++;
        nextop = F8;
        int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        int vs2 = 0;
        addr = evex_rv64_get_src2(dyn, addr, ninst, vex, nextop, vlen, esz, 1, 2, &pin, &vs2);
        int vout = 3;
        if (vex.evex_aaa)
            evex_rv64_load_k0(dyn, ninst, vex.evex_aaa);
        evex_rv64_set_vl(dyn, ninst, vlen / esz, evex_rv64_sew(esz));
        evex_rv64_check_fp_inputs(dyn, ip, ninst, esz, vlen, vex.evex_aaa, vs2, 0, 0, is_reg_peek, strict_fp);
        if (strict_fp) FSFLAGSI(0);
        VFSQRT_V(vout, vs2, vex.evex_aaa ? VECTOR_MASKED : VECTOR_UNMASKED);
        if (strict_fp) evex_rv64_check_fp_result(dyn, ip, ninst);
        if (vout == 3)
            evex_rv64_commit_vl(dyn, ninst, reg, 3, vlen, esz, vex.evex_aaa, vex.evex_z, &pin);
        dyn->vector_eew = VECTOR_SEWNA;
        return addr;
    }

    // 3. FP add/sub/mul/div, bitwise and/andn/or/xor, int add/sub/mul/min/max
    if (vex.m == VEX_M_0F &&
        ((((opcode == 0x54 || opcode == 0x55 || opcode == 0x56 || opcode == 0x57 ||
            opcode == 0x58 || opcode == 0x59 || opcode == 0x5C || opcode == 0x5E) &&
           ((vex.p == VEX_P_NONE && !vex.rex.w) || (vex.p == VEX_P_66 && vex.rex.w))) ||
          ((opcode == 0xDB || opcode == 0xDF || opcode == 0xEB || opcode == 0xEF) && vex.p == VEX_P_66) ||
          ((opcode == 0xD4 || opcode == 0xFB) && vex.p == VEX_P_66 && vex.rex.w) ||
          ((opcode == 0xD5 || opcode == 0xDA || opcode == 0xDE || opcode == 0xEA || opcode == 0xEE ||
            opcode == 0xF8 || opcode == 0xF9 || opcode == 0xFA || opcode == 0xFC || opcode == 0xFD || opcode == 0xFE) &&
           vex.p == VEX_P_66 && !vex.rex.w)))) {
        if (is_reg_peek && vex.evex_b) return 0;
        int esz;
        if (opcode == 0xDA || opcode == 0xDE || opcode == 0xF8 || opcode == 0xFC) esz = 1;
        else if (opcode == 0xD5 || opcode == 0xEA || opcode == 0xEE || opcode == 0xF9 || opcode == 0xFD) esz = 2;
        else esz = vex.rex.w ? 8 : 4;
        if (vex.evex_b && esz < 4) return 0;

        INST_NAME(vex.evex_aaa ? "EVEX BINOP {k}" : "EVEX BINOP");
        evex_zmm_cache_enter(dyn, ninst);
        addr++;
        nextop = F8;
        int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        int vvvv = vex.evex_v;
        int vs1 = evex_zmm_acquire(dyn, ninst, vvvv, &pin, 1, 0);
        int vs2 = 0;
        addr = evex_rv64_get_src2(dyn, addr, ninst, vex, nextop, vlen, esz, (esz >= 4), 2, &pin, &vs2);
        int is_fp = opcode == 0x58 || opcode == 0x59 || opcode == 0x5C || opcode == 0x5E;
        int vout = (is_fp || vex.evex_aaa || vlen < 64) ? 3 :
            evex_zmm_acquire(dyn, ninst, reg, &pin, 0, 1);

        if (opcode == 0x54 || opcode == 0x55 || opcode == 0x56 || opcode == 0x57 ||
            opcode == 0xDB || opcode == 0xDF || opcode == 0xEB || opcode == 0xEF) {
            evex_rv64_set_vl(dyn, ninst, vlen / 8, VECTOR_SEW64);
            if (opcode == 0x54 || opcode == 0xDB)      VAND_VV(vout, vs1, vs2, VECTOR_UNMASKED);
            else if (opcode == 0x56 || opcode == 0xEB) VOR_VV(vout, vs1, vs2, VECTOR_UNMASKED);
            else if (opcode == 0x57 || opcode == 0xEF) VXOR_VV(vout, vs1, vs2, VECTOR_UNMASKED);
            else {
                // andn: (~vs1) & vs2
                VXOR_VI(1, vs1, -1, VECTOR_UNMASKED);
                VAND_VV(vout, 1, vs2, VECTOR_UNMASKED);
            }
        } else if (opcode == 0x58 || opcode == 0x59 || opcode == 0x5C || opcode == 0x5E) {
            int vm = vex.evex_aaa ? VECTOR_MASKED : VECTOR_UNMASKED;
            if (vex.evex_aaa)
                evex_rv64_load_k0(dyn, ninst, vex.evex_aaa);
            evex_rv64_set_vl(dyn, ninst, vlen / esz, evex_rv64_sew(esz));
            evex_rv64_check_fp_inputs(dyn, ip, ninst, esz, vlen, vex.evex_aaa, vs1, vs2, 0, is_reg_peek, strict_fp);
            if (strict_fp) FSFLAGSI(0);
            if (opcode == 0x58)      VFADD_VV(vout, vs1, vs2, vm);
            else if (opcode == 0x5C) VFSUB_VV(vout, vs1, vs2, vm);
            else if (opcode == 0x5E) VFDIV_VV(vout, vs1, vs2, vm);
            else                     VFMUL_VV(vout, vs1, vs2, vm);
            if (strict_fp) evex_rv64_check_fp_result(dyn, ip, ninst);
        } else {
            evex_rv64_set_vl(dyn, ninst, vlen / esz, evex_rv64_sew(esz));
            if (opcode == 0xD4 || opcode == 0xFC || opcode == 0xFD || opcode == 0xFE)
                VADD_VV(vout, vs1, vs2, VECTOR_UNMASKED);
            else if (opcode == 0xF8 || opcode == 0xF9 || opcode == 0xFA || opcode == 0xFB)
                VSUB_VV(vout, vs1, vs2, VECTOR_UNMASKED);
            else if (opcode == 0xD5)
                VMUL_VV(vout, vs1, vs2, VECTOR_UNMASKED);
            else if (opcode == 0xDA)
                VMINU_VV(vout, vs1, vs2, VECTOR_UNMASKED);
            else if (opcode == 0xDE)
                VMAXU_VV(vout, vs1, vs2, VECTOR_UNMASKED);
            else if (opcode == 0xEA)
                VMIN_VV(vout, vs1, vs2, VECTOR_UNMASKED);
            else /* 0xEE */
                VMAX_VV(vout, vs1, vs2, VECTOR_UNMASKED);
        }
        if (vout == 3)
            evex_rv64_commit_vl(dyn, ninst, reg, 3, vlen, esz, vex.evex_aaa, vex.evex_z, &pin);
        dyn->vector_eew = VECTOR_SEWNA;
        return addr;
    }

    // 4. 66 0F38 integer mul (vpmulld/q = 40) & int min/max (38..3F)
    if (vex.m == VEX_M_0F38 && vex.p == VEX_P_66 &&
        (opcode == 0x40 || (opcode >= 0x38 && opcode <= 0x3F))) {
        if (is_reg_peek && vex.evex_b) return 0;
        int esz;
        if (opcode == 0x38 || opcode == 0x3C) esz = 1;
        else if (opcode == 0x3A || opcode == 0x3E) esz = 2;
        else esz = vex.rex.w ? 8 : 4;
        if (vex.evex_b && esz < 4) return 0;
        if ((opcode == 0x38 || opcode == 0x3C || opcode == 0x3A || opcode == 0x3E) && vex.rex.w) return 0;

        INST_NAME(vex.evex_aaa ? "EVEX INT38 {k}" : "EVEX INT38");
        evex_zmm_cache_enter(dyn, ninst);
        addr++;
        nextop = F8;
        int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        int vvvv = vex.evex_v;
        int vs1 = evex_zmm_acquire(dyn, ninst, vvvv, &pin, 1, 0);
        int vs2 = 0;
        addr = evex_rv64_get_src2(dyn, addr, ninst, vex, nextop, vlen, esz, (esz >= 4), 2, &pin, &vs2);
        int vout = (vex.evex_aaa || vlen < 64) ? 3 : evex_zmm_acquire(dyn, ninst, reg, &pin, 0, 1);
        evex_rv64_set_vl(dyn, ninst, vlen / esz, evex_rv64_sew(esz));
        if (opcode == 0x40)                         VMUL_VV(vout, vs1, vs2, VECTOR_UNMASKED);
        else if (opcode == 0x38 || opcode == 0x39)  VMIN_VV(vout, vs1, vs2, VECTOR_UNMASKED);
        else if (opcode == 0x3A || opcode == 0x3B)  VMINU_VV(vout, vs1, vs2, VECTOR_UNMASKED);
        else if (opcode == 0x3C || opcode == 0x3D)  VMAX_VV(vout, vs1, vs2, VECTOR_UNMASKED);
        else                                        VMAXU_VV(vout, vs1, vs2, VECTOR_UNMASKED);
        if (vout == 3)
            evex_rv64_commit_vl(dyn, ninst, reg, 3, vlen, esz, vex.evex_aaa, vex.evex_z, &pin);
        dyn->vector_eew = VECTOR_SEWNA;
        return addr;
    }

    // 5. Vector blends: 66 0F38 64/65 (d/q, ps/pd), 66 (b/w)
    if (vex.m == VEX_M_0F38 && vex.p == VEX_P_66 && (opcode == 0x64 || opcode == 0x65 || opcode == 0x66)) {
        if (is_reg_peek && vex.evex_b) return 0;
        int esz = (opcode == 0x66) ? (vex.rex.w ? 2 : 1) : (vex.rex.w ? 8 : 4);
        if (vex.evex_b && esz < 4) return 0;
        INST_NAME("EVEX VBLENDM");
        evex_zmm_cache_enter(dyn, ninst);
        addr++;
        nextop = F8;
        int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        int vvvv = vex.evex_v;
        int vs1 = evex_zmm_acquire(dyn, ninst, vvvv, &pin, 1, 0);
        int vs2 = 0;
        addr = evex_rv64_get_src2(dyn, addr, ninst, vex, nextop, vlen, esz, (esz >= 4), 2, &pin, &vs2);
        if (!vex.evex_aaa) {
            // k0 = all-ones -> selects vs2 (or vs1? Intel SDM: k0 means all 1s -> dst = src1 when k==0, src2 when k==1 -> all src2!)
            evex_rv64_commit_vl(dyn, ninst, reg, vs2, vlen, esz, 0, 0, &pin);
        } else {
            evex_rv64_load_k0(dyn, ninst, vex.evex_aaa);
            evex_rv64_set_vl(dyn, ninst, vlen / esz, evex_rv64_sew(esz));
            if (vex.evex_z) {
                VMV_V_I(3, 0);
                VMERGE_VVM(3, 3, vs2);
            } else {
                VMERGE_VVM(3, vs1, vs2);
            }
            evex_rv64_commit_vl(dyn, ninst, reg, 3, vlen, esz, 0, 0, &pin);
        }
        dyn->vector_eew = VECTOR_SEWNA;
        return addr;
    }

    // 6. Broadcasts: FP (18/19), int reg/mem (58/59/78/79), int GPR (7A/7B/7C)
    if (vex.m == VEX_M_0F38 && vex.p == VEX_P_66 && vex.evex_v == 0 && !vex.evex_b &&
        ((opcode == 0x18 && !vex.rex.w) ||
         (opcode == 0x19 && vex.rex.w && vlen >= 32) ||
         (opcode == 0x58 && !vex.rex.w) ||
         (opcode == 0x59 && vex.rex.w) ||
         ((opcode == 0x78 || opcode == 0x79) && !vex.rex.w) ||
         (((opcode == 0x7A || opcode == 0x7B) && !vex.rex.w) || opcode == 0x7C))) {
        int is_gpr = (opcode == 0x7A || opcode == 0x7B || opcode == 0x7C);
        if (is_gpr && !is_reg_peek) return 0;
        int esz = (opcode == 0x78 || opcode == 0x7A) ? 1 :
                  (opcode == 0x79 || opcode == 0x7B) ? 2 :
                  ((opcode == 0x19 || opcode == 0x59 || (opcode == 0x7C && vex.rex.w)) ? 8 : 4);
        INST_NAME(vex.evex_aaa ? "EVEX VBROADCAST {k}" : "EVEX VBROADCAST");
        evex_zmm_cache_enter(dyn, ninst);
        addr++;
        nextop = F8;
        int mod = nextop >> 6;
        int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        if (is_gpr) {
            int gpr = (nextop & 7) + (vex.rex.b << 3);
            MV(x5, TO_NAT(gpr));
        } else if (mod == 3) {
            int rm = (nextop & 7) + (vex.rex.b << 3) + (vex.rex.x << 4);
            int cached_rm = -1;
            for (int i = 0; i < 12; ++i)
                if (dyn->evex_zmm_slot[i] == rm) { cached_rm = 16 + i; break; }
            if (cached_rm >= 0) {
                evex_rv64_set_vl(dyn, ninst, 1, evex_rv64_sew(esz));
                VMV_X_S(x5, cached_rm);
            } else {
                MOV64x(x5, (rm >= 16) ? (offsetof(x64emu_t, zmm_ext) + (size_t)(rm - 16) * 64)
                                      : (offsetof(x64emu_t, ymm256) + (size_t)rm * 32));
                ADD(x5, xEmu, x5);
                if (esz == 1)      LBU(x5, x5, 0);
                else if (esz == 2) LHU(x5, x5, 0);
                else if (esz == 4) LW(x5, x5, 0);
                else               LD(x5, x5, 0);
            }
        } else {
            addr = evex_rv64_geted(dyn, addr, ninst, vex.rex, nextop, x3, esz);
            if (esz == 1)      LBU(x5, x3, 0);
            else if (esz == 2) LHU(x5, x3, 0);
            else if (esz == 4) LW(x5, x3, 0);
            else               LD(x5, x3, 0);
        }
        int vout = (vex.evex_aaa || vlen < 64) ? 1 : evex_zmm_acquire(dyn, ninst, reg, &pin, 0, 1);
        evex_rv64_set_vl(dyn, ninst, vlen / esz, evex_rv64_sew(esz));
        VMV_V_X(vout, x5);
        if (vout == 1)
            evex_rv64_commit_vl(dyn, ninst, reg, 1, vlen, esz, vex.evex_aaa, vex.evex_z, &pin);
        dyn->vector_eew = VECTOR_SEWNA;
        return addr;
    }

    // 7. 128/256/512-bit FP FMA (66 0F38: 98/A8/B8, 9A/AA/BA, 9C/AC/BC, 9E/AE/BE)
    if (vex.m == VEX_M_0F38 && vex.p == VEX_P_66 &&
        (opcode == 0x98 || opcode == 0xA8 || opcode == 0xB8 ||
         opcode == 0x9A || opcode == 0xAA || opcode == 0xBA ||
         opcode == 0x9C || opcode == 0xAC || opcode == 0xBC ||
         opcode == 0x9E || opcode == 0xAE || opcode == 0xBE)) {
        if (is_reg_peek && vex.evex_b) return 0;
        int esz = vex.rex.w ? 8 : 4;
        INST_NAME(vex.evex_aaa ? "EVEX VFMA {k}" : "EVEX VFMA");
        evex_zmm_cache_enter(dyn, ninst);
        addr++;
        nextop = F8;
        int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        int vvvv = vex.evex_v;
        int form = (opcode >> 4) & 0xF;
        int low  = opcode & 0xF;

        int vr1 = evex_zmm_acquire(dyn, ninst, reg,  &pin, 1, 0);
        int vr2 = evex_zmm_acquire(dyn, ninst, vvvv, &pin, 1, 0);
        int vr3 = 0;
        addr = evex_rv64_get_src2(dyn, addr, ninst, vex, nextop, vlen, esz, 1, 2, &pin, &vr3);

        evex_rv64_set_vl(dyn, ninst, vlen / esz, evex_rv64_sew(esz));

        int vd = 3, vs1, vs2;
        if (form == 0x9)      { VMV_V_V(vd, vr2); vs1 = vr1; vs2 = vr3; }
        else if (form == 0xA) { VMV_V_V(vd, vr3); vs1 = vr2; vs2 = vr1; }
        else                  { VMV_V_V(vd, vr1); vs1 = vr2; vs2 = vr3; }

        int vm = vex.evex_aaa ? VECTOR_MASKED : VECTOR_UNMASKED;
        if (vex.evex_aaa)
            evex_rv64_load_k0(dyn, ninst, vex.evex_aaa);
        evex_rv64_set_vl(dyn, ninst, vlen / esz, evex_rv64_sew(esz));
        evex_rv64_check_fp_inputs(dyn, ip, ninst, esz, vlen, vex.evex_aaa, vr1, vr2, vr3, is_reg_peek, strict_fp);
        if (strict_fp) FSFLAGSI(0);
        if (low == 0x8)      VFMACC_VV(vd, vs2, vs1, vm);
        else if (low == 0xA) VFMSAC_VV(vd, vs2, vs1, vm);
        else if (low == 0xC) VFNMSAC_VV(vd, vs2, vs1, vm);
        else                 VFNMACC_VV(vd, vs2, vs1, vm);
        if (strict_fp) evex_rv64_check_fp_result(dyn, ip, ninst);

        evex_rv64_commit_vl(dyn, ninst, reg, 3, vlen, esz, vex.evex_aaa, vex.evex_z, &pin);
        dyn->vector_eew = VECTOR_SEWNA;
        return addr;
    }

    // 8. Compare-to-k: VPCMPEQ* (0F 74/75/76, 0F38 29), VPCMPGT* (0F 64/65/66, 0F38 37),
    //    VPCMP* (0F3A 1E/1F/3E/3F), and VCMPPS/VCMPPD (0F C2)
    if (!vex.evex_z &&
        ((vex.m == VEX_M_0F && vex.p == VEX_P_66 && !vex.rex.w &&
          (opcode == 0x74 || opcode == 0x75 || opcode == 0x76 ||
           opcode == 0x64 || opcode == 0x65 || opcode == 0x66)) ||
         (vex.m == VEX_M_0F38 && vex.p == VEX_P_66 && vex.rex.w &&
          (opcode == 0x29 || opcode == 0x37)) ||
         (vex.m == VEX_M_0F3A && vex.p == VEX_P_66 &&
          (opcode == 0x1E || opcode == 0x1F || opcode == 0x3E || opcode == 0x3F)) ||
         (vex.m == VEX_M_0F && opcode == 0xC2 &&
          ((vex.p == VEX_P_NONE && !vex.rex.w) || (vex.p == VEX_P_66 && vex.rex.w))))) {
        if (is_reg_peek && vex.evex_b) return 0;
        int reg_peek = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        if (reg_peek > 7) return 0;
        int is_fp_cmp = (vex.m == VEX_M_0F && opcode == 0xC2);
        int has_imm = is_fp_cmp || (vex.m == VEX_M_0F3A);
        int esz;
        if (is_fp_cmp) esz = vex.rex.w ? 8 : 4;
        else if (vex.m == VEX_M_0F) esz = 1 << ((opcode & 3)); // 74/64=1, 75/65=2, 76/66=4
        else if (vex.m == VEX_M_0F38) esz = 8;
        else esz = (opcode >= 0x3E) ? (vex.rex.w ? 2 : 1) : (vex.rex.w ? 8 : 4);
        if (vex.evex_b && esz < 4) return 0;

        // For FP compare, peek imm8 only for reg-form or compute after get_src2;
        // check supported FP predicate up front by saving addr/imm or only supporting reg-form/unmasked.
        int fp_pred_ok = 1;
        if (is_fp_cmp) {
            // Peek imm8 at end of ModRM/SIB/disp; if unsupported pred, let interpreter handle.
            // To avoid duplicating length decode, only translate FP compare when mod==3 (imm8 is PK(2)).
            if (!is_reg_peek) return 0;
            uint8_t p = PK(2) & 31;
            fp_pred_ok = (p == 0 || p == 1 || p == 2 || p == 4 || p == 13 || p == 14 ||
                          p == 17 || p == 18 || p == 29 || p == 30);
            if (!fp_pred_ok) return 0;
        }

        INST_NAME(is_fp_cmp ? "EVEX VCMP->k" : "EVEX VPCMP->k");
        evex_zmm_cache_enter(dyn, ninst);
        addr++;
        nextop = F8;
        int kdst = ((nextop >> 3) & 7);
        int vvvv = vex.evex_v;
        int vs1 = evex_zmm_acquire(dyn, ninst, vvvv, &pin, 1, 0);
        int vs2 = 0;
        addr = evex_rv64_get_src2_imm(dyn, addr, ninst, vex, nextop, vlen, esz, (esz >= 4), has_imm ? 1 : 0, 2, &pin, &vs2);
        uint8_t imm = has_imm ? F8 : 0;
        int vl = vlen / esz;
        int sew = evex_rv64_sew(esz);

        if (is_fp_cmp) {
            if (vex.evex_aaa)
                evex_rv64_load_k0(dyn, ninst, vex.evex_aaa);
            evex_rv64_set_vl(dyn, ninst, vl, sew);
            evex_rv64_check_fp_inputs(dyn, ip, ninst, esz, vlen, vex.evex_aaa, vs1, vs2, 0, is_reg_peek, strict_fp);
            uint8_t p = imm & 31;
            if (p == 0)                    VMFEQ_VV(3, vs1, vs2, VECTOR_UNMASKED);
            else if (p == 1 || p == 17)    VMFLT_VV(3, vs1, vs2, VECTOR_UNMASKED);
            else if (p == 2 || p == 18)    VMFLE_VV(3, vs1, vs2, VECTOR_UNMASKED);
            else if (p == 4)               VMFNE_VV(3, vs1, vs2, VECTOR_UNMASKED);
            else if (p == 13 || p == 29)   VMFLE_VV(3, vs2, vs1, VECTOR_UNMASKED);
            else                           VMFLT_VV(3, vs2, vs1, VECTOR_UNMASKED);
        } else {
            int pred, is_u = 0;
            if (vex.m == VEX_M_0F)        pred = (opcode >= 0x74) ? 0 : 6;
            else if (vex.m == VEX_M_0F38) pred = (opcode == 0x29) ? 0 : 6;
            else { pred = imm & 7; is_u = (opcode == 0x1E || opcode == 0x3E); }
            evex_rv64_set_vl(dyn, ninst, vl, sew);
            if (pred == 0)      VMSEQ_VV(3, vs1, vs2, VECTOR_UNMASKED);
            else if (pred == 1) { if (is_u) VMSLTU_VV(3, vs1, vs2, VECTOR_UNMASKED); else VMSLT_VV(3, vs1, vs2, VECTOR_UNMASKED); }
            else if (pred == 2) { if (is_u) VMSLEU_VV(3, vs1, vs2, VECTOR_UNMASKED); else VMSLE_VV(3, vs1, vs2, VECTOR_UNMASKED); }
            else if (pred == 3) VMXOR_MM(3, 3, 3);
            else if (pred == 4) VMSNE_VV(3, vs1, vs2, VECTOR_UNMASKED);
            else if (pred == 5) { if (is_u) VMSLEU_VV(3, vs2, vs1, VECTOR_UNMASKED); else VMSLE_VV(3, vs2, vs1, VECTOR_UNMASKED); }
            else if (pred == 6) { if (is_u) VMSLTU_VV(3, vs2, vs1, VECTOR_UNMASKED); else VMSLT_VV(3, vs2, vs1, VECTOR_UNMASKED); }
            else                VMXNOR_MM(3, 3, 3);
        }
        if (vex.evex_aaa) {
            evex_rv64_load_k0(dyn, ninst, vex.evex_aaa);
            evex_rv64_set_vl(dyn, ninst, vl, sew);
            VMAND_MM(3, 3, 0);
        }
        evex_rv64_set_vl(dyn, ninst, 1, VECTOR_SEW64);
        VMV_X_S(x5, 3);
        if (vl < 64) {
            MOV64x(x4, (1ULL << vl) - 1);
            AND(x5, x5, x4);
        }
        MOV64x(x4, offsetof(x64emu_t, kreg) + (size_t)kdst * 8);
        ADD(x4, xEmu, x4);
        SD(x5, x4, 0);
        dyn->vector_eew = VECTOR_SEWNA;
        return addr;
    }

    // 9. Conversions: VCVTDQ2PS/PS2DQ/TPS2DQ (0F 5B), VCVTPS2PD/PD2PS (0F 5A),
    //    VCVTDQ2PD/PD2DQ/TPD2DQ (0F E6)
    if (vex.m == VEX_M_0F && vex.evex_v == 0 &&
        ((opcode == 0x5B && !vex.rex.w && (vex.p == VEX_P_NONE || vex.p == VEX_P_66 || vex.p == VEX_P_F3)) ||
         (opcode == 0x5A && ((vex.p == VEX_P_NONE && !vex.rex.w) || (vex.p == VEX_P_66 && vex.rex.w))) ||
         (opcode == 0xE6 && ((vex.p == VEX_P_F3 && !vex.rex.w) || ((vex.p == VEX_P_66 || vex.p == VEX_P_F2) && vex.rex.w))))) {
        if (is_reg_peek && vex.evex_b) return 0; // ER/SAE -> interpreter
        int src_esz, dst_esz, from_int = 0, to_int = 0, trunc = 0;
        if (opcode == 0x5B) {
            src_esz = dst_esz = 4;
            from_int = (vex.p == VEX_P_NONE);
            to_int = !from_int;
            trunc = (vex.p == VEX_P_F3);
        } else if (opcode == 0x5A && !vex.rex.w) {
            src_esz = 4; dst_esz = 8;
        } else if (opcode == 0x5A && vex.rex.w) {
            src_esz = 8; dst_esz = 4;
        } else if (opcode == 0xE6 && !vex.rex.w) {
            src_esz = 4; dst_esz = 8; from_int = 1;
        } else {
            src_esz = 8; dst_esz = 4; to_int = 1; trunc = (vex.p == VEX_P_66);
        }
        int lanes = vlen / (src_esz > dst_esz ? src_esz : dst_esz);
        int src_bytes = lanes * src_esz;
        int dst_bytes = lanes * dst_esz;
        // For narrow mem loads (< 16 bytes, e.g. 128-bit vcvtps2pd loading 8 bytes), handle cleanly.
        INST_NAME(vex.evex_aaa ? "EVEX VCVT {k}" : "EVEX VCVT");
        evex_zmm_cache_enter(dyn, ninst);
        addr++;
        nextop = F8;
        int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        int vs2 = 0;
        addr = evex_rv64_get_src2(dyn, addr, ninst, vex, nextop, src_bytes, src_esz, 1, 1, &pin, &vs2);

        int vm = vex.evex_aaa ? VECTOR_MASKED : VECTOR_UNMASKED;
        if (vex.evex_aaa)
            evex_rv64_load_k0(dyn, ninst, vex.evex_aaa);

        if (from_int && dst_esz == 4) {
            // VCVTDQ2PS: check default MXCSR (RN, masked)
            evex_rv64_mxcsr_controls(dyn, ninst);
            BEQ_MARK(x3, x4);
            evex_rv64_exit_to_interpreter(dyn, ip, ninst);
            MARK;
            evex_rv64_set_vl(dyn, ninst, lanes, VECTOR_SEW32);
            if (strict_fp) FSFLAGSI(0);
            VFCVT_F_X_V(3, vs2, vm);
            if (strict_fp) evex_rv64_check_fp_result(dyn, ip, ninst);
            evex_rv64_commit_vl(dyn, ninst, reg, 3, dst_bytes, 4, vex.evex_aaa, vex.evex_z, &pin);
        } else if (from_int && dst_esz == 8) {
            // VCVTDQ2PD: exact, no FP exceptions. VFWCVT writes even vd=2 (EMUL=2), vs2 != 2.
            int vsrc = vs2;
            if (vsrc == 2 || vsrc == 3) {
                evex_rv64_set_vl(dyn, ninst, lanes, VECTOR_SEW32);
                VMV_V_V(1, vsrc);
                vsrc = 1;
            }
            evex_rv64_set_vl(dyn, ninst, lanes, VECTOR_SEW32);
            VFWCVT_F_X_V(2, vsrc, vm);
            evex_rv64_commit_vl(dyn, ninst, reg, 2, dst_bytes, 8, vex.evex_aaa, vex.evex_z, &pin);
        } else if (src_esz == 4 && dst_esz == 4) {
            // VCVTPS2DQ / VCVTTPS2DQ
            evex_rv64_check_fp_inputs(dyn, ip, ninst, 4, src_bytes, vex.evex_aaa, vs2, 0, 0, is_reg_peek, strict_fp);
            evex_rv64_set_vl(dyn, ninst, lanes, VECTOR_SEW32);
            FSFLAGSI(0);
            if (trunc) VFCVT_RTZ_X_F_V(3, vs2, vm);
            else       VFCVT_X_F_V(3, vs2, vm);
            if (strict_fp) evex_rv64_check_fp_result(dyn, ip, ninst);
            else evex_rv64_fix_ps2dq(dyn, ninst, 3, vex.evex_aaa);
            evex_rv64_commit_vl(dyn, ninst, reg, 3, dst_bytes, 4, vex.evex_aaa, vex.evex_z, &pin);
        } else if (src_esz == 4 && dst_esz == 8) {
            // VCVTPS2PD: check no NaNs/subnormals -> exact widen via VFWCVT_F_F_V
            evex_rv64_check_fp_inputs(dyn, ip, ninst, 4, src_bytes, vex.evex_aaa, vs2, 0, 0, is_reg_peek, strict_fp);
            int vsrc = vs2;
            if (vsrc == 2 || vsrc == 3) {
                evex_rv64_set_vl(dyn, ninst, lanes, VECTOR_SEW32);
                VMV_V_V(1, vsrc);
                vsrc = 1;
            }
            evex_rv64_set_vl(dyn, ninst, lanes, VECTOR_SEW32);
            VFWCVT_F_F_V(2, vsrc, vm);
            evex_rv64_commit_vl(dyn, ninst, reg, 2, dst_bytes, 8, vex.evex_aaa, vex.evex_z, &pin);
        } else {
            // Narrowing from FP64 -> FP32 or INT32: copy vs2 to even v2 (EMUL=2 source for VFNCVT)
            evex_rv64_check_fp_inputs(dyn, ip, ninst, 8, src_bytes, vex.evex_aaa, vs2, 0, 0, is_reg_peek, strict_fp);
            evex_rv64_set_vl(dyn, ninst, lanes, VECTOR_SEW64);
            VMV_V_V(2, vs2);
            evex_rv64_set_vl(dyn, ninst, lanes, VECTOR_SEW32);
            if (strict_fp) FSFLAGSI(0);
            if (to_int) {
                if (trunc) VFNCVT_RTZ_X_F_W(1, 2, vm);
                else       VFNCVT_X_F_W(1, 2, vm);
            } else {
                VFNCVT_F_F_W(1, 2, vm);
            }
            if (strict_fp) evex_rv64_check_fp_result(dyn, ip, ninst);
            else if (to_int) evex_rv64_fix_pd2dq(dyn, ninst, 2, 1, lanes, trunc, vex.evex_aaa);
            evex_rv64_commit_vl(dyn, ninst, reg, 1, dst_bytes, 4, vex.evex_aaa, vex.evex_z, &pin);
        }
        dyn->vector_eew = VECTOR_SEWNA;
        return addr;
    }

    if (vex.m == VEX_M_0F38 && vex.p == VEX_P_66 && (opcode == 0x1A || opcode == 0x1B) &&
        !is_reg_peek && !vex.evex_b && !vex.evex_v) {
        int chunk = opcode == 0x1A ? 16 : 32;
        if (vlen <= chunk) return 0;
        INST_NAME("EVEX VBROADCAST subvector");
        evex_zmm_cache_enter(dyn, ninst);
        ++addr;
        nextop = F8;
        int dst = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        addr = evex_rv64_geted(dyn, addr, ninst, vex.rex, nextop, x3, chunk);
        evex_rv64_set_vl(dyn, ninst, chunk / 8, VECTOR_SEW64);
        VLE64_V(2, x3, VECTOR_UNMASKED, 0);
        evex_rv64_set_vl(dyn, ninst, vlen / 8, VECTOR_SEW64);
        VID_V(1, VECTOR_UNMASKED);
        VAND_VI(1, 1, chunk / 8 - 1, VECTOR_UNMASKED);
        VRGATHER_VV(3, 2, 1, VECTOR_UNMASKED);
        evex_rv64_commit_vl(dyn, ninst, dst, 3, vlen, vex.rex.w ? 8 : 4, 0, 0, &pin);
        dyn->vector_eew = VECTOR_SEWNA;
        return addr;
    }

    if (vex.m == VEX_M_0F3A && vex.p == VEX_P_66 && opcode >= 0x18 && opcode <= 0x1B && !vex.evex_b) {
        int chunk = (opcode & 2) ? 32 : 16;
        int extract = opcode & 1;
        if (vlen <= chunk || (extract && vex.evex_v)) return 0;
        INST_NAME(extract ? "EVEX VEXTRACTF subvector" : "EVEX VINSERTF subvector");
        evex_zmm_cache_enter(dyn, ninst);
        ++addr;
        nextop = F8;
        int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        int rm = (nextop & 7) + (vex.rex.b << 3) + (vex.rex.x << 4);
        if (!is_reg_peek)
            addr = evex_rv64_geted_imm(dyn, addr, ninst, vex.rex, nextop, x3, chunk, 1);
        int lane = F8 & (vlen / chunk - 1);
        int offset = lane * (chunk / 8);
        int esz = vex.rex.w ? 8 : 4;
        if (extract) {
            int src = evex_zmm_acquire(dyn, ninst, reg, &pin, 1, 0);
            evex_rv64_set_vl(dyn, ninst, chunk / 8, VECTOR_SEW64);
            VSLIDEDOWN_VI(3, src, offset, VECTOR_UNMASKED);
            if (is_reg_peek)
                evex_rv64_commit_vl(dyn, ninst, rm, 3, chunk, esz, vex.evex_aaa, vex.evex_z, &pin);
            else
                VSE64_V(3, x3, VECTOR_UNMASKED, 0);
        } else {
            int src1 = evex_zmm_acquire(dyn, ninst, vex.evex_v, &pin, 1, 0);
            int src2 = is_reg_peek ? evex_zmm_acquire(dyn, ninst, rm, &pin, 1, 0) : 2;
            if (!is_reg_peek) {
                evex_rv64_set_vl(dyn, ninst, chunk / 8, VECTOR_SEW64);
                VLE64_V(2, x3, VECTOR_UNMASKED, 0);
            }
            evex_rv64_set_vl(dyn, ninst, vlen / 8, VECTOR_SEW64);
            VMV_V_V(3, src1);
            evex_rv64_set_vl(dyn, ninst, offset + chunk / 8, VECTOR_SEW64);
            VSLIDEUP_VI(3, src2, offset, VECTOR_UNMASKED);
            evex_rv64_commit_vl(dyn, ninst, reg, 3, vlen, esz, vex.evex_aaa, vex.evex_z, &pin);
        }
        dyn->vector_eew = VECTOR_SEWNA;
        return addr;
    }

    int perm_lane_var = vex.m == VEX_M_0F38 && vex.p == VEX_P_66 && opcode == (vex.rex.w ? 0x0D : 0x0C);
    int perm_lane_imm = vex.m == VEX_M_0F3A && vex.p == VEX_P_66 && vex.rex.w && opcode == 0x05;
    int shuffle_pd = vex.m == VEX_M_0F && vex.p == VEX_P_66 && vex.rex.w && opcode == 0xC6;
    int perm_two_tables = vex.m == VEX_M_0F38 && vex.p == VEX_P_66 && opcode == 0x7F;
    if (perm_lane_var || perm_lane_imm || shuffle_pd || perm_two_tables) {
        if ((is_reg_peek && vex.evex_b) || (perm_lane_imm && vex.evex_v)) return 0;
        int esz = vex.rex.w ? 8 : 4;
        int lanes = vlen / esz;
        int sew = evex_rv64_sew(esz);
        int imm_bytes = perm_lane_imm || shuffle_pd;
        INST_NAME(perm_two_tables ? "EVEX VPERMT2" : shuffle_pd ? "EVEX VSHUFPD" : "EVEX VPERMIL");
        evex_zmm_cache_enter(dyn, ninst);
        ++addr;
        nextop = F8;
        int dst = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        int src2;
        addr = evex_rv64_get_src2_imm(dyn, addr, ninst, vex, nextop, vlen, esz, 1, imm_bytes, 2, &pin, &src2);
        int src1 = perm_lane_imm ? 0 : evex_zmm_acquire(dyn, ninst, vex.evex_v, &pin, 1, 0);
        if (perm_two_tables) {
            int table1 = evex_zmm_acquire(dyn, ninst, dst, &pin, 1, 0);
            evex_rv64_set_vl(dyn, ninst, lanes, sew);
            VAND_VI(1, src1, lanes - 1, VECTOR_UNMASKED);
            ADDI(x5, xZR, lanes);
            VAND_VX(5, src1, x5, VECTOR_UNMASKED);
            VMSNE_VI(0, 5, 0, VECTOR_UNMASKED);
            VRGATHER_VV(3, table1, 1, VECTOR_UNMASKED);
            VRGATHER_VV(5, src2, 1, VECTOR_UNMASKED);
            VMERGE_VVM(3, 3, 5);
        } else if (perm_lane_var) {
            int lane_mask = 16 / esz - 1;
            evex_rv64_set_vl(dyn, ninst, lanes, sew);
            VID_V(1, VECTOR_UNMASKED);
            VAND_VI(1, 1, ~lane_mask, VECTOR_UNMASKED);
            if (esz == 8) {
                VSRL_VI(5, src2, 1, VECTOR_UNMASKED);
                VAND_VI(5, 5, 1, VECTOR_UNMASKED);
            } else {
                VAND_VI(5, src2, 3, VECTOR_UNMASKED);
            }
            VOR_VV(1, 1, 5, VECTOR_UNMASKED);
            VRGATHER_VV(3, src1, 1, VECTOR_UNMASKED);
        } else {
            uint8_t imm = F8;
            uint64_t indices = 0;
            for (int i = 0; i < lanes; ++i)
                indices |= (uint64_t)((i & ~1) + ((imm >> i) & 1)) << (8 * i);
            if (shuffle_pd) evex_rv64_mask_bits(dyn, ninst, 0xaa);
            evex_rv64_set_vl(dyn, ninst, 1, VECTOR_SEW64);
            MOV64x(x5, indices);
            VMV_S_X(5, x5);
            evex_rv64_set_vl(dyn, ninst, lanes, VECTOR_SEW64);
            VZEXT_VF8(1, 5, VECTOR_UNMASKED);
            VRGATHER_VV(3, src2, 1, VECTOR_UNMASKED);
            if (shuffle_pd) {
                VRGATHER_VV(5, src1, 1, VECTOR_UNMASKED);
                VMERGE_VVM(3, 5, 3);
            }
        }
        evex_rv64_commit_vl(dyn, ninst, dst, 3, vlen, esz, vex.evex_aaa, vex.evex_z, &pin);
        dyn->vector_eew = VECTOR_SEWNA;
        return addr;
    }

    // 10. Permutations / Shuffles:
    //     66 0F38 16/36 (VPERMPS/PD/D/Q var), 66 0F38 8D W1 (VPERMW),
    //     66 0F 70 W0 (VPSHUFD), 66 0F3A 00/01 W1 (VPERMQ/VPERMPD imm8)
    if ((vex.m == VEX_M_0F38 && vex.p == VEX_P_66 &&
         (((opcode == 0x16 || opcode == 0x36) && vlen >= 32) || (opcode == 0x8D && vex.rex.w))) ||
        (vex.m == VEX_M_0F && vex.p == VEX_P_66 && opcode == 0x70 && !vex.rex.w && vex.evex_v == 0) ||
        (vex.m == VEX_M_0F3A && vex.p == VEX_P_66 && (opcode == 0x00 || opcode == 0x01) && vex.rex.w && vlen >= 32 && vex.evex_v == 0)) {
        if (is_reg_peek && vex.evex_b) return 0;
        int is_var = (vex.m == VEX_M_0F38);
        int esz = (is_var && opcode == 0x8D) ? 2 : (vex.rex.w ? 8 : 4);
        if (vex.evex_b && esz < 4) return 0;
        int nelem = vlen / esz;
        int sew = evex_rv64_sew(esz);

        INST_NAME(is_var ? "EVEX VPERM var" : "EVEX VSHUF/VPERM imm");
        evex_zmm_cache_enter(dyn, ninst);
        addr++;
        nextop = F8;
        int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        if (is_var) {
            int vvvv = vex.evex_v;
            int vidx = evex_zmm_acquire(dyn, ninst, vvvv, &pin, 1, 0);
            int vtbl = 0;
            addr = evex_rv64_get_src2(dyn, addr, ninst, vex, nextop, vlen, esz, (esz >= 4), 2, &pin, &vtbl);
            evex_rv64_set_vl(dyn, ninst, nelem, sew);
            if (nelem - 1 <= 15) {
                VAND_VI(1, vidx, nelem - 1, VECTOR_UNMASKED);
            } else {
                ADDI(x5, xZR, nelem - 1);
                VAND_VX(1, vidx, x5, VECTOR_UNMASKED);
            }
            VRGATHER_VV(3, vtbl, 1, VECTOR_UNMASKED);
            evex_rv64_commit_vl(dyn, ninst, reg, 3, vlen, esz, vex.evex_aaa, vex.evex_z, &pin);
        } else {
            int vsrc = 0;
            addr = evex_rv64_get_src2_imm(dyn, addr, ninst, vex, nextop, vlen, esz, 1, 1, 2, &pin, &vsrc);
            uint8_t imm = F8;
            uint64_t lo = 0, hi = 0;
            for (int i = 0; i < nelem; ++i) {
                int base = i & ~3;
                uint64_t idx = (uint64_t)(base + ((imm >> (2 * (i & 3))) & 3));
                if (i < 8) lo |= (idx << (8 * i));
                else       hi |= (idx << (8 * (i - 8)));
            }
            evex_rv64_set_vl(dyn, ninst, 1, VECTOR_SEW64);
            MOV64x(x5, lo);
            VMV_S_X(5, x5);
            if (nelem > 8) {
                MOV64x(x5, hi);
                VMV_S_X(6, x5);
                evex_rv64_set_vl(dyn, ninst, 2, VECTOR_SEW64);
                VSLIDEUP_VI(5, 6, 1, VECTOR_UNMASKED);
            }
            evex_rv64_set_vl(dyn, ninst, nelem, sew);
            if (esz == 4) VZEXT_VF4(1, 5, VECTOR_UNMASKED);
            else          VZEXT_VF8(1, 5, VECTOR_UNMASKED);
            VRGATHER_VV(3, vsrc, 1, VECTOR_UNMASKED);
            evex_rv64_commit_vl(dyn, ninst, reg, 3, vlen, esz, vex.evex_aaa, vex.evex_z, &pin);
        }
        dyn->vector_eew = VECTOR_SEWNA;
        return addr;
    }

    // 11. Compress / Expand (register forms: 66 0F38 88/89 expand, 8A/8B compress)
    if (vex.m == VEX_M_0F38 && vex.p == VEX_P_66 && !vex.evex_b && vex.evex_v == 0 && is_reg_peek &&
        (opcode == 0x88 || opcode == 0x89 || opcode == 0x8A || opcode == 0x8B)) {
        int is_comp = (opcode >= 0x8A);
        int esz = vex.rex.w ? 8 : 4;
        int nelem = vlen / esz;
        int sew = evex_rv64_sew(esz);
        INST_NAME(is_comp ? "EVEX VCOMPRESS" : "EVEX VEXPAND");
        evex_zmm_cache_enter(dyn, ninst);
        addr++;
        nextop = F8;
        int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        int rm  = (nextop & 7) + (vex.rex.b << 3) + (vex.rex.x << 4);
        int dst_z = is_comp ? rm : reg;
        int src_z = is_comp ? reg : rm;
        int vsrc = evex_zmm_acquire(dyn, ninst, src_z, &pin, 1, 0);
        if (!vex.evex_aaa) {
            evex_rv64_commit_vl(dyn, ninst, dst_z, vsrc, vlen, esz, 0, 0, &pin);
        } else if (is_comp) {
            evex_rv64_load_k0(dyn, ninst, vex.evex_aaa);
            evex_rv64_set_vl(dyn, ninst, nelem, sew);
            VCOMPRESS_VM(3, vsrc, 0);
            VCPOP_M(x5, 0, VECTOR_UNMASKED);
            VID_V(1, VECTOR_UNMASKED);
            VMSLTU_VX(0, 1, x5, VECTOR_UNMASKED);
            int vdst = evex_zmm_acquire(dyn, ninst, dst_z, &pin, vex.evex_z ? 0 : 1, 1);
            if (vlen == 64) {
                evex_rv64_set_vl(dyn, ninst, nelem, sew);
                if (vex.evex_z) VMV_V_I(vdst, 0);
                VMERGE_VVM(vdst, vdst, 3);
            } else {
                evex_rv64_set_vl(dyn, ninst, nelem, sew);
                if (vex.evex_z) VMV_V_I(4, 0);
                else            VMV_V_V(4, vdst);
                VMERGE_VVM(4, 4, 3);
                evex_rv64_set_vl(dyn, ninst, 8, VECTOR_SEW64);
                VMV_V_I(vdst, 0);
                evex_rv64_set_vl(dyn, ninst, vlen / 8, VECTOR_SEW64);
                VMV_V_V(vdst, 4);
            }
        } else {
            evex_rv64_load_k0(dyn, ninst, vex.evex_aaa);
            evex_rv64_set_vl(dyn, ninst, nelem, sew);
            VIOTA_M(1, 0, VECTOR_UNMASKED);
            VRGATHER_VV(3, vsrc, 1, VECTOR_UNMASKED);
            evex_rv64_commit_vl(dyn, ninst, dst_z, 3, vlen, esz, vex.evex_aaa, vex.evex_z, &pin);
        }
        dyn->vector_eew = VECTOR_SEWNA;
        return addr;
    }

    // 12. Gather / Scatter (66 0F38 90..93 gather, A0..A3 scatter; nelem <= 8)
    //     Uses RVV same-page check + VLUXEI64/VSUXEI64 for exact fault-completion semantics.
    if (is_gather_scatter && !vex.evex_b && !vex.evex_z && vex.evex_aaa && vex.v == 0 &&
        !is_reg_peek && (nextop & 7) == 4) {
        int is_scatter = (opcode >= 0xA0);
        int idx_sz = (opcode & 1) ? 8 : 4;
        int val_sz = vex.rex.w ? 8 : 4;
        int nelem = vlen / ((idx_sz > val_sz) ? idx_sz : val_sz);
        if (nelem <= 8) {
            uint8_t sib_peek = PK(2);
            int reg_peek = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
            int vidx_peek = ((sib_peek >> 3) & 7) + (vex.rex.x << 3) + ((vex.evex_v >> 4) << 4);
            if (!is_scatter && reg_peek == vidx_peek) return 0; // #UD

            INST_NAME(is_scatter ? "EVEX VSCATTER" : "EVEX VGATHER");
            evex_zmm_cache_enter(dyn, ninst);
            // Flush and invalidate cached ZMMs before gather/scatter writes x64emu_t directly.
            evex_zmm_flush(dyn, ninst, 0);
            addr++;
            nextop = F8;
            int mod = nextop >> 6;
            uint8_t sib = F8;
            int scale_sh = sib >> 6;
            int sibbase = sib & 7;
            int reg = reg_peek;
            int vidx_reg = vidx_peek;

            // Compute base + disp into x3
            if (sibbase == 5 && mod == 0) {
                MOV64x(x3, (int64_t)F32S);
            } else {
                MV(x3, TO_NAT(sibbase + (vex.rex.b << 3)));
            }
            int64_t disp = (mod == 1) ? ((int64_t)F8S * val_sz) : (mod == 2) ? (int64_t)F32S : 0;
            if (disp) {
                if (disp >= -2048 && disp <= 2047) ADDI(x3, x3, disp);
                else { MOV64x(x4, disp); ADD(x3, x3, x4); }
            }

            // Load indices into v2 (even reg for EMUL=2 when val_sz==4) as 64-bit byte offsets
            // Note: raw_load_zmm clobbers x5, so do it before loading active mask into x5.
            evex_rv64_raw_load_zmm(dyn, ninst, vidx_reg, 1, 5);
            evex_rv64_set_vl(dyn, ninst, nelem, VECTOR_SEW64);
            if (idx_sz == 4) VSEXT_VF2(2, 1, VECTOR_UNMASKED);
            else             VMV_V_V(2, 1);
            if (scale_sh) VSLL_VI(2, 2, scale_sh, VECTOR_UNMASKED);

            // Load active mask (kreg[aaa] & ((1<<nelem)-1)) into x5 and v0
            MOV64x(x4, offsetof(x64emu_t, kreg) + (size_t)vex.evex_aaa * 8);
            ADD(x4, xEmu, x4);
            LD(x5, x4, 0);
            MOV64x(x6, (1ULL << nelem) - 1);
            AND(x5, x5, x6);
            evex_rv64_set_vl(dyn, ninst, 1, VECTOR_SEW64);
            VMV_S_X(0, x5);

            // If active mask is empty, skip memory access (still zero upper bits for gather)
            BEQZ_MARKi(x5, 1);
            evex_rv64_set_vl(dyn, ninst, nelem, VECTOR_SEW64);

            // Same-4KB-page check across all active lanes:
            // v5 = ea = base + offset; v6 = ea >> 12; v7 = (ea + val_sz - 1) >> 12
            VADD_VX(5, 2, x3, VECTOR_UNMASKED);
            VSRL_VI(6, 5, 12, VECTOR_UNMASKED);
            VADD_VI(7, 5, val_sz - 1, VECTOR_UNMASKED);
            VSRL_VI(7, 7, 12, VECTOR_UNMASKED);
            // Extract first active lane's page number into x6
            VFIRST_M(x6, 0, VECTOR_UNMASKED);
            VSLIDEDOWN_VX(1, 6, x6, VECTOR_UNMASKED);
            evex_rv64_set_vl(dyn, ninst, 1, VECTOR_SEW64);
            VMV_X_S(x6, 1);
            evex_rv64_set_vl(dyn, ninst, nelem, VECTOR_SEW64);
            // Check if any active lane has page(ea) != x6 or page(ea+val_sz-1) != x6
            VMSNE_VX(1, 6, x6, VECTOR_UNMASKED);
            VMSNE_VX(5, 7, x6, VECTOR_UNMASKED);
            VMOR_MM(1, 1, 5);
            VMAND_MM(1, 1, 0);
            VFIRST_M(x6, 1, VECTOR_UNMASKED);
            BLT_MARKi(x6, xZR, 2);
            // Spans multiple 4KB pages -> interpreter for exact partial-completion fault state
            evex_rv64_exit_to_interpreter(dyn, ip, ninst);

            MARKi(2);
            dyn->evex_vl_cfg = -1;
            // Commit masked kreg before memory op so a page fault on lane 0 sees exact kreg
            SD(x5, x4, 0);
            evex_rv64_raw_load_zmm(dyn, ninst, reg, 4, 5);
            if (!is_scatter) {
                // Zero upper bytes above nelem*val_sz before load (matches interpreter fault state)
                int written_bytes = nelem * val_sz;
                if (written_bytes < 64) {
                    evex_rv64_set_vl(dyn, ninst, 8, VECTOR_SEW64);
                    VMV_V_I(5, 0);
                    evex_rv64_set_vl(dyn, ninst, written_bytes / 8, VECTOR_SEW64);
                    VMV_V_V(5, 4);
                    evex_rv64_set_vl(dyn, ninst, 8, VECTOR_SEW64);
                    VMV_V_V(4, 5);
                    evex_rv64_raw_store_zmm(dyn, ninst, reg, 4, 5);
                }
                evex_rv64_set_vl(dyn, ninst, nelem, evex_rv64_sew(val_sz));
                VLUXEI64_V(4, 2, x3, VECTOR_MASKED, 0);
                evex_rv64_raw_store_zmm(dyn, ninst, reg, 4, 5);
            } else {
                evex_rv64_set_vl(dyn, ninst, nelem, evex_rv64_sew(val_sz));
                VSUXEI64_V(4, 2, x3, VECTOR_MASKED, 0);
            }
            B_MARK4_nocond;

            MARKi(1);
            dyn->evex_vl_cfg = -1;
            // Empty mask: still zero upper bytes of dst for gather
            if (!is_scatter) {
                int written_bytes = nelem * val_sz;
                if (written_bytes < 64) {
                    evex_rv64_raw_load_zmm(dyn, ninst, reg, 4, 5);
                    evex_rv64_set_vl(dyn, ninst, 8, VECTOR_SEW64);
                    VMV_V_I(5, 0);
                    evex_rv64_set_vl(dyn, ninst, written_bytes / 8, VECTOR_SEW64);
                    VMV_V_V(5, 4);
                    evex_rv64_raw_store_zmm(dyn, ninst, reg, 5, 6);
                }
            }

            MARK4;
            dyn->evex_vl_cfg = -1;
            // Clear kreg[aaa] = 0 upon completion
            SD(xZR, x4, 0);
            dyn->vector_eew = VECTOR_SEWNA;
            return addr;
        }
    }

    return 0;
}

#endif // _DYNAREC_RV64_EVEX_H_
