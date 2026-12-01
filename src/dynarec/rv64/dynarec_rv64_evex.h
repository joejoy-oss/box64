// SPDX-License-Identifier: MIT
// RV64 DynaRec RVV 1.0 (VLEN=512, LMUL=1) translator for EVEX (AVX-512F/BW/DQ/VL).
// Features:
//  - 12-slot cross-instruction ZMM register cache (v16..v27) with LRU eviction
//    and automatic flush at non-EVEX instructions, branches, and block boundaries.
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
static uintptr_t evex_rv64_geted(dynarec_rv64_t* dyn, uintptr_t addr, int ninst,
                                 rex_t rex, uint8_t nextop, int ed, int disp8_scale)
{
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
        MOV64x(ed, (int64_t)addr + (int64_t)d32);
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

// Initialize the 12-slot ZMM cache on entry to an EVEX run.
static inline void evex_zmm_cache_enter(dynarec_rv64_t* dyn, int ninst)
{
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
        if (zeroing)
            VMV_V_I(vdst, 0);
        VMERGE_VVM(vdst, vdst, vres);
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
static uintptr_t evex_rv64_get_src2(dynarec_rv64_t* dyn, uintptr_t addr, int ninst,
                                    vex_t vex, uint8_t nextop, int vlen, int esz, int allow_bcast,
                                    int vscratch, uint32_t* pin_mask, int* out_vr)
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
        addr = evex_rv64_geted(dyn, addr, ninst, vex.rex, nextop, x3, esz);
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
    addr = evex_rv64_geted(dyn, addr, ninst, vex.rex, nextop, x3, vlen);
    evex_rv64_set_vl(dyn, ninst, vlen / 8, VECTOR_SEW64);
    VLE64_V(vscratch, x3, VECTOR_UNMASKED, 0);
    *out_vr = vscratch;
    return addr;
}

// Translate hot 128/256/512-bit EVEX opcodes to native RVV 1.0 (VLEN=512, LMUL=1).
static uintptr_t dynarec64_EVEX(dynarec_rv64_t* dyn, uintptr_t addr, uintptr_t ip, int ninst,
                                vex_t vex, int* ok, int* need_epilog)
{
    (void)ip;
    (void)ok;
    (void)need_epilog;

    if (!cpuext.vector || cpuext.vlen < 64) return 0;
    if (vex.ll > 2 || vex.rex.is67 || vex.rex.is32bits || vex.rex.offset)
        return 0;
    if (vex.evex_z && !vex.evex_aaa)
        return 0;

    int vlen = 16 << vex.ll; // 16, 32, or 64 bytes
    uint8_t opcode = PK(0);
    uint8_t nextop = PK(1);
    int is_reg_peek = ((nextop >> 6) == 3);
    // Masked memory ops need fault suppression -> interpreter fallback.
    if (vex.evex_aaa && !is_reg_peek)
        return 0;

    rex_t rex = vex.rex;
    (void)rex;
    uint32_t pin = 0;

    // 1. 128/256/512-bit vector moves (0F: 10/11/28/29/6F/7F including vmovdqu8/16)
    if (vex.m == VEX_M_0F &&
        (((opcode == 0x10 || opcode == 0x11 || opcode == 0x28 || opcode == 0x29) &&
          ((vex.p == VEX_P_NONE && !vex.rex.w) || (vex.p == VEX_P_66 && vex.rex.w))) ||
         ((opcode == 0x6F || opcode == 0x7F) &&
          (vex.p == VEX_P_66 || vex.p == VEX_P_F3 || vex.p == VEX_P_F2)))) {
        if (vex.evex_b || vex.evex_v != 0) return 0;
        int store = (opcode == 0x11 || opcode == 0x29 || opcode == 0x7F);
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
                int vdst = evex_zmm_acquire(dyn, ninst, reg, &pin, 0, 1);
                addr = evex_rv64_geted(dyn, addr, ninst, vex.rex, nextop, x3, vlen);
                if (vlen < 64) {
                    evex_rv64_set_vl(dyn, ninst, 8, VECTOR_SEW64);
                    VMV_V_I(vdst, 0);
                }
                evex_rv64_set_vl(dyn, ninst, vlen / 8, VECTOR_SEW64);
                VLE64_V(vdst, x3, VECTOR_UNMASKED, 0);
            }
        } else {
            int vsrc = evex_zmm_acquire(dyn, ninst, reg, &pin, 1, 0);
            if (mod == 3) {
                int rm = (nextop & 7) + (vex.rex.b << 3) + (vex.rex.x << 4);
                evex_rv64_commit_vl(dyn, ninst, rm, vsrc, vlen, esz, vex.evex_aaa, vex.evex_z, &pin);
            } else {
                addr = evex_rv64_geted(dyn, addr, ninst, vex.rex, nextop, x3, vlen);
                evex_rv64_set_vl(dyn, ninst, vlen / 8, VECTOR_SEW64);
                VSE64_V(vsrc, x3, VECTOR_UNMASKED, 0);
            }
        }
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
        int vout = (vex.evex_aaa || vlen < 64) ? 3 : evex_zmm_acquire(dyn, ninst, reg, &pin, 0, 1);
        evex_rv64_set_vl(dyn, ninst, vlen / esz, evex_rv64_sew(esz));
        VFSQRT_V(vout, vs2, VECTOR_UNMASKED);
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
        int vout = (vex.evex_aaa || vlen < 64) ? 3 : evex_zmm_acquire(dyn, ninst, reg, &pin, 0, 1);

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
            evex_rv64_set_vl(dyn, ninst, vlen / esz, evex_rv64_sew(esz));
            if (opcode == 0x58)      VFADD_VV(vout, vs1, vs2, VECTOR_UNMASKED);
            else if (opcode == 0x5C) VFSUB_VV(vout, vs1, vs2, VECTOR_UNMASKED);
            else if (opcode == 0x5E) VFDIV_VV(vout, vs1, vs2, VECTOR_UNMASKED);
            else                     VFMUL_VV(vout, vs1, vs2, VECTOR_UNMASKED);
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
        int fast_inplace = (!vex.evex_aaa && vlen == 64 && form == 0xB);

        int vr1 = evex_zmm_acquire(dyn, ninst, reg,  &pin, 1, fast_inplace ? 1 : 0);
        int vr2 = evex_zmm_acquire(dyn, ninst, vvvv, &pin, 1, 0);
        int vr3 = 0;
        addr = evex_rv64_get_src2(dyn, addr, ninst, vex, nextop, vlen, esz, 1, 2, &pin, &vr3);

        evex_rv64_set_vl(dyn, ninst, vlen / esz, evex_rv64_sew(esz));

        int vd, vs1, vs2;
        if (fast_inplace) {
            vd = vr1; vs1 = vr2; vs2 = vr3;
        } else {
            vd = 3;
            if (form == 0x9)      { VMV_V_V(3, vr2); vs1 = vr1; vs2 = vr3; }
            else if (form == 0xA) { VMV_V_V(3, vr3); vs1 = vr2; vs2 = vr1; }
            else                  { VMV_V_V(3, vr1); vs1 = vr2; vs2 = vr3; }
        }

        if (low == 0x8)      VFMACC_VV(vd, vs2, vs1, VECTOR_UNMASKED);
        else if (low == 0xA) VFMSAC_VV(vd, vs2, vs1, VECTOR_UNMASKED);
        else if (low == 0xC) VFNMSAC_VV(vd, vs2, vs1, VECTOR_UNMASKED);
        else                 VFNMACC_VV(vd, vs2, vs1, VECTOR_UNMASKED);

        if (vd == 3)
            evex_rv64_commit_vl(dyn, ninst, reg, 3, vlen, esz, vex.evex_aaa, vex.evex_z, &pin);
        dyn->vector_eew = VECTOR_SEWNA;
        return addr;
    }

    return 0;
}

#endif // _DYNAREC_RV64_EVEX_H_
