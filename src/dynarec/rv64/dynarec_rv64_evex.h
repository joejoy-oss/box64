// SPDX-License-Identifier: MIT
// RV64 DynaRec RVV 1.0 (VLEN=512, LMUL=1) translator for hot 512-bit EVEX opcodes.
// Features:
//  - 12-slot cross-instruction ZMM register cache (v16..v27) with LRU eviction
//    and automatic flush at non-EVEX instructions, branches, and block boundaries.
//  - Cross-instruction VSETIVLI elision via dyn->evex_vl_cfg.
//  - Register-form masked {k}/{z} translation via RVV v0 + vmerge.vvm.
#ifndef _DYNAREC_RV64_EVEX_H_
#define _DYNAREC_RV64_EVEX_H_

// Emit VSETIVLI only when (vl, sew) differs from dyn->evex_vl_cfg.
static inline void evex_rv64_set_vl(dynarec_rv64_t* dyn, int ninst, int vl, int sew)
{
    int16_t cfg = (int16_t)((vl << 4) | sew);
    if (dyn->evex_vl_cfg != cfg) {
        VSETIVLI(xZR, vl, (sew << 3) | VECTOR_LMUL1);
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
// Flushes legacy FPU/SSE/AVX cache once via BARRIER(BARRIER_FLOAT).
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
// `pin_mask` is a bitmask of slots (0..11) that must not be evicted in this instruction.
// `load_if_miss`: 1 to load from x64emu_t on miss, 0 for overwrite-only destinations.
// `mark_dirty`: 1 if caller will modify the returned RVV register.
static int evex_zmm_acquire(dynarec_rv64_t* dyn, int ninst, int z,
                            uint32_t* pin_mask, int load_if_miss, int mark_dirty)
{
    // Bump ages for LRU
    for (int i = 0; i < 12; ++i)
        if (dyn->evex_zmm_slot[i] >= 0 && dyn->evex_zmm_age[i] < 250)
            dyn->evex_zmm_age[i]++;

    // 1. Check hit
    for (int i = 0; i < 12; ++i) {
        if (dyn->evex_zmm_slot[i] == z) {
            dyn->evex_zmm_age[i] = 0;
            if (mark_dirty) dyn->evex_zmm_dirty[i] = 1;
            *pin_mask |= (1U << i);
            return 16 + i;
        }
    }

    // 2. Find free slot or evict oldest unpinned slot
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
            // Prefer evicting clean slots before dirty ones at equal age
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

// Apply optional AVX-512 {k}/{z} mask to `vres` and commit into cached ZMM `dst_reg`.
static void evex_rv64_commit_masked(dynarec_rv64_t* dyn, int ninst, int dst_reg, int vres,
                                    int esz, int aaa, int zeroing, uint32_t* pin_mask)
{
    int vdst = evex_zmm_acquire(dyn, ninst, dst_reg, pin_mask, (aaa && !zeroing) ? 1 : 0, 1);
    if (!aaa) {
        if (vdst != vres) {
            evex_rv64_set_vl(dyn, ninst, 8, VECTOR_SEW64);
            VMV_V_V(vdst, vres);
        }
        return;
    }
    // Load kreg[aaa] into RVV mask register v0.
    MOV64x(x5, offsetof(x64emu_t, kreg) + (size_t)aaa * 8);
    ADD(x5, xEmu, x5);
    LD(x5, x5, 0);
    evex_rv64_set_vl(dyn, ninst, 1, VECTOR_SEW64);
    VMV_S_X(0, x5);

    int vl  = (esz == 4) ? 16 : 8;
    int sew = (esz == 4) ? VECTOR_SEW32 : VECTOR_SEW64;
    evex_rv64_set_vl(dyn, ninst, vl, sew);
    if (zeroing)
        VMV_V_I(vdst, 0);
    VMERGE_VVM(vdst, vdst, vres);
}

// Load 512-bit src2 (cached reg, full-vector mem, or {1toN} broadcast mem).
// Returns RVV reg index in *out_vr (either a cached v16..v27 or scratch `vscratch`).
static uintptr_t evex_rv64_get_src2(dynarec_rv64_t* dyn, uintptr_t addr, int ninst,
                                    vex_t vex, uint8_t nextop, int esz, int allow_bcast,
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
            evex_rv64_set_vl(dyn, ninst, 16, VECTOR_SEW32);
            VMV_V_X(vscratch, x5);
        } else {
            LD(x5, x3, 0);
            evex_rv64_set_vl(dyn, ninst, 8, VECTOR_SEW64);
            VMV_V_X(vscratch, x5);
        }
        *out_vr = vscratch;
        return addr;
    }
    addr = evex_rv64_geted(dyn, addr, ninst, vex.rex, nextop, x3, 64);
    evex_rv64_set_vl(dyn, ninst, 8, VECTOR_SEW64);
    VLE64_V(vscratch, x3, VECTOR_UNMASKED, 0);
    *out_vr = vscratch;
    return addr;
}

// Translate hot 512-bit EVEX opcodes to native RVV 1.0 (VLEN=512, LMUL=1).
static uintptr_t dynarec64_EVEX(dynarec_rv64_t* dyn, uintptr_t addr, uintptr_t ip, int ninst,
                                vex_t vex, int* ok, int* need_epilog)
{
    (void)ip;
    (void)ok;
    (void)need_epilog;

    if (!cpuext.vector || cpuext.vlen < 64) return 0;
    if (vex.ll != 2 || vex.rex.is67 || vex.rex.is32bits || vex.rex.offset)
        return 0;
    if (vex.evex_z && !vex.evex_aaa)
        return 0;

    uint8_t opcode = PK(0);
    uint8_t nextop = PK(1);
    int is_reg_peek = ((nextop >> 6) == 3);
    if (vex.evex_aaa && !is_reg_peek)
        return 0;

    rex_t rex = vex.rex;
    (void)rex;
    uint32_t pin = 0;

    // 1. 512-bit vector moves (0F: 10/11/28/29/6F/7F)
    if (vex.m == VEX_M_0F &&
        (((opcode == 0x10 || opcode == 0x11 || opcode == 0x28 || opcode == 0x29) &&
          ((vex.p == VEX_P_NONE && !vex.rex.w) || (vex.p == VEX_P_66 && vex.rex.w))) ||
         ((opcode == 0x6F || opcode == 0x7F) &&
          (vex.p == VEX_P_66 || vex.p == VEX_P_F3)))) {
        if (vex.evex_b || vex.evex_v != 0) return 0;
        int store = (opcode == 0x11 || opcode == 0x29 || opcode == 0x7F);
        int esz = vex.rex.w ? 8 : 4;
        INST_NAME(vex.evex_aaa ? "EVEX VMOV512 {k}" : "EVEX VMOV512");
        evex_zmm_cache_enter(dyn, ninst);
        addr++;
        nextop = F8;
        int mod = nextop >> 6;
        int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        if (!store) {
            if (mod == 3) {
                int rm = (nextop & 7) + (vex.rex.b << 3) + (vex.rex.x << 4);
                int vsrc = evex_zmm_acquire(dyn, ninst, rm, &pin, 1, 0);
                evex_rv64_commit_masked(dyn, ninst, reg, vsrc, esz, vex.evex_aaa, vex.evex_z, &pin);
            } else {
                int vdst = evex_zmm_acquire(dyn, ninst, reg, &pin, 0, 1);
                addr = evex_rv64_geted(dyn, addr, ninst, vex.rex, nextop, x3, 64);
                evex_rv64_set_vl(dyn, ninst, 8, VECTOR_SEW64);
                VLE64_V(vdst, x3, VECTOR_UNMASKED, 0);
            }
        } else {
            int vsrc = evex_zmm_acquire(dyn, ninst, reg, &pin, 1, 0);
            if (mod == 3) {
                int rm = (nextop & 7) + (vex.rex.b << 3) + (vex.rex.x << 4);
                evex_rv64_commit_masked(dyn, ninst, rm, vsrc, esz, vex.evex_aaa, vex.evex_z, &pin);
            } else {
                addr = evex_rv64_geted(dyn, addr, ninst, vex.rex, nextop, x3, 64);
                evex_rv64_set_vl(dyn, ninst, 8, VECTOR_SEW64);
                VSE64_V(vsrc, x3, VECTOR_UNMASKED, 0);
            }
        }
        dyn->vector_eew = VECTOR_SEWNA;
        return addr;
    }

    // 2. 512-bit FP add/sub/mul/div & bitwise and/or/xor
    if (vex.m == VEX_M_0F &&
        ((((opcode == 0x54 || opcode == 0x56 || opcode == 0x57 || opcode == 0x58 ||
            opcode == 0x59 || opcode == 0x5C || opcode == 0x5E) &&
           ((vex.p == VEX_P_NONE && !vex.rex.w) || (vex.p == VEX_P_66 && vex.rex.w))) ||
          ((opcode == 0xDB || opcode == 0xEB || opcode == 0xEF) && vex.p == VEX_P_66)))) {
        int is_bit = (opcode == 0x54 || opcode == 0x56 || opcode == 0x57 ||
                      opcode == 0xDB || opcode == 0xEB || opcode == 0xEF);
        int esz = vex.rex.w ? 8 : 4;
        if (is_reg_peek && vex.evex_b) return 0;
        INST_NAME(vex.evex_aaa ? "EVEX BINOP512 {k}" : "EVEX BINOP512");
        evex_zmm_cache_enter(dyn, ninst);
        addr++;
        nextop = F8;
        int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        int vvvv = vex.evex_v;
        int vs1 = evex_zmm_acquire(dyn, ninst, vvvv, &pin, 1, 0);
        int vs2 = 0;
        addr = evex_rv64_get_src2(dyn, addr, ninst, vex, nextop, esz, 1, 2, &pin, &vs2);
        int vout = vex.evex_aaa ? 3 : evex_zmm_acquire(dyn, ninst, reg, &pin, 0, 1);
        if (is_bit) {
            evex_rv64_set_vl(dyn, ninst, 8, VECTOR_SEW64);
            if (opcode == 0x54 || opcode == 0xDB)      VAND_VV(vout, vs1, vs2, VECTOR_UNMASKED);
            else if (opcode == 0x56 || opcode == 0xEB) VOR_VV(vout, vs1, vs2, VECTOR_UNMASKED);
            else                                       VXOR_VV(vout, vs1, vs2, VECTOR_UNMASKED);
        } else {
            evex_rv64_set_vl(dyn, ninst, (esz == 4) ? 16 : 8, (esz == 4) ? VECTOR_SEW32 : VECTOR_SEW64);
            if (opcode == 0x58)      VFADD_VV(vout, vs1, vs2, VECTOR_UNMASKED);
            else if (opcode == 0x5C) VFSUB_VV(vout, vs1, vs2, VECTOR_UNMASKED);
            else if (opcode == 0x5E) VFDIV_VV(vout, vs1, vs2, VECTOR_UNMASKED);
            else                     VFMUL_VV(vout, vs1, vs2, VECTOR_UNMASKED);
        }
        if (vex.evex_aaa)
            evex_rv64_commit_masked(dyn, ninst, reg, vout, esz, vex.evex_aaa, vex.evex_z, &pin);
        dyn->vector_eew = VECTOR_SEWNA;
        return addr;
    }

    // 3. 512-bit broadcasts (66 0F38: 18 vbroadcastss, 19 vbroadcastsd)
    if (vex.m == VEX_M_0F38 && vex.p == VEX_P_66 &&
        ((opcode == 0x18 && !vex.rex.w) || (opcode == 0x19 && vex.rex.w))) {
        if (vex.evex_b || vex.evex_v != 0) return 0;
        int esz = (opcode == 0x19) ? 8 : 4;
        INST_NAME(vex.evex_aaa ? "EVEX VBROADCAST512 {k}" : "EVEX VBROADCAST512");
        evex_zmm_cache_enter(dyn, ninst);
        addr++;
        nextop = F8;
        int mod = nextop >> 6;
        int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        if (mod == 3) {
            int rm = (nextop & 7) + (vex.rex.b << 3) + (vex.rex.x << 4);
            // If source is cached, extract lane 0 via vmv.x.s; otherwise load from emu
            int cached_rm = -1;
            for (int i = 0; i < 12; ++i)
                if (dyn->evex_zmm_slot[i] == rm) { cached_rm = 16 + i; break; }
            if (cached_rm >= 0) {
                evex_rv64_set_vl(dyn, ninst, 1, (esz == 4) ? VECTOR_SEW32 : VECTOR_SEW64);
                VMV_X_S(x5, cached_rm);
            } else {
                MOV64x(x5, (rm >= 16) ? (offsetof(x64emu_t, zmm_ext) + (size_t)(rm - 16) * 64)
                                      : (offsetof(x64emu_t, ymm256) + (size_t)rm * 32));
                ADD(x5, xEmu, x5);
                if (esz == 4) LW(x5, x5, 0);
                else          LD(x5, x5, 0);
            }
        } else {
            addr = evex_rv64_geted(dyn, addr, ninst, vex.rex, nextop, x3, esz);
            if (esz == 4) LW(x5, x3, 0);
            else          LD(x5, x3, 0);
        }
        int vout = vex.evex_aaa ? 1 : evex_zmm_acquire(dyn, ninst, reg, &pin, 0, 1);
        evex_rv64_set_vl(dyn, ninst, (esz == 4) ? 16 : 8, (esz == 4) ? VECTOR_SEW32 : VECTOR_SEW64);
        VMV_V_X(vout, x5);
        if (vex.evex_aaa)
            evex_rv64_commit_masked(dyn, ninst, reg, vout, esz, vex.evex_aaa, vex.evex_z, &pin);
        dyn->vector_eew = VECTOR_SEWNA;
        return addr;
    }

    // 4. 512-bit FP FMA (66 0F38: 98/A8/B8, 9A/AA/BA, 9C/AC/BC, 9E/AE/BE)
    // For the hottest OpenBLAS form (Bx=231, unmasked, dst!=src): accumulates IN-PLACE
    // directly into the cached RVV register (1 single VFMACC.VV instruction on cache hit!).
    if (vex.m == VEX_M_0F38 && vex.p == VEX_P_66 &&
        (opcode == 0x98 || opcode == 0xA8 || opcode == 0xB8 ||
         opcode == 0x9A || opcode == 0xAA || opcode == 0xBA ||
         opcode == 0x9C || opcode == 0xAC || opcode == 0xBC ||
         opcode == 0x9E || opcode == 0xAE || opcode == 0xBE)) {
        if (is_reg_peek && vex.evex_b) return 0;
        int esz = vex.rex.w ? 8 : 4;
        INST_NAME(vex.evex_aaa ? "EVEX VFMA512 {k}" : "EVEX VFMA512");
        evex_zmm_cache_enter(dyn, ninst);
        addr++;
        nextop = F8;
        int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        int vvvv = vex.evex_v;
        int form = (opcode >> 4) & 0xF;
        int low  = opcode & 0xF;

        int vr1 = evex_zmm_acquire(dyn, ninst, reg,  &pin, 1, (!vex.evex_aaa && form == 0xB) ? 1 : 0);
        int vr2 = evex_zmm_acquire(dyn, ninst, vvvv, &pin, 1, 0);
        int vr3 = 0;
        addr = evex_rv64_get_src2(dyn, addr, ninst, vex, nextop, esz, 1, 2, &pin, &vr3);

        int vl  = (esz == 4) ? 16 : 8;
        int sew = (esz == 4) ? VECTOR_SEW32 : VECTOR_SEW64;
        evex_rv64_set_vl(dyn, ninst, vl, sew);

        int vd, vs1, vs2;
        if (!vex.evex_aaa && form == 0xB) {
            // Fast in-place 231: vr1 += vr2 * vr3 (zero copies!)
            vd = vr1; vs1 = vr2; vs2 = vr3;
        } else {
            // Compute into scratch v3 so we don't clobber cached vr1/vr2/vr3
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
            evex_rv64_commit_masked(dyn, ninst, reg, 3, esz, vex.evex_aaa, vex.evex_z, &pin);
        dyn->vector_eew = VECTOR_SEWNA;
        return addr;
    }

    return 0;
}

#endif // _DYNAREC_RV64_EVEX_H_
