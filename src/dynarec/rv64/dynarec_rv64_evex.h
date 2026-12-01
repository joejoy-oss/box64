// SPDX-License-Identifier: MIT
// RV64 DynaRec RVV 1.0 (VLEN=512, LMUL=1) translator for hot 512-bit EVEX opcodes.
// Supports unmasked and register-form masked {k}/{z} via RVV v0 + vmerge.vvm,
// plus local vsetivli elision. Untranslated forms return 0 to fall back to DEFAULT.
#ifndef _DYNAREC_RV64_EVEX_H_
#define _DYNAREC_RV64_EVEX_H_

// Emit VSETIVLI only when (vl, sew) differs from *cur_cfg.
static inline void evex_rv64_set_vl(dynarec_rv64_t* dyn, int ninst, int vl, int sew, int* cur_cfg)
{
    int cfg = (vl << 4) | sew;
    if (*cur_cfg != cfg) {
        VSETIVLI(xZR, vl, (sew << 3) | VECTOR_LMUL1);
        *cur_cfg = cfg;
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

// Load 512-bit ZMM register `n` (0..31) into RVV vector register `vd` (VLEN=512, LMUL=1).
static void evex_rv64_load_zmm(dynarec_rv64_t* dyn, int ninst, int n, int vd, int vtmp, int* cur_cfg)
{
    if (n >= 16) {
        evex_rv64_set_vl(dyn, ninst, 8, VECTOR_SEW64, cur_cfg);
        MOV64x(x5, offsetof(x64emu_t, zmm_ext) + (size_t)(n - 16) * 64);
        ADD(x5, xEmu, x5);
        VLE64_V(vd, x5, VECTOR_UNMASKED, 0);
    } else {
        evex_rv64_set_vl(dyn, ninst, 4, VECTOR_SEW64, cur_cfg);
        MOV64x(x5, offsetof(x64emu_t, ymm256) + (size_t)n * 32);
        ADD(x5, xEmu, x5);
        VLE64_V(vd, x5, VECTOR_UNMASKED, 0);
        MOV64x(x5, offsetof(x64emu_t, zmm_hi) + (size_t)n * 32);
        ADD(x5, xEmu, x5);
        VLE64_V(vtmp, x5, VECTOR_UNMASKED, 0);
        evex_rv64_set_vl(dyn, ninst, 8, VECTOR_SEW64, cur_cfg);
        VSLIDEUP_VI(vd, vtmp, 4, VECTOR_UNMASKED);
    }
}

// Store RVV vector register `vs` (512 bits) back to ZMM register `n` (0..31).
static void evex_rv64_store_zmm(dynarec_rv64_t* dyn, int ninst, int n, int vs, int vtmp, int* cur_cfg)
{
    if (n >= 16) {
        evex_rv64_set_vl(dyn, ninst, 8, VECTOR_SEW64, cur_cfg);
        MOV64x(x5, offsetof(x64emu_t, zmm_ext) + (size_t)(n - 16) * 64);
        ADD(x5, xEmu, x5);
        VSE64_V(vs, x5, VECTOR_UNMASKED, 0);
    } else {
        evex_rv64_set_vl(dyn, ninst, 4, VECTOR_SEW64, cur_cfg);
        MOV64x(x5, offsetof(x64emu_t, ymm256) + (size_t)n * 32);
        ADD(x5, xEmu, x5);
        VSE64_V(vs, x5, VECTOR_UNMASKED, 0);
        evex_rv64_set_vl(dyn, ninst, 8, VECTOR_SEW64, cur_cfg);
        VSLIDEDOWN_VI(vtmp, vs, 4, VECTOR_UNMASKED);
        evex_rv64_set_vl(dyn, ninst, 4, VECTOR_SEW64, cur_cfg);
        MOV64x(x5, offsetof(x64emu_t, zmm_hi) + (size_t)n * 32);
        ADD(x5, xEmu, x5);
        VSE64_V(vtmp, x5, VECTOR_UNMASKED, 0);
    }
}

// Store `vres` (512 bits) into `dst_reg` with optional AVX-512 {k} / {k}{z} masking via RVV v0.
// Uses v4, v5 as scratch vector registers (vres must be in v1..v3).
static void evex_rv64_store_zmm_masked(dynarec_rv64_t* dyn, int ninst, int dst_reg, int vres,
                                       int esz, int aaa, int zeroing, int* cur_cfg)
{
    if (!aaa) {
        evex_rv64_store_zmm(dyn, ninst, dst_reg, vres, 4, cur_cfg);
        return;
    }
    // Load kreg[aaa] into RVV mask register v0.
    MOV64x(x5, offsetof(x64emu_t, kreg) + (size_t)aaa * 8);
    ADD(x5, xEmu, x5);
    LD(x5, x5, 0);
    evex_rv64_set_vl(dyn, ninst, 1, VECTOR_SEW64, cur_cfg);
    VMV_S_X(0, x5);

    int vl  = (esz == 4) ? 16 : 8;
    int sew = (esz == 4) ? VECTOR_SEW32 : VECTOR_SEW64;
    if (zeroing) {
        evex_rv64_set_vl(dyn, ninst, vl, sew, cur_cfg);
        VMV_V_I(4, 0);
    } else {
        evex_rv64_load_zmm(dyn, ninst, dst_reg, 4, 5, cur_cfg);
        evex_rv64_set_vl(dyn, ninst, vl, sew, cur_cfg);
    }
    // v4[i] = v0[i] ? vres[i] : v4[i]
    VMERGE_VVM(4, 4, vres);
    evex_rv64_store_zmm(dyn, ninst, dst_reg, 4, 5, cur_cfg);
}

// Load 512-bit src2 (reg, full-vector mem, or {1toN} broadcast mem) into `vd`.
static uintptr_t evex_rv64_load_src2(dynarec_rv64_t* dyn, uintptr_t addr, int ninst,
                                     vex_t vex, uint8_t nextop, int esz, int allow_bcast,
                                     int vd, int vtmp, int* cur_cfg)
{
    int mod = nextop >> 6;
    if (mod == 3) {
        if (vex.evex_b) return 0; // ER/SAE -> interpreter
        int rm = (nextop & 7) + (vex.rex.b << 3) + (vex.rex.x << 4);
        if (rm > 31) return 0;
        evex_rv64_load_zmm(dyn, ninst, rm, vd, vtmp, cur_cfg);
        return addr;
    }
    if (vex.evex_b) {
        if (!allow_bcast) return 0;
        addr = evex_rv64_geted(dyn, addr, ninst, vex.rex, nextop, x3, esz);
        if (esz == 4) {
            LW(x5, x3, 0);
            evex_rv64_set_vl(dyn, ninst, 16, VECTOR_SEW32, cur_cfg);
            VMV_V_X(vd, x5);
        } else {
            LD(x5, x3, 0);
            evex_rv64_set_vl(dyn, ninst, 8, VECTOR_SEW64, cur_cfg);
            VMV_V_X(vd, x5);
        }
        return addr;
    }
    addr = evex_rv64_geted(dyn, addr, ninst, vex.rex, nextop, x3, 64);
    evex_rv64_set_vl(dyn, ninst, 8, VECTOR_SEW64, cur_cfg);
    VLE64_V(vd, x3, VECTOR_UNMASKED, 0);
    return addr;
}

// Translate hot 512-bit EVEX opcodes to native RVV 1.0 (VLEN=512, LMUL=1).
// Masked memory loads/stores fall back to interpreter to preserve exact fault suppression.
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
    // Keep masked memory operands in interpreter for exact AVX-512 fault suppression.
    if (vex.evex_aaa && !is_reg_peek)
        return 0;

    rex_t rex = vex.rex;
    (void)rex;
    int cur_cfg = -1;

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
        BARRIER(BARRIER_FLOAT);
        addr++;
        nextop = F8;
        int mod = nextop >> 6;
        int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        if (!store) {
            if (mod == 3) {
                int rm = (nextop & 7) + (vex.rex.b << 3) + (vex.rex.x << 4);
                evex_rv64_load_zmm(dyn, ninst, rm, 1, 4, &cur_cfg);
            } else {
                addr = evex_rv64_geted(dyn, addr, ninst, vex.rex, nextop, x3, 64);
                evex_rv64_set_vl(dyn, ninst, 8, VECTOR_SEW64, &cur_cfg);
                VLE64_V(1, x3, VECTOR_UNMASKED, 0);
            }
            evex_rv64_store_zmm_masked(dyn, ninst, reg, 1, esz, vex.evex_aaa, vex.evex_z, &cur_cfg);
        } else {
            evex_rv64_load_zmm(dyn, ninst, reg, 1, 4, &cur_cfg);
            if (mod == 3) {
                int rm = (nextop & 7) + (vex.rex.b << 3) + (vex.rex.x << 4);
                evex_rv64_store_zmm_masked(dyn, ninst, rm, 1, esz, vex.evex_aaa, vex.evex_z, &cur_cfg);
            } else {
                addr = evex_rv64_geted(dyn, addr, ninst, vex.rex, nextop, x3, 64);
                evex_rv64_set_vl(dyn, ninst, 8, VECTOR_SEW64, &cur_cfg);
                VSE64_V(1, x3, VECTOR_UNMASKED, 0);
            }
        }
        dyn->vector_eew = VECTOR_SEWNA;
        return addr;
    }

    // 2. 512-bit FP add/sub/mul/div & bitwise and/or/xor (0F: 54/56/57/58/59/5C/5E, 66 0F DB/EB/EF)
    if (vex.m == VEX_M_0F &&
        ((((opcode == 0x54 || opcode == 0x56 || opcode == 0x57 || opcode == 0x58 ||
            opcode == 0x59 || opcode == 0x5C || opcode == 0x5E) &&
           ((vex.p == VEX_P_NONE && !vex.rex.w) || (vex.p == VEX_P_66 && vex.rex.w))) ||
          ((opcode == 0xDB || opcode == 0xEB || opcode == 0xEF) && vex.p == VEX_P_66)))) {
        int is_bit = (opcode == 0x54 || opcode == 0x56 || opcode == 0x57 ||
                      opcode == 0xDB || opcode == 0xEB || opcode == 0xEF);
        int esz = vex.rex.w ? 8 : 4;
        if (is_reg_peek && vex.evex_b) return 0; // ER/SAE -> interpreter
        INST_NAME(vex.evex_aaa ? "EVEX BINOP512 {k}" : "EVEX BINOP512");
        BARRIER(BARRIER_FLOAT);
        addr++;
        nextop = F8;
        int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        int vvvv = vex.evex_v;
        evex_rv64_load_zmm(dyn, ninst, vvvv, 1, 4, &cur_cfg);
        addr = evex_rv64_load_src2(dyn, addr, ninst, vex, nextop, esz, 1, 2, 4, &cur_cfg);
        if (is_bit) {
            evex_rv64_set_vl(dyn, ninst, 8, VECTOR_SEW64, &cur_cfg);
            if (opcode == 0x54 || opcode == 0xDB)      VAND_VV(3, 1, 2, VECTOR_UNMASKED);
            else if (opcode == 0x56 || opcode == 0xEB) VOR_VV(3, 1, 2, VECTOR_UNMASKED);
            else                                       VXOR_VV(3, 1, 2, VECTOR_UNMASKED);
        } else {
            evex_rv64_set_vl(dyn, ninst, (esz == 4) ? 16 : 8, (esz == 4) ? VECTOR_SEW32 : VECTOR_SEW64, &cur_cfg);
            if (opcode == 0x58)      VFADD_VV(3, 1, 2, VECTOR_UNMASKED);
            else if (opcode == 0x5C) VFSUB_VV(3, 1, 2, VECTOR_UNMASKED);
            else if (opcode == 0x5E) VFDIV_VV(3, 1, 2, VECTOR_UNMASKED);
            else                     VFMUL_VV(3, 1, 2, VECTOR_UNMASKED);
        }
        evex_rv64_store_zmm_masked(dyn, ninst, reg, 3, esz, vex.evex_aaa, vex.evex_z, &cur_cfg);
        dyn->vector_eew = VECTOR_SEWNA;
        return addr;
    }

    // 3. 512-bit broadcasts (66 0F38: 18 vbroadcastss, 19 vbroadcastsd)
    if (vex.m == VEX_M_0F38 && vex.p == VEX_P_66 &&
        ((opcode == 0x18 && !vex.rex.w) || (opcode == 0x19 && vex.rex.w))) {
        if (vex.evex_b || vex.evex_v != 0) return 0;
        int esz = (opcode == 0x19) ? 8 : 4;
        INST_NAME(vex.evex_aaa ? "EVEX VBROADCAST512 {k}" : "EVEX VBROADCAST512");
        BARRIER(BARRIER_FLOAT);
        addr++;
        nextop = F8;
        int mod = nextop >> 6;
        int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        if (mod == 3) {
            int rm = (nextop & 7) + (vex.rex.b << 3) + (vex.rex.x << 4);
            if (rm >= 16) {
                MOV64x(x5, offsetof(x64emu_t, zmm_ext) + (size_t)(rm - 16) * 64);
            } else {
                MOV64x(x5, offsetof(x64emu_t, ymm256) + (size_t)rm * 32);
            }
            ADD(x5, xEmu, x5);
            if (esz == 4) LW(x5, x5, 0);
            else          LD(x5, x5, 0);
        } else {
            addr = evex_rv64_geted(dyn, addr, ninst, vex.rex, nextop, x3, esz);
            if (esz == 4) LW(x5, x3, 0);
            else          LD(x5, x3, 0);
        }
        evex_rv64_set_vl(dyn, ninst, (esz == 4) ? 16 : 8, (esz == 4) ? VECTOR_SEW32 : VECTOR_SEW64, &cur_cfg);
        VMV_V_X(1, x5);
        evex_rv64_store_zmm_masked(dyn, ninst, reg, 1, esz, vex.evex_aaa, vex.evex_z, &cur_cfg);
        dyn->vector_eew = VECTOR_SEWNA;
        return addr;
    }

    // 4. 512-bit FP FMA (66 0F38: 98/A8/B8, 9A/AA/BA, 9C/AC/BC, 9E/AE/BE)
    if (vex.m == VEX_M_0F38 && vex.p == VEX_P_66 &&
        (opcode == 0x98 || opcode == 0xA8 || opcode == 0xB8 ||
         opcode == 0x9A || opcode == 0xAA || opcode == 0xBA ||
         opcode == 0x9C || opcode == 0xAC || opcode == 0xBC ||
         opcode == 0x9E || opcode == 0xAE || opcode == 0xBE)) {
        if (is_reg_peek && vex.evex_b) return 0; // ER/SAE -> interpreter
        int esz = vex.rex.w ? 8 : 4;
        INST_NAME(vex.evex_aaa ? "EVEX VFMA512 {k}" : "EVEX VFMA512");
        BARRIER(BARRIER_FLOAT);
        addr++;
        nextop = F8;
        int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        int vvvv = vex.evex_v;
        evex_rv64_load_zmm(dyn, ninst, reg,  1, 4, &cur_cfg);
        evex_rv64_load_zmm(dyn, ninst, vvvv, 2, 4, &cur_cfg);
        addr = evex_rv64_load_src2(dyn, addr, ninst, vex, nextop, esz, 1, 3, 4, &cur_cfg);

        evex_rv64_set_vl(dyn, ninst, (esz == 4) ? 16 : 8, (esz == 4) ? VECTOR_SEW32 : VECTOR_SEW64, &cur_cfg);

        int form = (opcode >> 4) & 0xF;
        int low  = opcode & 0xF;
        int vd, vs1, vs2;
        if (form == 0x9)      { vd = 2; vs1 = 1; vs2 = 3; }
        else if (form == 0xA) { vd = 3; vs1 = 2; vs2 = 1; }
        else                  { vd = 1; vs1 = 2; vs2 = 3; }

        if (low == 0x8)      VFMACC_VV(vd, vs2, vs1, VECTOR_UNMASKED);
        else if (low == 0xA) VFMSAC_VV(vd, vs2, vs1, VECTOR_UNMASKED);
        else if (low == 0xC) VFNMSAC_VV(vd, vs2, vs1, VECTOR_UNMASKED);
        else                 VFNMACC_VV(vd, vs2, vs1, VECTOR_UNMASKED);

        evex_rv64_store_zmm_masked(dyn, ninst, reg, vd, esz, vex.evex_aaa, vex.evex_z, &cur_cfg);
        dyn->vector_eew = VECTOR_SEWNA;
        return addr;
    }

    return 0;
}

#endif // _DYNAREC_RV64_EVEX_H_
