// SPDX-License-Identifier: MIT
// Unified EVEX (AVX-512F/BW/DQ/VL) interpreter helpers and dispatcher.
//
// Internal linkage (header-only) so dual compilation of x64runavx.c
// (interpreter + libdynarec.a) does not produce duplicate symbols.
// Include *after* modrm.h so F8/F8S/F32S/PK are in scope.
#ifndef _X64RUN_AVX_EVEX_H
#define _X64RUN_AVX_EVEX_H

#ifndef TEST_INTERPRETER

#include <math.h>

// Vector length in bytes from EVEX.L'L (0->16, 1->32, 2->64).
static inline int evex_vlen(vex_t vex)
{
    return 16 << vex.ll;
}

// Compute 64-bit effective address with EVEX compressed disp8 * scale.
// Local variable must stay named `addr` for F8/F8S/F32S macros.
static uintptr_t evex_ea_scaled(x64emu_t* emu, uintptr_t* addr_p, rex_t rex, uint8_t nextop, int disp8_scale)
{
    uintptr_t addr = *addr_p;
    uint8_t mod = nextop >> 6;
    uint8_t m = nextop & 7;
    uintptr_t base;

    if(m == 4) {
        uint8_t sib = F8;
        uint8_t sibbase = sib & 7;
        if(sibbase == 5 && mod == 0)
            base = (uint64_t)(int64_t)F32S;
        else
            base = emu->regs[sibbase + (rex.b << 3)].q[0];
        base += emu->sbiidx[((sib >> 3) & 7) + (rex.x << 3)]->sq[0] << (sib >> 6);
        if(mod == 1)      base += (uintptr_t)((int64_t)F8S * disp8_scale);
        else if(mod == 2) base += (uintptr_t)(int64_t)F32S;
        base += rex.offset;
    } else if(mod == 0 && m == 5) {
        int32_t disp = F32S;
        base = (uint64_t)(int64_t)disp + addr;
    } else {
        base = emu->regs[m + (rex.b << 3)].q[0];
        if(mod == 1)      base += (uintptr_t)((int64_t)F8S * disp8_scale);
        else if(mod == 2) base += (uintptr_t)(int64_t)F32S;
        base += rex.offset;
    }
    *addr_p = addr;
    return base;
}

// Write `vlen` bytes of `res` into destination ZMM register `dst`, applying
// opmask `{k}` / `{k}{z}` per element of size `esz` bytes, and ALWAYS zeroing
// upper bits [511 : vlen*8] per EVEX architecture semantics.
static inline void evex_write_reg(x64emu_t* emu, int dst, const uint64_t res[8],
                                  int vlen, int esz, int aaa, int zeroing)
{
    uint64_t out[8] = {0};
    int nelem = vlen / esz;

    if(aaa) {
        uint64_t msk = emu->kreg[aaa];
        if(zeroing) {
            for(int e = 0; e < nelem; ++e) {
                if((msk >> e) & 1)
                    memcpy((uint8_t*)out + e * esz, (const uint8_t*)res + e * esz, esz);
            }
        } else {
            uint64_t cur[8];
            getZMM(emu, dst, cur);
            for(int e = 0; e < nelem; ++e) {
                const uint8_t* srcp = ((msk >> e) & 1) ? (const uint8_t*)res : (const uint8_t*)cur;
                memcpy((uint8_t*)out + e * esz, srcp + e * esz, esz);
            }
        }
    } else {
        memcpy(out, res, vlen);
    }
    // Bytes [vlen..63] remain 0 in `out`, enforcing EVEX upper-bit zeroing.
    setZMM(emu, dst, out);
}

// Load source operand (register, broadcast memory, or full-vector memory with
// AVX-512 fault suppression for masked-off lanes).
static inline int evex_load_src2(x64emu_t* emu, vex_t vex, uintptr_t* addr_p,
                                 uint8_t nextop, int vlen, int esz, int allow_bcast,
                                 uint64_t out[8])
{
    int mod = nextop >> 6;
    int is_reg = (mod == 3);
    int nelem = vlen / esz;
    uint64_t lane_mask = (nelem >= 64) ? ~0ULL : ((1ULL << nelem) - 1);
    uint64_t active = vex.evex_aaa ? (emu->kreg[vex.evex_aaa] & lane_mask) : lane_mask;

    memset(out, 0, 64);
    if(is_reg) {
        int rm = (nextop & 7) + (vex.rex.b << 3) + (vex.rex.x << 4);
        if(rm > 31) return 0;
        // Register form with evex_b=1 means embedded rounding/SAE (not handled here yet).
        if(vex.evex_b) return 0;
        getZMM(emu, rm, out);
        return 1;
    }

    if(vex.evex_b) {
        if(!allow_bcast) return 0;
        uintptr_t ea = evex_ea_scaled(emu, addr_p, vex.rex, nextop, esz);
        if(active) {
            uint64_t val = 0;
            memcpy(&val, (const void*)ea, esz);
            for(int e = 0; e < nelem; ++e)
                memcpy((uint8_t*)out + e * esz, &val, esz);
        }
        return 1;
    }

    uintptr_t ea = evex_ea_scaled(emu, addr_p, vex.rex, nextop, vlen);
    if(vex.evex_aaa) {
        for(int e = 0; e < nelem; ++e) {
            if((active >> e) & 1)
                memcpy((uint8_t*)out + e * esz, (const uint8_t*)ea + e * esz, esz);
        }
    } else {
        memcpy(out, (const void*)ea, vlen);
    }
    return 1;
}

// Full-vector EVEX move (128/256/512-bit) with fault-suppressed masked load/store.
static uintptr_t evex_do_mov(x64emu_t* emu, vex_t vex, uintptr_t addr, int store, int esz)
{
    uint8_t nextop, mod;
    int reg, rm, is_reg, vlen, nelem;
    uint64_t buf[8] = {0};

    if(vex.evex_b || vex.rex.is67 || vex.rex.is32bits || vex.evex_v != 0)
        return 0;
    if(vex.evex_z && !vex.evex_aaa)
        return 0;

    nextop = F8;
    mod = nextop >> 6;
    reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    is_reg = (mod == 3);
    rm = (nextop & 7) + (vex.rex.b << 3) + (is_reg ? (vex.rex.x << 4) : 0);
    if(reg > 31 || (is_reg && rm > 31))
        return 0;
    if(vex.evex_z && !is_reg && store)
        return 0;

    vlen = evex_vlen(vex);
    nelem = vlen / esz;

    if(!store) {
        if(!evex_load_src2(emu, vex, &addr, nextop, vlen, esz, 0, buf))
            return 0;
        evex_write_reg(emu, reg, buf, vlen, esz, vex.evex_aaa, vex.evex_z);
    } else {
        getZMM(emu, reg, buf);
        if(is_reg) {
            evex_write_reg(emu, rm, buf, vlen, esz, vex.evex_aaa, vex.evex_z);
        } else {
            uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, vlen);
            if(vex.evex_aaa) {
                uint64_t msk = emu->kreg[vex.evex_aaa];
                for(int e = 0; e < nelem; ++e) {
                    if((msk >> e) & 1)
                        memcpy((uint8_t*)ea + e * esz, (const uint8_t*)buf + e * esz, esz);
                }
            } else {
                memcpy((void*)ea, buf, vlen);
            }
        }
    }
    return addr;
}

// EVEX packed binary FP / integer / bitwise ops (0F map).
static uintptr_t evex_do_binop_0f(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode, int esz, int is_fp)
{
    if(vex.rex.is67 || vex.rex.is32bits) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;

    uint8_t nextop = F8;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int vvvv = vex.evex_v;
    if(reg > 31 || vvvv > 31) return 0;

    int vlen = evex_vlen(vex);
    int nelem = vlen / esz;
    uint64_t s1[8], s2[8], res[8] = {0};
    getZMM(emu, vvvv, s1);
    if(!evex_load_src2(emu, vex, &addr, nextop, vlen, esz, 1, s2))
        return 0;

    if(is_fp && esz == 4) {
        const float* a = (const float*)s1;
        const float* b = (const float*)s2;
        float* d = (float*)res;
        uint32_t* du = (uint32_t*)res;
        const uint32_t* au = (const uint32_t*)s1;
        const uint32_t* bu = (const uint32_t*)s2;
        for(int i = 0; i < nelem; ++i) {
            switch(opcode) {
                case 0x54: du[i] = au[i] & bu[i]; break;
                case 0x55: du[i] = (~au[i]) & bu[i]; break;
                case 0x56: du[i] = au[i] | bu[i]; break;
                case 0x57: du[i] = au[i] ^ bu[i]; break;
                case 0x58: d[i] = a[i] + b[i]; break;
                case 0x59: d[i] = a[i] * b[i]; break;
                case 0x5C: d[i] = a[i] - b[i]; break;
                case 0x5D: d[i] = (a[i] < b[i]) ? a[i] : b[i]; break;
                case 0x5E: d[i] = a[i] / b[i]; break;
                case 0x5F: d[i] = (a[i] > b[i]) ? a[i] : b[i]; break;
                default: return 0;
            }
        }
    } else if(is_fp && esz == 8) {
        const double* a = (const double*)s1;
        const double* b = (const double*)s2;
        double* d = (double*)res;
        for(int i = 0; i < nelem; ++i) {
            switch(opcode) {
                case 0x54: res[i] = s1[i] & s2[i]; break;
                case 0x55: res[i] = (~s1[i]) & s2[i]; break;
                case 0x56: res[i] = s1[i] | s2[i]; break;
                case 0x57: res[i] = s1[i] ^ s2[i]; break;
                case 0x58: d[i] = a[i] + b[i]; break;
                case 0x59: d[i] = a[i] * b[i]; break;
                case 0x5C: d[i] = a[i] - b[i]; break;
                case 0x5D: d[i] = (a[i] < b[i]) ? a[i] : b[i]; break;
                case 0x5E: d[i] = a[i] / b[i]; break;
                case 0x5F: d[i] = (a[i] > b[i]) ? a[i] : b[i]; break;
                default: return 0;
            }
        }
    } else if(!is_fp && esz == 4) {
        const uint32_t* a = (const uint32_t*)s1;
        const uint32_t* b = (const uint32_t*)s2;
        uint32_t* d = (uint32_t*)res;
        for(int i = 0; i < nelem; ++i) {
            switch(opcode) {
                case 0xDB: d[i] = a[i] & b[i]; break;
                case 0xDF: d[i] = (~a[i]) & b[i]; break;
                case 0xEB: d[i] = a[i] | b[i]; break;
                case 0xEF: d[i] = a[i] ^ b[i]; break;
                case 0xFA: d[i] = a[i] - b[i]; break;
                case 0xFE: d[i] = a[i] + b[i]; break;
                default: return 0;
            }
        }
    } else if(!is_fp && esz == 8) {
        for(int i = 0; i < nelem; ++i) {
            switch(opcode) {
                case 0xDB: res[i] = s1[i] & s2[i]; break;
                case 0xDF: res[i] = (~s1[i]) & s2[i]; break;
                case 0xEB: res[i] = s1[i] | s2[i]; break;
                case 0xEF: res[i] = s1[i] ^ s2[i]; break;
                case 0xD4: res[i] = s1[i] + s2[i]; break;
                case 0xFB: res[i] = s1[i] - s2[i]; break;
                default: return 0;
            }
        }
    } else {
        return 0;
    }

    evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
    return addr;
}

// EVEX packed FMA (66 0F38:
//   96/A6/B6 fmaddsub, 97/A7/B7 fmsubadd,
//   98/A8/B8 fmadd,    9A/AA/BA fmsub,
//   9C/AC/BC fnmadd,   9E/AE/BE fnmsub).
static uintptr_t evex_do_fma(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode)
{
    if(vex.rex.is67 || vex.rex.is32bits) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;

    uint8_t nextop = F8;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int vvvv = vex.evex_v;
    if(reg > 31 || vvvv > 31) return 0;

    int esz = vex.rex.w ? 8 : 4;
    int vlen = evex_vlen(vex);
    int nelem = vlen / esz;
    uint64_t r1[8], r2[8], r3[8], res[8] = {0};
    getZMM(emu, reg, r1);
    getZMM(emu, vvvv, r2);
    if(!evex_load_src2(emu, vex, &addr, nextop, vlen, esz, 1, r3))
        return 0;

    // Form: 9x=132 (r1*r3 +/- r2), Ax=213 (r2*r1 +/- r3), Bx=231 (r2*r3 +/- r1)
    int form = (opcode >> 4) & 0xF; // 9, 0xA, 0xB
    int low  = opcode & 0xF;
    int alt  = (low == 6 || low == 7);
    int sub  = (low == 0xA || low == 0xE);
    int neg  = (low == 0xC || low == 0xE);

    if(esz == 4) {
        const float *f1 = (const float*)r1, *f2 = (const float*)r2, *f3 = (const float*)r3;
        float* fd = (float*)res;
        for(int i = 0; i < nelem; ++i) {
            float m1, m2, ad;
            if(form == 0x9)      { m1 = f1[i]; m2 = f3[i]; ad = f2[i]; }
            else if(form == 0xA) { m1 = f2[i]; m2 = f1[i]; ad = f3[i]; }
            else                 { m1 = f2[i]; m2 = f3[i]; ad = f1[i]; }
            if(alt) {
                // fmaddsub (6): odd=add, even=sub; fmsubadd (7): odd=sub, even=add
                int do_sub = (low == 6) ? ((i & 1) == 0) : ((i & 1) != 0);
                if(do_sub) ad = -ad;
            } else {
                if(neg) m1 = -m1;
                if(sub) ad = -ad;
            }
            fd[i] = fmaf(m1, m2, ad);
        }
    } else {
        const double *d1 = (const double*)r1, *d2 = (const double*)r2, *d3 = (const double*)r3;
        double* dd = (double*)res;
        for(int i = 0; i < nelem; ++i) {
            double m1, m2, ad;
            if(form == 0x9)      { m1 = d1[i]; m2 = d3[i]; ad = d2[i]; }
            else if(form == 0xA) { m1 = d2[i]; m2 = d1[i]; ad = d3[i]; }
            else                 { m1 = d2[i]; m2 = d3[i]; ad = d1[i]; }
            if(alt) {
                int do_sub = (low == 6) ? ((i & 1) == 0) : ((i & 1) != 0);
                if(do_sub) ad = -ad;
            } else {
                if(neg) m1 = -m1;
                if(sub) ad = -ad;
            }
            dd[i] = fma(m1, m2, ad);
        }
    }

    evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
    return addr;
}

// EVEX unpack (vunpcklps/hps/lpd/hpd) and duplicate (vmovsldup/vmovshdup/vmovddup).
static uintptr_t evex_do_unpck_dup(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode, int esz, int is_dup)
{
    if(vex.rex.is67 || vex.rex.is32bits) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;
    if(is_dup && (vex.evex_b || vex.evex_v != 0)) return 0;

    uint8_t nextop = F8;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int vvvv = vex.evex_v;
    if(reg > 31 || vvvv > 31) return 0;

    int vlen = evex_vlen(vex);
    uint64_t s1[8] = {0}, s2[8] = {0}, res[8] = {0};

    if(is_dup) {
        if(opcode == 0x12 && esz == 8 && vlen == 16 && (nextop >> 6) != 3) {
            // 128-bit vmovddup loads 8 bytes (disp8*8) and duplicates into both 64-bit lanes.
            uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, 8);
            uint64_t active = vex.evex_aaa ? (emu->kreg[vex.evex_aaa] & 3) : 3;
            if(active) {
                uint64_t v = 0;
                memcpy(&v, (const void*)ea, 8);
                res[0] = v; res[1] = v;
            }
        } else {
            if(!evex_load_src2(emu, vex, &addr, nextop, vlen, esz, 0, s2))
                return 0;
            if(esz == 4) {
                const uint32_t* s = (const uint32_t*)s2;
                uint32_t* d = (uint32_t*)res;
                int odd = (opcode == 0x16); // vmovshdup vs vmovsldup
                for(int i = 0; i < vlen / 4; i += 2) {
                    d[i] = d[i + 1] = s[i + odd];
                }
            } else {
                for(int i = 0; i < vlen / 8; i += 2) {
                    res[i] = res[i + 1] = s2[i];
                }
            }
        }
    } else {
        getZMM(emu, vvvv, s1);
        if(!evex_load_src2(emu, vex, &addr, nextop, vlen, esz, 1, s2))
            return 0;
        int high = (opcode == 0x15);
        int lanes128 = vlen / 16;
        if(esz == 4) {
            const uint32_t *a = (const uint32_t*)s1, *b = (const uint32_t*)s2;
            uint32_t* d = (uint32_t*)res;
            for(int l = 0; l < lanes128; ++l) {
                int base = l * 4;
                int off = high ? 2 : 0;
                d[base + 0] = a[base + off + 0];
                d[base + 1] = b[base + off + 0];
                d[base + 2] = a[base + off + 1];
                d[base + 3] = b[base + off + 1];
            }
        } else {
            for(int l = 0; l < lanes128; ++l) {
                int base = l * 2;
                res[base + 0] = s1[base + high];
                res[base + 1] = s2[base + high];
            }
        }
    }

    evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
    return addr;
}

// EVEX vshufps (0F C6 W0) / vshufpd (66 0F C6 W1).
static uintptr_t evex_do_shufp(x64emu_t* emu, vex_t vex, uintptr_t addr, int esz)
{
    if(vex.rex.is67 || vex.rex.is32bits) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;

    uint8_t nextop = F8;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int vvvv = vex.evex_v;
    if(reg > 31 || vvvv > 31) return 0;

    int vlen = evex_vlen(vex);
    uint64_t s1[8], s2[8], res[8] = {0};
    getZMM(emu, vvvv, s1);
    if(!evex_load_src2(emu, vex, &addr, nextop, vlen, esz, 1, s2))
        return 0;
    uint8_t imm = F8;

    int lanes128 = vlen / 16;
    if(esz == 4) {
        const uint32_t *a = (const uint32_t*)s1, *b = (const uint32_t*)s2;
        uint32_t* d = (uint32_t*)res;
        for(int l = 0; l < lanes128; ++l) {
            int base = l * 4;
            d[base + 0] = a[base + ((imm >> 0) & 3)];
            d[base + 1] = a[base + ((imm >> 2) & 3)];
            d[base + 2] = b[base + ((imm >> 4) & 3)];
            d[base + 3] = b[base + ((imm >> 6) & 3)];
        }
    } else {
        for(int l = 0; l < lanes128; ++l) {
            int base = l * 2;
            res[base + 0] = s1[base + ((imm >> (2 * l)) & 1)];
            res[base + 1] = s2[base + ((imm >> (2 * l + 1)) & 1)];
        }
    }

    evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
    return addr;
}

// EVEX vshuff32x4 / vshuff64x2 (66 0F3A 23) and vshufi32x4 / vshufi64x2 (66 0F3A 43).
static uintptr_t evex_do_shuf128(x64emu_t* emu, vex_t vex, uintptr_t addr)
{
    if(vex.rex.is67 || vex.rex.is32bits) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;
    int vlen = evex_vlen(vex);
    if(vlen < 32) return 0;

    uint8_t nextop = F8;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int vvvv = vex.evex_v;
    if(reg > 31 || vvvv > 31) return 0;

    int esz = vex.rex.w ? 8 : 4;
    uint64_t s1[8], s2[8], res[8] = {0};
    getZMM(emu, vvvv, s1);
    if(!evex_load_src2(emu, vex, &addr, nextop, vlen, esz, 1, s2))
        return 0;
    uint8_t imm = F8;

    if(vlen == 32) {
        memcpy((uint8_t*)res + 0,  (const uint8_t*)s1 + 16 * ((imm >> 0) & 1), 16);
        memcpy((uint8_t*)res + 16, (const uint8_t*)s2 + 16 * ((imm >> 1) & 1), 16);
    } else {
        memcpy((uint8_t*)res + 0,  (const uint8_t*)s1 + 16 * ((imm >> 0) & 3), 16);
        memcpy((uint8_t*)res + 16, (const uint8_t*)s1 + 16 * ((imm >> 2) & 3), 16);
        memcpy((uint8_t*)res + 32, (const uint8_t*)s2 + 16 * ((imm >> 4) & 3), 16);
        memcpy((uint8_t*)res + 48, (const uint8_t*)s2 + 16 * ((imm >> 6) & 3), 16);
    }

    evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
    return addr;
}

// EVEX permutes:
//   66 0F38 0C/0D (vpermilps/pd var), 16 (vpermps/pd var), 77 (vpermi2ps/pd), 7F (vpermt2ps/pd)
//   66 0F3A 01 (vpermpd imm), 04 (vpermilps imm), 05 (vpermilpd imm)
static uintptr_t evex_do_perm(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode, int is_0f3a)
{
    if(vex.rex.is67 || vex.rex.is32bits) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;

    uint8_t nextop = F8;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int vvvv = vex.evex_v;
    if(reg > 31 || vvvv > 31) return 0;

    int vlen = evex_vlen(vex);
    int esz = vex.rex.w ? 8 : 4;
    int nelem = vlen / esz;
    uint64_t r1[8] = {0}, r2[8] = {0}, r3[8] = {0}, res[8] = {0};

    if(is_0f3a) {
        if(vex.evex_v != 0) return 0;
        if(opcode == 0x01 && (!vex.rex.w || vlen < 32)) return 0;
        if(opcode == 0x04 && vex.rex.w) return 0;
        if(opcode == 0x05 && !vex.rex.w) return 0;
        if(!evex_load_src2(emu, vex, &addr, nextop, vlen, esz, 1, r3))
            return 0;
        uint8_t imm = F8;
        if(opcode == 0x01) { // vpermpd imm8 (per 256-bit lane)
            for(int l = 0; l < vlen / 32; ++l) {
                int base = l * 4;
                for(int k = 0; k < 4; ++k)
                    res[base + k] = r3[base + ((imm >> (2 * k)) & 3)];
            }
        } else if(opcode == 0x04) { // vpermilps imm8 (per 128-bit lane)
            const uint32_t* s = (const uint32_t*)r3;
            uint32_t* d = (uint32_t*)res;
            for(int l = 0; l < vlen / 16; ++l) {
                int base = l * 4;
                for(int k = 0; k < 4; ++k)
                    d[base + k] = s[base + ((imm >> (2 * k)) & 3)];
            }
        } else { // 0x05 vpermilpd imm8 (per 128-bit lane)
            for(int l = 0; l < vlen / 16; ++l) {
                int base = l * 2;
                res[base + 0] = r3[base + ((imm >> (2 * l)) & 1)];
                res[base + 1] = r3[base + ((imm >> (2 * l + 1)) & 1)];
            }
        }
        evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
        return addr;
    }

    // 66 0F38 variable permutes
    if(opcode == 0x0C || opcode == 0x0D) { // vpermilps (W0) / vpermilpd (W1)
        if((opcode == 0x0C && vex.rex.w) || (opcode == 0x0D && !vex.rex.w)) return 0;
        getZMM(emu, vvvv, r2);
        if(!evex_load_src2(emu, vex, &addr, nextop, vlen, esz, 1, r3)) return 0;
        if(esz == 4) {
            const uint32_t *s = (const uint32_t*)r2, *idx = (const uint32_t*)r3;
            uint32_t* d = (uint32_t*)res;
            for(int l = 0; l < vlen / 16; ++l) {
                int base = l * 4;
                for(int k = 0; k < 4; ++k)
                    d[base + k] = s[base + (idx[base + k] & 3)];
            }
        } else {
            for(int l = 0; l < vlen / 16; ++l) {
                int base = l * 2;
                for(int k = 0; k < 2; ++k)
                    res[base + k] = r2[base + ((r3[base + k] >> 1) & 1)];
            }
        }
    } else if(opcode == 0x16) { // vpermps (W0) / vpermpd (W1), >=256-bit
        if(vlen < 32) return 0;
        getZMM(emu, vvvv, r2); // indices
        if(!evex_load_src2(emu, vex, &addr, nextop, vlen, esz, 1, r3)) return 0; // table
        if(esz == 4) {
            const uint32_t *idx = (const uint32_t*)r2, *tbl = (const uint32_t*)r3;
            uint32_t* d = (uint32_t*)res;
            uint32_t m = (uint32_t)(nelem - 1);
            for(int i = 0; i < nelem; ++i) d[i] = tbl[idx[i] & m];
        } else {
            uint64_t m = (uint64_t)(nelem - 1);
            for(int i = 0; i < nelem; ++i) res[i] = r3[r2[i] & m];
        }
    } else if(opcode == 0x77 || opcode == 0x7F) { // vpermi2ps/pd (77), vpermt2ps/pd (7F)
        getZMM(emu, reg, r1);
        getZMM(emu, vvvv, r2);
        if(!evex_load_src2(emu, vex, &addr, nextop, vlen, esz, 1, r3)) return 0;
        // 7F (T2): tbl1=r1, idx=r2, tbl2=r3.  77 (I2): idx=r1, tbl1=r2, tbl2=r3.
        const uint64_t* idx_buf = (opcode == 0x7F) ? r2 : r1;
        const uint64_t* t1_buf  = (opcode == 0x7F) ? r1 : r2;
        const uint64_t* t2_buf  = r3;
        if(esz == 4) {
            const uint32_t *idx = (const uint32_t*)idx_buf;
            const uint32_t *t1 = (const uint32_t*)t1_buf, *t2 = (const uint32_t*)t2_buf;
            uint32_t* d = (uint32_t*)res;
            for(int i = 0; i < nelem; ++i) {
                uint32_t sel = idx[i] & (uint32_t)(2 * nelem - 1);
                d[i] = (sel < (uint32_t)nelem) ? t1[sel] : t2[sel - nelem];
            }
        } else {
            for(int i = 0; i < nelem; ++i) {
                uint64_t sel = idx_buf[i] & (uint64_t)(2 * nelem - 1);
                res[i] = (sel < (uint64_t)nelem) ? t1_buf[sel] : t2_buf[sel - nelem];
            }
        }
    } else {
        return 0;
    }

    evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
    return addr;
}

// EVEX subvector insert/extract (66 0F3A: 18/19/1A/1B/38/39/3A/3B).
static uintptr_t evex_do_ins_ext(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode)
{
    if(vex.evex_b || vex.rex.is67 || vex.rex.is32bits) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;

    int is_ext  = (opcode & 1) != 0;    // 19/1B/39/3B = extract; 18/1A/38/3A = insert
    int is_256  = (opcode & 2) != 0;    // 1A/1B/3A/3B = 256-bit chunk; 18/19/38/39 = 128-bit chunk
    int sub_bytes = is_256 ? 32 : 16;
    int vlen = evex_vlen(vex);
    if(vlen <= sub_bytes) return 0;
    if(is_ext && vex.evex_v != 0) return 0;

    uint8_t nextop = F8;
    int mod = nextop >> 6;
    int is_reg = (mod == 3);
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int rm  = (nextop & 7) + (vex.rex.b << 3) + (is_reg ? (vex.rex.x << 4) : 0);
    int vvvv = vex.evex_v;
    if(reg > 31 || (is_reg && rm > 31) || vvvv > 31) return 0;
    if(is_ext && !is_reg && vex.evex_z) return 0;

    int esz = vex.rex.w ? 8 : 4;
    uintptr_t ea = 0;
    if(!is_reg)
        ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, sub_bytes);
    uint8_t imm = F8;
    int nlanes = vlen / sub_bytes;
    int lane = imm & (nlanes - 1);

    if(is_ext) {
        uint64_t src[8], chunk[8] = {0};
        getZMM(emu, reg, src);
        memcpy(chunk, (const uint8_t*)src + lane * sub_bytes, sub_bytes);
        if(is_reg) {
            evex_write_reg(emu, rm, chunk, sub_bytes, esz, vex.evex_aaa, vex.evex_z);
        } else if(vex.evex_aaa) {
            uint64_t msk = emu->kreg[vex.evex_aaa];
            int nelem = sub_bytes / esz;
            for(int e = 0; e < nelem; ++e) {
                if((msk >> e) & 1)
                    memcpy((uint8_t*)ea + e * esz, (const uint8_t*)chunk + e * esz, esz);
            }
        } else {
            memcpy((void*)ea, chunk, sub_bytes);
        }
    } else {
        uint64_t res[8], chunk[4] = {0};
        getZMM(emu, vvvv, res);
        if(is_reg) {
            uint64_t s2[8];
            getZMM(emu, rm, s2);
            memcpy(chunk, s2, sub_bytes);
        } else {
            int nelem = vlen / esz;
            uint64_t lane_mask = (nelem >= 64) ? ~0ULL : ((1ULL << nelem) - 1);
            uint64_t active = vex.evex_aaa ? (emu->kreg[vex.evex_aaa] & lane_mask) : lane_mask;
            int start_e = (lane * sub_bytes) / esz;
            int sub_e = sub_bytes / esz;
            for(int e = 0; e < sub_e; ++e) {
                if((active >> (start_e + e)) & 1)
                    memcpy((uint8_t*)chunk + e * esz, (const uint8_t*)ea + e * esz, esz);
            }
        }
        memcpy((uint8_t*)res + lane * sub_bytes, chunk, sub_bytes);
        evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
    }
    return addr;
}

// EVEX vpmulld (66 0F38 40 W0) / vpmullq (66 0F38 40 W1).
static uintptr_t evex_do_pmull(x64emu_t* emu, vex_t vex, uintptr_t addr)
{
    if(vex.rex.is67 || vex.rex.is32bits) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;

    uint8_t nextop = F8;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int vvvv = vex.evex_v;
    if(reg > 31 || vvvv > 31) return 0;

    int esz = vex.rex.w ? 8 : 4;
    int vlen = evex_vlen(vex);
    int nelem = vlen / esz;
    uint64_t s1[8], s2[8], res[8] = {0};
    getZMM(emu, vvvv, s1);
    if(!evex_load_src2(emu, vex, &addr, nextop, vlen, esz, 1, s2))
        return 0;

    if(esz == 4) {
        const uint32_t *a = (const uint32_t*)s1, *b = (const uint32_t*)s2;
        uint32_t* d = (uint32_t*)res;
        for(int i = 0; i < nelem; ++i) d[i] = a[i] * b[i];
    } else {
        for(int i = 0; i < nelem; ++i) res[i] = s1[i] * s2[i];
    }
    evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
    return addr;
}

// EVEX gather (66 0F38: 90..93) and scatter (66 0F38: A0..A3) with VSIB addressing.
// Mask register k1..k7 is mandatory (aaa!=0), {z} and b=1 are #UD, and k is
// cleared to 0 upon completion per Intel SDM.
static uintptr_t evex_do_gather_scatter(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode)
{
    if(vex.evex_b || vex.evex_z || !vex.evex_aaa || vex.v != 0 || vex.rex.is67 || vex.rex.is32bits)
        return 0;

    uint8_t nextop = F8;
    int mod = nextop >> 6;
    if(mod == 3 || (nextop & 7) != 4) // VSIB requires memory operand with SIB
        return 0;

    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    uint8_t sib = F8;
    int scale = 1 << (sib >> 6);
    int vidx_reg = ((sib >> 3) & 7) + (vex.rex.x << 3) + ((vex.evex_v >> 4) << 4);
    int sibbase = sib & 7;
    if(reg > 31 || vidx_reg > 31)
        return 0;

    int is_scatter = (opcode >= 0xA0);
    if(!is_scatter && reg == vidx_reg) // gather destination cannot equal index register
        return 0;

    int idx_sz = (opcode & 1) ? 8 : 4;
    int val_sz = vex.rex.w ? 8 : 4;
    int vlen = evex_vlen(vex);
    int nelem = vlen / ((idx_sz > val_sz) ? idx_sz : val_sz);

    uintptr_t base;
    if(sibbase == 5 && mod == 0)
        base = (uint64_t)(int64_t)F32S;
    else
        base = emu->regs[sibbase + (vex.rex.b << 3)].q[0];

    if(mod == 1)      base += (uintptr_t)((int64_t)F8S * val_sz);
    else if(mod == 2) base += (uintptr_t)(int64_t)F32S;
    base += vex.rex.offset;

    uint64_t vidx[8];
    getZMM(emu, vidx_reg, vidx);
    uint64_t msk = emu->kreg[vex.evex_aaa];

    if(!is_scatter) {
        uint64_t dst[8], out[8] = {0};
        getZMM(emu, reg, dst);
        int dst_bytes = nelem * val_sz;
        memcpy(out, dst, dst_bytes);
        for(int i = 0; i < nelem; ++i) {
            if(!((msk >> i) & 1))
                continue;
            int64_t idx = (idx_sz == 4) ? (int64_t)((const int32_t*)vidx)[i]
                                        : ((const int64_t*)vidx)[i];
            uintptr_t ea = base + (uintptr_t)(idx * scale);
            memcpy((uint8_t*)out + i * val_sz, (const void*)ea, val_sz);
        }
        // Bytes [dst_bytes..63] stay 0 in `out` (upper-bit zeroing).
        setZMM(emu, reg, out);
    } else {
        uint64_t src[8];
        getZMM(emu, reg, src);
        for(int i = 0; i < nelem; ++i) {
            if(!((msk >> i) & 1))
                continue;
            int64_t idx = (idx_sz == 4) ? (int64_t)((const int32_t*)vidx)[i]
                                        : ((const int64_t*)vidx)[i];
            uintptr_t ea = base + (uintptr_t)(idx * scale);
            memcpy((void*)ea, (const uint8_t*)src + i * val_sz, val_sz);
        }
    }

    // Both EVEX gather and scatter clear the opmask register upon completion.
    emu->kreg[vex.evex_aaa] = 0;
    return addr;
}

// EVEX broadcasts (66 0F38): 18=vbroadcastss, 19=vbroadcastsd,
// 1A=vbroadcastf32x4(W0)/f64x2(W1), 1B=vbroadcastf32x8(W0)/f64x4(W1).
static uintptr_t evex_do_bcast(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode)
{
    if(vex.evex_b || vex.rex.is67 || vex.rex.is32bits || vex.evex_v != 0)
        return 0;
    if(vex.evex_z && !vex.evex_aaa)
        return 0;

    uint8_t nextop = F8;
    int mod = nextop >> 6;
    int is_reg = (mod == 3);
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int rm  = (nextop & 7) + (vex.rex.b << 3) + (is_reg ? (vex.rex.x << 4) : 0);
    if(reg > 31 || (is_reg && rm > 31)) return 0;

    int vlen = evex_vlen(vex);
    int esz, src_bytes;
    if(opcode == 0x18) {            // vbroadcastss (W0)
        if(vex.rex.w) return 0;
        esz = 4; src_bytes = 4;
    } else if(opcode == 0x19) {     // vbroadcastsd (W1, 256/512 only)
        if(!vex.rex.w || vlen < 32) return 0;
        esz = 8; src_bytes = 8;
    } else if(opcode == 0x1A) {     // vbroadcastf32x4 (W0) / vbroadcastf64x2 (W1) (mem only, >=256)
        if(is_reg || vlen < 32) return 0;
        esz = vex.rex.w ? 8 : 4; src_bytes = 16;
    } else if(opcode == 0x1B) {     // vbroadcastf32x8 (W0) / vbroadcastf64x4 (W1) (mem only, 512)
        if(is_reg || vlen < 64) return 0;
        esz = vex.rex.w ? 8 : 4; src_bytes = 32;
    } else {
        return 0;
    }

    uint64_t chunk[4] = {0};
    uint64_t res[8] = {0};
    int nelem = vlen / esz;
    uint64_t lane_mask = (nelem >= 64) ? ~0ULL : ((1ULL << nelem) - 1);
    uint64_t active = vex.evex_aaa ? (emu->kreg[vex.evex_aaa] & lane_mask) : lane_mask;

    if(is_reg) {
        uint64_t src[8];
        getZMM(emu, rm, src);
        memcpy(chunk, src, src_bytes);
    } else {
        uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, src_bytes);
        if(active)
            memcpy(chunk, (const void*)ea, src_bytes);
    }

    for(int off = 0; off < vlen; off += src_bytes)
        memcpy((uint8_t*)res + off, chunk, src_bytes);

    evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
    return addr;
}

// Returns non-zero if this EVEX instruction can safely fall back to legacy
// 128/256-bit VEX handlers (no EVEX-only features and no zmm16..31 register).
static inline int evex_can_fallback_vex(vex_t vex, uint8_t nextop)
{
    if(vex.ll > 1 || vex.evex_z || vex.evex_b || vex.evex_aaa || vex.rprime || vex.evex_v >= 16)
        return 0;
    if(((nextop >> 6) == 3) && vex.rex.x)
        return 0;
    return 1;
}

// Central EVEX dispatcher called from RunAVX() when vex.evex == 1.
static uintptr_t RunEVEX(x64emu_t* emu, vex_t vex, uintptr_t addr, int* handled)
{
    uint8_t opcode = PK(0);
    *handled = 0;

    if(vex.m == VEX_M_0F) {
        switch(opcode) {
            case 0x10: case 0x11: case 0x28: case 0x29:
                if(vex.p == VEX_P_NONE && !vex.rex.w) {
                    *handled = 1;
                    return evex_do_mov(emu, vex, addr + 1, (opcode == 0x11 || opcode == 0x29), 4);
                }
                if(vex.p == VEX_P_66 && vex.rex.w) {
                    *handled = 1;
                    return evex_do_mov(emu, vex, addr + 1, (opcode == 0x11 || opcode == 0x29), 8);
                }
                break;

            case 0x6F: case 0x7F:
                if(vex.p == VEX_P_66 || vex.p == VEX_P_F3) {
                    *handled = 1;
                    return evex_do_mov(emu, vex, addr + 1, (opcode == 0x7F), vex.rex.w ? 8 : 4);
                }
                if(vex.p == VEX_P_F2) {
                    *handled = 1;
                    return evex_do_mov(emu, vex, addr + 1, (opcode == 0x7F), vex.rex.w ? 2 : 1);
                }
                break;

            case 0x54: case 0x55: case 0x56: case 0x57:
            case 0x58: case 0x59: case 0x5C: case 0x5D: case 0x5E: case 0x5F:
                if(vex.p == VEX_P_NONE && !vex.rex.w) {
                    *handled = 1;
                    return evex_do_binop_0f(emu, vex, addr + 1, opcode, 4, 1);
                }
                if(vex.p == VEX_P_66 && vex.rex.w) {
                    *handled = 1;
                    return evex_do_binop_0f(emu, vex, addr + 1, opcode, 8, 1);
                }
                break;

            case 0xDB: case 0xDF: case 0xEB: case 0xEF:
                if(vex.p == VEX_P_66) {
                    *handled = 1;
                    return evex_do_binop_0f(emu, vex, addr + 1, opcode, vex.rex.w ? 8 : 4, 0);
                }
                break;

            case 0xFA: case 0xFE:
                if(vex.p == VEX_P_66 && !vex.rex.w) {
                    *handled = 1;
                    return evex_do_binop_0f(emu, vex, addr + 1, opcode, 4, 0);
                }
                break;

            case 0x12:
                if(vex.p == VEX_P_F3 && !vex.rex.w) {
                    *handled = 1;
                    return evex_do_unpck_dup(emu, vex, addr + 1, opcode, 4, 1);
                }
                if(vex.p == VEX_P_F2 && vex.rex.w) {
                    *handled = 1;
                    return evex_do_unpck_dup(emu, vex, addr + 1, opcode, 8, 1);
                }
                break;

            case 0x14: case 0x15:
                if(vex.p == VEX_P_NONE && !vex.rex.w) {
                    *handled = 1;
                    return evex_do_unpck_dup(emu, vex, addr + 1, opcode, 4, 0);
                }
                if(vex.p == VEX_P_66 && vex.rex.w) {
                    *handled = 1;
                    return evex_do_unpck_dup(emu, vex, addr + 1, opcode, 8, 0);
                }
                break;

            case 0x16:
                if(vex.p == VEX_P_F3 && !vex.rex.w) {
                    *handled = 1;
                    return evex_do_unpck_dup(emu, vex, addr + 1, opcode, 4, 1);
                }
                break;

            case 0xC6:
                if(vex.p == VEX_P_NONE && !vex.rex.w) {
                    *handled = 1;
                    return evex_do_shufp(emu, vex, addr + 1, 4);
                }
                if(vex.p == VEX_P_66 && vex.rex.w) {
                    *handled = 1;
                    return evex_do_shufp(emu, vex, addr + 1, 8);
                }
                break;

            case 0xD4: case 0xFB:
                if(vex.p == VEX_P_66 && vex.rex.w) {
                    *handled = 1;
                    return evex_do_binop_0f(emu, vex, addr + 1, opcode, 8, 0);
                }
                break;
        }
    } else if(vex.m == VEX_M_0F38 && vex.p == VEX_P_66) {
        switch(opcode) {
            case 0x0C: case 0x0D: case 0x16: case 0x77: case 0x7F:
                *handled = 1;
                return evex_do_perm(emu, vex, addr + 1, opcode, 0);
            case 0x18: case 0x19: case 0x1A: case 0x1B:
                *handled = 1;
                return evex_do_bcast(emu, vex, addr + 1, opcode);
            case 0x40:
                *handled = 1;
                return evex_do_pmull(emu, vex, addr + 1);
            case 0x90: case 0x91: case 0x92: case 0x93:
            case 0xA0: case 0xA1: case 0xA2: case 0xA3:
                *handled = 1;
                return evex_do_gather_scatter(emu, vex, addr + 1, opcode);
            case 0x96: case 0xA6: case 0xB6:
            case 0x97: case 0xA7: case 0xB7:
            case 0x98: case 0xA8: case 0xB8:
            case 0x9A: case 0xAA: case 0xBA:
            case 0x9C: case 0xAC: case 0xBC:
            case 0x9E: case 0xAE: case 0xBE:
                *handled = 1;
                return evex_do_fma(emu, vex, addr + 1, opcode);
        }
    } else if(vex.m == VEX_M_0F3A && vex.p == VEX_P_66) {
        switch(opcode) {
            case 0x01: case 0x04: case 0x05:
                *handled = 1;
                return evex_do_perm(emu, vex, addr + 1, opcode, 1);
            case 0x18: case 0x19: case 0x1A: case 0x1B:
            case 0x38: case 0x39: case 0x3A: case 0x3B:
                *handled = 1;
                return evex_do_ins_ext(emu, vex, addr + 1, opcode);
            case 0x23: case 0x43:
                *handled = 1;
                return evex_do_shuf128(emu, vex, addr + 1);
        }
    }

    return 0;
}

// Returns the destination XMM/YMM register index (0..15) for a non-EVEX VEX
// instruction so RunAVX() can zero bits [511:256] of the corresponding ZMM
// register per Intel SDM. Returns -1 for memory stores, GPR/flag-only ops,
// and VZEROUPPER/VZEROALL (which clear zmm_hi directly).
static inline int vex_dest_xmm_reg(vex_t vex, uint8_t opcode, uint8_t nextop)
{
    int mod = nextop >> 6;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3);
    int rm  = (nextop & 7) + (vex.rex.b << 3);

    if(vex.m == VEX_M_0F) {
        switch(opcode) {
            case 0x77: case 0xAE:
            case 0x2C: case 0x2D: case 0x2E: case 0x2F:
            case 0x50: case 0xD7:
                return -1;
            case 0x7E:
                return (vex.p == VEX_P_F3) ? reg : -1;
            case 0x11: case 0x13: case 0x17: case 0x29:
            case 0x2B: case 0x7F: case 0xD6: case 0xE7:
                return (mod == 3) ? rm : -1;
            case 0x71: case 0x72: case 0x73:
                return vex.v;
            default:
                return reg;
        }
    }
    if(vex.m == VEX_M_0F38) {
        switch(opcode) {
            case 0x0E: case 0x0F: case 0x17:
            case 0x2E: case 0x2F: case 0x8E:
            case 0xF2: case 0xF3: case 0xF5: case 0xF6: case 0xF7:
                return -1;
            default:
                return reg;
        }
    }
    if(vex.m == VEX_M_0F3A) {
        switch(opcode) {
            case 0x14: case 0x15: case 0x16: case 0x17: case 0xF0:
                return -1;
            case 0x19: case 0x39:
                return (mod == 3) ? rm : -1;
            default:
                return reg;
        }
    }
    return -1;
}

#endif // TEST_INTERPRETER
#endif // _X64RUN_AVX_EVEX_H
