// SPDX-License-Identifier: MIT
#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <errno.h>

#include "debug.h"
#include "my_cpuid.h"
#include "box64context.h"
#include "box64cpu.h"
#include "emu/x64emu_private.h"
#include "x64emu.h"
#include "box64stack.h"
#include "callback.h"
#include "emu/x64run_private.h"
#include "x64trace.h"
#include "dynarec_native.h"

#include "rv64_printer.h"
#include "dynarec_rv64_private.h"
#include "dynarec_rv64_functions.h"
#include "../dynarec_helper.h"

static const char* avx_prefix_string(uint16_t p)
{
    switch (p) {
        case VEX_P_NONE: return "0";
        case VEX_P_66: return "66";
        case VEX_P_F2: return "F2";
        case VEX_P_F3: return "F3";
        default: return "??";
    }
}
static const char* avx_map_string(uint16_t m)
{
    switch (m) {
        case VEX_M_NONE: return "0";
        case VEX_M_0F: return "0F";
        case VEX_M_0F38: return "0F38";
        case VEX_M_0F3A: return "0F3A";
        default: return "??";
    }
}

static int rv64_vex_dest_xmm_reg(vex_t vex, uint8_t opcode, uint8_t nextop)
{
    int mod = nextop >> 6;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3);
    int rm  = (nextop & 7) + (vex.rex.b << 3);

    if (vex.m == VEX_M_0F) {
        switch (opcode) {
            case 0x77: case 0xAE:
            case 0x2C: case 0x2D: case 0x2E: case 0x2F:
            case 0x41: case 0x42: case 0x44: case 0x45:
            case 0x46: case 0x47: case 0x4A: case 0x4B:
            case 0x50: case 0xC5: case 0xD7: case 0xF7:
            case 0x90: case 0x91: case 0x92: case 0x93:
            case 0x98: case 0x99:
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
    if (vex.m == VEX_M_0F38) {
        switch (opcode) {
            case 0x0E: case 0x0F: case 0x17:
            case 0x2E: case 0x2F: case 0x8E:
            case 0xF2: case 0xF3: case 0xF5: case 0xF6: case 0xF7:
                return -1;
            default:
                return reg;
        }
    }
    if (vex.m == VEX_M_0F3A) {
        switch (opcode) {
            case 0x14: case 0x15: case 0x16: case 0x17:
            case 0x30: case 0x31: case 0x32: case 0x33:
            case 0x61: case 0x63:
            case 0xF0:
                return -1;
            case 0x60: case 0x62:
                return 0;
            case 0x19: case 0x1D: case 0x39:
                return (mod == 3) ? rm : -1;
            default:
                return reg;
        }
    }
    return -1;
}

static void rv64_kload(dynarec_rv64_t* dyn, int ninst, int dst, int base, int64_t offset, int size)
{
    switch (size) {
        case 1: LBU(dst, base, offset); break;
        case 2: LHU(dst, base, offset); break;
        case 4: LWU(dst, base, offset); break;
        case 8: LD(dst, base, offset); break;
    }
}

static void rv64_ktruncate(dynarec_rv64_t* dyn, int ninst, int dst, int src, int size)
{
    if (size == 1) {
        ANDI(dst, src, 0xff);
    } else if (size < 8) {
        int shift = 64 - 8 * size;
        SLLI(dst, src, shift);
        SRLI(dst, dst, shift);
    } else if (dst != src) {
        MV(dst, src);
    }
}

static uintptr_t dynarec64_kreg(dynarec_rv64_t* dyn, uintptr_t addr, uintptr_t ip, int ninst, vex_t vex)
{
    uint8_t opcode = F8;
    if (!valid_kreg_prefix(vex, opcode)) return 0;
    uint8_t nextop = F8;
    rex_t rex = vex.rex;
    int is_reg = (nextop >> 6) == 3;
    int reg = ((nextop >> 3) & 7) + (rex.r << 3);
    int rm = (nextop & 7) + (rex.b << 3);
    size_t kbase = offsetof(x64emu_t, kreg);
    int64_t j64;
    MAYUSE(j64);
    MAYUSE(ip);

    if (vex.m == VEX_M_0F3A) {
        if (!is_reg || vex.v || reg > 7 || rm > 7) return 0;
        int size = ((opcode & 1) ? 4 : 1) << rex.w;
        uint8_t count = F8;
        INST_NAME(opcode & 2 ? "KSHIFTL" : "KSHIFTR");
        MOV64x(x6, kbase);
        ADD(x6, xEmu, x6);
        if (count >= size * 8) {
            SD(xZR, x6, reg * 8);
        } else {
            rv64_kload(dyn, ninst, x1, x6, rm * 8, size);
            if (opcode & 2) {
                SLLI(x1, x1, count);
                rv64_ktruncate(dyn, ninst, x1, x1, size);
            } else {
                SRLI(x1, x1, count);
            }
            SD(x1, x6, reg * 8);
        }
        return addr;
    }

    if (opcode >= 0x90 && opcode <= 0x93) {
        int size = opcode < 0x92 ? ksz_kk(vex.p, rex.w) : ksz_kgpr(vex.p, rex.w);
        if (vex.v || (opcode != 0x93 && reg > 7) ||
            (opcode >= 0x92 && !is_reg) || (opcode == 0x91 && is_reg) ||
            (is_reg && opcode != 0x92 && rm > 7) || (!is_reg && (rex.seg || rex.is67)))
            return 0;
        INST_NAME("KMOV");
        uint8_t ed = 0;
        int64_t offset = 0;
        if (!is_reg) {
#if STEP == 0
            // The opmask interpreter performs real memory accesses in test mode.
            dyn->insts[ninst].skip_test_step = 1;
#endif
            addr = geted(dyn, addr, ninst, nextop, &ed, x3, x4, &offset, rex, NULL, 1, 0);
        }
        MOV64x(x6, kbase);
        ADD(x6, xEmu, x6);
        switch (opcode) {
            case 0x90:
                if (is_reg) {
                    rv64_kload(dyn, ninst, x1, x6, rm * 8, size);
                } else {
                    SMREAD();
                    rv64_kload(dyn, ninst, x1, ed, offset, size);
                }
                SD(x1, x6, reg * 8);
                break;
            case 0x91:
                LD(x1, x6, reg * 8);
                switch (size) {
                    case 1: SB(x1, ed, offset); break;
                    case 2: SH(x1, ed, offset); break;
                    case 4: SW(x1, ed, offset); break;
                    case 8: SD(x1, ed, offset); break;
                }
                SMWRITE2();
                break;
            case 0x92: {
                int src = TO_NAT(rm);
                if (size == 8) UP32_READ(src);
                rv64_ktruncate(dyn, ninst, x1, src, size);
                SD(x1, x6, reg * 8);
                break;
            }
            case 0x93: {
                int dst = TO_NAT(reg);
                if (size == 8) {
                    UP32_WRITE64(dst);
                } else {
                    UP32_WRITE32(dst);
                    UP32_ZERO(dst);
                }
                rv64_kload(dyn, ninst, dst, x6, rm * 8, size);
                break;
            }
        }
        return addr;
    }

    int size = ksz_kk(vex.p, rex.w);
    int unary = opcode == 0x44 || opcode == 0x98 || opcode == 0x99;
    if (!is_reg || reg > 7 || rm > 7 || (unary ? vex.v : vex.v > 7))
        return 0;

    MOV64x(x6, kbase);
    ADD(x6, xEmu, x6);
    if (opcode == 0x98 || opcode == 0x99) {
        INST_NAME(opcode == 0x98 ? "KORTEST" : "KTEST");
        SETFLAGS(X_ALL, SF_SET, NAT_FLAGS_NOFUSION);
        CLEAR_FLAGS();
        SET_DFNONE();
        IFX (X_CF | X_ZF) {
            rv64_kload(dyn, ninst, x1, x6, reg * 8, size);
            rv64_kload(dyn, ninst, x2, x6, rm * 8, size);
            if (opcode == 0x98) {
                OR(x3, x1, x2);
                IFX (X_ZF) SET_FLAGS_EQZ(x3, F_ZF, x4);
                IFX (X_CF) {
                    MOV64x(x4, kwidth_mask(size));
                    XOR(x3, x3, x4);
                    SET_FLAGS_EQZ(x3, F_CF, x4);
                }
            } else {
                IFX (X_ZF) {
                    AND(x3, x1, x2);
                    SET_FLAGS_EQZ(x3, F_ZF, x4);
                }
                IFX (X_CF) {
                    ANDN(x3, x2, x1, x4);
                    SET_FLAGS_EQZ(x3, F_CF, x4);
                }
            }
        }
        return addr;
    }
    if (opcode == 0x4B) {
        INST_NAME("KUNPCK");
        int half = vex.p == VEX_P_66 ? 1 : rex.w ? 4 : 2;
        rv64_kload(dyn, ninst, x1, x6, vex.v * 8, half);
        rv64_kload(dyn, ninst, x2, x6, rm * 8, half);
        SLLI(x1, x1, half * 8);
        OR(x1, x1, x2);
        SD(x1, x6, reg * 8);
        return addr;
    }

    const char* names[] = {
        [0x41 - 0x41] = "KAND", [0x42 - 0x41] = "KANDN", [0x44 - 0x41] = "KNOT",
        [0x45 - 0x41] = "KOR", [0x46 - 0x41] = "KXNOR", [0x47 - 0x41] = "KXOR",
        [0x4A - 0x41] = "KADD",
    };
    MAYUSE(names);
    INST_NAME(names[opcode - 0x41]);
    if (opcode != 0x44) rv64_kload(dyn, ninst, x1, x6, vex.v * 8, size);
    rv64_kload(dyn, ninst, x2, x6, rm * 8, size);
    switch (opcode) {
        case 0x41: AND(x1, x1, x2); break;
        case 0x42: ANDN(x1, x2, x1, x3); break;
        case 0x44: NOT(x1, x2); break;
        case 0x45: OR(x1, x1, x2); break;
        case 0x46: XOR(x1, x1, x2); NOT(x1, x1); break;
        case 0x47: XOR(x1, x1, x2); break;
        case 0x4A: ADD(x1, x1, x2); break;
    }
    if (opcode == 0x44 || opcode == 0x46 || opcode == 0x4A)
        rv64_ktruncate(dyn, ninst, x1, x1, size);
    SD(x1, x6, reg * 8);
    return addr;
}

uintptr_t dynarec64_AVX(dynarec_rv64_t* dyn, uintptr_t addr, uintptr_t ip, int ninst, vex_t vex, int* ok, int* need_epilog)
{
    (void)ip;
    (void)need_epilog;

    rex_t rex = vex.rex;
    uint8_t opcode = PK(0);
    if (!vex.evex && !rex.is32bits && is_kreg_opcode(vex.m, opcode)) {
        if (!avx512_enabled()) {
            DEFAULT;
            return addr;
        }
        uintptr_t next = dynarec64_kreg(dyn, addr, ip, ninst, vex);
        return next ? next : rv64_interpret_vector(dyn, addr, ip, ninst, vex);
    }

    int clear_zmm_hi = !vex.evex && !rex.is32bits && !box64_is32bits &&
        BOX64ENV(avx) == 2 && (BOX64ENV(avx512) & 1);
    int vex_zmm_dst = clear_zmm_hi ? rv64_vex_dest_xmm_reg(vex, opcode, PK(1)) : -1;

    uintptr_t retaddr = 0;
    if ((vex.m == VEX_M_0F) && (vex.p == VEX_P_NONE)) {
        if (cpuext.vector && cpuext.vlen >= 32) {
            uintptr_t vaddr = addr;
            retaddr = dynarec64_AVX_0F_vector(dyn, addr, ip, ninst, vex, ok, need_epilog);
            if (!retaddr) {
                addr = vaddr;
                BARRIER(BARRIER_FLOAT);
            }
        }
        if (!retaddr) simd_sync_upper(dyn, ninst, x1, 0);
        addr = retaddr ? retaddr : dynarec64_AVX_0F(dyn, addr, ip, ninst, vex, ok, need_epilog);
    } else if ((vex.m == VEX_M_0F) && (vex.p == VEX_P_66)) {
        if (cpuext.vector && cpuext.vlen >= 32) {
            uintptr_t vaddr = addr;
            retaddr = dynarec64_AVX_66_0F_vector(dyn, addr, ip, ninst, vex, ok, need_epilog);
            if (!retaddr) {
                addr = vaddr;
                BARRIER(BARRIER_FLOAT);
            }
        }
        if (!retaddr) simd_sync_upper(dyn, ninst, x1, 0);
        addr = retaddr ? retaddr : dynarec64_AVX_66_0F(dyn, addr, ip, ninst, vex, ok, need_epilog);
    } else if ((vex.m == VEX_M_0F) && (vex.p == VEX_P_F2)) {
        if (cpuext.vector && cpuext.vlen >= 32) {
            uintptr_t vaddr = addr;
            retaddr = dynarec64_AVX_F2_0F_vector(dyn, addr, ip, ninst, vex, ok, need_epilog);
            if (!retaddr) {
                addr = vaddr;
                BARRIER(BARRIER_FLOAT);
            }
        }
        if (!retaddr) simd_sync_upper(dyn, ninst, x1, 0);
        addr = retaddr ? retaddr : dynarec64_AVX_F2_0F(dyn, addr, ip, ninst, vex, ok, need_epilog);
    } else if ((vex.m == VEX_M_0F) && (vex.p == VEX_P_F3)) {
        if (cpuext.vector && cpuext.vlen >= 32) {
            uintptr_t vaddr = addr;
            retaddr = dynarec64_AVX_F3_0F_vector(dyn, addr, ip, ninst, vex, ok, need_epilog);
            if (!retaddr) {
                addr = vaddr;
                BARRIER(BARRIER_FLOAT);
            }
        }
        if (!retaddr) simd_sync_upper(dyn, ninst, x1, 0);
        addr = retaddr ? retaddr : dynarec64_AVX_F3_0F(dyn, addr, ip, ninst, vex, ok, need_epilog);
    } else if ((vex.m == VEX_M_0F38) && (vex.p == VEX_P_66)) {
        if (cpuext.vector && cpuext.vlen >= 32) {
            uintptr_t vaddr = addr;
            retaddr = dynarec64_AVX_66_0F38_vector(dyn, addr, ip, ninst, vex, ok, need_epilog);
            if (!retaddr) {
                addr = vaddr;
                BARRIER(BARRIER_FLOAT);
            }
        }
        if (!retaddr) simd_sync_upper(dyn, ninst, x1, 0);
        addr = retaddr ? retaddr : dynarec64_AVX_66_0F38(dyn, addr, ip, ninst, vex, ok, need_epilog);
    } else if ((vex.m == VEX_M_0F38) && (vex.p == VEX_P_NONE)) {
        simd_sync_upper(dyn, ninst, x1, 0);
        addr = dynarec64_AVX_0F38(dyn, addr, ip, ninst, vex, ok, need_epilog);
    } else if ((vex.m == VEX_M_0F38) && (vex.p == VEX_P_F2)) {
        simd_sync_upper(dyn, ninst, x1, 0);
        addr = dynarec64_AVX_F2_0F38(dyn, addr, ip, ninst, vex, ok, need_epilog);
    } else if ((vex.m == VEX_M_0F38) && (vex.p == VEX_P_F3)) {
        simd_sync_upper(dyn, ninst, x1, 0);
        addr = dynarec64_AVX_F3_0F38(dyn, addr, ip, ninst, vex, ok, need_epilog);
    } else if ((vex.m == VEX_M_0F3A) && (vex.p == VEX_P_66)) {
        if (cpuext.vector && cpuext.vlen >= 32) {
            uintptr_t vaddr = addr;
            retaddr = dynarec64_AVX_66_0F3A_vector(dyn, addr, ip, ninst, vex, ok, need_epilog);
            if (!retaddr) {
                addr = vaddr;
                BARRIER(BARRIER_FLOAT);
            }
        }
        if (!retaddr) simd_sync_upper(dyn, ninst, x1, 0);
        addr = retaddr ? retaddr : dynarec64_AVX_66_0F3A(dyn, addr, ip, ninst, vex, ok, need_epilog);
    } else if ((vex.m == VEX_M_0F3A) && (vex.p == VEX_P_F2)) {
        simd_sync_upper(dyn, ninst, x1, 0);
        addr = dynarec64_AVX_F2_0F3A(dyn, addr, ip, ninst, vex, ok, need_epilog);
    } else {
        DEFAULT;
    }

    if (*ok != -1 && clear_zmm_hi) {
        if (vex.m == VEX_M_0F && vex.p == VEX_P_NONE && opcode == 0x77) {
            // VZEROUPPER / VZEROALL: also zero zmm_hi[0..15]
            MOV64x(x7, offsetof(x64emu_t, zmm_hi));
            ADD(x7, xEmu, x7);
            for (int zi = 0; zi < 16; ++zi) {
                simd_discard_zmm_upper(dyn, zi);
                SD(xZR, x7, zi * 32 + 0);
                SD(xZR, x7, zi * 32 + 8);
                SD(xZR, x7, zi * 32 + 16);
                SD(xZR, x7, zi * 32 + 24);
            }
        } else if (vex_zmm_dst >= 0) {
            simd_discard_zmm_upper(dyn, vex_zmm_dst);
            MOV64x(x7, offsetof(x64emu_t, zmm_hi) + (size_t)vex_zmm_dst * 32);
            ADD(x7, xEmu, x7);
            SD(xZR, x7, 0);
            SD(xZR, x7, 8);
            SD(xZR, x7, 16);
            SD(xZR, x7, 24);
            if (vex.m == VEX_M_0F38 && vex.p == VEX_P_66 && opcode >= 0x90 && opcode <= 0x93) {
                // AVX2 gather also clears its vector mask operand (vvvv), so zero zmm_hi[vex.v].
                simd_discard_zmm_upper(dyn, vex.v);
                MOV64x(x7, offsetof(x64emu_t, zmm_hi) + (size_t)vex.v * 32);
                ADD(x7, xEmu, x7);
                SD(xZR, x7, 0);
                SD(xZR, x7, 8);
                SD(xZR, x7, 16);
                SD(xZR, x7, 24);
            }
        }
    }

    if ((*ok == -1) && (BOX64ENV(dynarec_log) >= LOG_INFO || (dyn->need_dump && dyn->need_dump != 3) || BOX64ENV(dynarec_missing))) {
        if (!dyn->size || BOX64ENV(dynarec_log) > LOG_INFO || (dyn->need_dump && dyn->need_dump != 3))
            dynarec_log(LOG_NONE, "  Dynarec unimplemented VEX opcode size %d prefix %s map %s opcode %02X\n", 128 << vex.l, avx_prefix_string(vex.p), avx_map_string(vex.m), opcode);
    }
    return addr;
}
