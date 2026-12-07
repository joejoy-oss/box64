// SPDX-License-Identifier: MIT
#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <errno.h>

#include "debug.h"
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

uintptr_t dynarec64_AVX(dynarec_rv64_t* dyn, uintptr_t addr, uintptr_t ip, int ninst, vex_t vex, int* ok, int* need_epilog)
{
    (void)ip;
    (void)need_epilog;

    uint8_t opcode = PK(0);
    if (!vex.rex.is32bits && is_kreg_opcode(vex.m, vex.p, opcode))
        return rv64_interpret_vector(dyn, addr, ip, ninst, vex);

    uint8_t nextop_peek = PK(1);
    rex_t rex = vex.rex;
    int vex_zmm_dst = (!vex.evex && !vex.rex.is32bits) ? rv64_vex_dest_xmm_reg(vex, opcode, nextop_peek) : -1;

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

    if (*ok != -1) {
        if (!vex.evex && !vex.rex.is32bits && vex.m == VEX_M_0F && vex.p == VEX_P_NONE && opcode == 0x77) {
            // VZEROUPPER / VZEROALL: also zero zmm_hi[0..15]
            MOV64x(x7, offsetof(x64emu_t, zmm_hi));
            ADD(x7, xEmu, x7);
            for (int zi = 0; zi < 16; ++zi) {
                SD(xZR, x7, zi * 32 + 0);
                SD(xZR, x7, zi * 32 + 8);
                SD(xZR, x7, zi * 32 + 16);
                SD(xZR, x7, zi * 32 + 24);
            }
        } else if (vex_zmm_dst >= 0) {
            MOV64x(x7, offsetof(x64emu_t, zmm_hi) + (size_t)vex_zmm_dst * 32);
            ADD(x7, xEmu, x7);
            SD(xZR, x7, 0);
            SD(xZR, x7, 8);
            SD(xZR, x7, 16);
            SD(xZR, x7, 24);
            if (!vex.evex && !vex.rex.is32bits && vex.m == VEX_M_0F38 && vex.p == VEX_P_66 && opcode >= 0x90 && opcode <= 0x93) {
                // AVX2 gather also clears its vector mask operand (vvvv), so zero zmm_hi[vex.v].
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
