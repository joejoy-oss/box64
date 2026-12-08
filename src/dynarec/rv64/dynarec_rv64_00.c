// SPDX-License-Identifier: MIT
#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <errno.h>
#include <signal.h>
#include <assert.h>

#include "debug.h"
#include "box64context.h"
#include "box64cpu.h"
#include "emu/x64emu_private.h"
#include "x64emu.h"
#include "box64stack.h"
#include "callback.h"
#include "bridge.h"
#include "emu/x64run_private.h"
#include "x64trace.h"
#include "dynarec_native.h"
#include "custommem.h"

#include "rv64_printer.h"
#include "dynarec_rv64_private.h"
#include "dynarec_rv64_functions.h"
#include "../dynarec_helper.h"

// Keep the shared low bank across register-only integer operations and
// when a legacy SIMD decoder can use the same cache.
static int rv64_keeps_zmm_cache(uintptr_t addr, rex_t rex)
{
    if (rex.is32bits || rex.isf0 || rex.is66 || rex.is67 || rex.seg)
        return 0;
    switch (PK(0)) {
        case 0x62: // EVEX
        case 0xc4: case 0xc5: // VEX
            return !rex.rex;
        case 0x00 ... 0x03: // ADD
        case 0x08 ... 0x0b: // OR
        case 0x20 ... 0x23: // AND
        case 0x28 ... 0x2b: // SUB
        case 0x30 ... 0x33: // XOR
        case 0x38 ... 0x3b: // CMP
        case 0x80: case 0x81: case 0x83: // Integer arithmetic with immediate
        case 0x84: case 0x85: // TEST
        case 0x88 ... 0x8a: // MOV between GPRs
            return (PK(1) & 0xc0) == 0xc0;
        case 0xc7: // MOV immediate to a register
            return (PK(1) & 0xf8) == 0xc0;
        case 0x3d: case 0xa9: // CMP / TEST accumulator, immediate
        case 0xe9: case 0xeb: // Direct JMP
        case 0x8b: // A MOV load leaves all vector slots intact until a retry.
            return 1;
        case 0x8d: // LEA
        case 0x90: // NOP or XCHG
        case 0xb0 ... 0xbf: // MOV immediate
        case 0x70 ... 0x7f: // Short Jcc
            return 1;
        case 0xff: // Register INC and DEC
            return (PK(1) & 0xf0) == 0xc0;
        case 0x0f: {
            uint8_t op = PK(1);
            return (op >= 0x10 && op <= 0x1f) || // SSE moves, PREFETCH and NOP
                (op >= 0x28 && op <= 0x2f) || (op >= 0x50 && op <= 0x7f) ||
                (op >= 0x40 && op <= 0x4f && (PK(2) & 0xc0) == 0xc0) || // Register CMOV
                (op >= 0x80 && op <= 0x8f);   // Near Jcc
        }
        default:
            return 0;
    }
}

uintptr_t dynarec64_00(dynarec_rv64_t* dyn, uintptr_t addr, uintptr_t ip, int ninst, rex_t rex, int* ok, int* need_epilog)
{
    uint8_t opcode;

    opcode = PK(0);
    if (BOX64ENV(avx512) & 1) {
        int keeps_zmms = rv64_keeps_zmm_cache(addr, rex);
        int legacy = opcode == 0xc4 || opcode == 0xc5 ||
            (opcode == 0x0f && ((PK(1) >= 0x10 && PK(1) <= 0x17) ||
                               (PK(1) >= 0x28 && PK(1) <= 0x2f) ||
                               (PK(1) >= 0x50 && PK(1) <= 0x7f)));
#if STEP == 0
        if (keeps_zmms && !legacy && opcode != 0x62) dyn->insts[ninst].zmm_live_in = 1;
#endif
        if (!keeps_zmms) simd_forget_zmms(dyn, ninst, x7);
        else if (legacy)
            simd_forget_high_zmms(dyn, ninst, x7);
    }
    switch (opcode) {
        case 0x00 ... 0x3f: addr = dynarec64_00_0(dyn, addr, ip, ninst, rex, ok, need_epilog); break;
        case 0x40 ... 0x7f: addr = dynarec64_00_1(dyn, addr, ip, ninst, rex, ok, need_epilog); break;
        case 0x80 ... 0xbf: addr = dynarec64_00_2(dyn, addr, ip, ninst, rex, ok, need_epilog); break;
        case 0xc0 ... 0xff: addr = dynarec64_00_3(dyn, addr, ip, ninst, rex, ok, need_epilog); break;
    }

    return addr;
}
