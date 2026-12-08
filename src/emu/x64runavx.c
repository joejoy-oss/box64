// SPDX-License-Identifier: MIT
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <fenv.h>
#include <string.h>
#include <signal.h>
#include <sys/types.h>
#include <unistd.h>

#include "debug.h"
#include "box64stack.h"
#include "x64emu.h"
#include "x64emu_private.h"
#include "x64run_private.h"
#include "x64primop.h"
#include "x64trace.h"
#include "x87emu_private.h"
#include "box64context.h"
#include "my_cpuid.h"
#include "bridge.h"
#include "x64shaext.h"
#ifdef DYNAREC
#include "custommem.h"
#include "../dynarec/native_lock.h"
#endif

#include "modrm.h"
#include "x64runavx_kreg.h"
#include "x64runavx_evex.h"

static const char* avx_prefix_string(uint16_t p)
{
    switch(p) {
        case VEX_P_NONE: return "0";
        case VEX_P_66: return "66";
        case VEX_P_F2: return "F2";
        case VEX_P_F3: return "F3";
        default: return "??";
    }
}
static const char* avx_map_string(uint16_t m)
{
    switch(m) {
        case VEX_M_NONE: return "0";
        case VEX_M_0F: return "0F";
        case VEX_M_0F38: return "0F38";
        case VEX_M_0F3A: return "0F3A";
        default: return "??";
    }
}

#ifdef TEST_INTERPRETER
uintptr_t TestAVX(x64test_t *test, vex_t vex, uintptr_t addr, int *step)
#else
uintptr_t RunAVX(x64emu_t *emu, vex_t vex, uintptr_t addr, int *step)
#endif
{
#ifdef TEST_INTERPRETER
    x64emu_t *emu = test->emu;
#endif
    int vex_zmm_clear_dst = -1;
    int vex_zmm_clear_dst2 = -1;
    // AVX-512 opmask (k) instructions are VEX-encoded across multiple (map, pp)
    // buckets, so route them centrally before the per-pp AVX handlers.
    if(!vex.evex && is_kreg_opcode(vex.m, PK(0)))
        return avx512_enabled() ? RunAVX_KReg(emu, vex, addr) : 0;
    if(!vex.evex && !vex.rex.is32bits && !box64_is32bits &&
       BOX64ENV(avx) == 2 && (BOX64ENV(avx512) & 1)) {
        vex_zmm_clear_dst = vex_dest_xmm_reg(vex, PK(0), PK(1));
        if(vex.m == VEX_M_0F38 && vex.p == VEX_P_66 && PK(0) >= 0x90 && PK(0) <= 0x93)
            vex_zmm_clear_dst2 = vex.v;
    }
    if(vex.evex) {
        int handled = 0;
#ifdef TEST_INTERPRETER
        g_evex_active_test = test;
#endif
        uintptr_t next = RunEVEX(emu, vex, addr, &handled);
#ifdef TEST_INTERPRETER
        g_evex_active_test = NULL;
#endif
        if(handled)
            return next;
        // Not yet in RunEVEX: only allow legacy 128/256-bit VEX fallback when
        // no EVEX-only features or zmm16..31 registers are used.
        if(!evex_can_fallback_vex(vex, PK(1)))
            return 0;
        vex_zmm_clear_dst = vex_dest_xmm_reg(vex, PK(0), PK(1));
    }
#ifdef TEST_INTERPRETER
    if( (vex.m==VEX_M_0F) && (vex.p==VEX_P_NONE))
        addr = TestAVX_0F(test, vex, addr, step);
    else  if( (vex.m==VEX_M_0F38) && (vex.p==VEX_P_NONE))
        addr = TestAVX_0F38(test, vex, addr, step);
    else if( (vex.m==VEX_M_0F) && (vex.p==VEX_P_66))
        addr = TestAVX_660F(test, vex, addr, step);
    else if( (vex.m==VEX_M_0F) && (vex.p==VEX_P_F2))
        addr = TestAVX_F20F(test, vex, addr, step);
    else if( (vex.m==VEX_M_0F) && (vex.p==VEX_P_F3))
        addr = TestAVX_F30F(test, vex, addr, step);
    else if( (vex.m==VEX_M_0F38) && (vex.p==VEX_P_66))
        addr = TestAVX_660F38(test, vex, addr, step);
    else if( (vex.m==VEX_M_0F3A) && (vex.p==VEX_P_66))
        addr = TestAVX_660F3A(test, vex, addr, step);
    else if( (vex.m==VEX_M_0F38) && (vex.p==VEX_P_F2))
        addr = TestAVX_F20F38(test, vex, addr, step);
    else if( (vex.m==VEX_M_0F38) && (vex.p==VEX_P_F3))
        addr = TestAVX_F30F38(test, vex, addr, step);
    else if( (vex.m==VEX_M_0F3A) && (vex.p==VEX_P_F2))
        addr = TestAVX_F20F3A(test, vex, addr, step);
    else if( (vex.m==VEX_M_0F3A) && (vex.p==VEX_P_F3))
        addr = TestAVX_F30F3A(test, vex, addr, step);
    else addr = 0;

    if(addr && vex_zmm_clear_dst >= 0)
        clearZMM_hi(emu, vex_zmm_clear_dst);
    if(addr && vex_zmm_clear_dst2 >= 0)
        clearZMM_hi(emu, vex_zmm_clear_dst2);
#else
    uint8_t opcode = PK(0);
    if( (vex.m==VEX_M_0F) && (vex.p==VEX_P_NONE))
        addr = RunAVX_0F(emu, vex, addr, step);
    else  if( (vex.m==VEX_M_0F38) && (vex.p==VEX_P_NONE))
        addr = RunAVX_0F38(emu, vex, addr, step);
    else if( (vex.m==VEX_M_0F) && (vex.p==VEX_P_66))
        addr = RunAVX_660F(emu, vex, addr, step);
    else if( (vex.m==VEX_M_0F) && (vex.p==VEX_P_F2))
        addr = RunAVX_F20F(emu, vex, addr, step);
    else if( (vex.m==VEX_M_0F) && (vex.p==VEX_P_F3))
        addr = RunAVX_F30F(emu, vex, addr, step);
    else if( (vex.m==VEX_M_0F38) && (vex.p==VEX_P_66))
        addr = RunAVX_660F38(emu, vex, addr, step);
    else if( (vex.m==VEX_M_0F3A) && (vex.p==VEX_P_66))
        addr = RunAVX_660F3A(emu, vex, addr, step);
    else if( (vex.m==VEX_M_0F38) && (vex.p==VEX_P_F2))
        addr = RunAVX_F20F38(emu, vex, addr, step);
    else if( (vex.m==VEX_M_0F38) && (vex.p==VEX_P_F3))
        addr = RunAVX_F30F38(emu, vex, addr, step);
    else if( (vex.m==VEX_M_0F3A) && (vex.p==VEX_P_F2))
        addr = RunAVX_F20F3A(emu, vex, addr, step);
    else if( (vex.m==VEX_M_0F3A) && (vex.p==VEX_P_F3))
        addr = RunAVX_F30F3A(emu, vex, addr, step);
    else addr = 0;

    if(!addr)
        printf_log(LOG_INFO, "Unimplemented %s opcode size %d prefix %s map %s opcode %02X ",
            vex.evex ? "EVEX" : "AVX", 128<<vex.l, avx_prefix_string(vex.p), avx_map_string(vex.m), opcode);
    else {
        if(vex_zmm_clear_dst >= 0)
            clearZMM_hi(emu, vex_zmm_clear_dst);
        if(vex_zmm_clear_dst2 >= 0)
            clearZMM_hi(emu, vex_zmm_clear_dst2);
    }
#endif

    return addr;
}
