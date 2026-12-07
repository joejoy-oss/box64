// SPDX-License-Identifier: MIT
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <signal.h>
#include <sys/types.h>
#include <unistd.h>
#include <stddef.h>

#include "debug.h"
#include "box64stack.h"
#include "x64emu.h"
#include "x64test.h"
#include "x64emu_private.h"
#include "x64run_private.h"

typedef struct {
    uintptr_t addr;
    uint8_t   size;
    uint8_t   data[8];
} evex_shadow_write_t;
__thread evex_shadow_write_t g_evex_shadow_writes[64];
__thread int g_evex_shadow_nwrites = 0;
#include "x64primop.h"
#include "x64trace.h"
#include "x87emu_private.h"
#include "box64context.h"
#include "bridge.h"
#include "khash.h"

KHASH_SET_INIT_INT64(testerror)
static kh_testerror_t    *testerror = NULL;

static int is_duplicate(uintptr_t ip)
{
    if(BOX64ENV(dynarec_test_nodup)) {
        if(!testerror)
            testerror = kh_init(testerror);
        khint_t k;
        int ret;
        k = kh_put(testerror, testerror, ip, &ret);
        if(!ret) // key is present, already warned
            return 1;
    }
    return 0;
}

void print_banner(x64emu_t* ref)
{
    zydis_dec_t* dec = (ref->segs[_CS] == 0x23) ? my_context->dec32 : my_context->dec;

    printf_log(LOG_NONE, "Warning, difference between %s Interpreter and Dynarec in %p",
        (ref->segs[_CS] == 0x23) ? "x86" : "x64", (void*)ref->old_ip);
    if (dec) {
        printf_log_prefix(0, LOG_NONE, " (%s)\n", DecodeX64Trace(dec, ref->old_ip, 1));
    } else {
        printf_log_prefix(0, LOG_NONE, "(%02x %02x %02x %02x %02x %02x %02x %02x)\n",
            ((uint8_t*)ref->old_ip)[0], ((uint8_t*)ref->old_ip)[1], ((uint8_t*)ref->old_ip)[2], ((uint8_t*)ref->old_ip)[3],
            ((uint8_t*)ref->old_ip)[4], ((uint8_t*)ref->old_ip)[5], ((uint8_t*)ref->old_ip)[6], ((uint8_t*)ref->old_ip)[7]);
    }
    printf_log(LOG_NONE, "------------------------------------------------\n");
    printf_log(LOG_NONE, "DIFF: Dynarec |  Interpreter\n");
    printf_log(LOG_NONE, "------------------------------------------------\n");
    // printf_log(LOG_NONE, "%s\n", DumpCPURegs(ref, ref->old_ip, ref->segs[_CS]==0x23));
}
#define BANNER(A) if(!banner) {duplicate=is_duplicate(ref->old_ip); banner=1; if(!duplicate) print_banner(ref);} if(!duplicate) { A }
void x64test_check(x64emu_t* ref, uintptr_t ip)
{
    int banner = 0;
    int duplicate = 0;
    x64test_t* test = &ref->test;
    x64emu_t* emu = test->emu;

    if(memcmp(ref->regs, emu->regs, sizeof(emu->regs))) {
        static const char* regname[] = {"RAX", "RCX", "RDX", "RBX", "RSP", "RBP", "RSI", "RDI",
                                        " R8", " R9", "R10", "R11", "R12", "R13", "R14", "R15"};
        BANNER(
        for(int i=0; i<16; ++i) {
            if(ref->regs[i].q[0]!=emu->regs[i].q[0]) {
                printf_log(LOG_NONE, "%s: %016zx | %016zx\n", regname[i], ref->regs[i].q[0], emu->regs[i].q[0]);
            }
        })
    }
    if(ip!=emu->ip.q[0]) {
        BANNER(printf_log(LOG_NONE, "RIP: %016zx | %016zx\n", ip, emu->ip.q[0]);)
    }
    // flags are volatile, so don't test them
    //memcpy(&ref->eflags, &emu->eflags, sizeof(emu->eflags));
    if(!duplicate && memcmp(ref->segs, emu->segs, sizeof(emu->segs))) {
        static const char* segname[] = {"ES", "CS", "SS", "DS", "FS", "GS"};
        BANNER(
        for(int i=0; i<6; ++i) {
            if(ref->segs[i]!=emu->segs[i]) {
                printf_log(LOG_NONE, "%s: %04x | %04x\n", segname[i], ref->segs[i], emu->segs[i]);
            }
        })
    }
    if(ref->top != emu->top) {
        BANNER(printf_log(LOG_NONE, "X87 TOP: %d | %d\n", ref->top, emu->top);)
    }
    if(ref->fpu_stack != emu->fpu_stack) {
        BANNER(printf_log(LOG_NONE, "X87 STACK: %d | %d\n", ref->fpu_stack, emu->fpu_stack);)
    }
    if(ref->fpu_stack && !duplicate && memcmp(ref->x87, emu->x87, sizeof(emu->x87))) {
        // need to check each regs, unused one might have different left over value
        for(int i=0; i<ref->fpu_stack; ++i) {
            if(ref->x87[(ref->top+i)&7].d != emu->x87[(emu->top+i)&7].d) {
                BANNER(
                    printf_log(LOG_NONE, "ST%d: %g(0x%lx) | %g(0x%lx)\n", i, ref->x87[(ref->top+i)&7].d, ref->x87[(ref->top+i)&7].q, emu->x87[(emu->top+i)&7].d, emu->x87[(emu->top+i)&7].q);
                )
            }
        }
    }
    //memcpy(ref->fpu_ld, emu->fpu_ld, sizeof(emu->fpu_ld));
    //memcpy(ref->fpu_ll, emu->fpu_ll, sizeof(emu->fpu_ll));
    if(ref->fpu_tags != emu->fpu_tags) {
        BANNER(printf_log(LOG_NONE, "X87 TAGS: %x | %x\n", ref->fpu_tags, emu->fpu_tags);)
    }
    if(ref->cw.x16 != emu->cw.x16) {
        BANNER(printf_log(LOG_NONE, "X87 CW: %x | %x\n", ref->cw.x16, emu->cw.x16);)
    }
    if(ref->sw.x16 != emu->sw.x16) {
        BANNER(printf_log(LOG_NONE, "X87 SW: %x | %x\n", ref->sw.x16, emu->sw.x16);)
    }
    if(!duplicate && memcmp(ref->mmx, emu->mmx, sizeof(emu->mmx))) {
        BANNER(
        for(int i=0; i<8; ++i) {
            if(ref->mmx[i].q!=emu->mmx[i].q) {
                printf_log(LOG_NONE, "EMM[%d]: %016x | %016x\n", i, ref->mmx[i].q, emu->mmx[i].q);
            }
        })
    }
    if(ref->mxcsr.x32 != emu->mxcsr.x32) {
        BANNER(printf_log(LOG_NONE, "MXCSR: %x | %x\n", ref->mxcsr.x32, emu->mxcsr.x32);)
    }
    if(BOX64ENV(avx)) {
        int diff = 0;
        for(int i=0; i<16; ++i)
            if(getYMM(ref, i)->u128!=getYMM(emu, i)->u128) { diff = 1; break; }
        if(!duplicate && diff) {
            BANNER(
            for(int i=0; i<16; ++i) {
                if(getYMM(ref, i)->u128!=getYMM(emu, i)->u128) {
                    printf_log(LOG_NONE, "YMM[%02d]: %016zx-%016zx | %016zx-%016zx\n", i, getYMM(ref, i)->q[1], getYMM(ref, i)->q[0], getYMM(emu, i)->q[1], getYMM(emu, i)->q[0]);
                }
            })
        }
    }
    if(BOX64ENV(avx) == 2 && !box64_is32bits) {
        int zdiff = 0;
        for(int i=0; i<16; ++i)
            if(memcmp(ref->zmm_hi[i], emu->zmm_hi[i], 32) || memcmp(ref->zmm_ext[i], emu->zmm_ext[i], 64)) { zdiff = 1; break; }
        for(int i=0; i<8; ++i)
            if(ref->kreg[i] != emu->kreg[i]) { zdiff = 1; break; }
        if(!duplicate && zdiff) {
            BANNER(
            for(int i=0; i<16; ++i) {
                if(memcmp(ref->zmm_hi[i], emu->zmm_hi[i], 32)) {
                    printf_log(LOG_NONE, "ZMM_HI[%02d]: %016zx-%016zx-%016zx-%016zx | %016zx-%016zx-%016zx-%016zx\n",
                        i, ref->zmm_hi[i][3], ref->zmm_hi[i][2], ref->zmm_hi[i][1], ref->zmm_hi[i][0],
                        emu->zmm_hi[i][3], emu->zmm_hi[i][2], emu->zmm_hi[i][1], emu->zmm_hi[i][0]);
                }
            }
            for(int i=0; i<16; ++i) {
                if(memcmp(ref->zmm_ext[i], emu->zmm_ext[i], 64)) {
                    printf_log(LOG_NONE, "ZMM[%02d]: %016zx..%016zx | %016zx..%016zx\n",
                        16+i, ref->zmm_ext[i][7], ref->zmm_ext[i][0], emu->zmm_ext[i][7], emu->zmm_ext[i][0]);
                }
            }
            for(int i=0; i<8; ++i) {
                if(ref->kreg[i] != emu->kreg[i]) {
                    printf_log(LOG_NONE, "K[%d]: %016zx | %016zx\n", i, ref->kreg[i], emu->kreg[i]);
                }
            })
        }
    }
    {
        int diff = 0;
        for(int i=0; i<16; ++i)
            if(getXMM(ref, i)->u128!=getXMM(emu, i)->u128) { diff = 1; break; }
        if(!duplicate && diff) {
            BANNER(
            for(int i=0; i<16; ++i) {
                if(getXMM(ref, i)->u128!=getXMM(emu, i)->u128) {
                    printf_log(LOG_NONE, "XMM[%02d]: %016zx-%016zx | %016zx-%016zx\n", i, getXMM(ref, i)->q[1], getXMM(ref, i)->q[0], getXMM(emu, i)->q[1], getXMM(emu, i)->q[0]);
                }
            })
        }
    }
    if(test->memsize) {
        if(!duplicate && memcmp(test->mem, (void*)test->memaddr, test->memsize)) {
            BANNER(
            printf_log(LOG_NONE, "MEM: @%p :\n", (void*)test->memaddr);
            for(int i=0; i<test->memsize; ++i)
                printf_log_prefix(0, LOG_NONE, " %02x", ((uint8_t*)test->memaddr)[i]);
            printf_log_prefix(0, LOG_NONE, "\n");
            for(int i=0; i<test->memsize; ++i)
                printf_log_prefix(0, LOG_NONE, " %02x", test->mem[i]);
            printf_log_prefix(0, LOG_NONE, "\n");
            )
        }
    }
    if(g_evex_shadow_nwrites) {
        for(int w = 0; w < g_evex_shadow_nwrites; ++w) {
            evex_shadow_write_t* sw = &g_evex_shadow_writes[w];
            if(!duplicate && memcmp(sw->data, (void*)sw->addr, sw->size)) {
                BANNER(
                printf_log(LOG_NONE, "EVEX MEM[%d]: @%p (sz=%u):\n", w, (void*)sw->addr, sw->size);
                for(int i = 0; i < sw->size; ++i)
                    printf_log_prefix(0, LOG_NONE, " %02x", ((uint8_t*)sw->addr)[i]);
                printf_log_prefix(0, LOG_NONE, "\n");
                for(int i = 0; i < sw->size; ++i)
                    printf_log_prefix(0, LOG_NONE, " %02x", sw->data[i]);
                printf_log_prefix(0, LOG_NONE, "\n");
                )
            }
        }
    }
    if(banner) { // there was an error, re-sync!
        CopyEmu(emu, ref);
        emu->tlsdata = ref->tlsdata;
    }
}
#undef BANNER

void x64test_step(x64emu_t* ref, uintptr_t ip, int step)
{
    x64test_t* test = &ref->test;
    if(!test->test) {
        test->clean = 0;
        return;
    }
    if(!step) {
        // Check the previous instruction, then let the actual interpreter
        // call execute this one, including any real fault or side effect.
        if(test->clean && test->emu)
            x64test_check(ref, ip);
        test->clean = 0;
        return;
    }
    // check if test is a valid emu struct
    if(!test->emu) {
        test->emu = NewX64Emu(my_context, ip, (uintptr_t)ref->init_stack, ref->size_stack, 0);
        test->ref = ref;
        CopyEmu(test->emu, ref);
        test->emu->tlsdata = ref->tlsdata;
    } else {
        // check if IP is same, else, sync
        uintptr_t prev_ip = test->emu->ip.q[0];
        if(test->clean)
            x64test_check(ref, ip);
        if(ip != prev_ip || !test->test || !test->clean) {
            CopyEmu(test->emu, ref);
            test->emu->tlsdata = ref->tlsdata;
            test->ref = ref;
        }
    }
    // do a dry single step
    test->memsize = 0;
    g_evex_shadow_nwrites = 0;
    test->clean = 1;
    ref->old_ip = ip;

    RunTest(test);
    // this will be analyzed next step
}
