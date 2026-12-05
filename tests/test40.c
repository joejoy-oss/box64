// SPDX-License-Identifier: MIT
// Persistent native x86-64 differential test for EVEX FP64 (packed & scalar)
// unmasked overflow/underflow MXCSR.PE, rounding, masking, signal, RIP, and
// uncommitted destination register semantics.
#define _GNU_SOURCE
#include <cpuid.h>
#include <inttypes.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <ucontext.h>

static sigjmp_buf resume;
static uintptr_t expected_ip;
static unsigned high_zmm_offset;
static volatile sig_atomic_t got_sig, got_code, got_mxcsr, got_rip_match;
static uint64_t got_dst_lane0;
static _Alignas(64) uint64_t a[8], b[8], c[8], dst_init[8], out[8];
static uint32_t mxcsr, after, reset = 0x1f80;
static unsigned mask;

static void trap(int sig, siginfo_t *si, void *ctx)
{
    const ucontext_t *uc = ctx;
    const unsigned char *fp = (const unsigned char *)uc->uc_mcontext.fpregs;
    uintptr_t ip = uc->uc_mcontext.gregs[REG_RIP];
    got_sig = sig;
    got_code = si->si_code;
    got_mxcsr = uc->uc_mcontext.fpregs->mxcsr;
    got_rip_match = (ip == expected_ip);
    memcpy(&got_dst_lane0, fp + high_zmm_offset, sizeof(got_dst_lane0));
    siglongjmp(resume, 1);
}

#define RUN_OP(insn) __asm__ volatile( \
    "leaq 1f(%%rip), %%rax\n\tmovq %%rax, %[site]\n\t" \
    "kmovw %[k], %%k1\n\t" \
    "vmovupd %[a], %%zmm16\n\tvmovupd %[b], %%zmm17\n\tvmovupd %[c], %%zmm18\n\t" \
    "ldmxcsr %[ctl]\n\t" \
    "1: " insn "\n\t" \
    "stmxcsr %[st]\n\tvmovupd %%zmm16, %[out]" \
    : [site] "=m"(expected_ip), [st] "=m"(after), [out] "=m"(out) \
    : [a] "m"(a), [b] "m"(b), [c] "m"(c), [ctl] "m"(mxcsr), [k] "r"(mask) \
    : "rax", "k1", "zmm16", "zmm17", "zmm18", "memory")

static void run_case(const char *name, uint32_t ctl, unsigned k,
                     uint64_t x, uint64_t y, uint64_t z)
{
    mxcsr = ctl;
    mask = k;
    got_sig = got_code = got_mxcsr = got_rip_match = 0;
    got_dst_lane0 = 0;
    memset(out, 0, sizeof(out));
    for (int i = 0; i < 8; ++i) {
        a[i] = x;
        b[i] = y;
        c[i] = z;
        dst_init[i] = x;
    }
    if (!sigsetjmp(resume, 1)) {
        if (!strcmp(name, "vmulpd"))             RUN_OP("vmulpd %%zmm17, %%zmm16, %%zmm16");
        else if (!strcmp(name, "vmulsd"))        RUN_OP("vmulsd %%xmm17, %%xmm16, %%xmm16");
        else if (!strcmp(name, "vmulpd-mask"))   RUN_OP("vmulpd %%zmm17, %%zmm16, %%zmm16%{%%k1%}");
        else if (!strcmp(name, "vmulpd-ru-sae")) RUN_OP("vmulpd %{ru-sae%}, %%zmm17, %%zmm16, %%zmm16");
        else if (!strcmp(name, "vmulpd-rd-sae")) RUN_OP("vmulpd %{rd-sae%}, %%zmm17, %%zmm16, %%zmm16");
        else if (!strcmp(name, "vdivpd"))        RUN_OP("vdivpd %%zmm17, %%zmm16, %%zmm16");
        else if (!strcmp(name, "vdivsd"))        RUN_OP("vdivsd %%xmm17, %%xmm16, %%xmm16");
        else if (!strcmp(name, "vaddpd"))        RUN_OP("vaddpd %%zmm17, %%zmm16, %%zmm16");
        else if (!strcmp(name, "vaddsd"))        RUN_OP("vaddsd %%xmm17, %%xmm16, %%xmm16");
        else if (!strcmp(name, "vsubpd"))        RUN_OP("vsubpd %%zmm17, %%zmm16, %%zmm16");
        else if (!strcmp(name, "vsubsd"))        RUN_OP("vsubsd %%xmm17, %%xmm16, %%xmm16");
        else if (!strcmp(name, "vfmadd132pd"))   RUN_OP("vfmadd132pd %%zmm17, %%zmm18, %%zmm16");
        else if (!strcmp(name, "vfmadd132sd"))   RUN_OP("vfmadd132sd %%xmm17, %%xmm18, %%xmm16");
        else if (!strcmp(name, "vfmadd132pd-k")) RUN_OP("vfmadd132pd %%zmm17, %%zmm18, %%zmm16%{%%k1%}");
        else return;
    }
    __asm__ volatile("ldmxcsr %0" :: "m"(reset));
    if (got_sig) {
        printf("%-14s %04x k=%02x %016" PRIx64 " %016" PRIx64 " %016" PRIx64
               " | sig=%d code=%d csr=%04x rip=%d dst_unchanged=%d\n",
               name, ctl, k, x, y, z, got_sig, got_code, (unsigned)got_mxcsr,
               (int)got_rip_match, got_dst_lane0 == dst_init[0]);
    } else {
        printf("%-14s %04x k=%02x %016" PRIx64 " %016" PRIx64 " %016" PRIx64
               " | sig=0 code=0 csr=%04x out=%016" PRIx64 "\n",
               name, ctl, k, x, y, z, after, out[0]);
    }
}

int main(void)
{
    unsigned size, ecx, edx;
    __cpuid_count(0xd, 7, size, high_zmm_offset, ecx, edx);
    if (size < 64) return 77;

    struct sigaction sa = {.sa_sigaction = trap, .sa_flags = SA_SIGINFO};
    sigemptyset(&sa.sa_mask);
    sigaction(SIGFPE, &sa, NULL);
    sigaction(SIGILL, &sa, NULL);
    sigaction(SIGSEGV, &sa, NULL);

    const uint64_t DBL_MAX_B = 0x7fefffffffffffffULL;
    const uint64_t DBL_MIN_B = 0x0010000000000000ULL;
    const uint64_t SUB_1     = 0x0000000000000001ULL;
    const uint64_t ONE       = 0x3ff0000000000000ULL;
    const uint64_t TWO       = 0x4000000000000000ULL;
    const uint64_t THREE     = 0x4008000000000000ULL;
    const uint64_t HALF      = 0x3fe0000000000000ULL;
    const uint64_t NEAR_2    = 0x4000000000000001ULL;
    const uint64_t TINY_MUL  = 0x3fb0000000000001ULL;
    const uint64_t DBL_MIN_P = 0x0010000000000001ULL;
    const uint64_t NEG_MAX   = 0xffefffffffffffffULL;

    // 1. Multiply overflow/underflow: exact (PE=0) vs inexact (PE=1)
    run_case("vmulpd",      0x1b80, 0xff, DBL_MAX_B, TWO,      0);
    run_case("vmulsd",      0x1b80, 0xff, DBL_MAX_B, TWO,      0);
    run_case("vmulpd",      0x1b80, 0xff, DBL_MAX_B, NEAR_2,   0);
    run_case("vmulsd",      0x1b80, 0xff, DBL_MAX_B, NEAR_2,   0);
    run_case("vmulpd",      0x1780, 0xff, DBL_MIN_B, HALF,     0);
    run_case("vmulpd",      0x1780, 0xff, DBL_MIN_B, TINY_MUL, 0);
    run_case("vmulsd",      0x1780, 0xff, DBL_MIN_B, TINY_MUL, 0);
    run_case("vmulpd",      0x1780, 0xff, DBL_MIN_P, TINY_MUL, 0);
    run_case("vmulsd",      0x1780, 0xff, DBL_MIN_P, TINY_MUL, 0);
    run_case("vmulpd",      0x1f80, 0xff, DBL_MAX_B, TWO,      0); // masked overflow -> OE|PE

    // 2. Rounding modes (RD/RU/RZ) with unmasked overflow/underflow + SAE
    run_case("vmulpd",      0x3b80, 0xff, DBL_MAX_B, TWO,      0);
    run_case("vmulpd",      0x5b80, 0xff, DBL_MAX_B, NEAR_2,   0);
    run_case("vmulpd",      0x7780, 0xff, DBL_MIN_B, TINY_MUL, 0);
    run_case("vmulpd-ru-sae", 0x1b80, 0xff, DBL_MAX_B, TWO,    0);
    run_case("vmulpd-rd-sae", 0x1780, 0xff, DBL_MIN_B, TINY_MUL, 0);

    // 3. Masking: active vs masked-off under unmasked trap
    run_case("vmulpd-mask", 0x1b80, 0x00, DBL_MAX_B, TWO,      0);
    run_case("vmulpd-mask", 0x1b80, 0x01, DBL_MAX_B, TWO,      0);
    run_case("vmulpd-mask", 0x1780, 0x00, DBL_MIN_B, TINY_MUL, 0);

    // 4. Division overflow/underflow: exact (PE=0) vs inexact (PE=1)
    run_case("vdivpd",      0x1b80, 0xff, ONE,       SUB_1,    0);
    run_case("vdivsd",      0x1b80, 0xff, ONE,       SUB_1,    0);
    run_case("vdivpd",      0x1b80, 0xff, THREE,     SUB_1,    0);
    run_case("vdivpd",      0x1b80, 0xff, ONE,       0x0000000000000003ULL, 0);
    run_case("vdivpd",      0x1780, 0xff, SUB_1,     TWO,      0);
    run_case("vdivsd",      0x1780, 0xff, SUB_1,     TWO,      0);
    run_case("vdivpd",      0x1780, 0xff, SUB_1,     THREE,    0);
    run_case("vdivsd",      0x1780, 0xff, SUB_1,     THREE,    0);

    // 5. Add / Sub overflow: exact (PE=0) vs inexact (PE=1)
    run_case("vaddpd",      0x1b80, 0xff, DBL_MAX_B, DBL_MAX_B, 0);
    run_case("vaddsd",      0x1b80, 0xff, DBL_MAX_B, DBL_MAX_B, 0);
    run_case("vaddpd",      0x1b80, 0xff, DBL_MAX_B, 0x7fdfffffffffffffULL, 0);
    run_case("vsubpd",      0x1b80, 0xff, DBL_MAX_B, NEG_MAX,  0);
    run_case("vsubsd",      0x1b80, 0xff, DBL_MAX_B, NEG_MAX,  0);
    run_case("vsubpd",      0x1b80, 0xff, DBL_MAX_B, 0xffdfffffffffffffULL, 0);

    // 6. FMA overflow/underflow: exact (PE=0) vs inexact (PE=1) + masked
    run_case("vfmadd132pd", 0x1b80, 0xff, DBL_MAX_B, TWO,      TWO);
    run_case("vfmadd132sd", 0x1b80, 0xff, DBL_MAX_B, TWO,      TWO);
    run_case("vfmadd132pd", 0x1b80, 0xff, ONE,       DBL_MAX_B, DBL_MAX_B);
    run_case("vfmadd132sd", 0x1b80, 0xff, ONE,       DBL_MAX_B, DBL_MAX_B);
    run_case("vfmadd132pd", 0x1780, 0xff, HALF,      SUB_1,    SUB_1);
    run_case("vfmadd132sd", 0x1780, 0xff, HALF,      SUB_1,    SUB_1);
    run_case("vfmadd132pd", 0x1780, 0xff, SUB_1,     SUB_1,    SUB_1);
    run_case("vfmadd132pd-k", 0x1b80, 0x00, DBL_MAX_B, TWO,    TWO);
    run_case("vfmadd132pd-k", 0x1b80, 0x01, ONE,     DBL_MAX_B, DBL_MAX_B);

    return 0;
}
