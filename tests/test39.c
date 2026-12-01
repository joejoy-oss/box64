// AVX-512 core state test: VEX upper-zeroing, XSAVE/XRSTOR, signal context, embedded rounding.
#include <immintrin.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static volatile int got_sig = 0;

static void sigusr1_handler(int sig)
{
    (void)sig;
    got_sig = 1;
    static const uint64_t junk[8] __attribute__((aligned(64))) = {
        0xDEAD, 0xBEEF, 0xCAFE, 0xBABE, 0x1111, 0x2222, 0x3333, 0x4444
    };
    uint64_t km = 0x5555;
    __asm__ volatile(
        "vmovdqa64 (%0), %%zmm1\n\t"
        "vmovdqa64 (%0), %%zmm20\n\t"
        "kmovq %1, %%k3\n\t"
        : : "r"(junk), "r"(km) : "zmm1", "zmm20", "k3"
    );
}

int main(void)
{
    uint64_t pat1[8] __attribute__((aligned(64))) = {
        0x0101010101010101ULL, 0x0202020202020202ULL,
        0x0303030303030303ULL, 0x0404040404040404ULL,
        0x0505050505050505ULL, 0x0606060606060606ULL,
        0x0707070707070707ULL, 0x0808080808080808ULL
    };
    uint64_t pat20[8] __attribute__((aligned(64))) = {
        0xA1A1A1A1A1A1A1A1ULL, 0xA2A2A2A2A2A2A2A2ULL,
        0xA3A3A3A3A3A3A3A3ULL, 0xA4A4A4A4A4A4A4A4ULL,
        0xA5A5A5A5A5A5A5A5ULL, 0xA6A6A6A6A6A6A6A6ULL,
        0xA7A7A7A7A7A7A7A7ULL, 0xA8A8A8A8A8A8A8A8ULL
    };
    uint64_t zero[8] __attribute__((aligned(64))) = {0};
    uint64_t out1[8] __attribute__((aligned(64))) = {0};
    uint64_t out20[8] __attribute__((aligned(64))) = {0};
    uint64_t tmp32[4] __attribute__((aligned(32))) = {0};
    uint8_t xbuf[4096] __attribute__((aligned(64)));
    memset(xbuf, 0, sizeof(xbuf));
    uint64_t k_in = 0x123456789ABCDEF0ULL, k_out = 0;

    // 1. VEX store preserves source zmm1 upper; VEX write zeroes dest zmm1 upper
    __asm__ volatile(
        "vmovdqa64 (%0), %%zmm1\n\t"
        "vmovdqu %%ymm1, (%1)\n\t"
        "vmovdqa64 %%zmm1, (%2)\n\t"
        : : "r"(pat1), "r"(tmp32), "r"(out1) : "zmm1", "memory"
    );
    printf("vex_store_keeps_hi=%d\n", memcmp(out1 + 4, pat1 + 4, 32) == 0);

    __asm__ volatile(
        "vmovdqa64 (%0), %%zmm1\n\t"
        "vmovdqu (%1), %%ymm1\n\t"
        "vmovdqa64 %%zmm1, (%2)\n\t"
        : : "r"(pat1), "r"(tmp32), "r"(out1) : "zmm1", "memory"
    );
    printf("vex_write_zeroes_hi=%d\n", memcmp(out1 + 4, zero, 32) == 0);

    // 2. XSAVE / XRSTOR round-trip
    __asm__ volatile(
        "vmovdqa64 (%1), %%zmm1\n\t"
        "vmovdqa64 (%2), %%zmm20\n\t"
        "kmovq %3, %%k3\n\t"
        "movl $0xE7, %%eax\n\t"
        "xorl %%edx, %%edx\n\t"
        "xsave (%4)\n\t"
        "vmovdqa64 (%5), %%zmm1\n\t"
        "vmovdqa64 (%5), %%zmm20\n\t"
        "xorq %%rcx, %%rcx\n\t"
        "kmovq %%rcx, %%k3\n\t"
        "movl $0xE7, %%eax\n\t"
        "xorl %%edx, %%edx\n\t"
        "xrstor (%4)\n\t"
        "vmovdqa64 %%zmm1, (%6)\n\t"
        "vmovdqa64 %%zmm20, (%7)\n\t"
        "kmovq %%k3, %0\n\t"
        : "=r"(k_out)
        : "r"(pat1), "r"(pat20), "r"(k_in), "r"(xbuf), "r"(zero), "r"(out1), "r"(out20)
        : "rax", "rcx", "rdx", "zmm1", "zmm20", "k3", "memory"
    );
    printf("xsave_xrstor=%d\n",
           memcmp(out1, pat1, 64) == 0 && memcmp(out20, pat20, 64) == 0 && k_out == k_in);

    // 3. Signal preservation
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = sigusr1_handler;
    sigaction(SIGUSR1, &sa, NULL);
    memset(out1, 0, 64);
    memset(out20, 0, 64);
    k_out = 0;
    __asm__ volatile(
        "vmovdqa64 (%0), %%zmm1\n\t"
        "vmovdqa64 (%1), %%zmm20\n\t"
        "kmovq %2, %%k3\n\t"
        : : "r"(pat1), "r"(pat20), "r"(k_in) : "zmm1", "zmm20", "k3"
    );
    __asm__ volatile(
        "movl $39, %%eax\n\t"
        "syscall\n\t"
        "movq %%rax, %%rdi\n\t"
        "movl $10, %%esi\n\t"
        "movl $62, %%eax\n\t"
        "syscall\n\t"
        "vmovdqa64 %%zmm1, (%1)\n\t"
        "vmovdqa64 %%zmm20, (%2)\n\t"
        "kmovq %%k3, %0\n\t"
        : "=r"(k_out)
        : "r"(out1), "r"(out20)
        : "rax", "rcx", "rdi", "rsi", "r11", "memory"
    );
    printf("signal_preserve=%d\n",
           got_sig && memcmp(out1, pat1, 64) == 0 && memcmp(out20, pat20, 64) == 0 && k_out == k_in);

    // 4. Embedded rounding {rd-sae} vs {ru-sae} vs {rz-sae} on 1.0 +/- 1e-17
    volatile double a[8] __attribute__((aligned(64))) = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    volatile double b[8] __attribute__((aligned(64))) = {1e-17, -1e-17, 1e-17, -1e-17, 1e-17, -1e-17, 1e-17, -1e-17};
    double r_ru[8] __attribute__((aligned(64))) = {0};
    double r_rd[8] __attribute__((aligned(64))) = {0};
    double r_rz[8] __attribute__((aligned(64))) = {0};
    __m512d va = _mm512_load_pd((const double*)a);
    __m512d vb = _mm512_load_pd((const double*)b);
    _mm512_store_pd(r_ru, _mm512_add_round_pd(va, vb, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC));
    _mm512_store_pd(r_rd, _mm512_add_round_pd(va, vb, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
    _mm512_store_pd(r_rz, _mm512_add_round_pd(va, vb, _MM_FROUND_TO_ZERO    | _MM_FROUND_NO_EXC));
    printf("er_ru_gt1=%d er_rd_lt1=%d er_rz_eq1=%d\n",
           r_ru[0] > 1.0, r_rd[1] < 1.0, r_rz[0] == 1.0);
    return 0;
}
