// SPDX-License-Identifier: MIT
#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/time.h>

static volatile sig_atomic_t deliveries;

static void tick(int sig)
{
    (void)sig;
    ++deliveries;
}

static void compute(double result[16])
{
    unsigned count = 4096;
    const double seed[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    asm volatile("vmovupd (%[seed]), %%zmm0\n\t"
                 "vmovapd %%zmm0, %%zmm16\n\t"
                 "vaddpd %%zmm0, %%zmm0, %%zmm24\n\t"
                 "1: vfmadd231pd %%zmm0, %%zmm0, %%zmm16\n\t"
                 "vfmadd231pd %%zmm0, %%zmm0, %%zmm24\n\t"
                 "dec %[count]\n\tjnz 1b\n\t"
                 "vmovupd %%zmm16, (%[result])\n\t"
                 "vmovupd %%zmm24, 64(%[result])"
                 : [count] "+&r"(count)
                 : [seed] "r"(seed), [result] "r"(result)
                 : "cc", "memory", "zmm0", "zmm16", "zmm24");
}

int main(void)
{
    double reference[16], sample[16];
    compute(reference);
    for (unsigned i = 0; i < 16; ++i) {
        const double x = 1 + i % 8;
        if (reference[i] != x * (1 + i / 8) + 4096 * x * x) return 1;
    }
    struct sigaction sa = {.sa_handler = tick};
    sigemptyset(&sa.sa_mask);
    const struct itimerval timer = {{0, 2000}, {0, 2000}}, off = {0};
    if (sigaction(SIGALRM, &sa, NULL) || setitimer(ITIMER_REAL, &timer, NULL)) return 2;
    unsigned runs = 0, mismatches = 0;
    do {
        compute(sample);
        ++runs;
        if (memcmp(reference, sample, sizeof(sample))) ++mismatches;
    } while (deliveries < 100 || runs < 16);
    if (setitimer(ITIMER_REAL, &off, NULL)) return 2;
    printf("deliveries=%d runs=%u mismatches=%u window=unknown\n", (int)deliveries, runs, mismatches);
    return mismatches != 0;
}
