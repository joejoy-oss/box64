// SPDX-License-Identifier: MIT
#include <setjmp.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>

static sigjmp_buf resume;

static void on_sigill(int sig)
{
    siglongjmp(resume, sig);
}

static int check(int evex)
{
    if (sigsetjmp(resume, 1)) return SIGILL;
    if (evex) asm volatile("vpxord %%zmm0, %%zmm0, %%zmm0" ::: "zmm0");
    else asm volatile("kxorw %%k1, %%k1, %%k1" ::: "k1");
    return 0;
}

int main(int argc, char **argv)
{
    if (argc != 2 || (strcmp(argv[1], "on") && strcmp(argv[1], "off"))) return 2;
    struct sigaction sa = {.sa_handler = on_sigill};
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGILL, &sa, NULL)) return 2;
    int expected = strcmp(argv[1], "on") ? SIGILL : 0;
    int evex = check(1);
    int vex_k = check(0);
    printf("EVEX=%d VEX-k=%d expected=%d\n", evex, vex_k, expected);
    return evex != expected || vex_k != expected;
}
