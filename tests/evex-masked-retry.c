// SPDX-License-Identifier: MIT
#define _GNU_SOURCE
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/mman.h>
#include <unistd.h>

static uint32_t *page;
static size_t length;
static volatile sig_atomic_t deliveries;

static void enable_read(int sig, siginfo_t *info, void *context)
{
    (void)sig;
    (void)context;
    if (++deliveries != 1 || info->si_addr != page || mprotect(page, length, PROT_READ)) _exit(2);
}

// The called block starts with the masked load. The caller supplies k1.
extern void read_lanes(uint32_t *, uint32_t *);
asm(".text\nread_lanes:\n\tvmovups (%rdi), %zmm0{%k1}{z}\n\tvmovups %zmm0, (%rsi)\n\tret");

int main(void)
{
    length = sysconf(_SC_PAGESIZE);
    page = mmap(NULL, length, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (page == MAP_FAILED) return 2;
    for (int i = 0; i < 16; ++i) page[i] = 100 + i;
    struct sigaction sa = {.sa_sigaction = enable_read, .sa_flags = SA_SIGINFO};
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGSEGV, &sa, NULL) || mprotect(page, length, PROT_NONE)) return 2;
    uint32_t result[16];
    const unsigned mask = 0x5555;
    asm volatile("kmovw %0, %%k1" :: "r"(mask) : "k1");
    read_lanes(page, result);
    for (int i = 0; i < 16; ++i)
        if (result[i] != ((mask >> i & 1) ? page[i] : 0)) return 1;
    printf("signals=%d lanes=16\n", (int)deliveries);
    return deliveries != 1;
}
