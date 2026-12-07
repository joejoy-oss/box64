// SPDX-License-Identifier: MIT
#define _GNU_SOURCE
#include <cpuid.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

extern const char zmm_fault_site[];
static void* guard;
static size_t page_size;
static unsigned ymm_offset, zmm_hi_offset, zmm_ext_offset;
static volatile sig_atomic_t observed, address_matches, rip_matches, gpr_matches;
static uint64_t saved[2][8];
static int edit_frame;

static void on_segv(int sig, siginfo_t* info, void* context)
{
    ucontext_t* state = context;
    unsigned char* fp = (unsigned char*)state->uc_mcontext.fpregs;
    observed = sig;
    address_matches = info->si_addr == guard;
    rip_matches = state->uc_mcontext.gregs[REG_RIP] == (uintptr_t)zmm_fault_site;
    gpr_matches = state->uc_mcontext.gregs[REG_RCX] == 42;
    if (!address_matches || !rip_matches || !fp) _exit(2);

    memcpy(&saved[0][0], &state->uc_mcontext.fpregs->_xmm[0], 16);
    memcpy(&saved[0][2], fp + ymm_offset, 16);
    memcpy(&saved[0][4], fp + zmm_hi_offset, 32);
    memcpy(&saved[1][0], fp + zmm_ext_offset, 64);
    if (edit_frame) {
        const uint64_t value = UINT64_C(0x1020304050607080);
        memcpy(fp + zmm_hi_offset + 24, &value, sizeof(value));
        memcpy(fp + zmm_ext_offset + 56, &value, sizeof(value));
    }
    if (mprotect(guard, page_size, PROT_READ | PROT_WRITE)) _exit(2);
}

int main(int argc, char** argv)
{
    edit_frame = argc == 2 && !strcmp(argv[1], "edit-frame");
    if (argc > 1 && !edit_frame) return 2;
    unsigned size, ecx, edx;
    __cpuid_count(0xd, 2, size, ymm_offset, ecx, edx);
    if (size < 16) return 77;
    __cpuid_count(0xd, 6, size, zmm_hi_offset, ecx, edx);
    if (size < 32) return 77;
    __cpuid_count(0xd, 7, size, zmm_ext_offset, ecx, edx);
    if (size < 64) return 77;

    long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) return 2;
    page_size = page;
    guard = mmap(NULL, page_size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (guard == MAP_FAILED) return 2;
    struct sigaction action = {.sa_sigaction = on_segv, .sa_flags = SA_SIGINFO};
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGSEGV, &action, NULL)) return 2;

    const uint64_t initial[2][8] = {
        {0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88},
        {0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x100, 0x111},
    };
    uint64_t resumed[2][8];
    __asm__ volatile("movq $41, %%rcx\n\t"
                     "vmovdqu64 %[lo], %%zmm0\n\t"
                     "vmovdqu64 %[hi], %%zmm16\n\t"
                     "vpaddq %%zmm0, %%zmm0, %%zmm0\n\t"
                     "vpaddq %%zmm16, %%zmm16, %%zmm16\n\t"
                     "addq $1, %%rcx\n\t"
                     ".globl zmm_fault_site\n"
                     "zmm_fault_site: movq (%[guard]), %%rdx\n\t"
                     "vmovdqu64 %%zmm0, %[out_lo]\n\t"
                     "vmovdqu64 %%zmm16, %[out_hi]"
                     : [out_lo] "=m"(resumed[0]), [out_hi] "=m"(resumed[1])
                     : [lo] "m"(initial[0]), [hi] "m"(initial[1]), [guard] "r"(guard)
                     : "rcx", "rdx", "cc", "zmm0", "zmm16", "memory");
    munmap(guard, page_size);

    int saved_match = 1, resumed_match = 1;
    for (int bank = 0; bank < 2; ++bank) {
        for (int lane = 0; lane < 8; ++lane) {
            uint64_t want = 2 * initial[bank][lane];
            saved_match &= saved[bank][lane] == want;
            if (edit_frame && lane == 7) want = UINT64_C(0x1020304050607080);
            resumed_match &= resumed[bank][lane] == want;
        }
    }
    printf("signal=%d rip=%d addr=%d gpr=%d zmm=%d resume=%d\n",
           observed, rip_matches, address_matches, gpr_matches, saved_match, resumed_match);
    return !(observed == SIGSEGV && rip_matches && address_matches && gpr_matches && saved_match && resumed_match);
}
