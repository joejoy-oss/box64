// SPDX-License-Identifier: MIT
#define _GNU_SOURCE
#include <cpuid.h>
#include <inttypes.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

static uintptr_t expected_ip;
static const void* expected_address;
static unsigned opmask_offset, high_zmm_offset;
static uint32_t _Alignas(64) lhs[16], rhs[16], dst[16], indices[16];
static uint32_t mxcsr = 0x1d80;
static uint32_t* written_lane;
static sigjmp_buf recover;
static struct {
    int sig, code, ip_matches, address_matches;
    long long trap;
    uint32_t mxcsr, lanes[2];
    uint64_t mask;
} observed;

static void fault(int sig, siginfo_t* info, void* context)
{
    const ucontext_t* state = context;
    const unsigned char* fp = (const unsigned char*)state->uc_mcontext.fpregs;
    uintptr_t ip = state->uc_mcontext.gregs[REG_RIP];
    observed.sig = sig;
    observed.code = info->si_code;
    observed.trap = state->uc_mcontext.gregs[REG_TRAPNO];
    observed.mxcsr = state->uc_mcontext.fpregs->mxcsr;
    observed.ip_matches = ip == expected_ip;
    observed.address_matches = info->si_addr == (sig == SIGFPE ? (void*)ip : expected_address);
    memcpy(observed.lanes, fp + high_zmm_offset, sizeof(observed.lanes));
    memcpy(&observed.mask, fp + opmask_offset + sizeof(observed.mask), sizeof(observed.mask));
    siglongjmp(recover, 1);
}

#define RECORD_SITE "leaq 1f(%%rip), %%rax\n\tmovq %%rax, %[site]\n\t"
#define FAULT_SITE "1: "

int main(int argc, char** argv)
{
    if(argc != 2) return 2;
    unsigned size, ecx, edx;
    __cpuid_count(0xd, 5, size, opmask_offset, ecx, edx);
    if(size < 16) return 77;
    __cpuid_count(0xd, 7, size, high_zmm_offset, ecx, edx);
    if(size < 64) return 77;

    struct sigaction action = {.sa_sigaction = fault, .sa_flags = SA_SIGINFO};
    sigemptyset(&action.sa_mask);
    sigaction(SIGFPE, &action, NULL);
    sigaction(SIGSEGV, &action, NULL);
    sigaction(SIGILL, &action, NULL);

    if(sigsetjmp(recover, 1)) {
        printf("signal=%d code=%d trap=%lld mxcsr=%x rip_match=%d address_match=%d "
               "lanes=%08x,%08x mask=%" PRIx64 " stored=%08x\n",
               observed.sig, observed.code, observed.trap, observed.mxcsr, observed.ip_matches,
               observed.address_matches, observed.lanes[0], observed.lanes[1],
               observed.mask, written_lane ? *written_lane : 0);
        return 0;
    }

    for(int i = 0; i < 16; ++i) {
        lhs[i] = 0x3f800000;
        dst[i] = 0x10203040 + i;
    }
    if(!strcmp(argv[1], "fp-register")) {
        __asm__ volatile(RECORD_SITE "kmovw %[mask], %%k1\n\t"
                         "ldmxcsr %[csr]\n\tvmovups %[dst], %%zmm16\n\t"
                         "vmovups %[lhs], %%zmm17\n\tvmovups %[rhs], %%zmm18\n\t"
                         FAULT_SITE "vdivps %%zmm18, %%zmm17, %%zmm16"
                         : [site] "=m"(expected_ip)
                         : [mask] "r"(3u), [csr] "m"(mxcsr), [dst] "m"(dst),
                           [lhs] "m"(lhs), [rhs] "m"(rhs)
                         : "rax", "k1", "zmm16", "zmm17", "zmm18", "memory");
    } else if(!strcmp(argv[1], "fp-memory")) {
        __asm__ volatile(RECORD_SITE "kmovw %[mask], %%k1\n\t"
                         "ldmxcsr %[csr]\n\tvmovups %[dst], %%zmm16\n\t"
                         "vmovups %[lhs], %%zmm17\n\t"
                         FAULT_SITE "vdivps %[rhs], %%zmm17, %%zmm16"
                         : [site] "=m"(expected_ip)
                         : [mask] "r"(3u), [csr] "m"(mxcsr), [dst] "m"(dst),
                           [lhs] "m"(lhs), [rhs] "m"(rhs)
                         : "rax", "k1", "zmm16", "zmm17", "memory");
    } else {
        long page = sysconf(_SC_PAGESIZE);
        if(page <= 0) return 2;
        uint32_t* mapping = mmap(NULL, page * 2, PROT_READ | PROT_WRITE,
                                 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if(mapping == MAP_FAILED || mprotect((char*)mapping + page, page, PROT_NONE)) return 2;
        mapping[0] = 0x55667788;
        indices[1] = page / sizeof(*mapping);
        expected_address = (const char*)mapping + page;
        if(!strcmp(argv[1], "gather")) {
            __asm__ volatile(RECORD_SITE "kmovw %[mask], %%k1\n\tvmovups %[dst], %%zmm16\n\t"
                             "vmovups %[indices], %%zmm17\n\t"
                             FAULT_SITE "vgatherdps (%[base],%%zmm17,4), %%zmm16%{%%k1%}"
                             : [site] "=m"(expected_ip)
                             : [mask] "r"(3u), [dst] "m"(dst), [indices] "m"(indices),
                               [base] "r"(mapping)
                             : "rax", "k1", "zmm16", "zmm17", "memory");
        } else if(!strcmp(argv[1], "scatter")) {
            written_lane = mapping;
            __asm__ volatile(RECORD_SITE "kmovw %[mask], %%k1\n\tvmovups %[dst], %%zmm16\n\t"
                             "vmovups %[indices], %%zmm17\n\t"
                             FAULT_SITE "vscatterdps %%zmm16, (%[base],%%zmm17,4)%{%%k1%}"
                             : [site] "=m"(expected_ip)
                             : [mask] "r"(3u), [dst] "m"(dst), [indices] "m"(indices),
                               [base] "r"(mapping)
                             : "rax", "k1", "zmm16", "zmm17", "memory");
        } else if(!strcmp(argv[1], "cross-page-load")) {
            uint32_t* start = mapping + indices[1] - 1;
            __asm__ volatile(RECORD_SITE "kmovw %[mask], %%k1\n\tvmovups %[dst], %%zmm16\n\t"
                             FAULT_SITE "vmovups (%[base]), %%zmm16"
                             : [site] "=m"(expected_ip)
                             : [mask] "r"(3u), [dst] "m"(dst), [base] "r"(start)
                             : "rax", "k1", "zmm16", "memory");
        } else {
            return 2;
        }
    }
    puts("instruction did not trap");
    return 1;
}
