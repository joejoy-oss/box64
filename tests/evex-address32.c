// SPDX-License-Identifier: MIT
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <sys/mman.h>
#include <unistd.h>

int main(void)
{
    const uintptr_t address = UINT32_C(0x80000000);
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) return 2;
    uint64_t *page = mmap((void *)address, page_size, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if ((uintptr_t)page != address) return 2;
    *page = UINT64_C(0x123456789abcdef0);
    uint64_t base[2], index[2];
    asm volatile("mov $0x7fffffff, %%eax\n\t"
                 "add $1, %%eax\n\t"
                 "vmovddup (%%rax), %%xmm16\n\t"
                 "xor %%eax, %%eax\n\t"
                 "vmovupd %%xmm16, %0"
                 : "=m"(base) :: "rax", "xmm16", "cc", "memory");
    asm volatile("mov $0x7fffffff, %%r9d\n\t"
                 "add $1, %%r9d\n\t"
                 "vmovddup (,%%r9,1), %%xmm16\n\t"
                 "xor %%r9d, %%r9d\n\t"
                 "vmovupd %%xmm16, %0"
                 : "=m"(index) :: "r9", "xmm16", "cc", "memory");
    if (base[0] != *page || base[1] != *page || index[0] != *page || index[1] != *page) return 1;
    puts("base and index loaded both lanes from 0x80000000");
    return munmap(page, page_size) != 0;
}
