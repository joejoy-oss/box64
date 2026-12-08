// SPDX-License-Identifier: MIT
#ifndef __MY_CPUID_H__
#define __MY_CPUID_H__
#include <stdint.h>
typedef struct x64emu_s x64emu_t;

int avx512_enabled(void);
void my_cpuid(x64emu_t* emu);
#endif //__MY_CPUID_H__
