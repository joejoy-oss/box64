// SPDX-License-Identifier: MIT
#include <stdint.h>
#include <stdio.h>

// Limit BOX64_DYNAREC_TEST to copy_kword..copy_kword_end. The register move
// between the two memory forms remains eligible for a shadow step.
extern void copy_kword(const uint16_t *, uint16_t *);
asm(".text\n"
    "copy_kword:\n\t"
    "kmovw (%rdi), %k1\n\t"
    "kmovw %k1, %k2\n\t"
    "kmovw %k2, (%rsi)\n\t"
    "ret\n"
    "copy_kword_end:");

int main(void)
{
    uint16_t input = 0x5a3c, output = 0;
    copy_kword(&input, &output);
    printf("KMOVW copied %04x\n", (unsigned)output);
    return output != input;
}
