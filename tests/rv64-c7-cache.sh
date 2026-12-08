#!/bin/sh
# SPDX-License-Identifier: MIT
# Exercise the translator's cache predicate without executing reserved guest encodings.
set -eu
tests=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
cat > "$scratch/check.c" <<'C'
#include <stdint.h>
#include <stdio.h>
typedef struct { int is32bits, isf0, is66, is67, seg, rex; } rex_t;
#define PK(i) (((const uint8_t *)addr)[i])
C
sed -n '/^static int rv64_keeps_zmm_cache(/,/^}/p' \
    "$tests/../src/dynarec/rv64/dynarec_rv64_00.c" >> "$scratch/check.c"
cat >> "$scratch/check.c" <<'C'
int main(void)
{
    uint8_t op[2] = {0xc7, 0};
    for (unsigned mod = 0; mod < 4; ++mod)
        for (unsigned ext = 0; ext < 8; ++ext)
            for (unsigned rm = 0; rm < 8; ++rm) {
                op[1] = mod << 6 | ext << 3 | rm;
                int keep = rv64_keeps_zmm_cache((uintptr_t)op, (rex_t){0});
                if (keep != (mod == 3 && ext == 0)) {
                    fprintf(stderr, "C7 ModRM %02x: keep=%d\n", op[1], keep);
                    return 1;
                }
            }
    puts("256 C7 ModRM classifications passed");
    return 0;
}
C
"${CC:-cc}" -std=gnu11 -Wall -Werror "$scratch/check.c" -o "$scratch/check"
"$scratch/check"
