// SPDX-License-Identifier: MIT
#include <setjmp.h>
#include <signal.h>
#include <stdio.h>

static sigjmp_buf resume;

static void handle_sigill(int signal_number)
{
    siglongjmp(resume, signal_number);
}

#define CHECK_ENCODING(name, bytes, expected_signal) do {                   \
    volatile int got_signal = 0;                                     \
    if (sigsetjmp(resume, 1) == 0)                                          \
        __asm__ volatile(".byte " bytes);                                   \
    else                                                                    \
        got_signal = SIGILL;                                                \
    printf("%s: %s\n", name, got_signal == SIGILL ? "SIGILL" : "accepted"); \
    failures += got_signal != (expected_signal);                            \
} while (0)

#define CHECK_SIGILL(name, bytes) CHECK_ENCODING(name, bytes, SIGILL)

int main(void)
{
    struct sigaction action = { .sa_handler = handle_sigill };
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGILL, &action, NULL) != 0)
        return 1;

    volatile int failures = 0;
    CHECK_ENCODING("L1 KANDW (control)", "0xc5, 0xec, 0x41, 0xcb", 0);
    CHECK_ENCODING("66 L0 KSHIFTLW (control)", "0xc4, 0xe3, 0xf9, 0x32, 0xca, 0x01", 0);
    CHECK_ENCODING("L1 KUNPCKWD (control)", "0xc5, 0xec, 0x4b, 0xcb", 0);
    CHECK_SIGILL("F3 KSHIFTLW", "0xc4, 0xe3, 0xfa, 0x32, 0xca, 0x01");
    CHECK_SIGILL("L0 KANDW", "0xc5, 0xe8, 0x41, 0xcb");
    CHECK_SIGILL("L0 KANDNW", "0xc5, 0xe8, 0x42, 0xcb");
    CHECK_SIGILL("L0 KORW", "0xc5, 0xe8, 0x45, 0xcb");
    CHECK_SIGILL("L0 KXNORW", "0xc5, 0xe8, 0x46, 0xcb");
    CHECK_SIGILL("L0 KXORW", "0xc5, 0xe8, 0x47, 0xcb");
    CHECK_SIGILL("L0 KADDW", "0xc5, 0xe8, 0x4a, 0xcb");
    CHECK_SIGILL("L1 KNOTW", "0xc5, 0xfc, 0x44, 0xca");
    CHECK_SIGILL("L0 KUNPCKWD", "0xc5, 0xe8, 0x4b, 0xcb");
    CHECK_SIGILL("66 W1 KUNPCKBW", "0xc4, 0xe1, 0xed, 0x4b, 0xcb");
    CHECK_SIGILL("66 W1 KMOV to GPR", "0xc4, 0xe1, 0xf9, 0x93, 0xc1");
    CHECK_SIGILL("memory KANDW", "0xc5, 0xec, 0x41, 0x0b");
    CHECK_SIGILL("memory KNOTW", "0xc5, 0xf8, 0x44, 0x0a");
    CHECK_SIGILL("memory KTESTW", "0xc5, 0xf8, 0x99, 0x0a");
    CHECK_SIGILL("memory KSHIFTLW", "0xc4, 0xe3, 0xf9, 0x32, 0x0a, 0x01");
    CHECK_SIGILL("reserved vvvv KSHIFTLW", "0xc4, 0xe3, 0xf1, 0x32, 0xca, 0x01");
    CHECK_SIGILL("reserved vvvv KMOVW", "0xc5, 0xf0, 0x90, 0xca");
    CHECK_SIGILL("reserved vvvv KNOTW", "0xc5, 0xf0, 0x44, 0xca");
    CHECK_SIGILL("reserved vvvv KORTESTW", "0xc5, 0xf0, 0x98, 0xca");
    CHECK_SIGILL("reserved vvvv KTESTW", "0xc5, 0xf0, 0x99, 0xca");
    return failures != 0;
}
