# SPDX-License-Identifier: MIT
# awk -f check-kmov-shadow.awk < RV64 dump of copy_kword from kmov-shadow.c
# GO_TRACE loads step into t2, then copies it into the third C argument (a2).
/TEST STEP ----/ { in_step = 1; step = -1; passed = -1 }
in_step && $1 == "00000393" { step = 0 }
in_step && $1 == "00100393" { step = 1 }
in_step && $1 == "00038613" { passed = step }
/\[BOX64\] ----------/ { in_step = 0 }
/ KMOV$/ {
    ++moves
    expected = (moves == 2)
    print "KMOV", moves, "step=" passed, "expected=" expected
    if (passed != expected) failed = 1
}
END { exit (moves != 3 || failed) }
