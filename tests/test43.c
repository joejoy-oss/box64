#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint64_t read_zmm_hi_hash(const uint64_t z[8])
{
    return z[4] ^ (z[5] * 3) ^ (z[6] * 7) ^ (z[7] * 13);
}

// Class 1: Register aliasing (src == dst, dst == vvvv, src1 == src2) in EVEX RVV paths
__attribute__((noinline))
static void test_class1_aliasing(void)
{
    uint32_t init[16], out[16];
    for (int i = 0; i < 16; ++i) init[i] = 0x12345670u + (uint32_t)i;
    uint32_t m = 0xA55A;

    // 512-bit in-place masked zeroing & merging VMOVDQU32
    __asm__ volatile(
        "vmovdqu32 %1, %%zmm0\n\t"
        "kmovw %2, %%k1\n\t"
        "vmovdqu32 %%zmm0, %%zmm0%{%%k1%}%{z%}\n\t"
        "vmovdqu32 %%zmm0, %0\n\t"
        : "=m"(out) : "m"(init), "r"(m) : "zmm0", "k1", "memory");
    printf("c1_mov512_z=%08x,%08x,%08x,%08x\n", out[0], out[1], out[14], out[15]);

    // 256-bit in-place masked zeroing VMOVDQU32 (must also zero upper 256 bits)
    __asm__ volatile(
        "vmovdqu32 %1, %%zmm0\n\t"
        "kmovw %2, %%k1\n\t"
        "vmovdqu32 %%ymm0, %%ymm0%{%%k1%}%{z%}\n\t"
        "vmovdqu32 %%zmm0, %0\n\t"
        : "=m"(out) : "m"(init), "r"(m) : "zmm0", "k1", "memory");
    printf("c1_mov256_z=%08x,%08x,%08x,%08x\n", out[0], out[1], out[8], out[15]);

    // In-place masked zeroing VPADDD, VBLENDMD, VPCOMPRESSD, VPEXPANDD, VPBROADCASTD
    __asm__ volatile(
        "vmovdqu32 %1, %%zmm0\n\t"
        "kmovw %2, %%k1\n\t"
        "vpaddd %%zmm0, %%zmm0, %%zmm0%{%%k1%}%{z%}\n\t"
        "vmovdqu32 %%zmm0, %0\n\t"
        : "=m"(out) : "m"(init), "r"(m) : "zmm0", "k1", "memory");
    printf("c1_add512_z=%08x,%08x,%08x\n", out[0], out[1], out[15]);

    __asm__ volatile(
        "vmovdqu32 %1, %%zmm0\n\t"
        "kmovw %2, %%k1\n\t"
        "vpcompressd %%zmm0, %%zmm0%{%%k1%}%{z%}\n\t"
        "vmovdqu32 %%zmm0, %0\n\t"
        : "=m"(out) : "m"(init), "r"(m) : "zmm0", "k1", "memory");
    printf("c1_comp512_z=%08x,%08x,%08x\n", out[0], out[7], out[8]);

    __asm__ volatile(
        "vmovdqu32 %1, %%zmm0\n\t"
        "kmovw %2, %%k1\n\t"
        "vpexpandd %%zmm0, %%zmm0%{%%k1%}%{z%}\n\t"
        "vmovdqu32 %%zmm0, %0\n\t"
        : "=m"(out) : "m"(init), "r"(m) : "zmm0", "k1", "memory");
    printf("c1_exp512_z=%08x,%08x,%08x\n", out[0], out[1], out[15]);

    __asm__ volatile(
        "vmovdqu32 %1, %%zmm0\n\t"
        "kmovw %2, %%k1\n\t"
        "vpbroadcastd %%xmm0, %%zmm0%{%%k1%}%{z%}\n\t"
        "vmovdqu32 %%zmm0, %0\n\t"
        : "=m"(out) : "m"(init), "r"(m) : "zmm0", "k1", "memory");
    printf("c1_bcast512_z=%08x,%08x,%08x\n", out[0], out[1], out[15]);
}

// Class 2: Legacy VEX upper ZMM[511:256] zeroing across rm-dest, vvvv-dest, and no-xmm-dest (K*) ops
__attribute__((noinline))
static void test_class2_vex_zmm_hi(void)
{
    uint64_t a[8], b[8], z1[8], z2[8];
    for (int i = 0; i < 8; ++i) {
        a[i] = 0xAAAA000000000000ULL + i;
        b[i] = 0xBBBB000000000000ULL + i;
    }

    // 2a. VCVTPS2PH xmm2, ymm1, 0 (rm-dest: must clear zmm2_hi, preserve zmm1_hi)
    __asm__ volatile(
        "vmovdqu64 %2, %%zmm1\n\t"
        "vmovdqu64 %3, %%zmm2\n\t"
        "vcvtps2ph $0, %%ymm1, %%xmm2\n\t"
        "vmovdqu64 %%zmm1, %0\n\t"
        "vmovdqu64 %%zmm2, %1\n\t"
        : "=m"(z1), "=m"(z2) : "m"(a), "m"(b) : "zmm1", "zmm2", "memory");
    printf("c2_cvtps2ph z1hi=%016llx z2hi=%016llx\n",
           (unsigned long long)read_zmm_hi_hash(z1), (unsigned long long)read_zmm_hi_hash(z2));

    // 2b. VEXTRACTI128 xmm2, ymm1, 1 (rm-dest)
    __asm__ volatile(
        "vmovdqu64 %2, %%zmm1\n\t"
        "vmovdqu64 %3, %%zmm2\n\t"
        "vextracti128 $1, %%ymm1, %%xmm2\n\t"
        "vmovdqu64 %%zmm1, %0\n\t"
        "vmovdqu64 %%zmm2, %1\n\t"
        : "=m"(z1), "=m"(z2) : "m"(a), "m"(b) : "zmm1", "zmm2", "memory");
    printf("c2_exti128 z1hi=%016llx z2hi=%016llx\n",
           (unsigned long long)read_zmm_hi_hash(z1), (unsigned long long)read_zmm_hi_hash(z2));

    // 2c. VPSLLD ymm2, ymm1, 3 (vvvv-dest: clears zmm2_hi, preserves zmm1_hi)
    __asm__ volatile(
        "vmovdqu64 %2, %%zmm1\n\t"
        "vmovdqu64 %3, %%zmm2\n\t"
        "vpslld $3, %%ymm1, %%ymm2\n\t"
        "vmovdqu64 %%zmm1, %0\n\t"
        "vmovdqu64 %%zmm2, %1\n\t"
        : "=m"(z1), "=m"(z2) : "m"(a), "m"(b) : "zmm1", "zmm2", "memory");
    printf("c2_vpslld z1hi=%016llx z2hi=%016llx\n",
           (unsigned long long)read_zmm_hi_hash(z1), (unsigned long long)read_zmm_hi_hash(z2));

    // 2d. KMOVW / KANDW / KSHIFTLW (no-xmm-dest: must preserve BOTH zmm1_hi and zmm2_hi!)
    uint32_t km = 0x1234;
    __asm__ volatile(
        "vmovdqu64 %2, %%zmm1\n\t"
        "vmovdqu64 %3, %%zmm2\n\t"
        "kmovw %4, %%k1\n\t"
        "kmovw %4, %%k2\n\t"
        "kandw %%k1, %%k2, %%k1\n\t"
        "kshiftlw $2, %%k1, %%k2\n\t"
        "vmovdqu64 %%zmm1, %0\n\t"
        "vmovdqu64 %%zmm2, %1\n\t"
        : "=m"(z1), "=m"(z2) : "m"(a), "m"(b), "r"(km) : "zmm1", "zmm2", "k1", "k2", "memory");
    printf("c2_kops z1hi=%016llx z2hi=%016llx\n",
           (unsigned long long)read_zmm_hi_hash(z1), (unsigned long long)read_zmm_hi_hash(z2));

    // 2e. VPEXTRW (0F C5, GPR-dest) & VMASKMOVDQU (0F F7, implicit-mem-dest): must preserve zmm0_hi and zmm1_hi!
    uint8_t mm_buf[16] = {0};
    uint32_t ext_out = 0;
    __asm__ volatile(
        "vmovdqu64 %2, %%zmm0\n\t"
        "vmovdqu64 %3, %%zmm1\n\t"
        "vpextrw $0, %%xmm1, %4\n\t"
        "vmaskmovdqu %%xmm0, %%xmm1\n\t"
        "vmovdqu64 %%zmm0, %0\n\t"
        "vmovdqu64 %%zmm1, %1\n\t"
        : "=m"(z1), "=m"(z2)
        : "m"(a), "m"(b), "r"(ext_out), "D"(mm_buf)
        : "zmm0", "zmm1", "memory");
    printf("c2_pextrw_maskmov z0hi=%016llx z1hi=%016llx\n",
           (unsigned long long)read_zmm_hi_hash(z1), (unsigned long long)read_zmm_hi_hash(z2));

    // 2f. AVX2 VPGATHERDD (66 0F38 90): must clear BOTH zmm_hi[dst] AND zmm_hi[mask]!
    int32_t gtbl[8] = {10, 20, 30, 40, 50, 60, 70, 80};
    int32_t gidx[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    uint64_t gmask[8];
    for (int i = 0; i < 8; ++i) gmask[i] = 0xFFFFFFFFFFFFFFFFULL;
    __asm__ volatile(
        "vmovdqu64 %2, %%zmm1\n\t"
        "vmovdqu64 %3, %%zmm2\n\t"
        "vmovdqu %4, %%ymm3\n\t"
        "vpgatherdd %%ymm2, (%5,%%ymm3,4), %%ymm1\n\t"
        "vmovdqu64 %%zmm1, %0\n\t"
        "vmovdqu64 %%zmm2, %1\n\t"
        : "=m"(z1), "=m"(z2)
        : "m"(a), "m"(gmask), "m"(gidx), "r"(gtbl)
        : "zmm1", "zmm2", "ymm3", "memory");
    printf("c2_avx2_gather dst_hi=%016llx mask_hi=%016llx\n",
           (unsigned long long)read_zmm_hi_hash(z1), (unsigned long long)read_zmm_hi_hash(z2));
}

// Class 3: Partial XSAVE RFBM component gating across all 16 subsets of {YMM, opmask, ZMM_Hi256, Hi16_ZMM}
__attribute__((noinline))
static void test_class3_partial_xsave(void)
{
    uint8_t buf[2688] __attribute__((aligned(64)));
    uint64_t old_z1[8], new_z1[8], old_z16[8], new_z16[8];
    for (int i = 0; i < 8; ++i) {
        old_z1[i]  = 0x1100000000000000ULL + i;
        new_z1[i]  = 0x2200000000000000ULL + i;
        old_z16[i] = 0x3300000000000000ULL + i;
        new_z16[i] = 0x4400000000000000ULL + i;
    }

    int pass = 0;
    for (uint32_t sub = 0; sub < 16; ++sub) {
        uint32_t mask = 0;
        if (sub & 1) mask |= 0x04; // YMM_Hi128
        if (sub & 2) mask |= 0x20; // opmask
        if (sub & 4) mask |= 0x40; // ZMM_Hi256
        if (sub & 8) mask |= 0x80; // Hi16_ZMM

        memset(buf, 0, sizeof(buf));
        uint32_t k_old = 0x1111, k_new = 0x2222;
        __asm__ volatile(
            "vmovdqu64 %1, %%zmm1\n\t"
            "vmovdqu64 %2, %%zmm16\n\t"
            "kmovw %3, %%k1\n\t"
            "mov $0xE7, %%eax\n\txor %%edx, %%edx\n\t"
            "xsave64 %0\n\t"
            "vmovdqu64 %4, %%zmm1\n\t"
            "vmovdqu64 %5, %%zmm16\n\t"
            "kmovw %6, %%k1\n\t"
            "mov %7, %%eax\n\txor %%edx, %%edx\n\t"
            "xsave64 %0\n\t"
            : "+m"(buf)
            : "m"(old_z1), "m"(old_z16), "r"(k_old),
              "m"(new_z1), "m"(new_z16), "r"(k_new), "r"(mask)
            : "eax", "edx", "zmm1", "zmm16", "k1", "memory");

        uint64_t got_ymm1, got_k1, got_z1hi, got_z16;
        memcpy(&got_ymm1, buf + 576 + 1 * 16, 8);
        memcpy(&got_k1,   buf + 1088 + 1 * 8, 8);
        memcpy(&got_z1hi, buf + 1152 + 1 * 32, 8);
        memcpy(&got_z16,  buf + 1664 + 0 * 64, 8);

        int ok_ymm  = (got_ymm1 == ((mask & 0x04) ? new_z1[2]  : old_z1[2]));
        int ok_k1   = ((uint16_t)got_k1 == ((mask & 0x20) ? k_new : k_old));
        int ok_z1hi = (got_z1hi == ((mask & 0x40) ? new_z1[4]  : old_z1[4]));
        int ok_z16  = (got_z16  == ((mask & 0x80) ? new_z16[0] : old_z16[0]));
        if (ok_ymm && ok_k1 && ok_z1hi && ok_z16) pass++;
        else printf("FAIL sub=%u mask=0x%x ymm=%d k1=%d z1hi=%d z16=%d\n", sub, mask, ok_ymm, ok_k1, ok_z1hi, ok_z16);
    }
    printf("c3_partial_xsave=%d/16\n", pass);

    // 3b. XSAVE64/XRSTOR64 with bit 0 (x87 only) must NOT modify MXCSR!
    memset(buf, 0, sizeof(buf));
    uint32_t csr_old = 0x1f80, csr_new = 0x5f80, csr_after_xrstor = 0;
    __asm__ volatile(
        "ldmxcsr %1\n\t"
        "mov $0xE7, %%eax\n\txor %%edx, %%edx\n\t"
        "xsave64 %0\n\t"
        "ldmxcsr %2\n\t"
        "mov $0x01, %%eax\n\txor %%edx, %%edx\n\t"
        "xsave64 %0\n\t"
        : "+m"(buf) : "m"(csr_old), "m"(csr_new) : "eax", "edx", "memory");
    uint32_t buf_mxcsr = 0;
    memcpy(&buf_mxcsr, buf + 24, 4);
    __asm__ volatile(
        "ldmxcsr %2\n\t"
        "mov $0x01, %%eax\n\txor %%edx, %%edx\n\t"
        "xrstor64 %1\n\t"
        "stmxcsr %0\n\t"
        "ldmxcsr %3\n\t"
        : "=m"(csr_after_xrstor) : "m"(buf), "m"(csr_new), "m"(csr_old) : "eax", "edx", "memory");
    printf("c3_x87_only_mxcsr buf=%04x rstor=%04x\n", buf_mxcsr, csr_after_xrstor);

    // 3c. XSAVE64 MXCSR_MASK (offset 28): untouched on mask=1, set to 0x0000ffff on mask=2/4/6
    uint32_t m_res[4] = {0};
    uint32_t masks[4] = {1, 2, 4, 6};
    for (int i = 0; i < 4; ++i) {
        memset(buf, 0, sizeof(buf));
        uint32_t sent = 0x11223344u;
        memcpy(buf + 28, &sent, 4);
        __asm__ volatile("mov %1, %%eax\n\txor %%edx, %%edx\n\txsave64 %0\n\t"
                         : "+m"(buf) : "r"(masks[i]) : "eax", "edx", "memory");
        memcpy(&m_res[i], buf + 28, 4);
    }
    printf("c3_xsave_mxcsr_mask m1=%08x m2=%08x m4=%08x m6=%08x\n",
           m_res[0], m_res[1], m_res[2], m_res[3]);
}

// Class 4: VEX VPCMP[EI]STR[MI] implicit dest zmm_hi + EVEX->SSE2 (0x66) ZMM cache flush
static void test_class4_pcmpstr_and_sse_flush(void)
{
    uint64_t z0_init[8], z1_init[8], z0_out[8], z1_out[8];
    for (int i = 0; i < 8; ++i) {
        z0_init[i] = 0xAA00000000000000ULL | (uint64_t)i;
        z1_init[i] = 0xBB00000000000000ULL | (uint64_t)i;
    }

    // 4a. VPCMPESTRM xmm1, xmm2, 0x01 -> implicit XMM0 dest (zmm0_hi zeroed, zmm1_hi preserved)
    __asm__ volatile(
        "vmovdqu64 %2, %%zmm0\n\t"
        "vmovdqu64 %3, %%zmm1\n\t"
        "vmovdqu64 %3, %%zmm2\n\t"
        "mov $4, %%eax\n\t"
        "mov $4, %%edx\n\t"
        "vpcmpestrm $0x01, %%xmm2, %%xmm1\n\t"
        "vmovdqu64 %%zmm0, %0\n\t"
        "vmovdqu64 %%zmm1, %1\n\t"
        : "=m"(z0_out), "=m"(z1_out)
        : "m"(z0_init), "m"(z1_init)
        : "eax", "edx", "zmm0", "zmm1", "zmm2", "cc", "memory");
    printf("c4_vpcmpestrm z0_hi=%016llx z1_hi=%016llx\n",
           (unsigned long long)z0_out[4], (unsigned long long)z1_out[4]);

    // 4b. VPCMPESTRI xmm1, xmm2, 0x01 -> implicit ECX dest (both zmm0_hi and zmm1_hi preserved)
    __asm__ volatile(
        "vmovdqu64 %2, %%zmm0\n\t"
        "vmovdqu64 %3, %%zmm1\n\t"
        "vmovdqu64 %3, %%zmm2\n\t"
        "mov $4, %%eax\n\t"
        "mov $4, %%edx\n\t"
        "vpcmpestri $0x01, %%xmm2, %%xmm1\n\t"
        "vmovdqu64 %%zmm0, %0\n\t"
        "vmovdqu64 %%zmm1, %1\n\t"
        : "=m"(z0_out), "=m"(z1_out)
        : "m"(z0_init), "m"(z1_init)
        : "eax", "ecx", "edx", "zmm0", "zmm1", "zmm2", "cc", "memory");
    printf("c4_vpcmpestri z0_hi=%016llx z1_hi=%016llx\n",
           (unsigned long long)z0_out[4], (unsigned long long)z1_out[4]);

    // 4c. EVEX RVV (vpexpandd zmm21{k1}{z}, zmm21) followed directly by legacy SSE2 (66 0F FE C4: paddd xmm0, xmm4)
    uint32_t z21_in[16], z21_out[16], x0_in[4] = {1, 2, 3, 4}, x4_in[4] = {10, 20, 30, 40}, x0_out[4];
    for (int i = 0; i < 16; ++i) z21_in[i] = 0x100u + (uint32_t)i;
    __asm__ volatile(
        "mov $0x5555, %%eax\n\t"
        "kmovw %%eax, %%k1\n\t"
        "vmovdqu32 %2, %%zmm21\n\t"
        "movdqu %3, %%xmm0\n\t"
        "movdqu %4, %%xmm4\n\t"
        "vpexpandd %%zmm21, %%zmm21%{%%k1%}%{z%}\n\t"
        ".byte 0x66, 0x0f, 0xfe, 0xc4\n\t" /* paddd xmm0, xmm4 (legacy 0x66 SSE2) */
        "vpaddd %%zmm21, %%zmm21, %%zmm21\n\t" /* reads zmm21 from ZMM cache! */
        "vmovdqu32 %%zmm21, %0\n\t"
        "movdqu %%xmm0, %1\n\t"
        : "=m"(z21_out), "=m"(x0_out)
        : "m"(z21_in), "m"(x0_in), "m"(x4_in)
        : "eax", "k1", "zmm0", "zmm2", "zmm4", "zmm21", "memory");
    printf("c4_evex_sse2_flush z21=%08x,%08x,%08x,%08x x0=%u,%u,%u,%u\n",
           z21_out[0], z21_out[1], z21_out[2], z21_out[3],
           x0_out[0], x0_out[1], x0_out[2], x0_out[3]);
}

// Class 5: v8 regressions (gather ZMM cache invalidation, VCOMISS/SD flags+MXCSR, FS-prefix EVEX)
static void test_class5_v8_fixes(void)
{
    // 5a. Dirty ZMM21 -> 256-bit RVV vpgatherdd -> EVEX read of ZMM21 (non-empty & empty mask)
    uint32_t data[16] __attribute__((aligned(64)));
    int32_t idx[8] __attribute__((aligned(64))) = {0, 2, 4, 6, 1, 3, 5, 7};
    uint32_t init21[16] __attribute__((aligned(64)));
    uint32_t out_full[16] __attribute__((aligned(64))), out_zero[16] __attribute__((aligned(64)));
    for (int i = 0; i < 16; ++i) {
        data[i] = 1000u + (uint32_t)i;
        init21[i] = 0x5500u + (uint32_t)i;
    }
    __asm__ volatile(
        "vmovdqu32 %2, %%zmm21\n\t"
        "vmovdqu32 %3, %%ymm7\n\t"
        "mov $0xFF, %%eax\n\tkmovw %%eax, %%k1\n\t"
        "vpaddd %%zmm21, %%zmm21, %%zmm21\n\t" // dirty zmm21 in RVV cache
        "vpgatherdd (%4,%%ymm7,4), %%ymm21%{%%k1%}\n\t"
        "vpaddd %%zmm21, %%zmm21, %%zmm22\n\t" // must read fresh gathered ymm21 (hi256=0)
        "vmovdqu32 %%zmm22, %0\n\t"
        "vmovdqu32 %2, %%zmm21\n\t"
        "xor %%eax, %%eax\n\tkmovw %%eax, %%k1\n\t"
        "vpaddd %%zmm21, %%zmm21, %%zmm21\n\t" // dirty zmm21 in RVV cache
        "vpgatherdd (%4,%%ymm7,4), %%ymm21%{%%k1%}\n\t" // empty mask still zeroes hi256
        "vpaddd %%zmm21, %%zmm21, %%zmm22\n\t"
        "vmovdqu32 %%zmm22, %1\n\t"
        : "=m"(out_full), "=m"(out_zero)
        : "m"(init21), "m"(idx), "r"(data)
        : "eax", "k1", "zmm7", "zmm21", "zmm22", "memory");
    printf("c5_gather_cache full=%u,%u,%u,%u hi=%u zero=%u,%u hi=%u\n",
           out_full[0], out_full[1], out_full[2], out_full[3], out_full[8],
           out_zero[0], out_zero[1], out_zero[8]);

    // 5b. VCOMISS / VCOMISD (distinct regs, ordered & QNaN): check EFLAGS + MXCSR.IE
    float f1 = 1.0f, f2 = 2.0f, fq = __builtin_nanf("");
    double d1 = 1.0, d2 = 2.0, dq = __builtin_nan("");
    uint32_t csr0 = 0x1f80, csr_ord = 0, csr_nan = 0, csr_dord = 0, csr_dnan = 0;
    uint64_t fl_ord = 0, fl_nan = 0, fl_dord = 0, fl_dnan = 0;
    __asm__ volatile(
        "vldmxcsr %8\n\tvmovss %9, %%xmm0\n\tvmovss %10, %%xmm1\n\tvcomiss %%xmm1, %%xmm0\n\tpushfq\n\tpopq %0\n\tvstmxcsr %4\n\t"
        "vldmxcsr %8\n\tvmovss %11, %%xmm0\n\tvmovss %9, %%xmm1\n\tvcomiss %%xmm1, %%xmm0\n\tpushfq\n\tpopq %1\n\tvstmxcsr %5\n\t"
        "vldmxcsr %8\n\tvmovsd %12, %%xmm0\n\tvmovsd %13, %%xmm1\n\tvcomisd %%xmm1, %%xmm0\n\tpushfq\n\tpopq %2\n\tvstmxcsr %6\n\t"
        "vldmxcsr %8\n\tvmovsd %14, %%xmm0\n\tvmovsd %12, %%xmm1\n\tvcomisd %%xmm1, %%xmm0\n\tpushfq\n\tpopq %3\n\tvstmxcsr %7\n\t"
        "vldmxcsr %8\n\t"
        : "=r"(fl_ord), "=r"(fl_nan), "=r"(fl_dord), "=r"(fl_dnan),
          "=m"(csr_ord), "=m"(csr_nan), "=m"(csr_dord), "=m"(csr_dnan)
        : "m"(csr0), "m"(f1), "m"(f2), "m"(fq), "m"(d1), "m"(d2), "m"(dq)
        : "xmm0", "xmm1", "cc", "memory");
    printf("c5_vcomi s_ord=%llx/%x s_nan=%llx/%x d_ord=%llx/%x d_nan=%llx/%x\n",
           (unsigned long long)(fl_ord & 0x45), csr_ord & 0x3f,
           (unsigned long long)(fl_nan & 0x45), csr_nan & 0x3f,
           (unsigned long long)(fl_dord & 0x45), csr_dord & 0x3f,
           (unsigned long long)(fl_dnan & 0x45), csr_dnan & 0x3f);

    // 5c. FS-prefixed EVEX memory load (%fs:0 == self thread pointer)
    uint64_t fs0_gpr = 0;
    uint64_t fs0_zmm[8] __attribute__((aligned(64))) = {0};
    __asm__ volatile(
        "movq %%fs:0, %0\n\t"
        "vpbroadcastq %%fs:0, %%zmm0\n\t"
        "vmovdqu64 %%zmm0, %1\n\t"
        : "=r"(fs0_gpr), "=m"(fs0_zmm)
        : : "zmm0", "memory");
    printf("c5_fs_evex match=%d\n", (fs0_gpr != 0 && fs0_zmm[0] == fs0_gpr && fs0_zmm[7] == fs0_gpr) ? 1 : 0);
}

int main(void)
{
    test_class1_aliasing();
    test_class2_vex_zmm_hi();
    test_class3_partial_xsave();
    test_class4_pcmpstr_and_sse_flush();
    test_class5_v8_fixes();
    return 0;
}
