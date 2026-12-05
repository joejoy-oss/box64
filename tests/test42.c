#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

__attribute__((noinline))
static uint64_t test_cmp_block(void)
{
    uint64_t k1, k2;
    __asm__ volatile(
        "vpcmpeqd %%zmm1, %%zmm0, %%k1\n\t"
        "vcmplt_oqps %%zmm1, %%zmm0, %%k2\n\t"
        ::: "k1", "k2");
    __asm__ volatile(
        "kmovq %%k1, %0\n\t"
        "kmovq %%k2, %1\n\t"
        : "=r"(k1), "=r"(k2));
    return k1 | (k2 << 16);
}

__attribute__((noinline))
static uint64_t test_cmp(const int32_t* a, const int32_t* b, const float* fa, const float* fb)
{
    __m512i va = _mm512_loadu_si512(a);
    __m512i vb = _mm512_loadu_si512(b);
    __mmask16 m1 = _mm512_cmpeq_epi32_mask(va, vb);
    __mmask16 m2 = _mm512_cmpgt_epi32_mask(va, vb);
    __mmask16 m3 = _mm512_mask_cmp_epu32_mask(0x5555, va, vb, _MM_CMPINT_LE);
    __m512 vfa = _mm512_loadu_ps(fa);
    __m512 vfb = _mm512_loadu_ps(fb);
    __mmask16 m4 = _mm512_cmp_ps_mask(vfa, vfb, _CMP_LT_OQ);
    return ((uint64_t)m1) | ((uint64_t)m2 << 16) | ((uint64_t)m3 << 32) | ((uint64_t)m4 << 48);
}

__attribute__((noinline))
static void test_cvt(const int32_t* iv, const float* fv, const double* dv,
                     float* out_f, int32_t* out_i, double* out_d, float* out_f2, int32_t* out_i2)
{
    __m512i vi = _mm512_loadu_si512(iv);
    __m512 vf = _mm512_cvtepi32_ps(vi);
    _mm512_storeu_ps(out_f, vf);

    __m512 vf_in = _mm512_loadu_ps(fv);
    __m512i vi_out = _mm512_cvtps_epi32(vf_in);
    _mm512_storeu_si512(out_i, vi_out);

    __m256 vf8 = _mm256_loadu_ps(fv);
    __m512d vd_out = _mm512_cvtps_pd(vf8);
    _mm512_storeu_pd(out_d, vd_out);

    __m512d vd_in = _mm512_loadu_pd(dv);
    __m256 vf_narrow = _mm512_cvtpd_ps(vd_in);
    _mm256_storeu_ps(out_f2, vf_narrow);

    __m256i vi_narrow = _mm512_cvttpd_epi32(vd_in);
    _mm256_storeu_si256((__m256i*)out_i2, vi_narrow);
}

__attribute__((noinline))
static void test_perm(const int32_t* idx, const int32_t* tbl, int32_t* out_p, int32_t* out_s)
{
    __m512i vi = _mm512_loadu_si512(idx);
    __m512i vt = _mm512_loadu_si512(tbl);
    __m512i vp = _mm512_permutexvar_epi32(vi, vt);
    _mm512_storeu_si512(out_p, vp);

    __m512i vs = _mm512_shuffle_epi32(vt, _MM_PERM_BADC);
    _mm512_storeu_si512(out_s, vs);
}

__attribute__((noinline))
static void test_comp_exp_block(int32_t* out_c, int32_t* out_e)
{
    __asm__ volatile(
        "vpcompressd %%zmm1, %%zmm2%{%%k1%}\n\t"
        "vpexpandd %%zmm1, %%zmm3%{%%k1%}%{z%}\n\t"
        "vmovdqu32 %%zmm2, (%0)\n\t"
        "vmovdqu32 %%zmm3, (%1)\n\t"
        : : "r"(out_c), "r"(out_e) : "zmm2", "zmm3", "memory");
}

__attribute__((noinline))
static void test_comp_exp_mem(const int32_t* src, int32_t* out_cmem, int32_t* out_mstore)
{
    __m512i vs = _mm512_loadu_si512(src);
    _mm512_mask_compressstoreu_epi32(out_cmem, 0x0F0F, vs);
    _mm512_mask_storeu_epi32(out_mstore, 0xAAAA, vs);
}

__attribute__((noinline))
static void test_gs_block(const int64_t* tbl, int64_t* dst, int64_t* out_g)
{
    __asm__ volatile(
        "vpgatherqq (%%rdi,%%zmm3,8), %%zmm0%{%%k1%}\n\t"
        "vmovdqu64 %%zmm0, (%%rdx)\n\t"
        "vpscatterqq %%zmm0, (%%rsi,%%zmm3,8)%{%%k2%}\n\t"
        : : "D"(tbl), "S"(dst), "d"(out_g) : "zmm0", "k1", "k2", "memory");
}

int main(void)
{
    int32_t a[16], b[16], idx[16];
    float fa[16], fb[16];
    double dv[8];
    for (int i = 0; i < 16; ++i) {
        a[i] = (i - 7) * 13;
        b[i] = (i % 3 == 0) ? a[i] : (i - 5) * 11;
        idx[i] = (i * 5 + 3) & 15;
        fa[i] = (float)(i - 6) * 1.25f;
        fb[i] = (float)(i - 8) * 1.5f;
    }
    for (int i = 0; i < 8; ++i) dv[i] = (double)(i - 3) * 2.75;

    uint64_t cm = test_cmp(a, b, fa, fb);
    __asm__ volatile("vmovdqu32 %0, %%zmm0\n\tvmovdqu32 %1, %%zmm1\n\t" :: "m"(a), "m"(b) : "zmm0", "zmm1");
    uint64_t cmb = test_cmp_block();
    printf("cmp=%016llx cmpb=%08llx\n", (unsigned long long)cm, (unsigned long long)cmb);

    float out_f[16], out_f2[8];
    int32_t out_i[16], out_i2[8];
    double out_d[8];
    test_cvt(a, fa, dv, out_f, out_i, out_d, out_f2, out_i2);
    printf("cvt_f=%08x %08x cvt_i=%d %d cvt_d=%.3f cvt_f2=%.3f cvt_i2=%d %d\n",
           ((uint32_t*)out_f)[0], ((uint32_t*)out_f)[15],
           out_i[0], out_i[15], out_d[7], out_f2[7], out_i2[0], out_i2[7]);

    int32_t out_p[16], out_s[16];
    test_perm(idx, a, out_p, out_s);
    printf("perm=%d %d %d %d shuf=%d %d %d %d\n",
           out_p[0], out_p[5], out_p[10], out_p[15],
           out_s[0], out_s[1], out_s[2], out_s[3]);

    int32_t out_c[16], out_e[16], out_cmem[16], out_mstore[16];
    for (int i = 0; i < 16; ++i) { out_cmem[i] = -99; out_mstore[i] = -88; }
    uint32_t m1 = 0xA55A;
    __asm__ volatile("vmovdqu32 %0, %%zmm1\n\tvmovdqu32 %1, %%zmm2\n\tkmovw %2, %%k1\n\t"
                     :: "m"(a), "m"(b), "r"(m1) : "zmm1", "zmm2", "k1");
    test_comp_exp_block(out_c, out_e);
    test_comp_exp_mem(a, out_cmem, out_mstore);
    printf("comp=%d %d %d exp=%d %d %d cmem=%d %d %d mstore=%d %d %d\n",
           out_c[0], out_c[7], out_c[15], out_e[0], out_e[2], out_e[15],
           out_cmem[0], out_cmem[7], out_cmem[8], out_mstore[0], out_mstore[1], out_mstore[15]);

    int64_t table[8] = {10, 20, 30, 40, 50, 60, 70, 80};
    int64_t dst_table[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    int64_t out_g[8] = {0};
    int64_t gidx[8] = {7, 5, 3, 1, 6, 4, 2, 0};
    uint32_t m2 = 0xBD, m3 = 0xDB;
    __asm__ volatile("vmovdqu64 %0, %%zmm3\n\tkmovw %1, %%k1\n\tkmovw %2, %%k2\n\t"
                     :: "m"(gidx), "r"(m2), "r"(m3) : "zmm3", "k1", "k2");
    test_gs_block(table, dst_table, out_g);
    printf("gather=%lld %lld %lld %lld scatter=%lld %lld %lld %lld\n",
           (long long)out_g[0], (long long)out_g[1], (long long)out_g[6], (long long)out_g[7],
           (long long)dst_table[0], (long long)dst_table[2], (long long)dst_table[5], (long long)dst_table[7]);
    return 0;
}
