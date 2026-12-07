// SPDX-License-Identifier: MIT
// Unified EVEX (AVX-512F/BW/DQ/VL) interpreter helpers and dispatcher.
//
// Internal linkage (header-only) so dual compilation of x64runavx.c
// (interpreter + libdynarec.a) does not produce duplicate symbols.
// Include *after* modrm.h so F8/F8S/F32S/PK are in scope.
#ifndef _X64RUN_AVX_EVEX_H
#define _X64RUN_AVX_EVEX_H


#include <math.h>
#include <fenv.h>
#include "signals.h"
#include "emit_signals.h"
#ifdef TEST_INTERPRETER
static __thread x64test_t* g_evex_active_test = NULL;
typedef struct {
    uintptr_t addr;
    uint8_t   size;
    uint8_t   data[8];
} evex_shadow_write_t;
extern __thread evex_shadow_write_t g_evex_shadow_writes[64];
extern __thread int g_evex_shadow_nwrites;

static inline void evex_shadow_store_elem(uintptr_t ea, const void* src, int size)
{
    if(g_evex_active_test && size <= 8) {
        for(int i = 0; i < g_evex_shadow_nwrites; ++i) {
            if(g_evex_shadow_writes[i].addr == ea && g_evex_shadow_writes[i].size == (uint8_t)size) {
                memcpy(g_evex_shadow_writes[i].data, src, size);
                return;
            }
        }
        if(g_evex_shadow_nwrites < 64) {
            evex_shadow_write_t* sw = &g_evex_shadow_writes[g_evex_shadow_nwrites++];
            sw->addr = ea;
            sw->size = (uint8_t)size;
            memcpy(sw->data, src, size);
        }
    } else {
        memcpy((void*)ea, src, size);
    }
}
#else
static inline void evex_shadow_store_elem(uintptr_t ea, const void* src, int size)
{
    memcpy((void*)ea, src, size);
}
#endif

// Vector length in bytes from EVEX.L'L (0->16, 1->32, 2->64).
// Note: when EVEX.b=1 on register form (embedded rounding/SAE), vector length is 512 bits (64B).
static inline int evex_vlen(vex_t vex)
{
    return (vex.ll >= 2) ? 64 : (16 << vex.ll);
}

static inline int evex_vlen_with_er(vex_t vex, uint8_t nextop)
{
    if(((nextop >> 6) == 3) && vex.evex_b)
        return 64;
    return (vex.ll <= 2) ? (16 << vex.ll) : 0;
}

enum {
    EVEX_FP_INVALID   = 1 << 0,
    EVEX_FP_DENORMAL  = 1 << 1,
    EVEX_FP_DIVZERO   = 1 << 2,
    EVEX_FP_OVERFLOW  = 1 << 3,
    EVEX_FP_UNDERFLOW = 1 << 4,
    EVEX_FP_PRECISION = 1 << 5,
    EVEX_FP_ALL       = 0x3f,
};

typedef struct {
    fenv_t saved;
    uint32_t flags;
} evex_fp_env_t;

static inline int evex_reg_b(vex_t vex, uint8_t modrm)
{
    return (modrm >> 6) == 3 && vex.evex_b;
}

static inline uint64_t evex_active_lanes(x64emu_t* emu, vex_t vex, int n)
{
    uint64_t lanes = n == 64 ? UINT64_MAX : (UINT64_C(1) << n) - 1;
    return vex.evex_aaa ? lanes & emu->kreg[vex.evex_aaa] : lanes;
}

static inline int evex_fp_rounding(x64emu_t* emu, vex_t vex, uint8_t modrm)
{
    return evex_reg_b(vex, modrm) ? vex.ll & 3 : emu->mxcsr.f.MXCSR_RC;
}

static inline void evex_fp_begin(evex_fp_env_t* fp, int rc)
{
    static const int rounding[4] = { FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO };
    fp->flags = 0;
    feholdexcept(&fp->saved);
#if defined(__x86_64__) && !defined(__arm64ec__) && !defined(_M_ARM64EC)
    // DAZ and FTZ are applied explicitly to the guest operands and result.
    uint32_t host_mxcsr;
    __asm__ volatile("stmxcsr %0" : "=m"(host_mxcsr));
    host_mxcsr &= ~UINT32_C(0x8040);
    __asm__ volatile("ldmxcsr %0" : : "m"(host_mxcsr) : "memory");
#elif defined(__aarch64__) && !defined(__arm64ec__) && !defined(_M_ARM64EC)
    uint64_t fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    fpcr &= ~((UINT64_C(3) << 24) | UINT64_C(3));
    __asm__ volatile("msr fpcr, %0" : : "r"(fpcr) : "memory");
#endif
    fesetround(rounding[rc]);
}

static inline uint32_t evex_fp_host_flags(void)
{
    int raised = fetestexcept(FE_ALL_EXCEPT);
    uint32_t flags = 0;
    if(raised & FE_INVALID)   flags |= EVEX_FP_INVALID;
    if(raised & FE_DIVBYZERO) flags |= EVEX_FP_DIVZERO;
    if(raised & FE_OVERFLOW)  flags |= EVEX_FP_OVERFLOW;
    if(raised & FE_UNDERFLOW) flags |= EVEX_FP_UNDERFLOW;
    if(raised & FE_INEXACT)   flags |= EVEX_FP_PRECISION;
    return flags;
}

static inline int evex_fp_finish(x64emu_t* emu, evex_fp_env_t* fp, uint32_t host_flags, uint32_t suppress)
{
    uint32_t flags = ((evex_fp_host_flags() & host_flags) | fp->flags) & ~suppress;
    fesetenv(&fp->saved);
    uint32_t masks = emu->mxcsr.x32 >> 7;
    // An unmasked input exception prevents the arithmetic results from rounding.
    const uint32_t input_exceptions = EVEX_FP_INVALID | EVEX_FP_DENORMAL | EVEX_FP_DIVZERO;
    if(flags & ~masks & input_exceptions)
        flags &= input_exceptions;
    emu->mxcsr.x32 |= flags;
    uint32_t unmasked = flags & ~(emu->mxcsr.x32 >> 7);
    if(!unmasked)
        return 0;

#ifndef TEST_INTERPRETER
    // Linux uses the same code for denormal-operand and underflow exceptions.
    int code = (unmasked & EVEX_FP_INVALID) ? 7 :    // FPE_FLTINV
               (unmasked & EVEX_FP_DIVZERO) ? 3 :    // FPE_FLTDIV
               (unmasked & EVEX_FP_OVERFLOW) ? 4 :   // FPE_FLTOVF
               (unmasked & (EVEX_FP_DENORMAL | EVEX_FP_UNDERFLOW)) ? 5 : 6;
    EmitDiv0(emu, (void*)R_RIP, code);
#endif
    return 1;
}

// Inspect the raw bits before widening or computing: widening an sNaN can
// quiet it, and host floating-point controls differ between Box64 backends.
static inline uint64_t evex_fp_operand(x64emu_t* emu, evex_fp_env_t* fp,
                                      const void* src, int esz, int signal_denormal)
{
    uint64_t bits = 0;
    memcpy(&bits, src, esz);
    uint64_t sign = esz == 4 ? UINT64_C(0x80000000) : UINT64_C(0x8000000000000000);
    uint64_t magnitude = bits & (sign - 1);
    uint64_t normal = esz == 4 ? UINT64_C(0x00800000) : UINT64_C(0x0010000000000000);
    if(magnitude && magnitude < normal) {
        if(emu->mxcsr.f.MXCSR_DAZ)
            return bits & sign;
        if(signal_denormal)
            fp->flags |= EVEX_FP_DENORMAL;
    }
    return bits;
}

static inline int evex_fp_nan(uint64_t bits, int esz)
{
    uint64_t abs = esz == 4 ? bits & UINT64_C(0x7fffffff) : bits & UINT64_C(0x7fffffffffffffff);
    return abs > (esz == 4 ? UINT64_C(0x7f800000) : UINT64_C(0x7ff0000000000000));
}

static inline uint64_t evex_fp_quiet_bit(int esz)
{
    return esz == 4 ? UINT64_C(0x00400000) : UINT64_C(0x0008000000000000);
}

static inline int evex_fp_snan(uint64_t bits, int esz)
{
    return !(bits & evex_fp_quiet_bit(esz)) && evex_fp_nan(bits, esz);
}

static inline uint64_t evex_fp_indefinite(int esz)
{
    return esz == 4 ? UINT64_C(0xffc00000) : UINT64_C(0xfff8000000000000);
}

static inline double evex_fp_as_double(uint64_t bits, int esz)
{
    if(esz == 4) {
        float value;
        memcpy(&value, &bits, 4);
        return (double)value;
    }
    double value;
    memcpy(&value, &bits, 8);
    return value;
}

static inline void evex_fp_result(x64emu_t* emu, evex_fp_env_t* fp, void* result, int esz)
{
    if(!emu->mxcsr.f.MXCSR_FZ && emu->mxcsr.f.MXCSR_UM)
        return;
    uint64_t bits = 0;
    memcpy(&bits, result, esz);
    uint64_t sign = esz == 4 ? UINT64_C(0x80000000) : UINT64_C(0x8000000000000000);
    uint64_t magnitude = bits & (sign - 1);
    uint64_t normal = esz == 4 ? UINT64_C(0x00800000) : UINT64_C(0x0010000000000000);
    int tiny = (magnitude && magnitude < normal) ||
               (magnitude == normal && (evex_fp_host_flags() & EVEX_FP_UNDERFLOW));
    if(tiny) {
        fp->flags |= EVEX_FP_UNDERFLOW;
        if(emu->mxcsr.f.MXCSR_UM) {
            bits &= sign;
            memcpy(result, &bits, esz);
            fp->flags |= EVEX_FP_PRECISION;
        }
    }
}

static inline int evex_fp_scaled_f32_inexact(double exact_d, int is_overflow)
{
    int was_inexact = fetestexcept(FE_INEXACT) != 0;
    feclearexcept(FE_ALL_EXCEPT);
    double scaled = ldexp(exact_d, is_overflow ? -192 : 192);
    volatile float f = (float)scaled;
    (void)f;
    return was_inexact || (fetestexcept(FE_INEXACT) != 0);
}

static inline int evex_fp_scaled_f64_arith_inexact(double x, double y, uint8_t opcode)
{
    int ex = 0, ey = 0;
    double mx = (x == 0.0) ? 0.0 : frexp(x, &ex);
    double my = (y == 0.0) ? 0.0 : frexp(y, &ey);
    if(opcode == 0x58 || opcode == 0x5C) {
        if(x == 0.0 || y == 0.0)
            return 0;
        int M = ex > ey ? ex : ey;
        if((M - (ex < ey ? ex : ey)) > 1000)
            return 1;
        feclearexcept(FE_ALL_EXCEPT);
        double sx = ldexp(x, -M);
        double sy = ldexp(y, -M);
        volatile double r = (opcode == 0x58) ? (sx + sy) : (sx - sy);
        (void)r;
        return fetestexcept(FE_INEXACT) != 0;
    }
    feclearexcept(FE_ALL_EXCEPT);
    if(opcode == 0x59) {
        volatile double p = mx * my;
        (void)p;
    } else {
        volatile double q = mx / my;
        (void)q;
    }
    return fetestexcept(FE_INEXACT) != 0;
}

static inline int evex_fp_scaled_f64_fma_inexact(double x, double y, double z)
{
    int ex = 0, ey = 0, ez = 0;
    double mx = (x == 0.0) ? 0.0 : frexp(x, &ex);
    double my = (y == 0.0) ? 0.0 : frexp(y, &ey);
    double mz = (z == 0.0) ? 0.0 : frexp(z, &ez);
    int prod_zero = (x == 0.0 || y == 0.0);
    int z_zero = (z == 0.0);
    if(prod_zero && z_zero)
        return 0;
    int ep = ex + ey;
    int M = prod_zero ? ez : (z_zero ? ep : (ep > ez ? ep : ez));
    if(!prod_zero && (ep - M) < -1000)
        return 1;
    if(!z_zero && (ez - M) < -1000)
        return 1;
    feclearexcept(FE_ALL_EXCEPT);
    double sx = mx;
    double sy = prod_zero ? 0.0 : ldexp(my, ep - M);
    double sz = z_zero ? 0.0 : ldexp(mz, ez - M);
    volatile double r = fma(sx, sy, sz);
    (void)r;
    return fetestexcept(FE_INEXACT) != 0;
}

static inline void evex_fp_end_lane(x64emu_t* emu, evex_fp_env_t* fp, uint32_t previous, int sae)
{
    (void)emu;
    (void)sae;
    uint32_t raised = evex_fp_host_flags();
    if(raised & (EVEX_FP_INVALID | EVEX_FP_DIVZERO))
        fp->flags &= ~EVEX_FP_DENORMAL;
    fp->flags |= previous | raised;
    feclearexcept(FE_ALL_EXCEPT);
}

static void evex_fp_arithmetic(x64emu_t* emu, evex_fp_env_t* fp, const void* lhs,
                               const void* rhs, void* out, int esz, uint8_t opcode, int sae)
{
    int unary = opcode == 0x51;
    int minmax = opcode == 0x5D || opcode == 0x5F;
    uint64_t a = 0, b = 0, result;
    if(!unary)
        memcpy(&a, lhs, esz);
    memcpy(&b, rhs, esz);
    if(evex_fp_nan(a, esz) || evex_fp_nan(b, esz)) {
        if(minmax || evex_fp_snan(a, esz) || evex_fp_snan(b, esz))
            fp->flags |= EVEX_FP_INVALID;
        result = minmax ? evex_fp_operand(emu, fp, rhs, esz, 0)
                        : ((evex_fp_nan(a, esz) ? a : b) | evex_fp_quiet_bit(esz));
        memcpy(out, &result, esz);
        return;
    }

    uint32_t previous = fp->flags;
    fp->flags = 0;
    a = evex_fp_operand(emu, fp, &a, esz, 1);
    b = evex_fp_operand(emu, fp, &b, esz, 1);
    if(esz == 4) {
        float x, y;
        memcpy(&x, &a, 4);
        memcpy(&y, &b, 4);
        volatile float z;
        switch(opcode) {
            case 0x51: z = sqrtf(y); break;
            case 0x58: z = x + y; break;
            case 0x59: z = x * y; break;
            case 0x5C: z = x - y; break;
            case 0x5D: z = x < y ? x : y; break;
            case 0x5E: z = x / y; break;
            default:   z = x > y ? x : y; break;
        }
        float value = z;
        memcpy(out, &value, 4);
    } else {
        double x, y;
        memcpy(&x, &a, 8);
        memcpy(&y, &b, 8);
        volatile double z;
        switch(opcode) {
            case 0x51: z = sqrt(y); break;
            case 0x58: z = x + y; break;
            case 0x59: z = x * y; break;
            case 0x5C: z = x - y; break;
            case 0x5D: z = x < y ? x : y; break;
            case 0x5E: z = x / y; break;
            default:   z = x > y ? x : y; break;
        }
        double value = z;
        memcpy(out, &value, 8);
    }
    if(evex_fp_host_flags() & EVEX_FP_INVALID) {
        result = evex_fp_indefinite(esz);
        memcpy(out, &result, esz);
    }
    if(!minmax)
        evex_fp_result(emu, fp, out, esz);
    if(!sae && (opcode == 0x58 || opcode == 0x59 || opcode == 0x5C || opcode == 0x5E)) {
        uint32_t raised = evex_fp_host_flags();
        uint32_t ovf_unf = (fp->flags | raised) & (EVEX_FP_OVERFLOW | EVEX_FP_UNDERFLOW);
        uint32_t unmasked = ovf_unf & ~(emu->mxcsr.x32 >> 7);
        if(unmasked) {
            int inexact;
            if(esz == 4) {
                float x, y;
                memcpy(&x, &a, 4);
                memcpy(&y, &b, 4);
                feclearexcept(FE_ALL_EXCEPT);
                volatile double exact_d = (opcode == 0x58) ? ((double)x + (double)y) :
                                          (opcode == 0x5C) ? ((double)x - (double)y) :
                                          (opcode == 0x59) ? ((double)x * (double)y) :
                                                             ((double)x / (double)y);
                inexact = evex_fp_scaled_f32_inexact(exact_d, !!(unmasked & EVEX_FP_OVERFLOW));
            } else {
                double x, y;
                memcpy(&x, &a, 8);
                memcpy(&y, &b, 8);
                inexact = evex_fp_scaled_f64_arith_inexact(x, y, opcode);
            }
            feclearexcept(FE_ALL_EXCEPT);
            if(inexact) raised |= EVEX_FP_PRECISION;
            else        raised &= ~EVEX_FP_PRECISION;
            if(raised & (EVEX_FP_INVALID | EVEX_FP_DIVZERO))
                fp->flags &= ~EVEX_FP_DENORMAL;
            fp->flags |= previous | raised;
            return;
        }
    }
    evex_fp_end_lane(emu, fp, previous, sae);
}

static void evex_fp_fused(x64emu_t* emu, evex_fp_env_t* fp, const void* lhs,
                          const void* rhs, const void* addend, void* out,
                          int esz, int negate_product, int negate_addend, int sae)
{
    uint64_t a = 0, b = 0, c = 0;
    memcpy(&a, lhs, esz);
    memcpy(&b, rhs, esz);
    memcpy(&c, addend, esz);
    if(evex_fp_nan(a, esz) || evex_fp_nan(b, esz) || evex_fp_nan(c, esz)) {
        if(evex_fp_snan(a, esz) || evex_fp_snan(b, esz) || evex_fp_snan(c, esz))
            fp->flags |= EVEX_FP_INVALID;
        uint64_t result = evex_fp_nan(a, esz) ? a : evex_fp_nan(b, esz) ? b : c;
        result |= evex_fp_quiet_bit(esz);
        memcpy(out, &result, esz);
        return;
    }
    uint32_t previous = fp->flags;
    fp->flags = 0;
    a = evex_fp_operand(emu, fp, &a, esz, 1);
    b = evex_fp_operand(emu, fp, &b, esz, 1);
    c = evex_fp_operand(emu, fp, &c, esz, 1);
    uint64_t sign = esz == 4 ? UINT64_C(0x80000000) : UINT64_C(0x8000000000000000);
    if(negate_product) a ^= sign;
    if(negate_addend) c ^= sign;
    if(esz == 4) {
        float x, y, z;
        memcpy(&x, &a, 4);
        memcpy(&y, &b, 4);
        memcpy(&z, &c, 4);
        volatile float result = fmaf(x, y, z);
        float value = result;
        memcpy(out, &value, 4);
    } else {
        double x, y, z;
        memcpy(&x, &a, 8);
        memcpy(&y, &b, 8);
        memcpy(&z, &c, 8);
        volatile double result = fma(x, y, z);
        double value = result;
        memcpy(out, &value, 8);
    }
    if(evex_fp_host_flags() & EVEX_FP_INVALID) {
        uint64_t result = evex_fp_indefinite(esz);
        memcpy(out, &result, esz);
    }
    evex_fp_result(emu, fp, out, esz);
    if(!sae) {
        uint32_t raised = evex_fp_host_flags();
        uint32_t ovf_unf = (fp->flags | raised) & (EVEX_FP_OVERFLOW | EVEX_FP_UNDERFLOW);
        uint32_t unmasked = ovf_unf & ~(emu->mxcsr.x32 >> 7);
        if(unmasked) {
            int inexact;
            if(esz == 4) {
                float x, y, z;
                memcpy(&x, &a, 4);
                memcpy(&y, &b, 4);
                memcpy(&z, &c, 4);
                feclearexcept(FE_ALL_EXCEPT);
                volatile double exact_d = fma((double)x, (double)y, (double)z);
                inexact = evex_fp_scaled_f32_inexact(exact_d, !!(unmasked & EVEX_FP_OVERFLOW));
            } else {
                double x, y, z;
                memcpy(&x, &a, 8);
                memcpy(&y, &b, 8);
                memcpy(&z, &c, 8);
                inexact = evex_fp_scaled_f64_fma_inexact(x, y, z);
            }
            feclearexcept(FE_ALL_EXCEPT);
            if(inexact) raised |= EVEX_FP_PRECISION;
            else        raised &= ~EVEX_FP_PRECISION;
            if(raised & (EVEX_FP_INVALID | EVEX_FP_DIVZERO))
                fp->flags &= ~EVEX_FP_DENORMAL;
            fp->flags |= previous | raised;
            return;
        }
    }
    evex_fp_end_lane(emu, fp, previous, sae);
}

static void evex_fp_prepare_lanes(x64emu_t* emu, evex_fp_env_t* fp, uint64_t* vector,
                                  int esz, uint64_t active)
{
    while(active) {
        int lane = __builtin_ctzll(active);
        active &= active - 1;
        uint8_t* ptr = (uint8_t*)vector + lane * esz;
        uint64_t bits = evex_fp_operand(emu, fp, ptr, esz, 1);
        memcpy(ptr, &bits, esz);
    }
}

static inline uint64_t evex_fp_to_integer(double value, int bits, int is_unsigned, evex_fp_env_t* fp)
{
    double limit = is_unsigned ? (bits == 32 ? 0x1p32 : 0x1p64) : (bits == 32 ? 0x1p31 : 0x1p63);
    double rounded = nearbyint(value);
    if(!isfinite(rounded) || rounded >= limit || rounded < (is_unsigned ? 0.0 : -limit)) {
        fp->flags |= EVEX_FP_INVALID;
        return is_unsigned ? (bits == 32 ? UINT32_MAX : UINT64_MAX) : UINT64_C(1) << (bits - 1);
    }
    if(rounded != value)
        fp->flags |= EVEX_FP_PRECISION;
    return is_unsigned ? (uint64_t)rounded : (uint64_t)(int64_t)rounded;
}

static int evex_fp_compare(x64emu_t* emu, evex_fp_env_t* fp, const void* a, const void* b,
                           int esz, int predicate)
{
    uint64_t left = 0, right = 0;
    memcpy(&left, a, esz);
    memcpy(&right, b, esz);
    if(evex_fp_nan(left, esz) || evex_fp_nan(right, esz)) {
        if(((UINT32_C(0x99996666) >> predicate) & 1) ||
           evex_fp_snan(left, esz) || evex_fp_snan(right, esz))
            fp->flags |= EVEX_FP_INVALID;
        return (UINT32_C(0x87788778) >> predicate) & 1;
    }
    double x = evex_fp_as_double(evex_fp_operand(emu, fp, &left, esz, 1), esz);
    double y = evex_fp_as_double(evex_fp_operand(emu, fp, &right, esz, 1), esz);
    switch(predicate & 15) {
        case 0: case 8:  return x == y;
        case 1: case 9:  return x < y;
        case 2: case 10: return x <= y;
        case 3: case 11: return 0;
        case 4: case 12: return x != y;
        case 5: case 13: return x >= y;
        case 6: case 14: return x > y;
        default:        return 1;
    }
}

// Compute 64-bit effective address with EVEX compressed disp8 * scale.
// Local variable must stay named `addr` for F8/F8S/F32S macros.
static uintptr_t evex_ea_scaled_imm(x64emu_t* emu, uintptr_t* addr_p, rex_t rex, uint8_t nextop, int disp8_scale, int imm_bytes)
{
    uintptr_t addr = *addr_p;
    uint8_t mod = nextop >> 6;
    uint8_t m = nextop & 7;
    uintptr_t base;

    if(m == 4) {
        uint8_t sib = F8;
        uint8_t sibbase = sib & 7;
        if(rex.is67) {
            uint32_t b32;
            if(sibbase == 5 && mod == 0)
                b32 = (uint32_t)F32S;
            else
                b32 = emu->regs[sibbase + (rex.b << 3)].dword[0];
            b32 += emu->sbiidx[((sib >> 3) & 7) + (rex.x << 3)]->dword[0] << (sib >> 6);
            if(mod == 1)      b32 += (uint32_t)((int32_t)F8S * disp8_scale);
            else if(mod == 2) b32 += (uint32_t)F32S;
            base = (uintptr_t)b32 + rex.offset;
        } else {
            if(sibbase == 5 && mod == 0)
                base = (uint64_t)(int64_t)F32S;
            else
                base = emu->regs[sibbase + (rex.b << 3)].q[0];
            base += emu->sbiidx[((sib >> 3) & 7) + (rex.x << 3)]->sq[0] << (sib >> 6);
            if(mod == 1)      base += (uintptr_t)((int64_t)F8S * disp8_scale);
            else if(mod == 2) base += (uintptr_t)(int64_t)F32S;
            base += rex.offset;
        }
    } else if(mod == 0 && m == 5) {
        int32_t disp = F32S;
        if(rex.is67)
            base = (uintptr_t)(uint32_t)((uint32_t)(addr + (uintptr_t)imm_bytes) + (uint32_t)disp) + rex.offset;
        else
            base = (uint64_t)(int64_t)disp + addr + (uintptr_t)imm_bytes + rex.offset;
    } else {
        if(rex.is67) {
            uint32_t b32 = emu->regs[m + (rex.b << 3)].dword[0];
            if(mod == 1)      b32 += (uint32_t)((int32_t)F8S * disp8_scale);
            else if(mod == 2) b32 += (uint32_t)F32S;
            base = (uintptr_t)b32 + rex.offset;
        } else {
            base = emu->regs[m + (rex.b << 3)].q[0];
            if(mod == 1)      base += (uintptr_t)((int64_t)F8S * disp8_scale);
            else if(mod == 2) base += (uintptr_t)(int64_t)F32S;
            base += rex.offset;
        }
    }
    *addr_p = addr;
    return base;
}

static inline uintptr_t evex_ea_scaled(x64emu_t* emu, uintptr_t* addr_p, rex_t rex, uint8_t nextop, int disp8_scale)
{
    return evex_ea_scaled_imm(emu, addr_p, rex, nextop, disp8_scale, 0);
}

// Write `vlen` bytes of `res` into destination ZMM register `dst`, applying
// opmask `{k}` / `{k}{z}` per element of size `esz` bytes, and ALWAYS zeroing
// upper bits [511 : vlen*8] per EVEX architecture semantics.
static inline void evex_write_reg(x64emu_t* emu, int dst, const uint64_t res[8],
                                  int vlen, int esz, int aaa, int zeroing)
{
    uint64_t out[8] = {0};
    int nelem = vlen / esz;

    if(aaa) {
        uint64_t msk = emu->kreg[aaa];
        if(zeroing) {
            for(int e = 0; e < nelem; ++e) {
                if((msk >> e) & 1)
                    memcpy((uint8_t*)out + e * esz, (const uint8_t*)res + e * esz, esz);
            }
        } else {
            uint64_t cur[8];
            getZMM(emu, dst, cur);
            for(int e = 0; e < nelem; ++e) {
                const uint8_t* srcp = ((msk >> e) & 1) ? (const uint8_t*)res : (const uint8_t*)cur;
                memcpy((uint8_t*)out + e * esz, srcp + e * esz, esz);
            }
        }
    } else {
        memcpy(out, res, vlen);
    }
    // Bytes [vlen..63] remain 0 in `out`, enforcing EVEX upper-bit zeroing.
    setZMM(emu, dst, out);
}

// Load source operand (register, broadcast memory, or full-vector memory with
// optional AVX-512 fault suppression for masked-off lanes).
static inline int evex_load_src2_full(x64emu_t* emu, vex_t vex, uintptr_t* addr_p,
                                      uint8_t nextop, int vlen, int esz, int allow_bcast,
                                      int allow_er, int imm_bytes, int fault_suppress, uint64_t out[8])
{
    int mod = nextop >> 6;
    int is_reg = (mod == 3);
    int nelem = vlen / esz;
    uint64_t lane_mask = (nelem >= 64) ? ~0ULL : ((1ULL << nelem) - 1);
    uint64_t active = (fault_suppress && vex.evex_aaa) ? (emu->kreg[vex.evex_aaa] & lane_mask) : lane_mask;

    memset(out, 0, 64);
    if(is_reg) {
        int rm = (nextop & 7) + (vex.rex.b << 3) + (vex.rex.x << 4);
        if(rm > 31) return 0;
        if(vex.evex_b && !allow_er) return 0;
        getZMM(emu, rm, out);
        return 1;
    }
    if(vex.ll == 3) return 0;

    if(vex.evex_b) {
        if(!allow_bcast) return 0;
        uintptr_t ea = evex_ea_scaled_imm(emu, addr_p, vex.rex, nextop, esz, imm_bytes);
        if(!fault_suppress || active) {
            uint64_t val = 0;
            memcpy(&val, (const void*)ea, esz);
            for(int e = 0; e < nelem; ++e)
                memcpy((uint8_t*)out + e * esz, &val, esz);
        }
        return 1;
    }

    uintptr_t ea = evex_ea_scaled_imm(emu, addr_p, vex.rex, nextop, vlen, imm_bytes);
    if(fault_suppress && vex.evex_aaa) {
        for(int e = 0; e < nelem; ++e) {
            if((active >> e) & 1)
                memcpy((uint8_t*)out + e * esz, (const uint8_t*)ea + e * esz, esz);
        }
    } else {
        memcpy(out, (const void*)ea, vlen);
    }
    return 1;
}

static inline int evex_load_src2_er_imm(x64emu_t* emu, vex_t vex, uintptr_t* addr_p,
                                        uint8_t nextop, int vlen, int esz, int allow_bcast,
                                        int allow_er, int imm_bytes, uint64_t out[8])
{
    return evex_load_src2_full(emu, vex, addr_p, nextop, vlen, esz, allow_bcast, allow_er, imm_bytes, 1, out);
}

static inline int evex_load_src2_er(x64emu_t* emu, vex_t vex, uintptr_t* addr_p,
                                    uint8_t nextop, int vlen, int esz, int allow_bcast,
                                    int allow_er, uint64_t out[8])
{
    return evex_load_src2_er_imm(emu, vex, addr_p, nextop, vlen, esz, allow_bcast, allow_er, 0, out);
}

static inline int evex_load_src2_imm(x64emu_t* emu, vex_t vex, uintptr_t* addr_p,
                                     uint8_t nextop, int vlen, int esz, int allow_bcast,
                                     int imm_bytes, uint64_t out[8])
{
    return evex_load_src2_er_imm(emu, vex, addr_p, nextop, vlen, esz, allow_bcast, 0, imm_bytes, out);
}

static inline int evex_load_src2(x64emu_t* emu, vex_t vex, uintptr_t* addr_p,
                                 uint8_t nextop, int vlen, int esz, int allow_bcast,
                                 uint64_t out[8])
{
    return evex_load_src2_er(emu, vex, addr_p, nextop, vlen, esz, allow_bcast, 0, out);
}

static inline int evex_load_src2_nofs_imm(x64emu_t* emu, vex_t vex, uintptr_t* addr_p,
                                          uint8_t nextop, int vlen, int esz, int allow_bcast,
                                          int imm_bytes, uint64_t out[8])
{
    return evex_load_src2_full(emu, vex, addr_p, nextop, vlen, esz, allow_bcast, 0, imm_bytes, 0, out);
}

static inline int evex_load_src2_nofs(x64emu_t* emu, vex_t vex, uintptr_t* addr_p,
                                      uint8_t nextop, int vlen, int esz, int allow_bcast,
                                      uint64_t out[8])
{
    return evex_load_src2_full(emu, vex, addr_p, nextop, vlen, esz, allow_bcast, 0, 0, 0, out);
}

// A fault belongs to the real instruction, not to the speculative test step.
#ifdef TEST_INTERPRETER
static inline int evex_shadow_accessible(uintptr_t ea, size_t bytes, unsigned protection)
{
    if(g_evex_active_test &&
       (!(getProtection_fast(ea) & protection) ||
        !(getProtection_fast(ea + bytes - 1) & protection))) {
        g_evex_active_test->clean = 0;
        g_evex_active_test->memsize = 0;
        g_evex_shadow_nwrites = 0;
        return 0;
    }
    return 1;
}
#else
#define evex_shadow_accessible(ea, bytes, protection) 1
#endif

// Full-vector EVEX move (128/256/512-bit) with fault-suppressed masked load/store
// and optional natural-alignment #GP check (vmovaps/apd/dqa32/dqa64).
static uintptr_t evex_do_mov(x64emu_t* emu, vex_t vex, uintptr_t addr, int store, int esz, int aligned)
{
    uint8_t nextop, mod;
    int reg, rm, is_reg, vlen, nelem;
    uint64_t buf[8] = {0};

    if(vex.evex_b || vex.rex.is32bits || vex.evex_v != 0)
        return 0;
    if(vex.evex_z && !vex.evex_aaa)
        return 0;

    nextop = F8;
    mod = nextop >> 6;
    reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    is_reg = (mod == 3);
    rm = (nextop & 7) + (vex.rex.b << 3) + (is_reg ? (vex.rex.x << 4) : 0);
    if(reg > 31 || (is_reg && rm > 31))
        return 0;
    if(vex.evex_z && !is_reg && store)
        return 0;

    vlen = evex_vlen(vex);
    nelem = vlen / esz;
    uint64_t lane_mask = (nelem >= 64) ? ~0ULL : ((1ULL << nelem) - 1);
    uint64_t active = vex.evex_aaa ? (emu->kreg[vex.evex_aaa] & lane_mask) : lane_mask;

    if(!store) {
        if(is_reg) {
            getZMM(emu, rm, buf);
        } else {
            uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, vlen);
            if(aligned && active && (ea & (uintptr_t)(vlen - 1))) {
                EmitSignal(emu, X64_SIGSEGV, (void*)R_RIP, 0xbad0);
                return addr;
            }
            if(vex.evex_aaa) {
                for(int e = 0; e < nelem; ++e) {
                    if((active >> e) & 1) {
                        if(!evex_shadow_accessible(ea + e * esz, esz, PROT_READ)) return addr;
                        memcpy((uint8_t*)buf + e * esz, (const uint8_t*)ea + e * esz, esz);
                    }
                }
            } else {
                if(!evex_shadow_accessible(ea, vlen, PROT_READ)) return addr;
                memcpy(buf, (const void*)ea, vlen);
            }
        }
        evex_write_reg(emu, reg, buf, vlen, esz, vex.evex_aaa, vex.evex_z);
    } else {
        getZMM(emu, reg, buf);
        if(is_reg) {
            evex_write_reg(emu, rm, buf, vlen, esz, vex.evex_aaa, vex.evex_z);
        } else {
            uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, vlen);
            if(aligned && active && (ea & (uintptr_t)(vlen - 1))) {
                EmitSignal(emu, X64_SIGSEGV, (void*)R_RIP, 0xbad0);
                return addr;
            }
            if(vex.evex_aaa) {
                for(int e = 0; e < nelem; ++e) {
                    if((active >> e) & 1)
                        evex_shadow_store_elem(ea + e * esz, (const uint8_t*)buf + e * esz, esz);
                }
            } else {
#ifdef TEST_INTERPRETER
                if(g_evex_active_test) {
                    g_evex_active_test->memaddr = ea;
                    g_evex_active_test->memsize = vlen;
                    memcpy(g_evex_active_test->mem, buf, vlen);
                } else {
                    memcpy((void*)ea, buf, vlen);
                }
#else
                memcpy((void*)ea, buf, vlen);
#endif
            }
        }
    }
    return addr;
}

// EVEX packed binary FP / integer / bitwise ops (0F map).
static uintptr_t evex_do_binop_0f(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode, int esz, int is_fp)
{
    if(vex.rex.is32bits) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;

    uint8_t nextop = F8;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int vvvv = vex.evex_v;
    if(reg > 31 || vvvv > 31) return 0;

    int vlen = evex_vlen_with_er(vex, nextop);
    if(!vlen) return 0;
    int nelem = vlen / esz;
    uint64_t s1[8], s2[8], res[8] = {0};
    getZMM(emu, vvvv, s1);
    int allow_er = (is_fp && (opcode == 0x58 || opcode == 0x59 || opcode == 0x5C || opcode == 0x5D || opcode == 0x5E || opcode == 0x5F));
    if(!evex_load_src2_er(emu, vex, &addr, nextop, vlen, esz, 1, allow_er, s2))
        return 0;
    if(allow_er) {
        evex_fp_env_t fp;
        int sae = evex_reg_b(vex, nextop);
        evex_fp_begin(&fp, evex_fp_rounding(emu, vex, nextop));
        uint64_t active = evex_active_lanes(emu, vex, nelem);
        while(active) {
            int offset = __builtin_ctzll(active) * esz;
            active &= active - 1;
            evex_fp_arithmetic(emu, &fp, (uint8_t*)s1 + offset, (uint8_t*)s2 + offset,
                               (uint8_t*)res + offset, esz, opcode, sae);
        }
        if(evex_fp_finish(emu, &fp, 0, sae ? EVEX_FP_ALL : 0))
            return R_RIP;
    } else if(is_fp) {
        for(int i = 0; i < vlen / 8; ++i) {
            switch(opcode) {
                case 0x54: res[i] = s1[i] & s2[i]; break;
                case 0x55: res[i] = (~s1[i]) & s2[i]; break;
                case 0x56: res[i] = s1[i] | s2[i]; break;
                case 0x57: res[i] = s1[i] ^ s2[i]; break;
                default: return 0;
            }
        }
    } else if(!is_fp && esz == 4) {
        const uint32_t* a = (const uint32_t*)s1;
        const uint32_t* b = (const uint32_t*)s2;
        uint32_t* d = (uint32_t*)res;
        for(int i = 0; i < nelem; ++i) {
            switch(opcode) {
                case 0xDB: d[i] = a[i] & b[i]; break;
                case 0xDF: d[i] = (~a[i]) & b[i]; break;
                case 0xEB: d[i] = a[i] | b[i]; break;
                case 0xEF: d[i] = a[i] ^ b[i]; break;
                case 0xFA: d[i] = a[i] - b[i]; break;
                case 0xFE: d[i] = a[i] + b[i]; break;
                default: return 0;
            }
        }
    } else if(!is_fp && esz == 8) {
        for(int i = 0; i < nelem; ++i) {
            switch(opcode) {
                case 0xDB: res[i] = s1[i] & s2[i]; break;
                case 0xDF: res[i] = (~s1[i]) & s2[i]; break;
                case 0xEB: res[i] = s1[i] | s2[i]; break;
                case 0xEF: res[i] = s1[i] ^ s2[i]; break;
                case 0xD4: res[i] = s1[i] + s2[i]; break;
                case 0xFB: res[i] = s1[i] - s2[i]; break;
                default: return 0;
            }
        }
    } else {
        return 0;
    }

    evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
    return addr;
}

// EVEX packed FMA (66 0F38:
//   96/A6/B6 fmaddsub, 97/A7/B7 fmsubadd,
//   98/A8/B8 fmadd,    9A/AA/BA fmsub,
//   9C/AC/BC fnmadd,   9E/AE/BE fnmsub).
static uintptr_t evex_do_fma(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode)
{
    if(vex.rex.is32bits) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;

    uint8_t nextop = F8;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int vvvv = vex.evex_v;
    if(reg > 31 || vvvv > 31) return 0;

    int esz = vex.rex.w ? 8 : 4;
    int vlen = evex_vlen_with_er(vex, nextop);
    if(!vlen) return 0;
    uint64_t r1[8], r2[8], r3[8], res[8] = {0};
    getZMM(emu, reg, r1);
    getZMM(emu, vvvv, r2);
    if(!evex_load_src2_er(emu, vex, &addr, nextop, vlen, esz, 1, 1, r3))
        return 0;
    evex_fp_env_t fp;
    int sae = evex_reg_b(vex, nextop);
    evex_fp_begin(&fp, evex_fp_rounding(emu, vex, nextop));
    uint64_t active = evex_active_lanes(emu, vex, vlen / esz);

    // 132: r1*r3 +/- r2, 213: r2*r1 +/- r3, 231: r2*r3 +/- r1.
    int form = opcode >> 4;
    int low = opcode & 15;
    const uint8_t* mul1 = (uint8_t*)(form == 9 ? r1 : r2);
    const uint8_t* mul2 = (uint8_t*)(form == 10 ? r1 : r3);
    const uint8_t* addend = (uint8_t*)(form == 9 ? r2 : form == 10 ? r3 : r1);
    int negate_product = low == 0xC || low == 0xE;
    int subtract = low == 0xA || low == 0xE;
    while(active) {
        int lane = __builtin_ctzll(active);
        active &= active - 1;
        int offset = lane * esz;
        // fmaddsub subtracts even lanes, and fmsubadd subtracts odd lanes.
        int negate_addend = (low == 6 || low == 7) ? (low & 1) == (lane & 1) : subtract;
        evex_fp_fused(emu, &fp, mul1 + offset, mul2 + offset, addend + offset,
                      (uint8_t*)res + offset, esz, negate_product, negate_addend, sae);
    }
    if(evex_fp_finish(emu, &fp, 0, sae ? EVEX_FP_ALL : 0))
        return R_RIP;
    evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
    return addr;
}

// EVEX unpack (vunpcklps/hps/lpd/hpd) and duplicate (vmovsldup/vmovshdup/vmovddup).
static uintptr_t evex_do_unpck_dup(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode, int esz, int is_dup)
{
    if(vex.rex.is32bits) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;
    if(is_dup && (vex.evex_b || vex.evex_v != 0)) return 0;

    uint8_t nextop = F8;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int vvvv = vex.evex_v;
    if(reg > 31 || vvvv > 31) return 0;

    int vlen = evex_vlen(vex);
    uint64_t s1[8] = {0}, s2[8] = {0}, res[8] = {0};

    if(is_dup) {
        if(opcode == 0x12 && esz == 8 && vlen == 16 && (nextop >> 6) != 3) {
            // 128-bit vmovddup loads 8 bytes (disp8*8) unconditionally (no fault suppression).
            uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, 8);
            uint64_t v = 0;
            memcpy(&v, (const void*)ea, 8);
            res[0] = v; res[1] = v;
        } else {
            if(!evex_load_src2_nofs(emu, vex, &addr, nextop, vlen, esz, 0, s2))
                return 0;
            if(esz == 4) {
                const uint32_t* s = (const uint32_t*)s2;
                uint32_t* d = (uint32_t*)res;
                int odd = (opcode == 0x16); // vmovshdup vs vmovsldup
                for(int i = 0; i < vlen / 4; i += 2) {
                    d[i] = d[i + 1] = s[i + odd];
                }
            } else {
                for(int i = 0; i < vlen / 8; i += 2) {
                    res[i] = res[i + 1] = s2[i];
                }
            }
        }
    } else {
        getZMM(emu, vvvv, s1);
        if(!evex_load_src2_nofs(emu, vex, &addr, nextop, vlen, esz, 1, s2))
            return 0;
        int high = (opcode == 0x15);
        int lanes128 = vlen / 16;
        if(esz == 4) {
            const uint32_t *a = (const uint32_t*)s1, *b = (const uint32_t*)s2;
            uint32_t* d = (uint32_t*)res;
            for(int l = 0; l < lanes128; ++l) {
                int base = l * 4;
                int off = high ? 2 : 0;
                d[base + 0] = a[base + off + 0];
                d[base + 1] = b[base + off + 0];
                d[base + 2] = a[base + off + 1];
                d[base + 3] = b[base + off + 1];
            }
        } else {
            for(int l = 0; l < lanes128; ++l) {
                int base = l * 2;
                res[base + 0] = s1[base + high];
                res[base + 1] = s2[base + high];
            }
        }
    }

    evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
    return addr;
}

// EVEX vshufps (0F C6 W0) / vshufpd (66 0F C6 W1).
static uintptr_t evex_do_shufp(x64emu_t* emu, vex_t vex, uintptr_t addr, int esz)
{
    if(vex.rex.is32bits) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;

    uint8_t nextop = F8;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int vvvv = vex.evex_v;
    if(reg > 31 || vvvv > 31) return 0;

    int vlen = evex_vlen(vex);
    uint64_t s1[8], s2[8], res[8] = {0};
    getZMM(emu, vvvv, s1);
    if(!evex_load_src2_nofs_imm(emu, vex, &addr, nextop, vlen, esz, 1, 1, s2))
        return 0;
    uint8_t imm = F8;

    int lanes128 = vlen / 16;
    if(esz == 4) {
        const uint32_t *a = (const uint32_t*)s1, *b = (const uint32_t*)s2;
        uint32_t* d = (uint32_t*)res;
        for(int l = 0; l < lanes128; ++l) {
            int base = l * 4;
            d[base + 0] = a[base + ((imm >> 0) & 3)];
            d[base + 1] = a[base + ((imm >> 2) & 3)];
            d[base + 2] = b[base + ((imm >> 4) & 3)];
            d[base + 3] = b[base + ((imm >> 6) & 3)];
        }
    } else {
        for(int l = 0; l < lanes128; ++l) {
            int base = l * 2;
            res[base + 0] = s1[base + ((imm >> (2 * l)) & 1)];
            res[base + 1] = s2[base + ((imm >> (2 * l + 1)) & 1)];
        }
    }

    evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
    return addr;
}

// EVEX vshuff32x4 / vshuff64x2 (66 0F3A 23) and vshufi32x4 / vshufi64x2 (66 0F3A 43).
static uintptr_t evex_do_shuf128(x64emu_t* emu, vex_t vex, uintptr_t addr)
{
    if(vex.rex.is32bits) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;
    int vlen = evex_vlen(vex);
    if(vlen < 32) return 0;

    uint8_t nextop = F8;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int vvvv = vex.evex_v;
    if(reg > 31 || vvvv > 31) return 0;

    int esz = vex.rex.w ? 8 : 4;
    uint64_t s1[8], s2[8], res[8] = {0};
    getZMM(emu, vvvv, s1);
    if(!evex_load_src2_nofs_imm(emu, vex, &addr, nextop, vlen, esz, 1, 1, s2))
        return 0;
    uint8_t imm = F8;

    if(vlen == 32) {
        memcpy((uint8_t*)res + 0,  (const uint8_t*)s1 + 16 * ((imm >> 0) & 1), 16);
        memcpy((uint8_t*)res + 16, (const uint8_t*)s2 + 16 * ((imm >> 1) & 1), 16);
    } else {
        memcpy((uint8_t*)res + 0,  (const uint8_t*)s1 + 16 * ((imm >> 0) & 3), 16);
        memcpy((uint8_t*)res + 16, (const uint8_t*)s1 + 16 * ((imm >> 2) & 3), 16);
        memcpy((uint8_t*)res + 32, (const uint8_t*)s2 + 16 * ((imm >> 4) & 3), 16);
        memcpy((uint8_t*)res + 48, (const uint8_t*)s2 + 16 * ((imm >> 6) & 3), 16);
    }

    evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
    return addr;
}

// EVEX permutes:
//   66 0F38 0C/0D (vpermilps/pd var), 16 (vpermps/pd var), 77 (vpermi2ps/pd), 7F (vpermt2ps/pd)
//   66 0F3A 01 (vpermpd imm), 04 (vpermilps imm), 05 (vpermilpd imm)
static uintptr_t evex_do_perm(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode, int is_0f3a)
{
    if(vex.rex.is32bits) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;

    uint8_t nextop = F8;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int vvvv = vex.evex_v;
    if(reg > 31 || vvvv > 31) return 0;

    int vlen = evex_vlen(vex);
    int esz;
    if(!is_0f3a && (opcode == 0x8D || opcode == 0x75 || opcode == 0x7D))
        esz = vex.rex.w ? 2 : 1;
    else
        esz = vex.rex.w ? 8 : 4;
    int nelem = vlen / esz;
    uint64_t r1[8] = {0}, r2[8] = {0}, r3[8] = {0}, res[8] = {0};

    if(is_0f3a) {
        if(vex.evex_v != 0) return 0;
        if((opcode == 0x00 || opcode == 0x01) && (!vex.rex.w || vlen < 32)) return 0;
        if(opcode == 0x04 && vex.rex.w) return 0;
        if(opcode == 0x05 && !vex.rex.w) return 0;
        if(!evex_load_src2_nofs_imm(emu, vex, &addr, nextop, vlen, esz, 1, 1, r3))
            return 0;
        uint8_t imm = F8;
        if(opcode == 0x00 || opcode == 0x01) { // vpermq/vpermpd imm8 (per 256-bit lane)
            for(int l = 0; l < vlen / 32; ++l) {
                int base = l * 4;
                for(int k = 0; k < 4; ++k)
                    res[base + k] = r3[base + ((imm >> (2 * k)) & 3)];
            }
        } else if(opcode == 0x04) { // vpermilps imm8 (per 128-bit lane)
            const uint32_t* s = (const uint32_t*)r3;
            uint32_t* d = (uint32_t*)res;
            for(int l = 0; l < vlen / 16; ++l) {
                int base = l * 4;
                for(int k = 0; k < 4; ++k)
                    d[base + k] = s[base + ((imm >> (2 * k)) & 3)];
            }
        } else { // 0x05 vpermilpd imm8 (per 128-bit lane)
            for(int l = 0; l < vlen / 16; ++l) {
                int base = l * 2;
                res[base + 0] = r3[base + ((imm >> (2 * l)) & 1)];
                res[base + 1] = r3[base + ((imm >> (2 * l + 1)) & 1)];
            }
        }
        evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
        return addr;
    }

    // 66 0F38 variable permutes
    if(opcode == 0x0C || opcode == 0x0D) { // vpermilps (W0) / vpermilpd (W1)
        if((opcode == 0x0C && vex.rex.w) || (opcode == 0x0D && !vex.rex.w)) return 0;
        getZMM(emu, vvvv, r2);
        if(!evex_load_src2_nofs(emu, vex, &addr, nextop, vlen, esz, 1, r3)) return 0;
        if(esz == 4) {
            const uint32_t *s = (const uint32_t*)r2, *idx = (const uint32_t*)r3;
            uint32_t* d = (uint32_t*)res;
            for(int l = 0; l < vlen / 16; ++l) {
                int base = l * 4;
                for(int k = 0; k < 4; ++k)
                    d[base + k] = s[base + (idx[base + k] & 3)];
            }
        } else {
            for(int l = 0; l < vlen / 16; ++l) {
                int base = l * 2;
                for(int k = 0; k < 2; ++k)
                    res[base + k] = r2[base + ((r3[base + k] >> 1) & 1)];
            }
        }
    } else if(opcode == 0x16 || opcode == 0x36 || opcode == 0x8D) {
        if((opcode == 0x16 || opcode == 0x36) && vlen < 32) return 0;
        getZMM(emu, vvvv, r2);
        if(!evex_load_src2_nofs(emu, vex, &addr, nextop, vlen, esz, (esz >= 4), r3)) return 0;
        const uint8_t* idx_b = (const uint8_t*)r2;
        const uint8_t* tbl_b = (const uint8_t*)r3;
        uint8_t* dst_b = (uint8_t*)res;
        uint32_t m = (uint32_t)(nelem - 1);
        for(int i = 0; i < nelem; ++i) {
            uint64_t ix = 0;
            memcpy(&ix, idx_b + i * esz, esz);
            memcpy(dst_b + i * esz, tbl_b + (ix & m) * esz, esz);
        }
    } else if(opcode == 0x75 || opcode == 0x76 || opcode == 0x77
           || opcode == 0x7D || opcode == 0x7E || opcode == 0x7F) {
        int is_i2 = (opcode == 0x75 || opcode == 0x76 || opcode == 0x77);
        getZMM(emu, reg, r1);
        getZMM(emu, vvvv, r2);
        if(!evex_load_src2_nofs(emu, vex, &addr, nextop, vlen, esz, (esz >= 4), r3)) return 0;
        const uint8_t* idx_b = (const uint8_t*)(is_i2 ? r1 : r2);
        const uint8_t* t1_b  = (const uint8_t*)(is_i2 ? r2 : r1);
        const uint8_t* t2_b  = (const uint8_t*)r3;
        uint8_t* dst_b = (uint8_t*)res;
        uint32_t m = (uint32_t)(nelem - 1);
        for(int i = 0; i < nelem; ++i) {
            uint64_t ix = 0;
            memcpy(&ix, idx_b + i * esz, esz);
            const uint8_t* src_tbl = (ix & (uint64_t)nelem) ? t2_b : t1_b;
            memcpy(dst_b + i * esz, src_tbl + (ix & m) * esz, esz);
        }
    } else {
        return 0;
    }

    evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
    return addr;
}

// EVEX subvector insert/extract (66 0F3A: 18/19/1A/1B/38/39/3A/3B).
static uintptr_t evex_do_ins_ext(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode)
{
    if(vex.evex_b || vex.rex.is32bits) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;

    int is_ext  = (opcode & 1) != 0;    // 19/1B/39/3B = extract; 18/1A/38/3A = insert
    int is_256  = (opcode & 2) != 0;    // 1A/1B/3A/3B = 256-bit chunk; 18/19/38/39 = 128-bit chunk
    int sub_bytes = is_256 ? 32 : 16;
    int vlen = evex_vlen(vex);
    if(vlen <= sub_bytes) return 0;
    if(is_ext && vex.evex_v != 0) return 0;

    uint8_t nextop = F8;
    int mod = nextop >> 6;
    int is_reg = (mod == 3);
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int rm  = (nextop & 7) + (vex.rex.b << 3) + (is_reg ? (vex.rex.x << 4) : 0);
    int vvvv = vex.evex_v;
    if(reg > 31 || (is_reg && rm > 31) || vvvv > 31) return 0;
    if(is_ext && !is_reg && vex.evex_z) return 0;

    int esz = vex.rex.w ? 8 : 4;
    uintptr_t ea = 0;
    if(!is_reg)
        ea = evex_ea_scaled_imm(emu, &addr, vex.rex, nextop, sub_bytes, 1);
    uint8_t imm = F8;
    int nlanes = vlen / sub_bytes;
    int lane = imm & (nlanes - 1);

    if(is_ext) {
        uint64_t src[8], chunk[8] = {0};
        getZMM(emu, reg, src);
        memcpy(chunk, (const uint8_t*)src + lane * sub_bytes, sub_bytes);
        if(is_reg) {
            evex_write_reg(emu, rm, chunk, sub_bytes, esz, vex.evex_aaa, vex.evex_z);
        } else if(vex.evex_aaa) {
            // Non-1-to-1 store (Tuple4/Tuple8): no fault suppression on memory operand.
            uint64_t mem[4] = {0};
            memcpy(mem, (const void*)ea, sub_bytes);
            uint64_t msk = emu->kreg[vex.evex_aaa];
            int nelem = sub_bytes / esz;
            for(int e = 0; e < nelem; ++e) {
                if((msk >> e) & 1)
                    memcpy((uint8_t*)mem + e * esz, (const uint8_t*)chunk + e * esz, esz);
            }
            memcpy((void*)ea, mem, sub_bytes);
        } else {
            memcpy((void*)ea, chunk, sub_bytes);
        }
    } else {
        uint64_t res[8], chunk[4] = {0};
        getZMM(emu, vvvv, res);
        if(is_reg) {
            uint64_t s2[8];
            getZMM(emu, rm, s2);
            memcpy(chunk, s2, sub_bytes);
        } else {
            // Non-1-to-1 load (Tuple4/Tuple8): no fault suppression on memory operand.
            memcpy(chunk, (const void*)ea, sub_bytes);
        }
        memcpy((uint8_t*)res + lane * sub_bytes, chunk, sub_bytes);
        evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
    }
    return addr;
}

// EVEX vpmulld (66 0F38 40 W0) / vpmullq (66 0F38 40 W1).
static uintptr_t evex_do_pmull(x64emu_t* emu, vex_t vex, uintptr_t addr)
{
    if(vex.rex.is32bits) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;

    uint8_t nextop = F8;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int vvvv = vex.evex_v;
    if(reg > 31 || vvvv > 31) return 0;

    int esz = vex.rex.w ? 8 : 4;
    int vlen = evex_vlen(vex);
    int nelem = vlen / esz;
    uint64_t s1[8], s2[8], res[8] = {0};
    getZMM(emu, vvvv, s1);
    if(!evex_load_src2(emu, vex, &addr, nextop, vlen, esz, 1, s2))
        return 0;

    if(esz == 4) {
        const uint32_t *a = (const uint32_t*)s1, *b = (const uint32_t*)s2;
        uint32_t* d = (uint32_t*)res;
        for(int i = 0; i < nelem; ++i) d[i] = a[i] * b[i];
    } else {
        for(int i = 0; i < nelem; ++i) res[i] = s1[i] * s2[i];
    }
    evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
    return addr;
}

// EVEX gather (66 0F38: 90..93) and scatter (66 0F38: A0..A3) with VSIB addressing.
// Mask register k1..k7 is mandatory (aaa!=0), {z} and b=1 are #UD, and k is
// cleared to 0 upon completion per Intel SDM.
static uintptr_t evex_do_gather_scatter(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode)
{
    if(vex.evex_b || vex.evex_z || !vex.evex_aaa || vex.v != 0 || vex.rex.is32bits)
        return 0;

    uint8_t nextop = F8;
    int mod = nextop >> 6;
    if(mod == 3 || (nextop & 7) != 4) // VSIB requires memory operand with SIB
        return 0;

    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    uint8_t sib = F8;
    int scale = 1 << (sib >> 6);
    int vidx_reg = ((sib >> 3) & 7) + (vex.rex.x << 3) + ((vex.evex_v >> 4) << 4);
    int sibbase = sib & 7;
    if(reg > 31 || vidx_reg > 31)
        return 0;

    int is_scatter = (opcode >= 0xA0);
    if(!is_scatter && reg == vidx_reg) // gather destination cannot equal index register
        return 0;

    int idx_sz = (opcode & 1) ? 8 : 4;
    int val_sz = vex.rex.w ? 8 : 4;
    int vlen = evex_vlen(vex);
    int nelem = vlen / ((idx_sz > val_sz) ? idx_sz : val_sz);

    uintptr_t base;
    if(sibbase == 5 && mod == 0)
        base = (uint64_t)(int64_t)F32S;
    else if(vex.rex.is67)
        base = (uint64_t)emu->regs[sibbase + (vex.rex.b << 3)].dword[0];
    else
        base = emu->regs[sibbase + (vex.rex.b << 3)].q[0];

    if(mod == 1)      base += (uintptr_t)((int64_t)F8S * val_sz);
    else if(mod == 2) base += (uintptr_t)(int64_t)F32S;

    uint64_t vidx[8];
    getZMM(emu, vidx_reg, vidx);
    uint64_t remaining = evex_active_lanes(emu, vex, nelem);
    emu->kreg[vex.evex_aaa] = remaining;

    uint64_t data[8];
    getZMM(emu, reg, data);
    if(!is_scatter) {
        int written_bytes = nelem * val_sz;
        memset((uint8_t*)data + written_bytes, 0, 64 - written_bytes);
        setZMM(emu, reg, data);
    }

    while(remaining) {
        int lane = __builtin_ctzll(remaining);
        uint64_t offset;
        if(idx_sz == 4) {
            int32_t ix;
            memcpy(&ix, (uint8_t*)vidx + lane * 4, 4);
            offset = (uint64_t)(int64_t)ix;
        } else {
            offset = vidx[lane];
        }
        uintptr_t ea = vex.rex.is67
            ? ((uintptr_t)(uint32_t)(base + offset * scale) + vex.rex.offset)
            : (base + offset * scale + vex.rex.offset);
        uint8_t* element = (uint8_t*)data + lane * val_sz;
        if(!evex_shadow_accessible(ea, val_sz, is_scatter ? PROT_WRITE : PROT_READ)) return addr;
        if(is_scatter) {
            evex_shadow_store_elem(ea, element, val_sz);
        } else {
            memcpy(element, (const void*)ea, val_sz);
            setZMM(emu, reg, data);
        }
        // A page fault on a later lane must expose this progress in its frame.
        remaining &= remaining - 1;
        emu->kreg[vex.evex_aaa] = remaining;
        __asm__ volatile("" ::: "memory");
    }
    return addr;
}

// Helper for 3-bit signed/unsigned integer comparison predicate (imm8 & 7).
static inline int evex_icmp_pred(int pred, int64_t a, int64_t b, uint64_t ua, uint64_t ub, int is_unsigned)
{
    switch(pred & 7) {
        case 0: return is_unsigned ? (ua == ub) : (a == b);
        case 1: return is_unsigned ? (ua <  ub) : (a <  b);
        case 2: return is_unsigned ? (ua <= ub) : (a <= b);
        case 3: return 0;
        case 4: return is_unsigned ? (ua != ub) : (a != b);
        case 5: return is_unsigned ? (ua >= ub) : (a >= b);
        case 6: return is_unsigned ? (ua >  ub) : (a >  b);
        case 7: return 1;
        default: return 0;
    }
}

// EVEX integer compare / test to k mask register:
//   vpcmp{b,w,d,q} / vpcmpu{b,w,d,q} (66 0F3A 1E/1F/3E/3F),
//   vpcmpeq{b,w,d,q} (66 0F 74/75/76, 66 0F38 29),
//   vpcmpgt{b,w,d,q} (66 0F 64/65/66, 66 0F38 37),
//   vptestm{b,w,d,q} (66 0F38 26/27), vptestnm{b,w,d,q} (F3 0F38 26/27).
static uintptr_t evex_do_cmp_to_k(x64emu_t* emu, vex_t vex, uintptr_t addr,
                                  int esz, int kind, int has_imm, int is_unsigned)
{
    // kind: 0=icmp(imm), 1=eq, 2=gt, 3=testm(a&b!=0), 4=testnm(a&b==0), 5=fcmp(imm)
    if(vex.evex_z || vex.rex.is32bits) return 0;

    uint8_t nextop = F8;
    int kd = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int vvvv = vex.evex_v;
    if(kd > 7 || vvvv > 31) return 0;

    int vlen = kind == 5 ? evex_vlen_with_er(vex, nextop) : evex_vlen(vex);
    if(!vlen) return 0;
    int nelem = vlen / esz;
    int allow_bcast = (esz >= 4);
    uint64_t s1[8], s2[8];
    getZMM(emu, vvvv, s1);
    if(!evex_load_src2_er_imm(emu, vex, &addr, nextop, vlen, esz, allow_bcast, kind == 5, has_imm, s2))
        return 0;
    uint8_t imm = has_imm ? F8 : 0;

    uint64_t km = vex.evex_aaa ? emu->kreg[vex.evex_aaa] : ~0ULL;
    uint64_t kres = 0;
    evex_fp_env_t fp;
    if(kind == 5) evex_fp_begin(&fp, emu->mxcsr.f.MXCSR_RC);

    for(int i = 0; i < nelem; ++i) {
        if(!((km >> i) & 1))
            continue;
        int bit = 0;
        if(kind == 5) { // FP compare (vcmpps/pd, 5-bit imm8 predicate)
            bit = evex_fp_compare(emu, &fp, (uint8_t*)s1 + i*esz,
                                  (uint8_t*)s2 + i*esz, esz, imm & 31);
        } else {
            int64_t sa = 0, sb = 0;
            uint64_t ua = 0, ub = 0;
            if(esz == 1) {
                ua = ((const uint8_t*)s1)[i];  ub = ((const uint8_t*)s2)[i];
                sa = ((const int8_t*)s1)[i];   sb = ((const int8_t*)s2)[i];
            } else if(esz == 2) {
                ua = ((const uint16_t*)s1)[i]; ub = ((const uint16_t*)s2)[i];
                sa = ((const int16_t*)s1)[i];  sb = ((const int16_t*)s2)[i];
            } else if(esz == 4) {
                ua = ((const uint32_t*)s1)[i]; ub = ((const uint32_t*)s2)[i];
                sa = ((const int32_t*)s1)[i];  sb = ((const int32_t*)s2)[i];
            } else {
                ua = s1[i]; ub = s2[i]; sa = (int64_t)s1[i]; sb = (int64_t)s2[i];
            }
            if(kind == 0)      bit = evex_icmp_pred(imm, sa, sb, ua, ub, is_unsigned);
            else if(kind == 1) bit = (ua == ub);
            else if(kind == 2) bit = (sa > sb);
            else if(kind == 3) bit = ((ua & ub) != 0);
            else if(kind == 4) bit = ((ua & ub) == 0);
        }
        if(bit) kres |= (1ULL << i);
    }

    if(kind == 5 && evex_fp_finish(emu, &fp, 0, evex_reg_b(vex, nextop) ? EVEX_FP_ALL : 0))
        return R_RIP;
    emu->kreg[kd] = kres;
    return addr;
}

// EVEX vpbroadcast{b,w,d,q} from xmm/mem (78/79/58/59) or GPR (7A/7B/7C).
static uintptr_t evex_do_pbcast(x64emu_t* emu, vex_t vex, uintptr_t addr, int esz, int from_gpr)
{
    if(vex.evex_b || vex.rex.is32bits || vex.evex_v != 0)
        return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;

    uint8_t nextop = F8;
    int mod = nextop >> 6;
    int is_reg = (mod == 3);
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int rm  = (nextop & 7) + (vex.rex.b << 3) + ((!from_gpr && is_reg) ? (vex.rex.x << 4) : 0);
    if(reg > 31 || (!from_gpr && is_reg && rm > 31)) return 0;
    if(from_gpr && !is_reg) return 0;

    int vlen = evex_vlen(vex);
    int nelem = vlen / esz;
    uint64_t lane_mask = (nelem >= 64) ? ~0ULL : ((1ULL << nelem) - 1);
    uint64_t active = vex.evex_aaa ? (emu->kreg[vex.evex_aaa] & lane_mask) : lane_mask;

    uint64_t val = 0;
    if(from_gpr) {
        val = emu->regs[rm & 15].q[0];
    } else if(is_reg) {
        uint64_t s[8];
        getZMM(emu, rm, s);
        memcpy(&val, s, esz);
    } else {
        uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, esz);
        if(active) memcpy(&val, (const void*)ea, esz);
    }

    uint64_t res[8] = {0};
    for(int e = 0; e < nelem; ++e)
        memcpy((uint8_t*)res + e * esz, &val, esz);
    evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
    return addr;
}

// EVEX vcompress* (8A/8B) and vexpand* (88/89).
static uintptr_t evex_do_compress_expand(x64emu_t* emu, vex_t vex, uintptr_t addr, int is_compress, int esz)
{
    if(vex.evex_b || vex.rex.is32bits || vex.evex_v != 0)
        return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;

    uint8_t nextop = F8;
    int mod = nextop >> 6;
    int is_reg = (mod == 3);
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int rm  = (nextop & 7) + (vex.rex.b << 3) + (is_reg ? (vex.rex.x << 4) : 0);
    if(reg > 31 || (is_reg && rm > 31)) return 0;
    if(is_compress && !is_reg && vex.evex_z) return 0;

    int vlen = evex_vlen(vex);
    int nelem = vlen / esz;
    uint64_t msk = vex.evex_aaa ? emu->kreg[vex.evex_aaa] : ~0ULL;

    if(is_compress) {
        uint64_t src[8], out[8] = {0};
        getZMM(emu, reg, src);
        int k = 0;
        if(is_reg) {
            if(!vex.evex_z) {
                getZMM(emu, rm, out);
                memset((uint8_t*)out + vlen, 0, 64 - vlen);
            }
            for(int i = 0; i < nelem; ++i) {
                if((msk >> i) & 1) {
                    memcpy((uint8_t*)out + k * esz, (const uint8_t*)src + i * esz, esz);
                    ++k;
                }
            }
            setZMM(emu, rm, out);
        } else {
            uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, esz);
            for(int i = 0; i < nelem; ++i) {
                if((msk >> i) & 1) {
                    evex_shadow_store_elem(ea + k * esz, (const uint8_t*)src + i * esz, esz);
                    ++k;
                }
            }
        }
    } else { // expand
        uint64_t src[8] = {0}, out[8] = {0};
        if(!vex.evex_z) {
            getZMM(emu, reg, out);
            memset((uint8_t*)out + vlen, 0, 64 - vlen);
        }
        int k = 0;
        if(is_reg) {
            getZMM(emu, rm, src);
            for(int i = 0; i < nelem; ++i) {
                if((msk >> i) & 1) {
                    memcpy((uint8_t*)out + i * esz, (const uint8_t*)src + k * esz, esz);
                    ++k;
                }
            }
        } else {
            uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, esz);
            for(int i = 0; i < nelem; ++i) {
                if((msk >> i) & 1) {
                    memcpy((uint8_t*)out + i * esz, (const uint8_t*)ea + k * esz, esz);
                    ++k;
                }
            }
        }
        setZMM(emu, reg, out);
    }
    return addr;
}

// EVEX vblendmps/pd (66 0F38 65) and vpblendmd/q (66 0F38 64), vpblendmb/w (66 0F38 66).
static uintptr_t evex_do_blendm(x64emu_t* emu, vex_t vex, uintptr_t addr, int esz)
{
    if(vex.rex.is32bits) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;

    uint8_t nextop = F8;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int vvvv = vex.evex_v;
    if(reg > 31 || vvvv > 31) return 0;

    int vlen = evex_vlen(vex);
    int nelem = vlen / esz;
    uint64_t s1[8], s2[8], out[8] = {0};
    getZMM(emu, vvvv, s1);
    if(!evex_load_src2(emu, vex, &addr, nextop, vlen, esz, (esz >= 4), s2))
        return 0;

    uint64_t msk = vex.evex_aaa ? emu->kreg[vex.evex_aaa] : ~0ULL;
    for(int i = 0; i < nelem; ++i) {
        if((msk >> i) & 1)
            memcpy((uint8_t*)out + i * esz, (const uint8_t*)s2 + i * esz, esz);
        else if(!vex.evex_z)
            memcpy((uint8_t*)out + i * esz, (const uint8_t*)s1 + i * esz, esz);
    }
    setZMM(emu, reg, out);
    return addr;
}

// EVEX vpternlogd (66 0F3A 25 W0) / vpternlogq (66 0F3A 25 W1).
static uintptr_t evex_do_ternlog(x64emu_t* emu, vex_t vex, uintptr_t addr)
{
    if(vex.rex.is32bits) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;

    uint8_t nextop = F8;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int vvvv = vex.evex_v;
    if(reg > 31 || vvvv > 31) return 0;

    int esz = vex.rex.w ? 8 : 4;
    int vlen = evex_vlen(vex);
    uint64_t a[8], b[8], c[8], res[8] = {0};
    getZMM(emu, reg, a);
    getZMM(emu, vvvv, b);
    if(!evex_load_src2_imm(emu, vex, &addr, nextop, vlen, esz, 1, 1, c))
        return 0;
    uint8_t imm = F8;

    for(int q = 0; q < vlen / 8; ++q) {
        uint64_t x = a[q], y = b[q], z = c[q], r = 0;
        if(imm & 0x01) r |= (~x) & (~y) & (~z);
        if(imm & 0x02) r |= (~x) & (~y) & ( z);
        if(imm & 0x04) r |= (~x) & ( y) & (~z);
        if(imm & 0x08) r |= (~x) & ( y) & ( z);
        if(imm & 0x10) r |= ( x) & (~y) & (~z);
        if(imm & 0x20) r |= ( x) & (~y) & ( z);
        if(imm & 0x40) r |= ( x) & ( y) & (~z);
        if(imm & 0x80) r |= ( x) & ( y) & ( z);
        res[q] = r;
    }
    evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
    return addr;
}

// EVEX conversions: vcvtdq2ps, vcvtps2dq, vcvttps2dq, vcvtps2pd, vcvtpd2ps,
// vcvtdq2pd, vcvtpd2dq, vcvttpd2dq.
static uintptr_t evex_do_cvt(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode)
{
    if(vex.rex.is32bits || vex.evex_v != 0) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;

    uint8_t nextop = F8;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    if(reg > 31) return 0;

    // Source and result widths can differ; each writemask bit names one conversion.
    int src_esz, dst_esz;
    int from_int = 0, to_int = 0, truncate = 0;
    if(opcode == 0x5B && !vex.rex.w) {
        src_esz = dst_esz = 4;
        from_int = vex.p == VEX_P_NONE;
        to_int = !from_int;
        truncate = vex.p == VEX_P_F3;
    } else if(opcode == 0x5A && vex.p == VEX_P_NONE && !vex.rex.w) {
        src_esz = 4;
        dst_esz = 8;
    } else if(opcode == 0x5A && vex.p == VEX_P_66 && vex.rex.w) {
        src_esz = 8;
        dst_esz = 4;
    } else if(opcode == 0xE6 && vex.p == VEX_P_F3 && !vex.rex.w) {
        src_esz = 4;
        dst_esz = 8;
        from_int = 1;
    } else if(opcode == 0xE6 && (vex.p == VEX_P_66 || vex.p == VEX_P_F2) && vex.rex.w) {
        src_esz = 8;
        dst_esz = 4;
        to_int = 1;
        truncate = vex.p == VEX_P_66;
    } else {
        return 0;
    }
    int vlen = evex_vlen_with_er(vex, nextop);
    if(!vlen) return 0;
    int lanes = vlen / (src_esz > dst_esz ? src_esz : dst_esz);
    uint64_t src[8] = {0}, res[8] = {0};
    if(!evex_load_src2_er(emu, vex, &addr, nextop, lanes * src_esz, src_esz, 1, 1, src))
        return 0;
    uint64_t active = evex_active_lanes(emu, vex, lanes);
    evex_fp_env_t fp;
    evex_fp_begin(&fp, truncate ? 3 : evex_fp_rounding(emu, vex, nextop));
    for(int lane = 0; lane < lanes; ++lane) {
        if(!((active >> lane) & 1)) continue;
        uint8_t* in = (uint8_t*)src + lane * src_esz;
        uint8_t* out = (uint8_t*)res + lane * dst_esz;
        if(from_int) {
            int32_t value;
            memcpy(&value, in, 4);
            if(dst_esz == 4) {
                float f = (float)value;
                memcpy(out, &f, 4);
            } else {
                double d = (double)value;
                memcpy(out, &d, 8);
            }
        } else {
            uint64_t raw = evex_fp_operand(emu, &fp, in, src_esz, !to_int);
            double value = evex_fp_as_double(raw, src_esz);
            if(to_int) {
                uint64_t result = evex_fp_to_integer(value, 32, 0, &fp);
                memcpy(out, &result, 4);
            } else if(dst_esz == 4) {
                float result = (float)value;
                memcpy(out, &result, 4);
                evex_fp_result(emu, &fp, out, 4);
            } else {
                if(src_esz == 4 && evex_fp_nan(raw, 4)) {
                    uint64_t qnan = ((raw & UINT64_C(0x80000000)) << 32)
                                  | UINT64_C(0x7ff8000000000000)
                                  | ((raw & UINT64_C(0x007fffff)) << 29);
                    memcpy(out, &qnan, 8);
                } else {
                    memcpy(out, &value, 8);
                }
            }
        }
    }
    if(evex_fp_finish(emu, &fp, to_int ? 0 : EVEX_FP_ALL, evex_reg_b(vex, nextop) ? EVEX_FP_ALL : 0))
        return R_RIP;
    evex_write_reg(emu, reg, res, lanes * dst_esz, dst_esz, vex.evex_aaa, vex.evex_z);
    return addr;
}
// EVEX integer add/sub (b/w + saturating), abs, min/max, rotate.
static uintptr_t evex_do_int_bw_misc(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode, int is_0f38)
{
    if(vex.rex.is32bits) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;

    uint8_t nextop = F8;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int vvvv = vex.evex_v;
    if(reg > 31 || vvvv > 31) return 0;

    int vlen = evex_vlen(vex);
    uint64_t s1[8] = {0}, s2[8] = {0}, res[8] = {0};

    // Unary vpabs{b,w,d,q} (66 0F38 1C/1D/1E/1F)
    if(is_0f38 && opcode >= 0x1C && opcode <= 0x1F) {
        if(vex.evex_v != 0) return 0;
        int esz = (opcode == 0x1C) ? 1 : (opcode == 0x1D) ? 2 : (opcode == 0x1E) ? 4 : 8;
        if(!evex_load_src2(emu, vex, &addr, nextop, vlen, esz, (esz >= 4), s2)) return 0;
        int nelem = vlen / esz;
        for(int i = 0; i < nelem; ++i) {
            if(esz == 1) { int8_t v = ((const int8_t*)s2)[i]; ((uint8_t*)res)[i] = (uint8_t)(v < 0 ? -v : v); }
            else if(esz == 2) { int16_t v = ((const int16_t*)s2)[i]; ((uint16_t*)res)[i] = (uint16_t)(v < 0 ? -v : v); }
            else if(esz == 4) { int32_t v = ((const int32_t*)s2)[i]; ((uint32_t*)res)[i] = (uint32_t)(v < 0 ? -(uint32_t)v : (uint32_t)v); }
            else { int64_t v = (int64_t)s2[i]; res[i] = (v < 0) ? (uint64_t)(0ULL - s2[i]) : s2[i]; }
        }
        evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
        return addr;
    }

    // Variable rotates: vprorvd/q (66 0F38 14), vprolvd/q (66 0F38 15)
    if(is_0f38 && (opcode == 0x14 || opcode == 0x15)) {
        int esz = vex.rex.w ? 8 : 4;
        int left = (opcode == 0x15);
        getZMM(emu, vvvv, s1);
        if(!evex_load_src2(emu, vex, &addr, nextop, vlen, esz, 1, s2)) return 0;
        int nelem = vlen / esz;
        if(esz == 4) {
            for(int i = 0; i < nelem; ++i) {
                uint32_t v, c;
                memcpy(&v, (const uint8_t*)s1 + i * 4, 4);
                memcpy(&c, (const uint8_t*)s2 + i * 4, 4);
                c &= 31;
                uint32_t r = c ? (left ? ((v << c) | (v >> (32 - c))) : ((v >> c) | (v << (32 - c)))) : v;
                memcpy((uint8_t*)res + i * 4, &r, 4);
            }
        } else {
            for(int i = 0; i < nelem; ++i) {
                uint64_t v = s1[i], c = s2[i] & 63;
                res[i] = c ? (left ? ((v << c) | (v >> (64 - c))) : ((v >> c) | (v << (64 - c)))) : v;
            }
        }
        evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
        return addr;
    }

    // Integer min/max (66 0F38 38..3F, 66 0F DA/DE/EA/EE)
    int esz = 1;
    if(is_0f38) {
        if(opcode == 0x38 || opcode == 0x3C) esz = 1;
        else if(opcode == 0x39 || opcode == 0x3B || opcode == 0x3D || opcode == 0x3F) esz = vex.rex.w ? 8 : 4;
        else if(opcode == 0x3A || opcode == 0x3E) esz = 2;
        else return 0;
    } else {
        if(opcode == 0xDA || opcode == 0xDE || opcode == 0xDC || opcode == 0xD8 || opcode == 0xE0 || opcode == 0xEC || opcode == 0xE8 || opcode == 0xFC || opcode == 0xF8) esz = 1;
        else esz = 2;
    }

    getZMM(emu, vvvv, s1);
    if(!evex_load_src2(emu, vex, &addr, nextop, vlen, esz, (esz >= 4), s2)) return 0;
    int nelem = vlen / esz;

    for(int i = 0; i < nelem; ++i) {
        if(is_0f38) {
            int is_max = (opcode >= 0x3C);
            int is_u = (opcode == 0x3A || opcode == 0x3B || opcode == 0x3E || opcode == 0x3F);
            if(esz == 1) {
                int8_t a = ((const int8_t*)s1)[i], b = ((const int8_t*)s2)[i];
                ((int8_t*)res)[i] = is_max ? (a > b ? a : b) : (a < b ? a : b);
            } else if(esz == 2) {
                uint16_t a, b; memcpy(&a, (const uint8_t*)s1+i*2, 2); memcpy(&b, (const uint8_t*)s2+i*2, 2);
                uint16_t r = is_max ? (a > b ? a : b) : (a < b ? a : b);
                memcpy((uint8_t*)res+i*2, &r, 2);
            } else if(esz == 4) {
                uint32_t ua, ub; memcpy(&ua, (const uint8_t*)s1+i*4, 4); memcpy(&ub, (const uint8_t*)s2+i*4, 4);
                uint32_t r = is_u ? (is_max ? (ua>ub?ua:ub) : (ua<ub?ua:ub))
                                  : (uint32_t)(is_max ? ((int32_t)ua>(int32_t)ub?(int32_t)ua:(int32_t)ub) : ((int32_t)ua<(int32_t)ub?(int32_t)ua:(int32_t)ub));
                memcpy((uint8_t*)res+i*4, &r, 4);
            } else {
                uint64_t ua = s1[i], ub = s2[i];
                res[i] = is_u ? (is_max ? (ua>ub?ua:ub) : (ua<ub?ua:ub))
                              : (uint64_t)(is_max ? ((int64_t)ua>(int64_t)ub?(int64_t)ua:(int64_t)ub) : ((int64_t)ua<(int64_t)ub?(int64_t)ua:(int64_t)ub));
            }
        } else {
            if(esz == 1) {
                uint8_t ua = ((const uint8_t*)s1)[i], ub = ((const uint8_t*)s2)[i];
                int8_t  sa = ((const int8_t*)s1)[i],  sb = ((const int8_t*)s2)[i];
                int t;
                switch(opcode) {
                    case 0xFC: ((uint8_t*)res)[i] = (uint8_t)(ua + ub); break;
                    case 0xE0: ((uint8_t*)res)[i] = (uint8_t)(((uint32_t)ua + (uint32_t)ub + 1U) >> 1); break;
                case 0xF8: ((uint8_t*)res)[i] = (uint8_t)(ua - ub); break;
                    case 0xDC: t = (int)ua + (int)ub; ((uint8_t*)res)[i] = (uint8_t)(t > 255 ? 255 : t); break;
                    case 0xD8: t = (int)ua - (int)ub; ((uint8_t*)res)[i] = (uint8_t)(t < 0 ? 0 : t); break;
                    case 0xEC: t = (int)sa + (int)sb; ((int8_t*)res)[i]  = (int8_t)(t > 127 ? 127 : t < -128 ? -128 : t); break;
                    case 0xE8: t = (int)sa - (int)sb; ((int8_t*)res)[i]  = (int8_t)(t > 127 ? 127 : t < -128 ? -128 : t); break;
                    case 0xDA: ((uint8_t*)res)[i] = (ua < ub) ? ua : ub; break;
                    case 0xDE: ((uint8_t*)res)[i] = (ua > ub) ? ua : ub; break;
                    default: return 0;
                }
            } else {
                uint16_t ua, ub; memcpy(&ua, (const uint8_t*)s1+i*2, 2); memcpy(&ub, (const uint8_t*)s2+i*2, 2);
                int16_t sa = (int16_t)ua, sb = (int16_t)ub;
                uint16_t r = 0; int t;
                switch(opcode) {
                    case 0xFD: r = (uint16_t)(ua + ub); break;
                    case 0xE3: r = (uint16_t)(((uint32_t)ua + (uint32_t)ub + 1U) >> 1); break;
                case 0xF9: r = (uint16_t)(ua - ub); break;
                    case 0xDD: t = (int)ua + (int)ub; r = (uint16_t)(t > 65535 ? 65535 : t); break;
                    case 0xD9: t = (int)ua - (int)ub; r = (uint16_t)(t < 0 ? 0 : t); break;
                    case 0xED: t = (int)sa + (int)sb; r = (uint16_t)(int16_t)(t > 32767 ? 32767 : t < -32768 ? -32768 : t); break;
                    case 0xE9: t = (int)sa - (int)sb; r = (uint16_t)(int16_t)(t > 32767 ? 32767 : t < -32768 ? -32768 : t); break;
                    case 0xEA: r = (uint16_t)(sa < sb ? sa : sb); break;
                    case 0xEE: r = (uint16_t)(sa > sb ? sa : sb); break;
                    default: return 0;
                }
                memcpy((uint8_t*)res+i*2, &r, 2);
            }
        }
    }
    evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
    return addr;
}

// EVEX immediate rotate (66 0F 72 /0=vpror, /1=vprol) and scalar FP compare (vcmpss/sd, vcomis*/vucomis*).
static uintptr_t evex_do_rot_imm(x64emu_t* emu, vex_t vex, uintptr_t addr)
{
    if(vex.rex.is32bits) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;
    uint8_t nextop = F8;
    int subop = (nextop >> 3) & 7;
    if(subop != 0 && subop != 1) return 0;
    int dst = vex.evex_v;
    if(dst > 31) return 0;
    int esz = vex.rex.w ? 8 : 4;
    int vlen = evex_vlen(vex);
    int nelem = vlen / esz;
    uint64_t src[8] = {0}, res[8] = {0};
    if(!evex_load_src2_imm(emu, vex, &addr, nextop, vlen, esz, 1, 1, src)) return 0;
    uint8_t imm = F8;
    int left = (subop == 1);
    if(esz == 4) {
        uint32_t c = imm & 31;
        for(int i = 0; i < nelem; ++i) {
            uint32_t v; memcpy(&v, (const uint8_t*)src + i * 4, 4);
            uint32_t r = c ? (left ? ((v << c) | (v >> (32 - c))) : ((v >> c) | (v << (32 - c)))) : v;
            memcpy((uint8_t*)res + i * 4, &r, 4);
        }
    } else {
        uint64_t c = imm & 63;
        for(int i = 0; i < nelem; ++i) {
            uint64_t v = src[i];
            res[i] = c ? (left ? ((v << c) | (v >> (64 - c))) : ((v >> c) | (v << (64 - c)))) : v;
        }
    }
    evex_write_reg(emu, dst, res, vlen, esz, vex.evex_aaa, vex.evex_z);
    return addr;
}

// EVEX scalar vcmpss/sd (F3/F2 0F C2) and vcomis*/vucomis* (NP/66 0F 2E/2F).
static uintptr_t evex_do_scalar_cmp(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode, int esz)
{
    if(vex.rex.is32bits) return 0;
    uint8_t nextop = F8;
    int mod = nextop >> 6;
    int is_reg = (mod == 3);
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int rm  = (nextop & 7) + (vex.rex.b << 3) + (is_reg ? (vex.rex.x << 4) : 0);
    if(reg > 31 || (is_reg && rm > 31)) return 0;
    if(!is_reg && vex.evex_b) return 0;

    uint64_t s2_raw = 0;
    if(is_reg) {
        uint64_t tmp[8];
        getZMM(emu, rm, tmp);
        s2_raw = tmp[0];
    } else {
        uintptr_t ea = evex_ea_scaled_imm(emu, &addr, vex.rex, nextop, esz, opcode == 0xC2);
        if(opcode == 0xC2 && vex.evex_aaa && !(emu->kreg[vex.evex_aaa] & 1)) {
            s2_raw = 0;
        } else {
            memcpy(&s2_raw, (const void*)ea, esz);
        }
    }

    if(opcode == 0x2E || opcode == 0x2F) {
        if(vex.evex_aaa || vex.evex_z || vex.evex_v != 0) return 0;
        uint64_t s1_buf[8];
        getZMM(emu, reg, s1_buf);
        evex_fp_env_t fp;
        evex_fp_begin(&fp, emu->mxcsr.f.MXCSR_RC);
        uint64_t a_bits = 0, b_bits = s2_raw;
        memcpy(&a_bits, s1_buf, esz);
        int unordered = evex_fp_nan(a_bits, esz) || evex_fp_nan(b_bits, esz);
        if(unordered && (opcode == 0x2F || evex_fp_snan(a_bits, esz) || evex_fp_snan(b_bits, esz)))
            fp.flags |= EVEX_FP_INVALID;
        double a = unordered ? 0.0 : evex_fp_as_double(evex_fp_operand(emu, &fp, &a_bits, esz, 1), esz);
        double b = unordered ? 0.0 : evex_fp_as_double(evex_fp_operand(emu, &fp, &b_bits, esz, 1), esz);
        if(evex_fp_finish(emu, &fp, 0, evex_reg_b(vex, nextop) ? EVEX_FP_ALL : 0))
            return R_RIP;
        RESET_FLAGS(emu);
        CLEAR_FLAG(F_OF); CLEAR_FLAG(F_SF); CLEAR_FLAG(F_AF);
        if(unordered) {
            SET_FLAG(F_ZF); SET_FLAG(F_PF); SET_FLAG(F_CF);
        } else if(a > b) {
            CLEAR_FLAG(F_ZF); CLEAR_FLAG(F_PF); CLEAR_FLAG(F_CF);
        } else if(a < b) {
            CLEAR_FLAG(F_ZF); CLEAR_FLAG(F_PF); SET_FLAG(F_CF);
        } else {
            SET_FLAG(F_ZF); CLEAR_FLAG(F_PF); CLEAR_FLAG(F_CF);
        }
        return addr;
    }

    // 0xC2: vcmpss / vcmpsd -> k register
    if(vex.evex_z || reg > 7 || vex.evex_v > 31) return 0;
    uint8_t imm = F8;
    uint64_t km = vex.evex_aaa ? (emu->kreg[vex.evex_aaa] & 1) : 1;
    if(!km) { emu->kreg[reg] = 0; return addr; }
    uint64_t s1_buf[8];
    getZMM(emu, vex.evex_v, s1_buf);
    evex_fp_env_t fp;
    evex_fp_begin(&fp, emu->mxcsr.f.MXCSR_RC);
    int bit = evex_fp_compare(emu, &fp, s1_buf, &s2_raw, esz, imm & 31);
    if(evex_fp_finish(emu, &fp, 0, evex_reg_b(vex, nextop) ? EVEX_FP_ALL : 0))
        return R_RIP;
    emu->kreg[reg] = bit ? 1ULL : 0ULL;
    return addr;
}

// EVEX scalar FP <-> GPR conversions:
//   2C/2D = vcvtt/vcvt{ss,sd}2si, 78/79 = vcvtt/vcvt{ss,sd}2usi,
//   2A = vcvtsi2{ss,sd}, 7B = vcvtusi2{ss,sd}.
static uintptr_t evex_do_scalar_cvt(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode, int esz)
{
    if(vex.evex_aaa || vex.evex_z || vex.rex.is32bits) return 0;
    uint8_t nextop = F8;
    int mod = nextop >> 6;
    int is_reg = (mod == 3);
    int is_64 = vex.rex.w;
    if(!is_reg && vex.evex_b) return 0;

    if(opcode == 0x2A || opcode == 0x7B) { // GPR/mem -> xmm (F3=ss, F2=sd)
        int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        int vvvv = vex.evex_v;
        if(reg > 31 || vvvv > 31) return 0;
        uint64_t iv = 0;
        if(is_reg) {
            int rm = (nextop & 7) + (vex.rex.b << 3);
            iv = emu->regs[rm & 15].q[0];
        } else {
            uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, is_64 ? 8 : 4);
            memcpy(&iv, (const void*)ea, is_64 ? 8 : 4);
        }
        evex_fp_env_t fp;
        evex_fp_begin(&fp, evex_fp_rounding(emu, vex, nextop));
        uint64_t out[8] = {0};
        getZMM(emu, vvvv, out);
        memset(out + 2, 0, 48); // scalar EVEX zeroes bits [511:128]
        int is_u = (opcode == 0x7B);
        if(esz == 4) {
            float fv = is_u ? (is_64 ? (float)iv : (float)(uint32_t)iv)
                            : (is_64 ? (float)(int64_t)iv : (float)(int32_t)iv);
            memcpy(out, &fv, 4);
        } else {
            double dv = is_u ? (is_64 ? (double)iv : (double)(uint32_t)iv)
                             : (is_64 ? (double)(int64_t)iv : (double)(int32_t)iv);
            memcpy(out, &dv, 8);
        }
        if(evex_fp_finish(emu, &fp, EVEX_FP_PRECISION, evex_reg_b(vex, nextop) ? EVEX_FP_ALL : 0))
            return R_RIP;
        setZMM(emu, reg, out);
        return addr;
    }

    // xmm/mem -> GPR (2C/2D signed, 78/79 unsigned)
    if(vex.evex_v != 0) return 0;
    int gpr = ((nextop >> 3) & 7) + (vex.rex.r << 3);
    if(vex.rprime) return 0;
    uint64_t operand[8] = {0};
    if(is_reg) {
        int rm = (nextop & 7) + (vex.rex.b << 3) + (vex.rex.x << 4);
        getZMM(emu, rm, operand);
    } else {
        uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, esz);
        memcpy(operand, (const void*)ea, esz);
    }

    int do_trunc = opcode == 0x2C || opcode == 0x78;
    int is_unsigned = opcode == 0x78 || opcode == 0x79;
    evex_fp_env_t fp;
    evex_fp_begin(&fp, do_trunc ? 3 : evex_fp_rounding(emu, vex, nextop));
    uint64_t raw = evex_fp_operand(emu, &fp, operand, esz, 0);
    uint64_t result = evex_fp_to_integer(evex_fp_as_double(raw, esz), is_64 ? 64 : 32, is_unsigned, &fp);
    if(evex_fp_finish(emu, &fp, 0, evex_reg_b(vex, nextop) ? EVEX_FP_ALL : 0))
        return R_RIP;
    emu->regs[gpr].q[0] = is_64 ? result : (uint32_t)result;
    return addr;
}
// EVEX vector shifts: imm (66 0F 71/72/73 /2,/4,/6), cnt-in-xmm (66 0F D1..D3, E1..E2, F1..F3),
// variable per-lane (66 0F38 11..13, 45..47).
static uintptr_t evex_do_shift(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode, int mode)
{
    // mode: 0=imm (71/72/73), 1=cnt-in-xmm (D1..F3), 2=var (0F38 11..13, 45..47)
    if(vex.rex.is32bits) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;

    uint8_t nextop = F8;
    int vlen = evex_vlen(vex);
    int esz, dir; // dir: 0=srl, 1=sra, 2=sll
    int dst;
    uint64_t s1[8] = {0}, s2[8] = {0}, res[8] = {0};

    if(mode == 0) {
        int sub = (nextop >> 3) & 7;
        if(sub == 2)      dir = 0;
        else if(sub == 4) dir = 1;
        else if(sub == 6) dir = 2;
        else return 0;
        esz = (opcode == 0x71) ? 2 : (opcode == 0x72) ? 4 : 8;
        if(opcode == 0x73 && sub == 4) return 0; // no vpsraq in 73 (it's in 72 W=1)
        if(opcode == 0x72 && sub == 4 && vex.rex.w) esz = 8; // vpsraq
        dst = vex.evex_v;
        if(dst > 31) return 0;
        if(!evex_load_src2_imm(emu, vex, &addr, nextop, vlen, esz, (esz >= 4), 1, s1)) return 0;
        uint8_t cnt = F8;
        int nelem = vlen / esz;
        int bits = esz * 8;
        for(int i = 0; i < nelem; ++i) {
            if(esz == 2) {
                uint16_t u; memcpy(&u, (const uint8_t*)s1 + i * 2, 2);
                uint16_t r = (cnt >= bits) ? (dir == 1 && (int16_t)u < 0 ? 0xFFFF : 0)
                           : (dir == 0 ? (uint16_t)(u >> cnt) : dir == 1 ? (uint16_t)((int16_t)u >> cnt) : (uint16_t)(u << cnt));
                memcpy((uint8_t*)res + i * 2, &r, 2);
            } else if(esz == 4) {
                uint32_t u; memcpy(&u, (const uint8_t*)s1 + i * 4, 4);
                uint32_t r = (cnt >= bits) ? (dir == 1 && (int32_t)u < 0 ? 0xFFFFFFFFU : 0)
                           : (dir == 0 ? (u >> cnt) : dir == 1 ? (uint32_t)((int32_t)u >> cnt) : (u << cnt));
                memcpy((uint8_t*)res + i * 4, &r, 4);
            } else {
                uint64_t u = s1[i];
                res[i] = (cnt >= bits) ? (dir == 1 && (int64_t)u < 0 ? ~0ULL : 0)
                       : (dir == 0 ? (u >> cnt) : dir == 1 ? (uint64_t)((int64_t)u >> cnt) : (u << cnt));
            }
        }
    } else if(mode == 1) {
        if(vex.evex_b) return 0;
        dst = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        if(dst > 31 || vex.evex_v > 31) return 0;
        dir = (opcode < 0xE0) ? 0 : (opcode < 0xF0) ? 1 : 2;
        esz = ((opcode & 3) == 1) ? 2 : ((opcode & 3) == 2) ? 4 : 8;
        if(opcode == 0xE2 && vex.rex.w) esz = 8; // vpsraq xmm
        getZMM(emu, vex.evex_v, s1);
        if((nextop >> 6) == 3) {
            int rm = (nextop & 7) + (vex.rex.b << 3) + (vex.rex.x << 4);
            if(rm > 31) return 0;
            getZMM(emu, rm, s2);
        } else {
            uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, 16);
            memcpy(s2, (const void*)ea, 16);
        }
        uint64_t cnt = s2[0];
        int nelem = vlen / esz;
        int bits = esz * 8;
        for(int i = 0; i < nelem; ++i) {
            if(esz == 2) {
                uint16_t u; memcpy(&u, (const uint8_t*)s1 + i * 2, 2);
                uint16_t r = (cnt >= (uint64_t)bits) ? (dir == 1 && (int16_t)u < 0 ? 0xFFFF : 0)
                           : (dir == 0 ? (uint16_t)(u >> cnt) : dir == 1 ? (uint16_t)((int16_t)u >> cnt) : (uint16_t)(u << cnt));
                memcpy((uint8_t*)res + i * 2, &r, 2);
            } else if(esz == 4) {
                uint32_t u; memcpy(&u, (const uint8_t*)s1 + i * 4, 4);
                uint32_t r = (cnt >= (uint64_t)bits) ? (dir == 1 && (int32_t)u < 0 ? 0xFFFFFFFFU : 0)
                           : (dir == 0 ? (u >> cnt) : dir == 1 ? (uint32_t)((int32_t)u >> cnt) : (u << cnt));
                memcpy((uint8_t*)res + i * 4, &r, 4);
            } else {
                uint64_t u = s1[i];
                res[i] = (cnt >= (uint64_t)bits) ? (dir == 1 && (int64_t)u < 0 ? ~0ULL : 0)
                       : (dir == 0 ? (u >> cnt) : dir == 1 ? (uint64_t)((int64_t)u >> cnt) : (u << cnt));
            }
        }
    } else { // variable per-lane shifts (0F38: 11=sravw, 12=srlvw, 13=sllvw, 45=srlvd/q, 46=sravd/q, 47=sllvd/q)
        dst = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        if(dst > 31 || vex.evex_v > 31) return 0;
        if(opcode <= 0x12) { esz = 2; dir = (opcode == 0x10) ? 0 : (opcode == 0x11) ? 1 : 2; }
        else               { esz = vex.rex.w ? 8 : 4; dir = (opcode == 0x45) ? 0 : (opcode == 0x46) ? 1 : 2; }
        getZMM(emu, vex.evex_v, s1);
        if(!evex_load_src2(emu, vex, &addr, nextop, vlen, esz, (esz >= 4), s2)) return 0;
        int nelem = vlen / esz;
        int bits = esz * 8;
        for(int i = 0; i < nelem; ++i) {
            if(esz == 2) {
                uint16_t u, c; memcpy(&u, (const uint8_t*)s1 + i * 2, 2); memcpy(&c, (const uint8_t*)s2 + i * 2, 2);
                uint16_t r = (c >= bits) ? (dir == 1 && (int16_t)u < 0 ? 0xFFFF : 0)
                           : (dir == 0 ? (uint16_t)(u >> c) : dir == 1 ? (uint16_t)((int16_t)u >> c) : (uint16_t)(u << c));
                memcpy((uint8_t*)res + i * 2, &r, 2);
            } else if(esz == 4) {
                uint32_t u, c; memcpy(&u, (const uint8_t*)s1 + i * 4, 4); memcpy(&c, (const uint8_t*)s2 + i * 4, 4);
                uint32_t r = (c >= (uint32_t)bits) ? (dir == 1 && (int32_t)u < 0 ? 0xFFFFFFFFU : 0)
                           : (dir == 0 ? (u >> c) : dir == 1 ? (uint32_t)((int32_t)u >> c) : (u << c));
                memcpy((uint8_t*)res + i * 4, &r, 4);
            } else {
                uint64_t u = s1[i], c = s2[i];
                res[i] = (c >= (uint64_t)bits) ? (dir == 1 && (int64_t)u < 0 ? ~0ULL : 0)
                       : (dir == 0 ? (u >> c) : dir == 1 ? (uint64_t)((int64_t)u >> c) : (u << c));
            }
        }
    }
    evex_write_reg(emu, dst, res, vlen, esz, vex.evex_aaa, vex.evex_z);
    return addr;
}

// EVEX sign/zero extend (66 0F38: 20..25 sx, 30..35 zx).
static uintptr_t evex_do_pmovxz(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode)
{
    if(vex.evex_b || vex.rex.is32bits || vex.evex_v != 0) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;
    int is_zx = (opcode >= 0x30);
    int sub = opcode & 0xF;
    static const int ssz_tbl[6] = {1, 1, 1, 2, 2, 4};
    static const int dsz_tbl[6] = {2, 4, 8, 4, 8, 8};
    if(sub > 5) return 0;
    int ssz = ssz_tbl[sub], dsz = dsz_tbl[sub];
    uint8_t nextop = F8;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    if(reg > 31) return 0;
    int vlen = evex_vlen(vex);
    int nelem = vlen / dsz;
    int src_bytes = nelem * ssz;
    uint64_t src[8] = {0}, res[8] = {0};
    if(!evex_load_src2(emu, vex, &addr, nextop, src_bytes, ssz, 0, src)) return 0;
    for(int i = 0; i < nelem; ++i) {
        int64_t sv = 0;
        uint64_t uv = 0;
        if(ssz == 1)      { uv = ((const uint8_t*)src)[i];  sv = ((const int8_t*)src)[i]; }
        else if(ssz == 2) { uint16_t t; memcpy(&t, (const uint8_t*)src + i * 2, 2); uv = t; sv = (int16_t)t; }
        else              { uint32_t t; memcpy(&t, (const uint8_t*)src + i * 4, 4); uv = t; sv = (int32_t)t; }
        uint64_t outv = is_zx ? uv : (uint64_t)sv;
        memcpy((uint8_t*)res + i * dsz, &outv, dsz);
    }
    evex_write_reg(emu, reg, res, vlen, dsz, vex.evex_aaa, vex.evex_z);
    return addr;
}

// EVEX integer unpack (66 0F 60/61/62/6C low, 68/69/6A/6D high) and pack (63/67/6B, 0F38 2B).
static uintptr_t evex_do_int_unpck_pack(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode, int is_0f38)
{
    if(vex.rex.is32bits) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;
    uint8_t nextop = F8;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int vvvv = vex.evex_v;
    if(reg > 31 || vvvv > 31) return 0;
    int vlen = evex_vlen(vex);
    int lanes128 = vlen / 16;
    uint64_t s1[8] = {0}, s2[8] = {0}, res[8] = {0};

    if(is_0f38 || opcode == 0x63 || opcode == 0x67 || opcode == 0x6B) {
        // Pack: 63=sswb(2->1), 67=uswb(2->1), 6B=ssdw(4->2), 0F38 2B=usdw(4->2)
        int src_sz = (opcode == 0x63 || opcode == 0x67) ? 2 : 4;
        int dst_sz = src_sz / 2;
        int is_u = (opcode == 0x67 || is_0f38);
        getZMM(emu, vvvv, s1);
        if(!evex_load_src2_nofs(emu, vex, &addr, nextop, vlen, src_sz, (src_sz >= 4), s2)) return 0;
        int per_half = 8 / dst_sz;
        for(int l = 0; l < lanes128; ++l) {
            for(int h = 0; h < 2; ++h) {
                const uint8_t* sp = (h == 0 ? (const uint8_t*)s1 : (const uint8_t*)s2) + l * 16;
                uint8_t* dp = (uint8_t*)res + l * 16 + h * 8;
                for(int k = 0; k < per_half; ++k) {
                    if(src_sz == 2) {
                        int16_t v; memcpy(&v, sp + k * 2, 2);
                        if(is_u) dp[k] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
                        else     dp[k] = (uint8_t)(int8_t)(v < -128 ? -128 : v > 127 ? 127 : v);
                    } else {
                        int32_t v; memcpy(&v, sp + k * 4, 4);
                        uint16_t r = is_u ? (uint16_t)(v < 0 ? 0 : v > 65535 ? 65535 : v)
                                          : (uint16_t)(int16_t)(v < -32768 ? -32768 : v > 32767 ? 32767 : v);
                        memcpy(dp + k * 2, &r, 2);
                    }
                }
            }
        }
        evex_write_reg(emu, reg, res, vlen, dst_sz, vex.evex_aaa, vex.evex_z);
        return addr;
    }

    // Integer unpack: 60/68(b), 61/69(w), 62/6A(d), 6C/6D(q)
    int esz = (opcode == 0x60 || opcode == 0x68) ? 1 : (opcode == 0x61 || opcode == 0x69) ? 2 : (opcode == 0x62 || opcode == 0x6A) ? 4 : 8;
    int high = (opcode == 0x68 || opcode == 0x69 || opcode == 0x6A || opcode == 0x6D);
    getZMM(emu, vvvv, s1);
    if(!evex_load_src2_nofs(emu, vex, &addr, nextop, vlen, esz, (esz >= 4), s2)) return 0;
    int half_e = 8 / esz;
    for(int l = 0; l < lanes128; ++l) {
        const uint8_t* a = (const uint8_t*)s1 + l * 16 + (high ? 8 : 0);
        const uint8_t* b = (const uint8_t*)s2 + l * 16 + (high ? 8 : 0);
        uint8_t* d = (uint8_t*)res + l * 16;
        for(int k = 0; k < half_e; ++k) {
            memcpy(d + (2 * k + 0) * esz, a + k * esz, esz);
            memcpy(d + (2 * k + 1) * esz, b + k * esz, esz);
        }
    }
    evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
    return addr;
}

// EVEX broadcasts (66 0F38): 18=vbroadcastss, 19=vbroadcastsd,
// 1A=vbroadcastf32x4(W0)/f64x2(W1), 1B=vbroadcastf32x8(W0)/f64x4(W1).
static uintptr_t evex_do_bcast(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode)
{
    if(vex.evex_b || vex.rex.is32bits || vex.evex_v != 0)
        return 0;
    if(vex.evex_z && !vex.evex_aaa)
        return 0;

    uint8_t nextop = F8;
    int mod = nextop >> 6;
    int is_reg = (mod == 3);
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int rm  = (nextop & 7) + (vex.rex.b << 3) + (is_reg ? (vex.rex.x << 4) : 0);
    if(reg > 31 || (is_reg && rm > 31)) return 0;

    int vlen = evex_vlen(vex);
    int esz, src_bytes;
    if(opcode == 0x18) {            // vbroadcastss (W0)
        if(vex.rex.w) return 0;
        esz = 4; src_bytes = 4;
    } else if(opcode == 0x19) {     // vbroadcastf32x2 (W0) / vbroadcastsd (W1), >=256
        if(vlen < 32) return 0;
        esz = vex.rex.w ? 8 : 4; src_bytes = 8;
    } else if(opcode == 0x59) {     // vbroadcasti32x2 (W0, >=128)
        if(vex.rex.w) return 0;
        esz = 4; src_bytes = 8;
    } else if(opcode == 0x1A || opcode == 0x5A) { // vbroadcastf/i32x4 (W0) / f/i64x2 (W1)
        if(is_reg || vlen < 32) return 0;
        esz = vex.rex.w ? 8 : 4; src_bytes = 16;
    } else if(opcode == 0x1B || opcode == 0x5B) { // vbroadcastf/i32x8 (W0) / f/i64x4 (W1)
        if(is_reg || vlen < 64) return 0;
        esz = vex.rex.w ? 8 : 4; src_bytes = 32;
    } else {
        return 0;
    }

    uint64_t chunk[4] = {0};
    uint64_t res[8] = {0};
    int nelem = vlen / esz;
    uint64_t lane_mask = (nelem >= 64) ? ~0ULL : ((1ULL << nelem) - 1);
    uint64_t active = vex.evex_aaa ? (emu->kreg[vex.evex_aaa] & lane_mask) : lane_mask;

    if(is_reg) {
        uint64_t src[8];
        getZMM(emu, rm, src);
        memcpy(chunk, src, src_bytes);
    } else {
        uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, src_bytes);
        if(active) {
            int sub_elems = src_bytes / esz;
            if(sub_elems <= 1 || !vex.evex_aaa) {
                memcpy(chunk, (const void*)ea, src_bytes);
            } else {
                for(int j = 0; j < sub_elems; ++j) {
                    int needed = 0;
                    for(int i = j; i < nelem; i += sub_elems) {
                        if((active >> i) & 1) { needed = 1; break; }
                    }
                    if(needed)
                        memcpy((uint8_t*)chunk + j * esz, (const uint8_t*)ea + j * esz, esz);
                }
            }
        }
    }

    for(int off = 0; off < vlen; off += src_bytes)
        memcpy((uint8_t*)res + off, chunk, src_bytes);

    evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
    return addr;
}

// Returns non-zero if this EVEX instruction can safely fall back to legacy
// 128/256-bit VEX handlers (no EVEX-only features and no zmm16..31 register).
static inline int evex_can_fallback_vex(vex_t vex, uint8_t nextop)
{
    if(vex.ll > 1 || vex.evex_z || vex.evex_b || vex.evex_aaa || vex.rprime || vex.evex_v >= 16)
        return 0;
    if(((nextop >> 6) == 3) && vex.rex.x)
        return 0;
    return 1;
}


// EVEX packed sqrt: NP 0F 51 W0 (vsqrtps) / 66 0F 51 W1 (vsqrtpd)
static uintptr_t evex_do_sqrt_packed(x64emu_t* emu, vex_t vex, uintptr_t addr, int esz)
{
    if(vex.rex.is32bits || vex.evex_v != 0) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;
    uint8_t nextop = F8;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    if(reg > 31) return 0;
    int vlen = evex_vlen_with_er(vex, nextop);
    if(!vlen) return 0;
    uint64_t r2[8] = {0}, res[8] = {0};
    if(!evex_load_src2_er(emu, vex, &addr, nextop, vlen, esz, 1, 1, r2)) return 0;
    evex_fp_env_t fp;
    evex_fp_begin(&fp, evex_fp_rounding(emu, vex, nextop));
    int n = vlen / esz;
    uint64_t active = evex_active_lanes(emu, vex, n);
    int sae = evex_reg_b(vex, nextop);
    while(active) {
        int offset = __builtin_ctzll(active) * esz;
        active &= active - 1;
        evex_fp_arithmetic(emu, &fp, NULL, (uint8_t*)r2 + offset,
                           (uint8_t*)res + offset, esz, 0x51, sae);
    }
    if(evex_fp_finish(emu, &fp, 0, sae ? EVEX_FP_ALL : 0))
        return R_RIP;
    evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
    return addr;
}

// EVEX scalar FP ops: F3 (ss, W=0) / F2 (sd, W=1) 0F 10/11/51/58/59/5A/5C/5D/5E/5F
static uintptr_t evex_do_scalar_fp(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode, int esz)
{
    if(vex.rex.is32bits) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;
    if((esz == 4 && vex.rex.w) || (esz == 8 && !vex.rex.w)) return 0;

    uint8_t nextop = F8;
    int mod = nextop >> 6;
    int is_reg = (mod == 3);
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int rm  = (nextop & 7) + (vex.rex.b << 3) + (is_reg ? (vex.rex.x << 4) : 0);
    int vvvv = vex.evex_v;
    if(reg > 31 || vvvv > 31 || (is_reg && rm > 31)) return 0;

    int kbit = vex.evex_aaa ? (int)(emu->kreg[vex.evex_aaa] & 1) : 1;

    if(opcode == 0x10 || opcode == 0x11) {
        if(vex.evex_b) return 0;
        if(opcode == 0x10) {
            uint64_t out[8] = {0}, r1[8] = {0}, r2[8] = {0}, cur[8] = {0};
            getZMM(emu, reg, cur);
            if(is_reg) {
                getZMM(emu, vvvv, r1);
                getZMM(emu, rm, r2);
                memcpy(out, r1, 16);
                if(kbit) memcpy(out, r2, esz);
                else if(vex.evex_z) memset(out, 0, esz);
                else memcpy(out, cur, esz);
            } else {
                if(vex.evex_v != 0) return 0;
                uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, esz);
                if(kbit) memcpy(out, (const void*)ea, esz);
                else if(vex.evex_z) memset(out, 0, esz);
                else memcpy(out, cur, esz);
            }
            setZMM(emu, reg, out);
            return addr;
        } else {
            uint64_t rreg[8] = {0};
            getZMM(emu, reg, rreg);
            if(is_reg) {
                uint64_t out[8] = {0}, r1[8] = {0}, cur[8] = {0};
                getZMM(emu, vvvv, r1);
                getZMM(emu, rm, cur);
                memcpy(out, r1, 16);
                if(kbit) memcpy(out, rreg, esz);
                else if(vex.evex_z) memset(out, 0, esz);
                else memcpy(out, cur, esz);
                setZMM(emu, rm, out);
            } else {
                if(vex.evex_v != 0 || vex.evex_z) return 0;
                uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, esz);
                if(kbit) memcpy((void*)ea, rreg, esz);
            }
            return addr;
        }
    }

    if(vex.evex_b && !is_reg) return 0;
    uint64_t r1[8] = {0}, r2[8] = {0}, cur[8] = {0}, out[8] = {0};
    getZMM(emu, vvvv, r1);
    getZMM(emu, reg, cur);
    memcpy(out, r1, 16);

    int dst_esz = (opcode == 0x5A) ? (esz == 4 ? 8 : 4) : esz;
    if(is_reg) {
        getZMM(emu, rm, r2);
    } else {
        uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, esz);
        if(kbit) memcpy(r2, (const void*)ea, esz);
    }

    if(!kbit) {
        if(vex.evex_z) memset(out, 0, dst_esz);
        else           memcpy(out, cur, dst_esz);
        setZMM(emu, reg, out);
        return addr;
    }

    evex_fp_env_t fp;
    evex_fp_begin(&fp, evex_fp_rounding(emu, vex, nextop));

    int sae = evex_reg_b(vex, nextop);
    if(opcode == 0x5A) {
        evex_fp_prepare_lanes(emu, &fp, r2, esz, 1);
        if(esz == 4) {
            uint32_t raw32;
            memcpy(&raw32, r2, 4);
            if(evex_fp_nan(raw32, 4)) {
                if(evex_fp_snan(raw32, 4)) fp.flags |= EVEX_FP_INVALID;
                uint64_t qnan = (((uint64_t)raw32 & UINT64_C(0x80000000)) << 32)
                              | UINT64_C(0x7ff8000000000000)
                              | (((uint64_t)raw32 & UINT64_C(0x007fffff)) << 29);
                memcpy(out, &qnan, 8);
            } else {
                float a;
                memcpy(&a, r2, 4);
                double d = (double)a;
                memcpy(out, &d, 8);
            }
        } else {
            double a;
            memcpy(&a, r2, 8);
            float f = (float)a;
            memcpy(out, &f, 4);
        }
        evex_fp_result(emu, &fp, out, dst_esz);
    } else {
        evex_fp_arithmetic(emu, &fp, r1, r2, out, esz, opcode, sae);
    }
    if(evex_fp_finish(emu, &fp, opcode == 0x5A ? EVEX_FP_ALL : 0, sae ? EVEX_FP_ALL : 0))
        return R_RIP;
    setZMM(emu, reg, out);
    return addr;
}

// EVEX scalar FMA: 66 0F38 99/A9/B9/9B/AB/BB/9D/AD/BD/9F/AF/BF
static uintptr_t evex_do_scalar_fma(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode)
{
    if(vex.rex.is32bits) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;

    uint8_t nextop = F8;
    int is_reg = ((nextop >> 6) == 3);
    if(vex.evex_b && !is_reg) return 0;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int rm  = (nextop & 7) + (vex.rex.b << 3) + (is_reg ? (vex.rex.x << 4) : 0);
    int vvvv = vex.evex_v;
    if(reg > 31 || vvvv > 31 || (is_reg && rm > 31)) return 0;

    int esz = vex.rex.w ? 8 : 4;
    int kbit = vex.evex_aaa ? (int)(emu->kreg[vex.evex_aaa] & 1) : 1;
    uint64_t r1[8] = {0}, r2[8] = {0}, r3[8] = {0}, out[8] = {0};
    getZMM(emu, reg, r1);
    getZMM(emu, vvvv, r2);
    memcpy(out, r1, 16);
    if(is_reg) {
        getZMM(emu, rm, r3);
    } else {
        uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, esz);
        if(kbit) memcpy(r3, (const void*)ea, esz);
    }
    if(!kbit) {
        if(vex.evex_z) memset(out, 0, esz);
        setZMM(emu, reg, out);
        return addr;
    }

    int ord = (opcode >> 4) - 9;
    int op  = opcode & 0x0F;
    int neg_ab = (op == 0x0D || op == 0x0F);
    int neg_c  = (op == 0x0B || op == 0x0F);
    evex_fp_env_t fp;
    evex_fp_begin(&fp, evex_fp_rounding(emu, vex, nextop));
    int sae = evex_reg_b(vex, nextop);
    evex_fp_fused(emu, &fp, ord == 0 ? r1 : r2, ord == 1 ? r1 : r3,
                  ord == 0 ? r2 : ord == 1 ? r3 : r1, out, esz, neg_ab, neg_c, sae);
    if(evex_fp_finish(emu, &fp, 0, sae ? EVEX_FP_ALL : 0))
        return R_RIP;
    setZMM(emu, reg, out);
    return addr;
}

// EVEX 128-bit lane moves: 0F 12/13/16/17
static uintptr_t evex_do_mov_hl(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode)
{
    if(vex.rex.is32bits || vex.evex_b || vex.evex_aaa || vex.ll != 0) return 0;
    uint8_t nextop = F8;
    int is_reg = ((nextop >> 6) == 3);
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int rm  = (nextop & 7) + (vex.rex.b << 3) + (is_reg ? (vex.rex.x << 4) : 0);
    int vvvv = vex.evex_v;
    if(reg > 31 || vvvv > 31 || (is_reg && rm > 31)) return 0;

    uint64_t r1[8] = {0}, r2[8] = {0}, out[8] = {0};
    if(opcode == 0x12) {
        getZMM(emu, vvvv, r1);
        if(is_reg) {
            if(vex.p != VEX_P_NONE || vex.rex.w) return 0;
            getZMM(emu, rm, r2);
            out[0] = r2[1];
            out[1] = r1[1];
        } else {
            uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, 8);
            memcpy(&out[0], (const void*)ea, 8);
            out[1] = r1[1];
        }
        setZMM(emu, reg, out);
        return addr;
    }
    if(opcode == 0x16) {
        getZMM(emu, vvvv, r1);
        if(is_reg) {
            if(vex.p != VEX_P_NONE || vex.rex.w) return 0;
            getZMM(emu, rm, r2);
            out[0] = r1[0];
            out[1] = r2[0];
        } else {
            uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, 8);
            out[0] = r1[0];
            memcpy(&out[1], (const void*)ea, 8);
        }
        setZMM(emu, reg, out);
        return addr;
    }
    if(opcode == 0x13 || opcode == 0x17) {
        if(is_reg || vex.evex_v != 0) return 0;
        getZMM(emu, reg, r1);
        uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, 8);
        memcpy((void*)ea, &r1[opcode == 0x13 ? 0 : 1], 8);
        return addr;
    }
    return 0;
}

// EVEX scalar extract/insert: 66 0F3A 14/15/16/17/20/21/22, 66 0F C4/C5
static uintptr_t evex_do_extr_insr(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode, int is_0f3a)
{
    if(vex.rex.is32bits || vex.evex_b || vex.evex_aaa || vex.ll != 0) return 0;
    uint8_t nextop = F8;
    int is_reg = ((nextop >> 6) == 3);

    if(is_0f3a && opcode == 0x21) {
        int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        int rm  = (nextop & 7) + (vex.rex.b << 3) + (is_reg ? (vex.rex.x << 4) : 0);
        int vvvv = vex.evex_v;
        if(reg > 31 || vvvv > 31 || (is_reg && rm > 31)) return 0;
        uint64_t r1[8] = {0}, r2[8] = {0}, out[8] = {0};
        getZMM(emu, vvvv, r1);
        uint32_t tmp = 0;
        if(is_reg) {
            getZMM(emu, rm, r2);
            uint8_t imm = F8;
            int cs = (imm >> 6) & 3, cd = (imm >> 4) & 3;
            memcpy(&tmp, (const uint8_t*)r2 + cs * 4, 4);
            memcpy(out, r1, 16);
            memcpy((uint8_t*)out + cd * 4, &tmp, 4);
            for(int i = 0; i < 4; ++i)
                if((imm >> i) & 1) memset((uint8_t*)out + i * 4, 0, 4);
        } else {
            uintptr_t ea = evex_ea_scaled_imm(emu, &addr, vex.rex, nextop, 4, 1);
            uint8_t imm = F8;
            int cd = (imm >> 4) & 3;
            memcpy(&tmp, (const void*)ea, 4);
            memcpy(out, r1, 16);
            memcpy((uint8_t*)out + cd * 4, &tmp, 4);
            for(int i = 0; i < 4; ++i)
                if((imm >> i) & 1) memset((uint8_t*)out + i * 4, 0, 4);
        }
        setZMM(emu, reg, out);
        return addr;
    }

    if(!is_0f3a && opcode == 0xC5) {
        if(!is_reg || vex.evex_v != 0) return 0;
        int gpr = ((nextop >> 3) & 7) + (vex.rex.r << 3);
        int rm  = (nextop & 7) + (vex.rex.b << 3) + (vex.rex.x << 4);
        if(rm > 31) return 0;
        uint8_t imm = F8;
        uint64_t s[8] = {0};
        getZMM(emu, rm, s);
        uint16_t v = 0;
        memcpy(&v, (const uint8_t*)s + (imm & 7) * 2, 2);
        emu->regs[gpr & 15].q[0] = v;
        return addr;
    }

    if(is_0f3a && (opcode == 0x14 || opcode == 0x15 || opcode == 0x16 || opcode == 0x17)) {
        if(vex.evex_v != 0) return 0;
        int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        if(reg > 31) return 0;
        int esz = (opcode == 0x14) ? 1 : (opcode == 0x15) ? 2 : (opcode == 0x17) ? 4 : (vex.rex.w ? 8 : 4);
        int idx_mask = (16 / esz) - 1;
        uint64_t s[8] = {0};
        getZMM(emu, reg, s);
        if(is_reg) {
            int gpr = (nextop & 7) + (vex.rex.b << 3);
            uint8_t imm = F8;
            uint64_t v = 0;
            memcpy(&v, (const uint8_t*)s + (imm & idx_mask) * esz, esz);
            emu->regs[gpr & 15].q[0] = v;
        } else {
            uintptr_t ea = evex_ea_scaled_imm(emu, &addr, vex.rex, nextop, esz, 1);
            uint8_t imm = F8;
            memcpy((void*)ea, (const uint8_t*)s + (imm & idx_mask) * esz, esz);
        }
        return addr;
    }

    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int vvvv = vex.evex_v;
    if(reg > 31 || vvvv > 31) return 0;
    int esz = (!is_0f3a) ? 2 : (opcode == 0x20) ? 1 : (vex.rex.w ? 8 : 4);
    int idx_mask = (16 / esz) - 1;
    uint64_t out[8] = {0};
    getZMM(emu, vvvv, out);
    memset(&out[2], 0, 48);
    uint64_t v = 0;
    if(is_reg) {
        int gpr = (nextop & 7) + (vex.rex.b << 3);
        v = emu->regs[gpr & 15].q[0];
    } else {
        uintptr_t ea = evex_ea_scaled_imm(emu, &addr, vex.rex, nextop, esz, 1);
        memcpy(&v, (const void*)ea, esz);
    }
    uint8_t imm = F8;
    memcpy((uint8_t*)out + (imm & idx_mask) * esz, &v, esz);
    setZMM(emu, reg, out);
    return addr;
}

// EVEX integer multiply & mad
static uintptr_t evex_do_int_mul(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode, int is_0f38)
{
    if(vex.rex.is32bits) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;

    uint8_t nextop = F8;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int vvvv = vex.evex_v;
    if(reg > 31 || vvvv > 31) return 0;

    int vlen = evex_vlen(vex);
    int is_dq = (!is_0f38 && opcode == 0xF4) || (is_0f38 && opcode == 0x28);
    int is_wd = (!is_0f38 && opcode == 0xF5);
    int esz = is_dq ? 8 : is_wd ? 4 : 2;
    if(is_dq && !vex.rex.w) return 0;
    if(!is_dq && vex.rex.w) return 0;

    uint64_t r1[8] = {0}, r2[8] = {0}, res[8] = {0};
    getZMM(emu, vvvv, r1);
    int nofs = is_wd || (is_0f38 && opcode == 0x04);
    if(!evex_load_src2_full(emu, vex, &addr, nextop, vlen, is_dq ? 8 : 2, is_dq, 0, 0, !nofs, r2))
        return 0;

    if(is_dq) {
        int n = vlen / 8;
        for(int i = 0; i < n; ++i) {
            if(is_0f38) {
                int32_t a, b;
                memcpy(&a, &r1[i], 4); memcpy(&b, &r2[i], 4);
                res[i] = (uint64_t)((int64_t)a * (int64_t)b);
            } else {
                uint32_t a, b;
                memcpy(&a, &r1[i], 4); memcpy(&b, &r2[i], 4);
                res[i] = (uint64_t)a * (uint64_t)b;
            }
        }
    } else if(is_wd) {
        int n = vlen / 4;
        for(int i = 0; i < n; ++i) {
            int16_t a0, a1, b0, b1;
            memcpy(&a0, (const uint8_t*)r1 + i*4 + 0, 2);
            memcpy(&a1, (const uint8_t*)r1 + i*4 + 2, 2);
            memcpy(&b0, (const uint8_t*)r2 + i*4 + 0, 2);
            memcpy(&b1, (const uint8_t*)r2 + i*4 + 2, 2);
            int32_t v = (int32_t)a0 * (int32_t)b0 + (int32_t)a1 * (int32_t)b1;
            memcpy((uint8_t*)res + i*4, &v, 4);
        }
    } else if(is_0f38 && opcode == 0x04) {
        int n = vlen / 2;
        for(int i = 0; i < n; ++i) {
            uint8_t a0 = ((const uint8_t*)r1)[i*2], a1 = ((const uint8_t*)r1)[i*2+1];
            int8_t  b0 = ((const int8_t*)r2)[i*2],  b1 = ((const int8_t*)r2)[i*2+1];
            int32_t v = (int32_t)a0 * (int32_t)b0 + (int32_t)a1 * (int32_t)b1;
            if(v > 32767) v = 32767;
            if(v < -32768) v = -32768;
            int16_t s = (int16_t)v;
            memcpy((uint8_t*)res + i*2, &s, 2);
        }
    } else {
        int n = vlen / 2;
        for(int i = 0; i < n; ++i) {
            int16_t a, b; uint16_t ua, ub, out16 = 0;
            memcpy(&a, (const uint8_t*)r1 + i*2, 2);
            memcpy(&b, (const uint8_t*)r2 + i*2, 2);
            ua = (uint16_t)a; ub = (uint16_t)b;
            if(!is_0f38 && opcode == 0xD5)      out16 = (uint16_t)((int32_t)a * (int32_t)b);
            else if(!is_0f38 && opcode == 0xE5) out16 = (uint16_t)(((int32_t)a * (int32_t)b) >> 16);
            else if(!is_0f38 && opcode == 0xE4) out16 = (uint16_t)(((uint32_t)ua * (uint32_t)ub) >> 16);
            else                                out16 = (uint16_t)((((int32_t)a * (int32_t)b) + 0x4000) >> 15);
            memcpy((uint8_t*)res + i*2, &out16, 2);
        }
    }
    evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
    return addr;
}

// EVEX align, pshuf, psadbw, dbpsadbw, byte-shifts (73 /3,/7)
static uintptr_t evex_do_align_shuf_sad(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode, int map)
{
    if(vex.rex.is32bits) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;

    uint8_t nextop = F8;
    int vlen = evex_vlen(vex);
    uint64_t r1[8] = {0}, r2[8] = {0}, res[8] = {0};

    if(map == 0 && opcode == 0x73) {
        int sub = (nextop >> 3) & 7;
        if(sub != 3 && sub != 7) return 0;
        if(vex.evex_aaa || vex.evex_b) return 0;
        int dst = vex.evex_v;
        if(dst > 31) return 0;
        if(!evex_load_src2_imm(emu, vex, &addr, nextop, vlen, 1, 0, 1, r1)) return 0;
        uint8_t cnt = F8;
        if(cnt < 16) {
            for(int l = 0; l < vlen / 16; ++l) {
                const uint8_t* s = (const uint8_t*)r1 + l * 16;
                uint8_t* d = (uint8_t*)res + l * 16;
                if(sub == 7) memcpy(d + cnt, s, 16 - cnt);
                else         memcpy(d, s + cnt, 16 - cnt);
            }
        }
        evex_write_reg(emu, dst, res, vlen, 1, 0, 0);
        return addr;
    }

    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int vvvv = vex.evex_v;
    if(reg > 31 || vvvv > 31) return 0;

    if(map == 0 && opcode == 0x70) {
        if(vex.evex_v != 0 || vex.rex.w) return 0;
        int esz = (vex.p == VEX_P_66) ? 4 : 2;
        if(!evex_load_src2_nofs_imm(emu, vex, &addr, nextop, vlen, esz, (esz == 4), 1, r1)) return 0;
        uint8_t imm = F8;
        for(int l = 0; l < vlen / 16; ++l) {
            const uint8_t* s = (const uint8_t*)r1 + l * 16;
            uint8_t* d = (uint8_t*)res + l * 16;
            if(vex.p == VEX_P_66) {
                for(int k = 0; k < 4; ++k) memcpy(d + k*4, s + ((imm >> (2*k)) & 3)*4, 4);
            } else if(vex.p == VEX_P_F3) {
                memcpy(d, s, 8);
                for(int k = 0; k < 4; ++k) memcpy(d + 8 + k*2, s + 8 + ((imm >> (2*k)) & 3)*2, 2);
            } else {
                for(int k = 0; k < 4; ++k) memcpy(d + k*2, s + ((imm >> (2*k)) & 3)*2, 2);
                memcpy(d + 8, s + 8, 8);
            }
        }
        evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
        return addr;
    }

    if(map == 1 && opcode == 0x00) {
        if(vex.rex.w || vex.evex_b) return 0;
        getZMM(emu, vvvv, r1);
        if(!evex_load_src2_nofs(emu, vex, &addr, nextop, vlen, 1, 0, r2)) return 0;
        for(int l = 0; l < vlen / 16; ++l) {
            const uint8_t* s = (const uint8_t*)r1 + l * 16;
            const uint8_t* c = (const uint8_t*)r2 + l * 16;
            uint8_t* d = (uint8_t*)res + l * 16;
            for(int k = 0; k < 16; ++k) d[k] = (c[k] & 0x80) ? 0 : s[c[k] & 0x0F];
        }
        evex_write_reg(emu, reg, res, vlen, 1, vex.evex_aaa, vex.evex_z);
        return addr;
    }

    if(map == 2 && opcode == 0x0F) {
        if(vex.rex.w || vex.evex_b) return 0;
        getZMM(emu, vvvv, r1);
        if(!evex_load_src2_nofs_imm(emu, vex, &addr, nextop, vlen, 1, 0, 1, r2)) return 0;
        uint8_t imm = F8;
        for(int l = 0; l < vlen / 16; ++l) {
            uint8_t cat[32];
            memcpy(cat,      (const uint8_t*)r2 + l * 16, 16);
            memcpy(cat + 16, (const uint8_t*)r1 + l * 16, 16);
            uint8_t* d = (uint8_t*)res + l * 16;
            for(int k = 0; k < 16; ++k) d[k] = ((int)imm + k < 32) ? cat[imm + k] : 0;
        }
        evex_write_reg(emu, reg, res, vlen, 1, vex.evex_aaa, vex.evex_z);
        return addr;
    }

    if(map == 2 && opcode == 0x03) {
        int esz = vex.rex.w ? 8 : 4;
        int nelem = vlen / esz;
        getZMM(emu, vvvv, r1);
        if(!evex_load_src2_nofs_imm(emu, vex, &addr, nextop, vlen, esz, 1, 1, r2)) return 0;
        uint8_t imm = F8;
        uint8_t cat[128];
        memcpy(cat, r2, vlen);
        memcpy(cat + vlen, r1, vlen);
        int sh = imm & (nelem - 1);
        for(int i = 0; i < nelem; ++i)
            memcpy((uint8_t*)res + i * esz, cat + (i + sh) * esz, esz);
        evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
        return addr;
    }

    if(map == 0 && opcode == 0xF6) {
        if(vex.rex.w || vex.evex_b || vex.evex_aaa) return 0;
        getZMM(emu, vvvv, r1);
        if(!evex_load_src2(emu, vex, &addr, nextop, vlen, 1, 0, r2)) return 0;
        for(int g = 0; g < vlen / 8; ++g) {
            uint16_t sum = 0;
            for(int k = 0; k < 8; ++k) {
                int a = ((const uint8_t*)r1)[g*8 + k];
                int b = ((const uint8_t*)r2)[g*8 + k];
                sum += (uint16_t)(a >= b ? (a - b) : (b - a));
            }
            res[g] = sum;
        }
        evex_write_reg(emu, reg, res, vlen, 8, 0, 0);
        return addr;
    }

    if(map == 2 && opcode == 0x42) {
        if(vex.rex.w || vex.evex_b) return 0;
        getZMM(emu, vvvv, r1);
        if(!evex_load_src2_nofs_imm(emu, vex, &addr, nextop, vlen, 2, 0, 1, r2)) return 0;
        uint8_t imm = F8;
        for(int l = 0; l < vlen / 16; ++l) {
            const uint8_t* s1 = (const uint8_t*)r1 + l * 16;
            const uint8_t* s2 = (const uint8_t*)r2 + l * 16;
            uint8_t tmp[16];
            for(int d = 0; d < 4; ++d)
                memcpy(tmp + d*4, s2 + ((imm >> (2*d)) & 3)*4, 4);
            uint16_t* dst = (uint16_t*)((uint8_t*)res + l * 16);
            for(int q = 0; q < 2; ++q) {
                for(int j = 0; j < 4; ++j) {
                    int base_s1 = q * 8 + (j / 2) * 4;
                    int base_t  = q * 8 + j;
                    uint16_t sum = 0;
                    for(int k = 0; k < 4; ++k) {
                        int a = s1[base_s1 + k], b = tmp[base_t + k];
                        sum += (uint16_t)(a >= b ? (a - b) : (b - a));
                    }
                    dst[q*4 + j] = sum;
                }
            }
        }
        evex_write_reg(emu, reg, res, vlen, 2, vex.evex_aaa, vex.evex_z);
        return addr;
    }
    return 0;
}

// EVEX mask <-> vector conversions & mask broadcasts (F3 0F38 28/29/2A/38/39/59)
static uintptr_t evex_do_mask_vec(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode)
{
    if(vex.rex.is32bits || vex.evex_b || vex.evex_aaa || vex.evex_v != 0) return 0;
    uint8_t nextop = F8;
    if((nextop >> 6) != 3) return 0;
    int vlen = evex_vlen(vex);

    if(opcode == 0x28 || opcode == 0x38) {
        int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        int k = nextop & 7;
        if(reg > 31) return 0;
        int esz = (opcode == 0x28) ? (vex.rex.w ? 2 : 1) : (vex.rex.w ? 8 : 4);
        int n = vlen / esz;
        uint64_t res[8] = {0}, msk = emu->kreg[k];
        for(int i = 0; i < n; ++i)
            if((msk >> i) & 1) memset((uint8_t*)res + i * esz, 0xFF, esz);
        evex_write_reg(emu, reg, res, vlen, esz, 0, 0);
        return addr;
    }
    if(opcode == 0x29 || opcode == 0x39) {
        int k = (nextop >> 3) & 7;
        int rm = (nextop & 7) + (vex.rex.b << 3) + (vex.rex.x << 4);
        if(rm > 31) return 0;
        int esz = (opcode == 0x29) ? (vex.rex.w ? 2 : 1) : (vex.rex.w ? 8 : 4);
        int n = vlen / esz;
        uint64_t s[8] = {0}, msk = 0;
        getZMM(emu, rm, s);
        for(int i = 0; i < n; ++i)
            if((((const uint8_t*)s)[i * esz + esz - 1]) & 0x80) msk |= (1ULL << i);
        emu->kreg[k] = msk;
        return addr;
    }
    if(opcode == 0x3A || opcode == 0x59 || opcode == 0x2A) {
        int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
        int k = nextop & 7;
        if(reg > 31) return 0;
        uint64_t res[8] = {0};
        if(opcode == 0x3A || opcode == 0x59) {
            if(vex.rex.w) return 0;
            uint32_t v = (uint32_t)(emu->kreg[k] & 0xFFFFU);
            for(int i = 0; i < vlen / 4; ++i) memcpy((uint8_t*)res + i * 4, &v, 4);
            evex_write_reg(emu, reg, res, vlen, 4, 0, 0);
        } else {
            if(!vex.rex.w) return 0;
            uint64_t v = emu->kreg[k] & 0xFFULL;
            for(int i = 0; i < vlen / 8; ++i) res[i] = v;
            evex_write_reg(emu, reg, res, vlen, 8, 0, 0);
        }
        return addr;
    }
    return 0;
}

// EVEX narrowing integer moves: F3 0F38 10..15 (us), 20..25 (s), 30..35 (trunc)
static uintptr_t evex_do_pmov_narrow(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode)
{
    if(vex.rex.is32bits || vex.evex_b || vex.rex.w || vex.evex_v != 0) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;

    uint8_t nextop = F8;
    int is_reg = ((nextop >> 6) == 3);
    if(vex.evex_z && !is_reg) return 0;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int rm  = (nextop & 7) + (vex.rex.b << 3) + (is_reg ? (vex.rex.x << 4) : 0);
    if(reg > 31 || (is_reg && rm > 31)) return 0;

    int mode = opcode >> 4;
    int kind = opcode & 7;
    static const int ssz_tbl[6] = { 2, 4, 8, 4, 8, 8 };
    static const int dsz_tbl[6] = { 1, 1, 1, 2, 2, 4 };
    int ssz = ssz_tbl[kind], dsz = dsz_tbl[kind];
    int vlen = evex_vlen(vex);
    int nelem = vlen / ssz;
    int out_len = nelem * dsz;

    uint64_t s[8] = {0}, res[8] = {0};
    getZMM(emu, reg, s);
    for(int i = 0; i < nelem; ++i) {
        int64_t sv = 0; uint64_t uv = 0;
        if(ssz == 2)      { int16_t t; memcpy(&t, (const uint8_t*)s + i*2, 2); sv = t; uv = (uint16_t)t; }
        else if(ssz == 4) { int32_t t; memcpy(&t, (const uint8_t*)s + i*4, 4); sv = t; uv = (uint32_t)t; }
        else              { memcpy(&sv, (const uint8_t*)s + i*8, 8); uv = (uint64_t)sv; }

        uint64_t ov = uv;
        if(mode == 2) {
            int64_t hi = (dsz == 1) ? 127 : (dsz == 2) ? 32767 : 2147483647LL;
            int64_t lo = -hi - 1;
            if(sv > hi) sv = hi;
            if(sv < lo) sv = lo;
            ov = (uint64_t)sv;
        } else if(mode == 1) {
            uint64_t hi = (dsz == 1) ? 0xFFULL : (dsz == 2) ? 0xFFFFULL : 0xFFFFFFFFULL;
            if(uv > hi) uv = hi;
            ov = uv;
        }
        memcpy((uint8_t*)res + i * dsz, &ov, dsz);
    }

    if(is_reg) {
        evex_write_reg(emu, rm, res, out_len, dsz, vex.evex_aaa, vex.evex_z);
    } else {
        uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, out_len);
        uint64_t msk = vex.evex_aaa ? emu->kreg[vex.evex_aaa] : ~0ULL;
        for(int i = 0; i < nelem; ++i)
            if((msk >> i) & 1)
                memcpy((uint8_t*)ea + i * dsz, (const uint8_t*)res + i * dsz, dsz);
    }
    return addr;
}


// Non-temporal aligned EVEX move (vmovntps/pd/dq/dqa): raises #GP (SIGSEGV) if misaligned
static uintptr_t evex_do_mov_nt(x64emu_t* emu, vex_t vex, uintptr_t addr, int store, int esz)
{
    if(vex.evex_b || vex.rex.is32bits || vex.evex_v != 0 || vex.evex_aaa)
        return 0;
    uint8_t nextop = F8;
    if((nextop >> 6) == 3) return 0;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    if(reg > 31) return 0;
    int vlen = evex_vlen(vex);
    uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, vlen);
    if(ea & (uintptr_t)(vlen - 1)) {
        EmitSignal(emu, X64_SIGSEGV, (void*)R_RIP, 0xbad0);
        return addr;
    }
    uint64_t buf[8] = {0};
    if(!store) {
        memcpy(buf, (const void*)ea, vlen);
        evex_write_reg(emu, reg, buf, vlen, esz, 0, 0);
    } else {
        getZMM(emu, reg, buf);
        memcpy((void*)ea, buf, vlen);
    }
    return addr;
}

static inline double evex_round_mode(double val, int rc)
{
    if(!isfinite(val)) return val;
    if(rc == 1) return floor(val);
    if(rc == 2) return ceil(val);
    if(rc == 3) return trunc(val);
    double f = floor(val);
    double d = val - f;
    if(d > 0.5) return f + 1.0;
    if(d < 0.5) return f;
    return (fmod(f, 2.0) == 0.0) ? f : (f + 1.0);
}

// EVEX extended conversions: 0F 78/79/7A/7B and F3 0F E6 W1 (vcvtqq2pd)
static uintptr_t evex_do_cvt_ext(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode)
{
    if(vex.rex.is32bits || vex.evex_v != 0) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;
    uint8_t nextop = F8;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    if(reg > 31) return 0;
    int vlen = evex_vlen_with_er(vex, nextop);
    if(!vlen) return 0;

    // Determine src/dst types:
    // kind: 0=f32->u32, 1=f64->u32(half dst), 2=f32->u64(half src), 3=f64->u64,
    //       4=f32->i64(half src), 5=f64->i64, 6=u32->f32, 7=u64->f32(half dst),
    //       8=u32->f64(half src), 9=u64->f64, 10=i64->f32(half dst), 11=i64->f64
    int kind = -1, do_trunc = 0;
    if(opcode == 0x78 || opcode == 0x79) {
        do_trunc = (opcode == 0x78);
        if(vex.p == VEX_P_NONE && !vex.rex.w) kind = 0;
        else if(vex.p == VEX_P_NONE && vex.rex.w) kind = 1;
        else if(vex.p == VEX_P_66 && !vex.rex.w) kind = 2;
        else if(vex.p == VEX_P_66 && vex.rex.w) kind = 3;
    } else if(opcode == 0x7A) {
        if(vex.p == VEX_P_66 && !vex.rex.w)      { kind = 4; do_trunc = 1; }
        else if(vex.p == VEX_P_66 && vex.rex.w)  { kind = 5; do_trunc = 1; }
        else if(vex.p == VEX_P_F2 && !vex.rex.w) { kind = 6; }
        else if(vex.p == VEX_P_F2 && vex.rex.w)  { kind = 7; }
        else if(vex.p == VEX_P_F3 && !vex.rex.w) { kind = 8; }
        else if(vex.p == VEX_P_F3 && vex.rex.w)  { kind = 9; }
    } else if(opcode == 0x7B) {
        if(vex.p == VEX_P_66 && !vex.rex.w)      kind = 4;
        else if(vex.p == VEX_P_66 && vex.rex.w)  kind = 5;
        else if(vex.p == VEX_P_NONE && vex.rex.w) kind = 10;
    } else if(opcode == 0x5B && vex.p == VEX_P_NONE && vex.rex.w) {
        kind = 10;
    } else if(opcode == 0xE6 && vex.p == VEX_P_F3 && vex.rex.w) {
        kind = 11;
    }
    if(kind < 0) return 0;

    static const int ssz_t[12]  = {4,8,4,8, 4,8,4,8, 4,8,8,8};
    static const int dsz_t[12]  = {4,4,8,8, 8,8,4,4, 8,8,4,8};
    static const int hsrc_t[12] = {0,0,1,0, 1,0,0,0, 1,0,0,0};
    static const int hdst_t[12] = {0,1,0,0, 0,0,0,1, 0,0,1,0};
    int ssz = ssz_t[kind], dsz = dsz_t[kind];
    int src_len = hsrc_t[kind] ? (vlen / 2) : vlen;
    int dst_len = hdst_t[kind] ? (vlen / 2) : vlen;
    int n = src_len / ssz;

    uint64_t s[8] = {0}, res[8] = {0};
    if(!evex_load_src2_er(emu, vex, &addr, nextop, src_len, ssz, 1, 1, s)) return 0;

    uint64_t active = evex_active_lanes(emu, vex, n);
    evex_fp_env_t fp;
    evex_fp_begin(&fp, do_trunc ? 3 : evex_fp_rounding(emu, vex, nextop));
    for(int i = 0; i < n; ++i) {
        if(!((active >> i) & 1)) continue;
        if(kind <= 5) {
            uint64_t raw = evex_fp_operand(emu, &fp, (uint8_t*)s + i * ssz, ssz, 0);
            uint64_t value = evex_fp_to_integer(evex_fp_as_double(raw, ssz), dsz * 8, kind < 4, &fp);
            memcpy((uint8_t*)res + i * dsz, &value, dsz);
        } else if(kind == 6) {
            uint32_t u; memcpy(&u, (const uint8_t*)s + i*4, 4);
            float f = (float)u; memcpy((uint8_t*)res + i*4, &f, 4);
        } else if(kind == 7) {
            float f = (float)s[i]; memcpy((uint8_t*)res + i*4, &f, 4);
        } else if(kind == 8) {
            uint32_t u; memcpy(&u, (const uint8_t*)s + i*4, 4);
            double d = (double)u; memcpy((uint8_t*)res + i*8, &d, 8);
        } else if(kind == 9) {
            double d = (double)s[i]; memcpy((uint8_t*)res + i*8, &d, 8);
        } else if(kind == 10) {
            float f = (float)(int64_t)s[i]; memcpy((uint8_t*)res + i*4, &f, 4);
        } else {
            double d = (double)(int64_t)s[i]; memcpy((uint8_t*)res + i*8, &d, 8);
        }
    }
    if(evex_fp_finish(emu, &fp, kind <= 5 ? 0 : EVEX_FP_PRECISION, evex_reg_b(vex, nextop) ? EVEX_FP_ALL : 0))
        return R_RIP;
    evex_write_reg(emu, reg, res, dst_len, dsz, vex.evex_aaa, vex.evex_z);
    return addr;
}

// EVEX F16C: 66 0F38 13 W0 (vcvtph2ps), 66 0F3A 1D W0 (vcvtps2ph)
static inline float evex_f16_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000U) << 16;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t frac = h & 0x3FFU;
    uint32_t out;
    if(exp == 0) {
        if(frac == 0) {
            out = sign;
        } else {
            int e = -14;
            while(!(frac & 0x400U)) { frac <<= 1; e--; }
            frac &= 0x3FFU;
            out = sign | ((uint32_t)(e + 127) << 23) | (frac << 13);
        }
    } else if(exp == 31) {
        out = sign | 0x7F800000U | (frac ? (0x00400000U | (frac << 13)) : 0);
    } else {
        out = sign | ((exp + 112U) << 23) | (frac << 13);
    }
    float f; memcpy(&f, &out, 4); return f;
}

static uint16_t evex_f32_to_f16(x64emu_t* emu, uint32_t bits, int rc, evex_fp_env_t* fp)
{
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000);
    int exp = (bits >> 23) & 0xff;
    uint32_t frac = bits & 0x7fffff;
    if(exp == 255) {
        if(!frac) return sign | 0x7c00;
        if(!(frac & 0x400000)) fp->flags |= EVEX_FP_INVALID;
        return sign | 0x7e00 | (frac >> 13);
    }
    if(!exp && !frac) return sign;

    int half_exp = exp - 112;
    unsigned shift = half_exp > 0 ? 13 : 14 - (exp ? half_exp : 1 - 112);
    uint32_t sig = frac | (exp ? 0x800000 : 0);
    uint32_t kept = shift < 32 ? sig >> shift : 0;
    uint32_t lost = shift < 32 ? sig & ((UINT32_C(1) << shift) - 1) : sig;
    int inc = 0;
    if(rc == 0 && shift < 32) {
        uint32_t midpoint = UINT32_C(1) << (shift - 1);
        inc = lost > midpoint || (lost == midpoint && (kept & 1));
    } else if(rc == 1 || rc == 2) {
        inc = lost && ((rc == 1) == !!sign);
    }
    uint32_t half = (half_exp > 0 ? (half_exp - 1) * 1024 : 0) + kept + inc;
    if(half >= 0x7c00) {
        fp->flags |= EVEX_FP_OVERFLOW;
        if(emu->mxcsr.f.MXCSR_OM || (frac & 0x1fff))
            fp->flags |= EVEX_FP_PRECISION;
        half = (rc == 3 || (rc == 1 && !sign) || (rc == 2 && sign)) ? 0x7bff : 0x7c00;
    } else if(half < 0x0400) {
        if(!emu->mxcsr.f.MXCSR_UM) {
            fp->flags |= EVEX_FP_UNDERFLOW;
            if(frac & 0x1fff)
                fp->flags |= EVEX_FP_PRECISION;
        } else if(lost) {
            fp->flags |= EVEX_FP_UNDERFLOW | EVEX_FP_PRECISION;
        }
    } else if(lost) {
        fp->flags |= EVEX_FP_PRECISION;
    }
    return sign | half;
}
static uintptr_t evex_do_f16c(x64emu_t* emu, vex_t vex, uintptr_t addr, int to_f16)
{
    if(vex.rex.is32bits || vex.rex.w || vex.evex_v != 0) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;
    uint8_t nextop = F8;
    int is_reg = ((nextop >> 6) == 3);
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int rm  = (nextop & 7) + (vex.rex.b << 3) + (is_reg ? (vex.rex.x << 4) : 0);
    if(reg > 31 || (is_reg && rm > 31)) return 0;
    int vlen = evex_vlen_with_er(vex, nextop);
    if(!vlen) return 0;
    int n = vlen / 4;
    uint64_t active = evex_active_lanes(emu, vex, n);
    uint32_t suppress = evex_reg_b(vex, nextop) ? EVEX_FP_ALL : 0;

    if(!to_f16) { // vcvtph2ps: n*2 bytes -> n*4 bytes
        uint64_t s[8] = {0}, res[8] = {0};
        if(!evex_load_src2_er(emu, vex, &addr, nextop, n * 2, 2, 0, 1, s)) return 0;
        evex_fp_env_t fp;
        evex_fp_begin(&fp, 0);
        for(int i = 0; i < n; ++i) {
            if(!((active >> i) & 1)) continue;
            uint16_t h; memcpy(&h, (const uint8_t*)s + i*2, 2);
            if((h & 0x7e00) == 0x7c00 && (h & 0x01ff))
                fp.flags |= EVEX_FP_INVALID;
            float f = evex_f16_to_f32(h);
            memcpy((uint8_t*)res + i*4, &f, 4);
        }
        if(evex_fp_finish(emu, &fp, 0, suppress))
            return R_RIP;
        evex_write_reg(emu, reg, res, vlen, 4, vex.evex_aaa, vex.evex_z);
        return addr;
    } else { // vcvtps2ph: n*4 bytes (reg) -> n*2 bytes (rm/mem)
        if(vex.evex_z && !is_reg) return 0;
        uint64_t s[8] = {0}, res[8] = {0};
        getZMM(emu, reg, s);
        uintptr_t ea = 0;
        if(!is_reg) ea = evex_ea_scaled_imm(emu, &addr, vex.rex, nextop, n * 2, 1);
        uint8_t imm = F8;
        int rc = (imm & 4) ? (int)emu->mxcsr.f.MXCSR_RC : (imm & 3);
        evex_fp_env_t fp;
        evex_fp_begin(&fp, rc);
        for(int i = 0; i < n; ++i) {
            if(!((active >> i) & 1)) continue;
            uint32_t raw = evex_fp_operand(emu, &fp, (uint8_t*)s + i*4, 4, 1);
            uint16_t h = evex_f32_to_f16(emu, raw, rc, &fp);
            memcpy((uint8_t*)res + i*2, &h, 2);
        }
        if(evex_fp_finish(emu, &fp, 0, suppress))
            return R_RIP;
        if(is_reg) {
            evex_write_reg(emu, rm, res, n * 2, 2, vex.evex_aaa, vex.evex_z);
        } else {
            uint64_t msk = vex.evex_aaa ? emu->kreg[vex.evex_aaa] : ~0ULL;
            for(int i = 0; i < n; ++i)
                if((msk >> i) & 1) memcpy((uint8_t*)ea + i*2, (const uint8_t*)res + i*2, 2);
        }
        return addr;
    }
}

// EVEX special FP math (packed & scalar):
//   66 0F38: 2C/2D (vscalef), 42/43 (vgetexp), 4C/4D (vrcp14), 4E/4F (vrsqrt14)
//   66 0F3A: 08/09/0A/0B (vrndscale), 26/27 (vgetmant), 50/51 (vrange), 54/55 (vfixupimm),
//            56/57 (vreduce), 66/67 (vfpclass)
static inline double evex_fp_getexp(double x)
{
    if(isnan(x)) return x + x;
    if(isinf(x)) return INFINITY;
    if(x == 0.0) return -INFINITY;
    int e = 0;
    frexp(fabs(x), &e);
    return (double)(e - 1);
}

static inline double evex_fp_getmant(double x, uint8_t imm)
{
    if(isnan(x)) return x + x;
    int sc = (imm >> 2) & 3;
    int neg = signbit(x) ? 1 : 0;
    if((sc & 2) && neg && x != 0.0) return -NAN;
    if(isinf(x) || x == 0.0) {
        double r = 1.0;
        return (sc & 1) ? r : copysign(r, x);
    }
    int e = 0;
    double m = frexp(fabs(x), &e) * 2.0; // in [1.0, 2.0)
    int interv = imm & 3;
    if(interv == 1) { if((e - 1) & 1) m *= 0.5; }
    else if(interv == 2) { m *= 0.5; }
    else if(interv == 3) { if(m >= 1.5) m *= 0.5; }
    return (sc & 1) ? fabs(m) : copysign(m, x);
}

static inline double evex_fp_rndscale(double x, uint8_t imm, int mxcsr_rc)
{
    if(!isfinite(x) || x == 0.0) return x;
    int m = (imm >> 4) & 15;
    if(fabs(x) >= ldexp(1.0, 52 - m)) return x;
    int rc = (imm & 4) ? mxcsr_rc : (imm & 3);
    double s = ldexp(x, m);
    double r = evex_round_mode(s, rc);
    return copysign(ldexp(r, -m), (r == 0.0) ? x : r);
}

static inline double evex_fp_scalef(double a, double b)
{
    if(isnan(a) || isnan(b)) return a + b;
    if(isinf(b)) {
        if(b > 0.0) return (a == 0.0) ? NAN : (isinf(a) ? a : copysign(INFINITY, a));
        return isinf(a) ? NAN : copysign(0.0, a);
    }
    if(a == 0.0 || isinf(a)) return a;
    double fb = floor(b);
    if(fb > 4096.0) fb = 4096.0;
    if(fb < -4096.0) fb = -4096.0;
    return ldexp(a, (int)fb);
}

static int evex_fp_class_bits(uint64_t bits, int esz)
{
    uint64_t sign = esz == 4 ? UINT64_C(0x80000000) : UINT64_C(0x8000000000000000);
    uint64_t magnitude = bits & (sign - 1);
    uint64_t inf = esz == 4 ? UINT64_C(0x7f800000) : UINT64_C(0x7ff0000000000000);
    uint64_t normal = esz == 4 ? UINT64_C(0x00800000) : UINT64_C(0x0010000000000000);
    if(magnitude > inf) return evex_fp_snan(bits, esz) ? 0x80 : 1;
    if(!magnitude) return bits & sign ? 4 : 2;
    if(magnitude == inf) return bits & sign ? 0x10 : 8;
    if(magnitude < normal) return 0x20 | (bits & sign ? 0x40 : 0);
    return bits & sign ? 0x40 : 0;
}
static double evex_fp_fixup_constant(int response, int negative, int is_f32)
{
    switch(response) {
        case 4: return -INFINITY;
        case 5: return INFINITY;
        case 6: return negative ? -INFINITY : INFINITY;
        case 7: return -0.0;
        case 8: return 0.0;
        case 9: return -1.0;
        case 10: return 1.0;
        case 11: return 0.5;
        case 12: return 90.0;
        case 13: return 0x1.921fb54442d18p+0;
        case 14: return is_f32 ? 0x1.fffffep+127 : 0x1.fffffffffffffp+1023;
        default: return is_f32 ? -0x1.fffffep+127 : -0x1.fffffffffffffp+1023;
    }
}
static uintptr_t evex_do_fp_special(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode, int is_0f3a)
{
    if(vex.rex.is32bits) return 0;
    if(vex.evex_z && !vex.evex_aaa) return 0;

    int is_scalar;
    if(!is_0f3a) is_scalar = (opcode & 1); // 2D, 43, 4D, 4F
    else         is_scalar = (opcode == 0x0A || opcode == 0x0B || opcode == 0x27 || opcode == 0x51 || opcode == 0x55 || opcode == 0x57 || opcode == 0x67);
    int esz;
    if(is_0f3a && (opcode == 0x08 || opcode == 0x0A)) esz = 4;
    else if(is_0f3a && (opcode == 0x09 || opcode == 0x0B)) esz = 8;
    else esz = vex.rex.w ? 8 : 4;

    int is_unary = (!is_0f3a && (opcode == 0x42 || opcode == 0x4C || opcode == 0x4E))
                || (is_0f3a && (opcode == 0x08 || opcode == 0x09 || opcode == 0x26 || opcode == 0x56 || opcode == 0x66 || opcode == 0x67));
    if(is_unary && vex.evex_v != 0) return 0;

    uint8_t nextop = F8;
    int is_reg = ((nextop >> 6) == 3);
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    int rm  = (nextop & 7) + (vex.rex.b << 3) + (is_reg ? (vex.rex.x << 4) : 0);
    int vvvv = vex.evex_v;
    if(reg > 31 || vvvv > 31 || (is_reg && rm > 31)) return 0;

    int is_fpclass = (is_0f3a && (opcode == 0x66 || opcode == 0x67));
    int vlen = is_scalar ? esz : evex_vlen_with_er(vex, nextop);
    if(!vlen) return 0;
    int n = is_scalar ? 1 : (vlen / esz);

    uint64_t r1[8] = {0}, r2[8] = {0}, rdst[8] = {0}, res[8] = {0};
    if(is_fpclass && (reg > 7 || vex.evex_z)) return 0;
    if(!is_fpclass) getZMM(emu, reg, rdst);
    if(!is_unary)   getZMM(emu, vvvv, r1);

    if(is_scalar) {
        int kbit = vex.evex_aaa ? (int)(emu->kreg[vex.evex_aaa] & 1) : 1;
        if(is_reg) { getZMM(emu, rm, r2); }
        else {
            uintptr_t ea = evex_ea_scaled_imm(emu, &addr, vex.rex, nextop, esz, is_0f3a ? 1 : 0);
            if(kbit) memcpy(r2, (const void*)ea, esz);
        }
    } else {
        if(!evex_load_src2_er_imm(emu, vex, &addr, nextop, vlen, esz, 1, 1, is_0f3a ? 1 : 0, r2)) return 0;
    }

    uint8_t imm = is_0f3a ? F8 : 0;

    if(is_fpclass) {
        int kdst = reg & 7;
        uint64_t msk = vex.evex_aaa ? emu->kreg[vex.evex_aaa] : ~0ULL;
        uint64_t outk = 0;
        for(int i = 0; i < n; ++i) {
            if(!((msk >> i) & 1)) continue;
            evex_fp_env_t fp = {0};
            uint64_t bits = evex_fp_operand(emu, &fp, (uint8_t*)r2 + i*esz, esz, 0);
            if(evex_fp_class_bits(bits, esz) & imm) outk |= (1ULL << i);
        }
        emu->kreg[kdst] = outk;
        return addr;
    }

    int mxcsr_rc = emu->mxcsr.f.MXCSR_RC;
    int fixup = is_0f3a && (opcode == 0x54 || opcode == 0x55);
    int range = is_0f3a && (opcode == 0x50 || opcode == 0x51);
    int scale = !is_0f3a && (opcode == 0x2C || opcode == 0x2D);
    int mantissa = is_0f3a && (opcode == 0x26 || opcode == 0x27);
    int exponent = !is_0f3a && (opcode == 0x42 || opcode == 0x43);
    int round_scale = is_0f3a && opcode <= 0x0B;
    int reduce = is_0f3a && (opcode == 0x56 || opcode == 0x57);
    int approximation = !is_0f3a && opcode >= 0x4C;
    uint64_t active = evex_active_lanes(emu, vex, n);
    int reduce_rc = (imm & 4) ? mxcsr_rc : (imm & 3);
    evex_fp_env_t fp;
    evex_fp_begin(&fp, scale ? evex_fp_rounding(emu, vex, nextop) : (approximation ? 0 : (reduce ? reduce_rc : mxcsr_rc)));
    for(int i = 0; i < n; ++i) {
        if(!((active >> i) & 1)) continue;
        uint8_t* dst = (uint8_t*)res + i * esz;
        uint32_t prev_flags = fp.flags;
        uint64_t a_raw = (scale || range || fixup) ?
            evex_fp_operand(emu, &fp, (uint8_t*)r1 + i*esz, esz, scale || range) : 0;
        uint64_t b_raw = 0;
        if(!fixup)
            b_raw = evex_fp_operand(emu, &fp, (uint8_t*)r2 + i*esz, esz, range || mantissa || exponent);
        uint64_t quiet = esz == 4 ? UINT64_C(0x00400000) : UINT64_C(0x0008000000000000);
        if(!fixup && (evex_fp_nan(a_raw, esz) || evex_fp_nan(b_raw, esz))) {
            // NaN suppresses denormal-operand flag on the other operand for vscalef/vrange.
            if(scale || range)
                fp.flags = prev_flags;
            if(evex_fp_snan(a_raw, esz) || evex_fp_snan(b_raw, esz)) {
                if(!approximation) fp.flags |= EVEX_FP_INVALID;
                uint64_t result = (range ? (evex_fp_snan(a_raw, esz) ? a_raw : b_raw)
                                         : (evex_fp_nan(a_raw, esz) ? a_raw : b_raw)) | quiet;
                memcpy(dst, &result, esz);
                continue;
            }
            // Preserve x86 qNaN payload directly (RISC-V fcvt.d.s/fcvt.s.d canonicalizes NaNs).
            if(!scale && (!range || (evex_fp_nan(a_raw, esz) && evex_fp_nan(b_raw, esz)))) {
                uint64_t result = (evex_fp_nan(a_raw, esz) ? a_raw : b_raw) | quiet;
                memcpy(dst, &result, esz);
                continue;
            }
            if(scale && evex_fp_nan(a_raw, esz)) {
                double bd = evex_fp_as_double(b_raw, esz);
                if(isinf(bd)) {
                    double r = (bd > 0.0) ? copysign(INFINITY, evex_fp_as_double(a_raw, esz))
                                          : copysign(0.0, evex_fp_as_double(a_raw, esz));
                    if(esz == 4) { float fr = (float)r; memcpy(dst, &fr, 4); }
                    else         { memcpy(dst, &r, 8); }
                    continue;
                }
            }
        }
        double a = fixup ? 0.0 : evex_fp_as_double(a_raw, esz);
        double b = fixup ? 0.0 : evex_fp_as_double(b_raw, esz);
        double r = 0.0;
        int write_raw = 0;
        uint64_t raw_out = 0;
        if(!is_0f3a) {
            if(scale) {
                if((a == 0.0 && b == INFINITY) || (isinf(a) && b == -INFINITY)) {
                    fp.flags |= EVEX_FP_INVALID;
                    raw_out = evex_fp_indefinite(esz);
                    write_raw = 1;
                } else {
                    feclearexcept(FE_ALL_EXCEPT);
                    if(isnan(a) || isnan(b)) {
                        raw_out = (evex_fp_nan(a_raw, esz) ? a_raw : b_raw) | quiet;
                        write_raw = 1;
                    } else if(isinf(b)) {
                        r = (b > 0.0) ? (isinf(a) ? a : copysign(INFINITY, a)) : copysign(0.0, a);
                    } else if(a == 0.0 || isinf(a)) {
                        r = a;
                    } else {
                        double fb = floor(b);
                        if(fb > 4096.0) fb = 4096.0;
                        if(fb < -4096.0) fb = -4096.0;
                        feclearexcept(FE_ALL_EXCEPT);
                        if(esz == 4) {
                            float fa = (float)a;
                            float fr = ldexpf(fa, (int)fb);
                            memcpy(&raw_out, &fr, 4);
                            write_raw = 1;
                        } else {
                            r = ldexp(a, (int)fb);
                        }
                    }
                }
            }
            else if(opcode == 0x42 || opcode == 0x43) r = evex_fp_getexp(b);
            else if(opcode == 0x4C || opcode == 0x4D) {
                r = (esz == 4) ? (double)(1.0f / (float)b) : (1.0 / b);
            }
            else /* 4E/4F rsqrt14 */ {
                if(b == 0.0) {
                    r = copysign(INFINITY, b);
                } else if(b < 0.0) {
                    raw_out = evex_fp_indefinite(esz);
                    write_raw = 1;
                } else {
                    r = 1.0 / sqrt(b);
                }
            }
        } else {
            if(round_scale) {
                r = evex_fp_rndscale(b, imm, mxcsr_rc);
                if(isfinite(b) && r != b)
                    fp.flags |= EVEX_FP_PRECISION;
            } else if(mantissa) {
                if((imm & 8) && signbit(b) && b != 0.0 && !isnan(b)) {
                    fp.flags = prev_flags | EVEX_FP_INVALID;
                    raw_out = evex_fp_indefinite(esz);
                    write_raw = 1;
                } else {
                    r = evex_fp_getmant(b, imm);
                }
            }
            else if(opcode == 0x56 || opcode == 0x57) {
                if(!isfinite(b)) r = isinf(b) ? 0.0 : b;
                else {
                    double scaled = evex_fp_rndscale(b, imm, mxcsr_rc);
                    feclearexcept(FE_ALL_EXCEPT);
                    if(esz == 4) {
                        volatile float fb = (float)b;
                        volatile float fs = (float)scaled;
                        volatile float fr = fb - fs;
                        float outf = fr;
                        memcpy(&raw_out, &outf, 4);
                        write_raw = 1;
                    } else {
                        volatile double db = b;
                        volatile double ds = scaled;
                        volatile double dr = db - ds;
                        double outd = dr;
                        memcpy(&raw_out, &outd, 8);
                        write_raw = 1;
                    }
                    fp.flags |= evex_fp_host_flags() & EVEX_FP_PRECISION;
                    feclearexcept(FE_ALL_EXCEPT);
                }
            } else if(opcode == 0x50 || opcode == 0x51) { // vrange
                int op = imm & 3, sc = (imm >> 2) & 3;
                int a_neg = (int)((a_raw >> (esz * 8 - 1)) & 1);
                if(isnan(a) && isnan(b)) r = a + b;
                else if(isnan(a)) r = b;
                else if(isnan(b)) r = a;
                else {
                    if(op == 0)      r = (a < b) ? a : b;
                    else if(op == 1) r = (a > b) ? a : b;
                    else if(op == 2) r = (fabs(a) <= fabs(b)) ? a : b;
                    else             r = (fabs(a) >= fabs(b)) ? a : b;
                }
                if(sc == 0)      r = copysign(r, a_neg ? -1.0 : 1.0);
                else if(sc == 2) r = fabs(r);
                else if(sc == 3) r = -fabs(r);
            } else if(opcode == 0x54 || opcode == 0x55) { // vfixupimm
                uint64_t tbl = 0;
                memcpy(&tbl, (uint8_t*)r2 + i*esz, esz);
                uint64_t one = esz == 4 ? UINT64_C(0x3f800000) : UINT64_C(0x3ff0000000000000);
                uint64_t sign = esz == 4 ? UINT64_C(0x80000000) : UINT64_C(0x8000000000000000);
                uint64_t inf = esz == 4 ? UINT64_C(0x7f800000) : UINT64_C(0x7ff0000000000000);
                int token;
                if(evex_fp_nan(a_raw, esz)) token = evex_fp_snan(a_raw, esz);
                else if(!(a_raw & (sign - 1))) token = 2;
                else if(a_raw == one) token = 3;
                else if((a_raw & (sign - 1)) == inf) token = a_raw & sign ? 4 : 5;
                else token = a_raw & sign ? 6 : 7;
                static const uint8_t invalid_bits[] = {0, 16, 2, 8, 32, 128, 64, 0};
                if(imm & invalid_bits[token]) fp.flags |= EVEX_FP_INVALID;
                if((token == 2 && (imm & 1)) || (token == 3 && (imm & 4))) fp.flags |= EVEX_FP_DIVZERO;
                int response = (tbl >> (token * 4)) & 15;
                if(response <= 3) {
                    uint64_t raw = a_raw;
                    if(response == 0) memcpy(&raw, (uint8_t*)rdst + i*esz, esz);
                    else if(response == 2) raw |= inf | quiet;
                    else if(response == 3) raw = sign | inf | quiet;
                    memcpy(dst, &raw, esz);
                    continue;
                }
                r = evex_fp_fixup_constant(response, !!(a_raw & sign), esz == 4);
            }
        }
        if(write_raw) {
            memcpy(dst, &raw_out, esz);
        } else if(esz == 4) {
            float fr = (float)r; memcpy(dst, &fr, 4);
        } else {
            memcpy(dst, &r, 8);
        }
        if(scale) {
            evex_fp_result(emu, &fp, dst, esz);
            uint32_t hflags = evex_fp_host_flags() & (EVEX_FP_OVERFLOW | EVEX_FP_UNDERFLOW | EVEX_FP_PRECISION);
            uint32_t unmasked_ou = ((fp.flags | hflags) & (EVEX_FP_OVERFLOW | EVEX_FP_UNDERFLOW)) & ~(emu->mxcsr.x32 >> 7);
            if(unmasked_ou)
                hflags &= ~EVEX_FP_PRECISION;
            fp.flags |= hflags;
            feclearexcept(FE_ALL_EXCEPT);
        } else if(reduce && emu->mxcsr.f.MXCSR_FZ && emu->mxcsr.f.MXCSR_UM) {
            uint64_t bits = 0;
            memcpy(&bits, dst, esz);
            uint64_t sign = esz == 4 ? UINT64_C(0x80000000) : UINT64_C(0x8000000000000000);
            uint64_t magnitude = bits & (sign - 1);
            uint64_t normal = esz == 4 ? UINT64_C(0x00800000) : UINT64_C(0x0010000000000000);
            if(magnitude && magnitude < normal) {
                bits &= sign;
                memcpy(dst, &bits, esz);
                fp.flags |= EVEX_FP_PRECISION;
            }
        } else if(approximation && emu->mxcsr.f.MXCSR_FZ) {
            uint64_t bits = 0;
            memcpy(&bits, dst, esz);
            uint64_t sign = esz == 4 ? UINT64_C(0x80000000) : UINT64_C(0x8000000000000000);
            uint64_t magnitude = bits & (sign - 1);
            uint64_t normal = esz == 4 ? UINT64_C(0x00800000) : UINT64_C(0x0010000000000000);
            if(magnitude && magnitude < normal) {
                bits &= sign;
                memcpy(dst, &bits, esz);
            }
        }
    }
    uint32_t suppress = evex_reg_b(vex, nextop) ? EVEX_FP_ALL : 0;
    if((round_scale || reduce) && (imm & 8)) suppress |= EVEX_FP_PRECISION;
    if(evex_fp_finish(emu, &fp, 0, suppress))
        return R_RIP;

    if(is_scalar) {
        uint64_t out[8] = {0};
        memcpy(out, is_unary ? rdst : r1, 16);
        int kbit = vex.evex_aaa ? (int)(emu->kreg[vex.evex_aaa] & 1) : 1;
        if(kbit)            memcpy(out, res, esz);
        else if(vex.evex_z) memset(out, 0, esz);
        else                memcpy(out, rdst, esz);
        setZMM(emu, reg, out);
    } else {
        evex_write_reg(emu, reg, res, vlen, esz, vex.evex_aaa, vex.evex_z);
    }
    return addr;
}

// EVEX vmovd/vmovq (66 0F 6E W0/W1, 66 0F 7E W0/W1, F3 0F 7E W1, 66 0F D6 W1).
static uintptr_t evex_do_movd_movq(x64emu_t* emu, vex_t vex, uintptr_t addr, uint8_t opcode)
{
    if(vex.evex_b || vex.evex_z || vex.evex_aaa || vex.evex_v != 0 || vex.rex.is32bits)
        return 0;

    uint8_t nextop = F8;
    int mod = nextop >> 6;
    int is_reg = (mod == 3);
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    if(reg > 31) return 0;

    if(opcode == 0x6E && vex.p == VEX_P_66) {
        // VMOVD xmm1, r/m32 (W0) / VMOVQ xmm1, r/m64 (W1)
        int esz = vex.rex.w ? 8 : 4;
        uint64_t out[8] = {0};
        if(is_reg) {
            int rm = (nextop & 7) + (vex.rex.b << 3);
            if(esz == 4) out[0] = (uint64_t)emu->regs[rm].dword[0];
            else         out[0] = emu->regs[rm].q[0];
        } else {
            uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, esz);
            memcpy(&out[0], (const void*)ea, esz);
        }
        setZMM(emu, reg, out);
        return addr;
    }
    if(opcode == 0x7E && vex.p == VEX_P_66) {
        // VMOVD r/m32, xmm1 (W0) / VMOVQ r/m64, xmm1 (W1)
        int esz = vex.rex.w ? 8 : 4;
        uint64_t src[8];
        getZMM(emu, reg, src);
        if(is_reg) {
            int rm = (nextop & 7) + (vex.rex.b << 3);
            if(esz == 4) emu->regs[rm].q[0] = (uint64_t)(uint32_t)src[0];
            else         emu->regs[rm].q[0] = src[0];
        } else {
            uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, esz);
            memcpy((void*)ea, &src[0], esz);
        }
        return addr;
    }
    if(opcode == 0x7E && vex.p == VEX_P_F3 && vex.rex.w) {
        // VMOVQ xmm1, xmm2/m64
        uint64_t out[8] = {0};
        if(is_reg) {
            int rm = (nextop & 7) + (vex.rex.b << 3) + (vex.rex.x << 4);
            if(rm > 31) return 0;
            uint64_t src[8];
            getZMM(emu, rm, src);
            out[0] = src[0];
        } else {
            uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, 8);
            memcpy(&out[0], (const void*)ea, 8);
        }
        setZMM(emu, reg, out);
        return addr;
    }
    if(opcode == 0xD6 && vex.p == VEX_P_66 && vex.rex.w) {
        // VMOVQ xmm2/m64, xmm1
        uint64_t src[8];
        getZMM(emu, reg, src);
        if(is_reg) {
            int rm = (nextop & 7) + (vex.rex.b << 3) + (vex.rex.x << 4);
            if(rm > 31) return 0;
            uint64_t out[8] = {0};
            out[0] = src[0];
            setZMM(emu, rm, out);
        } else {
            uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, 8);
            memcpy((void*)ea, &src[0], 8);
        }
        return addr;
    }
    return 0;
}

// Central EVEX dispatcher called from RunAVX() when vex.evex == 1.
static uintptr_t RunEVEX(x64emu_t* emu, vex_t vex, uintptr_t addr, int* handled)
{
    uint8_t opcode = PK(0);
    *handled = 0;

    if(vex.m == VEX_M_0F) {
        switch(opcode) {
            case 0x10: case 0x11: case 0x28: case 0x29:
                if(vex.p == VEX_P_NONE && !vex.rex.w) {
                    *handled = 1;
                    return evex_do_mov(emu, vex, addr + 1, (opcode == 0x11 || opcode == 0x29), 4, (opcode == 0x28 || opcode == 0x29));
                }
                if(vex.p == VEX_P_66 && vex.rex.w) {
                    *handled = 1;
                    return evex_do_mov(emu, vex, addr + 1, (opcode == 0x11 || opcode == 0x29), 8, (opcode == 0x28 || opcode == 0x29));
                }
                if((opcode == 0x10 || opcode == 0x11) && ((vex.p == VEX_P_F3 && !vex.rex.w) || (vex.p == VEX_P_F2 && vex.rex.w))) {
                    *handled = 1;
                    return evex_do_scalar_fp(emu, vex, addr + 1, opcode, vex.rex.w ? 8 : 4);
                }
                break;

            case 0x13: case 0x17:
                if((vex.p == VEX_P_NONE && !vex.rex.w) || (vex.p == VEX_P_66 && vex.rex.w)) {
                    *handled = 1;
                    return evex_do_mov_hl(emu, vex, addr + 1, opcode);
                }
                break;

            case 0x6F: case 0x7F:
                if(vex.p == VEX_P_66 || vex.p == VEX_P_F3) {
                    *handled = 1;
                    return evex_do_mov(emu, vex, addr + 1, (opcode == 0x7F), vex.rex.w ? 8 : 4, (vex.p == VEX_P_66));
                }
                if(vex.p == VEX_P_F2) {
                    *handled = 1;
                    return evex_do_mov(emu, vex, addr + 1, (opcode == 0x7F), vex.rex.w ? 2 : 1, 0);
                }
                break;

            case 0x51:
                if(vex.p == VEX_P_NONE && !vex.rex.w) {
                    *handled = 1;
                    return evex_do_sqrt_packed(emu, vex, addr + 1, 4);
                }
                if(vex.p == VEX_P_66 && vex.rex.w) {
                    *handled = 1;
                    return evex_do_sqrt_packed(emu, vex, addr + 1, 8);
                }
                if((vex.p == VEX_P_F3 && !vex.rex.w) || (vex.p == VEX_P_F2 && vex.rex.w)) {
                    *handled = 1;
                    return evex_do_scalar_fp(emu, vex, addr + 1, opcode, vex.rex.w ? 8 : 4);
                }
                break;

            case 0x54: case 0x55: case 0x56: case 0x57:
            case 0x58: case 0x59: case 0x5C: case 0x5D: case 0x5E: case 0x5F:
                if(vex.p == VEX_P_NONE && !vex.rex.w) {
                    *handled = 1;
                    return evex_do_binop_0f(emu, vex, addr + 1, opcode, 4, 1);
                }
                if(vex.p == VEX_P_66 && vex.rex.w) {
                    *handled = 1;
                    return evex_do_binop_0f(emu, vex, addr + 1, opcode, 8, 1);
                }
                if(opcode >= 0x58 && ((vex.p == VEX_P_F3 && !vex.rex.w) || (vex.p == VEX_P_F2 && vex.rex.w))) {
                    *handled = 1;
                    return evex_do_scalar_fp(emu, vex, addr + 1, opcode, vex.rex.w ? 8 : 4);
                }
                break;

            case 0xDB: case 0xDF: case 0xEB: case 0xEF:
                if(vex.p == VEX_P_66) {
                    *handled = 1;
                    return evex_do_binop_0f(emu, vex, addr + 1, opcode, vex.rex.w ? 8 : 4, 0);
                }
                break;

            case 0xFA: case 0xFE:
                if(vex.p == VEX_P_66 && !vex.rex.w) {
                    *handled = 1;
                    return evex_do_binop_0f(emu, vex, addr + 1, opcode, 4, 0);
                }
                break;

            case 0x12:
                if(vex.p == VEX_P_F3 && !vex.rex.w) {
                    *handled = 1;
                    return evex_do_unpck_dup(emu, vex, addr + 1, opcode, 4, 1);
                }
                if(vex.p == VEX_P_F2 && vex.rex.w) {
                    *handled = 1;
                    return evex_do_unpck_dup(emu, vex, addr + 1, opcode, 8, 1);
                }
                if((vex.p == VEX_P_NONE && !vex.rex.w) || (vex.p == VEX_P_66 && vex.rex.w)) {
                    *handled = 1;
                    return evex_do_mov_hl(emu, vex, addr + 1, opcode);
                }
                break;

            case 0x14: case 0x15:
                if(vex.p == VEX_P_NONE && !vex.rex.w) {
                    *handled = 1;
                    return evex_do_unpck_dup(emu, vex, addr + 1, opcode, 4, 0);
                }
                if(vex.p == VEX_P_66 && vex.rex.w) {
                    *handled = 1;
                    return evex_do_unpck_dup(emu, vex, addr + 1, opcode, 8, 0);
                }
                break;

            case 0x16:
                if(vex.p == VEX_P_F3 && !vex.rex.w) {
                    *handled = 1;
                    return evex_do_unpck_dup(emu, vex, addr + 1, opcode, 4, 1);
                }
                if((vex.p == VEX_P_NONE && !vex.rex.w) || (vex.p == VEX_P_66 && vex.rex.w)) {
                    *handled = 1;
                    return evex_do_mov_hl(emu, vex, addr + 1, opcode);
                }
                break;

            case 0x5A: case 0x5B: case 0xE6:
                if((opcode == 0x5B && !vex.rex.w && (vex.p == VEX_P_NONE || vex.p == VEX_P_66 || vex.p == VEX_P_F3))
                   || (opcode == 0x5A && ((vex.p == VEX_P_NONE && !vex.rex.w) || (vex.p == VEX_P_66 && vex.rex.w)))
                   || (opcode == 0xE6 && ((vex.p == VEX_P_F3 && !vex.rex.w) || ((vex.p == VEX_P_66 || vex.p == VEX_P_F2) && vex.rex.w)))) {
                    *handled = 1;
                    return evex_do_cvt(emu, vex, addr + 1, opcode);
                }
                if((opcode == 0xE6 && vex.p == VEX_P_F3 && vex.rex.w)
                   || (opcode == 0x5B && vex.p == VEX_P_NONE && vex.rex.w)) {
                    *handled = 1;
                    return evex_do_cvt_ext(emu, vex, addr + 1, opcode);
                }
                if(opcode == 0x5A && ((vex.p == VEX_P_F3 && !vex.rex.w) || (vex.p == VEX_P_F2 && vex.rex.w))) {
                    *handled = 1;
                    return evex_do_scalar_fp(emu, vex, addr + 1, opcode, vex.rex.w ? 8 : 4);
                }
                break;

            case 0x64: case 0x65: case 0x66:
                if(vex.p == VEX_P_66 && !vex.rex.w) {
                    *handled = 1;
                    return evex_do_cmp_to_k(emu, vex, addr + 1, 1 << (opcode - 0x64), 2, 0, 0);
                }
                break;

            case 0x74: case 0x75: case 0x76:
                if(vex.p == VEX_P_66 && !vex.rex.w) {
                    *handled = 1;
                    return evex_do_cmp_to_k(emu, vex, addr + 1, 1 << (opcode - 0x74), 1, 0, 0);
                }
                break;

            case 0x2A: case 0x2C: case 0x2D: case 0x78: case 0x79: case 0x7A: case 0x7B:
                if(opcode != 0x7A && vex.p == VEX_P_F3) {
                    *handled = 1;
                    return evex_do_scalar_cvt(emu, vex, addr + 1, opcode, 4);
                }
                if(opcode != 0x7A && vex.p == VEX_P_F2) {
                    *handled = 1;
                    return evex_do_scalar_cvt(emu, vex, addr + 1, opcode, 8);
                }
                if(opcode >= 0x78) {
                    *handled = 1;
                    return evex_do_cvt_ext(emu, vex, addr + 1, opcode);
                }
                break;

            case 0x2B: // vmovntps (NP.W0) / vmovntpd (66.W1)
                if(vex.p == VEX_P_NONE && !vex.rex.w && !vex.evex_aaa) {
                    *handled = 1;
                    return evex_do_mov_nt(emu, vex, addr + 1, 1, 4);
                }
                if(vex.p == VEX_P_66 && vex.rex.w && !vex.evex_aaa) {
                    *handled = 1;
                    return evex_do_mov_nt(emu, vex, addr + 1, 1, 8);
                }
                break;

            case 0x2E: case 0x2F: // vucomis*/vcomis*
                if(vex.p == VEX_P_NONE && !vex.rex.w) {
                    *handled = 1;
                    return evex_do_scalar_cmp(emu, vex, addr + 1, opcode, 4);
                }
                if(vex.p == VEX_P_66 && vex.rex.w) {
                    *handled = 1;
                    return evex_do_scalar_cmp(emu, vex, addr + 1, opcode, 8);
                }
                break;

            case 0x60: case 0x61: case 0x62: case 0x63: case 0x67:
            case 0x68: case 0x69: case 0x6A: case 0x6B: case 0x6C: case 0x6D:
                if(vex.p == VEX_P_66) {
                    *handled = 1;
                    return evex_do_int_unpck_pack(emu, vex, addr + 1, opcode, 0);
                }
                break;

            case 0x6E:
                if(vex.p == VEX_P_66) {
                    *handled = 1;
                    return evex_do_movd_movq(emu, vex, addr + 1, opcode);
                }
                break;

            case 0x7E:
                if(vex.p == VEX_P_66 || (vex.p == VEX_P_F3 && vex.rex.w)) {
                    *handled = 1;
                    return evex_do_movd_movq(emu, vex, addr + 1, opcode);
                }
                break;

            case 0xD6:
                if(vex.p == VEX_P_66 && vex.rex.w) {
                    *handled = 1;
                    return evex_do_movd_movq(emu, vex, addr + 1, opcode);
                }
                break;

            case 0x71: case 0x72: case 0x73:
                if(vex.p == VEX_P_66) {
                    int sub = (PK(1) >> 3) & 7;
                    if(opcode == 0x72 && sub <= 1) {
                        *handled = 1;
                        return evex_do_rot_imm(emu, vex, addr + 1);
                    }
                    if(sub == 2 || sub == 4 || sub == 6) {
                        *handled = 1;
                        return evex_do_shift(emu, vex, addr + 1, opcode, 0);
                    }
                    if(opcode == 0x73 && (sub == 3 || sub == 7)) {
                        *handled = 1;
                        return evex_do_align_shuf_sad(emu, vex, addr + 1, opcode, 0);
                    }
                }
                break;

            case 0xD1: case 0xD2: case 0xD3:
            case 0xE1: case 0xE2:
            case 0xF1: case 0xF2: case 0xF3:
                if(vex.p == VEX_P_66) {
                    *handled = 1;
                    return evex_do_shift(emu, vex, addr + 1, opcode, 1);
                }
                break;

            case 0xC2:
                if(vex.p == VEX_P_NONE && !vex.rex.w) {
                    *handled = 1;
                    return evex_do_cmp_to_k(emu, vex, addr + 1, 4, 5, 1, 0);
                }
                if(vex.p == VEX_P_66 && vex.rex.w) {
                    *handled = 1;
                    return evex_do_cmp_to_k(emu, vex, addr + 1, 8, 5, 1, 0);
                }
                if(vex.p == VEX_P_F3 && !vex.rex.w) {
                    *handled = 1;
                    return evex_do_scalar_cmp(emu, vex, addr + 1, opcode, 4);
                }
                if(vex.p == VEX_P_F2 && vex.rex.w) {
                    *handled = 1;
                    return evex_do_scalar_cmp(emu, vex, addr + 1, opcode, 8);
                }
                break;

            case 0xD8: case 0xD9: case 0xDA: case 0xDC: case 0xDD: case 0xDE: case 0xE0: case 0xE3:
            case 0xE8: case 0xE9: case 0xEA: case 0xEC: case 0xED: case 0xEE:
            case 0xF8: case 0xF9: case 0xFC: case 0xFD:
                if(vex.p == VEX_P_66 && !vex.rex.w) {
                    *handled = 1;
                    return evex_do_int_bw_misc(emu, vex, addr + 1, opcode, 0);
                }
                break;

            case 0xE7: // vmovntdq (66 0F E7 W0)
                if(vex.p == VEX_P_66 && !vex.rex.w && !vex.evex_aaa) {
                    *handled = 1;
                    return evex_do_mov_nt(emu, vex, addr + 1, 1, 4);
                }
                break;

            case 0xC6:
                if(vex.p == VEX_P_NONE && !vex.rex.w) {
                    *handled = 1;
                    return evex_do_shufp(emu, vex, addr + 1, 4);
                }
                if(vex.p == VEX_P_66 && vex.rex.w) {
                    *handled = 1;
                    return evex_do_shufp(emu, vex, addr + 1, 8);
                }
                break;

            case 0xD4: case 0xFB:
                if(vex.p == VEX_P_66 && vex.rex.w) {
                    *handled = 1;
                    return evex_do_binop_0f(emu, vex, addr + 1, opcode, 8, 0);
                }
                break;

            case 0x70:
                if((vex.p == VEX_P_66 || vex.p == VEX_P_F3 || vex.p == VEX_P_F2) && !vex.rex.w) {
                    *handled = 1;
                    return evex_do_align_shuf_sad(emu, vex, addr + 1, opcode, 0);
                }
                break;

            case 0xC4: case 0xC5:
                if(vex.p == VEX_P_66) {
                    *handled = 1;
                    return evex_do_extr_insr(emu, vex, addr + 1, opcode, 0);
                }
                break;

            case 0xD5: case 0xE4: case 0xE5: case 0xF4: case 0xF5:
                if(vex.p == VEX_P_66) {
                    *handled = 1;
                    return evex_do_int_mul(emu, vex, addr + 1, opcode, 0);
                }
                break;

            case 0xF6:
                if(vex.p == VEX_P_66 && !vex.rex.w) {
                    *handled = 1;
                    return evex_do_align_shuf_sad(emu, vex, addr + 1, opcode, 0);
                }
                break;
        }
    } else if(vex.m == VEX_M_0F38 && vex.p == VEX_P_66) {
        switch(opcode) {
            case 0x00:
                *handled = 1;
                return evex_do_align_shuf_sad(emu, vex, addr + 1, opcode, 1);
            case 0x04: case 0x0B: case 0x28:
                *handled = 1;
                return evex_do_int_mul(emu, vex, addr + 1, opcode, 1);
            case 0x2A:
                if(!vex.rex.w && !vex.evex_aaa) {
                    *handled = 1;
                    return evex_do_mov_nt(emu, vex, addr + 1, 0, 4);
                }
                break;
            case 0x0C: case 0x0D: case 0x16: case 0x36:
            case 0x75: case 0x76: case 0x77:
            case 0x7D: case 0x7E: case 0x7F:
            case 0x8D:
                *handled = 1;
                return evex_do_perm(emu, vex, addr + 1, opcode, 0);
            case 0x10: case 0x11: case 0x12:
                if(vex.rex.w) {
                    *handled = 1;
                    return evex_do_shift(emu, vex, addr + 1, opcode, 2);
                }
                break;
            case 0x13:
                if(!vex.rex.w) {
                    *handled = 1;
                    return evex_do_f16c(emu, vex, addr + 1, 0);
                }
                break;
            case 0x45: case 0x46: case 0x47:
                *handled = 1;
                return evex_do_shift(emu, vex, addr + 1, opcode, 2);
            case 0x14: case 0x15: case 0x1C: case 0x1D: case 0x1E: case 0x1F:
            case 0x38: case 0x39: case 0x3A: case 0x3B: case 0x3C: case 0x3D: case 0x3E: case 0x3F:
                *handled = 1;
                return evex_do_int_bw_misc(emu, vex, addr + 1, opcode, 1);
            case 0x20: case 0x21: case 0x22: case 0x23: case 0x24: case 0x25:
            case 0x30: case 0x31: case 0x32: case 0x33: case 0x34: case 0x35:
                *handled = 1;
                return evex_do_pmovxz(emu, vex, addr + 1, opcode);
            case 0x2B:
                *handled = 1;
                return evex_do_int_unpck_pack(emu, vex, addr + 1, opcode, 1);
            case 0x18: case 0x19: case 0x1A: case 0x1B:
                *handled = 1;
                return evex_do_bcast(emu, vex, addr + 1, opcode);
            case 0x62:
                *handled = 1;
                return evex_do_compress_expand(emu, vex, addr + 1, 0, vex.rex.w ? 2 : 1);
            case 0x63:
                *handled = 1;
                return evex_do_compress_expand(emu, vex, addr + 1, 1, vex.rex.w ? 2 : 1);
            case 0x26:
                *handled = 1;
                return evex_do_cmp_to_k(emu, vex, addr + 1, vex.rex.w ? 2 : 1, 3, 0, 0);
            case 0x27:
                *handled = 1;
                return evex_do_cmp_to_k(emu, vex, addr + 1, vex.rex.w ? 8 : 4, 3, 0, 0);
            case 0x29:
                if(vex.rex.w) {
                    *handled = 1;
                    return evex_do_cmp_to_k(emu, vex, addr + 1, 8, 1, 0, 0);
                }
                break;
            case 0x37:
                if(vex.rex.w) {
                    *handled = 1;
                    return evex_do_cmp_to_k(emu, vex, addr + 1, 8, 2, 0, 0);
                }
                break;
            case 0x40:
                *handled = 1;
                return evex_do_pmull(emu, vex, addr + 1);
            case 0x2C: case 0x2D:
            case 0x42: case 0x43:
            case 0x4C: case 0x4D: case 0x4E: case 0x4F:
                *handled = 1;
                return evex_do_fp_special(emu, vex, addr + 1, opcode, 0);
            case 0x58:
                if(!vex.rex.w) { *handled = 1; return evex_do_pbcast(emu, vex, addr + 1, 4, 0); }
                break;
            case 0x59:
                if(vex.rex.w)  { *handled = 1; return evex_do_pbcast(emu, vex, addr + 1, 8, 0); }
                *handled = 1; return evex_do_bcast(emu, vex, addr + 1, opcode);
            case 0x5A: case 0x5B:
                *handled = 1; return evex_do_bcast(emu, vex, addr + 1, opcode);
            case 0x64: case 0x65:
                *handled = 1;
                return evex_do_blendm(emu, vex, addr + 1, vex.rex.w ? 8 : 4);
            case 0x66:
                *handled = 1;
                return evex_do_blendm(emu, vex, addr + 1, vex.rex.w ? 2 : 1);
            case 0x78:
                if(!vex.rex.w) { *handled = 1; return evex_do_pbcast(emu, vex, addr + 1, 1, 0); }
                break;
            case 0x79:
                if(!vex.rex.w) { *handled = 1; return evex_do_pbcast(emu, vex, addr + 1, 2, 0); }
                break;
            case 0x7A:
                if(!vex.rex.w) { *handled = 1; return evex_do_pbcast(emu, vex, addr + 1, 1, 1); }
                break;
            case 0x7B:
                if(!vex.rex.w) { *handled = 1; return evex_do_pbcast(emu, vex, addr + 1, 2, 1); }
                break;
            case 0x7C:
                *handled = 1;
                return evex_do_pbcast(emu, vex, addr + 1, vex.rex.w ? 8 : 4, 1);
            case 0x88: case 0x89:
                *handled = 1;
                return evex_do_compress_expand(emu, vex, addr + 1, 0, vex.rex.w ? 8 : 4);
            case 0x8A: case 0x8B:
                *handled = 1;
                return evex_do_compress_expand(emu, vex, addr + 1, 1, vex.rex.w ? 8 : 4);
            case 0x90: case 0x91: case 0x92: case 0x93:
            case 0xA0: case 0xA1: case 0xA2: case 0xA3:
                *handled = 1;
                return evex_do_gather_scatter(emu, vex, addr + 1, opcode);
            case 0x96: case 0xA6: case 0xB6:
            case 0x97: case 0xA7: case 0xB7:
            case 0x98: case 0xA8: case 0xB8:
            case 0x9A: case 0xAA: case 0xBA:
            case 0x9C: case 0xAC: case 0xBC:
            case 0x9E: case 0xAE: case 0xBE:
                *handled = 1;
                return evex_do_fma(emu, vex, addr + 1, opcode);
            case 0x99: case 0xA9: case 0xB9:
            case 0x9B: case 0xAB: case 0xBB:
            case 0x9D: case 0xAD: case 0xBD:
            case 0x9F: case 0xAF: case 0xBF:
                *handled = 1;
                return evex_do_scalar_fma(emu, vex, addr + 1, opcode);
        }
    } else if(vex.m == VEX_M_0F38 && vex.p == VEX_P_F3) {
        switch(opcode) {
            case 0x10: case 0x11: case 0x12: case 0x13: case 0x14: case 0x15:
            case 0x20: case 0x21: case 0x22: case 0x23: case 0x24: case 0x25:
            case 0x30: case 0x31: case 0x32: case 0x33: case 0x34: case 0x35:
                *handled = 1;
                return evex_do_pmov_narrow(emu, vex, addr + 1, opcode);
            case 0x26:
                *handled = 1;
                return evex_do_cmp_to_k(emu, vex, addr + 1, vex.rex.w ? 2 : 1, 4, 0, 0);
            case 0x27:
                *handled = 1;
                return evex_do_cmp_to_k(emu, vex, addr + 1, vex.rex.w ? 8 : 4, 4, 0, 0);
            case 0x28: case 0x29: case 0x2A: case 0x38: case 0x39: case 0x3A: case 0x59:
                *handled = 1;
                return evex_do_mask_vec(emu, vex, addr + 1, opcode);
        }
    } else if(vex.m == VEX_M_0F3A && vex.p == VEX_P_66) {
        switch(opcode) {
            case 0x00: case 0x01: case 0x04: case 0x05:
                *handled = 1;
                return evex_do_perm(emu, vex, addr + 1, opcode, 1);
            case 0x03: case 0x0F: case 0x42:
                *handled = 1;
                return evex_do_align_shuf_sad(emu, vex, addr + 1, opcode, 2);
            case 0x14: case 0x15: case 0x16: case 0x17:
            case 0x20: case 0x21: case 0x22:
                *handled = 1;
                return evex_do_extr_insr(emu, vex, addr + 1, opcode, 1);
            case 0x18: case 0x19: case 0x1A: case 0x1B:
            case 0x38: case 0x39: case 0x3A: case 0x3B:
                *handled = 1;
                return evex_do_ins_ext(emu, vex, addr + 1, opcode);
            case 0x1E: case 0x1F:
                *handled = 1;
                return evex_do_cmp_to_k(emu, vex, addr + 1, vex.rex.w ? 8 : 4, 0, 1, (opcode == 0x1E));
            case 0x23: case 0x43:
                *handled = 1;
                return evex_do_shuf128(emu, vex, addr + 1);
            case 0x25:
                *handled = 1;
                return evex_do_ternlog(emu, vex, addr + 1);
            case 0x3E: case 0x3F:
                *handled = 1;
                return evex_do_cmp_to_k(emu, vex, addr + 1, vex.rex.w ? 2 : 1, 0, 1, (opcode == 0x3E));
            case 0x1D:
                if(!vex.rex.w) {
                    *handled = 1;
                    return evex_do_f16c(emu, vex, addr + 1, 1);
                }
                break;
            case 0x08: case 0x09: case 0x0A: case 0x0B:
            case 0x26: case 0x27:
            case 0x50: case 0x51: case 0x54: case 0x55: case 0x56: case 0x57:
            case 0x66: case 0x67:
                *handled = 1;
                return evex_do_fp_special(emu, vex, addr + 1, opcode, 1);
        }
    }

    return 0;
}

// Returns the destination XMM/YMM register index (0..15) for a non-EVEX VEX
// instruction so RunAVX() can zero bits [511:256] of the corresponding ZMM
// register per Intel SDM. Returns -1 for memory stores, GPR/flag-only ops,
// and VZEROUPPER/VZEROALL (which clear zmm_hi directly).
static inline int vex_dest_xmm_reg(vex_t vex, uint8_t opcode, uint8_t nextop)
{
    int mod = nextop >> 6;
    int reg = ((nextop >> 3) & 7) + (vex.rex.r << 3);
    int rm  = (nextop & 7) + (vex.rex.b << 3);

    if(vex.m == VEX_M_0F) {
        switch(opcode) {
            case 0x77: case 0xAE:
            case 0x2C: case 0x2D: case 0x2E: case 0x2F:
            case 0x41: case 0x42: case 0x44: case 0x45:
            case 0x46: case 0x47: case 0x4A: case 0x4B:
            case 0x50: case 0xC5: case 0xD7: case 0xF7:
            case 0x90: case 0x91: case 0x92: case 0x93:
            case 0x98: case 0x99:
                return -1;
            case 0x7E:
                return (vex.p == VEX_P_F3) ? reg : -1;
            case 0x11: case 0x13: case 0x17: case 0x29:
            case 0x2B: case 0x7F: case 0xD6: case 0xE7:
                return (mod == 3) ? rm : -1;
            case 0x71: case 0x72: case 0x73:
                return vex.v;
            default:
                return reg;
        }
    }
    if(vex.m == VEX_M_0F38) {
        switch(opcode) {
            case 0x0E: case 0x0F: case 0x17:
            case 0x2E: case 0x2F: case 0x8E:
            case 0xF2: case 0xF3: case 0xF5: case 0xF6: case 0xF7:
                return -1;
            default:
                return reg;
        }
    }
    if(vex.m == VEX_M_0F3A) {
        switch(opcode) {
            case 0x14: case 0x15: case 0x16: case 0x17:
            case 0x30: case 0x31: case 0x32: case 0x33:
            case 0x61: case 0x63:
            case 0xF0:
                return -1;
            case 0x60: case 0x62:
                return 0;
            case 0x19: case 0x1D: case 0x39:
                return (mod == 3) ? rm : -1;
            default:
                return reg;
        }
    }
    return -1;
}

#endif // _X64RUN_AVX_EVEX_H
