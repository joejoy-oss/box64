// SPDX-License-Identifier: MIT
// AVX-512 opmask (k0..k7) register instructions for the C interpreter.
//
// Opmask instructions use plain VEX encodings (C5/C4) spread across several
// (map, pp) buckets, so they are dispatched centrally from RunAVX().
//
// Encoding notes verified against real AVX-512 hardware (Intel SDM Vol. 2):
//  * VEX.L constraints differ by instruction:
//        L must be 0 : kmov (90..93), knot (44), ktest/kortest (98/99),
//                      kshift (0F3A 30..33)
//        L ignored   : kand/kandn/kor/kxor/kxnor (41/42/45/46/47), kadd (4A)
//        L must be 1 : kunpck (4B)
//  * Element size is encoded in (pp, W), not VEX.L, and differs between
//    k<->k/mem (90/91) and k<->GPR (92/93):
//        90/91 (k,k / m,k) : w=(pp0,W0) b=(pp1,W0) d=(pp1,W1) q=(pp0,W1)
//        92/93 (k,GPR)     : w=(pp0,W0) b=(pp1,W0) d=(pp3,W0) q=(pp3,W1)
//  * ktest  : CF=((b & ~a) == 0), ZF=((a & b) == 0)  [a=ModRM.reg, b=ModRM.rm]
//    kortest: CF=((a | b) == all1), ZF=((a | b) == 0)
//  * kandn computes (~src1) & src2 where src1 is vvvv and src2 is ModRM.rm.
//  * kunpck packs the low half of ModRM.rm into the low half of dest and the
//    low half of vvvv into the high half of dest, zero-extending above dest width.
//  * k0 is writable like k1..k7 by opmask instructions (k0 only means "unmasked"
//    when referenced as an EVEX.aaa selector).
#ifndef _X64RUN_AVX_KREG_H
#define _X64RUN_AVX_KREG_H

#ifndef TEST_INTERPRETER

// Element size in bytes for k<->k / k<->mem (90/91) and logic/test ops.
// Note: kunpck (0x4B) uses its own (pp, W) mapping handled at the call site.
static int ksz_kk(uint16_t p, int w)
{
    switch(p) {
        case 0: return w ? 8 : 2;    // q / w
        case 1: return w ? 4 : 1;    // d / b
        default: return 0;
    }
}

// Element size in bytes for k<->GPR forms (opcodes 92/93).
static int ksz_kgpr(uint16_t p, int w)
{
    switch(p) {
        case 0: return w ? 0 : 2;    // w only
        case 1: return w ? 0 : 1;    // b only
        case 3: return w ? 8 : 4;    // q / d (F2 prefix)
        default: return 0;
    }
}

// Width mask for a k register of element size `sz` bytes (k0..k7 are 64-bit slots).
static inline uint64_t kwidth_mask(int sz)
{
    return (sz >= 8) ? ~0ULL : ((1ULL << (sz * 8)) - 1);
}

static inline uint64_t kget(x64emu_t* emu, int k, int sz)
{
    return emu->kreg[k & 7] & kwidth_mask(sz);
}

static inline void kset(x64emu_t* emu, int k, int sz, uint64_t v)
{
    emu->kreg[k & 7] = v & kwidth_mask(sz);
}

static inline uint64_t kmem_load(uintptr_t ea, int sz)
{
    switch(sz) {
        case 1: return *(uint8_t*)ea;
        case 2: return *(uint16_t*)ea;
        case 4: return *(uint32_t*)ea;
        default: return *(uint64_t*)ea;
    }
}

static inline void kmem_store(uintptr_t ea, int sz, uint64_t v)
{
    switch(sz) {
        case 1: *(uint8_t*)ea = (uint8_t)v; break;
        case 2: *(uint16_t*)ea = (uint16_t)v; break;
        case 4: *(uint32_t*)ea = (uint32_t)v; break;
        default: *(uint64_t*)ea = v; break;
    }
}

// Returns non-zero if (map, pp, opcode) belongs to the opmask instruction family.
static inline int is_kreg_opcode(uint16_t map, uint16_t pp, uint8_t opcode)
{
    if(map == VEX_M_0F) {
        if(pp != VEX_P_NONE && pp != VEX_P_66 && pp != VEX_P_F2)
            return 0;
        switch(opcode) {
            case 0x90: case 0x91: case 0x92: case 0x93:
            case 0x41: case 0x42: case 0x44: case 0x45: case 0x46: case 0x47:
            case 0x4A: case 0x4B: case 0x98: case 0x99:
                return 1;
        }
        return 0;
    }
    if(map == VEX_M_0F3A) {
        // kshift{l,r}{w,b,d,q}: 30/31 (right), 32/33 (left), pp 66/F3.
        if(pp != VEX_P_66 && pp != VEX_P_F3)
            return 0;
        if(opcode >= 0x30 && opcode <= 0x33)
            return 1;
        return 0;
    }
    return 0;
}

// Executes one opmask instruction. `addr` points at the opcode byte.
// Returns the next instruction address, or 0 for an invalid/unimplemented encoding.
static uintptr_t RunAVX_KReg(x64emu_t* emu, vex_t vex, uintptr_t addr)
{
    uint8_t opcode = PK(0);
    uint8_t nextop;
    int ksz, is_reg, kd, ks, rm;
    uint64_t a, b, r;

    addr++;
    if(vex.m == VEX_M_0F3A) {                       // kshift{l,r}{b,w,d,q}
        int left  = (opcode & 2) != 0;
        int wide  = vex.rex.w;
        // 30/32 are the b/w pair (W0=b, W1=w); 31/33 are the d/q pair (W0=d, W1=q).
        int dq_pair = (opcode & 1) != 0;
        int bytes = dq_pair ? (wide ? 8 : 4) : (wide ? 2 : 1);
        if(vex.l) return 0;                         // kshift requires L=0
        nextop = F8;
        kd = ((nextop >> 3) & 7) + (vex.rex.r << 3);
        ks = (nextop & 7) + (vex.rex.b << 3);
        int cnt = F8;
        if(kd > 7 || ks > 7) return 0;
        uint64_t v = kget(emu, ks, bytes);
        int bits = bytes * 8;
        if(cnt >= bits) v = 0;
        else if(left)   v = (v << cnt) & kwidth_mask(bytes);
        else            v = (v >> cnt);
        kset(emu, kd, bytes, v);
        return addr;
    }

    if(opcode >= 0x90 && opcode <= 0x93) {           // kmov family
        ksz = (opcode < 0x92) ? ksz_kk(vex.p, vex.rex.w)
                              : ksz_kgpr(vex.p, vex.rex.w);
        if(!ksz || vex.l) return 0;                 // kmov requires L=0
        nextop = F8;
        is_reg = ((nextop >> 6) == 3);
        // ModRM.reg is a k register for 90/91/92, but a GPR for 93 (where k is ModRM.rm).
        kd = ((nextop >> 3) & 7) + (vex.rex.r << 3);
        rm = (nextop & 7) + (vex.rex.b << 3);

        if(opcode == 0x93) {                        // kmov r/m(GPR), k
            int gpr = kd;
            int ksrc = rm;
            if(ksrc > 7) return 0;
            a = kget(emu, ksrc, ksz);
            if(is_reg) {
                // 32-bit/16-bit/8-bit GPR destination zero-extends to 64 bits.
                if(ksz == 8) emu->regs[gpr & 15].q[0] = a;
                else         emu->regs[gpr & 15].q[0] = (uint32_t)a;
            } else {
                kmem_store((uintptr_t)GetECommon(emu, &addr, vex.rex, nextop & 0xC7, 0), ksz, a);
            }
            return addr;
        }
        if(kd > 7) return 0;

        if(opcode == 0x90) {                        // kmov k, k/m
            if(is_reg) {
                if(rm > 7) return 0;
                a = kget(emu, rm, ksz);
            } else {
                a = kmem_load((uintptr_t)GetECommon(emu, &addr, vex.rex, nextop & 0xC7, 0), ksz);
            }
            kset(emu, kd, ksz, a);
            return addr;
        }
        if(opcode == 0x91) {                        // kmov m, k
            if(is_reg) return 0;
            kmem_store((uintptr_t)GetECommon(emu, &addr, vex.rex, nextop & 0xC7, 0), ksz,
                       kget(emu, kd, ksz));
            return addr;
        }
        if(opcode == 0x92) {                        // kmov k, r/m(GPR)
            if(is_reg) {
                a = emu->regs[rm & 15].q[0];
            } else {
                uintptr_t ea = (uintptr_t)GetECommon(emu, &addr, vex.rex, nextop & 0xC7, 0);
                a = (ksz == 4) ? *(uint32_t*)ea : *(uint64_t*)ea;
            }
            kset(emu, kd, ksz, a);
            return addr;
        }
        return 0;
    }

    // knot / ktest / kortest require L=0; binary logic ops and kadd ignore L.
    ksz = ksz_kk(vex.p, vex.rex.w);
    int l_sensitive = (opcode == 0x44 || opcode == 0x98 || opcode == 0x99);
    if(!ksz || (l_sensitive && vex.l)) return 0;
    nextop = F8;
    kd = ((nextop >> 3) & 7) + (vex.rex.r << 3);
    ks = (nextop & 7) + (vex.rex.b << 3);
    if(kd > 7 || ks > 7) return 0;

    if(opcode == 0x44) {                            // knot: kd = ~ks
        kset(emu, kd, ksz, ~kget(emu, ks, ksz));
        return addr;
    }
    if(opcode == 0x98 || opcode == 0x99) {          // kortest / ktest
        a = kget(emu, kd, ksz);
        b = kget(emu, ks, ksz);
        // Drop any pending deferred flag state before writing CF/ZF directly.
        RESET_FLAGS(emu);
        CLEAR_FLAG(F_OF); CLEAR_FLAG(F_SF); CLEAR_FLAG(F_AF); CLEAR_FLAG(F_PF);
        if(opcode == 0x99) {
            // ktest: CF = ((src2 & ~src1) == 0), ZF = ((src1 & src2) == 0)
            CONDITIONAL_SET_FLAG((b & ~a) == 0, F_CF);
            CONDITIONAL_SET_FLAG((a & b) == 0, F_ZF);
        } else {
            // kortest: CF = ((src1 | src2) == all1), ZF = ((src1 | src2) == 0)
            uint64_t o = a | b;
            CONDITIONAL_SET_FLAG(o == kwidth_mask(ksz), F_CF);
            CONDITIONAL_SET_FLAG(o == 0, F_ZF);
        }
        return addr;
    }

    // Binary opmask operations: vvvv is src1, ModRM.rm is src2.
    // kunpck (0x4B) requires L=1 and uses its own (pp, W) table:
    //   pp=00,W=0 -> wd (16->32), pp=00,W=1 -> dq (32->64), pp=01,W=0 -> bw (8->16).
    int kunpck_half = 0;
    if(opcode == 0x4B) {
        if(!vex.l) return 0;
        if(vex.p == VEX_P_NONE)                  { kunpck_half = vex.rex.w ? 32 : 16; }
        else if(vex.p == VEX_P_66 && !vex.rex.w) { kunpck_half = 8; }
        else return 0;
        ksz = kunpck_half * 2 / 8;
    }
    if(vex.v > 7) return 0;
    int src_sz = (opcode == 0x4B) ? (kunpck_half / 8) : ksz;
    a = kget(emu, vex.v, src_sz);
    b = kget(emu, ks, src_sz);
    switch(opcode) {
        case 0x41: r = a & b; break;
        case 0x42: r = (~a) & b; break;             // kandn
        case 0x45: r = a | b; break;
        case 0x46: r = ~(a ^ b); break;
        case 0x47: r = a ^ b; break;
        case 0x4A: r = (a + b) & kwidth_mask(ksz); break;
        case 0x4B: {                                // kunpck
            uint64_t hm = (1ULL << kunpck_half) - 1;
            r = (b & hm) | ((a & hm) << kunpck_half);   // low=rm, high=vvvv
            break;
        }
        default: return 0;
    }
    kset(emu, kd, ksz, r);
    return addr;
}

#endif // TEST_INTERPRETER
#endif // _X64RUN_AVX_KREG_H
