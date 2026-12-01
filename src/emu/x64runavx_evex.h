// SPDX-License-Identifier: MIT
// Unified EVEX (AVX-512F/BW/DQ/VL) interpreter helpers and dispatcher.
//
// Internal linkage (header-only) so dual compilation of x64runavx.c
// (interpreter + libdynarec.a) does not produce duplicate symbols.
// Include *after* modrm.h so F8/F8S/F32S/PK are in scope.
#ifndef _X64RUN_AVX_EVEX_H
#define _X64RUN_AVX_EVEX_H

#ifndef TEST_INTERPRETER

// Vector length in bytes from EVEX.L'L (0->16, 1->32, 2->64).
static inline int evex_vlen(vex_t vex)
{
    return 16 << vex.ll;
}

// Compute 64-bit effective address with EVEX compressed disp8 * scale.
// Local variable must stay named `addr` for F8/F8S/F32S macros.
static uintptr_t evex_ea_scaled(x64emu_t* emu, uintptr_t* addr_p, rex_t rex, uint8_t nextop, int disp8_scale)
{
    uintptr_t addr = *addr_p;
    uint8_t mod = nextop >> 6;
    uint8_t m = nextop & 7;
    uintptr_t base;

    if(m == 4) {
        uint8_t sib = F8;
        uint8_t sibbase = sib & 7;
        if(sibbase == 5 && mod == 0)
            base = (uint64_t)(int64_t)F32S;
        else
            base = emu->regs[sibbase + (rex.b << 3)].q[0];
        base += emu->sbiidx[((sib >> 3) & 7) + (rex.x << 3)]->sq[0] << (sib >> 6);
        if(mod == 1)      base += (uintptr_t)((int64_t)F8S * disp8_scale);
        else if(mod == 2) base += (uintptr_t)(int64_t)F32S;
        base += rex.offset;
    } else if(mod == 0 && m == 5) {
        int32_t disp = F32S;
        base = (uint64_t)(int64_t)disp + addr;
    } else {
        base = emu->regs[m + (rex.b << 3)].q[0];
        if(mod == 1)      base += (uintptr_t)((int64_t)F8S * disp8_scale);
        else if(mod == 2) base += (uintptr_t)(int64_t)F32S;
        base += rex.offset;
    }
    *addr_p = addr;
    return base;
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

// Full-vector EVEX move (128/256/512-bit) for:
//   vmovdqa32/64 (66 0F 6F/7F), vmovdqu32/64 (F3 0F 6F/7F), vmovdqu8/16 (F2 0F 6F/7F),
//   vmovups/aps  (0F 10/11, 28/29 W0), vmovupd/apd (66 0F 10/11, 28/29 W1).
static uintptr_t evex_do_mov(x64emu_t* emu, vex_t vex, uintptr_t addr, int store, int esz)
{
    uint8_t nextop, mod;
    int reg, rm, is_reg, vlen, nelem;
    uint64_t buf[8] = {0};

    // Full-vector moves do not support broadcast (b=1), addr-size override, or non-zero vvvv.
    if(vex.evex_b || vex.rex.is67 || vex.rex.is32bits || vex.evex_v != 0)
        return 0;
    if(vex.evex_z && !vex.evex_aaa)
        return 0;

    nextop = F8;
    mod = nextop >> 6;
    reg = ((nextop >> 3) & 7) + (vex.rex.r << 3) + (vex.rprime << 4);
    is_reg = (mod == 3);
    // In register form EVEX.X extends ModRM.rm to 5 bits.
    rm = (nextop & 7) + (vex.rex.b << 3) + (is_reg ? (vex.rex.x << 4) : 0);
    if(reg > 31 || (is_reg && rm > 31))
        return 0;
    if(vex.evex_z && !is_reg && store)
        return 0;

    vlen = evex_vlen(vex);
    nelem = vlen / esz;

    if(!store) {
        if(is_reg) {
            getZMM(emu, rm, buf);
        } else {
            uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, vlen);
            memcpy(buf, (const void*)ea, vlen);
        }
        evex_write_reg(emu, reg, buf, vlen, esz, vex.evex_aaa, vex.evex_z);
    } else {
        getZMM(emu, reg, buf);
        if(is_reg) {
            evex_write_reg(emu, rm, buf, vlen, esz, vex.evex_aaa, vex.evex_z);
        } else {
            uintptr_t ea = evex_ea_scaled(emu, &addr, vex.rex, nextop, vlen);
            if(vex.evex_aaa) {
                uint64_t msk = emu->kreg[vex.evex_aaa];
                for(int e = 0; e < nelem; ++e) {
                    if((msk >> e) & 1)
                        memcpy((uint8_t*)ea + e * esz, (const uint8_t*)buf + e * esz, esz);
                }
            } else {
                memcpy((void*)ea, buf, vlen);
            }
        }
    }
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

// Central EVEX dispatcher called from RunAVX() when vex.evex == 1.
// Sets *handled = 1 if this dispatcher owns the opcode (in which case return 0
// means invalid/#UD encoding). Sets *handled = 0 if the opcode is not yet in
// RunEVEX and the caller should decide whether legacy VEX fallback is legal.
static uintptr_t RunEVEX(x64emu_t* emu, vex_t vex, uintptr_t addr, int* handled)
{
    uint8_t opcode = PK(0);
    *handled = 0;

    if(vex.m == VEX_M_0F) {
        switch(opcode) {
            case 0x10:  // VMOVUPS (NP.W0) / VMOVUPD (66.W1) load
            case 0x11:  // VMOVUPS (NP.W0) / VMOVUPD (66.W1) store
            case 0x28:  // VMOVAPS (NP.W0) / VMOVAPD (66.W1) load
            case 0x29:  // VMOVAPS (NP.W0) / VMOVAPD (66.W1) store
                if(vex.p == VEX_P_NONE && !vex.rex.w) {
                    *handled = 1;
                    return evex_do_mov(emu, vex, addr + 1, (opcode == 0x11 || opcode == 0x29), 4);
                }
                if(vex.p == VEX_P_66 && vex.rex.w) {
                    *handled = 1;
                    return evex_do_mov(emu, vex, addr + 1, (opcode == 0x11 || opcode == 0x29), 8);
                }
                break;

            case 0x6F:  // VMOVDQA32/64 (66), VMOVDQU32/64 (F3), VMOVDQU8/16 (F2) load
            case 0x7F:  // VMOVDQA32/64 (66), VMOVDQU32/64 (F3), VMOVDQU8/16 (F2) store
                if(vex.p == VEX_P_66 || vex.p == VEX_P_F3) {
                    *handled = 1;
                    return evex_do_mov(emu, vex, addr + 1, (opcode == 0x7F), vex.rex.w ? 8 : 4);
                }
                if(vex.p == VEX_P_F2) {
                    *handled = 1;
                    return evex_do_mov(emu, vex, addr + 1, (opcode == 0x7F), vex.rex.w ? 2 : 1);
                }
                break;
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
            case 0x50: case 0xD7:
                return -1;
            case 0x7E:
                // 66 0F 7E = VMOVD/Q r/m, xmm (writes GPR/mem); F3 0F 7E = VMOVQ xmm, xmm/m64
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
            case 0x14: case 0x15: case 0x16: case 0x17: case 0xF0:
                return -1;
            case 0x19: case 0x39:
                return (mod == 3) ? rm : -1;
            default:
                return reg;
        }
    }
    return -1;
}

#endif // TEST_INTERPRETER
#endif // _X64RUN_AVX_EVEX_H
