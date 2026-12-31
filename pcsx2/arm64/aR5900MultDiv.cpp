// SPDX-FileCopyrightText: 2026 isztld <https://isztld.com/>
// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

// ARM64 EE (R5900) recompiler — multiply/divide codegen (Phase 3.5).
//
// Generates ARM64 for the R5900 multiply and divide opcodes:
//   MULT/MULTU    — 32×32→64-bit multiply (HI/LO; also Rd=LO when rd!=0)
//   DIV/DIVU      — 32-bit divide (quotient in LO, remainder in HI)
//   MULT1/MULTU1  — second-pipeline multiply (HI1/LO1; MMI group)
//   DIV1/DIVU1    — second-pipeline divide  (HI1/LO1; MMI group)
//
// Semantics are matched 1:1 against the interpreter (R5900OpcodeImpl.cpp /
// MMI.cpp). Note the R5900 has NO DMULT/DMULTU/DDIV/DDIVU — those are not EE
// instructions (they trap as reserved), so they are intentionally absent.
//
// No register allocator yet — every source GPR is read from cpuRegs in memory
// (via RESTATEPTR = &cpuRegs) and the HI/LO results are written straight back.
// Because the source GPRs are never modified, we freely reload them instead of
// keeping more than two values live.
//
// Register discipline (see arm64-port/CONVENTIONS.md + AsmHelpers): only x17
// (RSCRATCHADDR) is removed from VIXL's scratch list in armStartBlock, so it is
// the safe manual scratch. x16 (RXVIXLSCRATCH) doubles as VIXL's macro temp —
// it must never hold a live value across a macro that materialises an immediate.
// This code avoids that entirely: the only immediates used are encodable
// (cmp #0, mov #1, mov #-1), so no temp is ever allocated.

#include "aR5900.h"

#include "R5900.h"

#include <cstddef>

namespace a64 = vixl::aarch64;

// Two scratch registers. RSCRATCH (x17) is the safe manual scratch; RSCRATCH2
// (x16) is used only as a plain operand register for reg-reg ALU ops here.
static const a64::Register RSCRATCH = RSCRATCHADDR;
static const a64::Register RSCRATCHW = RSCRATCHADDR.W();
static const a64::Register RSCRATCH2 = RXVIXLSCRATCH;
static const a64::Register RSCRATCH2W = RXVIXLSCRATCH.W();

// HI/LO live at GPR indices 32/33 (each GPR_reg is 128 bits). The "pipeline 1"
// results (MULT1/DIV1 family) target the upper doubleword, i.e. +8 bytes.
static constexpr u32 EE_HI_OFFSET = 32u * 16u;       // HI.UD[0]  (512)
static constexpr u32 EE_LO_OFFSET = 33u * 16u;       // LO.UD[0]  (528)
static constexpr u32 EE_HI1_OFFSET = EE_HI_OFFSET + 8u; // HI.UD[1] (520)
static constexpr u32 EE_LO1_OFFSET = EE_LO_OFFSET + 8u; // LO.UD[1] (536)

// ------------------------------------------------------------------------
// Shared 32×32→64 multiply.
//   LO = (s32)(product & 0xffffffff)   (sign-extended to 64, even for MULTU)
//   HI = (s32)(product >> 32)          (sign-extended to 64)
//   if rd != 0: GPR[rd].UD[0] = LO     (R5900 3-operand form)
// ------------------------------------------------------------------------
static void emitMult(bool sign, u32 rd, u32 rs, u32 rt, u32 lo_off, u32 hi_off)
{
	if (rs == 0 || rt == 0)
	{
		armAsm->Str(a64::xzr, a64::MemOperand(RESTATEPTR, lo_off));
		armAsm->Str(a64::xzr, a64::MemOperand(RESTATEPTR, hi_off));
		if (rd != 0)
			armAsm->Str(a64::xzr, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rd)));
		return;
	}

	armAsm->Ldr(RSCRATCHW, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rs)));
	if (rs == rt)
	{
		if (sign)
			armAsm->Smull(RSCRATCH, RSCRATCHW, RSCRATCHW);
		else
			armAsm->Umull(RSCRATCH, RSCRATCHW, RSCRATCHW);
	}
	else
	{
		armAsm->Ldr(RSCRATCH2W, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt)));
		if (sign)
			armAsm->Smull(RSCRATCH, RSCRATCHW, RSCRATCH2W);
		else
			armAsm->Umull(RSCRATCH, RSCRATCHW, RSCRATCH2W);
	}

	// LO = sign-extended low 32 bits of the product.
	armAsm->Sxtw(RSCRATCH2, RSCRATCHW);
	armAsm->Str(RSCRATCH2, a64::MemOperand(RESTATEPTR, lo_off));
	if (rd != 0)
		armAsm->Str(RSCRATCH2, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rd)));

	// HI = sign-extended high 32 bits. asr #32 leaves bits 63:32 in 31:0 and
	// sign-extends from bit 63 (== bit 31 of the high word), matching (s32).
	armAsm->Asr(RSCRATCH, RSCRATCH, 32);
	armAsm->Str(RSCRATCH, a64::MemOperand(RESTATEPTR, hi_off));
}

// ------------------------------------------------------------------------
// Shared signed 32-bit divide.
//   LO = rs / rt, HI = rs % rt (both sign-extended to 64).
// ARM SDIV reproduces the EE's overflow quirk for free: 0x80000000 / -1 yields
// 0x80000000, and the remainder works out to 0. Only the divide-by-zero case
// needs a fixup: LO = (rs < 0) ? 1 : -1, HI = rs (HI already equals rs there,
// since SDIV yields 0 so remainder = rs - 0 = rs).
// ------------------------------------------------------------------------
static void emitDivS(u32 rs, u32 rt, u32 lo_off, u32 hi_off)
{
	armAsm->Ldr(RWARG1, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rs))); // dividend
	armAsm->Ldr(RWARG2, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt))); // divisor

	armAsm->Sdiv(RSCRATCHW, RWARG1, RWARG2);                 // quotient (÷0 -> 0)
	armAsm->Msub(RSCRATCH2W, RSCRATCHW, RWARG2, RWARG1);     // remainder (÷0 -> dividend)
	armAsm->Sxtw(RSCRATCH2, RSCRATCH2W);
	armAsm->Str(RSCRATCH2, a64::MemOperand(RESTATEPTR, hi_off));

	// Branchless ÷0 fixup (frees A73 L1 BTB slot): dividend < 0 ? +1 : -1.
	armAsm->Mov(RSCRATCH2W, 1);
	armAsm->Cmp(RWARG1, 0);
	armAsm->Csneg(RSCRATCH2W, RSCRATCH2W, RSCRATCH2W, a64::lt);
	armAsm->Cmp(RWARG2, 0);
	armAsm->Csel(RSCRATCHW, RSCRATCH2W, RSCRATCHW, a64::eq);
	armAsm->Sxtw(RSCRATCH, RSCRATCHW);
	armAsm->Str(RSCRATCH, a64::MemOperand(RESTATEPTR, lo_off));
}

// ------------------------------------------------------------------------
// Shared unsigned 32-bit divide.
//   LO = (s32)(rs / rt), HI = (s32)(rs % rt)  (note: sign-extended to 64).
// Divide-by-zero: LO = -1 (full 64-bit), HI = rs (sign-extended).
// ------------------------------------------------------------------------
static void emitDivU(u32 rs, u32 rt, u32 lo_off, u32 hi_off)
{
	armAsm->Ldr(RWARG1, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rs))); // dividend
	armAsm->Ldr(RWARG2, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt))); // divisor

	armAsm->Udiv(RSCRATCHW, RWARG1, RWARG2);                 // quotient (÷0 -> 0)
	armAsm->Msub(RSCRATCH2W, RSCRATCHW, RWARG2, RWARG1);     // remainder (÷0 -> dividend)
	armAsm->Sxtw(RSCRATCH2, RSCRATCH2W);
	armAsm->Str(RSCRATCH2, a64::MemOperand(RESTATEPTR, hi_off));

	// Branchless single LO store with ÷0 fixup (Opt #30).
	armAsm->Sxtw(RSCRATCH, RSCRATCHW);
	armAsm->Mov(RSCRATCH2, 0xFFFFFFFFFFFFFFFFull);
	armAsm->Cmp(RWARG2, 0);
	armAsm->Csel(RSCRATCH, RSCRATCH2, RSCRATCH, a64::eq);
	armAsm->Str(RSCRATCH, a64::MemOperand(RESTATEPTR, lo_off));
}

// ------------------------------------------------------------------------
// SPECIAL group: MULT/MULTU (funct 0x18/0x19), DIV/DIVU (0x1A/0x1B).
// ------------------------------------------------------------------------
void armEmitMULT(u32 rd, u32 rs, u32 rt) { emitMult(true, rd, rs, rt, EE_LO_OFFSET, EE_HI_OFFSET); }
void armEmitMULTU(u32 rd, u32 rs, u32 rt) { emitMult(false, rd, rs, rt, EE_LO_OFFSET, EE_HI_OFFSET); }
void armEmitDIV(u32 rs, u32 rt) { emitDivS(rs, rt, EE_LO_OFFSET, EE_HI_OFFSET); }
void armEmitDIVU(u32 rs, u32 rt) { emitDivU(rs, rt, EE_LO_OFFSET, EE_HI_OFFSET); }

// ------------------------------------------------------------------------
// MMI group: MULT1/MULTU1 (funct 0x18/0x19), DIV1/DIVU1 (0x1A/0x1B).
// Identical arithmetic, but results target the upper doubleword HI1/LO1, and
// the optional Rd write reads LO.UD[1] (== the value we store to LO1).
// ------------------------------------------------------------------------
void armEmitMULT1(u32 rd, u32 rs, u32 rt) { emitMult(true, rd, rs, rt, EE_LO1_OFFSET, EE_HI1_OFFSET); }
void armEmitMULTU1(u32 rd, u32 rs, u32 rt) { emitMult(false, rd, rs, rt, EE_LO1_OFFSET, EE_HI1_OFFSET); }
void armEmitDIV1(u32 rs, u32 rt) { emitDivS(rs, rt, EE_LO1_OFFSET, EE_HI1_OFFSET); }
void armEmitDIVU1(u32 rs, u32 rt) { emitDivU(rs, rt, EE_LO1_OFFSET, EE_HI1_OFFSET); }

// ------------------------------------------------------------------------
// Multiply-accumulate (MMI funct 0x00/0x01 MADD/MADDU, 0x20/0x21 MADD1/MADDU1).
//   acc  = (u64)LO.UL[0] | ((u64)HI.UL[0] << 32)   (low 32 of each accumulator word)
//   temp = acc + (rs * rt)        (signed for MADD/MADD1, unsigned for the U forms)
//   LO   = (s32)(temp & 0xffffffff)  (sign-extended to 64)
//   HI   = (s32)(temp >> 32)         (sign-extended to 64)
//   if rd != 0: GPR[rd].UD[0] = LO   (R5900 3-operand form)
// The two 32-bit accumulator words are added straight onto the 64-bit product
// (HI word << 32, then LO word), so `acc` never needs its own register and the op
// fits in the two manual scratch registers. Result sign-extension is identical for
// the unsigned forms (the interpreter sign-extends LO/HI regardless). The pipeline-1
// forms select the upper doubleword via lo_off/hi_off, exactly like MULT1.
// ------------------------------------------------------------------------
static void emitMadd(bool sign, u32 rd, u32 rs, u32 rt, u32 lo_off, u32 hi_off)
{
	// Load HI/LO accumulator in parallel and pack into x9 = (HI.UL[0] << 32) | LO.UL[0] (Opt #30).
	armAsm->Ldr(a64::w9, a64::MemOperand(RESTATEPTR, hi_off));
	armAsm->Ldr(RSCRATCH2W, a64::MemOperand(RESTATEPTR, lo_off));
	armAsm->Orr(a64::x9, RSCRATCH2, a64::Operand(a64::x9, a64::LSL, 32));

	if (rs == 0 || rt == 0)
	{
		armAsm->Mov(RSCRATCH, a64::x9);
	}
	else if (rs == rt)
	{
		armAsm->Ldr(RSCRATCHW, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rs)));
		if (sign)
			armAsm->Smaddl(RSCRATCH, RSCRATCHW, RSCRATCHW, a64::x9);
		else
			armAsm->Umaddl(RSCRATCH, RSCRATCHW, RSCRATCHW, a64::x9);
	}
	else
	{
		armAsm->Ldr(RSCRATCH2W, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rs)));
		armAsm->Ldr(RSCRATCHW, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt)));
		if (sign)
			armAsm->Smaddl(RSCRATCH, RSCRATCH2W, RSCRATCHW, a64::x9);
		else
			armAsm->Umaddl(RSCRATCH, RSCRATCH2W, RSCRATCHW, a64::x9);
	}

	// LO = sign-extended low 32 bits of temp; also Rd in the R5900 3-operand form.
	armAsm->Sxtw(RSCRATCH2, RSCRATCHW);
	armAsm->Str(RSCRATCH2, a64::MemOperand(RESTATEPTR, lo_off));
	if (rd != 0)
		armAsm->Str(RSCRATCH2, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rd)));

	// HI = sign-extended high 32 bits (asr #32 sign-extends from bit 63 == bit 31 hi).
	armAsm->Asr(RSCRATCH, RSCRATCH, 32);
	armAsm->Str(RSCRATCH, a64::MemOperand(RESTATEPTR, hi_off));
}

void armEmitMADD(u32 rd, u32 rs, u32 rt)   { emitMadd(true,  rd, rs, rt, EE_LO_OFFSET,  EE_HI_OFFSET); }
void armEmitMADDU(u32 rd, u32 rs, u32 rt)  { emitMadd(false, rd, rs, rt, EE_LO_OFFSET,  EE_HI_OFFSET); }
void armEmitMADD1(u32 rd, u32 rs, u32 rt)  { emitMadd(true,  rd, rs, rt, EE_LO1_OFFSET, EE_HI1_OFFSET); }
void armEmitMADDU1(u32 rd, u32 rs, u32 rt) { emitMadd(false, rd, rs, rt, EE_LO1_OFFSET, EE_HI1_OFFSET); }

// ------------------------------------------------------------------------
// Pipeline-1 HI/LO moves (MMI funct 0x10-0x13: MFHI1/MTHI1/MFLO1/MTLO1).
// Full 64-bit copies to/from the upper doubleword HI1/LO1 — mirror MFHI/MFLO/
// MTHI/MTLO (aR5900Arith.cpp) but with the +8 offsets.
// ------------------------------------------------------------------------
void armEmitMFHI1(u32 rd)
{
	if (rd == 0)
		return;
	armAsm->Ldr(RSCRATCH, a64::MemOperand(RESTATEPTR, EE_HI1_OFFSET));
	armAsm->Str(RSCRATCH, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rd)));
}

void armEmitMFLO1(u32 rd)
{
	if (rd == 0)
		return;
	armAsm->Ldr(RSCRATCH, a64::MemOperand(RESTATEPTR, EE_LO1_OFFSET));
	armAsm->Str(RSCRATCH, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rd)));
}

void armEmitMTHI1(u32 rs)
{
	if (rs == 0) { armAsm->Str(a64::xzr, a64::MemOperand(RESTATEPTR, EE_HI1_OFFSET)); return; }
	armAsm->Ldr(RSCRATCH, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rs)));
	armAsm->Str(RSCRATCH, a64::MemOperand(RESTATEPTR, EE_HI1_OFFSET));
}

void armEmitMTLO1(u32 rs)
{
	if (rs == 0) { armAsm->Str(a64::xzr, a64::MemOperand(RESTATEPTR, EE_LO1_OFFSET)); return; }
	armAsm->Ldr(RSCRATCH, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rs)));
	armAsm->Str(RSCRATCH, a64::MemOperand(RESTATEPTR, EE_LO1_OFFSET));
}
