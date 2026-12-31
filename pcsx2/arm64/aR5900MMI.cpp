// SPDX-FileCopyrightText: 2026 isztld <https://isztld.com/>
// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

// ARM64 EE (R5900) recompiler — MMI 128-bit SIMD codegen (Phase 5.4).
//
// The R5900's MMI group operates on the full 128-bit GPRs as packed vectors of
// bytes / halfwords / words / doublewords. These map almost one-for-one onto
// ARM64 NEON, so each generator loads GPR[rs]/GPR[rt] into scratch q-registers,
// runs a single NEON instruction, and stores the q-register back to GPR[rd].
//
// Guest GPRs are stored little-endian in cpuRegs, so a NEON 128-bit load places
// guest element 0 (UL[0]/US[0]/UC[0]/UD[0]) into NEON lane 0 — the lane ordering
// matches the interpreter's index ordering exactly (no shuffling needed).
//
// Ground truth is pcsx2/MMI.cpp (the interpreter). Each mapping below is chosen
// to reproduce that behaviour bit-for-bit:
//   PADD*/PSUB*       -> Add / Sub            (wrapping element add/subtract)
//   PADDS*/PSUBS*     -> Sqadd / Sqsub        (signed saturating)
//   PADDU*/PSUBU*     -> Uqadd / Uqsub        (unsigned saturating)
//   PCGT*             -> Cmgt (signed)        (Rs > Rt -> all-ones mask)
//   PCEQ*             -> Cmeq                 (Rs == Rt -> all-ones mask)
//   PMAX*/PMIN*       -> Smax / Smin          (signed)
//   PABSW/PABSH       -> Sqabs               (saturating abs: 0x8000.. -> 0x7FFF..)
//   PAND/POR/PXOR     -> And / Orr / Eor
//   PNOR              -> Orr then Not
//   PEXTL*/PEXTU*     -> Zip1 / Zip2 (rt,rs)  (interleave low/high halves)
//   PPAC*             -> Uzp1 (rt,rs)         (pack: keep even-indexed elements)
//   PCPYLD            -> Zip1 .2D (rt,rs)     (Rd = Rs.lo : Rt.lo)
//   PCPYUD            -> Zip2 .2D (rs,rt)     (Rd = Rt.hi : Rs.hi)
//   PCPYH             -> broadcast US[0]/US[4] into the low/high doublewords
//
// Operand order matters for the non-commutative ops: the pack/interleave/PCPYLD
// generators feed (rt, rs) into the NEON op because the interpreter takes Rt as
// the low/even source. $zero destination writes are discarded.

#include "aR5900.h"

#include "R5900.h"

namespace a64 = vixl::aarch64;

// Scratch q-registers (caller-saved NEON, not held across any external call):
//   VS = GPR[rs], VT = GPR[rt], VD = result.  Same physical regs as the shared
//   RQSCRATCH/RQSCRATCH2/RQSCRATCH3 (q30/q31/q29).
static const a64::VRegister VS = a64::VRegister(30, 128);
static const a64::VRegister VT = a64::VRegister(31, 128);
static const a64::VRegister VD = a64::VRegister(29, 128);

static void loadQ(const a64::VRegister& v, u32 n)
{
	armAsm->Ldr(v.Q(), a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(n)));
}

static void storeQ(const a64::VRegister& v, u32 n)
{
	armAsm->Str(v.Q(), a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(n)));
}

// Binary op with the interpreter's natural (rs, rt) operand order:
//   GPR[rd] = OP(GPR[rs], GPR[rt])   over the lanes given by VIEW.
#define MMI_3OP(NAME, OP, VIEW)                                  \
	void armEmit##NAME(u32 rd, u32 rs, u32 rt)                   \
	{                                                           \
		if (rd == 0)                                            \
			return;                                             \
		loadQ(VS, rs);                                          \
		loadQ(VT, rt);                                          \
		armAsm->OP(VD.VIEW(), VS.VIEW(), VT.VIEW());            \
		storeQ(VD, rd);                                         \
	}

// Binary op with swapped (rt, rs) operand order — for the pack/interleave ops
// where the interpreter uses Rt as the low/even source operand.
#define MMI_3OP_TS(NAME, OP, VIEW)                               \
	void armEmit##NAME(u32 rd, u32 rs, u32 rt)                   \
	{                                                           \
		if (rd == 0)                                            \
			return;                                             \
		loadQ(VS, rs);                                          \
		loadQ(VT, rt);                                          \
		armAsm->OP(VD.VIEW(), VT.VIEW(), VS.VIEW());            \
		storeQ(VD, rd);                                         \
	}

// --- Parallel add / subtract (wrapping) -------------------------------------
MMI_3OP(PADDW, Add, V4S)
MMI_3OP(PADDH, Add, V8H)
MMI_3OP(PADDB, Add, V16B)
MMI_3OP(PSUBW, Sub, V4S)
MMI_3OP(PSUBH, Sub, V8H)
MMI_3OP(PSUBB, Sub, V16B)

// --- Parallel add / subtract with signed saturation -------------------------
MMI_3OP(PADDSW, Sqadd, V4S)
MMI_3OP(PADDSH, Sqadd, V8H)
MMI_3OP(PADDSB, Sqadd, V16B)
MMI_3OP(PSUBSW, Sqsub, V4S)
MMI_3OP(PSUBSH, Sqsub, V8H)
MMI_3OP(PSUBSB, Sqsub, V16B)

// --- Parallel add / subtract with unsigned saturation -----------------------
MMI_3OP(PADDUW, Uqadd, V4S)
MMI_3OP(PADDUH, Uqadd, V8H)
MMI_3OP(PADDUB, Uqadd, V16B)
MMI_3OP(PSUBUW, Uqsub, V4S)
MMI_3OP(PSUBUH, Uqsub, V8H)
MMI_3OP(PSUBUB, Uqsub, V16B)

// --- Parallel compares (produce an all-ones / all-zeros mask per lane) -------
MMI_3OP(PCGTW, Cmgt, V4S)
MMI_3OP(PCGTH, Cmgt, V8H)
MMI_3OP(PCGTB, Cmgt, V16B)
MMI_3OP(PCEQW, Cmeq, V4S)
MMI_3OP(PCEQH, Cmeq, V8H)
MMI_3OP(PCEQB, Cmeq, V16B)

// --- Parallel signed min / max ----------------------------------------------
MMI_3OP(PMAXW, Smax, V4S)
MMI_3OP(PMAXH, Smax, V8H)
MMI_3OP(PMINW, Smin, V4S)
MMI_3OP(PMINH, Smin, V8H)

// --- Parallel bitwise logic -------------------------------------------------
MMI_3OP(PAND, And, V16B)
MMI_3OP(POR, Orr, V16B)
MMI_3OP(PXOR, Eor, V16B)

void armEmitPNOR(u32 rd, u32 rs, u32 rt)
{
	if (rd == 0)
		return;
	loadQ(VS, rs);
	loadQ(VT, rt);
	armAsm->Orr(VD.V16B(), VS.V16B(), VT.V16B());
	armAsm->Not(VD.V16B(), VD.V16B());
	storeQ(VD, rd);
}

// --- Interleave (extend) low / high halves ----------------------------------
// PEXTL* interleaves the low halves of Rt (even output lanes) and Rs (odd);
// PEXTU* does the same for the high halves. Rt is the first NEON operand.
MMI_3OP_TS(PEXTLW, Zip1, V4S)
MMI_3OP_TS(PEXTLH, Zip1, V8H)
MMI_3OP_TS(PEXTLB, Zip1, V16B)
MMI_3OP_TS(PEXTUW, Zip2, V4S)
MMI_3OP_TS(PEXTUH, Zip2, V8H)
MMI_3OP_TS(PEXTUB, Zip2, V16B)

// --- Pack (keep even-indexed elements of Rt then Rs) ------------------------
MMI_3OP_TS(PPACW, Uzp1, V4S)
MMI_3OP_TS(PPACH, Uzp1, V8H)
MMI_3OP_TS(PPACB, Uzp1, V16B)

// --- Doubleword copy combines ------------------------------------------------
// PCPYLD: Rd = { Rt.UD[0], Rs.UD[0] }  -> Zip1.2D(Rt, Rs)
// PCPYUD: Rd = { Rs.UD[1], Rt.UD[1] }  -> Zip2.2D(Rs, Rt)
MMI_3OP_TS(PCPYLD, Zip1, V2D)
MMI_3OP(PCPYUD, Zip2, V2D)

// --- Parallel saturating absolute value (Rt only) ---------------------------
void armEmitPABSW(u32 rd, u32 rt)
{
	if (rd == 0)
		return;
	loadQ(VT, rt);
	armAsm->Sqabs(VD.V4S(), VT.V4S()); // 0x80000000 -> 0x7FFFFFFF, matching the clamp
	storeQ(VD, rd);
}

void armEmitPABSH(u32 rd, u32 rt)
{
	if (rd == 0)
		return;
	loadQ(VT, rt);
	armAsm->Sqabs(VD.V8H(), VT.V8H()); // 0x8000 -> 0x7FFF
	storeQ(VD, rd);
}

// --- PCPYH: broadcast Rt.US[0] into the low doubleword, Rt.US[4] into the high.
void armEmitPCPYH(u32 rd, u32 rt)
{
	if (rd == 0)
		return;
	loadQ(VT, rt);
	armAsm->Dup(VS.V8H(), VT.V8H(), 0); // all 8 halfwords = US[0]
	armAsm->Dup(VD.V8H(), VT.V8H(), 4); // all 8 halfwords = US[4]
	armAsm->Ins(VD.V2D(), 0, VS.V2D(), 0); // low doubleword <- US[0]x4; high stays US[4]x4
	storeQ(VD, rd);
}

// =============================================================================
// Parallel shifts by immediate (Phase 5.4 continuation)
// =============================================================================
// Each lane is shifted independently by the same immediate amount `sa`.
// ARM64 NEON provides single-instruction forms for all three shift types:
//   Shl  — shift left (zero-extend out bits)
//   Ushr — unsigned/logical shift right (zero-fill from the left)
//   Sshr — signed/arithmetic shift right (sign-extend from the left)
//
// The guest GPRs are little-endian, so NEON lane 0 holds guest element 0 —
// the lane indexing matches the interpreter's element indexing exactly.

// --- PSLLH/PSLLW: parallel logical shift left by `sa` ------------------------
void armEmitPSLLH(u32 rd, u32 rt, u32 sa)
{
	if (rd == 0)
		return;
	loadQ(VT, rt);
	u32 shift = sa & 0x0F;
	if (shift == 0) {
		armAsm->Mov(VD.V16B(), VT.V16B()); // no-op shift, just copy
	} else {
		armAsm->Shl(VD.V8H(), VT.V8H(), shift); // 16-bit lanes
	}
	storeQ(VD, rd);
}

void armEmitPSLLW(u32 rd, u32 rt, u32 sa)
{
	if (rd == 0)
		return;
	loadQ(VT, rt);
	u32 shift = sa & 0x1F;
	if (shift == 0) {
		armAsm->Mov(VD.V16B(), VT.V16B()); // no-op shift, just copy
	} else {
		armAsm->Shl(VD.V4S(), VT.V4S(), shift); // 32-bit lanes
	}
	storeQ(VD, rd);
}

// --- PSRLH/PSRLW: parallel logical (unsigned) shift right by `sa` ------------
void armEmitPSRLH(u32 rd, u32 rt, u32 sa)
{
	if (rd == 0)
		return;
	loadQ(VT, rt);
	u32 shift = sa & 0x0F;
	if (shift == 0) {
		armAsm->Mov(VD.V16B(), VT.V16B()); // no-op shift, just copy
	} else {
		armAsm->Ushr(VD.V8H(), VT.V8H(), shift); // zero-fill from left
	}
	storeQ(VD, rd);
}

void armEmitPSRLW(u32 rd, u32 rt, u32 sa)
{
	if (rd == 0)
		return;
	loadQ(VT, rt);
	u32 shift = sa & 0x1F;
	if (shift == 0) {
		armAsm->Mov(VD.V16B(), VT.V16B()); // no-op shift, just copy
	} else {
		armAsm->Ushr(VD.V4S(), VT.V4S(), shift); // zero-fill from left
	}
	storeQ(VD, rd);
}

// --- PSRAH/PSRAW: parallel arithmetic (signed) shift right by `sa` -----------
void armEmitPSRAH(u32 rd, u32 rt, u32 sa)
{
	if (rd == 0)
		return;
	loadQ(VT, rt);
	u32 shift = sa & 0x0F;
	if (shift == 0) {
		armAsm->Mov(VD.V16B(), VT.V16B()); // no-op shift, just copy
	} else {
		armAsm->Sshr(VD.V8H(), VT.V8H(), shift); // sign-extend from left
	}
	storeQ(VD, rd);
}

void armEmitPSRAW(u32 rd, u32 rt, u32 sa)
{
	if (rd == 0)
		return;
	loadQ(VT, rt);
	u32 shift = sa & 0x1F;
	if (shift == 0) {
		armAsm->Mov(VD.V16B(), VT.V16B()); // no-op shift, just copy
	} else {
		armAsm->Sshr(VD.V4S(), VT.V4S(), shift); // sign-extend from left
	}
	storeQ(VD, rd);
}


// =============================================================================
// Parallel lane permutes (Phase 5.4 continuation)
// =============================================================================
// These rearrange the halfword/word lanes within the 128-bit GPR. They don't
// map to single NEON instructions, so we use lane-by-lane insertion (Ins).

// --- PINTH: interleave halfwords (2 NEON insns, Opt #28) ---------------------
// Output: [Rt[0], Rs[4], Rt[1], Rs[5], Rt[2], Rs[6], Rt[3], Rs[7]]
void armEmitPINTH(u32 rd, u32 rs, u32 rt)
{
	if (rd == 0)
		return;
	loadQ(VT, rt);
	loadQ(VS, rs);
	armAsm->Ext(VS.V16B(), VS.V16B(), VS.V16B(), 8);
	armAsm->Zip1(VD.V8H(), VT.V8H(), VS.V8H());
	storeQ(VD, rd);
}

// --- PINTEH: interleave even halfwords (1 NEON insn, Opt #28) ----------------
// Output: [Rt[0], Rs[0], Rt[2], Rs[2], Rt[4], Rs[4], Rt[6], Rs[6]]
void armEmitPINTEH(u32 rd, u32 rs, u32 rt)
{
	if (rd == 0)
		return;
	loadQ(VT, rt);
	loadQ(VS, rs);
	armAsm->Trn1(VD.V8H(), VT.V8H(), VS.V8H());
	storeQ(VD, rd);
}

// --- PEXEH: extract even halfwords (swap 0<->2 in each 64-bit half) ----------
// Output: [Rt[2], Rt[1], Rt[0], Rt[3], Rt[6], Rt[5], Rt[4], Rt[7]]
void armEmitPEXEH(u32 rd, u32 rt)
{
	if (rd == 0)
		return;
	loadQ(VT, rt);
	armAsm->Mov(VD.V16B(), VT.V16B());
	armAsm->Ins(VD.V8H(), 0, VT.V8H(), 2); // VD[0] = Rt[2]
	armAsm->Ins(VD.V8H(), 2, VT.V8H(), 0); // VD[2] = Rt[0]
	armAsm->Ins(VD.V8H(), 4, VT.V8H(), 6); // VD[4] = Rt[6]
	armAsm->Ins(VD.V8H(), 6, VT.V8H(), 4); // VD[6] = Rt[4]
	storeQ(VD, rd);
}

// --- PEXEW: extract even words (swap 32-bit lanes 0<->2) ---------------------
// Output: [Rt[2], Rt[1], Rt[0], Rt[3]]  (32-bit lanes)
void armEmitPEXEW(u32 rd, u32 rt)
{
	if (rd == 0)
		return;
	loadQ(VT, rt);
	armAsm->Mov(VD.V16B(), VT.V16B());
	armAsm->Ins(VD.V4S(), 0, VT.V4S(), 2); // VD[0] = Rt[2]
	armAsm->Ins(VD.V4S(), 2, VT.V4S(), 0); // VD[2] = Rt[0]
	storeQ(VD, rd);
}

// --- PREVH: reverse halfwords within each 64-bit half ------------------------
// Output: [Rt[3], Rt[2], Rt[1], Rt[0], Rt[7], Rt[6], Rt[5], Rt[4]]
void armEmitPREVH(u32 rd, u32 rt)
{
	if (rd == 0)
		return;
	loadQ(VT, rt);
	armAsm->Rev64(VD.V8H(), VT.V8H()); // Single instruction!
	storeQ(VD, rd);
}

// =============================================================================
// Remaining lane permutes (Phase 5.4 continuation)
// =============================================================================

// --- PROT3W: rotate 3 words (Rt-only, Rt = {UL[0],UL[1],UL[2],UL[3]} ) --------
// Output: [Rt[1], Rt[2], Rt[0], Rt[3]]  (32-bit lanes; lane 3 is unchanged)
void armEmitPROT3W(u32 rd, u32 rt)
{
	if (rd == 0)
		return;
	loadQ(VT, rt);
	armAsm->Ext(VD.V16B(), VT.V16B(), VT.V16B(), 4); // [Rt[1], Rt[2], Rt[3], Rt[0]]
	armAsm->Ins(VD.V4S(), 2, VT.V4S(), 0);           // [Rt[1], Rt[2], Rt[0], Rt[0]]
	armAsm->Ins(VD.V4S(), 3, VT.V4S(), 3);           // [Rt[1], Rt[2], Rt[0], Rt[3]]
	storeQ(VD, rd);
}

// --- PEXCH: extract even halfwords within each 64-bit half -------------------
// Swaps halfword pairs (1<->2) within each 64-bit half.
// Output: [Rt[0], Rt[2], Rt[1], Rt[3], Rt[4], Rt[6], Rt[5], Rt[7]]
void armEmitPEXCH(u32 rd, u32 rt)
{
	if (rd == 0)
		return;
	loadQ(VT, rt);
	armAsm->Mov(VD.V16B(), VT.V16B());
	armAsm->Ins(VD.V8H(), 1, VT.V8H(), 2); // VD[1] = Rt[2]
	armAsm->Ins(VD.V8H(), 2, VT.V8H(), 1); // VD[2] = Rt[1]
	armAsm->Ins(VD.V8H(), 5, VT.V8H(), 6); // VD[5] = Rt[6]
	armAsm->Ins(VD.V8H(), 6, VT.V8H(), 5); // VD[6] = Rt[5]
	storeQ(VD, rd);
}

// --- PEXCW: extract even words (swap word pairs 1<->2) -----------------------
// Output: [Rt[0], Rt[2], Rt[1], Rt[3]]  (32-bit lanes)
void armEmitPEXCW(u32 rd, u32 rt)
{
	if (rd == 0)
		return;
	loadQ(VT, rt);
	armAsm->Mov(VD.V16B(), VT.V16B());
	armAsm->Ins(VD.V4S(), 1, VT.V4S(), 2); // VD[1] = Rt[2]
	armAsm->Ins(VD.V4S(), 2, VT.V4S(), 1); // VD[2] = Rt[1]
	storeQ(VD, rd);
}

// =============================================================================
// Parallel variable shifts (Phase 5.4 continuation)
// =============================================================================
// IMPORTANT: despite the "VW" name, the interpreter (MMI.cpp PSLLVW/PSRLVW/
// PSRAVW) does NOT shift four independent 32-bit lanes. It shifts only lanes 0
// and 2 of Rt (each by the matching lane of Rs, masked to 5 bits) and writes the
// 32-bit result *sign-extended to a full 64-bit doubleword*:
//
//   Rd.SD[0] = (s64)(s32)(Rt.UL[0] <</>> (Rs.UL[0] & 0x1F));   // fills Rd.UD[0]
//   Rd.SD[1] = (s64)(s32)(Rt.UL[2] <</>> (Rs.UL[2] & 0x1F));   // fills Rd.UD[1]
//
// So each doubleword's high word is the sign fill of its low word, NOT a shift of
// Rt.UL[1]/Rt.UL[3]. We compute each lane in a w-register (the variable shift form
// already masks the amount mod 32 == & 0x1F), Sxtw it to 64 bits, and store the
// whole doubleword.
//
// Caller-saved GPRs used as scratch: x9-x10 (avoiding x16 which is VIXL scratch).

// --- PSLLVW: parallel logical shift left by GPR[rs] -------------------------
void armEmitPSLLVW(u32 rd, u32 rs, u32 rt)
{
	if (rd == 0)
		return;

	armAsm->Ldr(a64::w9, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt)));      // Rt.UL[0]
	armAsm->Ldr(a64::w10, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rs)));     // Rs.UL[0]
	armAsm->Lsl(a64::w9, a64::w9, a64::w10);
	armAsm->Sxtw(a64::x9, a64::w9);                                            // sign-extend to UD[0]
	armAsm->Str(a64::x9, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rd)));

	armAsm->Ldr(a64::w9, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt) + 8));  // Rt.UL[2]
	armAsm->Ldr(a64::w10, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rs) + 8)); // Rs.UL[2]
	armAsm->Lsl(a64::w9, a64::w9, a64::w10);
	armAsm->Sxtw(a64::x9, a64::w9);                                            // sign-extend to UD[1]
	armAsm->Str(a64::x9, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rd) + 8));
}

// --- PSRLVW: parallel logical (unsigned) shift right by GPR[rs] -------------
void armEmitPSRLVW(u32 rd, u32 rs, u32 rt)
{
	if (rd == 0)
		return;

	armAsm->Ldr(a64::w9, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt)));      // Rt.UL[0]
	armAsm->Ldr(a64::w10, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rs)));     // Rs.UL[0]
	armAsm->Lsr(a64::w9, a64::w9, a64::w10);
	armAsm->Sxtw(a64::x9, a64::w9);                                            // sign-extend to UD[0]
	armAsm->Str(a64::x9, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rd)));

	armAsm->Ldr(a64::w9, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt) + 8));  // Rt.UL[2]
	armAsm->Ldr(a64::w10, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rs) + 8)); // Rs.UL[2]
	armAsm->Lsr(a64::w9, a64::w9, a64::w10);
	armAsm->Sxtw(a64::x9, a64::w9);                                            // sign-extend to UD[1]
	armAsm->Str(a64::x9, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rd) + 8));
}

// --- PSRAVW: parallel arithmetic (signed) shift right by GPR[rs] ------------
void armEmitPSRAVW(u32 rd, u32 rs, u32 rt)
{
	if (rd == 0)
		return;

	armAsm->Ldr(a64::w9, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt)));      // Rt.SL[0]
	armAsm->Ldr(a64::w10, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rs)));     // Rs.UL[0]
	armAsm->Asr(a64::w9, a64::w9, a64::w10);
	armAsm->Sxtw(a64::x9, a64::w9);                                            // sign-extend to UD[0]
	armAsm->Str(a64::x9, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rd)));

	armAsm->Ldr(a64::w9, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt) + 8));  // Rt.SL[2]
	armAsm->Ldr(a64::w10, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rs) + 8)); // Rs.UL[2]
	armAsm->Asr(a64::w9, a64::w9, a64::w10);
	armAsm->Sxtw(a64::x9, a64::w9);                                            // sign-extend to UD[1]
	armAsm->Str(a64::x9, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rd) + 8));
}

// =============================================================================
// Multiply-accumulate family (Phase 5.4 continuation)
// =============================================================================
// These ops multiply pairs of elements and accumulate into the HI/LO special
// registers. The result is also written to GPR[rd] for some ops.
//
// HI/LO offsets (matching aR5900MultDiv.cpp):
//   HI  = 32 * 16 = 512  (HI.UD[0])
//   LO  = 33 * 16 = 528  (LO.UD[0])
//   HI1 = HI + 8 = 520   (HI.UD[1])
//   LO1 = LO + 8 = 536   (LO.UD[1])
static constexpr u32 EE_HI_OFFSET = 32u * 16u;
static constexpr u32 EE_LO_OFFSET = 33u * 16u;
static constexpr u32 EE_HI1_OFFSET = EE_HI_OFFSET + 8u;
static constexpr u32 EE_LO1_OFFSET = EE_LO_OFFSET + 8u;

// Scratch registers for multiply-accumulate (caller-saved GPRs):
//   w9-w12: 32-bit lane data and intermediates
//   x13:   64-bit accumulate result
// Use the VIXL register objects directly (w9, w10, etc. are already WRegister objects).
#define WTEMP1 a64::w9
#define WTEMP2 a64::w10
#define WTEMP3 a64::w11
#define WTEMP4 a64::w12
#define XTEMP a64::x13

// -----------------------------------------------------------------------------
// PMULTW: Word multiply (lanes 0 and 2)
// -----------------------------------------------------------------------------
//   LO.SD[0] = (s32)(Rs[0] * Rt[0])
//   HI.SD[0] = (s32)((Rs[0] * Rt[0]) >> 32)
//   if (Rd) GPR[rd].SD[0] = Rs[0] * Rt[0] (full 64-bit)
//   LO.SD[1] = (s32)(Rs[2] * Rt[2])
//   HI.SD[1] = (s32)((Rs[2] * Rt[2]) >> 32)
//   if (Rd) GPR[rd].SD[1] = Rs[2] * Rt[2]
// Store a 32x32->64 product (held in XTEMP) to one lane:
//   LO.SD[dd] = (s32)low32 sign-extended, HI.SD[dd] = high32 sign-extended,
//   and the full 64-bit product to GPR[rd].UD[dd] when rd != 0.
void armEmitPMULTW(u32 rd, u32 rs, u32 rt)
{
	// Full NEON vectorization using v27-v31 (preserves v25-v26 FPU fmax cache).
	const a64::VRegister VLO = a64::VRegister(27, 128);
	loadQ(VS, rs);
	loadQ(VT, rt);
	armAsm->Uzp1(VS.V4S(), VS.V4S(), VS.V4S()); // {Rs[0], Rs[2], ...}
	armAsm->Uzp1(VT.V4S(), VT.V4S(), VT.V4S()); // {Rt[0], Rt[2], ...}
	armAsm->Smull(VD.V2D(), VS.V2S(), VT.V2S());
	if (rd != 0)
		storeQ(VD, rd);
	armAsm->Xtn(VLO.V2S(), VD.V2D());
	armAsm->Sxtl(VS.V2D(), VLO.V2S()); // LO = (s64)(s32)low32
	armAsm->Sshr(VT.V2D(), VD.V2D(), 32); // HI = (s64)(s32)(prod >> 32)
	static_assert(EE_LO_OFFSET == EE_HI_OFFSET + 16, "EE HI/LO must be contiguous 16B slots");
	armAsm->Stp(VT.Q(), VS.Q(), a64::MemOperand(RESTATEPTR, EE_HI_OFFSET));
}

// -----------------------------------------------------------------------------
// PMULTUW: Unsigned word multiply (lanes 0 and 2)
// -----------------------------------------------------------------------------
// Same as PMULTW but unsigned multiply.
void armEmitPMULTUW(u32 rd, u32 rs, u32 rt)
{
	const a64::VRegister VLO = a64::VRegister(27, 128);
	loadQ(VS, rs);
	loadQ(VT, rt);
	armAsm->Uzp1(VS.V4S(), VS.V4S(), VS.V4S());
	armAsm->Uzp1(VT.V4S(), VT.V4S(), VT.V4S());
	armAsm->Umull(VD.V2D(), VS.V2S(), VT.V2S());
	if (rd != 0)
		storeQ(VD, rd);
	armAsm->Xtn(VLO.V2S(), VD.V2D());
	armAsm->Sxtl(VS.V2D(), VLO.V2S());
	armAsm->Sshr(VT.V2D(), VD.V2D(), 32);
	armAsm->Stp(VT.Q(), VS.Q(), a64::MemOperand(RESTATEPTR, EE_HI_OFFSET));
}

// -----------------------------------------------------------------------------
// PMADDUW: Unsigned word multiply-add (NEON vectorized, 13 insns vs 26 scalar)
// -----------------------------------------------------------------------------
// Interpreter:
//   tempu = (LO.UL[ss] | (HI.UL[ss] << 32)) + (u64)Rs.UL[ss] * (u64)Rt.UL[ss];
//   LO.SD[dd] = (s32)(tempu & 0xffffffff);  HI.SD[dd] = (s32)(tempu >> 32);
//   if (Rd) GPR[rd].UD[dd] = tempu;
void armEmitPMADDUW(u32 rd, u32 rs, u32 rt)
{
	const a64::VRegister VACC = a64::VRegister(27, 128);
	const a64::VRegister VHI = a64::VRegister(28, 128);
	loadQ(VS, rs);
	loadQ(VT, rt);
	armAsm->Uzp1(VS.V4S(), VS.V4S(), VS.V4S());
	armAsm->Uzp1(VT.V4S(), VT.V4S(), VT.V4S());
	armAsm->Ldp(VHI.Q(), VACC.Q(), a64::MemOperand(RESTATEPTR, EE_HI_OFFSET));
	armAsm->Trn1(VACC.V4S(), VACC.V4S(), VHI.V4S()); // {LO.UL[0]|HI.UL[0]<<32, LO.UL[2]|HI.UL[2]<<32}
	armAsm->Umlal(VACC.V2D(), VS.V2S(), VT.V2S());
	if (rd != 0)
		storeQ(VACC, rd);
	armAsm->Xtn(VD.V2S(), VACC.V2D());
	armAsm->Sxtl(VS.V2D(), VD.V2S());
	armAsm->Sshr(VT.V2D(), VACC.V2D(), 32);
	armAsm->Stp(VT.Q(), VS.Q(), a64::MemOperand(RESTATEPTR, EE_HI_OFFSET));
}

// -----------------------------------------------------------------------------
// PMADDW: Word multiply-add with EE division voodoo
// -----------------------------------------------------------------------------
// For each lane (dd=0/ss=0 and dd=1/ss=2):
//   temp = Rs[ss] * Rt[ss]  (64-bit)
//   temp2 = temp + (HI[ss] << 32)
//   // EE division voodoo for lane 0 only:
//   if (ss==0 && ((Rt[0]&0x7FFFFFFF)==0 || (Rt[0]&0x7FFFFFFF)==0x7FFFFFFF) && Rs[0]!=Rt[0])
//     temp2 += 0x70000000
//   temp2 = (s32)(temp2 / 4294967295)  // off-by-1 multiplication error
//   LO.SD[dd] = (s32)(temp & 0xffffffff) + LO[ss]
//   HI.SD[dd] = (s32)temp2
//   if (Rd) { GPR[rd].UL[dd*2] = LO.UL[dd*2]; GPR[rd].UL[dd*2+1] = HI.UL[dd*2]; }
// Emit one PMADDW lane: dd selects LO/HI.UD[dd], srcOff is the GPR byte offset of
// lane `ss` (Rs/Rt low word) and loOff/hiOff the LO/HI lane offsets. `voodoo` adds
// the PS2 lane-0 division quirk.
static void emitPMADDWLane(u32 rd, u32 rs, u32 rt, u32 srcOff, u32 loOff, u32 hiOff,
	u32 rdOff, bool voodoo)
{
	a64::Label voodoo_done;

	armAsm->Ldr(a64::w9, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rs) + srcOff));  // Rs[ss]
	armAsm->Ldr(a64::w10, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt) + srcOff)); // Rt[ss]
	armAsm->Smull(a64::x11, a64::w9, a64::w10); // temp = (s64)Rs[ss] * (s64)Rt[ss]

	// LO.SD[dd] = (s32)(temp & 0xffffffff) + LO[ss]  — uses the *pure* product.
	armAsm->Ldr(a64::w12, a64::MemOperand(RESTATEPTR, loOff));
	armAsm->Add(a64::w12, a64::w11, a64::w12);
	armAsm->Sxtw(a64::x12, a64::w12);
	armAsm->Str(a64::x12, a64::MemOperand(RESTATEPTR, loOff));

	// temp2 = temp + (HI.SL[ss] << 32), with the lane-0 division voodoo.
	if (voodoo)
	{
		// Condition: ((Rt&0x7FFFFFFF)==0 || ==0x7FFFFFFF) && Rs != Rt
		// Both ==0 and ==0x7FFFFFFF are triggers, so a zero result must fall
		// through to the Rs!=Rt check, not skip the add.
		a64::Label voodoo_check_rs;
		armAsm->And(a64::w12, a64::w10, 0x7FFFFFFF);
		armAsm->Cbz(a64::w12, &voodoo_check_rs);   // ==0 -> still a trigger
		armAsm->Cmp(a64::w12, 0x7FFFFFFF);
		armAsm->B(&voodoo_done, a64::ne);          // neither 0 nor 0x7FFFFFFF -> no voodoo
		armAsm->Bind(&voodoo_check_rs);
		armAsm->Cmp(a64::w9, a64::w10);
		armAsm->B(&voodoo_done, a64::eq);          // Rs == Rt -> no voodoo
		armAsm->Mov(a64::w12, 0x70000000);
		armAsm->Add(a64::x11, a64::x11, a64::x12); // temp2 += 0x70000000
		armAsm->Bind(&voodoo_done);
	}
	armAsm->Ldr(a64::w12, a64::MemOperand(RESTATEPTR, hiOff)); // HI.SL[ss]
	armAsm->Sxtw(a64::x12, a64::w12);
	armAsm->Add(a64::x11, a64::x11, a64::Operand(a64::x12, a64::LSL, 32));

	// temp2 = (s32)(temp2 / 4294967295) — exact magic-multiply replacing 64-bit SDIV.
	armAsm->Mov(a64::x12, 0x8000000080000001ULL);
	armAsm->Smulh(a64::x12, a64::x11, a64::x12);
	armAsm->Add(a64::x12, a64::x12, a64::x11);
	armAsm->Asr(a64::x11, a64::x12, 31);
	armAsm->Add(a64::x11, a64::x11, a64::Operand(a64::x12, a64::LSR, 63));
	armAsm->Sxtw(a64::x11, a64::w11);
	armAsm->Str(a64::x11, a64::MemOperand(RESTATEPTR, hiOff));

	if (rd != 0)
	{
		armAsm->Ldr(a64::x9, a64::MemOperand(RESTATEPTR, loOff));
		armAsm->Ldr(a64::x10, a64::MemOperand(RESTATEPTR, hiOff));
		armAsm->Bfi(a64::x9, a64::x10, 32, 32);
		armAsm->Str(a64::x9, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rd) + rdOff));
	}
}

void armEmitPMADDW(u32 rd, u32 rs, u32 rt)
{
	emitPMADDWLane(rd, rs, rt, /*srcOff*/ 0, EE_LO_OFFSET, EE_HI_OFFSET, /*rdOff*/ 0, /*voodoo*/ true);
	emitPMADDWLane(rd, rs, rt, /*srcOff*/ 8, EE_LO1_OFFSET, EE_HI1_OFFSET, /*rdOff*/ 8, /*voodoo*/ false);
}

// -----------------------------------------------------------------------------
// PMSUBW: Word multiply-subtract
// -----------------------------------------------------------------------------
// For each lane (dd=0/ss=0 and dd=1/ss=2):
//   temp = Rs[ss] * Rt[ss]
//   temp2 = (HI[ss] << 32) - temp
//   temp2 = (s32)(temp2 / 4294967295)
//   LO.SD[dd] = LO[ss] - (s32)(temp & 0xffffffff)
//   HI.SD[dd] = (s32)temp2
//   if (Rd) { GPR[rd].UL[dd*2] = LO.UL[dd*2]; GPR[rd].UL[dd*2+1] = HI.UL[dd*2]; }
// One PMSUBW lane. Interpreter:
//   temp = Rs[ss]*Rt[ss];  temp2 = (HI.SL[ss] << 32) - temp;
//   temp2 = (s32)(temp2 / 4294967295);
//   LO.SD[dd] = LO.SL[ss] - (s32)(temp & 0xffffffff);  HI.SD[dd] = (s32)temp2;
static void emitPMSUBWLane(u32 rd, u32 rs, u32 rt, u32 srcOff, u32 loOff, u32 hiOff, u32 rdOff)
{
	armAsm->Ldr(a64::w9, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rs) + srcOff));
	armAsm->Ldr(a64::w10, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt) + srcOff));
	armAsm->Smull(a64::x11, a64::w9, a64::w10); // temp (pure product)

	// LO.SD[dd] = LO[ss] - (s32)(temp & 0xffffffff)  — from the pure product.
	armAsm->Ldr(a64::w12, a64::MemOperand(RESTATEPTR, loOff));
	armAsm->Sub(a64::w12, a64::w12, a64::w11);
	armAsm->Sxtw(a64::x12, a64::w12);
	armAsm->Str(a64::x12, a64::MemOperand(RESTATEPTR, loOff));

	// temp2 = (HI.SL[ss] << 32) - temp
	armAsm->Ldr(a64::w12, a64::MemOperand(RESTATEPTR, hiOff));
	armAsm->Sxtw(a64::x12, a64::w12);
	armAsm->Lsl(a64::x12, a64::x12, 32);
	armAsm->Sub(a64::x11, a64::x12, a64::x11);

	// temp2 = (s32)(temp2 / 4294967295) — exact magic-multiply replacing 64-bit SDIV.
	armAsm->Mov(a64::x12, 0x8000000080000001ULL);
	armAsm->Smulh(a64::x12, a64::x11, a64::x12);
	armAsm->Add(a64::x12, a64::x12, a64::x11);
	armAsm->Asr(a64::x11, a64::x12, 31);
	armAsm->Add(a64::x11, a64::x11, a64::Operand(a64::x12, a64::LSR, 63));
	armAsm->Sxtw(a64::x11, a64::w11);
	armAsm->Str(a64::x11, a64::MemOperand(RESTATEPTR, hiOff));

	if (rd != 0)
	{
		armAsm->Ldr(a64::x9, a64::MemOperand(RESTATEPTR, loOff));
		armAsm->Ldr(a64::x10, a64::MemOperand(RESTATEPTR, hiOff));
		armAsm->Bfi(a64::x9, a64::x10, 32, 32);
		armAsm->Str(a64::x9, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rd) + rdOff));
	}
}

void armEmitPMSUBW(u32 rd, u32 rs, u32 rt)
{
	emitPMSUBWLane(rd, rs, rt, /*srcOff*/ 0, EE_LO_OFFSET, EE_HI_OFFSET, /*rdOff*/ 0);
	emitPMSUBWLane(rd, rs, rt, /*srcOff*/ 8, EE_LO1_OFFSET, EE_HI1_OFFSET, /*rdOff*/ 8);
}

// -----------------------------------------------------------------------------
// PMULTH: Halfword multiply (8 lanes, alternating LO/HI)
// -----------------------------------------------------------------------------
// For n = 0,2,4,6:
//   LO.SD[n/2] = (s32)(Rs.SS[n] * Rt.SS[n])
//   HI.SD[n/2] = (s32)((Rs.SS[n] * Rt.SS[n]) >> 32)
//   if (Rd) GPR[rd].SD[n/2] = Rs.SS[n] * Rt.SS[n]
// Pack GPR[rd] = {LO.UL[0], HI.UL[0], LO.UL[2], HI.UL[2]} from live NEON LO/HI (Opt #27).
static void emitHalfwordMacStoreRdVec(u32 rd, const a64::VRegister& lo_v, const a64::VRegister& hi_v)
{
	if (rd == 0)
		return;
	armAsm->Trn1(VD.V4S(), lo_v.V4S(), hi_v.V4S());
	storeQ(VD, rd);
}

void armEmitPMULTH(u32 rd, u32 rs, u32 rt)
{
	// Full NEON vectorization (Opt #27): 8 insns, 0 GPR<->NEON transfers!
	const a64::VRegister VLO = a64::VRegister(27, 128);
	const a64::VRegister VHI = a64::VRegister(28, 128);
	loadQ(VS, rs);
	loadQ(VT, rt);
	armAsm->Smull(VD.V4S(), VT.V4H(), VS.V4H());
	armAsm->Smull2(VS.V4S(), VT.V8H(), VS.V8H());
	armAsm->Zip1(VLO.V2D(), VD.V2D(), VS.V2D()); // {p0, p1, p4, p5}
	armAsm->Zip2(VHI.V2D(), VD.V2D(), VS.V2D()); // {p2, p3, p6, p7}
	armAsm->Str(VLO.Q(), a64::MemOperand(RESTATEPTR, EE_LO_OFFSET));
	armAsm->Str(VHI.Q(), a64::MemOperand(RESTATEPTR, EE_HI_OFFSET));
	emitHalfwordMacStoreRdVec(rd, VLO, VHI);
}

// -----------------------------------------------------------------------------
// PMADDH: Halfword multiply-add (8 lanes, NEON vectorized, Opt #27)
// -----------------------------------------------------------------------------
void armEmitPMADDH(u32 rd, u32 rs, u32 rt)
{
	const a64::VRegister VLO = a64::VRegister(27, 128);
	const a64::VRegister VHI = a64::VRegister(28, 128);
	loadQ(VS, rs);
	loadQ(VT, rt);
	armAsm->Smull(VD.V4S(), VT.V4H(), VS.V4H());
	armAsm->Smull2(VS.V4S(), VT.V8H(), VS.V8H());
	armAsm->Zip1(VT.V2D(), VD.V2D(), VS.V2D()); // prod LO = {p0, p1, p4, p5}
	armAsm->Zip2(VS.V2D(), VD.V2D(), VS.V2D()); // prod HI = {p2, p3, p6, p7}
	armAsm->Ldr(VLO.Q(), a64::MemOperand(RESTATEPTR, EE_LO_OFFSET));
	armAsm->Ldr(VHI.Q(), a64::MemOperand(RESTATEPTR, EE_HI_OFFSET));
	armAsm->Add(VLO.V4S(), VLO.V4S(), VT.V4S());
	armAsm->Add(VHI.V4S(), VHI.V4S(), VS.V4S());
	armAsm->Str(VLO.Q(), a64::MemOperand(RESTATEPTR, EE_LO_OFFSET));
	armAsm->Str(VHI.Q(), a64::MemOperand(RESTATEPTR, EE_HI_OFFSET));
	emitHalfwordMacStoreRdVec(rd, VLO, VHI);
}

// -----------------------------------------------------------------------------
// PMSUBH: Halfword multiply-subtract (8 lanes, NEON vectorized, Opt #27)
// -----------------------------------------------------------------------------
void armEmitPMSUBH(u32 rd, u32 rs, u32 rt)
{
	const a64::VRegister VLO = a64::VRegister(27, 128);
	const a64::VRegister VHI = a64::VRegister(28, 128);
	loadQ(VS, rs);
	loadQ(VT, rt);
	armAsm->Smull(VD.V4S(), VT.V4H(), VS.V4H());
	armAsm->Smull2(VS.V4S(), VT.V8H(), VS.V8H());
	armAsm->Zip1(VT.V2D(), VD.V2D(), VS.V2D()); // prod LO = {p0, p1, p4, p5}
	armAsm->Zip2(VS.V2D(), VD.V2D(), VS.V2D()); // prod HI = {p2, p3, p6, p7}
	armAsm->Ldr(VLO.Q(), a64::MemOperand(RESTATEPTR, EE_LO_OFFSET));
	armAsm->Ldr(VHI.Q(), a64::MemOperand(RESTATEPTR, EE_HI_OFFSET));
	armAsm->Sub(VLO.V4S(), VLO.V4S(), VT.V4S());
	armAsm->Sub(VHI.V4S(), VHI.V4S(), VS.V4S());
	armAsm->Str(VLO.Q(), a64::MemOperand(RESTATEPTR, EE_LO_OFFSET));
	armAsm->Str(VHI.Q(), a64::MemOperand(RESTATEPTR, EE_HI_OFFSET));
	emitHalfwordMacStoreRdVec(rd, VLO, VHI);
}

// -----------------------------------------------------------------------------
// PHMADH: Packed halfword multiply-add (8 lanes, paired)
// -----------------------------------------------------------------------------
// For n = 0,2,4,6:
//   temp = Rs.SS[n]*Rt.SS[n] + Rs.SS[n+1]*Rt.SS[n+1]
//   if (n%4==0) LO.UL[n/2] += temp; else HI.UL[n/2] += temp
//   if (Rd) { GPR[rd].UL[0]=LO.UL[0], GPR[rd].UL[1]=HI.UL[0], ... }
// One PHMADH/PHMSBH pair (Rs/Rt already loaded into VS/VT):
//   firsttemp = Rs.SS[n+1] * Rt.SS[n+1]
//   add: temp = firsttemp + Rs.SS[n]*Rt.SS[n];  odd lane = firsttemp
//   sub: temp = firsttemp - Rs.SS[n]*Rt.SS[n];  odd lane = ~firsttemp (undocumented)
// `offTemp`/`offFirst` are the even/odd destination lane offsets. No accumulation
// with the previous LO/HI contents (matches the interpreter).
// Full NEON vectorization of PHMADH / PHMSBH using only v27-v31 (preserves v25/v26 FPU fmax cache!).
//   p[0..7] = (s32)Rs.SS[i] * (s32)Rt.SS[i]  (Smull + Smull2)
//   even[0..3] = {p0,p2,p4,p6}, odd[0..3] = {p1,p3,p5,p7}  (Uzp1 + Uzp2)
//   PHMADH: temp = odd + even, first = odd
//   PHMSBH: temp = odd - even, first = ~odd
//   LO = {t0,f1,t4,f5}, HI = {t2,f3,t6,f7}  (Zip1/Zip2 .4S + Trn1/Trn2 .2D)
static void emitPHMVec(u32 rd, u32 rs, u32 rt, bool sub)
{
	const a64::VRegister VLO = a64::VRegister(27, 128);
	const a64::VRegister VHI = a64::VRegister(28, 128);
	loadQ(VS, rs);
	loadQ(VT, rt);
	armAsm->Smull(VD.V4S(), VS.V4H(), VT.V4H());
	armAsm->Smull2(VS.V4S(), VS.V8H(), VT.V8H());
	armAsm->Uzp1(VT.V4S(), VD.V4S(), VS.V4S()); // even: {p0, p2, p4, p6}
	armAsm->Uzp2(VLO.V4S(), VD.V4S(), VS.V4S()); // odd: {p1, p3, p5, p7}
	if (sub)
	{
		armAsm->Sub(VD.V4S(), VLO.V4S(), VT.V4S()); // temp = firsttemp - even
		armAsm->Not(VLO.V16B(), VLO.V16B()); // ~firsttemp
	}
	else
	{
		armAsm->Add(VD.V4S(), VLO.V4S(), VT.V4S()); // temp = firsttemp + even
	}
	armAsm->Zip1(VT.V4S(), VD.V4S(), VLO.V4S()); // {t0, f1, t2, f3}
	armAsm->Zip2(VS.V4S(), VD.V4S(), VLO.V4S()); // {t4, f5, t6, f7}
	armAsm->Trn1(VLO.V2D(), VT.V2D(), VS.V2D()); // LO = {t0, f1, t4, f5}
	armAsm->Trn2(VHI.V2D(), VT.V2D(), VS.V2D()); // HI = {t2, f3, t6, f7}
	armAsm->Str(VLO.Q(), a64::MemOperand(RESTATEPTR, EE_LO_OFFSET));
	armAsm->Str(VHI.Q(), a64::MemOperand(RESTATEPTR, EE_HI_OFFSET));
	emitHalfwordMacStoreRdVec(rd, VLO, VHI);
}

void armEmitPHMADH(u32 rd, u32 rs, u32 rt)
{
	emitPHMVec(rd, rs, rt, /*sub*/ false);
}

// -----------------------------------------------------------------------------
// PHMSBH: Packed halfword multiply-subtract (8 lanes, paired)
// -----------------------------------------------------------------------------
// For n = 0,2,4,6:
//   temp = Rs.SS[n]*Rt.SS[n] - Rs.SS[n+1]*Rt.SS[n+1]
//   if (n%4==0) LO.UL[n/2] += temp; else HI.UL[n/2] += temp
void armEmitPHMSBH(u32 rd, u32 rs, u32 rt)
{
	emitPHMVec(rd, rs, rt, /*sub*/ true);
}

// -----------------------------------------------------------------------------
// PMFHI/PMFLO/PMTHI/PMTLO: MMI HI/LO moves (full 128-bit)
// -----------------------------------------------------------------------------
// PMFHI: Rd = HI (full 128-bit)
// PMFLO: Rd = LO (full 128-bit)
// PMTHI: HI = Rs (full 128-bit)
// PMTLO: LO = Rs (full 128-bit)
void armEmitPMFHI(u32 rd)
{
	if (rd == 0)
		return;
	// Load full 128-bit HI into q-register
	armAsm->Ldr(VD.Q(), a64::MemOperand(RESTATEPTR, EE_HI_OFFSET));
	armAsm->Str(VD.Q(), a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rd)));
}

void armEmitPMFLO(u32 rd)
{
	if (rd == 0)
		return;
	armAsm->Ldr(VD.Q(), a64::MemOperand(RESTATEPTR, EE_LO_OFFSET));
	armAsm->Str(VD.Q(), a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rd)));
}

void armEmitPMTHI(u32 rs)
{
	armAsm->Ldr(VD.Q(), a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rs)));
	armAsm->Str(VD.Q(), a64::MemOperand(RESTATEPTR, EE_HI_OFFSET));
}

void armEmitPMTLO(u32 rs)
{
	armAsm->Ldr(VD.Q(), a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rs)));
	armAsm->Str(VD.Q(), a64::MemOperand(RESTATEPTR, EE_LO_OFFSET));
}

// =============================================================================
// Remaining MMI misc ops (Phase 5.4 completion)
// =============================================================================

// -----------------------------------------------------------------------------
// PLZCW: Count leading sign bits (excluding the sign bit itself)
// -----------------------------------------------------------------------------
// GPR[rd].UL[0] = CountLeadingSignBits(Rs.SL[0]) - 1
// GPR[rd].UL[1] = CountLeadingSignBits(Rs.SL[1]) - 1
void armEmitPLZCW(u32 rd, u32 rs)
{
	if (rd == 0)
		return;

	// Interpreter: GPR[rd].UL[n] = CountLeadingSignBits(Rs.SL[n]) - 1.
	// ARM64 CLS counts leading bits equal to the sign bit *excluding* the sign
	// bit, which is exactly CountLeadingSignBits(x) - 1 — so no adjustment.
	// Lane 0 (low 32 bits)
	armAsm->Ldr(WTEMP1, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rs)));
	armAsm->Cls(WTEMP2, WTEMP1);
	armAsm->Str(WTEMP2, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rd)));

	// Lane 1 (high 32 bits of low 64 bits)
	armAsm->Ldr(WTEMP1, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rs) + 4));
	armAsm->Cls(WTEMP2, WTEMP1);
	armAsm->Str(WTEMP2, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rd) + 4));
}

// -----------------------------------------------------------------------------
// PADSBH: Packed add/subtract halfwords (subtract low 4, add high 4)
// -----------------------------------------------------------------------------
// Rd.US[0..3] = Rs.US[0..3] - Rt.US[0..3] (no saturation, just truncate)
// Rd.US[4..7] = Rs.US[4..7] + Rt.US[4..7] (no saturation, just truncate)
void armEmitPADSBH(u32 rd, u32 rs, u32 rt)
{
	if (rd == 0)
		return;
	// 3 NEON insns vs 34 scalar/cross-domain insns (Opt #28).
	loadQ(VS, rs);
	loadQ(VT, rt);
	armAsm->Sub(VD.V8H(), VS.V8H(), VT.V8H());
	armAsm->Add(VT.V8H(), VS.V8H(), VT.V8H());
	armAsm->Ins(VD.V2D(), 1, VT.V2D(), 1);
	storeQ(VD, rd);
}

// QFSRV is handled by the interpreter (its shift amount is the runtime SA
// register cpuRegs.sa, not an instruction immediate), so there is no generator.

// -----------------------------------------------------------------------------
// PEXT5: Pack 5-bit fields (extract and expand 5-bit fields to 8-bit)
// -----------------------------------------------------------------------------
// For each 32-bit lane:
//   Rd.UL[n] = ((Rt.UL[n] & 0x1F) << 3) | ((Rt.UL[n] & 0x3E0) << 6) |
//              ((Rt.UL[n] & 0x7C00) << 9) | ((Rt.UL[n] & 0x8000) << 16)
// This expands four 5-bit fields (at bits 0-4, 5-9, 10-14, 15) to four 8-bit fields
void armEmitPEXT5(u32 rd, u32 rt)
{
	if (rd == 0)
		return;
	// Vectorized 4-lane NEON expand using SLI (eliminates Shl+Orr pairs, saves 4 insns).
	const a64::VRegister VMASK = a64::VRegister(27, 128);
	const a64::VRegister VTMP = a64::VRegister(28, 128);
	loadQ(VT, rt);
	armAsm->Movi(VMASK.V4S(), 0x1F);
	armAsm->And(VD.V16B(), VT.V16B(), VMASK.V16B());
	armAsm->Shl(VD.V4S(), VD.V4S(), 3);
	armAsm->Ushr(VTMP.V4S(), VT.V4S(), 5);
	armAsm->And(VTMP.V16B(), VTMP.V16B(), VMASK.V16B());
	armAsm->Sli(VD.V4S(), VTMP.V4S(), 11);
	armAsm->Ushr(VTMP.V4S(), VT.V4S(), 10);
	armAsm->And(VTMP.V16B(), VTMP.V16B(), VMASK.V16B());
	armAsm->Sli(VD.V4S(), VTMP.V4S(), 19);
	armAsm->Ushr(VTMP.V4S(), VT.V4S(), 15);
	armAsm->Sli(VD.V4S(), VTMP.V4S(), 31);
	storeQ(VD, rd);
}

// -----------------------------------------------------------------------------
// PPAC5: Unpack 5-bit fields (compress 8-bit fields to 5-bit, NEON vectorized, Opt #28)
// -----------------------------------------------------------------------------
void armEmitPPAC5(u32 rd, u32 rt)
{
	if (rd == 0)
		return;
	const a64::VRegister VMASK = a64::VRegister(27, 128);
	const a64::VRegister VTMP = a64::VRegister(28, 128);
	loadQ(VT, rt);
	armAsm->Movi(VMASK.V4S(), 0x1F);
	armAsm->Ushr(VD.V4S(), VT.V4S(), 3);
	armAsm->And(VD.V16B(), VD.V16B(), VMASK.V16B());
	armAsm->Ushr(VTMP.V4S(), VT.V4S(), 11);
	armAsm->And(VTMP.V16B(), VTMP.V16B(), VMASK.V16B());
	armAsm->Shl(VTMP.V4S(), VTMP.V4S(), 5);
	armAsm->Orr(VD.V16B(), VD.V16B(), VTMP.V16B());
	armAsm->Ushr(VTMP.V4S(), VT.V4S(), 19);
	armAsm->And(VTMP.V16B(), VTMP.V16B(), VMASK.V16B());
	armAsm->Shl(VTMP.V4S(), VTMP.V4S(), 10);
	armAsm->Orr(VD.V16B(), VD.V16B(), VTMP.V16B());
	armAsm->Ushr(VTMP.V4S(), VT.V4S(), 16);
	armAsm->Movi(VMASK.V4S(), 0x80, a64::LSL, 8);
	armAsm->And(VTMP.V16B(), VTMP.V16B(), VMASK.V16B());
	armAsm->Orr(VD.V16B(), VD.V16B(), VTMP.V16B());
	storeQ(VD, rd);
}

// -----------------------------------------------------------------------------
// PMFHL: Move from HI/LO (multiple variants based on sa field)
// -----------------------------------------------------------------------------
// sa=0x00 (LW):  Rd = {LO.UL[0], HI.UL[0], LO.UL[2], HI.UL[2]}
// sa=0x01 (UW):  Rd = {LO.UL[1], HI.UL[1], LO.UL[3], HI.UL[3]}
// sa=0x02 (SLW): Rd = sign-clamp 64-bit from HI/LO pairs
// sa=0x03 (LH):  Rd = {LO.US[0], LO.US[2], HI.US[0], HI.US[2], LO.US[4], LO.US[6], HI.US[4], HI.US[6]}
// sa=0x04 (SH):  Rd = signed-saturate 16-bit from HI/LO
bool armEmitPMFHL(u32 rd, u32 sa)
{
	if (rd == 0)
		return true; // interpreter also no-ops when rd==0

	switch (sa)
	{
	case 0x00: // LW: Rd = {LO.UL[0], HI.UL[0], LO.UL[2], HI.UL[2]} (NEON vectorized)
		armAsm->Ldr(VS.Q(), a64::MemOperand(RESTATEPTR, EE_LO_OFFSET));
		armAsm->Ldr(VT.Q(), a64::MemOperand(RESTATEPTR, EE_HI_OFFSET));
		armAsm->Trn1(VD.V4S(), VS.V4S(), VT.V4S());
		storeQ(VD, rd);
		return true;

	case 0x01: // UW: Rd = {LO.UL[1], HI.UL[1], LO.UL[3], HI.UL[3]} (NEON vectorized)
		armAsm->Ldr(VS.Q(), a64::MemOperand(RESTATEPTR, EE_LO_OFFSET));
		armAsm->Ldr(VT.Q(), a64::MemOperand(RESTATEPTR, EE_HI_OFFSET));
		armAsm->Trn2(VD.V4S(), VS.V4S(), VT.V4S());
		storeQ(VD, rd);
		return true;

	case 0x02: // SLW: clamp each 64-bit {HI.UL[2k]:LO.UL[2k]} to signed 32-bit range (NEON vectorized)
		armAsm->Ldr(VS.Q(), a64::MemOperand(RESTATEPTR, EE_LO_OFFSET));
		armAsm->Ldr(VT.Q(), a64::MemOperand(RESTATEPTR, EE_HI_OFFSET));
		armAsm->Trn1(VD.V4S(), VS.V4S(), VT.V4S()); // {LO.UL[0]|HI.UL[0]<<32, LO.UL[2]|HI.UL[2]<<32}
		armAsm->Sqxtn(VD.V2S(), VD.V2D());          // signed-saturate 64-bit -> 32-bit
		armAsm->Sxtl(VD.V2D(), VD.V2S());           // sign-extend 32-bit -> 64-bit
		storeQ(VD, rd);
		return true;

	case 0x03: // LH: pack the even halfwords of LO/HI (NEON vectorized, Opt #28)
		armAsm->Ldr(VS.Q(), a64::MemOperand(RESTATEPTR, EE_LO_OFFSET));
		armAsm->Ldr(VT.Q(), a64::MemOperand(RESTATEPTR, EE_HI_OFFSET));
		armAsm->Zip1(VD.V2D(), VS.V2D(), VT.V2D());
		armAsm->Zip2(VS.V2D(), VS.V2D(), VT.V2D());
		armAsm->Uzp1(VD.V8H(), VD.V8H(), VS.V8H());
		storeQ(VD, rd);
		return true;

	case 0x04: // SH: signed-saturate each LO/HI word to 16 bits (NEON vectorized, Opt #28)
		armAsm->Ldr(VS.Q(), a64::MemOperand(RESTATEPTR, EE_LO_OFFSET));
		armAsm->Ldr(VT.Q(), a64::MemOperand(RESTATEPTR, EE_HI_OFFSET));
		armAsm->Zip1(VD.V2D(), VS.V2D(), VT.V2D());
		armAsm->Zip2(VS.V2D(), VS.V2D(), VT.V2D());
		armAsm->Sqxtn(VT.V4H(), VD.V4S());
		armAsm->Sqxtn2(VT.V8H(), VS.V4S());
		storeQ(VT, rd);
		return true;

	default:
		return false; // unknown variant -> interpreter
	}
}

// -----------------------------------------------------------------------------
// PMTHL: Move to HI/LO (sa=0 only)
// -----------------------------------------------------------------------------
// sa=0: LO = {Rs.UL[0], Rs.UL[1], Rs.UL[2], Rs.UL[3]}
//       HI = {Rs.UL[1], Rs.UL[0], Rs.UL[3], Rs.UL[2]}
// Actually per interpreter: LO.UL[0]=Rs.UL[0], HI.UL[0]=Rs.UL[1], LO.UL[2]=Rs.UL[2], HI.UL[2]=Rs.UL[3]
void armEmitPMTHL(u32 rs, u32 sa)
{
	if (sa != 0)
		return; // only PMTHL.LW (sa=0) is defined; interpreter no-ops otherwise

	// The interpreter writes only the even words, leaving LO/HI.UL[1] and [3]
	// untouched — so use 32-bit stores, not 64-bit (which would clobber them).
	//   LO.UL[0]=Rs.UL[0]  HI.UL[0]=Rs.UL[1]  LO.UL[2]=Rs.UL[2]  HI.UL[2]=Rs.UL[3]
	armAsm->Ldp(a64::w9, a64::w10, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rs)));
	armAsm->Str(a64::w9, a64::MemOperand(RESTATEPTR, EE_LO_OFFSET));
	armAsm->Str(a64::w10, a64::MemOperand(RESTATEPTR, EE_HI_OFFSET));
	armAsm->Ldp(a64::w9, a64::w10, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rs) + 8));
	armAsm->Str(a64::w9, a64::MemOperand(RESTATEPTR, EE_LO1_OFFSET));
	armAsm->Str(a64::w10, a64::MemOperand(RESTATEPTR, EE_HI1_OFFSET));
}
