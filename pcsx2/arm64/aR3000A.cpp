// SPDX-FileCopyrightText: 2026 isztld <https://isztld.com/>
// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

// ARM64 IOP (R3000A) recompiler — Phase 6.
//
// ARM64 counterpart to pcsx2/x86/iR3000A.cpp. The R3000A is plain 32-bit MIPS-I, so
// this is a strict subset of the EE recompiler (pcsx2/arm64/aR5900.cpp): 32-bit GPRs,
// no 128-bit / FPU state, and memory access via the iopMem* helpers (no vtlb fastmem).
//
// Execution model (bring-up): a C++ dispatcher loop (recExecuteBlock) drives the IOP
// timeslice — it looks up the host block for psxRegs.pc in the recLUT (compiling on
// miss), calls it, then charges the consumed cycles against the EE timeslice and runs
// the IOP event test, exactly mirroring the interpreter's intExecuteBlock. Each block
// has its own prologue/epilogue (saves x19+LR, pins RESTATEPTR=&psxRegs, RETs) and
// ends by writing psxRegs.pc. Any opcode the rec cannot yet compile is single-stepped
// through the interpreter via iopExecuteOneInst (so the rec is correct from day one;
// native opcode generators are added incrementally and only improve speed). This
// mirrors the EE rec's own Phase 4.3 bring-up before recLUT host-code chaining.

#include "arm64/aR3000A.h"

#include "Config.h"
#include "IopBios.h"
#include "IopDma.h"
#include "IopHw.h"
#include "IopMem.h"
#include "Memory.h"
#include "R3000A.h"
#include "R5900OpcodeTables.h"
#include "VMManager.h"

#include "common/Assertions.h"
#include "common/Console.h"
#include "common/Pcsx2Defs.h"

#include <algorithm>
#include <arm_neon.h>
#include <cstring>
#include <deque>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace a64 = vixl::aarch64;

// --------------------------------------------------------------------------------------
//  IOP code-cache layout
// --------------------------------------------------------------------------------------
// The IOP rec region is pre-reserved by SysMemory (HostMemoryMap::IOPrec*). As with the
// EE rec we carve a tail for the ArmConstantPool (far-jump trampolines + literals VIXL
// loads PC-relative) and roll a cursor through the rest.
static constexpr u32 IOP_CONSTPOOL_SIZE = static_cast<u32>(_1mb);
static constexpr u32 RECOMPILE_HEADROOM = static_cast<u32>(_1mb);
static constexpr u32 MAX_BLOCK_INSTS = 256;

static u8* recPtr = nullptr;
static u8* recPtrEnd = nullptr;
static ArmConstantPool s_const_pool;

// --------------------------------------------------------------------------------------
//  recLUT block-lookup table (mirrors aR5900.cpp / x86 iR3000A.cpp)
// --------------------------------------------------------------------------------------
// Two-level guest-PC -> host-block lookup. recLUT[pc>>16] holds a per-64 KB-page base,
// pre-biased so that *(uptr*)(recLUT[pc>>16] + pc*2) is the one host-pointer slot for
// that 4-byte guest word. A slot holds: a compiled block entry, 0 (needs compile), or
// IOP_UNMAPPED (guest page not backed by RAM/ROM — should never be executed).
alignas(4096) static uptr recLUT[0x10000];

struct IopJumpCacheEntry
{
	u32 pc;
	u32 off; // byte offset from SysMemory::GetIOPRec() (IOPrecSize = 32 MB < 4 GB)
};
static_assert(sizeof(IopJumpCacheEntry) == 8);
static constexpr u32 kIopJumpCacheSize = 1024;
alignas(4096) static IopJumpCacheEntry s_iopJumpCache[kIopJumpCacheSize];

static __fi u32 iopJumpCacheIdx(u32 pc)
{
	return (pc >> 2) & (kIopJumpCacheSize - 1);
}

// Compact 1-byte-per-512-byte-chunk code-presence table (4 KB for 2 MB PS2 IOP RAM; 16 KB max for 8 MB arcade).
static constexpr u32 kMaxIopCodeLines = (0x800000u >> 9); // 16384 bytes (PS2 uses first 4096 = 4 KB)
alignas(64) static u8 s_iopCodeLines[kMaxIopCodeLines];
static std::vector<std::pair<u32, u32>> s_iopLineBlocks[kMaxIopCodeLines];
// Compiled IOP blocks always assume Status.IsC == 0 (skipping CP0.Status checks on every SW/SH/SB).
// When guest code sets Status.IsC == 1 (cache flush), MTC0 exits to recExecuteBlock() which steps via
// the interpreter until IsC returns to 0, avoiding full 29 MB recLUT resets on every cache flush!
static bool iopRecNeedsReset = false;

static __fi bool recIopIsMtc0Status(u32 op)
{
	return (op >> 26) == 0x10 && ((op >> 21) & 0x1f) == 0x04 && ((op >> 11) & 0x1f) == 12;
}

// Direct block-to-block B branch chaining links keyed by target recLUT slot pointer.
struct IopBlockLink
{
	u8* patch_site;
	u8* fallback_site;
};
static std::unordered_map<uptr*, std::vector<IopBlockLink>> s_iopBlockLinks;

static u8* IopEnter = nullptr;
static u8* IopDispatcher = nullptr;
static u8* IopDispatcherDirect = nullptr;
static u8* IopDispatcherDirectMono = nullptr;
static u8* IopExit = nullptr;
static bool s_iop_ps1_mode = false;
static u32 s_iop_idle_pc = 0;

// Per-site monomorphic inline cache for IOP JR/JALR (gives each dynamic return its own A73 BTB slot).
static constexpr u32 kIopMonoICSize = 1024;
alignas(4096) static IopJumpCacheEntry s_iopMonoIC[kIopMonoICSize];
static u32 s_iopMonoICCursor = 0;

static void recClearJumpCache()
{
	for (u32 i = 0; i < kIopJumpCacheSize; i++)
		s_iopJumpCache[i] = {0xFFFFFFFFu, 0};
	for (u32 i = 0; i < kIopMonoICSize; i++)
		s_iopMonoIC[i] = {0xFFFFFFFFu, 0};
}

static void recClearJumpCacheRange(u32 addr, u32 size_words)
{
	if (size_words >= (kIopJumpCacheSize >> 1))
	{
		recClearJumpCache();
		return;
	}
	const u32 lo_p = addr & 0x1FFFFFFCu;
	const u32 end = addr + size_words * 4;
	const u32 end_p = lo_p + size_words * 4;
	for (u32 pc = addr & ~3u; pc < end; pc += 4)
	{
		IopJumpCacheEntry& e = s_iopJumpCache[iopJumpCacheIdx(pc)];
		if ((e.pc & 0x1FFFFFFFu) == (pc & 0x1FFFFFFFu))
			e.pc = 0xFFFFFFFFu;
	}
	const u32 n = std::min(s_iopMonoICCursor, kIopMonoICSize);
	const uint32x4_t v_mask = vdupq_n_u32(0x1FFFFFFFu);
	const uint32x4_t v_lo = vdupq_n_u32(lo_p);
	const uint32x4_t v_len = vdupq_n_u32(end_p - lo_p);
	u32 i = 0;
	for (; i + 3u < n; i += 4u)
	{
		const uint32x4x2_t entries = vld2q_u32(reinterpret_cast<const uint32_t*>(&s_iopMonoIC[i]));
		const uint32x4_t cp = vandq_u32(entries.val[0], v_mask);
		const uint32x4_t hit = vcltq_u32(vsubq_u32(cp, v_lo), v_len);
		if (vmaxvq_u32(hit) == 0) [[likely]]
			continue;
		for (u32 k = 0; k < 4u; k++)
		{
			const u32 c = s_iopMonoIC[i + k].pc & 0x1FFFFFFFu;
			if (c >= lo_p && c < end_p)
				s_iopMonoIC[i + k].pc = 0xFFFFFFFFu;
		}
	}
	for (; i < n; i++)
	{
		const u32 cp = s_iopMonoIC[i].pc & 0x1FFFFFFFu;
		if (cp >= lo_p && cp < end_p)
			s_iopMonoIC[i].pc = 0xFFFFFFFFu;
	}
}

static void recIopUnlinkSlot(uptr* slot)
{
	auto it = s_iopBlockLinks.find(slot);
	if (it == s_iopBlockLinks.end())
		return;
	for (const IopBlockLink& link : it->second)
		armEmitJmpPtr(link.patch_site, link.fallback_site, true);
	s_iopBlockLinks.erase(it);
}

static uptr* recRAM = nullptr;
static void recGenIopDispatchers()
{
	armSetAsmPtr(recPtr, recPtrEnd - recPtr, &s_const_pool);
	IopEnter = armStartBlock();
	// Entry signature: void (*)(uptr first_fn) — saves x19-x28+LR, pins:
	//   x19 = &psxRegs, x20 = iopMem->Main, x21 = s_iopCodeLines (4 KB 64B-line SMC bitmap),
	//   x22 = s_iopJumpCache, x23-x28 = 6-slot IOP GPR register cache (w23-w28).
	armAsm->Stp(RESTATEPTR, a64::lr, a64::MemOperand(a64::sp, -96, a64::PreIndex));
	armAsm->Stp(a64::x20, a64::x21, a64::MemOperand(a64::sp, 16));
	armAsm->Stp(a64::x22, a64::x23, a64::MemOperand(a64::sp, 32));
	armAsm->Stp(a64::x24, a64::x25, a64::MemOperand(a64::sp, 48));
	armAsm->Stp(a64::x26, a64::x27, a64::MemOperand(a64::sp, 64));
	armAsm->Str(a64::x28, a64::MemOperand(a64::sp, 80));
	armMoveAddressToReg(RESTATEPTR, &psxRegs);
	armLoadPtr(a64::x20, &iopMem);
	constexpr u32 kMainOff = static_cast<u32>(offsetof(IopVM_MemoryAllocMess, Main));
	if constexpr (kMainOff != 0)
		armAsm->Add(a64::x20, a64::x20, kMainOff);
	armMoveAddressToReg(a64::x21, s_iopCodeLines);
	armMoveAddressToReg(a64::x22, s_iopJumpCache);
	armAsm->Br(RXARG1);

	a64::Label exit_lbl;
	a64::Label exit_write_pc_lbl;
	a64::Label jc_miss_lbl;
	IopDispatcher = armGetCurrentCodePointer();
	armAsm->Ldr(RWARG1, a64::MemOperand(RESTATEPTR, IOP_PC_OFFSET));
	// IopDispatcherDirect: caller passes target PC in RWARG1 (w0), avoiding store-to-load stall.
	u8* const iop_rec_base = SysMemory::GetIOPRec();
	IopDispatcherDirect = armGetCurrentCodePointer();
	// Direct-mapped index: (pc >> 2) & (kIopJumpCacheSize - 1) (1-cycle UBFX vs 3-insn fold-hash).
	static_assert(kIopJumpCacheSize == 1024);
	armAsm->Ubfx(RWARG2, RWARG1, 2, 10);
	armAsm->Add(RXARG2, a64::x22, a64::Operand(RXARG2, a64::LSL, 3));
	armAsm->Ldp(a64::w3, a64::w4, a64::MemOperand(RXARG2));
	armMoveAddressToReg(a64::x5, iop_rec_base);
	armAsm->Cmp(a64::w3, RWARG1);
	armAsm->B(&jc_miss_lbl, a64::ne);
	armAsm->Add(a64::x4, a64::x4, a64::x5);
	armAsm->Br(a64::x4);

	// On s_iopJumpCache miss, resolve via recLUT in JIT to avoid a full callee-saved C++ round-trip.
	armAsm->Bind(&jc_miss_lbl);
	armAsm->Lsr(a64::x5, RXARG1, 16);
	armMoveAddressToReg(a64::x3, recLUT);
	armAsm->Ldr(a64::x3, a64::MemOperand(a64::x3, a64::x5, a64::LSL, 3));
	armAsm->Add(a64::x3, a64::x3, a64::Operand(RXARG1, a64::LSL, 1));
	armAsm->Ldr(a64::x4, a64::MemOperand(a64::x3));
	armAsm->Cmp(a64::x4, 1); // <= IOP_UNMAPPED (1): uncompiled or unmapped
	armAsm->B(&exit_write_pc_lbl, a64::ls);
	armMoveAddressToReg(a64::x5, iop_rec_base);
	armAsm->Sub(a64::x5, a64::x4, a64::x5);
	armAsm->Stp(RWARG1, a64::w5, a64::MemOperand(RXARG2));
	armAsm->Br(a64::x4);

	// IopDispatcherDirectMono: x0 = target pc, x1 = caller's s_iopMonoIC slot.
	// Checks s_iopJumpCache -> recLUT, populates *x1 for subsequent direct hits.
	a64::Label mono_jc_miss;
	IopDispatcherDirectMono = armGetCurrentCodePointer();
	armAsm->Ubfx(a64::w6, RWARG1, 2, 10);
	armAsm->Add(a64::x6, a64::x22, a64::Operand(a64::x6, a64::LSL, 3));
	armAsm->Ldp(a64::w3, a64::w4, a64::MemOperand(a64::x6));
	armMoveAddressToReg(a64::x5, iop_rec_base);
	armAsm->Cmp(a64::w3, RWARG1);
	armAsm->B(&mono_jc_miss, a64::ne);
	armAsm->Stp(RWARG1, a64::w4, a64::MemOperand(RXARG2));
	armAsm->Add(a64::x4, a64::x4, a64::x5);
	armAsm->Br(a64::x4);
	armAsm->Bind(&mono_jc_miss);
	armAsm->Lsr(a64::x5, RXARG1, 16);
	armMoveAddressToReg(a64::x3, recLUT);
	armAsm->Ldr(a64::x3, a64::MemOperand(a64::x3, a64::x5, a64::LSL, 3));
	armAsm->Add(a64::x3, a64::x3, a64::Operand(RXARG1, a64::LSL, 1));
	armAsm->Ldr(a64::x4, a64::MemOperand(a64::x3));
	armAsm->Cmp(a64::x4, 1);
	armAsm->B(&exit_write_pc_lbl, a64::ls);
	armMoveAddressToReg(a64::x5, iop_rec_base);
	armAsm->Sub(a64::x5, a64::x4, a64::x5);
	armAsm->Stp(RWARG1, a64::w5, a64::MemOperand(a64::x6));
	armAsm->Stp(RWARG1, a64::w5, a64::MemOperand(RXARG2));
	armAsm->Br(a64::x4);

	armAsm->Bind(&exit_write_pc_lbl);
	armAsm->Str(RWARG1, a64::MemOperand(RESTATEPTR, IOP_PC_OFFSET));
	IopExit = armGetCurrentCodePointer();
	armAsm->Bind(&exit_lbl);
	armAsm->Ldr(a64::x28, a64::MemOperand(a64::sp, 80));
	armAsm->Ldp(a64::x26, a64::x27, a64::MemOperand(a64::sp, 64));
	armAsm->Ldp(a64::x24, a64::x25, a64::MemOperand(a64::sp, 48));
	armAsm->Ldp(a64::x22, a64::x23, a64::MemOperand(a64::sp, 32));
	armAsm->Ldp(a64::x20, a64::x21, a64::MemOperand(a64::sp, 16));
	armAsm->Ldp(RESTATEPTR, a64::lr, a64::MemOperand(a64::sp, 96, a64::PostIndex));
	armAsm->Ret();
	recPtr = armEndBlock();
}

static std::vector<uptr> recLutReserve;
static std::vector<uptr> recLutUnmapped;
static size_t recLutEntries = 0;
static uptr* recROM = nullptr;
static uptr* recROM1 = nullptr;
static uptr* recROM2 = nullptr;

static constexpr uptr IOP_UNMAPPED = 1;

static __fi uptr* recPtrToBlock(u32 pc)
{
	return reinterpret_cast<uptr*>(recLUT[pc >> 16] + pc * (sizeof(uptr) / 4));
}

static bool iopRecExecuting = false;

// Raised by a block compiled as an idle loop each time it runs, and consumed by
// recExecuteBlock, which does the actual skip (see recIopIdleSkip).
static bool s_iop_idle_hit = false;

static void recResetRaw();
static void recRecompile(u32 startpc);

// Associate one 64 KB guest page with the slot array `mapbase`, biased so recPtrToBlock
// lands at the right element. Direct port of x86 recLUT_SetPage / aR5900.cpp.
static void recLUT_SetPage(uptr* mapbase, uint pagebase, uint pageidx, uint mappage)
{
	const uint page = pagebase + pageidx;
	pxAssert(page < 0x10000);
	recLUT[page] = reinterpret_cast<uptr>(&mapbase[(static_cast<s32>(mappage) - static_cast<s32>(page)) << 14]);
}

static void recReserveLUT()
{
	recLutEntries = (Ps2MemSize::ExposedIopRam + Ps2MemSize::Rom + Ps2MemSize::Rom1 + Ps2MemSize::Rom2) / 4;
	recLutReserve.assign(recLutEntries, 0);
	recLutUnmapped.assign(_64kb / 4, IOP_UNMAPPED);

	uptr* basepos = recLutReserve.data();
	recRAM = basepos;
	basepos += (Ps2MemSize::ExposedIopRam / 4);
	recROM = basepos;
	basepos += (Ps2MemSize::Rom / 4);
	recROM1 = basepos;
	basepos += (Ps2MemSize::Rom1 / 4);
	recROM2 = basepos;
	basepos += (Ps2MemSize::Rom2 / 4);

	uptr* const unmapped = recLutUnmapped.data();
	for (int i = 0; i < 0x10000; i++)
		recLUT_SetPage(unmapped, i, 0, 0);

	// IOP RAM is mirrored at segments 0x0000 / 0x8000 / 0xa000; 0x80 pages (8 MB worth)
	// masked down to the actual RAM size so extra-RAM and 2 MB configs both alias right.
	for (int i = 0; i < 0x80; i++)
	{
		const u32 mask = (Ps2MemSize::ExposedIopRam / _64kb) - 1;
		recLUT_SetPage(recRAM, 0x0000, i, i & mask);
		recLUT_SetPage(recRAM, 0x8000, i, i & mask);
		recLUT_SetPage(recRAM, 0xa000, i, i & mask);
	}

	for (int i = 0x1fc0; i < 0x2000; i++)
	{
		recLUT_SetPage(recROM, 0x0000, i, i - 0x1fc0);
		recLUT_SetPage(recROM, 0x8000, i, i - 0x1fc0);
		recLUT_SetPage(recROM, 0xa000, i, i - 0x1fc0);
	}

	for (int i = 0x1e00; i < 0x1e40; i++)
	{
		recLUT_SetPage(recROM1, 0x0000, i, i - 0x1e00);
		recLUT_SetPage(recROM1, 0x8000, i, i - 0x1e00);
		recLUT_SetPage(recROM1, 0xa000, i, i - 0x1e00);
	}

	for (int i = 0x1e40; i < 0x1e48; i++)
	{
		recLUT_SetPage(recROM2, 0x0000, i, i - 0x1e40);
		recLUT_SetPage(recROM2, 0x8000, i, i - 0x1e40);
		recLUT_SetPage(recROM2, 0xa000, i, i - 0x1e40);
	}
}

// Reset every mapped slot to 0 (needs compile). Unmapped slots keep IOP_UNMAPPED.
static void recClearLUT()
{
	if (!recLutReserve.empty())
		std::memset(recLutReserve.data(), 0, recLutReserve.size() * sizeof(uptr));
	for (uptr& slot : recLutUnmapped)
		slot = IOP_UNMAPPED;
}

static void recReserve()
{
	recPtr = SysMemory::GetIOPRec();
	recPtrEnd = SysMemory::GetIOPRecEnd() - IOP_CONSTPOOL_SIZE;
	s_const_pool.Init(recPtrEnd, IOP_CONSTPOOL_SIZE);
	recReserveLUT();
}

static void recShutdown()
{
	s_const_pool.Destroy();
	recLutReserve.clear();
	recLutReserve.shrink_to_fit();
	recLutUnmapped.clear();
	recLutUnmapped.shrink_to_fit();
	recRAM = recROM = recROM1 = recROM2 = nullptr;
	recPtr = nullptr;
	recPtrEnd = nullptr;
}

static void recResetRaw()
{
	recPtr = SysMemory::GetIOPRec();
	s_const_pool.Reset();
	s_iopBlockLinks.clear();
	std::memset(s_iopCodeLines, 0, sizeof(s_iopCodeLines));
	for (auto& vec : s_iopLineBlocks)
		vec.clear();
	R3000A::ClearImportCache();
	recGenIopDispatchers();
	recClearLUT();
	s_iopMonoICCursor = 0;
	recClearJumpCache();
	iopRecNeedsReset = false;
}

static void recResetIOP()
{
	if (iopRecExecuting)
	{
		// Defer: don't rewind the cache under a running block. The recExecuteBlock loop
		// performs the reset between block calls.
		iopRecNeedsReset = true;
		return;
	}
	recResetRaw();
}

// --------------------------------------------------------------------------------------
//  Emit helpers
// --------------------------------------------------------------------------------------

// Emit psxRegs.code = op; then call the IOP interpreter handler for `op` (psxBSC, the
// R3000A primary-opcode dispatch table). Used for delay-slot ops we have no native
// generator for. The handler reads its operands from psxRegs.code and does NOT advance
// pc or charge a cycle (execI does that in the interpreter), so it is safe in a delay
// slot. RESTATEPTR(x19) is callee-saved across the call. Must not be used for a branch
// op (psxBSC for a branch would call doBranch → nested delay slot + pc write); the block
// compiler bails such cases to the interpreter.
// 6-slot per-block IOP GPR register cache in AAPCS64 callee-saved w23..w28.
// Saved/restored once in IopEnter/IopExit; flushed & killed on block exit and before
// any inline interpreter / IRX import call.
struct IopGprCacheEntry
{
	u8 guest = 0xff;
	bool dirty = false;
	u32 age = 0;
};
struct IopGprCacheState
{
	IopGprCacheEntry entries[6];
	u32 age = 1;
};
static constexpr int IOP_GPR_CACHE_REGS[6] = {23, 24, 25, 26, 27, 28};
static IopGprCacheState s_iopCache;

// Lightweight per-block constant propagation (handles LUI + LW/SW folding and const ALU).
struct IopConstState
{
	bool known[32];
	u32 val[32];
};
static IopConstState s_iopConst;

static __fi void iopConstReset()
{
	std::memset(&s_iopConst, 0, sizeof(s_iopConst));
	s_iopConst.known[0] = true;
	s_iopConst.val[0] = 0;
}

static __fi void iopConstSet(u32 reg, u32 value)
{
	if (reg != 0 && reg < 32)
	{
		s_iopConst.known[reg] = true;
		s_iopConst.val[reg] = value;
	}
}

static __fi void iopConstKill(u32 reg)
{
	if (reg != 0 && reg < 32)
		s_iopConst.known[reg] = false;
}

// Out-of-line cold stub emitter for loads, stores, and SMC invalidation (keeps hot path straight-line).
enum class IopColdKind : u8
{
	Load,
	Store,
	Smc,
	ChainFallback,
};
struct IopColdStub
{
	IopColdKind kind;
	u8 bits;
	bool sign;
	bool has_dst;
	bool has_vaddr_imm;
	u32 vaddr_imm;
	a64::Label entry;
	a64::Label resume;
	a64::Register reg; // dst for Load, val for Store
};
// deque guarantees stable a64::Label addresses across appends (VIXL keeps Label* pointers).
static std::deque<IopColdStub> s_iopColdStubs;

static void iopMovW(const a64::Register& dst, const a64::Register& src);
static void recIopSmcInvalidate(u32 paddr);

static void iopEmitColdStubs()
{
	for (IopColdStub& stub : s_iopColdStubs)
	{
		armAsm->Bind(&stub.entry);
		switch (stub.kind)
		{
			case IopColdKind::Load:
			{
				if (stub.has_vaddr_imm)
					armAsm->Mov(RWARG1, stub.vaddr_imm);
				const void* fn = (stub.bits == 8)  ? reinterpret_cast<const void*>(&iopMemRead8) :
				                 (stub.bits == 16) ? reinterpret_cast<const void*>(&iopMemRead16) :
				                                     reinterpret_cast<const void*>(&iopMemRead32);
				armEmitCall(fn);
				if (stub.has_dst)
				{
					switch (stub.bits)
					{
						case 8:  stub.sign ? armAsm->Sxtb(stub.reg, RWRET) : armAsm->Uxtb(stub.reg, RWRET); break;
						case 16: stub.sign ? armAsm->Sxth(stub.reg, RWRET) : armAsm->Uxth(stub.reg, RWRET); break;
						case 32: iopMovW(stub.reg, RWRET); break;
					}
				}
				armAsm->B(&stub.resume);
				break;
			}
			case IopColdKind::Store:
			{
				if (stub.has_vaddr_imm)
					armAsm->Mov(RWARG1, stub.vaddr_imm);
				iopMovW(RWARG2, stub.reg);
				const void* fn = (stub.bits == 8)  ? reinterpret_cast<const void*>(&iopMemWrite8) :
				                 (stub.bits == 16) ? reinterpret_cast<const void*>(&iopMemWrite16) :
				                                     reinterpret_cast<const void*>(&iopMemWrite32);
				armEmitCall(fn);
				armAsm->B(&stub.resume);
				break;
			}
			case IopColdKind::Smc:
			{
				// RWARG3 holds paddr on dynamic stores; constant-address stores pass vaddr_imm.
				if (stub.has_vaddr_imm)
					armAsm->Mov(RWARG1, stub.vaddr_imm);
				else
					armAsm->Mov(RWARG1, RWARG3);
				armEmitCall(reinterpret_cast<const void*>(&recIopSmcInvalidate));
				armAsm->B(&stub.resume);
				break;
			}
			case IopColdKind::ChainFallback:
			{
				armAsm->Mov(RWARG1, stub.vaddr_imm);
				armEmitJmp(IopDispatcherDirect);
				break;
			}
		}
	}
	s_iopColdStubs.clear();
}

static void recIopInvalidateBlockStart(u32 bstart)
{
	uptr* slot = &recRAM[bstart >> 2];
	if (*slot == 0)
		return;
	recIopUnlinkSlot(slot);
	*slot = 0;
	recClearJumpCacheRange(bstart, 1);
}

// Cold SMC invalidation helper called from inline store path when s_iopCodeLines[paddr>>9] != 0.
static void recIopSmcInvalidate(u32 paddr)
{
	const u32 word_addr = paddr & ~3u;
	if (word_addr >= Ps2MemSize::ExposedIopRam)
		return;
	const u32 line = word_addr >> 9;
	auto& vec = s_iopLineBlocks[line];
	size_t out = 0;
	for (size_t i = 0; i < vec.size(); ++i)
	{
		const auto [bstart, bend] = vec[i];
		if (word_addr >= bstart && word_addr < bend)
			recIopInvalidateBlockStart(bstart);
		else
			vec[out++] = vec[i];
	}
	vec.resize(out);
	if (vec.empty())
		s_iopCodeLines[line] = 0;
	recIopInvalidateBlockStart(word_addr);
}

static __fi a64::MemOperand iopGpr(u32 n) { return a64::MemOperand(RESTATEPTR, IOP_GPR_OFFSET(n)); }
static __fi a64::MemOperand iopHi() { return a64::MemOperand(RESTATEPTR, IOP_HI_OFFSET); }
static __fi a64::MemOperand iopLo() { return a64::MemOperand(RESTATEPTR, IOP_LO_OFFSET); }

static void iopCacheReset()
{
	s_iopCache = {};
	iopConstReset();
}

static int iopCacheFind(u32 guest)
{
	if (guest == 0 || guest >= 32)
		return -1;
	for (size_t i = 0; i < std::size(s_iopCache.entries); i++)
	{
		if (s_iopCache.entries[i].guest == guest)
			return static_cast<int>(i);
	}
	return -1;
}

static void iopCacheFlushEntry(size_t i)
{
	IopGprCacheEntry& e = s_iopCache.entries[i];
	if (e.guest != 0xff && e.dirty)
	{
		armAsm->Str(armWRegister(IOP_GPR_CACHE_REGS[i]), iopGpr(e.guest));
		e.dirty = false;
	}
}

static void iopCacheEmitFlushImpl(bool clear_dirty)
{
	// Pair adjacent (g, g+1) dirty guest GPRs into single 64-bit STP to halve A73 decode/AGU ops.
	int slot_for_guest[32];
	for (int& s : slot_for_guest)
		s = -1;
	for (size_t i = 0; i < std::size(s_iopCache.entries); i++)
	{
		const IopGprCacheEntry& e = s_iopCache.entries[i];
		if (e.guest != 0xff && e.guest < 32 && e.dirty)
			slot_for_guest[e.guest] = static_cast<int>(i);
	}
	for (u32 g = 1; g < 32; g++)
	{
		const int s0 = slot_for_guest[g];
		if (s0 < 0)
			continue;
		if (g + 1 < 32 && slot_for_guest[g + 1] >= 0)
		{
			const int s1 = slot_for_guest[g + 1];
			armAsm->Stp(armWRegister(IOP_GPR_CACHE_REGS[s0]), armWRegister(IOP_GPR_CACHE_REGS[s1]), iopGpr(g));
			if (clear_dirty)
			{
				s_iopCache.entries[s0].dirty = false;
				s_iopCache.entries[s1].dirty = false;
			}
			g++;
		}
		else
		{
			armAsm->Str(armWRegister(IOP_GPR_CACHE_REGS[s0]), iopGpr(g));
			if (clear_dirty)
				s_iopCache.entries[s0].dirty = false;
		}
	}
}

static void iopCacheFlushAll()
{
	iopCacheEmitFlushImpl(true);
}

static void iopCacheEmitFlushAll()
{
	iopCacheEmitFlushImpl(false);
}

static void iopCacheFlushAndKillAll()
{
	iopCacheFlushAll();
	iopCacheReset();
}

static size_t iopCacheAlloc(u32 guest, u32 pin_a = 0xff, u32 pin_b = 0xff)
{
	const int found = iopCacheFind(guest);
	if (found >= 0)
	{
		s_iopCache.entries[found].age = s_iopCache.age++;
		return static_cast<size_t>(found);
	}
	for (size_t i = 0; i < std::size(s_iopCache.entries); i++)
	{
		if (s_iopCache.entries[i].guest == 0xff)
		{
			s_iopCache.entries[i] = {static_cast<u8>(guest), false, s_iopCache.age++};
			return i;
		}
	}
	size_t victim = 0;
	u32 best_age = UINT32_MAX;
	for (size_t i = 0; i < std::size(s_iopCache.entries); i++)
	{
		const u8 g = s_iopCache.entries[i].guest;
		if (g == pin_a || g == pin_b)
			continue;
		if (s_iopCache.entries[i].age < best_age)
		{
			best_age = s_iopCache.entries[i].age;
			victim = i;
		}
	}
	iopCacheFlushEntry(victim);
	s_iopCache.entries[victim] = {static_cast<u8>(guest), false, s_iopCache.age++};
	return victim;
}

static const a64::Register& iopCacheLoad(u32 guest)
{
	if (guest == 0)
		return a64::wzr;
	const int found = iopCacheFind(guest);
	const bool hit = (found >= 0);
	const size_t idx = hit ? static_cast<size_t>(found) : iopCacheAlloc(guest);
	s_iopCache.entries[idx].age = s_iopCache.age++;
	const a64::Register& reg = armWRegister(IOP_GPR_CACHE_REGS[idx]);
	if (!hit)
		armAsm->Ldr(reg, iopGpr(guest));
	return reg;
}

static const a64::Register& iopCacheDest(u32 guest, u32 pin_a = 0xff, u32 pin_b = 0xff)
{
	const size_t idx = iopCacheAlloc(guest, pin_a, pin_b);
	s_iopCache.entries[idx].dirty = true;
	s_iopCache.entries[idx].age = s_iopCache.age++;
	return armWRegister(IOP_GPR_CACHE_REGS[idx]);
}

static void recEmitInterpInline(u32 op)
{
	iopCacheFlushAndKillAll();
	armAsm->Mov(RWARG1, op);
	armAsm->Str(RWARG1, a64::MemOperand(RESTATEPTR, IOP_CODE_OFFSET));
	const u32 opcode = op >> 26;
	const u32 rs = (op >> 21) & 0x1f;
	const u32 funct = op & 0x3f;
	void (*fn)() = psxBSC[opcode];
	if (opcode == 0x10)
		fn = psxCP0[rs];
	else if (opcode == 0x12)
		fn = psxCP2[funct];
	armEmitCall(reinterpret_cast<const void*>(fn));
}

// psxRegs.pc = imm (block fallthrough / resume target).
static void recEmitWritePc(u32 pc)
{
	armAsm->Mov(RWARG1, pc);
	armAsm->Str(RWARG1, a64::MemOperand(RESTATEPTR, IOP_PC_OFFSET));
}

// --------------------------------------------------------------------------------------
//  Native integer generators (Phase 6.3)
// --------------------------------------------------------------------------------------
// 32-bit MIPS-I integer ops — a strict subset of the EE arith generators
// (pcsx2/arm64/aR5900Arith.cpp + aR5900MultDiv.cpp), but with 32-bit GPRs (no
// sign-extend-to-64) and 32-bit HI/LO. Semantics mirror R3000AOpcodeTables.cpp exactly.
//
// No register allocator yet: each source GPR is read from psxRegs (via RESTATEPTR =
// &psxRegs), the result computed in a scratch W-reg, and stored straight back. GPR[0]
// ($zero) writes are discarded, like the interpreter.
//
// Scratch discipline (see aR5900MultDiv.cpp): x17 (RSCRATCHADDR) is the only register
// removed from VIXL's scratch list by armStartBlock, so it is the safe manual scratch;
// x16 (RXVIXLSCRATCH) doubles as VIXL's macro temp, usable as a plain operand reg only
// when no live value must survive a macro that materialises an immediate.
static const a64::Register RSCRATCH = RSCRATCHADDR;
static const a64::Register RSCRATCHW = RSCRATCHADDR.W();
static const a64::Register RSCRATCH2W = RXVIXLSCRATCH.W();

static void iopMovW(const a64::Register& dst, const a64::Register& src)
{
	if (!dst.Is(src))
		armAsm->Mov(dst, src);
}

// --- I-type immediate ops -------------------------------------------------------------

// ADDI/ADDIU (0x08/0x09): Rt = Rs + (s16)imm. The interpreter never traps overflow, so
// these are identical in the JIT.
static void iopADDI(u32 rt, u32 rs, s32 imm)
{
	if (rt == 0)
		return;
	if (s_iopConst.known[rs])
	{
		const u32 res = s_iopConst.val[rs] + static_cast<u32>(imm);
		const a64::Register& dst = iopCacheDest(rt);
		armAsm->Mov(dst, res);
		iopConstSet(rt, res);
		return;
	}
	const a64::Register& src = iopCacheLoad(rs);
	const a64::Register& dst = iopCacheDest(rt, rs);
	if (imm != 0)
		armAsm->Add(dst, src, imm);
	else
		iopMovW(dst, src);
	iopConstKill(rt);
}

// SLTI (0x0A): Rt = (s32)Rs < (s32)imm
static void iopSLTI(u32 rt, u32 rs, s32 imm)
{
	if (rt == 0)
		return;
	if (s_iopConst.known[rs])
	{
		const u32 res = (static_cast<s32>(s_iopConst.val[rs]) < imm) ? 1u : 0u;
		armAsm->Mov(iopCacheDest(rt), res);
		iopConstSet(rt, res);
		return;
	}
	const a64::Register& src = iopCacheLoad(rs);
	const a64::Register& dst = iopCacheDest(rt, rs);
	armAsm->Cmp(src, imm);
	armAsm->Cset(dst, a64::lt);
	iopConstKill(rt);
}

// SLTIU (0x0B): Rt = (u32)Rs < (u32)(s32)imm. The signed-immediate cmp gives the right
// unsigned result because cmp/cmn set carry identically for the wrapped operand.
static void iopSLTIU(u32 rt, u32 rs, s32 imm)
{
	if (rt == 0)
		return;
	if (s_iopConst.known[rs])
	{
		const u32 res = (s_iopConst.val[rs] < static_cast<u32>(imm)) ? 1u : 0u;
		armAsm->Mov(iopCacheDest(rt), res);
		iopConstSet(rt, res);
		return;
	}
	const a64::Register& src = iopCacheLoad(rs);
	const a64::Register& dst = iopCacheDest(rt, rs);
	armAsm->Cmp(src, imm);
	armAsm->Cset(dst, a64::lo);
	iopConstKill(rt);
}

// ANDI/ORI/XORI (0x0C/0x0D/0x0E): Rt = Rs op (u16)imm (zero-extended).
static void iopANDI(u32 rt, u32 rs, u32 immu)
{
	if (rt == 0)
		return;
	if (immu == 0 || rs == 0)
	{
		const a64::Register& dst = iopCacheDest(rt);
		armAsm->Mov(dst, 0);
		iopConstSet(rt, 0);
		return;
	}
	if (s_iopConst.known[rs])
	{
		const u32 res = s_iopConst.val[rs] & immu;
		armAsm->Mov(iopCacheDest(rt), res);
		iopConstSet(rt, res);
		return;
	}
	const a64::Register& src = iopCacheLoad(rs);
	const a64::Register& dst = iopCacheDest(rt, rs);
	if (a64::Assembler::IsImmLogical(immu, 32))
		armAsm->And(dst, src, immu);
	else
	{
		armAsm->Mov(RSCRATCH2W, immu);
		armAsm->And(dst, src, RSCRATCH2W);
	}
	iopConstKill(rt);
}

static void iopORI(u32 rt, u32 rs, u32 immu)
{
	if (rt == 0)
		return;
	if (s_iopConst.known[rs])
	{
		const u32 res = s_iopConst.val[rs] | immu;
		armAsm->Mov(iopCacheDest(rt), res);
		iopConstSet(rt, res);
		return;
	}
	const a64::Register& src = iopCacheLoad(rs);
	const a64::Register& dst = iopCacheDest(rt, rs);
	if (immu == 0)
		iopMovW(dst, src);
	else if (a64::Assembler::IsImmLogical(immu, 32))
		armAsm->Orr(dst, src, immu);
	else
	{
		armAsm->Mov(RSCRATCH2W, immu);
		armAsm->Orr(dst, src, RSCRATCH2W);
	}
	iopConstKill(rt);
}

static void iopXORI(u32 rt, u32 rs, u32 immu)
{
	if (rt == 0)
		return;
	if (s_iopConst.known[rs])
	{
		const u32 res = s_iopConst.val[rs] ^ immu;
		armAsm->Mov(iopCacheDest(rt), res);
		iopConstSet(rt, res);
		return;
	}
	const a64::Register& src = iopCacheLoad(rs);
	const a64::Register& dst = iopCacheDest(rt, rs);
	if (immu == 0)
		iopMovW(dst, src);
	else if (a64::Assembler::IsImmLogical(immu, 32))
		armAsm->Eor(dst, src, immu);
	else
	{
		armAsm->Mov(RSCRATCH2W, immu);
		armAsm->Eor(dst, src, RSCRATCH2W);
	}
	iopConstKill(rt);
}

// LUI (0x0F): Rt = imm << 16
static void iopLUI(u32 rt, u32 imm)
{
	if (rt == 0)
		return;
	const u32 res = imm << 16;
	const a64::Register& dst = iopCacheDest(rt);
	armAsm->Mov(dst, res);
	iopConstSet(rt, res);
}

// --- R-type reg-reg ALU ops -----------------------------------------------------------

// ADD/ADDU (0x20/0x21): Rd = Rs + Rt (no overflow trap in the JIT).
static void iopADD(u32 rd, u32 rs, u32 rt)
{
	if (rd == 0)
		return;
	if (s_iopConst.known[rs] && s_iopConst.known[rt])
	{
		const u32 res = s_iopConst.val[rs] + s_iopConst.val[rt];
		armAsm->Mov(iopCacheDest(rd), res);
		iopConstSet(rd, res);
		return;
	}
	if (rs == 0 || rt == 0)
	{
		const u32 single = (rs == 0) ? rt : rs;
		const a64::Register& src = iopCacheLoad(single);
		iopMovW(iopCacheDest(rd, single), src);
		iopConstKill(rd);
		return;
	}
	const a64::Register& lhs = iopCacheLoad(rs);
	const a64::Register& rhs = (rs == rt) ? lhs : iopCacheLoad(rt);
	const a64::Register& dst = iopCacheDest(rd, rs, rt);
	armAsm->Add(dst, lhs, rhs);
	iopConstKill(rd);
}

// SUB/SUBU (0x22/0x23): Rd = Rs - Rt.
static void iopSUB(u32 rd, u32 rs, u32 rt)
{
	if (rd == 0)
		return;
	if (rs == rt) { armAsm->Mov(iopCacheDest(rd), 0); iopConstSet(rd, 0); return; }
	if (s_iopConst.known[rs] && s_iopConst.known[rt])
	{
		const u32 res = s_iopConst.val[rs] - s_iopConst.val[rt];
		armAsm->Mov(iopCacheDest(rd), res);
		iopConstSet(rd, res);
		return;
	}
	if (rt == 0)
	{
		const a64::Register& src = iopCacheLoad(rs);
		iopMovW(iopCacheDest(rd, rs), src);
		iopConstKill(rd);
		return;
	}
	if (rs == 0)
	{
		const a64::Register& src = iopCacheLoad(rt);
		armAsm->Neg(iopCacheDest(rd, rt), src);
		iopConstKill(rd);
		return;
	}
	const a64::Register& lhs = iopCacheLoad(rs);
	const a64::Register& rhs = iopCacheLoad(rt);
	armAsm->Sub(iopCacheDest(rd, rs, rt), lhs, rhs);
	iopConstKill(rd);
}

// AND (0x24).
static void iopAND(u32 rd, u32 rs, u32 rt)
{
	if (rd == 0)
		return;
	if (rs == 0 || rt == 0) { armAsm->Mov(iopCacheDest(rd), 0); iopConstSet(rd, 0); return; }
	if (s_iopConst.known[rs] && s_iopConst.known[rt])
	{
		const u32 res = s_iopConst.val[rs] & s_iopConst.val[rt];
		armAsm->Mov(iopCacheDest(rd), res);
		iopConstSet(rd, res);
		return;
	}
	if (rs == rt)
	{
		const a64::Register& src = iopCacheLoad(rs);
		iopMovW(iopCacheDest(rd, rs), src);
		iopConstKill(rd);
		return;
	}
	const a64::Register& lhs = iopCacheLoad(rs);
	const a64::Register& rhs = iopCacheLoad(rt);
	armAsm->And(iopCacheDest(rd, rs, rt), lhs, rhs);
	iopConstKill(rd);
}

// OR (0x25).
static void iopOR(u32 rd, u32 rs, u32 rt)
{
	if (rd == 0)
		return;
	if (s_iopConst.known[rs] && s_iopConst.known[rt])
	{
		const u32 res = s_iopConst.val[rs] | s_iopConst.val[rt];
		armAsm->Mov(iopCacheDest(rd), res);
		iopConstSet(rd, res);
		return;
	}
	if (rs == 0 || rt == 0 || rs == rt)
	{
		const u32 single = (rs == 0) ? rt : rs;
		const a64::Register& src = iopCacheLoad(single);
		iopMovW(iopCacheDest(rd, single), src);
		iopConstKill(rd);
		return;
	}
	const a64::Register& lhs = iopCacheLoad(rs);
	const a64::Register& rhs = iopCacheLoad(rt);
	armAsm->Orr(iopCacheDest(rd, rs, rt), lhs, rhs);
	iopConstKill(rd);
}

// XOR (0x26).
static void iopXOR(u32 rd, u32 rs, u32 rt)
{
	if (rd == 0)
		return;
	if (rs == rt) { armAsm->Mov(iopCacheDest(rd), 0); iopConstSet(rd, 0); return; }
	if (s_iopConst.known[rs] && s_iopConst.known[rt])
	{
		const u32 res = s_iopConst.val[rs] ^ s_iopConst.val[rt];
		armAsm->Mov(iopCacheDest(rd), res);
		iopConstSet(rd, res);
		return;
	}
	if (rs == 0 || rt == 0)
	{
		const u32 single = (rs == 0) ? rt : rs;
		const a64::Register& src = iopCacheLoad(single);
		iopMovW(iopCacheDest(rd, single), src);
		iopConstKill(rd);
		return;
	}
	const a64::Register& lhs = iopCacheLoad(rs);
	const a64::Register& rhs = iopCacheLoad(rt);
	armAsm->Eor(iopCacheDest(rd, rs, rt), lhs, rhs);
	iopConstKill(rd);
}

// NOR (0x27): Rd = ~(Rs | Rt).
static void iopNOR(u32 rd, u32 rs, u32 rt)
{
	if (rd == 0)
		return;
	if (s_iopConst.known[rs] && s_iopConst.known[rt])
	{
		const u32 res = ~(s_iopConst.val[rs] | s_iopConst.val[rt]);
		armAsm->Mov(iopCacheDest(rd), res);
		iopConstSet(rd, res);
		return;
	}
	if (rs == 0 || rt == 0 || rs == rt)
	{
		const u32 single = (rs == 0) ? rt : rs;
		const a64::Register& src = iopCacheLoad(single);
		armAsm->Mvn(iopCacheDest(rd, single), src);
		iopConstKill(rd);
		return;
	}
	const a64::Register& lhs = iopCacheLoad(rs);
	const a64::Register& rhs = iopCacheLoad(rt);
	const a64::Register& dst = iopCacheDest(rd, rs, rt);
	armAsm->Orr(dst, lhs, rhs);
	armAsm->Mvn(dst, dst);
	iopConstKill(rd);
}

// SLT (0x2A): Rd = (s32)Rs < (s32)Rt.
static void iopSLT(u32 rd, u32 rs, u32 rt)
{
	if (rd == 0)
		return;
	if (rs == rt) { armAsm->Mov(iopCacheDest(rd), 0); iopConstSet(rd, 0); return; }
	if (s_iopConst.known[rs] && s_iopConst.known[rt])
	{
		const u32 res = (static_cast<s32>(s_iopConst.val[rs]) < static_cast<s32>(s_iopConst.val[rt])) ? 1u : 0u;
		armAsm->Mov(iopCacheDest(rd), res);
		iopConstSet(rd, res);
		return;
	}
	if (rs == 0)
	{
		const a64::Register& rhs = iopCacheLoad(rt);
		const a64::Register& dst = iopCacheDest(rd, rt);
		armAsm->Cmp(rhs, 0);
		armAsm->Cset(dst, a64::gt);
		iopConstKill(rd);
		return;
	}
	if (rt == 0)
	{
		const a64::Register& lhs = iopCacheLoad(rs);
		const a64::Register& dst = iopCacheDest(rd, rs);
		armAsm->Cmp(lhs, 0);
		armAsm->Cset(dst, a64::lt);
		iopConstKill(rd);
		return;
	}
	const a64::Register& lhs = iopCacheLoad(rs);
	const a64::Register& rhs = iopCacheLoad(rt);
	const a64::Register& dst = iopCacheDest(rd, rs, rt);
	armAsm->Cmp(lhs, rhs);
	armAsm->Cset(dst, a64::lt);
	iopConstKill(rd);
}

// SLTU (0x2B): Rd = (u32)Rs < (u32)Rt.
static void iopSLTU(u32 rd, u32 rs, u32 rt)
{
	if (rd == 0)
		return;
	if (rs == rt || rt == 0) { armAsm->Mov(iopCacheDest(rd), 0); iopConstSet(rd, 0); return; }
	if (s_iopConst.known[rs] && s_iopConst.known[rt])
	{
		const u32 res = (s_iopConst.val[rs] < s_iopConst.val[rt]) ? 1u : 0u;
		armAsm->Mov(iopCacheDest(rd), res);
		iopConstSet(rd, res);
		return;
	}
	if (rs == 0)
	{
		const a64::Register& rhs = iopCacheLoad(rt);
		const a64::Register& dst = iopCacheDest(rd, rt);
		armAsm->Cmp(rhs, 0);
		armAsm->Cset(dst, a64::ne);
		iopConstKill(rd);
		return;
	}
	const a64::Register& lhs = iopCacheLoad(rs);
	const a64::Register& rhs = iopCacheLoad(rt);
	const a64::Register& dst = iopCacheDest(rd, rs, rt);
	armAsm->Cmp(lhs, rhs);
	armAsm->Cset(dst, a64::lo);
	iopConstKill(rd);
}

// --- Shifts ---------------------------------------------------------------------------
// 32-bit: amount masked to 5 bits. ARM64 W-reg variable shifts use the low 5 bits of the
// amount reg natively, matching MIPS.

// SLL (0x00).
static void iopSLL(u32 rd, u32 rt, u32 sa)
{
	if (rd == 0)
		return;
	if (s_iopConst.known[rt])
	{
		const u32 res = s_iopConst.val[rt] << sa;
		armAsm->Mov(iopCacheDest(rd), res);
		iopConstSet(rd, res);
		return;
	}
	const a64::Register& src = iopCacheLoad(rt);
	const a64::Register& dst = iopCacheDest(rd, rt);
	if (sa != 0)
		armAsm->Lsl(dst, src, sa);
	else
		iopMovW(dst, src);
	iopConstKill(rd);
}

// SRL (0x02).
static void iopSRL(u32 rd, u32 rt, u32 sa)
{
	if (rd == 0)
		return;
	if (s_iopConst.known[rt])
	{
		const u32 res = s_iopConst.val[rt] >> sa;
		armAsm->Mov(iopCacheDest(rd), res);
		iopConstSet(rd, res);
		return;
	}
	const a64::Register& src = iopCacheLoad(rt);
	const a64::Register& dst = iopCacheDest(rd, rt);
	if (sa != 0)
		armAsm->Lsr(dst, src, sa);
	else
		iopMovW(dst, src);
	iopConstKill(rd);
}

// SRA (0x03).
static void iopSRA(u32 rd, u32 rt, u32 sa)
{
	if (rd == 0)
		return;
	if (s_iopConst.known[rt])
	{
		const u32 res = static_cast<u32>(static_cast<s32>(s_iopConst.val[rt]) >> sa);
		armAsm->Mov(iopCacheDest(rd), res);
		iopConstSet(rd, res);
		return;
	}
	const a64::Register& src = iopCacheLoad(rt);
	const a64::Register& dst = iopCacheDest(rd, rt);
	if (sa != 0)
		armAsm->Asr(dst, src, sa);
	else
		iopMovW(dst, src);
	iopConstKill(rd);
}

// SLLV (0x04): Rd = Rt << (Rs & 31).
static void iopSLLV(u32 rd, u32 rt, u32 rs)
{
	if (rd == 0)
		return;
	if (rt == 0) { armAsm->Mov(iopCacheDest(rd), 0); iopConstSet(rd, 0); return; }
	iopConstKill(rd);
	if (rs == 0) { const a64::Register& src = iopCacheLoad(rt); iopMovW(iopCacheDest(rd, rt), src); return; }
	const a64::Register& src = iopCacheLoad(rt);
	const a64::Register& sh = iopCacheLoad(rs);
	armAsm->Lsl(iopCacheDest(rd, rt, rs), src, sh);
}

// SRLV (0x06): Rd = Rt >> (Rs & 31) (logical).
static void iopSRLV(u32 rd, u32 rt, u32 rs)
{
	if (rd == 0)
		return;
	if (rt == 0) { armAsm->Mov(iopCacheDest(rd), 0); iopConstSet(rd, 0); return; }
	iopConstKill(rd);
	if (rs == 0) { const a64::Register& src = iopCacheLoad(rt); iopMovW(iopCacheDest(rd, rt), src); return; }
	const a64::Register& src = iopCacheLoad(rt);
	const a64::Register& sh = iopCacheLoad(rs);
	armAsm->Lsr(iopCacheDest(rd, rt, rs), src, sh);
}

// SRAV (0x07): Rd = Rt >> (Rs & 31) (arithmetic).
static void iopSRAV(u32 rd, u32 rt, u32 rs)
{
	if (rd == 0)
		return;
	if (rt == 0) { armAsm->Mov(iopCacheDest(rd), 0); iopConstSet(rd, 0); return; }
	iopConstKill(rd);
	if (rs == 0) { const a64::Register& src = iopCacheLoad(rt); iopMovW(iopCacheDest(rd, rt), src); return; }
	const a64::Register& src = iopCacheLoad(rt);
	const a64::Register& sh = iopCacheLoad(rs);
	armAsm->Asr(iopCacheDest(rd, rt, rs), src, sh);
}

// --- HI/LO moves ----------------------------------------------------------------------

static void iopMFHI(u32 rd)
{
	if (rd == 0)
		return;
	iopConstKill(rd);
	armAsm->Ldr(iopCacheDest(rd), iopHi());
}

static void iopMFLO(u32 rd)
{
	if (rd == 0)
		return;
	iopConstKill(rd);
	armAsm->Ldr(iopCacheDest(rd), iopLo());
}

static void iopMTHI(u32 rs)
{
	if (rs == 0) { armAsm->Str(a64::wzr, iopHi()); return; }
	armAsm->Str(iopCacheLoad(rs), iopHi());
}

static void iopMTLO(u32 rs)
{
	if (rs == 0) { armAsm->Str(a64::wzr, iopLo()); return; }
	armAsm->Str(iopCacheLoad(rs), iopLo());
}

// --- Multiply / divide ----------------------------------------------------------------
// HI:LO = Rs * Rt (32x32->64). Unlike the R5900, the R3000A MULT/MULTU do NOT write Rd.

static void iopMult(bool sign, u32 rs, u32 rt)
{
	if (rs == 0 || rt == 0)
	{
		// hi is at index 32 (offset 128), lo at index 33 (offset 132): single 64-bit zero store.
		static_assert(IOP_LO_OFFSET == IOP_HI_OFFSET + 4, "IOP hi/lo must be adjacent");
		armAsm->Str(a64::xzr, iopHi());
		return;
	}
	const a64::Register& lhs = iopCacheLoad(rs);
	const a64::Register& rhs = (rs == rt) ? lhs : iopCacheLoad(rt);
	if (sign)
		armAsm->Smull(RSCRATCH, lhs, rhs);
	else
		armAsm->Umull(RSCRATCH, lhs, rhs);
	static_assert(IOP_LO_OFFSET == IOP_HI_OFFSET + 4, "IOP hi/lo must be adjacent");
	armAsm->Ror(RSCRATCH, RSCRATCH, 32); // [63:32]=LO, [31:0]=HI (matches little-endian HI@+0, LO@+4)
	armAsm->Str(RSCRATCH, iopHi());
}

// DIV (0x1A): signed. LO = Rs/Rt, HI = Rs%Rt. ARM SDIV reproduces the x86 INT_MIN/-1
// overflow quirk for free (quotient 0x80000000, remainder 0). Branchless ÷0 fixup:
// psxDIV(): Rt == 0 -> LO = (s32)Rs < 0 ? 1 : 0xFFFFFFFFu, HI = Rs.
static void iopDIV(u32 rs, u32 rt)
{
	if (rs == 0 && rt != 0)
	{
		const a64::Register& divisor = iopCacheLoad(rt);
		armAsm->Cmp(divisor, 0);
		armAsm->Csetm(RSCRATCHW, a64::eq); // 0/0 -> LO=0xFFFFFFFF, 0/nz -> LO=0
		armAsm->Str(RSCRATCHW, iopLo());
		armAsm->Str(a64::wzr, iopHi());
		return;
	}
	const a64::Register& dividend = iopCacheLoad(rs);
	const a64::Register& divisor = iopCacheLoad(rt);
	if (rs == rt && rs != 0)
	{
		armAsm->Mov(RSCRATCHW, 1);
		armAsm->Cmp(divisor, 0);
		armAsm->Csinv(RSCRATCHW, RSCRATCHW, a64::wzr, a64::ne); // nz/nz -> 1, 0/0 -> 0xFFFFFFFF
		armAsm->Str(RSCRATCHW, iopLo());
		armAsm->Str(a64::wzr, iopHi());
		return;
	}
	armAsm->Sdiv(RSCRATCHW, dividend, divisor); // quotient (÷0 -> 0)
	armAsm->Msub(RWARG3, RSCRATCHW, divisor, dividend); // remainder (÷0 -> dividend)
	armAsm->Str(RWARG3, iopHi());
	// Branchless ÷0 fixup (A73-BTB: saves L1 BTB slot): dividend < 0 ? +1 : -1.
	armAsm->Mov(RSCRATCH2W, 0xFFFFFFFFu);
	armAsm->Cmp(dividend, 0);
	armAsm->Csneg(RSCRATCH2W, RSCRATCH2W, RSCRATCH2W, a64::ge); // <0 -> +1, >=0 -> -1
	armAsm->Cmp(divisor, 0);
	armAsm->Csel(RSCRATCHW, RSCRATCH2W, RSCRATCHW, a64::eq);
	armAsm->Str(RSCRATCHW, iopLo());
}

// DIVU (0x1B): unsigned. ÷0: LO = 0xFFFFFFFF, HI = Rs. Single LO store.
static void iopDIVU(u32 rs, u32 rt)
{
	if (rs == 0 && rt != 0)
	{
		const a64::Register& divisor = iopCacheLoad(rt);
		armAsm->Cmp(divisor, 0);
		armAsm->Csetm(RSCRATCHW, a64::eq); // 0/0 -> LO=0xFFFFFFFF, 0/nz -> LO=0
		armAsm->Str(RSCRATCHW, iopLo());
		armAsm->Str(a64::wzr, iopHi());
		return;
	}
	const a64::Register& dividend = iopCacheLoad(rs);
	const a64::Register& divisor = iopCacheLoad(rt);
	armAsm->Udiv(RSCRATCHW, dividend, divisor); // quotient (÷0 -> 0)
	armAsm->Msub(RWARG3, RSCRATCHW, divisor, dividend); // remainder (÷0 -> dividend)
	armAsm->Str(RWARG3, iopHi());
	armAsm->Mov(RSCRATCH2W, 0xFFFFFFFFu);
	armAsm->Cmp(divisor, 0);
	armAsm->Csel(RSCRATCHW, RSCRATCH2W, RSCRATCHW, a64::eq);
	armAsm->Str(RSCRATCHW, iopLo());
}

// --- Load / store ---------------------------------------------------------------------
// IOP memory access goes through the iopMemRead/Write8/16/32 C++ helpers (no vtlb fastmem
// on the IOP). Each generator computes the effective address GPR[rs] + (s16)imm into
// RWARG1 and calls the helper; loads land the result in RWRET (w0). The helper call
// clobbers all caller-saved regs (incl. x16/x17 scratch), but RESTATEPTR=x19 is callee-
// saved and survives, and each generator reads its inputs from psxRegs fresh, so no
// cross-call state is held in scratch.
//
// The IOP ignores load-delay-slots (as does the x86 IOP rec), so writing GPR[rt] right
// after the load — and compiling the following op natively — is correct.

// Effective address GPR[rs] + (s16)imm into dst.W (mirrors armEmitEffectiveAddr).
static void iopEmitEffectiveAddr(const a64::Register& dst, u32 rs, s32 imm)
{
	if (rs == 0)
	{
		armAsm->Mov(dst.W(), imm);
		return;
	}
	const a64::Register& src = iopCacheLoad(rs);
	if (imm != 0)
		armAsm->Add(dst.W(), src, imm);
	else
		iopMovW(dst.W(), src);
}

// LB/LBU/LH/LHU/LW. The read is performed even when rt==0 (the access can have I/O side
// effects); only the GPR write is suppressed, matching psxLB..psxLW.
static void iopEmitLoad(u32 bits, bool sign, u32 rt, u32 rs, s32 imm)
{
	const u32 byte_size = bits >> 3;
	// Compile-time LUI / constant-address folding (Opt #8).
	if (s_iopConst.known[rs])
	{
		const u32 vaddr = s_iopConst.val[rs] + static_cast<u32>(imm);
		const u32 paddr = vaddr & 0x1fffffffu;
		const a64::Register* dst_ptr = (rt != 0) ? &iopCacheDest(rt) : nullptr;
		if (rt != 0)
			iopConstKill(rt);
		if (paddr + byte_size <= Ps2MemSize::ExposedIopRam)
		{
			if (dst_ptr)
			{
				const bool enc = (bits == 8)  ? (paddr < 4096u) :
				                 (bits == 16) ? ((paddr & 1u) == 0 && paddr < 8192u) :
				                                ((paddr & 3u) == 0 && paddr < 16384u);
				a64::MemOperand mem_op(a64::x20, paddr);
				if (!enc)
				{
					armAsm->Mov(RSCRATCH2W, paddr);
					mem_op = a64::MemOperand(a64::x20, RSCRATCH2W.X());
				}
				switch (bits)
				{
					case 8:  sign ? armAsm->Ldrsb(*dst_ptr, mem_op) : armAsm->Ldrb(*dst_ptr, mem_op); break;
					case 16: sign ? armAsm->Ldrsh(*dst_ptr, mem_op) : armAsm->Ldrh(*dst_ptr, mem_op); break;
					case 32: armAsm->Ldr(*dst_ptr, mem_op); break;
				}
			}
			return;
		}
		// Constant MMIO / ROM address: skip RAM check completely.
		armAsm->Mov(RWARG1, vaddr);
		const void* fn = (bits == 8)  ? reinterpret_cast<const void*>(&iopMemRead8) :
		                 (bits == 16) ? reinterpret_cast<const void*>(&iopMemRead16) :
		                                reinterpret_cast<const void*>(&iopMemRead32);
		armEmitCall(fn);
		if (dst_ptr)
		{
			switch (bits)
			{
				case 8:  sign ? armAsm->Sxtb(*dst_ptr, RWRET) : armAsm->Uxtb(*dst_ptr, RWRET); break;
				case 16: sign ? armAsm->Sxth(*dst_ptr, RWRET) : armAsm->Uxth(*dst_ptr, RWRET); break;
				case 32: iopMovW(*dst_ptr, RWRET); break;
			}
		}
		return;
	}

	iopEmitEffectiveAddr(RWARG1, rs, imm);
	const a64::Register* dst_ptr = (rt != 0) ? &iopCacheDest(rt, rs) : nullptr;
	if (rt != 0)
		iopConstKill(rt);

	// Inline fast-path for IOP physical RAM (0x00000000..0x001fffff across kuseg/kseg0/kseg1):
	// out-of-line cold stub (Opt #18) keeps the hot RAM path completely straight-line!
	IopColdStub& stub = s_iopColdStubs.emplace_back();
	stub.kind = IopColdKind::Load;
	stub.bits = static_cast<u8>(bits);
	stub.sign = sign;
	stub.has_dst = (dst_ptr != nullptr);
	stub.has_vaddr_imm = false;
	stub.vaddr_imm = 0;
	stub.reg = dst_ptr ? *dst_ptr : a64::wzr;

	armAsm->And(RWARG2, RWARG1, 0x1fffffffu);
	armAsm->Cmp(RWARG2, static_cast<u32>(Ps2MemSize::ExposedIopRam) - ((bits >> 3) - 1u));
	armAsm->B(a64::hs, &stub.entry);

	if (dst_ptr)
	{
		const a64::MemOperand mem_op(a64::x20, RXARG2);
		switch (bits)
		{
			case 8:  sign ? armAsm->Ldrsb(*dst_ptr, mem_op) : armAsm->Ldrb(*dst_ptr, mem_op); break;
			case 16: sign ? armAsm->Ldrsh(*dst_ptr, mem_op) : armAsm->Ldrh(*dst_ptr, mem_op); break;
			case 32: armAsm->Ldr(*dst_ptr, mem_op); break;
		}
	}
	armAsm->Bind(&stub.resume);
}

// SB/SH/SW.
static void iopEmitStore(u32 bits, u32 rt, u32 rs, s32 imm)
{
	const u32 byte_size = bits >> 3;
	const a64::Register& val = iopCacheLoad(rt);

	// Compile-time LUI / constant-address folding (Opt #8).
	if (s_iopConst.known[rs])
	{
		const u32 vaddr = s_iopConst.val[rs] + static_cast<u32>(imm);
		const u32 paddr = vaddr & 0x1fffffffu;
		if (paddr + byte_size <= Ps2MemSize::ExposedIopRam)
		{
			const bool enc = (bits == 8)  ? (paddr < 4096u) :
			                 (bits == 16) ? ((paddr & 1u) == 0 && paddr < 8192u) :
			                                ((paddr & 3u) == 0 && paddr < 16384u);
			a64::MemOperand mem_op(a64::x20, paddr);
			if (!enc)
			{
				armAsm->Mov(RSCRATCH2W, paddr);
				mem_op = a64::MemOperand(a64::x20, RSCRATCH2W.X());
			}
			switch (bits)
			{
				case 8:  armAsm->Strb(val, mem_op); break;
				case 16: armAsm->Strh(val, mem_op); break;
				case 32: armAsm->Str(val, mem_op); break;
			}

			// 4 KB 1-byte-per-512-byte SMC table check (x21 = s_iopCodeLines).
			const u32 line_off = paddr >> 9;
			if (line_off < 4096u)
				armAsm->Ldrb(RWARG4, a64::MemOperand(a64::x21, line_off));
			else
			{
				armAsm->Mov(RSCRATCH2W, line_off);
				armAsm->Ldrb(RWARG4, a64::MemOperand(a64::x21, RSCRATCH2W.X()));
			}
			IopColdStub& smc_stub = s_iopColdStubs.emplace_back();
			smc_stub.kind = IopColdKind::Smc;
			smc_stub.bits = 0;
			smc_stub.sign = false;
			smc_stub.has_dst = false;
			smc_stub.has_vaddr_imm = true;
			smc_stub.vaddr_imm = paddr;
			smc_stub.reg = a64::wzr;
			armAsm->Cbnz(RWARG4, &smc_stub.entry);
			armAsm->Bind(&smc_stub.resume);
			return;
		}
		// Constant MMIO address: skip RAM check completely.
		armAsm->Mov(RWARG1, vaddr);
		iopMovW(RWARG2, val);
		const void* fn = (bits == 8)  ? reinterpret_cast<const void*>(&iopMemWrite8) :
		                 (bits == 16) ? reinterpret_cast<const void*>(&iopMemWrite16) :
		                                reinterpret_cast<const void*>(&iopMemWrite32);
		armEmitCall(fn);
		return;
	}

	iopEmitEffectiveAddr(RWARG1, rs, imm); // w0 = vaddr

	IopColdStub& slow_stub = s_iopColdStubs.emplace_back();
	slow_stub.kind = IopColdKind::Store;
	slow_stub.bits = static_cast<u8>(bits);
	slow_stub.sign = false;
	slow_stub.has_dst = false;
	slow_stub.has_vaddr_imm = false;
	slow_stub.vaddr_imm = 0;
	slow_stub.reg = val;

	IopColdStub& smc_stub = s_iopColdStubs.emplace_back();
	smc_stub.kind = IopColdKind::Smc;
	smc_stub.bits = 0;
	smc_stub.sign = false;
	smc_stub.has_dst = false;
	smc_stub.has_vaddr_imm = false;
	smc_stub.vaddr_imm = 0;
	smc_stub.reg = a64::wzr;

	// Compiled blocks run only when Status.IsC == 0 (interpreter handles IsC == 1).
	armAsm->And(RWARG3, RWARG1, 0x1fffffffu); // x2 = paddr (zero-extended)
	armAsm->Cmp(RWARG3, static_cast<u32>(Ps2MemSize::ExposedIopRam) - ((bits >> 3) - 1u));
	armAsm->B(a64::hs, &slow_stub.entry);

	const a64::MemOperand mem_op(a64::x20, RXARG3);
	switch (bits)
	{
		case 8:  armAsm->Strb(val, mem_op); break;
		case 16: armAsm->Strh(val, mem_op); break;
		case 32: armAsm->Str(val, mem_op); break;
	}

	// 4 KB 1-byte-per-512-byte SMC table check (x21 = s_iopCodeLines) -> cold SMC stub.
	armAsm->Lsr(RWARG4, RWARG3, 9);
	armAsm->Ldrb(RWARG4, a64::MemOperand(a64::x21, RXARG4));
	armAsm->Cbnz(RWARG4, &smc_stub.entry);
	armAsm->Bind(&smc_stub.resume);
	armAsm->Bind(&slow_stub.resume);
}

// --- Unaligned load / store (LWL/LWR/SWL/SWR) -----------------------------------------
// Read-modify-(write) with a runtime byte shift = (EA & 3) << 3 and runtime masks, mirroring
// psxLWL/psxLWR/psxSWL/psxSWR exactly. The aligned word at (EA & ~3) is read with
// iopMemRead32; stores then merge GPR[rt] with it and iopMemWrite32 it back.
//
// Only `mem` (the iopMemRead32 result, in RWRET) has to survive forward across the merge;
// the address and shift are recomputed from psxRegs after the call (GPR[rs] is unchanged by
// the access, so the recompute is identical). Working regs after the call: RWRET(w0),
// RWARG2..4 (w1-w3) and RSCRATCHW(x17) — all caller-saved/scratch, no live x16/x19 state.
// Between the SWL/SWR read and write calls no other call intervenes, so those regs are free.

// LWL (0x22): Rt = (Rt & (0x00ffffff >> shift)) | (mem << (24 - shift)).
static void iopEmitLWL(u32 rt, u32 rs, s32 imm)
{
	iopCacheFlushAndKillAll();
	a64::Label slow_path, read_done;
	iopEmitEffectiveAddr(RWARG1, rs, imm);
	armAsm->And(RWARG2, RWARG1, 0x1ffffffcu);
	armAsm->Cmp(RWARG2, static_cast<u32>(Ps2MemSize::ExposedIopRam));
	armAsm->B(a64::hs, &slow_path);
	armAsm->Ldr(RWRET, a64::MemOperand(a64::x20, RXARG2));
	armAsm->B(&read_done);
	armAsm->Bind(&slow_path);
	armAsm->And(RWARG1, RWARG1, ~3);
	armEmitCall(reinterpret_cast<const void*>(&iopMemRead32)); // RWRET = mem
	armAsm->Bind(&read_done);
	if (rt == 0)
		return;

	iopEmitEffectiveAddr(RWARG2, rs, imm);
	armAsm->And(RWARG2, RWARG2, 3);
	armAsm->Lsl(RWARG2, RWARG2, 3); // RWARG2 = shift

	armAsm->Mov(RWARG3, 24);
	armAsm->Sub(RWARG3, RWARG3, RWARG2);   // 24 - shift
	armAsm->Lsl(RWRET, RWRET, RWARG3);     // mem << (24 - shift)

	armAsm->Ldr(RWARG4, iopGpr(rt));
	armAsm->Mov(RSCRATCHW, 0x00ffffffu);
	armAsm->Lsr(RSCRATCHW, RSCRATCHW, RWARG2); // 0x00ffffff >> shift
	armAsm->And(RWARG4, RWARG4, RSCRATCHW);
	armAsm->Orr(RWARG4, RWARG4, RWRET);
	armAsm->Str(RWARG4, iopGpr(rt));
	iopCacheReset();
}

// LWR (0x26): Rt = (Rt & (0xffffff00 << (24 - shift))) | (mem >> shift).
static void iopEmitLWR(u32 rt, u32 rs, s32 imm)
{
	iopCacheFlushAndKillAll();
	a64::Label slow_path, read_done;
	iopEmitEffectiveAddr(RWARG1, rs, imm);
	armAsm->And(RWARG2, RWARG1, 0x1ffffffcu);
	armAsm->Cmp(RWARG2, static_cast<u32>(Ps2MemSize::ExposedIopRam));
	armAsm->B(a64::hs, &slow_path);
	armAsm->Ldr(RWRET, a64::MemOperand(a64::x20, RXARG2));
	armAsm->B(&read_done);
	armAsm->Bind(&slow_path);
	armAsm->And(RWARG1, RWARG1, ~3);
	armEmitCall(reinterpret_cast<const void*>(&iopMemRead32)); // RWRET = mem
	armAsm->Bind(&read_done);
	if (rt == 0)
		return;

	iopEmitEffectiveAddr(RWARG2, rs, imm);
	armAsm->And(RWARG2, RWARG2, 3);
	armAsm->Lsl(RWARG2, RWARG2, 3); // RWARG2 = shift

	armAsm->Lsr(RWRET, RWRET, RWARG2);     // mem >> shift

	armAsm->Mov(RWARG3, 24);
	armAsm->Sub(RWARG3, RWARG3, RWARG2);   // 24 - shift
	armAsm->Mov(RSCRATCHW, 0xffffff00u);
	armAsm->Lsl(RSCRATCHW, RSCRATCHW, RWARG3); // 0xffffff00 << (24 - shift)

	armAsm->Ldr(RWARG4, iopGpr(rt));
	armAsm->And(RWARG4, RWARG4, RSCRATCHW);
	armAsm->Orr(RWARG4, RWARG4, RWRET);
	armAsm->Str(RWARG4, iopGpr(rt));
	iopCacheReset();
}

// SWL (0x2A): mem[EA&~3] = (Rt >> (24 - shift)) | (mem & (0xffffff00 << shift)).
static void iopEmitSWL(u32 rt, u32 rs, s32 imm)
{
	iopCacheFlushAndKillAll();
	a64::Label slow_path, read_done, store_slow, done;
	iopEmitEffectiveAddr(RWARG1, rs, imm);
	armAsm->And(RWARG2, RWARG1, 0x1ffffffcu);
	armAsm->Cmp(RWARG2, static_cast<u32>(Ps2MemSize::ExposedIopRam));
	armAsm->B(a64::hs, &slow_path);
	armAsm->Ldr(RWRET, a64::MemOperand(a64::x20, RXARG2));
	armAsm->B(&read_done);
	armAsm->Bind(&slow_path);
	armAsm->And(RWARG1, RWARG1, ~3);
	armEmitCall(reinterpret_cast<const void*>(&iopMemRead32)); // RWRET = mem
	armAsm->Bind(&read_done);

	armAsm->Mov(RSCRATCH2W, RWRET); // preserve loaded word across EA recompute
	iopEmitEffectiveAddr(RWARG1, rs, imm);
	armAsm->And(RWARG2, RWARG1, 3);
	armAsm->Lsl(RWARG2, RWARG2, 3); // RWARG2 = shift

	armAsm->Mov(RWARG3, 0xffffff00u);
	armAsm->Lsl(RWARG3, RWARG3, RWARG2);   // 0xffffff00 << shift
	armAsm->And(RSCRATCH2W, RSCRATCH2W, RWARG3); // mem & mask

	armAsm->Mov(RWARG4, 24);
	armAsm->Sub(RWARG4, RWARG4, RWARG2);   // 24 - shift
	armAsm->Ldr(RSCRATCHW, iopGpr(rt));
	armAsm->Lsr(RSCRATCHW, RSCRATCHW, RWARG4); // Rt >> (24 - shift)

	armAsm->Orr(RWARG2, RSCRATCHW, RSCRATCH2W); // value -> RWARG2
	armAsm->And(RWARG1, RWARG1, ~3u);      // aligned vaddr -> RWARG1

	// Inline RAM store fast-path (compiled blocks run only when Status.IsC == 0).
	armAsm->And(RWARG3, RWARG1, 0x1fffffffu);
	armAsm->Cmp(RWARG3, static_cast<u32>(Ps2MemSize::ExposedIopRam));
	armAsm->B(a64::hs, &store_slow);
	armAsm->Str(RWARG2, a64::MemOperand(a64::x20, RXARG3));
	armAsm->Lsr(RWARG4, RWARG3, 9);
	armAsm->Ldrb(RWARG4, a64::MemOperand(a64::x21, RXARG4));
	armAsm->Cbz(RWARG4, &done);
	armAsm->Mov(RWARG1, RWARG3);
	armEmitCall(reinterpret_cast<const void*>(&recIopSmcInvalidate));
	armAsm->B(&done);
	armAsm->Bind(&store_slow);
	armEmitCall(reinterpret_cast<const void*>(&iopMemWrite32));
	armAsm->Bind(&done);
}

// SWR (0x2E): mem[EA&~3] = (Rt << shift) | (mem & (0x00ffffff >> (24 - shift))).
static void iopEmitSWR(u32 rt, u32 rs, s32 imm)
{
	iopCacheFlushAndKillAll();
	a64::Label slow_path, read_done, store_slow, done;
	iopEmitEffectiveAddr(RWARG1, rs, imm);
	armAsm->And(RWARG2, RWARG1, 0x1ffffffcu);
	armAsm->Cmp(RWARG2, static_cast<u32>(Ps2MemSize::ExposedIopRam));
	armAsm->B(a64::hs, &slow_path);
	armAsm->Ldr(RWRET, a64::MemOperand(a64::x20, RXARG2));
	armAsm->B(&read_done);
	armAsm->Bind(&slow_path);
	armAsm->And(RWARG1, RWARG1, ~3);
	armEmitCall(reinterpret_cast<const void*>(&iopMemRead32)); // RWRET = mem
	armAsm->Bind(&read_done);

	armAsm->Mov(RSCRATCH2W, RWRET); // preserve loaded word across EA recompute
	iopEmitEffectiveAddr(RWARG1, rs, imm);
	armAsm->And(RWARG2, RWARG1, 3);
	armAsm->Lsl(RWARG2, RWARG2, 3); // RWARG2 = shift

	armAsm->Mov(RWARG4, 24);
	armAsm->Sub(RWARG4, RWARG4, RWARG2);   // 24 - shift
	armAsm->Mov(RWARG3, 0x00ffffffu);
	armAsm->Lsr(RWARG3, RWARG3, RWARG4);   // 0x00ffffff >> (24 - shift)
	armAsm->And(RSCRATCH2W, RSCRATCH2W, RWARG3); // mem & mask

	armAsm->Ldr(RSCRATCHW, iopGpr(rt));
	armAsm->Lsl(RSCRATCHW, RSCRATCHW, RWARG2); // Rt << shift

	armAsm->Orr(RWARG2, RSCRATCHW, RSCRATCH2W); // value -> RWARG2
	armAsm->And(RWARG1, RWARG1, ~3u);      // aligned vaddr -> RWARG1

	// Inline RAM store fast-path (compiled blocks run only when Status.IsC == 0).
	armAsm->And(RWARG3, RWARG1, 0x1fffffffu);
	armAsm->Cmp(RWARG3, static_cast<u32>(Ps2MemSize::ExposedIopRam));
	armAsm->B(a64::hs, &store_slow);
	armAsm->Str(RWARG2, a64::MemOperand(a64::x20, RXARG3));
	armAsm->Lsr(RWARG4, RWARG3, 9);
	armAsm->Ldrb(RWARG4, a64::MemOperand(a64::x21, RXARG4));
	armAsm->Cbz(RWARG4, &done);
	armAsm->Mov(RWARG1, RWARG3);
	armEmitCall(reinterpret_cast<const void*>(&recIopSmcInvalidate));
	armAsm->B(&done);
	armAsm->Bind(&store_slow);
	armEmitCall(reinterpret_cast<const void*>(&iopMemWrite32));
	armAsm->Bind(&done);
}

// --------------------------------------------------------------------------------------
//  Branch / jump generators (Phase 6.3)
// --------------------------------------------------------------------------------------
// 32-bit counterparts of the EE branch generators (aR5900Branch.cpp). Each emits only the
// control-flow effect — the psxRegs.pc write and, for the linking forms, the GPR[31]/GPR[rd]
// return-address write. They do NOT compile the delay slot or end the block; the block
// compiler compiles the delay slot after and RETs to the dispatcher loop, which re-reads
// psxRegs.pc. Writing pc before the delay slot is safe (no IOP delay-slot op writes pc) and
// required for JR/JALR (the target is GPR[rs] as it was *before* the delay slot).
//
// Target/fallthrough/link constants mirror the interpreter macros with _PC_ == branchpc+4:
//   J/JAL  target = (instr_index << 2) | ((branchpc+4) & 0xF0000000)
//   branch target = (branchpc+4) + (s16(imm) << 2)
//   fallthrough / link = branchpc + 8
// The R3000A doBranch a0-override (target 0xbfc4a000) and ClearIrxModules (target 0x890) are
// interpreter-only quirks the x86 IOP rec also skips (psxSetBranchReg/Imm don't replicate
// them), so the native generators omit them too. The psxJ IRX-import magic IS handled — by
// bailing J-with-magic-delay-slot to the interpreter in the block compiler.

static void iopWritePcReg(const a64::Register& src_w)
{
	armAsm->Str(src_w, a64::MemOperand(RESTATEPTR, IOP_PC_OFFSET));
}

static void iopWritePcImm(u32 pc)
{
	armAsm->Mov(RSCRATCHW, pc);
	iopWritePcReg(RSCRATCHW);
}

// GPR[reg] = linkpc (32-bit).
static void iopWriteLink(u32 reg, u32 linkpc)
{
	if (reg == 0)
		return;
	armAsm->Mov(iopCacheDest(reg), linkpc);
	iopConstSet(reg, linkpc);
}

// psxRegs.pc = cond ? target : fallthrough, given a preceding Cmp set the flags. Both
// constants are Mov'd straight into their dest regs (x17 = fallthrough, x16 = target), so
// neither Mov needs a VIXL temp and the Cmp flags survive into the Csel.
static void iopSelectPc(u32 target, u32 fallthrough, a64::Condition cond)
{
	armAsm->Mov(RSCRATCHW, fallthrough);
	armAsm->Mov(RSCRATCH2W, target);
	armAsm->Csel(RSCRATCHW, RSCRATCH2W, RSCRATCHW, cond);
	iopWritePcReg(RSCRATCHW);
}

// Compare signed 32-bit GPR[rs] against zero and select pc.
static void iopBranchZero(u32 rs, u32 target, u32 fallthrough, a64::Condition cond)
{
	if (rs == 0)
	{
		const bool taken = (cond == a64::le || cond == a64::ge || cond == a64::eq);
		iopWritePcImm(taken ? target : fallthrough);
		return;
	}
	armAsm->Cmp(iopCacheLoad(rs), 0);
	iopSelectPc(target, fallthrough, cond);
}

// Emit the control-flow effect of the branch/jump at branchpc. Returns true if handled
// (always, for the ops recIsHandledBranch accepts).
static bool recEmitIopBranch(u32 op, u32 branchpc)
{
	const u32 opcode = op >> 26;
	const u32 rs = (op >> 21) & 0x1f;
	const u32 rt = (op >> 16) & 0x1f;
	const u32 rd = (op >> 11) & 0x1f;
	const u32 funct = op & 0x3f;

	const u32 delaypc = branchpc + 4;
	const u32 jtarget = ((op & 0x03ffffff) << 2) | (delaypc & 0xf0000000u);
	const u32 btarget = delaypc + (static_cast<u32>(static_cast<s32>(static_cast<s16>(op))) << 2);
	const u32 fallthrough = branchpc + 8;
	const u32 linkpc = branchpc + 8;

	switch (opcode)
	{
		case 0x02: iopWritePcImm(jtarget); return true;                       // J
		case 0x03: iopWriteLink(31, linkpc); iopWritePcImm(jtarget); return true; // JAL

		case 0x04: // BEQ
			if (rs == rt) { iopWritePcImm(btarget); return true; }
			if (rs == 0 || rt == 0)
				armAsm->Cmp(iopCacheLoad(rs == 0 ? rt : rs), 0);
			else
				armAsm->Cmp(iopCacheLoad(rs), iopCacheLoad(rt));
			iopSelectPc(btarget, fallthrough, a64::eq);
			return true;
		case 0x05: // BNE
			if (rs == rt) { iopWritePcImm(fallthrough); return true; }
			if (rs == 0 || rt == 0)
				armAsm->Cmp(iopCacheLoad(rs == 0 ? rt : rs), 0);
			else
				armAsm->Cmp(iopCacheLoad(rs), iopCacheLoad(rt));
			iopSelectPc(btarget, fallthrough, a64::ne);
			return true;
		case 0x06: iopBranchZero(rs, btarget, fallthrough, a64::le); return true; // BLEZ (Rs <= 0)
		case 0x07: iopBranchZero(rs, btarget, fallthrough, a64::gt); return true; // BGTZ (Rs >  0)

		case 0x00: // SPECIAL: JR / JALR (target = GPR[rs] read before the delay slot)
			if (funct == 0x08) // JR
			{
				iopWritePcReg(iopCacheLoad(rs));
				return true;
			}
			if (funct == 0x09) // JALR
			{
				iopWritePcReg(iopCacheLoad(rs));
				if (rd != 0)
					iopWriteLink(rd, linkpc);
				return true;
			}
			return false;

		case 0x01: // REGIMM: BLTZ / BGEZ / BLTZAL / BGEZAL (rt selector)
			switch (rt)
			{
				case 0x00: iopBranchZero(rs, btarget, fallthrough, a64::lt); return true; // BLTZ
				case 0x01: iopBranchZero(rs, btarget, fallthrough, a64::ge); return true; // BGEZ
				case 0x10: iopWriteLink(31, linkpc); iopBranchZero(rs, btarget, fallthrough, a64::lt); return true; // BLTZAL
				case 0x11: iopWriteLink(31, linkpc); iopBranchZero(rs, btarget, fallthrough, a64::ge); return true; // BGEZAL
				default: return false;
			}

		default: return false;
	}
}

// Emits a direct B branch to target_pc if already compiled, else jumps to IopDispatcherDirect.
// Records pending RAM link so iopEmitColdStubs() can populate s_iopBlockLinks after binding.
struct IopPendingLink
{
	uptr* slot;
	u8* patch_site;
	size_t fb_stub_idx;
};
static std::vector<IopPendingLink> s_iopPendingLinks;

// Proper block-local version that records exact fallback stub address once bound.
static void recIopEmitChainToPc(u32 target_pc)
{
	uptr* const slot = recPtrToBlock(target_pc);
	const uptr cur = *slot;
	const bool is_rom = (target_pc & 0x1fffffffu) >= 0x1fc00000u;
	if (cur > IOP_UNMAPPED)
	{
		const s64 disp = GetPCDisplacement(armGetCurrentCodePointer(), reinterpret_cast<const void*>(cur));
		if (vixl::IsInt26(disp))
		{
			if (!is_rom)
			{
				const size_t fb_idx = s_iopColdStubs.size();
				IopColdStub& fb = s_iopColdStubs.emplace_back();
				fb.kind = IopColdKind::ChainFallback;
				fb.vaddr_imm = target_pc;
				u8* const patch_site = armGetCurrentCodePointer();
				armAsm->b(disp);
				s_iopPendingLinks.push_back({slot, patch_site, fb_idx});
				return;
			}
			armAsm->b(disp);
			return;
		}
	}
	// Forward link: target not compiled yet (cur == 0). Emit a patchable B to a cold fallback
	// stub and register in s_iopPendingLinks so recRecompile(target_pc) backpatches it to a
	// direct 1-cycle B instead of permanently trampolining through IopDispatcherDirect!
	if (!is_rom && cur == 0)
	{
		const size_t fb_idx = s_iopColdStubs.size();
		IopColdStub& fb = s_iopColdStubs.emplace_back();
		fb.kind = IopColdKind::ChainFallback;
		fb.vaddr_imm = target_pc;
		u8* const patch_site = armGetCurrentCodePointer();
		armAsm->B(&fb.entry);
		if (armGetCurrentCodePointer() - patch_site == 4)
		{
			s_iopPendingLinks.push_back({slot, patch_site, fb_idx});
			return;
		}
	}
	armAsm->Mov(RWARG1, target_pc);
	armEmitJmp(IopDispatcherDirect);
}

// Helper for native SYSCALL / BREAK exception setup (Opt #19).
static void recHelperIopException(u32 code, u32 pc)
{
	psxRegs.pc = pc;
	psxException(code, 0);
}

// Helper for un-compilable single-step fallback (replaces duplicated cycle-debit asm, Opt #37).
static void recHelperInterpStep()
{
	if (!s_iop_ps1_mode)
	{
		const u64 pre = psxRegs.cycle;
		iopExecuteOneInst();
		const u64 delta = psxRegs.cycle - pre;
		psxRegs.iopCycleEE -= static_cast<s32>(delta << 3);
	}
	else
	{
		iopExecuteOneInst();
	}
}

// Fused LWL+LWR / SWL+SWR pair emitters (Opt #20): single unaligned 32-bit RAM access.
static void iopEmitLoadUnalignedPair(u32 rt, u32 rs, s32 base_imm)
{
	iopEmitEffectiveAddr(RWARG1, rs, base_imm);
	const a64::Register& dst = iopCacheDest(rt, rs);
	iopConstKill(rt);
	a64::Label slow_path, done;
	armAsm->And(RWARG2, RWARG1, 0x1fffffffu);
	armAsm->Cmp(RWARG2, static_cast<u32>(Ps2MemSize::ExposedIopRam) - 4u);
	armAsm->B(a64::hi, &slow_path);
	armAsm->Ldr(dst, a64::MemOperand(a64::x20, RXARG2));
	armAsm->B(&done);
	armAsm->Bind(&slow_path);
	iopCacheEmitFlushAll();
	// Fall back cleanly to byte-exact LWL/LWR via C++? Keep simple: emit both on memory.
	// Flush just rs/rt? Actually dst is dirty; safe simple path calls iopMemRead32? No,
	// unaligned MMIO pair is virtually never hit; emit inline LWL+LWR helpers directly.
	armAsm->Mov(RWARG2, base_imm);
	armAsm->And(RWARG1, RWARG1, ~3u);
	armEmitCall(reinterpret_cast<const void*>(&iopMemRead32));
	// Note: for rare non-RAM unaligned pair, compute exact LE bytes by reading both words.
	// Recompute EA from GPR[rs] directly (do NOT call iopCacheLoad inside cold slow_path!):
	auto emit_ea_nocache = [](const a64::Register& d, u32 r, s32 im) {
		if (r == 0)
		{
			armAsm->Mov(d.W(), im);
			return;
		}
		armAsm->Ldr(d.W(), iopGpr(r));
		if (im != 0)
			armAsm->Add(d.W(), d.W(), im);
	};
	armAsm->Str(RWRET, a64::MemOperand(a64::sp, -16, a64::PreIndex));
	emit_ea_nocache(RWARG3, rs, base_imm);
	armAsm->And(RWARG3, RWARG3, 3);
	a64::Label aligned_mmio;
	armAsm->Cbz(RWARG3, &aligned_mmio);
	emit_ea_nocache(RWARG1, rs, base_imm);
	armAsm->Add(RWARG1, RWARG1, 3);
	armAsm->And(RWARG1, RWARG1, ~3u);
	armEmitCall(reinterpret_cast<const void*>(&iopMemRead32));
	armAsm->Ldr(RWARG2, a64::MemOperand(a64::sp, 16, a64::PostIndex)); // low word
	// shift = (EA & 3) * 8; val = (low >> shift) | (high << (32 - shift))
	emit_ea_nocache(RWARG3, rs, base_imm);
	armAsm->And(RWARG3, RWARG3, 3);
	armAsm->Lsl(RWARG3, RWARG3, 3);
	armAsm->Lsr(RWARG2, RWARG2, RWARG3);
	armAsm->Mov(RWARG4, 32);
	armAsm->Sub(RWARG4, RWARG4, RWARG3);
	armAsm->Lsl(RWRET, RWRET, RWARG4);
	armAsm->Orr(RWARG2, RWARG2, RWRET);
	a64::Label mmio_done;
	armAsm->B(&mmio_done);
	armAsm->Bind(&aligned_mmio);
	armAsm->Ldr(RWARG2, a64::MemOperand(a64::sp, 16, a64::PostIndex));
	armAsm->Bind(&mmio_done);
	iopMovW(dst, RWARG2);
	armAsm->Bind(&done);
}

static void iopEmitStoreUnalignedPair(u32 rt, u32 rs, s32 base_imm)
{
	iopEmitEffectiveAddr(RWARG1, rs, base_imm);
	const a64::Register& val = iopCacheLoad(rt);
	a64::Label slow_path, done;
	armAsm->And(RWARG3, RWARG1, 0x1fffffffu);
	armAsm->Cmp(RWARG3, static_cast<u32>(Ps2MemSize::ExposedIopRam) - 3u);
	armAsm->B(a64::hs, &slow_path);
	armAsm->Str(val, a64::MemOperand(a64::x20, RXARG3));
	armAsm->Lsr(RWARG4, RWARG3, 9);
	armAsm->Ldrb(RWARG4, a64::MemOperand(a64::x21, RXARG4));
	a64::Label smc_hit;
	armAsm->Cbnz(RWARG4, &smc_hit);
	armAsm->Add(RSCRATCH2W, RWARG3, 3);
	armAsm->Lsr(RWARG4, RSCRATCH2W, 9);
	armAsm->Ldrb(RWARG4, a64::MemOperand(a64::x21, RXARG4));
	armAsm->Cbz(RWARG4, &done);
	armAsm->Bind(&smc_hit);
	armAsm->Str(RWARG3, a64::MemOperand(a64::sp, -16, a64::PreIndex));
	armAsm->Mov(RWARG1, RWARG3);
	armEmitCall(reinterpret_cast<const void*>(&recIopSmcInvalidate));
	armAsm->Ldr(RWARG1, a64::MemOperand(a64::sp, 16, a64::PostIndex));
	armAsm->Add(RWARG1, RWARG1, 3);
	armEmitCall(reinterpret_cast<const void*>(&recIopSmcInvalidate));
	armAsm->B(&done);
	armAsm->Bind(&slow_path);
	// Rare non-RAM / IsC fallback: flush cache and run exact 32-bit SWL/SWR read-modify-write.
	iopCacheEmitFlushAll();
	{
		// Save EA in [sp] and val in [sp+4] across MMIO calls.
		armAsm->Sub(a64::sp, a64::sp, 16);
		armAsm->Stp(RWARG1, val, a64::MemOperand(a64::sp, 0));
		// Low word: EA & ~3
		armAsm->And(RWARG1, RWARG1, ~3u);
		armEmitCall(reinterpret_cast<const void*>(&iopMemRead32));
		armAsm->Ldp(RWARG1, RWARG4, a64::MemOperand(a64::sp, 0)); // RWARG1=EA, RWARG4=val
		armAsm->And(RWARG3, RWARG1, 3u);
		armAsm->Lsl(RWARG3, RWARG3, 3); // shift = (EA&3)*8
		a64::Label aligned_wr;
		armAsm->Cbz(RWARG3, &aligned_wr);
		// Low word merged: (old & ((1<<shift)-1)) | (val << shift)
		armAsm->Mov(RSCRATCHW, 1u);
		armAsm->Lsl(RSCRATCHW, RSCRATCHW, RWARG3);
		armAsm->Sub(RSCRATCHW, RSCRATCHW, 1u);
		armAsm->And(RWRET, RWRET, RSCRATCHW);
		armAsm->Lsl(RWARG2, RWARG4, RWARG3);
		armAsm->Orr(RWARG2, RWRET, RWARG2);
		armAsm->And(RWARG1, RWARG1, ~3u);
		armEmitCall(reinterpret_cast<const void*>(&iopMemWrite32));
		// High word: (EA + 3) & ~3
		armAsm->Ldp(RWARG1, RWARG4, a64::MemOperand(a64::sp, 0));
		armAsm->Add(RWARG1, RWARG1, 3u);
		armAsm->And(RWARG1, RWARG1, ~3u);
		armEmitCall(reinterpret_cast<const void*>(&iopMemRead32));
		armAsm->Ldp(RWARG1, RWARG4, a64::MemOperand(a64::sp, 0));
		armAsm->And(RWARG3, RWARG1, 3u);
		armAsm->Lsl(RWARG3, RWARG3, 3);
		armAsm->Mov(RSCRATCH2W, 32u);
		armAsm->Sub(RSCRATCH2W, RSCRATCH2W, RWARG3); // 32 - shift
		armAsm->Mov(RSCRATCHW, 0xFFFFFFFFu);
		armAsm->Lsl(RSCRATCHW, RSCRATCHW, RWARG3);
		armAsm->And(RWRET, RWRET, RSCRATCHW);
		armAsm->Lsr(RWARG2, RWARG4, RSCRATCH2W);
		armAsm->Orr(RWARG2, RWRET, RWARG2);
		armAsm->Add(RWARG1, RWARG1, 3u);
		armAsm->And(RWARG1, RWARG1, ~3u);
		armEmitCall(reinterpret_cast<const void*>(&iopMemWrite32));
		a64::Label slow_wr_done;
		armAsm->B(&slow_wr_done);
		armAsm->Bind(&aligned_wr);
		armAsm->Mov(RWARG2, RWARG4);
		armEmitCall(reinterpret_cast<const void*>(&iopMemWrite32));
		armAsm->Bind(&slow_wr_done);
		armAsm->Add(a64::sp, a64::sp, 16);
	}
	armAsm->Bind(&done);
}

// Emits comparison for conditional branch (BEQ/BNE/BLEZ/BGTZ/BLTZ/BGEZ/BLTZAL/BGEZAL)
// and returns the branch condition (leaving NZCV set). For always-taken/never-taken,
// returns a64::al or a64::nv.
static a64::Condition recEmitIopBranchCmp(u32 op)
{
	const u32 opcode = op >> 26;
	const u32 rs = (op >> 21) & 0x1f;
	const u32 rt = (op >> 16) & 0x1f;
	switch (opcode)
	{
		case 0x04: // BEQ
			if (rs == rt) return a64::al;
			if (rs == 0 || rt == 0) armAsm->Cmp(iopCacheLoad(rs == 0 ? rt : rs), 0);
			else armAsm->Cmp(iopCacheLoad(rs), iopCacheLoad(rt));
			return a64::eq;
		case 0x05: // BNE
			if (rs == rt) return a64::nv;
			if (rs == 0 || rt == 0) armAsm->Cmp(iopCacheLoad(rs == 0 ? rt : rs), 0);
			else armAsm->Cmp(iopCacheLoad(rs), iopCacheLoad(rt));
			return a64::ne;
		case 0x06: // BLEZ
			if (rs == 0) return a64::al;
			armAsm->Cmp(iopCacheLoad(rs), 0);
			return a64::le;
		case 0x07: // BGTZ
			if (rs == 0) return a64::nv;
			armAsm->Cmp(iopCacheLoad(rs), 0);
			return a64::gt;
		case 0x01: // REGIMM
			if (rt == 0x00 || rt == 0x10) { if (rs == 0) return a64::nv; armAsm->Cmp(iopCacheLoad(rs), 0); return a64::lt; }
			if (rt == 0x01 || rt == 0x11) { if (rs == 0) return a64::al; armAsm->Cmp(iopCacheLoad(rs), 0); return a64::ge; }
			return a64::nv;
		default:
			return a64::nv;
	}
}

static void recHelperIrxImport(u32 pc, u32 idx)
{
	const u32 pc4 = pc + 4;
	psxRegs.pc = pc4;
	if (!R3000A::irxImportExec(R3000A::irxImportTableAddr(pc4), static_cast<u16>(idx)))
	{
		psxRegs.cycle -= 1;
		psxRegs.pc = pc;
		iopExecuteOneInst();
	}
}

// Is `op` a control-flow op recEmitIopBranch can emit?
static bool recIsHandledBranch(u32 op)
{
	const u32 opcode = op >> 26;
	const u32 funct = op & 0x3f;
	const u32 rt = (op >> 16) & 0x1f;
	switch (opcode)
	{
		case 0x02: case 0x03: case 0x04: case 0x05: case 0x06: case 0x07:
			return true;
		case 0x00:
			return funct == 0x08 || funct == 0x09;
		case 0x01:
			return rt == 0x00 || rt == 0x01 || rt == 0x10 || rt == 0x11;
		default:
			return false;
	}
}

// Decode a single instruction into the open block. Returns true if a native generator
// handled it, false to fall back to single-stepping it through the interpreter. Control-
// flow ops are handled separately (recEmitIopBranch); coprocessor ops return false for now
// — they end the native run and are interpreted (the interpreter handles delay slots).
static bool recTranslateOp(u32 op)
{
	const u32 opcode = op >> 26;
	const u32 rs = (op >> 21) & 0x1f;
	const u32 rt = (op >> 16) & 0x1f;
	const u32 rd = (op >> 11) & 0x1f;
	const u32 sa = (op >> 6) & 0x1f;
	const u32 funct = op & 0x3f;
	const s32 imm = static_cast<s16>(op);

	switch (opcode)
	{
		// SPECIAL — R-type ops dispatched on funct.
		case 0x00:
			switch (funct)
			{
				case 0x00: iopSLL(rd, rt, sa); return true;
				case 0x02: iopSRL(rd, rt, sa); return true;
				case 0x03: iopSRA(rd, rt, sa); return true;
				case 0x04: iopSLLV(rd, rt, rs); return true;
				case 0x06: iopSRLV(rd, rt, rs); return true;
				case 0x07: iopSRAV(rd, rt, rs); return true;
				case 0x10: iopMFHI(rd); return true;
				case 0x11: iopMTHI(rs); return true;
				case 0x12: iopMFLO(rd); return true;
				case 0x13: iopMTLO(rs); return true;
				case 0x18: iopMult(true, rs, rt); return true;  // MULT
				case 0x19: iopMult(false, rs, rt); return true; // MULTU
				case 0x1A: iopDIV(rs, rt); return true;
				case 0x1B: iopDIVU(rs, rt); return true;
				case 0x20: iopADD(rd, rs, rt); return true;
				case 0x21: iopADD(rd, rs, rt); return true; // ADDU
				case 0x22: iopSUB(rd, rs, rt); return true;
				case 0x23: iopSUB(rd, rs, rt); return true; // SUBU
				case 0x24: iopAND(rd, rs, rt); return true;
				case 0x25: iopOR(rd, rs, rt); return true;
				case 0x26: iopXOR(rd, rs, rt); return true;
				case 0x27: iopNOR(rd, rs, rt); return true;
				case 0x2A: iopSLT(rd, rs, rt); return true;
				case 0x2B: iopSLTU(rd, rs, rt); return true;
				// JR/JALR (0x08/0x09), SYSCALL/BREAK (0x0C/0x0D), MTHI/etc handled above.
				default: return false;
			}

		// I-type immediate ops.
		case 0x08: iopADDI(rt, rs, imm); return true;
		case 0x09: iopADDI(rt, rs, imm); return true; // ADDIU
		case 0x0A: iopSLTI(rt, rs, imm); return true;
		case 0x0B: iopSLTIU(rt, rs, imm); return true;
		case 0x0C: iopANDI(rt, rs, static_cast<u16>(op)); return true;
		case 0x0D: iopORI(rt, rs, static_cast<u16>(op)); return true;
		case 0x0E: iopXORI(rt, rs, static_cast<u16>(op)); return true;
		case 0x0F: iopLUI(rt, static_cast<u16>(op)); return true;

		// Loads (0x20..0x26) / stores (0x28..0x2E), aligned + unaligned.
		case 0x20: iopEmitLoad(8, true, rt, rs, imm); return true;   // LB
		case 0x21: iopEmitLoad(16, true, rt, rs, imm); return true;  // LH
		case 0x22: iopEmitLWL(rt, rs, imm); return true;             // LWL
		case 0x23: iopEmitLoad(32, false, rt, rs, imm); return true; // LW
		case 0x24: iopEmitLoad(8, false, rt, rs, imm); return true;  // LBU
		case 0x25: iopEmitLoad(16, false, rt, rs, imm); return true; // LHU
		case 0x26: iopEmitLWR(rt, rs, imm); return true;             // LWR
		case 0x28: iopEmitStore(8, rt, rs, imm); return true;   // SB
		case 0x29: iopEmitStore(16, rt, rs, imm); return true;  // SH
		case 0x2A: iopEmitSWL(rt, rs, imm); return true;        // SWL
		case 0x2B: iopEmitStore(32, rt, rs, imm); return true;  // SW
		case 0x2E: iopEmitSWR(rt, rs, imm); return true;        // SWR

		// Coprocessor ops — native ARM64 MFC0/MTC0/RFE (Opt #19); inline leaf interp for rest.
		case 0x10: // COP0: MFC0/CFC0/MTC0/CTC0/RFE
			if (rs == 0x00) // MFC0: Rt = CP0.r[Rd]
			{
				if (rt != 0)
				{
					iopConstKill(rt);
					armAsm->Ldr(iopCacheDest(rt), a64::MemOperand(RESTATEPTR, static_cast<s32>(offsetof(psxRegisters, CP0.r) + rd * 4)));
				}
				return true;
			}
			if (rs == 0x04) // MTC0: CP0.r[Rd] = Rt
			{
				const a64::Register& val = iopCacheLoad(rt);
				armAsm->Str(val, a64::MemOperand(RESTATEPTR, static_cast<s32>(offsetof(psxRegisters, CP0.r) + rd * 4)));
				if (rd == 12) // Status: capture IsC (bit 16) in RWARG2 so caller exits only if flipped
				{
					armAsm->Tst(val, 0x10000u);
					armAsm->Cset(RWARG2, a64::ne);
				}
				return true;
			}
			if (rs == 0x10 && funct == 0x10) // RFE: inline (Status & ~0xf) | ((Status >> 2) & 0xf)
			{
				static constexpr u32 kStatusOff = static_cast<u32>(offsetof(psxRegisters, CP0.n.Status));
				armAsm->Ldr(RWARG1, a64::MemOperand(RESTATEPTR, kStatusOff));
				armAsm->Ubfx(RWARG2, RWARG1, 2, 4);
				armAsm->Bfi(RWARG1, RWARG2, 0, 4);
				armAsm->Str(RWARG1, a64::MemOperand(RESTATEPTR, kStatusOff));
				// Check pending IOP interrupts when IE enabled (matches x86 rpsxRFE).
				// Note: iopTestIntc does not read/modify guest GPRs, and flushing inside a
				// conditional branch via iopCacheFlushAll() would drop dirty state on the untaken path.
				a64::Label no_irq;
				armAsm->Tbz(RWARG1, 0, &no_irq);
				armEmitCall(reinterpret_cast<const void*>(&iopTestIntc));
				armAsm->Bind(&no_irq);
				return true;
			}
			recEmitInterpInline(op);
			if (rs == 0x10)
				armEmitCall(reinterpret_cast<const void*>(&iopTestIntc));
			return true;
		case 0x12: // COP2: GTE ops + MFC2/CFC2/MTC2/CTC2 (psxCOP2 dispatches on funct)
			recEmitInterpInline(op);
			return true;
		case 0x32: // LWC2 — GTE quad load
		case 0x3A: // SWC2 — GTE quad store
			recEmitInterpInline(op);
			return true;

		default: return false;
	}
}

// Compile one straight-line or delay-slot instruction: native generator if we have one,
// otherwise an inline interpreter call. Must not be a branch (the caller guarantees this
// for delay slots).
static void recEmitOp(u32 op)
{
	if (!recTranslateOp(op))
		recEmitInterpInline(op);
}

// --------------------------------------------------------------------------------------
//  Idle-loop detection (mirrors x86 iR3000A.cpp s_nBlockFF / iPsxBranchTest)
// --------------------------------------------------------------------------------------
// The IOP spends most of its time in its kernel's idle thread, a `j self` with a nop in
// the delay slot. Emulating that one iteration at a time costs a dispatch per two guest
// cycles - tens of millions a second, all on the EE thread - for nothing: only an event
// (interrupt, DMA, timer) can get the IOP out of it. Like the x86 rec under the WaitLoop
// speedhack, a block that branches back to its own start with nothing but nops around
// the branch is marked, and each time it is taken the IOP is fast-forwarded to its next
// event or the end of its timeslice, whichever comes first.

// Static target of a non-linking branch/jump, or 0xffffffff when it has none (JR/JALR)
// or writes a link register (JAL, BLTZAL, BGEZAL), which x86 never sees in an idle loop.
static u32 recIopStaticBranchTarget(u32 op, u32 branchpc)
{
	const u32 delaypc = branchpc + 4;
	const u32 btarget = delaypc + (static_cast<u32>(static_cast<s32>(static_cast<s16>(op))) << 2);
	switch (op >> 26)
	{
		case 0x02: return (delaypc & 0xf0000000u) | ((op & 0x03ffffffu) << 2); // J
		case 0x04: case 0x05: case 0x06: case 0x07: return btarget; // BEQ BNE BLEZ BGTZ
		case 0x01: // REGIMM: BLTZ / BGEZ only
		{
			const u32 rt = (op >> 16) & 0x1f;
			return (rt == 0x00 || rt == 0x01) ? btarget : 0xffffffffu;
		}
		default: return 0xffffffffu;
	}
}

// --------------------------------------------------------------------------------------
//  Block compiler
// --------------------------------------------------------------------------------------
// Compile a straight-line run starting at startpc into one self-contained host block and
// install its entry in the recLUT slot for startpc. The block:
//   - has a prologue (save x19+LR, pin RESTATEPTR=&psxRegs) and epilogue (restore, RET);
//   - emits native ops we can codegen, charging 1 guest cycle each (R3000A is 1 cycle/op);
//   - if the FIRST op is un-compilable, emits a one-shot interpreter single-step block
//     (iopExecuteOneInst handles its own pc/delay/cycle), then RETs;
//   - otherwise ends at the next un-compilable op / a branch / the length cap, writing
//     psxRegs.pc and charging the accumulated block cycles to psxRegs.cycle.
// Strictly whitelist delay-slot instructions guaranteed to emit native code with zero C++ calls
// (never clobbering w15). Unimplemented SPECIAL functs fall through to recEmitInterpInline!
static __fi bool recIopDelayNoCall(u32 delay_op)
{
	if (delay_op == 0)
		return true;
	const u32 d_op = delay_op >> 26;
	if (d_op >= 0x08u && d_op <= 0x0fu)
		return true;
	if (d_op == 0x00u)
	{
		switch (delay_op & 0x3fu)
		{
			case 0x00: case 0x02: case 0x03: case 0x04: case 0x06: case 0x07:
			case 0x10: case 0x11: case 0x12: case 0x13:
			case 0x18: case 0x19: case 0x1a: case 0x1b:
			case 0x20: case 0x21: case 0x22: case 0x23:
			case 0x24: case 0x25: case 0x26: case 0x27:
			case 0x2a: case 0x2b:
				return true;
			default:
				return false;
		}
	}
	return false;
}

static void recRecompile(u32 startpc)
{
	if (recPtr >= recPtrEnd - RECOMPILE_HEADROOM)
		iopRecNeedsReset = true;
	if (iopRecNeedsReset)
		recResetRaw();

	armSetAsmPtr(recPtr, recPtrEnd - recPtr, &s_const_pool);
	u8* const entry = armStartBlock(8); // 8B alignment for Cortex-A73 L1I density (Opt #37)

	// No per-block prologue: IopEnter already saved x19-x28+LR and pinned x19-x22.
	iopCacheReset();
	s_iopColdStubs.clear();
	s_iopPendingLinks.clear();

	// Helper: direct pointer instruction fetch in IOP RAM / BIOS ROM (Opt #37).
	auto fetch_iop_op = [](u32 addr) -> u32 {
		const u32 paddr = addr & 0x1fffffffu;
		if (paddr <= Ps2MemSize::ExposedIopRam - 4u)
			return *reinterpret_cast<const u32*>(&iopMem->Main[paddr]);
		if (paddr >= 0x1fc00000u && paddr <= 0x1fc00000u + Ps2MemSize::Rom - 4u)
			return *reinterpret_cast<const u32*>(&eeMem->ROM[paddr - 0x1fc00000u]);
		return iopMemRead32(addr);
	};

	u32 pc = startpc;
	u32 max_pc = startpc;
	u32 block_cycles = 0;
	u32 compiled = 0;
	bool interp_step = false;
	bool body_all_nops = true; // everything before the branch so far is a nop
	bool idle_loop = false;
	bool direct_tail_emitted = false;
	struct IopSideExit
	{
		a64::Label label;
		u32 btarget;
		u32 cycles;
		IopGprCacheState cache_snap;
	};
	std::deque<IopSideExit> side_exits;
	static constexpr size_t kMaxIopSideExits = 8;

	auto emit_cycle_tail = [&](u32 cycles) {
		if (cycles != 0)
		{
			armAsm->Ldr(RXARG1, a64::MemOperand(RESTATEPTR, IOP_CYCLE_OFFSET));
			if (!s_iop_ps1_mode)
				armAsm->Ldr(RWARG3, a64::MemOperand(RESTATEPTR, IOP_CYCLEEE_OFFSET));
			armAsm->Add(RXARG1, RXARG1, cycles);
			if (!s_iop_ps1_mode)
				armAsm->Subs(RWARG3, RWARG3, cycles * 8);
			armAsm->Str(RXARG1, a64::MemOperand(RESTATEPTR, IOP_CYCLE_OFFSET));
			if (!s_iop_ps1_mode)
				armAsm->Str(RWARG3, a64::MemOperand(RESTATEPTR, IOP_CYCLEEE_OFFSET));
		}
	};

	auto emit_exit_check_pc = [&](u32 target_pc, bool skip_cycle_check) {
		if (!s_iop_ps1_mode && !skip_cycle_check && block_cycles != 0)
		{
			a64::Label do_exit;
			armAsm->Ldr(RXARG2, a64::MemOperand(RESTATEPTR, IOP_NEXTEVENTCYCLE_OFFSET));
			armAsm->Ccmp(RXARG1, RXARG2, a64::NoFlag, a64::gt);
			armAsm->B(a64::ge, &do_exit);
			recIopEmitChainToPc(target_pc);
			armAsm->Bind(&do_exit);
			recEmitWritePc(target_pc);
			armEmitJmp(IopExit);
		}
		else if (!s_iop_ps1_mode)
		{
			recIopEmitChainToPc(target_pc);
		}
		else
		{
			recEmitWritePc(target_pc);
			armEmitJmp(IopExit);
		}
	};

	for (;;)
	{
		const u32 op = fetch_iop_op(pc);

		if (recIsHandledBranch(op))
		{
			const u32 delay_op = fetch_iop_op(pc + 4);
			const u32 opcode = op >> 26;
			const u32 funct = op & 0x3f;
			const u32 rs = (op >> 21) & 0x1f;
			const u32 rd = (op >> 11) & 0x1f;

			// Compile-time IRX import stub resolution (Opt #2, matches x86 psxRecompileIrxImport):
			// only flush & call HLE when the stub actually has an HLE/debug handler!
			const bool magic_j = opcode == 0x02 && (delay_op >> 16) == 0x2400;
			if (magic_j)
			{
				const u16 idx = static_cast<u16>(delay_op & 0xffffu);
				const u32 import_table = R3000A::irxImportTableAddr(pc + 4);
				if (import_table != 0)
				{
					char name_buf[9] = {};
					const u32 np = (import_table + 12u) & 0x1fffffffu;
					if (np <= Ps2MemSize::ExposedIopRam - 8u)
					{
						std::memcpy(name_buf, &iopMem->Main[np], 8);
					}
					else
					{
						const u32 n0 = iopMemRead32(import_table + 12);
						const u32 n1 = iopMemRead32(import_table + 16);
						std::memcpy(name_buf, &n0, 4);
						std::memcpy(name_buf + 4, &n1, 4);
					}
					const std::string_view libname(name_buf, ::strnlen(name_buf, 8));
					const irxHLE hle = R3000A::irxImportHLE(libname, idx);
					const irxDEBUG dbg = R3000A::irxImportDebug(libname, idx);
					if (hle || dbg)
					{
						iopCacheFlushAndKillAll();
						armAsm->Mov(RWARG1, delay_op);
						armAsm->Str(RWARG1, a64::MemOperand(RESTATEPTR, IOP_CODE_OFFSET));
						recEmitWritePc(pc + 4);
						if (dbg)
							armEmitCall(reinterpret_cast<const void*>(dbg));
						if (hle)
						{
							armEmitCall(reinterpret_cast<const void*>(hle));
							// If HLE returned non-zero it already set psxRegs.pc (e.g. return addr).
							a64::Label hle_not_handled;
							armAsm->Cbz(RWRET, &hle_not_handled);
							block_cycles += 1;
							emit_cycle_tail(block_cycles);
							if (!s_iop_ps1_mode)
							{
								armAsm->Ldr(RXARG2, a64::MemOperand(RESTATEPTR, IOP_NEXTEVENTCYCLE_OFFSET));
								armAsm->Ccmp(RXARG1, RXARG2, a64::NoFlag, a64::gt);
								armEmitCondBranch(a64::ge, IopExit);
								armEmitJmp(IopDispatcher);
							}
							else
							{
								armEmitJmp(IopExit);
							}
							armAsm->Bind(&hle_not_handled);
							// HLE returned 0: execute the normal J target below.
							const u32 jtarget = ((op & 0x03ffffffu) << 2) | ((pc + 4) & 0xf0000000u);
							block_cycles += 1; // +1 more for delay slot (total 2)
							emit_cycle_tail(block_cycles);
							emit_exit_check_pc(jtarget, false);
							direct_tail_emitted = true;
							break;
						}
					}
					// No HLE/debug: fall through and compile J + delay slot natively with chaining!
				}
				else
				{
					if (compiled == 0)
					{
						iopCacheFlushAndKillAll();
						armAsm->Mov(RWARG1, pc);
						armAsm->Mov(RWARG2, idx);
						armEmitCall(reinterpret_cast<const void*>(recHelperIrxImport));
						block_cycles += 1;
					}
					else
					{
						recEmitWritePc(pc);
					}
					break;
				}
			}
			if (recIsHandledBranch(delay_op) || recIopIsMtc0Status(delay_op))
			{
				if (compiled == 0)
				{
					armEmitCall(reinterpret_cast<const void*>(recHelperInterpStep));
					interp_step = true;
				}
				else
				{
					recEmitWritePc(pc); // next dispatch single-steps the branch
				}
				break;
			}

			const u32 delaypc = pc + 4;
			const u32 fallthrough = pc + 8;
			const u32 jtarget = ((op & 0x03ffffffu) << 2) | (delaypc & 0xf0000000u);
			const u32 btarget = delaypc + (static_cast<u32>(static_cast<s32>(static_cast<s16>(op))) << 2);

			idle_loop = EmuConfig.Speedhacks.WaitLoop && body_all_nops && delay_op == 0 &&
						recIopStaticBranchTarget(op, pc) == startpc;

			// Inline idle-loop fast-forward in JIT for PS2 mode (Opt #16).
			if (idle_loop && !s_iop_ps1_mode)
			{
				recEmitIopBranch(op, pc);
				block_cycles += 2;
				iopCacheFlushAndKillAll();
				emit_cycle_tail(block_cycles);
				// If conditional wait loop fell through (pc != startpc), keep running via dispatcher!
				armAsm->Ldr(RWARG1, a64::MemOperand(RESTATEPTR, IOP_PC_OFFSET));
				armAsm->Mov(RSCRATCH2W, startpc);
				armAsm->Cmp(RWARG1, RSCRATCH2W);
				a64::Label did_loop;
				armAsm->B(a64::eq, &did_loop);
				armAsm->Ldr(RWARG3, a64::MemOperand(RESTATEPTR, IOP_CYCLEEE_OFFSET));
				armAsm->Cmp(RWARG3, 0);
				armEmitCondBranch(a64::le, IopExit);
				armAsm->Ldr(RXARG1, a64::MemOperand(RESTATEPTR, IOP_CYCLE_OFFSET));
				armAsm->Ldr(RXARG2, a64::MemOperand(RESTATEPTR, IOP_NEXTEVENTCYCLE_OFFSET));
				armAsm->Cmp(RXARG1, RXARG2);
				armEmitCondBranch(a64::pl, IopExit);
				armEmitJmp(IopDispatcherDirect);
				armAsm->Bind(&did_loop);
				// Inline recIopIdleSkip(): advance cycle up to min(cycle + (iopCycleEE+7)>>3, iopNextEventCycle).
				a64::Label skip_exit;
				armAsm->Ldr(RWARG1, a64::MemOperand(RESTATEPTR, IOP_CYCLEEE_OFFSET));
				armAsm->Cmp(RWARG1, 0);
				armAsm->B(a64::le, &skip_exit);
				armAsm->Add(RWARG2, RWARG1, 7);
				armAsm->Lsr(RWARG2, RWARG2, 3); // remain_iop (zero-extended in RXARG2)
				armAsm->Ldr(RXARG3, a64::MemOperand(RESTATEPTR, IOP_CYCLE_OFFSET)); // cycle
				armAsm->Add(RXARG2, RXARG3, RXARG2); // target = cycle + remain_iop
				armAsm->Ldr(RXARG4, a64::MemOperand(RESTATEPTR, IOP_NEXTEVENTCYCLE_OFFSET));
				armAsm->Cmp(RXARG2, RXARG4);
				armAsm->Csel(RXARG2, RXARG4, RXARG2, a64::ge); // target = min(target, nextEvent)
				armAsm->Subs(RXARG4, RXARG2, RXARG3); // delta = target - cycle
				armAsm->B(a64::le, &skip_exit);
				armAsm->Str(RXARG2, a64::MemOperand(RESTATEPTR, IOP_CYCLE_OFFSET));
				armAsm->Sub(RWARG1, RWARG1, a64::Operand(RWARG4, a64::LSL, 3));
				armAsm->Str(RWARG1, a64::MemOperand(RESTATEPTR, IOP_CYCLEEE_OFFSET));
				armAsm->Bind(&skip_exit);
				armEmitJmp(IopExit);
				direct_tail_emitted = true;
				break;
			}

			// Direct branch-chaining paths for PS2 mode (Opt #1, #21, #36).
			if (!s_iop_ps1_mode && !idle_loop)
			{
				// Unconditional J / JAL -> forward-jump superblock continuation or direct chained exit!
				if (opcode == 0x02 || opcode == 0x03)
				{
					const bool j_delay_no_call = recIopDelayNoCall(delay_op);
					if (opcode == 0x02 && j_delay_no_call && jtarget > fallthrough &&
						((jtarget & ~0xfffu) == (startpc & ~0xfffu)) && (compiled + 4) < MAX_BLOCK_INSTS)
					{
						if (delay_op != 0)
							recEmitOp(delay_op);
						body_all_nops = false;
						block_cycles += 2;
						compiled += 2;
						pc = jtarget;
						if (pc + 8u > max_pc)
							max_pc = pc + 8u;
						continue;
					}
					if (opcode == 0x03)
						iopWriteLink(31, fallthrough);
					if (delay_op != 0)
						recEmitOp(delay_op);
					block_cycles += 2;
					iopCacheFlushAndKillAll();
					emit_cycle_tail(block_cycles);
					emit_exit_check_pc(jtarget, false);
					direct_tail_emitted = true;
					break;
				}
				// Dynamic JR / JALR -> IopDispatcherDirect with target PC in RWARG1 (Opt #21)!
				if (opcode == 0x00 && (funct == 0x08 || funct == 0x09))
				{
					// Save target PC in w15 only if delay_op is safe (no C++ call), else write psxRegs.pc.
					const bool delay_no_call = recIopDelayNoCall(delay_op);
					if (delay_no_call)
					{
						if (rs == 0)
							armAsm->Mov(a64::w15, 0);
						else
							iopMovW(a64::w15, iopCacheLoad(rs));
						if (funct == 0x09 && rd != 0)
							iopWriteLink(rd, fallthrough);
						if (delay_op != 0)
							recEmitOp(delay_op);
						block_cycles += 2;
						iopCacheFlushAndKillAll();
						emit_cycle_tail(block_cycles);
						a64::Label jr_exit, ic_miss;
						IopJumpCacheEntry* const ic = &s_iopMonoIC[s_iopMonoICCursor++ & (kIopMonoICSize - 1)];
						armAsm->Ldr(RXARG2, a64::MemOperand(RESTATEPTR, IOP_NEXTEVENTCYCLE_OFFSET));
						armAsm->Ccmp(RXARG1, RXARG2, a64::NoFlag, a64::gt);
						armAsm->B(a64::ge, &jr_exit);
						armMoveAddressToReg(RXARG2, ic);
						armAsm->Ldp(a64::w3, a64::w4, a64::MemOperand(RXARG2));
						armMoveAddressToReg(a64::x5, SysMemory::GetIOPRec());
						armAsm->Cmp(a64::w3, a64::w15);
						armAsm->B(&ic_miss, a64::ne);
						armAsm->Add(a64::x4, a64::x4, a64::x5);
						armAsm->Br(a64::x4);
						armAsm->Bind(&ic_miss);
						iopMovW(RWARG1, a64::w15);
						armEmitJmp(IopDispatcherDirectMono);
						armAsm->Bind(&jr_exit);
						armAsm->Str(a64::w15, a64::MemOperand(RESTATEPTR, IOP_PC_OFFSET));
						armEmitJmp(IopExit);
						direct_tail_emitted = true;
						break;
					}
					// Delay slot might call C++: keep safe psxRegs.pc write.
					recEmitIopBranch(op, pc);
					recEmitOp(delay_op);
					block_cycles += 2;
					break;
				}
				// Conditional branches with NOP or call-free delay slot: direct CBZ/CBNZ/B.cond chaining!
				const bool delay_no_call = recIopDelayNoCall(delay_op);
				const bool is_regimm_chainable = (opcode == 0x01) && ((((op >> 16) & 0x1f) == 0x00) || (((op >> 16) & 0x1f) == 0x01));
				if (delay_no_call && (opcode != 0x01 || is_regimm_chainable))
				{
					const a64::Condition cond = recEmitIopBranchCmp(op);
					if (cond == a64::al || cond == a64::nv)
					{
						const u32 cont_pc = (cond == a64::al) ? btarget : fallthrough;
						if (cont_pc > fallthrough - 4u && cont_pc >= fallthrough &&
							((cont_pc & ~0xfffu) == (startpc & ~0xfffu)) && (compiled + 4) < MAX_BLOCK_INSTS)
						{
							if (delay_op != 0)
								recEmitOp(delay_op);
							body_all_nops = false;
							block_cycles += 2;
							compiled += 2;
							pc = cont_pc;
							if (pc + 8u > max_pc)
								max_pc = pc + 8u;
							continue;
						}
						if (delay_op != 0)
							recEmitOp(delay_op);
						block_cycles += 2;
						iopCacheFlushAndKillAll();
						emit_cycle_tail(block_cycles);
						emit_exit_check_pc(cont_pc, false);
						direct_tail_emitted = true;
						break;
					}
					if (btarget > fallthrough &&
						((btarget & ~0xfffu) == (startpc & ~0xfffu)) &&
						side_exits.size() < kMaxIopSideExits && (compiled + 4) < MAX_BLOCK_INSTS)
					{
						armAsm->Cset(a64::w15, cond);
						if (delay_op != 0)
							recEmitOp(delay_op);
						IopSideExit& se = side_exits.emplace_back();
						se.btarget = btarget;
						se.cycles = block_cycles + 2;
						se.cache_snap = s_iopCache;
						armAsm->Cbnz(a64::w15, &se.label);
						body_all_nops = false;
						block_cycles += 2;
						compiled += 2;
						pc = fallthrough;
						if (pc + 8u > max_pc)
							max_pc = pc + 8u;
						continue;
					}
					armAsm->Cset(a64::w15, cond);
					if (delay_op != 0)
						recEmitOp(delay_op);
					block_cycles += 2;
					iopCacheFlushAndKillAll();
					emit_cycle_tail(block_cycles);
					a64::Label do_taken, do_exit;
					armAsm->Ldr(RXARG2, a64::MemOperand(RESTATEPTR, IOP_NEXTEVENTCYCLE_OFFSET));
					armAsm->Ccmp(RXARG1, RXARG2, a64::NoFlag, a64::gt);
					armAsm->B(a64::ge, &do_exit);
					armAsm->Cbnz(a64::w15, &do_taken);
					recIopEmitChainToPc(fallthrough);
					armAsm->Bind(&do_taken);
					recIopEmitChainToPc(btarget);
					armAsm->Bind(&do_exit);
					armAsm->Mov(RSCRATCHW, fallthrough);
					armAsm->Mov(RSCRATCH2W, btarget);
					armAsm->Cmp(a64::w15, 0);
					armAsm->Csel(RSCRATCHW, RSCRATCH2W, RSCRATCHW, a64::ne);
					iopWritePcReg(RSCRATCHW);
					armEmitJmp(IopExit);
					direct_tail_emitted = true;
					break;
				}
			}

			// Emit the branch effect (writes psxRegs.pc + any link), then the delay slot.
			// The block ends here; the dispatcher re-reads psxRegs.pc for the next block.
			recEmitIopBranch(op, pc);
			recEmitOp(delay_op);
			block_cycles += 2; // branch + delay slot, 1 cycle each (R3000A is 1 cycle/op)
			break;
		}

		const u32 opcode = op >> 26;
		const u32 funct = op & 0x3f;
		const u32 rs = (op >> 21) & 0x1f;
		const u32 rt = (op >> 16) & 0x1f;
		const u32 rd = (op >> 11) & 0x1f;
		const u32 sa = (op >> 6) & 0x1f;

		// Native SYSCALL / BREAK (Opt #19): emit exception setup and end block without interpreter.
		if (opcode == 0x00 && (funct == 0x0c || funct == 0x0d))
		{
			iopCacheFlushAndKillAll();
			armAsm->Mov(RWARG1, funct == 0x0c ? 0x20u : 0x24u);
			armAsm->Mov(RWARG2, pc);
			armEmitCall(reinterpret_cast<const void*>(&recHelperIopException));
			block_cycles += 1;
			emit_cycle_tail(block_cycles);
			if (!s_iop_ps1_mode)
			{
				armAsm->Ldr(RXARG2, a64::MemOperand(RESTATEPTR, IOP_NEXTEVENTCYCLE_OFFSET));
				armAsm->Ccmp(RXARG1, RXARG2, a64::NoFlag, a64::gt);
				armEmitCondBranch(a64::ge, IopExit);
				armEmitJmp(IopDispatcher);
			}
			else
			{
				armEmitJmp(IopExit);
			}
			direct_tail_emitted = true;
			break;
		}

		// Peephole (Opt #36): SLL dst, src, 16/24 + SRA/SRL dst, dst, 16/24 -> SXTH/SXTB/UXTH/UXTB.
		if (compiled + 1 < MAX_BLOCK_INSTS && opcode == 0x00 && funct == 0x00 &&
			rd != 0 && (sa == 16 || sa == 24))
		{
			const u32 next_op = fetch_iop_op(pc + 4);
			const u32 n_op = next_op >> 26;
			const u32 n_fn = next_op & 0x3f;
			const u32 n_rt = (next_op >> 16) & 0x1f;
			const u32 n_rd = (next_op >> 11) & 0x1f;
			const u32 n_sa = (next_op >> 6) & 0x1f;
			if (n_op == 0x00 && (n_fn == 0x02 || n_fn == 0x03) && n_sa == sa && n_rt == rd && n_rd == rd)
			{
				if (s_iopConst.known[rt])
				{
					const u32 v = s_iopConst.val[rt];
					const u32 res = (sa == 16)
						? ((n_fn == 0x03) ? static_cast<u32>(static_cast<s16>(v)) : (v & 0xffffu))
						: ((n_fn == 0x03) ? static_cast<u32>(static_cast<s8>(v))  : (v & 0xffu));
					armAsm->Mov(iopCacheDest(rd), res);
					iopConstSet(rd, res);
				}
				else
				{
					const a64::Register& src = iopCacheLoad(rt);
					const a64::Register& dst = iopCacheDest(rd, rt);
					if (sa == 16)
						(n_fn == 0x03) ? armAsm->Sxth(dst, src) : armAsm->Uxth(dst, src);
					else
						(n_fn == 0x03) ? armAsm->Sxtb(dst, src) : armAsm->Uxtb(dst, src);
					iopConstKill(rd);
				}
				body_all_nops = false;
				block_cycles += 2;
				pc += 8;
				compiled += 2;
				continue;
			}
		}

		// Pair fusion (Opt #20): LWL+LWR / LWR+LWL and SWL+SWR / SWR+SWL into 1 unaligned 32b access.
		if (compiled + 1 < MAX_BLOCK_INSTS && (opcode == 0x22 || opcode == 0x26 || opcode == 0x2A || opcode == 0x2E))
		{
			const u32 next_op = fetch_iop_op(pc + 4);
			const u32 n_op = next_op >> 26;
			const u32 n_rs = (next_op >> 21) & 0x1f;
			const u32 n_rt = (next_op >> 16) & 0x1f;
			const s32 imm1 = static_cast<s16>(op);
			const s32 imm2 = static_cast<s16>(next_op);
			const bool is_load_pair = ((opcode == 0x22 && n_op == 0x26 && imm1 == imm2 + 3) ||
			                           (opcode == 0x26 && n_op == 0x22 && imm2 == imm1 + 3)) &&
			                          rt != 0 && rt == n_rt && rs == n_rs && rt != rs;
			const bool is_store_pair = ((opcode == 0x2A && n_op == 0x2E && imm1 == imm2 + 3) ||
			                            (opcode == 0x2E && n_op == 0x2A && imm2 == imm1 + 3)) &&
			                           rt == n_rt && rs == n_rs;
			if (is_load_pair || is_store_pair)
			{
				const s32 base_imm = std::min(imm1, imm2);
				if (is_load_pair)
					iopEmitLoadUnalignedPair(rt, rs, base_imm);
				else
					iopEmitStoreUnalignedPair(rt, rs, base_imm);
				body_all_nops = false;
				block_cycles += 2;
				pc += 8;
				compiled += 2;
				continue;
			}
		}

		// Compare-and-branch fusion (Opt #17): SLT(I)(U) + BEQ/BNE(dst, $0) skips Cmp(dst, 0)!
		if (!s_iop_ps1_mode &&
			((opcode == 0x0A || opcode == 0x0B) || (opcode == 0x00 && (funct == 0x2A || funct == 0x2B))))
		{
			const bool is_imm = (opcode == 0x0A || opcode == 0x0B);
			const u32 dst_reg = is_imm ? rt : rd;
			const u32 next_op = fetch_iop_op(pc + 4);
			const u32 n_op = next_op >> 26;
			const u32 n_rs = (next_op >> 21) & 0x1f;
			const u32 n_rt = (next_op >> 16) & 0x1f;
			if (dst_reg != 0 && !s_iopConst.known[rs] && (is_imm || (!s_iopConst.known[rt] && rs != rt)) &&
				(n_op == 0x04 || n_op == 0x05) &&
				((n_rs == dst_reg && n_rt == 0) || (n_rt == dst_reg && n_rs == 0)))
			{
				const u32 delay_op = fetch_iop_op(pc + 8);
				if (!recIsHandledBranch(delay_op) && !recIopIsMtc0Status(delay_op))
				{
					// Emit SLT comparison + Cset (which preserves NZCV!).
					a64::Condition lt_cond;
					if (is_imm)
					{
						lt_cond = (opcode == 0x0A) ? a64::lt : a64::lo;
						const a64::Register& src = iopCacheLoad(rs);
						const a64::Register& d = iopCacheDest(dst_reg, rs);
						armAsm->Cmp(src, static_cast<s32>(static_cast<s16>(op)));
						armAsm->Cset(d, lt_cond);
					}
					else
					{
						lt_cond = (funct == 0x2A) ? a64::lt : a64::lo;
						const a64::Register& lhs = iopCacheLoad(rs);
						const a64::Register& rhs = iopCacheLoad(rt);
						const a64::Register& d = iopCacheDest(dst_reg, rs, rt);
						armAsm->Cmp(lhs, rhs);
						armAsm->Cset(d, lt_cond);
					}
					iopConstKill(dst_reg);
					const a64::Condition br_cond = (n_op == 0x05) ? lt_cond : a64::InvertCondition(lt_cond);
					const u32 bdelay = pc + 8;
					const u32 btarget = bdelay + (static_cast<u32>(static_cast<s32>(static_cast<s16>(next_op))) << 2);
					const u32 bfall = pc + 12;
					const bool slt_delay_no_call = recIopDelayNoCall(delay_op);
					if (slt_delay_no_call)
					{
						if (btarget > bfall && ((btarget & ~0xfffu) == (startpc & ~0xfffu)) &&
							side_exits.size() < kMaxIopSideExits && (compiled + 5) < MAX_BLOCK_INSTS)
						{
							armAsm->Cset(a64::w15, br_cond);
							if (delay_op != 0)
								recEmitOp(delay_op);
							IopSideExit& se = side_exits.emplace_back();
							se.btarget = btarget;
							se.cycles = block_cycles + 3;
							se.cache_snap = s_iopCache;
							armAsm->Cbnz(a64::w15, &se.label);
							body_all_nops = false;
							block_cycles += 3;
							compiled += 3;
							pc = bfall;
							if (pc + 8u > max_pc)
								max_pc = pc + 8u;
							continue;
						}
						armAsm->Cset(a64::w15, br_cond);
						if (delay_op != 0)
							recEmitOp(delay_op);
						block_cycles += 3;
						iopCacheFlushAndKillAll();
						emit_cycle_tail(block_cycles);
						a64::Label do_taken, do_exit;
						armAsm->Ldr(RXARG2, a64::MemOperand(RESTATEPTR, IOP_NEXTEVENTCYCLE_OFFSET));
						armAsm->Ccmp(RXARG1, RXARG2, a64::NoFlag, a64::gt);
						armAsm->B(a64::ge, &do_exit);
						armAsm->Cbnz(a64::w15, &do_taken);
						recIopEmitChainToPc(bfall);
						armAsm->Bind(&do_taken);
						recIopEmitChainToPc(btarget);
						armAsm->Bind(&do_exit);
						armAsm->Mov(RSCRATCHW, bfall);
						armAsm->Mov(RSCRATCH2W, btarget);
						armAsm->Cmp(a64::w15, 0);
						armAsm->Csel(RSCRATCHW, RSCRATCH2W, RSCRATCHW, a64::ne);
						iopWritePcReg(RSCRATCHW);
						armEmitJmp(IopExit);
					}
					else
					{
						iopSelectPc(btarget, bfall, br_cond);
						recEmitOp(delay_op);
						block_cycles += 3;
						iopCacheFlushAndKillAll();
						emit_cycle_tail(block_cycles);
						armAsm->Ldr(RXARG2, a64::MemOperand(RESTATEPTR, IOP_NEXTEVENTCYCLE_OFFSET));
						armAsm->Ccmp(RXARG1, RXARG2, a64::NoFlag, a64::gt);
						armEmitCondBranch(a64::ge, IopExit);
						armEmitJmp(IopDispatcher);
					}
					direct_tail_emitted = true;
					break;
				}
			}
		}

		if (recTranslateOp(op))
		{
			body_all_nops = body_all_nops && op == 0;
			block_cycles++;
			pc += 4;
			// Exit to recExecuteBlock() if MTC0 Status sets bit 16 (IsC == 1) so the interpreter
			// steps the cache-flush loop without wiping the IOP JIT cache.
			// MTC0 Status left IsC (0/1) in RWARG2.
			if (recIopIsMtc0Status(op))
			{
				a64::Label isc_ok;
				armAsm->Cbz(RWARG2, &isc_ok);
				iopCacheEmitFlushAll();
				emit_cycle_tail(block_cycles);
				recEmitWritePc(pc);
				armEmitJmp(IopExit);
				armAsm->Bind(&isc_ok);
			}
			if (++compiled >= MAX_BLOCK_INSTS)
			{
				if (!s_iop_ps1_mode)
				{
					iopCacheFlushAndKillAll();
					emit_cycle_tail(block_cycles);
					emit_exit_check_pc(pc, false);
					direct_tail_emitted = true;
				}
				else
				{
					recEmitWritePc(pc);
				}
				break;
			}
			continue;
		}

		// Un-compilable op.
		if (compiled == 0)
		{
			armEmitCall(reinterpret_cast<const void*>(recHelperInterpStep));
			interp_step = true;
			break;
		}

		// End the block; the next dispatch single-steps this op.
		recEmitWritePc(pc);
		break;
	}

	if (!direct_tail_emitted)
	{
		// Flush any dirty cached IOP GPRs before leaving the block.
		iopCacheFlushAndKillAll();

		// Charge native block cycles to psxRegs.cycle (and iopCycleEE in PS2 mode).
		if (interp_step)
		{
			armEmitJmp(IopExit);
		}
		else
		{
			emit_cycle_tail(block_cycles);

			// Tell recExecuteBlock this was an idle loop (PS1 mode fallback).
			if (idle_loop)
			{
				armMoveAddressToReg(RXARG1, &s_iop_idle_pc);
				armAsm->Mov(RWARG2, startpc);
				armAsm->Str(RWARG2, a64::MemOperand(RXARG1));
				armMoveAddressToReg(RXARG1, &s_iop_idle_hit);
				armAsm->Mov(RWARG2, 1);
				armAsm->Strb(RWARG2, a64::MemOperand(RXARG1));
				armEmitJmp(IopExit);
			}
			else if (!s_iop_ps1_mode)
			{
				if (block_cycles != 0)
				{
					armAsm->Ldr(RXARG2, a64::MemOperand(RESTATEPTR, IOP_NEXTEVENTCYCLE_OFFSET));
					armAsm->Ccmp(RXARG1, RXARG2, a64::NoFlag, a64::gt);
					armEmitCondBranch(a64::ge, IopExit);
				}
				armEmitJmp(IopDispatcher);
			}
			else
			{
				armEmitJmp(IopExit);
			}
		}
	}

	// Emit cold taken side-exit stubs for IOP forward-branch superblocks (before cold stub linking).
	for (IopSideExit& se : side_exits)
	{
		armAsm->Bind(&se.label);
		for (size_t i = 0; i < std::size(se.cache_snap.entries); i++)
		{
			const IopGprCacheEntry& e = se.cache_snap.entries[i];
			if (e.guest != 0xff && e.dirty)
				armAsm->Str(armWRegister(IOP_GPR_CACHE_REGS[i]), iopGpr(e.guest));
		}
		emit_cycle_tail(se.cycles);
		a64::Label do_exit;
		armAsm->Ldr(RXARG2, a64::MemOperand(RESTATEPTR, IOP_NEXTEVENTCYCLE_OFFSET));
		armAsm->Ccmp(RXARG1, RXARG2, a64::NoFlag, a64::gt);
		armAsm->B(a64::ge, &do_exit);
		recIopEmitChainToPc(se.btarget);
		armAsm->Bind(&do_exit);
		recEmitWritePc(se.btarget);
		armEmitJmp(IopExit);
	}

	// Capture concrete addresses for any ChainFallback stubs before iopEmitColdStubs() clears them.
	std::vector<u8*> fb_addrs;
	if (!s_iopPendingLinks.empty())
	{
		fb_addrs.resize(s_iopColdStubs.size(), nullptr);
		// Record relative offsets via VIXL label binding right inside emission:
		for (size_t i = 0; i < s_iopColdStubs.size(); i++)
		{
			IopColdStub& stub = s_iopColdStubs[i];
			armAsm->Bind(&stub.entry);
			switch (stub.kind)
			{
				case IopColdKind::Load:
				{
					if (stub.has_vaddr_imm)
						armAsm->Mov(RWARG1, stub.vaddr_imm);
					const void* fn = (stub.bits == 8)  ? reinterpret_cast<const void*>(&iopMemRead8) :
					                 (stub.bits == 16) ? reinterpret_cast<const void*>(&iopMemRead16) :
					                                     reinterpret_cast<const void*>(&iopMemRead32);
					armEmitCall(fn);
					if (stub.has_dst)
					{
						switch (stub.bits)
						{
							case 8:  stub.sign ? armAsm->Sxtb(stub.reg, RWRET) : armAsm->Uxtb(stub.reg, RWRET); break;
							case 16: stub.sign ? armAsm->Sxth(stub.reg, RWRET) : armAsm->Uxth(stub.reg, RWRET); break;
							case 32: iopMovW(stub.reg, RWRET); break;
						}
					}
					armAsm->B(&stub.resume);
					break;
				}
				case IopColdKind::Store:
				{
					if (stub.has_vaddr_imm)
						armAsm->Mov(RWARG1, stub.vaddr_imm);
					iopMovW(RWARG2, stub.reg);
					const void* fn = (stub.bits == 8)  ? reinterpret_cast<const void*>(&iopMemWrite8) :
					                 (stub.bits == 16) ? reinterpret_cast<const void*>(&iopMemWrite16) :
					                                     reinterpret_cast<const void*>(&iopMemWrite32);
					armEmitCall(fn);
					armAsm->B(&stub.resume);
					break;
				}
				case IopColdKind::Smc:
				{
					if (stub.has_vaddr_imm)
						armAsm->Mov(RWARG1, stub.vaddr_imm);
					else
						armAsm->Mov(RWARG1, RWARG3);
					armEmitCall(reinterpret_cast<const void*>(&recIopSmcInvalidate));
					armAsm->B(&stub.resume);
					break;
				}
				case IopColdKind::ChainFallback:
				{
					fb_addrs[i] = armGetCurrentCodePointer();
					armAsm->Mov(RWARG1, stub.vaddr_imm);
					armEmitJmp(IopDispatcherDirect);
					break;
				}
			}
		}
		s_iopColdStubs.clear();
		for (const IopPendingLink& pl : s_iopPendingLinks)
		{
			if (pl.fb_stub_idx < fb_addrs.size() && fb_addrs[pl.fb_stub_idx] != nullptr)
				s_iopBlockLinks[pl.slot].push_back({pl.patch_site, fb_addrs[pl.fb_stub_idx]});
		}
		s_iopPendingLinks.clear();
	}
	else
	{
		iopEmitColdStubs();
	}

	recPtr = armEndBlock();

	// Mark every 512-byte IOP RAM chunk touched by this superblock in s_iopCodeLines.
	const u32 pstart = startpc & 0x1fffffffu;
	if (pstart < Ps2MemSize::ExposedIopRam)
	{
		const u32 end_pc = std::max(max_pc, pc + 8u);
		const u32 pend = std::min<u32>(Ps2MemSize::ExposedIopRam, end_pc & 0x1fffffffu);
		if (pend > pstart)
		{
			const u32 line_lo = pstart >> 9;
			const u32 line_hi = (pend - 1u) >> 9;
			for (u32 line = line_lo; line <= line_hi; ++line)
			{
				s_iopCodeLines[line] = 1;
				auto& vec = s_iopLineBlocks[line];
				if (vec.empty() || vec.back().first != pstart || vec.back().second != pend)
					vec.emplace_back(pstart, pend);
			}
		}
	}

	uptr* const self_slot = recPtrToBlock(startpc);
	*self_slot = reinterpret_cast<uptr>(entry);
	// Backpatch any earlier IOP blocks that emitted forward-link B stubs targeting startpc.
	if (auto it = s_iopBlockLinks.find(self_slot); it != s_iopBlockLinks.end())
	{
		for (const IopBlockLink& link : it->second)
		{
			const s64 disp = GetPCDisplacement(link.patch_site, entry);
			if (vixl::IsInt26(disp))
				armEmitJmpPtr(link.patch_site, entry, true);
		}
	}
}

// --------------------------------------------------------------------------------------
//  Timeslice accounting (mirrors R3000AInterpreter.cpp intExecuteBlock)
// --------------------------------------------------------------------------------------
// Convert `cycles` of IOP clock consumed into the EE timeslice debit. Default PS2 mode
// is a flat ×8; PS1 mode (HW_ICFG bit 3) uses the gcd ratio with a fractional carry.
static __fi void iopAddEECycles(u32 cycles)
{
	if (!(psxHu32(HW_ICFG) & (1 << 3))) [[likely]]
	{
		psxRegs.iopCycleEE -= cycles * 8;
		return;
	}

	const u32 cnum = 1280; // PS2CLK / gcd
	const u32 cdenom = 147; // PSXCLK / gcd
	const u32 t = (cnum * cycles) + psxRegs.iopCycleEECarry;
	psxRegs.iopCycleEE -= t / cdenom;
	psxRegs.iopCycleEECarry = t % cdenom;
}

// Called after an idle-loop block has branched back to itself. Mirrors the cycle
// arithmetic of x86 iPsxBranchTest: advance psxRegs.cycle by what is left of the EE
// timeslice (rounded up to IOP cycles), capped at the next scheduled IOP event, and
// charge the skipped cycles to the timeslice.
static void recIopIdleSkip()
{
	if (psxRegs.iopCycleEE <= 0)
		return;

	const u64 cycle = psxRegs.cycle;
	u64 target = cycle + ((static_cast<u32>(psxRegs.iopCycleEE) + 7) >> 3);
	if (static_cast<s64>(target - psxRegs.iopNextEventCycle) >= 0)
		target = psxRegs.iopNextEventCycle;
	if (static_cast<s64>(target - cycle) <= 0)
		return; // event already due - the event test right after this services it

	psxRegs.cycle = target;
	iopAddEECycles(static_cast<u32>(target - cycle));
}

static s32 recExecuteBlock(s32 eeCycles)
{
	psxRegs.iopBreak = 0;
	psxRegs.iopCycleEE = eeCycles;

	iopRecExecuting = true;

	const bool ps1_mode = (psxHu32(HW_ICFG) & (1 << 3)) != 0;
	if (ps1_mode != s_iop_ps1_mode) [[unlikely]]
	{
		s_iop_ps1_mode = ps1_mode;
		iopRecNeedsReset = true;
	}
	if (!ps1_mode) [[likely]]
	{
		while (psxRegs.iopCycleEE > 0)
		{
			if (iopRecNeedsReset || !IopEnter) [[unlikely]]
				recResetRaw();

			// Handle CP0.Status.IsC == 1 (cache-isolation flush loops) via interpreter without
			// resetting the IOP JIT cache or zero-filling 29 MB of recLutReserve.
			if ((psxRegs.CP0.n.Status & 0x10000u) != 0) [[unlikely]]
			{
				while (psxRegs.iopCycleEE > 0 && (psxRegs.CP0.n.Status & 0x10000u) != 0)
				{
					recHelperInterpStep();
					if (static_cast<s64>(psxRegs.cycle - psxRegs.iopNextEventCycle) >= 0) [[unlikely]]
						iopEventTest();
				}
				continue;
			}

			const uptr iop_base = reinterpret_cast<uptr>(SysMemory::GetIOPRec());
			for (;;)
			{
				const u32 block_pc = psxRegs.pc;
				IopJumpCacheEntry& jce = s_iopJumpCache[iopJumpCacheIdx(block_pc)];
				uptr fn;
				if (jce.pc == block_pc && jce.off) [[likely]]
				{
					fn = iop_base + jce.off;
				}
				else
				{
					fn = *recPtrToBlock(block_pc);
					if (fn <= IOP_UNMAPPED) [[unlikely]]
					{
						if (fn == IOP_UNMAPPED)
						{
							Console.Error("ARM64 IOP rec: execute on unmapped page (PC=0x%08x)", block_pc);
							psxRegs.iopCycleEE = 0;
							break;
						}
						recRecompile(block_pc);
						fn = *recPtrToBlock(block_pc);
					}
					jce = {block_pc, static_cast<u32>(fn - iop_base)};
				}

				reinterpret_cast<void (*)(uptr)>(IopEnter)(fn);

				if (s_iop_idle_hit) [[unlikely]]
				{
					s_iop_idle_hit = false;
					if (psxRegs.pc == s_iop_idle_pc)
						recIopIdleSkip();
					break;
				}

				if (static_cast<s64>(psxRegs.cycle - psxRegs.iopNextEventCycle) >= 0) [[unlikely]]
				{
					iopEventTest();
					break;
				}

				if (psxRegs.iopCycleEE <= 0 || iopRecNeedsReset || (psxRegs.CP0.n.Status & 0x10000u) != 0)
					break;
			}
		}
	}
	else
	{
		while (psxRegs.iopCycleEE > 0)
		{
			if (iopRecNeedsReset)
				recResetRaw();

			if ((psxRegs.CP0.n.Status & 0x10000u) != 0) [[unlikely]]
			{
				const u64 pre = psxRegs.cycle;
				iopExecuteOneInst();
				iopAddEECycles(static_cast<u32>(psxRegs.cycle - pre));
				if (static_cast<s64>(psxRegs.cycle - psxRegs.iopNextEventCycle) >= 0)
					iopEventTest();
				continue;
			}

			if ((psxRegs.pc & 0x1fffffffU) == 0xa0 || (psxRegs.pc & 0x1fffffffU) == 0xb0 ||
				(psxRegs.pc & 0x1fffffffU) == 0xc0)
			{
				psxBiosCall();
			}

			const u64 startCycle = psxRegs.cycle;
			const u32 block_pc = psxRegs.pc;

			uptr fn = *recPtrToBlock(psxRegs.pc);
			if (fn == IOP_UNMAPPED) [[unlikely]]
			{
				Console.Error("ARM64 IOP rec: execute on unmapped page (PC=0x%08x)", psxRegs.pc);
				break;
			}
			if (fn == 0)
			{
				recRecompile(psxRegs.pc);
				fn = *recPtrToBlock(psxRegs.pc);
			}

			reinterpret_cast<void (*)(uptr)>(IopEnter)(fn);

			iopAddEECycles(static_cast<u32>(psxRegs.cycle - startCycle));

			if (s_iop_idle_hit) [[unlikely]]
			{
				s_iop_idle_hit = false;
				if (psxRegs.pc == block_pc)
					recIopIdleSkip();
			}

			if (static_cast<s64>(psxRegs.cycle - psxRegs.iopNextEventCycle) >= 0)
				iopEventTest();
		}
	}

	iopRecExecuting = false;

	return psxRegs.iopBreak + psxRegs.iopCycleEE;
}

// --------------------------------------------------------------------------------------
//  Invalidation
// --------------------------------------------------------------------------------------
// Targeted: reset only the recLUT slots covering [Addr, Addr + Size*4) back to 0 so the
// next dispatch recompiles them. `Size` is in instructions (4-byte words), matching the
// x86 recClearIOP contract. Orphaned host code is reclaimed at the next full reset.
static void recClearIOP(u32 Addr, u32 Size)
{
	u32 pc = Addr & ~3u;
	const u32 end = Addr + Size * 4;
	if (Size == 0 || end <= pc)
		return;
	// Fast-skip via 4 KB s_iopCodeLines byte table when clearing pure data RAM.
	const u32 paddr = pc & 0x1fffffffu;
	const u32 pend = paddr + (end - pc);
	if (pend <= Ps2MemSize::ExposedIopRam) [[likely]]
	{
		const u32 b_lo = paddr >> 9;
		const u32 b_hi = (pend - 1u) >> 9;
		u8 any_code = 0;
		u32 b = b_lo;
		if (b_hi - b_lo >= 15u)
		{
			uint8x16_t acc = vdupq_n_u8(0);
			for (; b + 15u <= b_hi; b += 16u)
				acc = vorrq_u8(acc, vld1q_u8(&s_iopCodeLines[b]));
			any_code = vmaxvq_u8(acc);
		}
		for (; b <= b_hi; ++b)
			any_code |= s_iopCodeLines[b];
		if (!any_code)
			return;
		// Invalidate any superblocks whose [bstart, bend) overlaps [paddr, pend).
		for (u32 line = b_lo; line <= b_hi; ++line)
		{
			if (!s_iopCodeLines[line])
				continue;
			auto& vec = s_iopLineBlocks[line];
			size_t out = 0;
			for (size_t i = 0; i < vec.size(); ++i)
			{
				const auto [bstart, bend] = vec[i];
				if (bstart < pend && bend > paddr)
					recIopInvalidateBlockStart(bstart);
				else
					vec[out++] = vec[i];
			}
			vec.resize(out);
			if (vec.empty())
				s_iopCodeLines[line] = 0;
		}
	}
	recClearJumpCacheRange(Addr, Size);
	// Fast-path when the entire range lies in one 64 KB page (common for DMA writes).
	if ((pc >> 16) == ((end - 1) >> 16)) [[likely]]
	{
		uptr* slot = recPtrToBlock(pc);
		if (*slot == IOP_UNMAPPED)
			return;
		const u32 count = (end - pc + 3u) >> 2;
		u32 i = 0;
		for (; i + 7u < count; i += 8u)
		{
			const uint64x2_t v0 = vld1q_u64(reinterpret_cast<const uint64_t*>(&slot[i]));
			const uint64x2_t v1 = vld1q_u64(reinterpret_cast<const uint64_t*>(&slot[i + 2u]));
			const uint64x2_t v2 = vld1q_u64(reinterpret_cast<const uint64_t*>(&slot[i + 4u]));
			const uint64x2_t v3 = vld1q_u64(reinterpret_cast<const uint64_t*>(&slot[i + 6u]));
			const uint64x2_t acc = vorrq_u64(vorrq_u64(v0, v1), vorrq_u64(v2, v3));
			if (vmaxvq_u32(vreinterpretq_u32_u64(acc)) == 0) [[likely]]
				continue;
			for (u32 k = 0; k < 8u; k++)
			{
				if (slot[i + k] != 0)
				{
					recIopUnlinkSlot(&slot[i + k]);
					slot[i + k] = 0;
				}
			}
		}
		for (; i < count; i++)
		{
			if (slot[i] != 0)
			{
				recIopUnlinkSlot(&slot[i]);
				slot[i] = 0;
			}
		}
		return;
	}
	for (; pc < end; pc += 4)
	{
		uptr* const slot = recPtrToBlock(pc);
		if (*slot != 0 && *slot != IOP_UNMAPPED)
		{
			recIopUnlinkSlot(slot);
			*slot = 0;
		}
	}
}

R3000Acpu psxRec = {
	recReserve,
	recResetIOP,
	recExecuteBlock,
	recClearIOP,
	recShutdown};
