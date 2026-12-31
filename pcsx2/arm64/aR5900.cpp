// SPDX-FileCopyrightText: 2026 isztld <https://isztld.com/>
// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

// ARM64 EE (R5900) recompiler — skeleton (Phase 1).
//
// ARM64 counterpart to pcsx2/x86/ix86-32/iR5900.cpp. At this stage every entry
// point is a stub: the recompiler is *defined* and links, providing the recCpu
// provider so VMManager can be wired to call Reserve/Reset/Shutdown on ARM64,
// but no guest code is actually compiled yet (recExecute fails loudly if reached).
// Real codegen lands incrementally in later phases (vtlb fastmem -> EE int ->
// branches -> coprocessors). The interpreter remains ground truth and the active
// provider until this is functional.

#include "arm64/aR5900.h"
#include "arm64/aR5900Analysis.h"

#include "Config.h"
#include "Memory.h"
#include "R5900.h"
#include "R5900OpcodeTables.h"
#include "VMManager.h"
#include "VU.h"
#include "VUmicro.h"
#include "vtlb.h"

#include "common/Assertions.h"
#include "common/Console.h"
#include "common/FastJmp.h"
#include "common/HostSys.h"
#include "common/Pcsx2Defs.h"

#include <algorithm>
#include <arm_neon.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>
#ifdef __linux__
#include <unistd.h>
#endif

static FILE* s_ee_perf_map = nullptr;
static bool s_ee_perf_map_init = false;
static u32 s_ee_perf_map_cnt = 0;
static void Armee2PerfMapEmit(const void* addr, size_t size, const char* name)
{
#ifdef __linux__
	if (!s_ee_perf_map_init)
	{
		s_ee_perf_map_init = true;
		const char* env = std::getenv("ARMEE2_PERF_MAP");
		if (env && env[0] == '1')
		{
			char path[64];
			std::snprintf(path, sizeof(path), "/tmp/perf-%d.map", static_cast<int>(getpid()));
			s_ee_perf_map = std::fopen(path, "w");
		}
	}
	if (s_ee_perf_map && size > 0)
	{
		std::fprintf(s_ee_perf_map, "%lx %zx %s\n",
			static_cast<unsigned long>(reinterpret_cast<uintptr_t>(addr)), size, name);
		if ((++s_ee_perf_map_cnt & 255u) == 0)
			std::fflush(s_ee_perf_map);
	}
#else
	(void)addr; (void)size; (void)name;
#endif
}

namespace a64 = vixl::aarch64;

// --------------------------------------------------------------------------------------
//  EE code-cache layout (Phase 1.3)
// --------------------------------------------------------------------------------------
// The EE recompiler region is pre-reserved by SysMemory (HostMemoryMap::EErec*, 64 MB).
// We do NOT allocate it ourselves; we just carve it:
//
//   [ GetEERec() ............................ recPtrEnd )   emitted block code
//   [ recPtrEnd ............................. GetEERecEnd() )   ArmConstantPool
//
// The constant pool holds far-jump trampolines and 64/128-bit literals that VIXL
// loads PC-relative (see ArmConstantPool in AsmHelpers). x86 has no such pool (it
// inlines immediates), so this tail carve-out is ARM64-specific. recPtr is the
// rolling emit cursor; block compilation (Phase 1.4) advances it and resets the
// whole cache when it runs past recPtrEnd.

// Space reserved at the tail of the EE rec region for the constant pool.
static constexpr u32 EE_CONSTPOOL_SIZE = static_cast<u32>(_1mb);

static u8* recPtr = nullptr;    // rolling emit cursor (start of next block)
static u8* recPtrEnd = nullptr; // end of the code region / start of the constant pool

static ArmConstantPool s_const_pool;

// Direct block-to-block chaining (Iter 19): each known-PC exit emits a single 4-byte
// ARM64 `B` instruction pointing at an out-of-line cold `recLUT` lookup stub. Once the
// target block is compiled, the `B` is patched directly to the target's `block_entry`
// (which includes the SMC manual-protection prologue, so Manual pages stay 100% safe).
// On `recClear`, every inbound link for an invalidated slot is patched back to its cold
// `recLUT` stub and removed from `s_blockLinks`.
struct RecBlockLink
{
	u8* site;
	u8* fallback;
};

struct RecPendingLink
{
	u32 pc;
	u8* site;
	u8* fallback;
};

static std::unordered_map<uptr*, std::vector<RecBlockLink>> s_blockLinks;
static std::vector<RecPendingLink> s_pendingLinks;

static bool recBlockLinkEnabled()
{
	static const bool enabled = []() {
		const char* env = std::getenv("ARMEE2_BLOCK_LINK");
		return !env || env[0] != '0';
	}();
	return enabled;
}

static bool recTryEncodeDirectBranch(u8* site, uptr target, u32* out_insn)
{
	const s64 diff = static_cast<s64>(static_cast<intptr_t>(target) - reinterpret_cast<intptr_t>(site));
	if ((diff & 3) != 0 || diff < -(1LL << 27) || diff >= (1LL << 27))
		return false;
	*out_insn = 0x14000000u | (static_cast<u32>(diff >> 2) & 0x03FFFFFFu);
	return true;
}

static void recPatchBranchSite(u8* site, uptr target)
{
	u32 insn = 0;
	if (!recTryEncodeDirectBranch(site, target, &insn))
		return;
	HostSys::BeginCodeWrite();
	std::memcpy(HostSys::GetWritableCode(site), &insn, sizeof(insn));
	HostSys::EndCodeWrite();
	HostSys::FlushInstructionCache(site, sizeof(insn));
}

// --------------------------------------------------------------------------------------
//  recLUT block-lookup table (Phase 4.4)
// --------------------------------------------------------------------------------------
// Two-level guest-PC -> host-block lookup, ported from the x86 rec (iR5900.cpp +
// BaseblockEx.h). The top-level page table recLUT[pc>>16] holds, per 64 KB guest
// page, a base pointer pre-biased so that
//
//     slot   = (uptr*)(recLUT[pc >> 16] + pc * 2)
//     fnptr  = *slot
//
// indexes one host code pointer per 4-byte guest word (sizeof(uptr)==8, so pc*2 ==
// (pc/4)*8). The emitted DispatcherReg performs exactly this arithmetic and branches
// to `fnptr`. Uncompiled words point at the JITCompile stub (compile-on-jump);
// unmapped pages point every word at UnmappedRecLUTPage. The per-word slots live in
// recLutReserve (one contiguous array covering RAM + the three BIOS ROM regions);
// recLUT_SetPage maps each guest page (including its address mirrors) onto that
// array, mirroring x86 so the same code can be reached through any of its mirror
// addresses via a single shared block. hwLUT is intentionally omitted: invalidation
// is whole-cache reset for bring-up (Phase 4.5), so no HWADDR folding is needed.
alignas(4096) static uptr recLUT[0x10000];

// One host-pointer slot per guest word of RAM + ROM + ROM1 + ROM2, plus a single
// shared 64 KB page worth of slots that every unmapped guest page aliases onto.
static std::vector<uptr> recLutReserve;
static std::vector<uptr> recLutUnmapped;
static size_t recLutEntries = 0;
static uptr* recRAM = nullptr;
static uptr* recROM = nullptr;  // BIOS (0x1fc0..0x2000 in 64 KB pages)
static uptr* recROM1 = nullptr; // DVD player
static uptr* recROM2 = nullptr; // Chinese ROM extension

// C++-side equivalent of the emitted lookup: address of the block slot for `pc`.
static __fi uptr* recPtrToBlock(u32 pc)
{
	return reinterpret_cast<uptr*>(recLUT[pc >> 16] + pc * (sizeof(uptr) / 4));
}

static __fi u32 recHWAddr(u32 pc)
{
	// Match the x86 recompiler's HWADDR() comparisons for RAM/BIOS mirrors. Fast
	// Boot EELOAD and ELF-entry checks are stored as physical addresses.
	const u32 ram_offset = pc & (Ps2MemSize::ExposedRam - 1);
	const u32 ram_base = pc - ram_offset;
	switch (ram_base)
	{
		case 0x00000000u:
		case 0x20000000u:
		case 0x30000000u:
		case 0x80000000u:
		case 0xa0000000u:
		case 0xb0000000u:
		case 0xc0000000u:
		case 0xd0000000u:
			return ram_offset;
		default:
			return pc;
	}
}

// Hard cap on instructions per block, so straight-line code can't run the emit
// cursor away before we get a chance to reset. (x86 uses page/branch boundaries;
// this is a simpler bring-up bound.)
static constexpr u32 MAX_BLOCK_INSTS = 256;

// Safety headroom kept free at the end of the code region. The cache-full check fires
// when recPtr crosses (recPtrEnd - this), guaranteeing the block currently being
// emitted always fits without VIXL ever trying to grow (realloc) the MAP_JIT buffer —
// which it cannot, and which aborts the process. A single block is at most
// MAX_BLOCK_INSTS guest ops plus a delay slot and the dispatch tail; even the largest
// host expansions stay well under 256 KB, so 1 MB is comfortably safe.
static constexpr u32 RECOMPILE_HEADROOM = static_cast<u32>(_1mb);

// Byte offsets (from RESTATEPTR = &cpuRegs) of the 64-bit cycle counters the emitted
// block tail reads/writes for the inline event test.
static constexpr u32 EE_CYCLE_OFFSET = static_cast<u32>(offsetof(cpuRegisters, cycle));
static constexpr u32 EE_NEXTEVENTCYCLE_OFFSET = static_cast<u32>(offsetof(cpuRegisters, nextEventCycle));
static constexpr u32 EE_HI_SCALAR_OFFSET = 32u * 16u;
static constexpr u32 EE_LO_SCALAR_OFFSET = 33u * 16u;

// Byte offset of cpuRegs.CP0.n.Status (the COP0 interrupt/mode status word the DI
// generator clears Status.EIE in — see recEmitCop0DI).
static constexpr u32 EE_COP0_STATUS_OFFSET =
	static_cast<u32>(offsetof(cpuRegisters, CP0) + offsetof(CP0regs, n.Status));

// Dynamically-generated dispatcher stubs (emitted into the head of the code cache by
// recGenDispatchers on every reset; addresses are stable across a reset because the
// stubs regenerate byte-identically at the same location — see recRecompile).
static const void* DispatcherReg = nullptr;        // lookup cpuRegs.pc in recLUT, jump
static const void* DispatcherRegDirect = nullptr;  // lookup RWARG1 (pc) in recLUT, jump
static const void* DispatcherRegDirectMono = nullptr; // lookup RWARG1 (pc), fill caller MonoIC in RXARG2, jump
static const void* DispatcherEvent = nullptr;      // run event test, then fall to DispatcherReg
static const void* JITCompile = nullptr;           // compile block at cpuRegs.pc, then dispatch
static const void* EnterRecompiledCode = nullptr;  // C entry: pin RESTATEPTR, then dispatch
static const void* UnmappedRecLUTPage = nullptr;   // jumped to on an unmapped guest PC
static const void* DispatchBlockDiscard = nullptr; // manual block failed its checksum -> clear + recompile
static const void* DispatchPageReset = nullptr;    // counted manual block -> retry write-protection

// Self-modifying-code (SMC) manual protection, mirroring x86 iR5900.cpp. Both arrays are
// indexed by host RAM page (the protection granularity, __pageshift — 16 KB on Apple
// Silicon, 4 KB on x86), so they stay consistent with the vtlb's m_PageProtectInfo. See
// recEmitManualProtection for how these drive the three-tier Write/Manual/uncounted scheme
// that stops the recompile storm on pages that mix code and data (the FMV/IPU case).
alignas(16) static u16 manual_page[Ps2MemSize::TotalRam >> __pageshift];
alignas(16) static u8 manual_counter[Ps2MemSize::TotalRam >> __pageshift];

// Execution / reset / exit plumbing, mirroring the x86 rec (iR5900.cpp).
static bool eeRecExecuting = false;
static bool eeRecNeedsReset = false;
static bool eeRecExitRequested = false;
static fastjmp_buf s_jmp_buf;
// Landing pad for Cpu->CancelInstruction() raised from an interpreter single-step
// (intExecuteOneInst) — a vtlb TLB miss (vtlb.cpp), an address error, or a met MIPS
// trap. Distinct from s_jmp_buf (which EXITS recExecute): this one re-dispatches so EE
// execution continues from the exception vector cpuException already set. Mirrors the
// interpreter's intJmpBuf / intCancelInstruction (Interpreter.cpp).
static fastjmp_buf s_cancel_jmp_buf;

static void recResetRaw();
static void recGenDispatchers();
static void recRecompile(u32 startpc);
static void recEventTest();
static void recClear(u32 addr, u32 size);
static void dyna_block_discard(u32 start, u32 sz);
static void dyna_page_reset(u32 start, u32 sz);

// Associate one 64 KB guest page `pagebase+pageidx` with the slot array `mapbase`,
// biased so recPtrToBlock(pc) lands at &mapbase[mappage<<14 + (pc&0xffff)/4]. Direct
// port of x86 recLUT_SetPage (BaseblockEx.h) minus the hwLUT side-table.
static void recLUT_SetPage(uptr* mapbase, uint pagebase, uint pageidx, uint mappage)
{
	const uint page = pagebase + pageidx;
	pxAssert(page < 0x10000);
	recLUT[page] = reinterpret_cast<uptr>(&mapbase[(static_cast<s32>(mappage) - static_cast<s32>(page)) << 14]);
}

// Allocate the per-word slot arrays and build the page table mapping every mapped
// guest page (and its mirrors) onto them. Mirrors x86 recReserveRAM.
static void recReserveLUT()
{
	recLutEntries = (Ps2MemSize::ExposedRam + Ps2MemSize::Rom + Ps2MemSize::Rom1 + Ps2MemSize::Rom2) / 4;
	recLutReserve.assign(recLutEntries, 0);
	recLutUnmapped.assign(_64kb / 4, 0);

	uptr* basepos = recLutReserve.data();
	recRAM = basepos;
	basepos += (Ps2MemSize::ExposedRam / 4);
	recROM = basepos;
	basepos += (Ps2MemSize::Rom / 4);
	recROM1 = basepos;
	basepos += (Ps2MemSize::Rom1 / 4);
	recROM2 = basepos;
	basepos += (Ps2MemSize::Rom2 / 4);

	uptr* const unmapped = recLutUnmapped.data();
	for (int i = 0; i < 0x10000; i++)
		recLUT_SetPage(unmapped, i, 0, 0);

	for (int i = 0x0000; i < static_cast<int>(Ps2MemSize::ExposedRam / 0x10000); i++)
	{
		recLUT_SetPage(recRAM, 0x0000, i, i);
		recLUT_SetPage(recRAM, 0x2000, i, i);
		recLUT_SetPage(recRAM, 0x3000, i, i);
		recLUT_SetPage(recRAM, 0x8000, i, i);
		recLUT_SetPage(recRAM, 0xa000, i, i);
		recLUT_SetPage(recRAM, 0xb000, i, i);
		recLUT_SetPage(recRAM, 0xc000, i, i);
		recLUT_SetPage(recRAM, 0xd000, i, i);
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

	for (int i = 0x1e40; i < 0x1e80; i++)
	{
		recLUT_SetPage(recROM2, 0x0000, i, i - 0x1e40);
		recLUT_SetPage(recROM2, 0x8000, i, i - 0x1e40);
		recLUT_SetPage(recROM2, 0xa000, i, i - 0x1e40);
	}
}

// Point every block slot at JITCompile (mapped words) / UnmappedRecLUTPage (unmapped
// pages) so the next jump to any guest PC compiles-on-demand or faults cleanly.
static void recClearLUT()
{
	for (uptr& slot : recLutReserve)
		slot = reinterpret_cast<uptr>(JITCompile);
	for (uptr& slot : recLutUnmapped)
		slot = reinterpret_cast<uptr>(UnmappedRecLUTPage);
}

static void recReserve()
{
	recPtr = SysMemory::GetEERec();
	recPtrEnd = SysMemory::GetEERecEnd() - EE_CONSTPOOL_SIZE;

	s_const_pool.Init(recPtrEnd, EE_CONSTPOOL_SIZE);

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

struct RecJumpCacheEntry
{
	u32 pc;
	u32 off; // byte offset from SysMemory::GetEERec() (EErecSize = 64 MB < 4 GB)
};
static_assert(sizeof(RecJumpCacheEntry) == 8);
static constexpr u32 kJumpCacheSize = 1024;
alignas(4096) static RecJumpCacheEntry s_eeJumpCache[kJumpCacheSize];

// Per-site monomorphic inline cache for JR/JALR (gives each dynamic return its own A73 BTB slot).
static constexpr u32 kMonoICSize = 4096;
alignas(4096) static RecJumpCacheEntry s_eeMonoIC[kMonoICSize];
static u32 s_eeMonoICCursor = 0;

static void recClearJumpCache()
{
	for (u32 i = 0; i < kJumpCacheSize; i++)
		s_eeJumpCache[i] = {0xFFFFFFFFu, 0};
	for (u32 i = 0; i < kMonoICSize; i++)
		s_eeMonoIC[i] = {0xFFFFFFFFu, 0};
}

static void recClearJumpCacheRange(u32 addr, u32 size)
{
	if (size >= (kJumpCacheSize << 2))
	{
		recClearJumpCache();
		return;
	}
	const u32 lo = addr & ~3u;
	const u32 len = (addr + size) - lo;
	const u32 hw_lo = recHWAddr(lo);
	if (len == 0)
		return;
	for (u32 pc = lo; pc < lo + len; pc += 4)
	{
		RecJumpCacheEntry& e = s_eeJumpCache[(pc >> 2) & (kJumpCacheSize - 1)];
		if (e.pc != 0xFFFFFFFFu && (recHWAddr(e.pc) - hw_lo) < len)
			e.pc = 0xFFFFFFFFu;
	}
	const u32 n = std::min(s_eeMonoICCursor, kMonoICSize);
#if defined(__aarch64__) && defined(__ARM_NEON)
	const uint32x4_t v_mask = vdupq_n_u32(0x1FFFFFFFu);
	const uint32x4_t v_lo = vdupq_n_u32(hw_lo);
	const uint32x4_t v_len = vdupq_n_u32(len);
	u32 i = 0;
	for (; i + 3u < n; i += 4u)
	{
		const uint32x4x2_t entries = vld2q_u32(reinterpret_cast<const uint32_t*>(&s_eeMonoIC[i]));
		const uint32x4_t cp = vandq_u32(entries.val[0], v_mask);
		const uint32x4_t hit = vcltq_u32(vsubq_u32(cp, v_lo), v_len);
		if (vmaxvq_u32(hit) == 0) [[likely]]
			continue;
		for (u32 k = 0; k < 4u; k++)
		{
			const u32 cpc = s_eeMonoIC[i + k].pc;
			if (cpc != 0xFFFFFFFFu && (recHWAddr(cpc) - hw_lo) < len)
				s_eeMonoIC[i + k].pc = 0xFFFFFFFFu;
		}
	}
	for (; i < n; i++)
	{
		const u32 cpc = s_eeMonoIC[i].pc;
		if (cpc != 0xFFFFFFFFu && (recHWAddr(cpc) - hw_lo) < len)
			s_eeMonoIC[i].pc = 0xFFFFFFFFu;
	}
#else
	for (u32 i = 0; i < n; i++)
	{
		const u32 cpc = s_eeMonoIC[i].pc;
		if (cpc != 0xFFFFFFFFu && (recHWAddr(cpc) - hw_lo) < len)
			s_eeMonoIC[i].pc = 0xFFFFFFFFu;
	}
#endif
}

static void recResetRaw()
{
	// Rewind the emit cursor, drop all cached trampolines/literals, regenerate the
	// dispatcher stubs at the head of the cache, then reset every block slot. Order
	// matters: recGenDispatchers fills the JITCompile / UnmappedRecLUTPage pointers
	// that recClearLUT writes into the slots.
	recPtr = SysMemory::GetEERec();
	s_const_pool.Reset();
	recGenDispatchers();
	recClearLUT();

	// Drop the fastmem backpatch registry: it is keyed by HOST code address, and the
	// rewound buffer reuses those addresses, so a stale LoadstoreBackpatchInfo would
	// mis-backpatch a fresh access (wrong guest_pc/registers/size). FASTMEM F3.
	vtlb_ClearLoadStoreInfo();

	// Drop all SMC manual-protection state — every block is being thrown away, so the
	// per-page counters/weights must start fresh (mirrors x86 lpReset in recResetRaw).
	std::memset(manual_page, 0, sizeof(manual_page));
	std::memset(manual_counter, 0, sizeof(manual_counter));
	s_blockLinks.clear();
	s_pendingLinks.clear();
	s_eeMonoICCursor = 0;
	recClearJumpCache();

	// FASTMEM F0 (one-shot): report the shared host-MMU fastmem infra state on this ARM64
	// boot. vtlb_Core_Alloc always reserves s_fastmem_area (it is NOT CHECK_FASTMEM-gated),
	// so fastmem_base is expected non-zero regardless; CHECK_FASTMEM gates whether pages are
	// mapped into it, whether the emit side uses x28-relative fastmem (recUseBackpatchFastmem),
	// and whether the fault handler backpatches. When CHECK_FASTMEM is off the EE rec falls
	// back to the Tier-A inline vmap path (recEmitVmapHostPointer via REVTLBPTR=x21).
	{
		static bool s_fastmem_f0_logged = false;
		if (!s_fastmem_f0_logged)
		{
			s_fastmem_f0_logged = true;
			Console.WriteLn(Color_StrongGreen,
				"[FASTMEM F0] CHECK_FASTMEM=%d EnableEE=%d EnableFastmem=%d fastmem_base=%p vmap=%p",
				CHECK_FASTMEM ? 1 : 0,
				EmuConfig.Cpu.Recompiler.EnableEE ? 1 : 0,
				EmuConfig.Cpu.Recompiler.EnableFastmem ? 1 : 0,
				reinterpret_cast<void*>(vtlb_private::vtlbdata.fastmem_base),
				reinterpret_cast<void*>(vtlb_private::vtlbdata.vmap));
		}
	}

	eeRecNeedsReset = false;
}

static void recResetEE()
{
	if (eeRecExecuting)
	{
		// Can't safely rewind the code cache out from under a running block; defer
		// the reset and bail out to the dispatcher loop at the next safe point.
		eeRecNeedsReset = true;
		eeRecExitRequested = true;
		cpuRegs.nextEventCycle = 0; // force an event test promptly
		return;
	}

	recResetRaw();
}

static void recStep()
{
	// Debugger single-step. Recompilers fall back to the interpreter for this.
}

// --------------------------------------------------------------------------------------
//  Single-instruction decode + dispatch (Phase 2.3)
// --------------------------------------------------------------------------------------
// MIPS primary opcodes we can translate so far. Everything else falls back to a
// NOP placeholder for now (interpreter remains the active provider — see below).
// The unaligned variants (LWL/LWR/LDL/LDR, SWL/SWR/SDL/SDR) need byte-merge
// codegen and are deferred; scalar + quad aligned access is covered here.
enum : u32
{
	OP_LQ = 0x1e,
	OP_SQ = 0x1f,
	OP_LB = 0x20,
	OP_LH = 0x21,
	OP_LW = 0x23,
	OP_LBU = 0x24,
	OP_LHU = 0x25,
	OP_LWU = 0x27,
	OP_SB = 0x28,
	OP_SH = 0x29,
	OP_SW = 0x2b,
	OP_LD = 0x37,
	OP_SD = 0x3f,
	OP_LWC1 = 0x31,
	OP_SWC1 = 0x39,
	OP_LQC2 = 0x36,
	OP_SQC2 = 0x3e,
};

// Defined below (block-compile helpers) — used by recTranslateOp's COP2 inline path.
static void recEmitInterpInline(u32 op);
static constexpr u32 EE_SA_OFFSET = static_cast<u32>(offsetof(cpuRegisters, sa));
static constexpr u32 EE_CP0_REG_OFFSET(u32 n) { return static_cast<u32>(offsetof(cpuRegisters, CP0.r)) + n * 4u; }

extern void WriteCP0Status(u32 value);
extern void WriteCP0Config(u32 value);

static void armEmitMFC0(u32 rt, u32 rd)
{
	if (rt == 0 || rd == 24) return;
	armAsm->Ldr(RSCRATCHADDR.W(), a64::MemOperand(RESTATEPTR, EE_CP0_REG_OFFSET(rd)));
	if (rd == 12)
		armAsm->And(RSCRATCHADDR.W(), RSCRATCHADDR.W(), 0xf0c79c1fu);
	armAsm->Sxtw(RSCRATCHADDR, RSCRATCHADDR.W());
	armAsm->Str(RSCRATCHADDR, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt)));
}

static void armEmitMTC0(u32 rd, u32 rt)
{
	if (rd == 24) return;
	if (rd == 12)
	{
		armAsm->Ldr(RWARG1, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt)));
		armEmitCall(reinterpret_cast<const void*>(WriteCP0Status));
		return;
	}
	if (rd == 16)
	{
		// Inline WriteCP0Config: protect read-only ICacheSize (IC) and DataCacheSize (DC) bits
		armAsm->Ldr(RSCRATCHADDR.W(), a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt)));
		armAsm->And(RSCRATCHADDR.W(), RSCRATCHADDR.W(), ~0xFC0u);
		armAsm->Orr(RSCRATCHADDR.W(), RSCRATCHADDR.W(), 0x440u);
		armAsm->Str(RSCRATCHADDR.W(), a64::MemOperand(RESTATEPTR, EE_CP0_REG_OFFSET(16)));
		return;
	}
	armAsm->Ldr(RSCRATCHADDR.W(), a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt)));
	armAsm->Str(RSCRATCHADDR.W(), a64::MemOperand(RESTATEPTR, EE_CP0_REG_OFFSET(rd)));
}

static void recEmitCop0ERET()
{
	// Branchless ErrorEPC vs EPC + ERL/EXL clear (frees A73 L1 BTB slot).
	const a64::Register status = RSCRATCHADDR.W();
	const a64::Register epc = RXVIXLSCRATCH.W();
	const a64::Register err_epc = a64::w9;
	const a64::Register st_erl = a64::w10;
	armAsm->Ldr(status, a64::MemOperand(RESTATEPTR, EE_COP0_STATUS_OFFSET));
	armAsm->Ldr(err_epc, a64::MemOperand(RESTATEPTR, EE_CP0_REG_OFFSET(30)));
	armAsm->Ldr(epc, a64::MemOperand(RESTATEPTR, EE_CP0_REG_OFFSET(14)));
	armAsm->Tst(status, 0x4u);
	armAsm->Csel(epc, err_epc, epc, a64::ne);
	armAsm->Bic(st_erl, status, 0x4u);
	armAsm->Bic(status, status, 0x2u);
	armAsm->Csel(status, st_erl, status, a64::ne);
	armAsm->Str(epc, a64::MemOperand(RESTATEPTR, EE_PC_OFFSET));
	armAsm->Str(status, a64::MemOperand(RESTATEPTR, EE_COP0_STATUS_OFFSET));
}

static void recEmitCop0EI()
{
	// Branchless EIE=1 when (EXL|ERL|EDI)!=0 || KSU==0 (replaces 3 branches on A73 L1 BTB).
	const a64::Register status = RSCRATCHADDR.W();
	armAsm->Ldr(status, a64::MemOperand(RESTATEPTR, EE_COP0_STATUS_OFFSET));
	armAsm->And(a64::w10, status, 0x18u);
	armAsm->Tst(status, 0x20006u); // EXL | ERL | EDI
	armAsm->Ccmp(a64::w10, 0, a64::ZFlag, a64::eq); // if (EXL|ERL|EDI)!=0 -> Z=1; else Z=(KSU==0)
	armAsm->Orr(a64::w10, status, 0x10000u);
	armAsm->Csel(status, a64::w10, status, a64::eq);
	armAsm->Str(status, a64::MemOperand(RESTATEPTR, EE_COP0_STATUS_OFFSET));
}

// Native ARM64 emission for the funnel-shift family (eliminates >1M interpreter calls/s in FMV/memcpy).
static void armEmitMFSA(u32 rd)
{
	if (rd == 0) return;
	armAsm->Ldr(RSCRATCHADDR.W(), a64::MemOperand(RESTATEPTR, EE_SA_OFFSET));
	armAsm->Str(RSCRATCHADDR, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rd)));
}

static void armEmitMTSA(u32 rs)
{
	armAsm->Ldr(RSCRATCHADDR.W(), a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rs)));
	armAsm->Str(RSCRATCHADDR.W(), a64::MemOperand(RESTATEPTR, EE_SA_OFFSET));
}

static void armEmitMTSAB(u32 rs, s32 imm)
{
	armAsm->Ldr(a64::w9, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rs)));
	armAsm->And(a64::w9, a64::w9, 0xFu);
	const u32 imm4 = static_cast<u32>(imm) & 0xFu;
	if (imm4 != 0)
		armAsm->Eor(a64::w9, a64::w9, imm4);
	armAsm->Str(a64::w9, a64::MemOperand(RESTATEPTR, EE_SA_OFFSET));
}

static void armEmitMTSAH(u32 rs, s32 imm)
{
	armAsm->Ldr(a64::w9, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rs)));
	armAsm->And(a64::w9, a64::w9, 0x7u);
	const u32 imm3 = static_cast<u32>(imm) & 0x7u;
	if (imm3 != 0)
		armAsm->Eor(a64::w9, a64::w9, imm3);
	armAsm->Lsl(a64::w9, a64::w9, 1);
	armAsm->Str(a64::w9, a64::MemOperand(RESTATEPTR, EE_SA_OFFSET));
}

alignas(16) static const u8 s_qfsrv_tbl[16][16] = {
	{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15},
	{ 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16},
	{ 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17},
	{ 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18},
	{ 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19},
	{ 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20},
	{ 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21},
	{ 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22},
	{ 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23},
	{ 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24},
	{10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25},
	{11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26},
	{12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27},
	{13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28},
	{14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29},
	{15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30},
};

static void armEmitQFSRV(u32 rd, u32 rs, u32 rt)
{
	if (rd == 0) return;
	armAsm->Ldr(a64::w9, a64::MemOperand(RESTATEPTR, EE_SA_OFFSET));
	armAsm->And(a64::w9, a64::w9, 0xFu);
	armMoveAddressToReg(RXVIXLSCRATCH, s_qfsrv_tbl);
	armAsm->Ldr(a64::q29, a64::MemOperand(RXVIXLSCRATCH, a64::x9, a64::LSL, 4));
	armAsm->Ldr(a64::q30, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt)));
	armAsm->Ldr(a64::q31, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rs)));
	armAsm->Tbl(a64::v28.V16B(), a64::v30.V16B(), a64::v31.V16B(), a64::v29.V16B());
	armAsm->Str(a64::q28, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rd)));
}

static bool recTranslateOp(u32 op, u32 pc);

// LDL/LDR (and SDL/SDR) pair fusion (yaps2 1d6f80984a/5f44e772d0). The game emits an
// unaligned 64-bit access as an LDL/LDR (or SDL/SDR) pair on the same Rt/Rs whose
// offsets differ by 7; together they are exactly one (unaligned) 64-bit access at the
// lower address, which ARM64 performs in a single fastmem op. The leading half emits
// that fused op and sets s_eeUnalignedFused; the trailing half consumes the flag and
// emits nothing. Defined after s_eeEndBlock (they need the block-end gate). Reset per
// block in recRecompile; s_eeCompilingDelaySlot disables fusion inside delay slots
// (the peeked partner would be off the executed path).
static bool s_eeUnalignedFused = false;
static bool s_eeCompilingDelaySlot = false;
static bool recTryFuseUnalignedLoad(u32 pc, bool is_ldl, u32 rt, u32 rs, s32 imm);
static bool recTryFuseUnalignedLoad32(u32 pc, bool is_lwl, u32 rt, u32 rs, s32 imm);
static bool recTryFuseUnalignedStore(u32 pc, bool is_sdl, u32 rt, u32 rs, s32 imm);
static bool recTryFuseUnalignedStore32(u32 pc, bool is_swl, u32 rt, u32 rs, s32 imm);

// Macro-mode native COP2 transfer ops (defined after the M2 sync helpers) — used by
// recTranslateOp's COP2 dispatch.
static void recCFC2();
static void recCTC2();
static void recQMFC2();
static void recQMTC2();
static void recLQC2(u32 pc);
static void recSQC2(u32 pc);

// Macro-mode native COP2 SPECIAL ALU emission (Phase 7.9 / M5). Defined in the aVU
// translation unit (aVU_Macro.inl) so they can reach the static microVU0 single-op
// emitters. recVUMacroIsMode0 classifies; recVUMacroEmitMode0 emits (true if a Mode-0
// op was emitted). The EE rec owns the sync prologue + cycle accounting (the case 0x12
// default below gates the FINISH + native emit on recVUMacroIsMode0, mVUFinishVU0).
bool recVUMacroIsMode0(u32 op);
bool recVUMacroEmitMode0(u32 op);
bool recVUMacroIsActive() { return false; }
void recVUMacroEndRun() {}
static void mVUFinishVU0();
static bool recCop2IsCallms(u32 op);
extern void vu0ExecMicro(u32 addr);
static void recHelperVCALLMS(u32 addr)
{
	_vu0FinishMicro();
	vu0ExecMicro(addr);
}
static void recHelperVCALLMSR()
{
	_vu0FinishMicro();
	vu0ExecMicro(VU0.VI[REG_CMSAR0].US[0]);
}

struct RecGprConstState
{
	bool known[32] = {};
	u64 value[32] = {};
	u32 sext32_mask = 1u; // bit r == 1 iff GPR[r] is guaranteed canonical 32-bit sign-extended ($zero always is)

	RecGprConstState()
	{
		known[0] = true;
		value[0] = 0;
	}
};

static void recConstKillAll(RecGprConstState& state)
{
	state = RecGprConstState();
}

static void recConstSetUnknown(RecGprConstState& state, u32 reg)
{
	if (reg == 0)
		return;

	state.known[reg] = false;
	state.value[reg] = 0;
	state.sext32_mask &= ~(1u << reg);
}

static void recConstSetKnown(RecGprConstState& state, u32 reg, u64 value)
{
	if (reg == 0)
		return;

	state.known[reg] = true;
	state.value[reg] = value;
	if (static_cast<s64>(static_cast<s32>(value)) == static_cast<s64>(value))
		state.sext32_mask |= (1u << reg);
	else
		state.sext32_mask &= ~(1u << reg);
}

static void recEmitStoreGprConst(u32 reg, u64 value)
{
	if (reg == 0)
		return;

	armAsm->Mov(RSCRATCHADDR, value);
	armAsm->Str(RSCRATCHADDR, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(reg)));
}

static void recConstEmitKnown(RecGprConstState& state, u32 reg, u64 value)
{
	recEmitStoreGprConst(reg, value);
	recConstSetKnown(state, reg, value);
}

static __fi u64 recSignExtend32(u32 value)
{
	return static_cast<u64>(static_cast<s64>(static_cast<s32>(value)));
}

static bool recTryTranslateConstOp(u32 op, RecGprConstState& state)
{
	const u32 opcode = op >> 26;
	const u32 rs = (op >> 21) & 0x1f;
	const u32 rt = (op >> 16) & 0x1f;
	const u32 rd = (op >> 11) & 0x1f;
	const u32 sa = (op >> 6) & 0x1f;
	const u32 funct = op & 0x3f;
	const s32 imm = static_cast<s16>(op);
	const u32 imm_u = static_cast<u16>(op);

	auto src_known = [&](u32 reg) -> bool {
		return state.known[reg];
	};
	auto src = [&](u32 reg) -> u64 {
		return state.value[reg];
	};

	switch (opcode)
	{
		case 0x08: // ADDI
		case 0x09: // ADDIU
			if (!src_known(rs))
				return false;
			recConstEmitKnown(state, rt, recSignExtend32(static_cast<u32>(src(rs)) + static_cast<u32>(imm)));
			return true;

		case 0x18: // DADDI
		case 0x19: // DADDIU
			if (!src_known(rs))
				return false;
			recConstEmitKnown(state, rt, src(rs) + static_cast<u64>(static_cast<s64>(imm)));
			return true;

		case 0x0A: // SLTI
			if (!src_known(rs))
				return false;
			recConstEmitKnown(state, rt, (static_cast<s64>(src(rs)) < static_cast<s64>(imm)) ? 1 : 0);
			return true;

		case 0x0B: // SLTIU
			if (!src_known(rs))
				return false;
			recConstEmitKnown(state, rt, (src(rs) < static_cast<u64>(static_cast<s64>(imm))) ? 1 : 0);
			return true;

		case 0x0C: // ANDI
			if (!src_known(rs))
				return false;
			recConstEmitKnown(state, rt, src(rs) & imm_u);
			return true;

		case 0x0D: // ORI
			if (!src_known(rs))
				return false;
			recConstEmitKnown(state, rt, src(rs) | imm_u);
			return true;

		case 0x0E: // XORI
			if (!src_known(rs))
				return false;
			recConstEmitKnown(state, rt, src(rs) ^ imm_u);
			return true;

		case 0x0F: // LUI
			recConstEmitKnown(state, rt, recSignExtend32(static_cast<u32>(imm_u) << 16));
			return true;

		case 0x00:
			switch (funct)
			{
				case 0x00: // SLL
					if (!src_known(rt)) return false;
					recConstEmitKnown(state, rd, recSignExtend32(static_cast<u32>(src(rt)) << sa));
					return true;
				case 0x02: // SRL
					if (!src_known(rt)) return false;
					recConstEmitKnown(state, rd, recSignExtend32(static_cast<u32>(src(rt)) >> sa));
					return true;
				case 0x03: // SRA
					if (!src_known(rt)) return false;
					recConstEmitKnown(state, rd, recSignExtend32(static_cast<u32>(static_cast<s32>(static_cast<u32>(src(rt))) >> sa)));
					return true;
				case 0x04: // SLLV
					if (!src_known(rt) || !src_known(rs)) return false;
					recConstEmitKnown(state, rd, recSignExtend32(static_cast<u32>(src(rt)) << (src(rs) & 0x1f)));
					return true;
				case 0x06: // SRLV
					if (!src_known(rt) || !src_known(rs)) return false;
					recConstEmitKnown(state, rd, recSignExtend32(static_cast<u32>(src(rt)) >> (src(rs) & 0x1f)));
					return true;
				case 0x07: // SRAV
					if (!src_known(rt) || !src_known(rs)) return false;
					recConstEmitKnown(state, rd, recSignExtend32(static_cast<u32>(static_cast<s32>(static_cast<u32>(src(rt))) >> (src(rs) & 0x1f))));
					return true;
				case 0x14: // DSLLV
					if (!src_known(rt) || !src_known(rs)) return false;
					recConstEmitKnown(state, rd, src(rt) << (src(rs) & 0x3f));
					return true;
				case 0x16: // DSRLV
					if (!src_known(rt) || !src_known(rs)) return false;
					recConstEmitKnown(state, rd, src(rt) >> (src(rs) & 0x3f));
					return true;
				case 0x17: // DSRAV
					if (!src_known(rt) || !src_known(rs)) return false;
					recConstEmitKnown(state, rd, static_cast<u64>(static_cast<s64>(src(rt)) >> (src(rs) & 0x3f)));
					return true;
				case 0x38: // DSLL
					if (!src_known(rt)) return false;
					recConstEmitKnown(state, rd, src(rt) << sa);
					return true;
				case 0x3A: // DSRL
					if (!src_known(rt)) return false;
					recConstEmitKnown(state, rd, src(rt) >> sa);
					return true;
				case 0x3B: // DSRA
					if (!src_known(rt)) return false;
					recConstEmitKnown(state, rd, static_cast<u64>(static_cast<s64>(src(rt)) >> sa));
					return true;
				case 0x3C: // DSLL32
					if (!src_known(rt)) return false;
					recConstEmitKnown(state, rd, src(rt) << (sa + 32));
					return true;
				case 0x3E: // DSRL32
					if (!src_known(rt)) return false;
					recConstEmitKnown(state, rd, src(rt) >> (sa + 32));
					return true;
				case 0x3F: // DSRA32
					if (!src_known(rt)) return false;
					recConstEmitKnown(state, rd, static_cast<u64>(static_cast<s64>(src(rt)) >> (sa + 32)));
					return true;

				case 0x20: // ADD
				case 0x21: // ADDU
					if (!src_known(rs) || !src_known(rt)) return false;
					recConstEmitKnown(state, rd, recSignExtend32(static_cast<u32>(src(rs)) + static_cast<u32>(src(rt))));
					return true;
				case 0x22: // SUB
				case 0x23: // SUBU
					if (!src_known(rs) || !src_known(rt)) return false;
					recConstEmitKnown(state, rd, recSignExtend32(static_cast<u32>(src(rs)) - static_cast<u32>(src(rt))));
					return true;
				case 0x24: // AND
					if (!src_known(rs) || !src_known(rt)) return false;
					recConstEmitKnown(state, rd, src(rs) & src(rt));
					return true;
				case 0x25: // OR
					if (!src_known(rs) || !src_known(rt)) return false;
					recConstEmitKnown(state, rd, src(rs) | src(rt));
					return true;
				case 0x26: // XOR
					if (!src_known(rs) || !src_known(rt)) return false;
					recConstEmitKnown(state, rd, src(rs) ^ src(rt));
					return true;
				case 0x27: // NOR
					if (!src_known(rs) || !src_known(rt)) return false;
					recConstEmitKnown(state, rd, ~(src(rs) | src(rt)));
					return true;
				case 0x2A: // SLT
					if (!src_known(rs) || !src_known(rt)) return false;
					recConstEmitKnown(state, rd, (static_cast<s64>(src(rs)) < static_cast<s64>(src(rt))) ? 1 : 0);
					return true;
				case 0x2B: // SLTU
					if (!src_known(rs) || !src_known(rt)) return false;
					recConstEmitKnown(state, rd, (src(rs) < src(rt)) ? 1 : 0);
					return true;
				case 0x2C: // DADD
				case 0x2D: // DADDU
					if (!src_known(rs) || !src_known(rt)) return false;
					recConstEmitKnown(state, rd, src(rs) + src(rt));
					return true;
				case 0x2E: // DSUB
				case 0x2F: // DSUBU
					if (!src_known(rs) || !src_known(rt)) return false;
					recConstEmitKnown(state, rd, src(rs) - src(rt));
					return true;
				case 0x0A: // MOVZ
					if (!src_known(rt)) return false;
					if (src(rt) != 0)
						return true;
					if (!src_known(rs)) return false;
					recConstEmitKnown(state, rd, src(rs));
					return true;
				case 0x0B: // MOVN
					if (!src_known(rt)) return false;
					if (src(rt) == 0)
						return true;
					if (!src_known(rs)) return false;
					recConstEmitKnown(state, rd, src(rs));
					return true;
				default:
					return false;
			}

		default:
			return false;
	}
}

static void recConstApplyNativeEffects(u32 op, RecGprConstState& state)
{
	const u32 opcode = op >> 26;
	const u32 rs = (op >> 21) & 0x1f;
	const u32 rt = (op >> 16) & 0x1f;
	const u32 rd = (op >> 11) & 0x1f;
	const u32 funct = op & 0x3f;

	switch (opcode)
	{
		case 0x00:
			switch (funct)
			{
				case 0x11: // MTHI
				case 0x13: // MTLO
				case 0x18: // MULT
				case 0x19: // MULTU
				case 0x1A: // DIV
				case 0x1B: // DIVU
					if (funct == 0x18 || funct == 0x19)
						recConstSetUnknown(state, rd);
					return;
				default:
					recConstSetUnknown(state, rd);
					return;
			}

		case 0x08: case 0x09: case 0x0A: case 0x0B:
		case 0x0C: case 0x0D: case 0x0E: case 0x0F:
		case 0x18: case 0x19:
			recConstSetUnknown(state, rt);
			return;

		case OP_LQ: case OP_LB: case OP_LH: case OP_LW:
		case OP_LBU: case OP_LHU: case OP_LWU: case OP_LD:
		case 0x22: case 0x26: case 0x1A: case 0x1B: // LWL/LWR/LDL/LDR merge into rt
			recConstSetUnknown(state, rt);
			return;

		case 0x11: // COP1: MFC1/CFC1 write rt, other native FPU ops do not touch GPRs.
			if (rs == 0x00 || rs == 0x02)
				recConstSetUnknown(state, rt);
			return;

		case 0x10: // COP0 inline interpreter may touch CPU state.
			recConstKillAll(state);
			return;
		case 0x12: // COP2: CALLMS/CALLMSR only touch VU0/VU1/cycle, not EE GPRs.
			if (!recCop2IsCallms(op))
				recConstKillAll(state);
			return;

		case OP_LQC2:
		case OP_SQC2:
			return;

		case 0x1C:
			recConstSetUnknown(state, rd);
			return;

		default:
			return;
	}
}

static bool recTranslateOpWithConst(u32 op, RecGprConstState& state)
{
	if (recTryTranslateConstOp(op, state))
		return true;

	if (!recTranslateOp(op, /*pc*/ 0)) // dead path (recTranslateOpWithConst has no callers)
	{
		recConstKillAll(state);
		return false;
	}

	recConstApplyNativeEffects(op, state);
	return true;
}

static bool recConstApplyCachedEffects(u32 op, RecGprConstState& state)
{
	const u32 opcode = op >> 26;
	const u32 rs = (op >> 21) & 0x1f;
	const u32 rt = (op >> 16) & 0x1f;
	const u32 rd = (op >> 11) & 0x1f;
	const u32 sa = (op >> 6) & 0x1f;
	const u32 funct = op & 0x3f;
	const s32 imm = static_cast<s16>(op);
	const u32 imm_u = static_cast<u16>(op);

	auto known = [&](u32 reg) -> bool {
		return state.known[reg];
	};
	auto value = [&](u32 reg) -> u64 {
		return state.value[reg];
	};
	auto set_known_or_unknown = [&](u32 reg, bool is_known, u64 val = 0) {
		if (is_known)
			recConstSetKnown(state, reg, val);
		else
			recConstSetUnknown(state, reg);
	};

	switch (opcode)
	{
		case 0x08: // ADDI
		case 0x09: // ADDIU
			set_known_or_unknown(rt, known(rs), recSignExtend32(static_cast<u32>(value(rs)) + static_cast<u32>(imm)));
			return true;

		case 0x18: // DADDI
		case 0x19: // DADDIU
			set_known_or_unknown(rt, known(rs), value(rs) + static_cast<u64>(static_cast<s64>(imm)));
			return true;

		case 0x0A: // SLTI
			set_known_or_unknown(rt, known(rs), (static_cast<s64>(value(rs)) < static_cast<s64>(imm)) ? 1 : 0);
			return true;

		case 0x0B: // SLTIU
			set_known_or_unknown(rt, known(rs), (value(rs) < static_cast<u64>(static_cast<s64>(imm))) ? 1 : 0);
			return true;

		case 0x0C: // ANDI
			set_known_or_unknown(rt, known(rs), value(rs) & imm_u);
			return true;

		case 0x0D: // ORI
			set_known_or_unknown(rt, known(rs), value(rs) | imm_u);
			return true;

		case 0x0E: // XORI
			set_known_or_unknown(rt, known(rs), value(rs) ^ imm_u);
			return true;

		case 0x0F: // LUI
			recConstSetKnown(state, rt, recSignExtend32(static_cast<u32>(imm_u) << 16));
			return true;

		case 0x00:
			switch (funct)
			{
				case 0x00: // SLL
					set_known_or_unknown(rd, known(rt), recSignExtend32(static_cast<u32>(value(rt)) << sa));
					return true;
				case 0x02: // SRL
					set_known_or_unknown(rd, known(rt), recSignExtend32(static_cast<u32>(value(rt)) >> sa));
					return true;
				case 0x03: // SRA
					set_known_or_unknown(rd, known(rt), recSignExtend32(static_cast<u32>(static_cast<s32>(static_cast<u32>(value(rt))) >> sa)));
					return true;
				case 0x04: // SLLV
					set_known_or_unknown(rd, known(rt) && known(rs), recSignExtend32(static_cast<u32>(value(rt)) << (value(rs) & 0x1f)));
					return true;
				case 0x06: // SRLV
					set_known_or_unknown(rd, known(rt) && known(rs), recSignExtend32(static_cast<u32>(value(rt)) >> (value(rs) & 0x1f)));
					return true;
				case 0x07: // SRAV
					set_known_or_unknown(rd, known(rt) && known(rs), recSignExtend32(static_cast<u32>(static_cast<s32>(static_cast<u32>(value(rt))) >> (value(rs) & 0x1f))));
					return true;
				case 0x14: // DSLLV
					set_known_or_unknown(rd, known(rt) && known(rs), value(rt) << (value(rs) & 0x3f));
					return true;
				case 0x16: // DSRLV
					set_known_or_unknown(rd, known(rt) && known(rs), value(rt) >> (value(rs) & 0x3f));
					return true;
				case 0x17: // DSRAV
					set_known_or_unknown(rd, known(rt) && known(rs), static_cast<u64>(static_cast<s64>(value(rt)) >> (value(rs) & 0x3f)));
					return true;
				case 0x38: // DSLL
					set_known_or_unknown(rd, known(rt), value(rt) << sa);
					return true;
				case 0x3A: // DSRL
					set_known_or_unknown(rd, known(rt), value(rt) >> sa);
					return true;
				case 0x3B: // DSRA
					set_known_or_unknown(rd, known(rt), static_cast<u64>(static_cast<s64>(value(rt)) >> sa));
					return true;
				case 0x3C: // DSLL32
					set_known_or_unknown(rd, known(rt), value(rt) << (sa + 32));
					return true;
				case 0x3E: // DSRL32
					set_known_or_unknown(rd, known(rt), value(rt) >> (sa + 32));
					return true;
				case 0x3F: // DSRA32
					set_known_or_unknown(rd, known(rt), static_cast<u64>(static_cast<s64>(value(rt)) >> (sa + 32)));
					return true;
				case 0x20: // ADD
				case 0x21: // ADDU
					set_known_or_unknown(rd, known(rs) && known(rt), recSignExtend32(static_cast<u32>(value(rs)) + static_cast<u32>(value(rt))));
					return true;
				case 0x22: // SUB
				case 0x23: // SUBU
					set_known_or_unknown(rd, known(rs) && known(rt), recSignExtend32(static_cast<u32>(value(rs)) - static_cast<u32>(value(rt))));
					return true;
				case 0x2C: // DADD
				case 0x2D: // DADDU
					set_known_or_unknown(rd, known(rs) && known(rt), value(rs) + value(rt));
					return true;
				case 0x2E: // DSUB
				case 0x2F: // DSUBU
					set_known_or_unknown(rd, known(rs) && known(rt), value(rs) - value(rt));
					return true;
				case 0x24: // AND
					set_known_or_unknown(rd, known(rs) && known(rt), value(rs) & value(rt));
					return true;
				case 0x25: // OR
					set_known_or_unknown(rd, known(rs) && known(rt), value(rs) | value(rt));
					return true;
				case 0x26: // XOR
					set_known_or_unknown(rd, known(rs) && known(rt), value(rs) ^ value(rt));
					return true;
				case 0x27: // NOR
					set_known_or_unknown(rd, known(rs) && known(rt), ~(value(rs) | value(rt)));
					return true;
				case 0x2A: // SLT
					set_known_or_unknown(rd, known(rs) && known(rt), (static_cast<s64>(value(rs)) < static_cast<s64>(value(rt))) ? 1 : 0);
					return true;
				case 0x2B: // SLTU
					set_known_or_unknown(rd, known(rs) && known(rt), (value(rs) < value(rt)) ? 1 : 0);
					return true;
				case 0x0A: // MOVZ
					if (rd == 0 || rs == rd)
						return true;
					if (!known(rt))
						recConstSetUnknown(state, rd);
					else if (value(rt) == 0)
						set_known_or_unknown(rd, known(rs), value(rs));
					return true;
				case 0x0B: // MOVN
					if (rd == 0 || rs == rd)
						return true;
					if (!known(rt))
						recConstSetUnknown(state, rd);
					else if (value(rt) != 0)
						set_known_or_unknown(rd, known(rs), value(rs));
					return true;
				case 0x10: // MFHI
				case 0x12: // MFLO
					recConstSetUnknown(state, rd);
					return true;
				default:
					return false;
			}

		default:
			return false;
	}
}

struct RecGprCacheEntry
{
	bool valid = false;
	bool dirty = false;
	u32 guest = 0;
	u32 age = 0;
};

struct RecGprCacheState
{
	RecGprCacheEntry entries[8];
	u32 age = 1;
};

// AAPCS64 callee-saved registers dedicated to the guest-GPR cache. x19 holds &cpuRegs
// and x28 is pinned as RFASTMEMBASE. x21 (REVTLBPTR) is reclaimed into the cache
// (7 -> 8 slots); the rare non-fastmem vmap fallback reloads vmap into RXVIXLSCRATCH
// (x16) on demand. NOTE: x23-x26 double as microVU flag regs mVU_F0-F3 (safe because
// the cache is killed before any COP2/VU0-macro emit), and aVU_IR.h excludes x20/x21/x22
// in macro mode.
static constexpr int REC_GPR_CACHE_REGS[8] = {20, 21, 22, 23, 24, 25, 26, 27};
static_assert(std::size(RecGprCacheState{}.entries) == std::size(REC_GPR_CACHE_REGS),
	"guest-GPR cache entry count must match the register list");

static const a64::Register& recCacheReg(size_t index)
{
	return armXRegister(REC_GPR_CACHE_REGS[index]);
}

static const a64::Register& recCacheWReg(size_t index)
{
	return armWRegister(REC_GPR_CACHE_REGS[index]);
}

static void recCacheEmitFlushEntry(const RecGprCacheEntry& entry, size_t index)
{
	if (!entry.valid || !entry.dirty)
		return;

	armAsm->Str(recCacheReg(index), a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(entry.guest)));
}

static int recCacheFind(const RecGprCacheState& cache, u32 guest)
{
	for (size_t i = 0; i < std::size(cache.entries); i++)
	{
		if (cache.entries[i].valid && cache.entries[i].guest == guest)
			return static_cast<int>(i);
	}

	return -1;
}

static void recCacheFlushEntry(RecGprCacheState& cache, size_t index)
{
	RecGprCacheEntry& entry = cache.entries[index];
	if (!entry.valid || !entry.dirty)
		return;

	recCacheEmitFlushEntry(entry, index);
	entry.dirty = false;
}

// Drop a guest register from the cache without writing it back. Only correct when
// the instruction fully redefines the guest register in memory (e.g. LQ).
static void recCacheDiscardGuest(RecGprCacheState& cache, u32 guest)
{
	if (guest == 0)
		return;

	const int found = recCacheFind(cache, guest);
	if (found >= 0)
		cache.entries[static_cast<size_t>(found)] = RecGprCacheEntry();
}

// Write a single guest register back to cpuRegs if it is cached dirty. The entry
// stays valid (clean), so later ops can keep using the cached copy.
static void recCacheFlushGuest(RecGprCacheState& cache, u32 guest)
{
	if (guest == 0)
		return;

	const int found = recCacheFind(cache, guest);
	if (found >= 0)
		recCacheFlushEntry(cache, static_cast<size_t>(found));
}

static void recCacheFlushAll(RecGprCacheState& cache)
{
	for (size_t i = 0; i < std::size(cache.entries); i++)
		recCacheFlushEntry(cache, i);
}

static void recCacheEmitFlushAll(const RecGprCacheState& cache)
{
	for (size_t i = 0; i < std::size(cache.entries); i++)
		recCacheEmitFlushEntry(cache.entries[i], i);
}

static void recCacheKillAll(RecGprCacheState& cache)
{
	cache = RecGprCacheState();
}

static size_t recCacheAllocate(RecGprCacheState& cache, u32 guest, u32 pin_a = 0xff, u32 pin_b = 0xff)
{
	int found = recCacheFind(cache, guest);
	if (found >= 0)
	{
		cache.entries[found].age = cache.age++;
		return static_cast<size_t>(found);
	}

	size_t victim = std::size(cache.entries);
	u32 oldest = UINT32_MAX;
	for (size_t i = 0; i < std::size(cache.entries); i++)
	{
		const RecGprCacheEntry& entry = cache.entries[i];
		if (!entry.valid)
		{
			victim = i;
			break;
		}
		if (entry.guest == pin_a || entry.guest == pin_b)
			continue;
		if (entry.age < oldest)
		{
			oldest = entry.age;
			victim = i;
		}
	}

	if (victim == std::size(cache.entries))
	{
		// All cache registers are pinned by this instruction. This should be rare, but
		// flushing keeps the fallback path simple and correct.
		recCacheFlushAll(cache);
		recCacheKillAll(cache);
		victim = 0;
	}
	else
	{
		recCacheFlushEntry(cache, victim);
	}

	RecGprCacheEntry& entry = cache.entries[victim];
	entry.valid = true;
	entry.dirty = false;
	entry.guest = guest;
	entry.age = cache.age++;
	return victim;
}

static const a64::Register& recCacheLoad(RecGprCacheState& cache, u32 guest)
{
	if (guest == 0)
		return a64::xzr;

	int found = recCacheFind(cache, guest);
	const bool already_cached = (found >= 0);
	const size_t index = already_cached ? static_cast<size_t>(found) : recCacheAllocate(cache, guest);
	RecGprCacheEntry& entry = cache.entries[index];
	entry.age = cache.age++;
	if (!already_cached)
		armAsm->Ldr(recCacheReg(index), a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(guest)));

	return recCacheReg(index);
}

static const a64::Register& recCacheDest(RecGprCacheState& cache, u32 guest, u32 pin_a = 0xff, u32 pin_b = 0xff)
{
	if (guest == 0)
		return a64::xzr;

	const size_t index = recCacheAllocate(cache, guest, pin_a, pin_b);
	cache.entries[index].dirty = true;
	return recCacheReg(index);
}

static void recEmitCachedEffectiveAddr(RecGprCacheState& cache, const RecGprConstState& const_state,
	u32 rs, s32 imm, const a64::Register& addr)
{
	if (rs == 0)
	{
		armAsm->Mov(addr.W(), imm);
		return;
	}

	// Const-propagated address: GPR[rs] is a tracked compile-time constant (LUI/ORI
	// pairs, hardware register bases, ...), so the whole effective address collapses
	// to one immediate move instead of a cache load + add.
	if (const_state.known[rs])
	{
		const u32 ea = static_cast<u32>(const_state.value[rs]) + static_cast<u32>(imm);
		armAsm->Mov(addr.W(), ea);
		return;
	}

	const a64::Register& src = recCacheLoad(cache, rs);
	if (imm != 0)
		armAsm->Add(addr.W(), src.W(), imm);
	else if (!addr.W().Is(src.W()))
		armAsm->Mov(addr.W(), src.W());
}

static void recEmitVmapHostPointer(const a64::Register& host, const a64::Register& addr, a64::Label* slow_path)
{
	static_assert(sizeof(vtlb_private::VTLBVirtual) == sizeof(uptr), "VTLBVirtual is expected to be a raw pointer-sized entry");

	armAsm->Lsr(a64::w11, addr.W(), vtlb_private::VTLB_PAGE_BITS);
	// x21 is in the GPR cache; load vmap on demand into x16 for the non-fastmem fallback.
	armLoadPtr(RXVIXLSCRATCH, &vtlb_private::vtlbdata.vmap);
	armAsm->Ldr(host, a64::MemOperand(RXVIXLSCRATCH, a64::x11, a64::LSL, 3));
	armAsm->Add(host, host, addr.X());
	armAsm->Tbnz(host, sizeof(uptr) * 8 - 1, slow_path);
}

static void recEmitCachedDirectLoad(u32 bits, bool sign, const a64::Register& dst, const a64::Register& host)
{
	switch (bits)
	{
		case 8:
			sign ? armAsm->Ldrsb(dst.X(), a64::MemOperand(host)) : armAsm->Ldrb(dst.W(), a64::MemOperand(host));
			break;
		case 16:
			sign ? armAsm->Ldrsh(dst.X(), a64::MemOperand(host)) : armAsm->Ldrh(dst.W(), a64::MemOperand(host));
			break;
		case 32:
			sign ? armAsm->Ldrsw(dst.X(), a64::MemOperand(host)) : armAsm->Ldr(dst.W(), a64::MemOperand(host));
			break;
		case 64:
			armAsm->Ldr(dst.X(), a64::MemOperand(host));
			break;
		jNO_DEFAULT
	}
}

static void recEmitCachedDirectStore(u32 bits, const a64::Register& src, const a64::Register& host)
{
	switch (bits)
	{
		case 8:
			armAsm->Strb(src.W(), a64::MemOperand(host));
			break;
		case 16:
			armAsm->Strh(src.W(), a64::MemOperand(host));
			break;
		case 32:
			armAsm->Str(src.W(), a64::MemOperand(host));
			break;
		case 64:
			armAsm->Str(src.X(), a64::MemOperand(host));
			break;
		jNO_DEFAULT
	}
}

// Host-MMU fastmem backpatch toggle (FASTMEM F3). When on, EE integer load/store emit a
// single Ldr/Str through RFASTMEMBASE (x28); a fault backpatches to the slow path via
// vtlb_DynBackpatchLoadStore (RecStubs.cpp). Flip off = inline-vmap fallback.
static bool s_eeFastmemBackpatch = true;

static bool recUseBackpatchFastmem(u32 pc)
{
	// Skip PCs that already faulted once (settled MMIO): re-emit the vmap path so we don't
	// re-backpatch the same instruction on every recompile.
	return s_eeFastmemBackpatch && CHECK_FASTMEM && !vtlb_IsFaultingPC(pc);
}

// Record a single fastmem Ldr/Str for SIGSEGV backpatch. code_start must point at exactly
// one 4-byte access instruction (the whole premise of host-MMU backpatch).
static void recRecordFastmem(const u8* code_start, u32 pc, u8 addr_reg, u8 data_reg,
	u32 bits, bool is_signed, bool is_load)
{
	const u32 code_size = static_cast<u32>(armGetCurrentCodePointer() - code_start);
	pxAssert(code_size == 4);
	vtlb_AddLoadStoreInfo(reinterpret_cast<uptr>(code_start), code_size, pc,
		/*gpr_bitmask*/ 0, /*fpr_bitmask*/ 0, addr_reg, data_reg,
		static_cast<u8>(bits), is_signed, is_load, /*is_fpr*/ false);
}

// Exposed for aR5900FPU.cpp (LWC1/SWC1 live in a separate translation unit): emit a single-
// instruction backpatch fastmem 32-bit access when eligible. The 32-bit vaddr must already
// be in RXARG1 (x0, zero-extended). `data` is the value register (load: destination; store:
// source). Returns true if fastmem was emitted, so the caller then skips the vmap path.
bool armTryEmitFastmemScalar32(u32 pc, bool is_load, const a64::Register& data)
{
	if (!recUseBackpatchFastmem(pc))
		return false;
	const u8* code_start = armGetCurrentCodePointer();
	if (is_load)
		armAsm->Ldr(data.W(), a64::MemOperand(RFASTMEMBASE, RXARG1));
	else
		armAsm->Str(data.W(), a64::MemOperand(RFASTMEMBASE, RXARG1));
	recRecordFastmem(code_start, pc, RXARG1.GetCode(), data.GetCode(), 32, /*sign*/ false, is_load);
	return true;
}

bool armTryEmitFastmemScalar64(u32 pc, bool is_load, const a64::Register& data)
{
	if (!recUseBackpatchFastmem(pc))
		return false;
	const u8* code_start = armGetCurrentCodePointer();
	if (is_load)
		armAsm->Ldr(data.X(), a64::MemOperand(RFASTMEMBASE, RXARG1));
	else
		armAsm->Str(data.X(), a64::MemOperand(RFASTMEMBASE, RXARG1));
	recRecordFastmem(code_start, pc, RXARG1.GetCode(), data.GetCode(), 64, /*sign*/ false, is_load);
	return true;
}

bool armTryEmitFastmemFpr32(u32 pc, bool is_load, const a64::VRegister& sreg, const a64::Register& addr_w)
{
	if (!recUseBackpatchFastmem(pc))
		return false;
	const u8* code_start = armGetCurrentCodePointer();
	const a64::MemOperand mem = addr_w.Is(RWARG1)
		? a64::MemOperand(RFASTMEMBASE, RXARG1)
		: a64::MemOperand(RFASTMEMBASE, addr_w, a64::UXTW);
	if (is_load)
		armAsm->Ldr(sreg.S(), mem);
	else
		armAsm->Str(sreg.S(), mem);
	const u32 code_size = static_cast<u32>(armGetCurrentCodePointer() - code_start);
	pxAssert(code_size == 4);
	vtlb_AddLoadStoreInfo(reinterpret_cast<uptr>(code_start), code_size, pc,
		/*gpr_bitmask*/ 0, /*fpr_bitmask*/ 0, addr_w.GetCode(), sreg.GetCode(),
		/*size*/ 32, /*sign*/ false, is_load, /*is_fpr*/ true);
	return true;
}

static bool recTryTranslateCachedLoad(u32 bits, bool sign, u32 rt, u32 rs, s32 imm,
	RecGprCacheState& cache, const RecGprConstState& const_state, u32 pc)
{
	static const a64::Register RADDR = a64::x9;
	static const a64::Register RHOST = a64::x10;
	static const a64::Register RTEMP = a64::x11;

	if (recUseBackpatchFastmem(pc) && imm == 0 && !const_state.known[rs] && rs != 0)
	{
		const a64::Register& rs_reg = recCacheLoad(cache, rs);
		const a64::Register& dst = (rt == 0) ? RTEMP : recCacheDest(cache, rt, rs);
		const u8* code_start = armGetCurrentCodePointer();
		const a64::MemOperand mem(RFASTMEMBASE, rs_reg.W(), a64::UXTW);
		switch (bits)
		{
			case 8:  sign ? armAsm->Ldrsb(dst.X(), mem) : armAsm->Ldrb(dst.W(), mem); break;
			case 16: sign ? armAsm->Ldrsh(dst.X(), mem) : armAsm->Ldrh(dst.W(), mem); break;
			case 32: sign ? armAsm->Ldrsw(dst.X(), mem) : armAsm->Ldr(dst.W(), mem); break;
			case 64: armAsm->Ldr(dst.X(), mem); break;
		}
		recRecordFastmem(code_start, pc, rs_reg.GetCode(), dst.GetCode(), bits, sign, /*is_load*/ true);
		return true;
	}

	recEmitCachedEffectiveAddr(cache, const_state, rs, imm, RADDR);
	const RecGprCacheState pre_load_cache = cache;

	const a64::Register& dst = (rt == 0) ? RTEMP : recCacheDest(cache, rt, rs);

	if (recUseBackpatchFastmem(pc))
	{
		// Single register-offset load through the pinned fastmem base. A handler/MMIO/unmapped
		// page faults -> HandlePageFault -> vtlb_BackpatchLoadStore -> the thunk. No slow branch,
		// no cache flush: the fast path is the common one. dst/RADDR high bits are already clean
		// (RADDR = zero-extended 32-bit vaddr), so [x28 + vaddr] lands inside the 4 GB window.
		const u8* code_start = armGetCurrentCodePointer();
		switch (bits)
		{
			case 8:  sign ? armAsm->Ldrsb(dst.X(), a64::MemOperand(RFASTMEMBASE, RADDR))
			              : armAsm->Ldrb(dst.W(), a64::MemOperand(RFASTMEMBASE, RADDR)); break;
			case 16: sign ? armAsm->Ldrsh(dst.X(), a64::MemOperand(RFASTMEMBASE, RADDR))
			              : armAsm->Ldrh(dst.W(), a64::MemOperand(RFASTMEMBASE, RADDR)); break;
			case 32: sign ? armAsm->Ldrsw(dst.X(), a64::MemOperand(RFASTMEMBASE, RADDR))
			              : armAsm->Ldr(dst.W(), a64::MemOperand(RFASTMEMBASE, RADDR)); break;
			case 64: armAsm->Ldr(dst.X(), a64::MemOperand(RFASTMEMBASE, RADDR)); break;
		}
		recRecordFastmem(code_start, pc, RADDR.GetCode(), dst.GetCode(), bits, sign, /*is_load*/ true);
		return true;
	}

	a64::Label slow_path;
	a64::Label done;
	recEmitVmapHostPointer(RHOST, RADDR, &slow_path);
	recEmitCachedDirectLoad(bits, sign, dst, RHOST);
	armAsm->B(&done);

	armAsm->Bind(&slow_path);
	recCacheEmitFlushAll(pre_load_cache);
	armEmitVtlbRead(bits, sign, RXRET, RADDR);
	if (rt != 0 && !dst.Is(RXRET))
		armAsm->Mov(dst, RXRET);

	armAsm->Bind(&done);
	return true;
}

static bool recTryTranslateCachedStore(u32 bits, u32 rt, u32 rs, s32 imm,
	RecGprCacheState& cache, const RecGprConstState& const_state, u32 pc)
{
	static const a64::Register RADDR = a64::x9;
	static const a64::Register RHOST = a64::x10;

	if (recUseBackpatchFastmem(pc) && imm == 0 && !const_state.known[rs] && rs != 0)
	{
		const a64::Register& rs_reg = recCacheLoad(cache, rs);
		const a64::Register& src = recCacheLoad(cache, rt);
		const u8* code_start = armGetCurrentCodePointer();
		const a64::MemOperand mem(RFASTMEMBASE, rs_reg.W(), a64::UXTW);
		switch (bits)
		{
			case 8:  armAsm->Strb(src.W(), mem); break;
			case 16: armAsm->Strh(src.W(), mem); break;
			case 32: armAsm->Str(src.W(), mem); break;
			case 64: armAsm->Str(src.X(), mem); break;
		}
		recRecordFastmem(code_start, pc, rs_reg.GetCode(), src.GetCode(), bits, /*is_signed*/ false, /*is_load*/ false);
		return true;
	}

	recEmitCachedEffectiveAddr(cache, const_state, rs, imm, RADDR);
	const a64::Register& src = recCacheLoad(cache, rt);
	const RecGprCacheState pre_store_cache = cache;

	if (recUseBackpatchFastmem(pc))
	{
		// Single register-offset store through the pinned fastmem base. A store into a
		// write-protected code page faults through HandlePageFault's ProtMode_Write branch
		// (mmap_ClearCpuBlock + retry), NOT the backpatch path — SMC stays correct.
		const u8* code_start = armGetCurrentCodePointer();
		switch (bits)
		{
			case 8:  armAsm->Strb(src.W(), a64::MemOperand(RFASTMEMBASE, RADDR)); break;
			case 16: armAsm->Strh(src.W(), a64::MemOperand(RFASTMEMBASE, RADDR)); break;
			case 32: armAsm->Str(src.W(), a64::MemOperand(RFASTMEMBASE, RADDR)); break;
			case 64: armAsm->Str(src.X(), a64::MemOperand(RFASTMEMBASE, RADDR)); break;
		}
		recRecordFastmem(code_start, pc, RADDR.GetCode(), src.GetCode(), bits, /*is_signed*/ false, /*is_load*/ false);
		return true;
	}

	a64::Label slow_path;
	a64::Label done;
	recEmitVmapHostPointer(RHOST, RADDR, &slow_path);
	recEmitCachedDirectStore(bits, src, RHOST);
	armAsm->B(&done);

	armAsm->Bind(&slow_path);
	recCacheEmitFlushAll(pre_store_cache);
	armEmitVtlbWrite(bits, RADDR, src);

	armAsm->Bind(&done);
	return true;
}

// 1-entry consecutive quad-load -> quad-store RQSCRATCH bypass (0=none, 1=LQ GPR, 2=LQC2 VF).
// Avoids store-to-load forwarding stalls on LQ+SQ and LQC2+SQC2 copy pairs; cleared on every op/block/branch.
static u8 s_last_quad_kind = 0;
static u8 s_last_quad_reg = 0;

static bool recTryTranslateCachedLoadQuad(u32 rt, u32 rs, s32 imm,
	RecGprCacheState& cache, const RecGprConstState& const_state, u32 pc)
{
	static const a64::Register RADDR = a64::x9;
	static const a64::Register RHOST = a64::x10;

	// Effective address, forced 16-byte aligned (the EE silently aligns 128-bit
	// accesses; matches the x86 recLQ `xAND(arg1regd, ~0x0F)` and armEmitLoadQuad).
	if (const_state.known[rs])
	{
		armAsm->Mov(RADDR.W(), (static_cast<u32>(const_state.value[rs]) + static_cast<u32>(imm)) & ~0x0Fu);
	}
	else
	{
		recEmitCachedEffectiveAddr(cache, const_state, rs, imm, RADDR);
		armAsm->And(RADDR.W(), RADDR.W(), ~0x0F);
	}

	// Snapshot taken before the rt discard below on purpose: if the slow-path read
	// hits a TLB miss the handler longjmps out of the block, so at the call site
	// every guest register — including rt's old dirty low half — must already be
	// flushed to cpuRegs.
	const RecGprCacheState pre_load_cache = cache;

	// LQ overwrites the full 128-bit destination, but the scalar GPR cache only
	// tracks the low 64 bits. Discard any cached low half so a stale dirty entry
	// can't be flushed over the freshly loaded quad later. Done after the address
	// computation so rt==rs still uses the pre-load value above.
	recCacheDiscardGuest(cache, rt);

	if (recUseBackpatchFastmem(pc))
	{
		// Single 128-bit register-offset load through the fastmem base; a fault backpatches to
		// the thunk (size 128 -> vtlb_memRead128). Perform the read even when rt==0 (MMIO side
		// effects). RADDR is the 16-byte-aligned zero-extended vaddr -> stays in the 4 GB window.
		const u8* code_start = armGetCurrentCodePointer();
		armAsm->Ldr(RQSCRATCH, a64::MemOperand(RFASTMEMBASE, RADDR));
		vtlb_AddLoadStoreInfo(reinterpret_cast<uptr>(code_start),
			static_cast<u32>(armGetCurrentCodePointer() - code_start), pc,
			/*gpr*/ 0, /*fpr*/ 0, RADDR.GetCode(), RQSCRATCH.GetCode(),
			/*size*/ 128, /*sign*/ false, /*is_load*/ true, /*is_fpr*/ false);
		if (rt != 0)
		{
			armAsm->Str(RQSCRATCH, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt)));
			s_last_quad_kind = 1;
			s_last_quad_reg = static_cast<u8>(rt);
		}
		return true;
	}

	a64::Label slow_path;
	a64::Label done;
	recEmitVmapHostPointer(RHOST, RADDR, &slow_path);
	armAsm->Ldr(RQSCRATCH, a64::MemOperand(RHOST));
	if (rt != 0)
		armAsm->Str(RQSCRATCH, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt)));
	armAsm->B(&done);

	armAsm->Bind(&slow_path);
	recCacheEmitFlushAll(pre_load_cache);
	// Perform the read even when rt==0 (the access can have I/O side effects).
	armEmitVtlbReadQuad(RQSCRATCH, RADDR);
	if (rt != 0)
		armAsm->Str(RQSCRATCH, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt)));

	armAsm->Bind(&done);
	return true;
}

static bool recTryTranslateCachedStoreQuad(u32 rt, u32 rs, s32 imm,
	RecGprCacheState& cache, const RecGprConstState& const_state, u32 pc, bool reuse_rqscratch)
{
	static const a64::Register RADDR = a64::x9;
	static const a64::Register RHOST = a64::x10;

	if (const_state.known[rs])
	{
		armAsm->Mov(RADDR.W(), (static_cast<u32>(const_state.value[rs]) + static_cast<u32>(imm)) & ~0x0Fu);
	}
	else
	{
		recEmitCachedEffectiveAddr(cache, const_state, rs, imm, RADDR);
		armAsm->And(RADDR.W(), RADDR.W(), ~0x0F);
	}

	// SQ reads the whole 128-bit GPR from cpuRegs. If prior cached scalar ops
	// dirtied the low half of rt, write it back first so the vector load sees a
	// coherent register (rt==0 emits zero directly; consecutive LQ->SQ reuses RQSCRATCH).
	if (rt == 0)
	{
		armAsm->Movi(RQSCRATCH.V16B(), 0);
	}
	else if (!reuse_rqscratch)
	{
		recCacheFlushGuest(cache, rt);
		armAsm->Ldr(RQSCRATCH, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt)));
	}
	const RecGprCacheState pre_store_cache = cache;

	if (recUseBackpatchFastmem(pc))
	{
		// Single 128-bit store through the fastmem base. A store into a write-protected code
		// page faults through HandlePageFault's ProtMode_Write branch (clear + retry), NOT the
		// backpatch decoder — SMC stays correct (same as the scalar/vmap quad store).
		const u8* code_start = armGetCurrentCodePointer();
		armAsm->Str(RQSCRATCH, a64::MemOperand(RFASTMEMBASE, RADDR));
		vtlb_AddLoadStoreInfo(reinterpret_cast<uptr>(code_start),
			static_cast<u32>(armGetCurrentCodePointer() - code_start), pc,
			/*gpr*/ 0, /*fpr*/ 0, RADDR.GetCode(), RQSCRATCH.GetCode(),
			/*size*/ 128, /*sign*/ false, /*is_load*/ false, /*is_fpr*/ false);
		return true;
	}

	a64::Label slow_path;
	a64::Label done;
	recEmitVmapHostPointer(RHOST, RADDR, &slow_path);
	armAsm->Str(RQSCRATCH, a64::MemOperand(RHOST));
	armAsm->B(&done);

	armAsm->Bind(&slow_path);
	recCacheEmitFlushAll(pre_store_cache);
	armEmitVtlbWriteQuad(RADDR, RQSCRATCH);

	armAsm->Bind(&done);
	return true;
}

// Constant folding into the register cache: when every source operand of an ALU op
// is const-known, compute the result at compile time and emit a single immediate Mov
// into the destination's cache register (dirty — flushed on demand like any cached
// write). The folding formulas below are kept textually identical to the tracking
// formulas in recConstApplyCachedEffects so the emitted value and the const state can
// never diverge. Runs before recTryTranslateCachedOp in recTranslateOpOptimized;
// returns false to fall through when any needed source is unknown.
static bool recTryTranslateCachedConstOp(u32 op, RecGprConstState& const_state, RecGprCacheState& cache)
{
	const u32 opcode = op >> 26;
	const u32 rs = (op >> 21) & 0x1f;
	const u32 rt = (op >> 16) & 0x1f;
	const u32 rd = (op >> 11) & 0x1f;
	const u32 sa = (op >> 6) & 0x1f;
	const u32 funct = op & 0x3f;
	const s32 imm = static_cast<s16>(op);
	const u32 imm_u = static_cast<u16>(op);

	auto known = [&](u32 reg) -> bool {
		return const_state.known[reg];
	};
	auto value = [&](u32 reg) -> u64 {
		return const_state.value[reg];
	};
	auto emit_known = [&](u32 reg, u64 val) -> bool {
		if (reg != 0)
		{
			const a64::Register& dst = recCacheDest(cache, reg);
			armAsm->Mov(dst, val);
		}
		recConstSetKnown(const_state, reg, val);
		return true;
	};

	switch (opcode)
	{
		case 0x08: // ADDI
		case 0x09: // ADDIU
			if (!known(rs))
				return false;
			return emit_known(rt, recSignExtend32(static_cast<u32>(value(rs)) + static_cast<u32>(imm)));

		case 0x18: // DADDI
		case 0x19: // DADDIU
			if (!known(rs))
				return false;
			return emit_known(rt, value(rs) + static_cast<u64>(static_cast<s64>(imm)));

		case 0x0A: // SLTI
			if (!known(rs))
				return false;
			return emit_known(rt, (static_cast<s64>(value(rs)) < static_cast<s64>(imm)) ? 1 : 0);

		case 0x0B: // SLTIU
			if (!known(rs))
				return false;
			return emit_known(rt, (value(rs) < static_cast<u64>(static_cast<s64>(imm))) ? 1 : 0);

		case 0x0C: // ANDI
			if (!known(rs))
				return false;
			return emit_known(rt, value(rs) & imm_u);

		case 0x0D: // ORI
			if (!known(rs))
				return false;
			return emit_known(rt, value(rs) | imm_u);

		case 0x0E: // XORI
			if (!known(rs))
				return false;
			return emit_known(rt, value(rs) ^ imm_u);

		case 0x0F: // LUI
			return emit_known(rt, recSignExtend32(static_cast<u32>(imm_u) << 16));

		case 0x00:
			break;

		default:
			return false;
	}

	switch (funct)
	{
		case 0x00: // SLL
			if (!known(rt)) return false;
			return emit_known(rd, recSignExtend32(static_cast<u32>(value(rt)) << sa));
		case 0x02: // SRL
			if (!known(rt)) return false;
			return emit_known(rd, recSignExtend32(static_cast<u32>(value(rt)) >> sa));
		case 0x03: // SRA
			if (!known(rt)) return false;
			return emit_known(rd, recSignExtend32(static_cast<u32>(static_cast<s32>(static_cast<u32>(value(rt))) >> sa)));
		case 0x04: // SLLV
			if (!known(rt) || !known(rs)) return false;
			return emit_known(rd, recSignExtend32(static_cast<u32>(value(rt)) << (value(rs) & 0x1f)));
		case 0x06: // SRLV
			if (!known(rt) || !known(rs)) return false;
			return emit_known(rd, recSignExtend32(static_cast<u32>(value(rt)) >> (value(rs) & 0x1f)));
		case 0x07: // SRAV
			if (!known(rt) || !known(rs)) return false;
			return emit_known(rd, recSignExtend32(static_cast<u32>(static_cast<s32>(static_cast<u32>(value(rt))) >> (value(rs) & 0x1f))));
		case 0x14: // DSLLV
			if (!known(rt) || !known(rs)) return false;
			return emit_known(rd, value(rt) << (value(rs) & 0x3f));
		case 0x16: // DSRLV
			if (!known(rt) || !known(rs)) return false;
			return emit_known(rd, value(rt) >> (value(rs) & 0x3f));
		case 0x17: // DSRAV
			if (!known(rt) || !known(rs)) return false;
			return emit_known(rd, static_cast<u64>(static_cast<s64>(value(rt)) >> (value(rs) & 0x3f)));
		case 0x38: // DSLL
			if (!known(rt)) return false;
			return emit_known(rd, value(rt) << sa);
		case 0x3A: // DSRL
			if (!known(rt)) return false;
			return emit_known(rd, value(rt) >> sa);
		case 0x3B: // DSRA
			if (!known(rt)) return false;
			return emit_known(rd, static_cast<u64>(static_cast<s64>(value(rt)) >> sa));
		case 0x3C: // DSLL32
			if (!known(rt)) return false;
			return emit_known(rd, value(rt) << (sa + 32));
		case 0x3E: // DSRL32
			if (!known(rt)) return false;
			return emit_known(rd, value(rt) >> (sa + 32));
		case 0x3F: // DSRA32
			if (!known(rt)) return false;
			return emit_known(rd, static_cast<u64>(static_cast<s64>(value(rt)) >> (sa + 32)));

		case 0x20: // ADD
		case 0x21: // ADDU
			if (!known(rs) || !known(rt)) return false;
			return emit_known(rd, recSignExtend32(static_cast<u32>(value(rs)) + static_cast<u32>(value(rt))));
		case 0x22: // SUB
		case 0x23: // SUBU
			if (!known(rs) || !known(rt)) return false;
			return emit_known(rd, recSignExtend32(static_cast<u32>(value(rs)) - static_cast<u32>(value(rt))));
		case 0x2C: // DADD
		case 0x2D: // DADDU
			if (!known(rs) || !known(rt)) return false;
			return emit_known(rd, value(rs) + value(rt));
		case 0x2E: // DSUB
		case 0x2F: // DSUBU
			if (!known(rs) || !known(rt)) return false;
			return emit_known(rd, value(rs) - value(rt));
		case 0x24: // AND
			if (!known(rs) || !known(rt)) return false;
			return emit_known(rd, value(rs) & value(rt));
		case 0x25: // OR
			if (!known(rs) || !known(rt)) return false;
			return emit_known(rd, value(rs) | value(rt));
		case 0x26: // XOR
			if (!known(rs) || !known(rt)) return false;
			return emit_known(rd, value(rs) ^ value(rt));
		case 0x27: // NOR
			if (!known(rs) || !known(rt)) return false;
			return emit_known(rd, ~(value(rs) | value(rt)));
		case 0x2A: // SLT
			if (!known(rs) || !known(rt)) return false;
			return emit_known(rd, (static_cast<s64>(value(rs)) < static_cast<s64>(value(rt))) ? 1 : 0);
		case 0x2B: // SLTU
			if (!known(rs) || !known(rt)) return false;
			return emit_known(rd, (value(rs) < value(rt)) ? 1 : 0);

		case 0x0A: // MOVZ
			if (!known(rt))
				return false;
			if (value(rt) != 0) // condition false at compile time -> architectural no-op
				return true;
			if (!known(rs))
				return false;
			return emit_known(rd, value(rs));
		case 0x0B: // MOVN
			if (!known(rt))
				return false;
			if (value(rt) == 0) // condition false at compile time -> architectural no-op
				return true;
			if (!known(rs))
				return false;
			return emit_known(rd, value(rs));

		default:
			return false;
	}
}

static bool recTryTranslateCachedOp(u32 op, RecGprCacheState& cache, const RecGprConstState& const_state, u32 pc, u8 prev_quad_kind, u8 prev_quad_reg)
{
	const u32 opcode = op >> 26;
	const u32 rs = (op >> 21) & 0x1f;
	const u32 rt = (op >> 16) & 0x1f;
	const u32 rd = (op >> 11) & 0x1f;
	const u32 sa = (op >> 6) & 0x1f;
	const u32 funct = op & 0x3f;
	const s32 imm = static_cast<s16>(op);
	const u32 imm_u = static_cast<u16>(op);

	auto move_x = [](const a64::Register& dst, const a64::Register& src) {
		if (!dst.Is(src))
			armAsm->Mov(dst, src);
	};

	switch (opcode)
	{
		case 0x08: // ADDI
		case 0x09: // ADDIU
		{
			if (rt == 0)
				return true;
			if (rs == 0)
			{
				const a64::Register& dst = recCacheDest(cache, rt);
				armAsm->Mov(dst, static_cast<s64>(imm));
				return true;
			}
			const a64::Register& src = recCacheLoad(cache, rs);
			const a64::Register& dst = recCacheDest(cache, rt, rs);
			if (imm != 0)
			{
				armAsm->Add(dst.W(), src.W(), imm);
				armAsm->Sxtw(dst, dst.W());
			}
			else if (const_state.sext32_mask & (1u << rs))
			{
				move_x(dst, src);
			}
			else
			{
				armAsm->Sxtw(dst, src.W());
			}
			return true;
		}

		case 0x18: // DADDI
		case 0x19: // DADDIU
		{
			if (rt == 0)
				return true;
			if (rs == 0)
			{
				const a64::Register& dst = recCacheDest(cache, rt);
				armAsm->Mov(dst, static_cast<s64>(imm));
				return true;
			}
			const a64::Register& src = recCacheLoad(cache, rs);
			const a64::Register& dst = recCacheDest(cache, rt, rs);
			if (imm != 0)
				armAsm->Add(dst, src, imm);
			else
				move_x(dst, src);
			return true;
		}

		case 0x0A: // SLTI
		case 0x0B: // SLTIU
		{
			if (rt == 0)
				return true;
			if (rs == 0)
			{
				const a64::Register& dst = recCacheDest(cache, rt);
				const bool res = (opcode == 0x0A) ? (0 < imm) : (0u < static_cast<u64>(static_cast<s64>(imm)));
				armAsm->Mov(dst, res ? 1 : 0);
				return true;
			}
			const a64::Register& src = recCacheLoad(cache, rs);
			const a64::Register& dst = recCacheDest(cache, rt, rs);
			armAsm->Cmp(src, imm);
			armAsm->Cset(dst, opcode == 0x0A ? a64::lt : a64::lo);
			return true;
		}

		case 0x0C: // ANDI
		case 0x0D: // ORI
		case 0x0E: // XORI
		{
			if (rt == 0)
				return true;
			if (opcode == 0x0C && (imm_u == 0 || rs == 0))
			{
				const a64::Register& dst = recCacheDest(cache, rt);
				armAsm->Mov(dst, 0);
				return true;
			}
			if (rs == 0)
			{
				const a64::Register& dst = recCacheDest(cache, rt);
				armAsm->Mov(dst, imm_u);
				return true;
			}
			const a64::Register& src = recCacheLoad(cache, rs);
			const a64::Register& dst = recCacheDest(cache, rt, rs);
			if (opcode == 0x0C)
				armAsm->And(dst, src, imm_u);
			else if (opcode == 0x0D)
			{
				if (imm_u == 0)
					move_x(dst, src);
				else
					armAsm->Orr(dst, src, imm_u);
			}
			else
			{
				if (imm_u == 0)
					move_x(dst, src);
				else
					armAsm->Eor(dst, src, imm_u);
			}
			return true;
		}

		case 0x0F: // LUI
		{
			if (rt == 0)
				return true;
			const s32 val = static_cast<s32>(static_cast<u32>(imm_u) << 16);
			const a64::Register& dst = recCacheDest(cache, rt);
			armAsm->Mov(dst.X(), static_cast<s64>(val));
			return true;
		}

		case OP_LB:  return recTryTranslateCachedLoad(8,  true,  rt, rs, imm, cache, const_state, pc);
		case OP_LBU: return recTryTranslateCachedLoad(8,  false, rt, rs, imm, cache, const_state, pc);
		case OP_LH:  return recTryTranslateCachedLoad(16, true,  rt, rs, imm, cache, const_state, pc);
		case OP_LHU: return recTryTranslateCachedLoad(16, false, rt, rs, imm, cache, const_state, pc);
		case OP_LW:  return recTryTranslateCachedLoad(32, true,  rt, rs, imm, cache, const_state, pc);
		case OP_LWU: return recTryTranslateCachedLoad(32, false, rt, rs, imm, cache, const_state, pc);
		case OP_LD:  return recTryTranslateCachedLoad(64, false, rt, rs, imm, cache, const_state, pc);
		case OP_LQ:  return recTryTranslateCachedLoadQuad(rt, rs, imm, cache, const_state, pc);

		case OP_SB: return recTryTranslateCachedStore(8,  rt, rs, imm, cache, const_state, pc);
		case OP_SH: return recTryTranslateCachedStore(16, rt, rs, imm, cache, const_state, pc);
		case OP_SW: return recTryTranslateCachedStore(32, rt, rs, imm, cache, const_state, pc);
		case OP_SD: return recTryTranslateCachedStore(64, rt, rs, imm, cache, const_state, pc);
		case OP_SQ: return recTryTranslateCachedStoreQuad(rt, rs, imm, cache, const_state, pc, prev_quad_kind == 1 && prev_quad_reg == rt && rt != 0 && recUseBackpatchFastmem(pc));

		case OP_LWC1:
			if (!recUseBackpatchFastmem(pc))
				return false;
			if (imm == 0 && !const_state.known[rs] && rs != 0)
			{
				const a64::Register& rs_reg = recCacheLoad(cache, rs);
				armEmitLWC1Fastmem(rt, pc, rs_reg.W());
				return true;
			}
			recEmitCachedEffectiveAddr(cache, const_state, rs, imm, RWARG1);
			armEmitLWC1Fastmem(rt, pc);
			return true;
		case OP_SWC1:
			if (!recUseBackpatchFastmem(pc))
				return false;
			if (imm == 0 && !const_state.known[rs] && rs != 0)
			{
				const a64::Register& rs_reg = recCacheLoad(cache, rs);
				armEmitSWC1Fastmem(rt, pc, rs_reg.W());
				return true;
			}
			recEmitCachedEffectiveAddr(cache, const_state, rs, imm, RWARG1);
			armEmitSWC1Fastmem(rt, pc);
			return true;
		case OP_LQC2:
		case OP_SQC2:
			if (!recUseBackpatchFastmem(pc) ||
				(g_pCurInstInfo->info & (EEINST_COP2_SYNC_VU0 | EEINST_COP2_FINISH_VU0)))
				return false;
			if (opcode == OP_SQC2 && !(prev_quad_kind == 2 && prev_quad_reg == rt && rt != 0))
			{
				armMoveAddressToReg(RSCRATCHADDR, &VU0.VF[rt]);
				armAsm->Ldr(RQSCRATCH, a64::MemOperand(RSCRATCHADDR));
			}
			if (const_state.known[rs])
				armAsm->Mov(RWARG1, static_cast<u32>(const_state.value[rs] + imm) & ~0x0Fu);
			else
			{
				recEmitCachedEffectiveAddr(cache, const_state, rs, imm, RWARG1);
				armAsm->And(RWARG1, RWARG1, ~0x0F);
			}
			{
				const u8* code_start = armGetCurrentCodePointer();
				if (opcode == OP_LQC2)
					armAsm->Ldr(RQSCRATCH, a64::MemOperand(RFASTMEMBASE, RXARG1));
				else
					armAsm->Str(RQSCRATCH, a64::MemOperand(RFASTMEMBASE, RXARG1));
				vtlb_AddLoadStoreInfo(reinterpret_cast<uptr>(code_start),
					static_cast<u32>(armGetCurrentCodePointer() - code_start), pc,
					/*gpr*/ 0, /*fpr*/ 0, RXARG1.GetCode(), RQSCRATCH.GetCode(),
					/*size*/ 128, /*sign*/ false, /*is_load*/ opcode == OP_LQC2, /*is_fpr*/ false);
			}
			if (opcode == OP_LQC2 && rt != 0)
			{
				armMoveAddressToReg(RSCRATCHADDR, &VU0.VF[rt]);
				armAsm->Str(RQSCRATCH, a64::MemOperand(RSCRATCHADDR));
				s_last_quad_kind = 2;
				s_last_quad_reg = static_cast<u8>(rt);
			}
			return true;

		case 0x00:
			break;

		default:
			return false;
	}

	switch (funct)
	{
		case 0x0A: // MOVZ
		case 0x0B: // MOVN
		{
			if (rd == 0 || rs == rd)
				return true;

			const a64::Register& cond = recCacheLoad(cache, rt);
			armAsm->Cmp(cond, 0);
			const a64::Register& old_dst = recCacheLoad(cache, rd);
			const a64::Register& src = recCacheLoad(cache, rs);
			const a64::Register& dst = recCacheDest(cache, rd, rs, rt);
			armAsm->Csel(dst, src, old_dst, funct == 0x0A ? a64::eq : a64::ne);
			return true;
		}

		case 0x10: // MFHI
		case 0x12: // MFLO
		{
			if (rd == 0)
				return true;

			const a64::Register& dst = recCacheDest(cache, rd);
			armAsm->Ldr(dst, a64::MemOperand(RESTATEPTR, funct == 0x10 ? EE_HI_SCALAR_OFFSET : EE_LO_SCALAR_OFFSET));
			return true;
		}

		case 0x11: // MTHI
		case 0x13: // MTLO
		{
			if (rs == 0)
			{
				armAsm->Str(a64::xzr, a64::MemOperand(RESTATEPTR, funct == 0x11 ? EE_HI_SCALAR_OFFSET : EE_LO_SCALAR_OFFSET));
				return true;
			}
			const a64::Register& src = recCacheLoad(cache, rs);
			armAsm->Str(src, a64::MemOperand(RESTATEPTR, funct == 0x11 ? EE_HI_SCALAR_OFFSET : EE_LO_SCALAR_OFFSET));
			return true;
		}

		case 0x00: // SLL
		case 0x02: // SRL
		case 0x03: // SRA
		{
			if (rd == 0)
				return true;
			const a64::Register& src = recCacheLoad(cache, rt);
			const a64::Register& dst = recCacheDest(cache, rd, rt);
			if (sa == 0)
			{
				if (const_state.sext32_mask & (1u << rt))
					move_x(dst, src);
				else
					armAsm->Sxtw(dst, src.W());
			}
			else if (funct == 0x00)
				armAsm->Sbfiz(dst, src, sa, 32 - sa);
			else if (funct == 0x02)
				armAsm->Lsr(dst.W(), src.W(), sa);
			else
				armAsm->Sbfx(dst, src, sa, 32 - sa);
			return true;
		}

		case 0x04: // SLLV
		case 0x06: // SRLV
		case 0x07: // SRAV
		{
			if (rd == 0)
				return true;
			if (rt == 0)
			{
				const a64::Register& dst = recCacheDest(cache, rd);
				armAsm->Mov(dst, 0);
				return true;
			}
			if (rs == 0)
			{
				const a64::Register& src = recCacheLoad(cache, rt);
				const a64::Register& dst = recCacheDest(cache, rd, rt);
				if (const_state.sext32_mask & (1u << rt))
					move_x(dst, src);
				else
					armAsm->Sxtw(dst, src.W());
				return true;
			}
			const a64::Register& src = recCacheLoad(cache, rt);
			const a64::Register& sh = recCacheLoad(cache, rs);
			const a64::Register& dst = recCacheDest(cache, rd, rt, rs);
			if (funct == 0x04)
				armAsm->Lsl(dst.W(), src.W(), sh.W());
			else if (funct == 0x06)
				armAsm->Lsr(dst.W(), src.W(), sh.W());
			else
				armAsm->Asr(dst.W(), src.W(), sh.W());
			armAsm->Sxtw(dst, dst.W());
			return true;
		}

		case 0x14: // DSLLV
		case 0x16: // DSRLV
		case 0x17: // DSRAV
		{
			if (rd == 0)
				return true;
			if (rt == 0)
			{
				const a64::Register& dst = recCacheDest(cache, rd);
				armAsm->Mov(dst, 0);
				return true;
			}
			if (rs == 0)
			{
				const a64::Register& src = recCacheLoad(cache, rt);
				const a64::Register& dst = recCacheDest(cache, rd, rt);
				move_x(dst, src);
				return true;
			}
			const a64::Register& src = recCacheLoad(cache, rt);
			const a64::Register& sh = recCacheLoad(cache, rs);
			const a64::Register& dst = recCacheDest(cache, rd, rt, rs);
			if (funct == 0x14)
				armAsm->Lsl(dst, src, sh);
			else if (funct == 0x16)
				armAsm->Lsr(dst, src, sh);
			else
				armAsm->Asr(dst, src, sh);
			return true;
		}

		case 0x38: // DSLL
		case 0x3A: // DSRL
		case 0x3B: // DSRA
		case 0x3C: // DSLL32
		case 0x3E: // DSRL32
		case 0x3F: // DSRA32
		{
			if (rd == 0)
				return true;
			const u32 shift = sa + ((funct == 0x3C || funct == 0x3E || funct == 0x3F) ? 32 : 0);
			const a64::Register& src = recCacheLoad(cache, rt);
			const a64::Register& dst = recCacheDest(cache, rd, rt);
			if (shift == 0)
				move_x(dst, src);
			else if (funct == 0x38 || funct == 0x3C)
				armAsm->Lsl(dst, src, shift);
			else if (funct == 0x3A || funct == 0x3E)
				armAsm->Lsr(dst, src, shift);
			else
				armAsm->Asr(dst, src, shift);
			return true;
		}

		case 0x20: // ADD
		case 0x21: // ADDU
		case 0x22: // SUB
		case 0x23: // SUBU
		{
			if (rd == 0)
				return true;
			const bool is_sub = (funct == 0x22 || funct == 0x23);
			if (is_sub && rs == rt)
			{
				const a64::Register& dst = recCacheDest(cache, rd);
				armAsm->Mov(dst, 0);
				return true;
			}
			if (rt == 0 && rs == 0)
			{
				const a64::Register& dst = recCacheDest(cache, rd);
				armAsm->Mov(dst, 0);
				return true;
			}
			if (rt == 0)
			{
				const a64::Register& lhs = recCacheLoad(cache, rs);
				const a64::Register& dst = recCacheDest(cache, rd, rs);
				if (const_state.sext32_mask & (1u << rs))
					move_x(dst, lhs);
				else
					armAsm->Sxtw(dst, lhs.W());
				return true;
			}
			if (rs == 0)
			{
				const a64::Register& rhs = recCacheLoad(cache, rt);
				const a64::Register& dst = recCacheDest(cache, rd, rt);
				if (is_sub)
				{
					armAsm->Neg(dst.W(), rhs.W());
					armAsm->Sxtw(dst, dst.W());
				}
				else if (const_state.sext32_mask & (1u << rt))
					move_x(dst, rhs);
				else
					armAsm->Sxtw(dst, rhs.W());
				return true;
			}
			const a64::Register& lhs = recCacheLoad(cache, rs);
			const a64::Register& rhs = (rs == rt) ? lhs : recCacheLoad(cache, rt);
			const a64::Register& dst = recCacheDest(cache, rd, rs, rt);
			if (is_sub)
				armAsm->Sub(dst.W(), lhs.W(), rhs.W());
			else
				armAsm->Add(dst.W(), lhs.W(), rhs.W());
			armAsm->Sxtw(dst, dst.W());
			return true;
		}

		case 0x2C: // DADD
		case 0x2D: // DADDU
		case 0x2E: // DSUB
		case 0x2F: // DSUBU
		{
			if (rd == 0)
				return true;
			const bool is_sub = (funct == 0x2E || funct == 0x2F);
			if ((is_sub && rs == rt) || (rs == 0 && rt == 0))
			{
				const a64::Register& dst = recCacheDest(cache, rd);
				armAsm->Mov(dst, 0);
				return true;
			}
			if (rt == 0)
			{
				const a64::Register& lhs = recCacheLoad(cache, rs);
				const a64::Register& dst = recCacheDest(cache, rd, rs);
				move_x(dst, lhs);
				return true;
			}
			if (rs == 0)
			{
				const a64::Register& rhs = recCacheLoad(cache, rt);
				const a64::Register& dst = recCacheDest(cache, rd, rt);
				if (is_sub)
					armAsm->Neg(dst, rhs);
				else
					move_x(dst, rhs);
				return true;
			}
			const a64::Register& lhs = recCacheLoad(cache, rs);
			const a64::Register& rhs = (rs == rt) ? lhs : recCacheLoad(cache, rt);
			const a64::Register& dst = recCacheDest(cache, rd, rs, rt);
			if (is_sub)
				armAsm->Sub(dst, lhs, rhs);
			else
				armAsm->Add(dst, lhs, rhs);
			return true;
		}

		case 0x24: // AND
		case 0x25: // OR
		case 0x26: // XOR
		case 0x27: // NOR
		{
			if (rd == 0)
				return true;
			if ((funct == 0x24 && (rs == 0 || rt == 0)) || (funct == 0x26 && rs == rt))
			{
				const a64::Register& dst = recCacheDest(cache, rd);
				armAsm->Mov(dst, 0);
				return true;
			}
			if (rs == 0 && rt == 0)
			{
				const a64::Register& dst = recCacheDest(cache, rd);
				armAsm->Mov(dst, funct == 0x27 ? ~0ULL : 0ULL);
				return true;
			}
			if (rt == 0 || rs == 0 || rs == rt)
			{
				const u32 single = (rs == 0) ? rt : rs;
				const a64::Register& src = recCacheLoad(cache, single);
				const a64::Register& dst = recCacheDest(cache, rd, single);
				if (funct == 0x27)
					armAsm->Mvn(dst, src);
				else
					move_x(dst, src);
				return true;
			}
			const a64::Register& lhs = recCacheLoad(cache, rs);
			const a64::Register& rhs = recCacheLoad(cache, rt);
			const a64::Register& dst = recCacheDest(cache, rd, rs, rt);
			if (funct == 0x24)
				armAsm->And(dst, lhs, rhs);
			else if (funct == 0x25)
				armAsm->Orr(dst, lhs, rhs);
			else if (funct == 0x26)
				armAsm->Eor(dst, lhs, rhs);
			else
			{
				armAsm->Orr(dst, lhs, rhs);
				armAsm->Mvn(dst, dst);
			}
			return true;
		}

		case 0x2A: // SLT
		case 0x2B: // SLTU
		{
			if (rd == 0)
				return true;
			if (rs == rt || (funct == 0x2B && rt == 0))
			{
				const a64::Register& dst = recCacheDest(cache, rd);
				armAsm->Mov(dst, 0);
				return true;
			}
			if (rs == 0)
			{
				const a64::Register& rhs = recCacheLoad(cache, rt);
				const a64::Register& dst = recCacheDest(cache, rd, rt);
				armAsm->Cmp(rhs, 0);
				armAsm->Cset(dst, funct == 0x2A ? a64::gt : a64::ne);
				return true;
			}
			if (rt == 0)
			{
				const a64::Register& lhs = recCacheLoad(cache, rs);
				const a64::Register& dst = recCacheDest(cache, rd, rs);
				armAsm->Cmp(lhs, 0);
				armAsm->Cset(dst, a64::lt);
				return true;
			}
			const a64::Register& lhs = recCacheLoad(cache, rs);
			const a64::Register& rhs = recCacheLoad(cache, rt);
			const a64::Register& dst = recCacheDest(cache, rd, rs, rt);
			armAsm->Cmp(lhs, rhs);
			armAsm->Cset(dst, funct == 0x2A ? a64::lt : a64::lo);
			return true;
		}

		default:
			return false;
	}
}

// Cache-side mirror of recConstApplyNativeEffects: after a native (non-cached)
// generator ran, discard the cached copy of every GPR it wrote to memory, so the
// cache never holds a stale value. Ops whose inline-interpreter handler can touch
// arbitrary CPU state (COP0/COP2/LQC2/SQC2) kill the whole cache, exactly like the
// const tracker. Keeping this switch in lockstep with recConstApplyNativeEffects is
// the correctness contract for the precise-invalidation path below.
static void recCacheApplyNativeEffects(u32 op, RecGprCacheState& cache)
{
	const u32 opcode = op >> 26;
	const u32 rs = (op >> 21) & 0x1f;
	const u32 rt = (op >> 16) & 0x1f;
	const u32 rd = (op >> 11) & 0x1f;
	const u32 funct = op & 0x3f;

	switch (opcode)
	{
		case 0x00:
			switch (funct)
			{
				case 0x11: // MTHI
				case 0x13: // MTLO
				case 0x18: // MULT
				case 0x19: // MULTU
				case 0x1A: // DIV
				case 0x1B: // DIVU
					if (funct == 0x18 || funct == 0x19)
						recCacheDiscardGuest(cache, rd);
					return;
				default:
					recCacheDiscardGuest(cache, rd);
					return;
			}

		case 0x08: case 0x09: case 0x0A: case 0x0B:
		case 0x0C: case 0x0D: case 0x0E: case 0x0F:
		case 0x18: case 0x19:
			recCacheDiscardGuest(cache, rt);
			return;

		case OP_LQ: case OP_LB: case OP_LH: case OP_LW:
		case OP_LBU: case OP_LHU: case OP_LWU: case OP_LD:
		case 0x22: case 0x26: case 0x1A: case 0x1B: // LWL/LWR/LDL/LDR merge into rt
			recCacheDiscardGuest(cache, rt);
			return;

		case 0x11: // COP1: MFC1/CFC1 write rt, other native FPU ops do not touch GPRs.
			if (rs == 0x00 || rs == 0x02)
				recCacheDiscardGuest(cache, rt);
			return;

		case 0x10: // COP0: native MFC0/MTC0 only touch rt; everything else kills cache.
			if (rs == 0x00 && rd != 9 && rd != 25)
			{
				if (rd != 24)
					recCacheDiscardGuest(cache, rt);
			}
			else if (rs == 0x04 && rd != 9 && rd != 25)
				return;
			else
				recCacheKillAll(cache);
			return;

		case 0x12: // COP2: only discard/flush what each native op actually touches.
			if (rs == 0x01 || rs == 0x02) // QMFC2/CFC2 write rt
				recCacheDiscardGuest(cache, rt);
			else if (rs == 0x05 || rs == 0x06) // QMTC2/CTC2 only read rt
				return;
			else if (rs != 0x08 && recVUMacroIsMode0(op))
			{
				// Native Mode-0 macro ops only clobber gprF0 (w23 = cache slot 3).
				// x20/x21/x22 are gated out of allocGPR in macro mode (aVU_IR.h:437),
				// x24-x26 (gprF1-F3) are unused when sFLAG.write == 0, and x27 is outside mVU_GPR_TOTAL.
				cache.entries[3] = RecGprCacheEntry();
			}
			else if (recCop2IsCallms(op))
			{
				// recHelperVCALLMS/MSR preserves all AAPCS64 callee-saved regs (x20-x27)
				// and never touches cpuRegs.GPR.
				return;
			}
			else
				recCacheKillAll(cache); // unknown COP2 runs interpreter
			return;

		case OP_LQC2:
		case OP_SQC2:
			return;

		case 0x1C:
			recCacheDiscardGuest(cache, rd);
			return;

		default:
			return;
	}
}

static bool recTranslateOpOptimized(u32 op, RecGprConstState& const_state, RecGprCacheState& cache, u32 pc)
{
	// Consume and immediately clear consecutive LQ->SQ / LQC2->SQC2 RQSCRATCH bypass state.
	const u8 prev_quad_kind = s_last_quad_kind;
	const u8 prev_quad_reg = s_last_quad_reg;
	s_last_quad_kind = 0;
	s_last_quad_reg = 0;

	// Invalidate cached +fmax/-fmax (caller-saved s25/s26) before any op that can
	// call C++ (including fastmem fault thunks), touch MMI/COP2 vectors, or trap.
	{
		const u32 fop = op >> 26;
		const u32 frs = (op >> 21) & 0x1f;
		const u32 ffn = op & 0x3f;
		const bool is_fastmem_ls = recUseBackpatchFastmem(pc) && (
			fop == 0x1A || fop == 0x1B || fop == 0x1E || fop == 0x1F ||
			(fop >= 0x20 && fop <= 0x26) ||
			(fop >= 0x28 && fop <= 0x2E) ||
			fop == 0x31 || fop == 0x37 || fop == 0x39 || fop == 0x3F);
		const bool fmax_safe_op =
			(fop == 0x00 && ffn != 0x0C && ffn != 0x0D) ||
			(fop >= 0x08 && fop <= 0x0F) ||
			fop == 0x18 || fop == 0x19 ||
			(fop == 0x11 && frs >= 0x10) ||
			fop == 0x2F ||
			is_fastmem_ls;
		if (!fmax_safe_op)
			armFprInvalidateFmax();
	}

	// Fold ops with fully const-known sources first: emits one immediate Mov into the
	// destination's cache register and updates the const state itself, so neither the
	// generic cached emitter nor the apply-effects pass runs for them.
	if (recTryTranslateCachedConstOp(op, const_state, cache))
		return true;

	if (recTryTranslateCachedOp(op, cache, const_state, pc, prev_quad_kind, prev_quad_reg))
	{
		if (!recConstApplyCachedEffects(op, const_state))
			recConstApplyNativeEffects(op, const_state);
		// Track canonical 32-bit sign-extension bit per GPR (must run AFTER const effects cleared dest).
		const u32 sop = op >> 26;
		const u32 srs = (op >> 21) & 0x1f;
		const u32 srt = (op >> 16) & 0x1f;
		const u32 srd = (op >> 11) & 0x1f;
		const u32 sfn = op & 0x3f;
		if (sop == 0x08 || sop == 0x09 || sop == 0x0A || sop == 0x0B || sop == 0x0F ||
			sop == OP_LB || sop == OP_LBU || sop == OP_LH || sop == OP_LHU || sop == OP_LW)
		{
			if (srt != 0) const_state.sext32_mask |= (1u << srt);
		}
		else if (sop == 0x0C) // ANDI zero-extends 16-bit imm (always fits in s32 >= 0)
		{
			if (srt != 0) const_state.sext32_mask |= (1u << srt);
		}
		else if (sop == 0x0D || sop == 0x0E) // ORI/XORI preserve upper 48 bits
		{
			if (srt != 0 && (const_state.sext32_mask & (1u << srs)))
				const_state.sext32_mask |= (1u << srt);
		}
		else if (sop == 0x00)
		{
			if (srd != 0 && (sfn == 0x00 || sfn == 0x03 || sfn == 0x04 || sfn == 0x06 || sfn == 0x07 ||
				sfn == 0x20 || sfn == 0x21 || sfn == 0x22 || sfn == 0x23 || sfn == 0x2A || sfn == 0x2B))
				const_state.sext32_mask |= (1u << srd);
			else if (srd != 0 && sfn == 0x02 && ((op >> 6) & 0x1f) != 0) // SRL sa>=1 clears bit 31
				const_state.sext32_mask |= (1u << srd);
			else if (srd != 0 && sfn == 0x3E && ((op >> 6) & 0x1f) != 0) // DSRL32 sa>=1 clears bits 63..31
				const_state.sext32_mask |= (1u << srd);
			else if (srd != 0 && (sfn == 0x24 || sfn == 0x25 || sfn == 0x26 || sfn == 0x27)) // AND/OR/XOR/NOR
			{
				const u32 both = (1u << srs) | (1u << srt);
				if ((const_state.sext32_mask & both) == both)
					const_state.sext32_mask |= (1u << srd);
			}
			else if (srd != 0 && (sfn == 0x2C || sfn == 0x2D || sfn == 0x2E || sfn == 0x2F)) // DADD/DADDU/DSUB/DSUBU move
			{
				if ((srt == 0 && (const_state.sext32_mask & (1u << srs))) ||
					((sfn == 0x2C || sfn == 0x2D) && srs == 0 && (const_state.sext32_mask & (1u << srt))))
					const_state.sext32_mask |= (1u << srd);
			}
		}
		return true;
	}

	// Native generators (and the interpreter fallback) read and write guest GPRs
	// directly through cpuRegs in memory. Skip flushing the whole GPR cache for
	// ops that only touch a known subset (or none) of the guest GPRs.
	const u32 opcode = op >> 26;
	const u32 rs = (op >> 21) & 0x1f;
	const u32 rt = (op >> 16) & 0x1f;
	const u32 funct = op & 0x3f;
	bool partial_flush = false;

	if (opcode == 0x11 && rs >= 0x10)
	{
		partial_flush = true; // pure COP1 FP ops touch zero GPRs
	}
	else if (opcode == 0x11 && (rs == 0x00 || rs == 0x02))
	{
		partial_flush = true; // MFC1/CFC1 only write rt
	}
	else if (opcode == 0x11 && (rs == 0x04 || rs == 0x06))
	{
		recCacheFlushGuest(cache, rt); // MTC1/CTC1 only read rt
		partial_flush = true;
	}
	else if (opcode == OP_LWC1 || opcode == OP_SWC1 || opcode == OP_LQC2 || opcode == OP_SQC2)
	{
		recCacheFlushGuest(cache, rs); // only read base register rs
		partial_flush = true;
	}
	else if (opcode == 0x10 && rs == 0x00 && ((op >> 11) & 0x1f) != 9 && ((op >> 11) & 0x1f) != 25)
	{
		partial_flush = true; // native MFC0 only writes rt
	}
	else if (opcode == 0x10 && rs == 0x04 && ((op >> 11) & 0x1f) != 9 && ((op >> 11) & 0x1f) != 25)
	{
		recCacheFlushGuest(cache, rt); // native MTC0 only reads rt
		partial_flush = true;
	}
	else if (opcode == 0x12 && (rs == 0x01 || rs == 0x02))
	{
		partial_flush = true; // QMFC2/CFC2 only write rt
	}
	else if (opcode == 0x12 && (rs == 0x05 || rs == 0x06))
	{
		recCacheFlushGuest(cache, rt); // QMTC2/CTC2 only read rt
		partial_flush = true;
	}
	else if (opcode == 0x12 && rs != 0x08 && recVUMacroIsMode0(op))
	{
		if (!recVUMacroIsActive())
			recCacheFlushEntry(cache, 3); // gprF0 (w23) is the only GPR slot touched by Mode-0 macro ops
		partial_flush = true;
	}
	else if (opcode == 0x12 && recCop2IsCallms(op))
	{
		partial_flush = true; // CALLMS/CALLMSR never read or write EE GPRs
	}
	else if (opcode == 0x00 && (funct == 0x18 || funct == 0x19 || funct == 0x1A || funct == 0x1B))
	{
		recCacheFlushGuest(cache, rs); // MULT/MULTU/DIV/DIVU only read rs/rt
		recCacheFlushGuest(cache, rt);
		partial_flush = true;
	}
	else if (opcode == 0x1C)
	{
		recCacheFlushGuest(cache, rs); // MMI / pipeline-1 ops only read rs/rt (and write rd)
		recCacheFlushGuest(cache, rt);
		partial_flush = true;
	}
	else if (opcode == 0x22 || opcode == 0x26 || opcode == 0x2A || opcode == 0x2E)
	{
		recCacheFlushGuest(cache, rs); // LWL/LWR/SWL/SWR only read rs/rt (and write rt on loads)
		recCacheFlushGuest(cache, rt);
		partial_flush = true;
	}
	else if (opcode == 0x00 && funct == 0x28)
	{
		partial_flush = true; // MFSA only writes rd
	}
	else if (opcode == 0x00 && funct == 0x29)
	{
		recCacheFlushGuest(cache, rs); // MTSA only reads rs
		partial_flush = true;
	}
	else if (opcode == 0x01 && (rt == 0x18 || rt == 0x19))
	{
		recCacheFlushGuest(cache, rs); // MTSAB/MTSAH only read rs
		partial_flush = true;
	}
	else if (opcode == 0x2F)
	{
		partial_flush = true; // CACHE no-op matches x86 recCACHE() (keeps GPR/const caches live)
	}
	else
	{
		recCacheFlushAll(cache);
	}

	if (!partial_flush && recTryTranslateConstOp(op, const_state))
	{
		// The const store wrote the destination GPR to memory behind the cache's back.
		recCacheApplyNativeEffects(op, cache);
		return true;
	}

		if (!recTranslateOp(op, pc))
	{
		// Caller falls back to the inline interpreter, which can read/write any GPR/FPR.
		if (partial_flush)
			recCacheFlushAll(cache);
		recCacheKillAll(cache);
		armFprCacheFlushAll();
		armFprCacheKillAll();
		recConstKillAll(const_state);
		return false;
	}

	recCacheApplyNativeEffects(op, cache);
	recConstApplyNativeEffects(op, const_state);
	return true;
}

// Translate a single guest instruction (cpuRegs.code) into the open block. Returns
// true if a real generator handled it, false if it fell through to a placeholder.
// Decodes the MIPS fields explicitly and hands them to the Phase 2.3 load/store
// generators (which read/write guest GPRs through RESTATEPTR and route memory
// access via the slow-path vtlb helpers).
// MMI sub-group decoders (Phase 5.4). The MMI0/1/2/3 classes carry their real
// opcode in the `sa` field (bits 10:6); each indexes a 32-entry table (see
// R5900OpcodeTables.cpp tbl_MMI0..3) — the case labels below mirror those tables
// exactly. Any sub-op without a native generator returns false and falls back to
// the interpreter (e.g. QFSRV, whose shift amount is the runtime SA register).
static bool recTranslateMMI0(u32 sa, u32 rd, u32 rs, u32 rt)
{
	switch (sa)
	{
		case 0x00: armEmitPADDW(rd, rs, rt); return true;
		case 0x01: armEmitPSUBW(rd, rs, rt); return true;
		case 0x02: armEmitPCGTW(rd, rs, rt); return true;
		case 0x03: armEmitPMAXW(rd, rs, rt); return true;
		case 0x04: armEmitPADDH(rd, rs, rt); return true;
		case 0x05: armEmitPSUBH(rd, rs, rt); return true;
		case 0x06: armEmitPCGTH(rd, rs, rt); return true;
		case 0x07: armEmitPMAXH(rd, rs, rt); return true;
		case 0x08: armEmitPADDB(rd, rs, rt); return true;
		case 0x09: armEmitPSUBB(rd, rs, rt); return true;
		case 0x0A: armEmitPCGTB(rd, rs, rt); return true;
		case 0x10: armEmitPADDSW(rd, rs, rt); return true;
		case 0x11: armEmitPSUBSW(rd, rs, rt); return true;
		case 0x12: armEmitPEXTLW(rd, rs, rt); return true;
		case 0x13: armEmitPPACW(rd, rs, rt); return true;
		case 0x14: armEmitPADDSH(rd, rs, rt); return true;
		case 0x15: armEmitPSUBSH(rd, rs, rt); return true;
		case 0x16: armEmitPEXTLH(rd, rs, rt); return true;
		case 0x17: armEmitPPACH(rd, rs, rt); return true;
		case 0x18: armEmitPADDSB(rd, rs, rt); return true;
		case 0x19: armEmitPSUBSB(rd, rs, rt); return true;
		case 0x1A: armEmitPEXTLB(rd, rs, rt); return true;
		case 0x1B: armEmitPPACB(rd, rs, rt); return true;
		case 0x1E: armEmitPEXT5(rd, rt); return true;
		case 0x1F: armEmitPPAC5(rd, rt); return true;
		default:   return false;
	}
}

static bool recTranslateMMI1(u32 sa, u32 rd, u32 rs, u32 rt)
{
	switch (sa)
	{
		case 0x01: armEmitPABSW(rd, rt); return true;
		case 0x02: armEmitPCEQW(rd, rs, rt); return true;
		case 0x03: armEmitPMINW(rd, rs, rt); return true;
		case 0x04: armEmitPADSBH(rd, rs, rt); return true;
		case 0x05: armEmitPABSH(rd, rt); return true;
		case 0x06: armEmitPCEQH(rd, rs, rt); return true;
		case 0x07: armEmitPMINH(rd, rs, rt); return true;
		case 0x0A: armEmitPCEQB(rd, rs, rt); return true;
		case 0x10: armEmitPADDUW(rd, rs, rt); return true;
		case 0x11: armEmitPSUBUW(rd, rs, rt); return true;
		case 0x12: armEmitPEXTUW(rd, rs, rt); return true;
		case 0x14: armEmitPADDUH(rd, rs, rt); return true;
		case 0x15: armEmitPSUBUH(rd, rs, rt); return true;
		case 0x16: armEmitPEXTUH(rd, rs, rt); return true;
		case 0x18: armEmitPADDUB(rd, rs, rt); return true;
		case 0x19: armEmitPSUBUB(rd, rs, rt); return true;
		case 0x1A: armEmitPEXTUB(rd, rs, rt); return true;
		// 0x1B QFSRV: shift amount comes from the runtime SA register (cpuRegs.sa),
		// not the instruction — left to the interpreter.
		default:   return false;
	}
}

static bool recTranslateMMI2(u32 sa, u32 rd, u32 rs, u32 rt)
{
	// Indices mirror R5900OpcodeTables.cpp tbl_MMI2[(op>>6)&0x1F].
	switch (sa)
	{
		case 0x00: armEmitPMADDW(rd, rs, rt); return true;
		case 0x02: armEmitPSLLVW(rd, rs, rt); return true;
		case 0x03: armEmitPSRLVW(rd, rs, rt); return true;
		case 0x04: armEmitPMSUBW(rd, rs, rt); return true;
		case 0x08: armEmitPMFHI(rd); return true;
		case 0x09: armEmitPMFLO(rd); return true;
		case 0x0A: armEmitPINTH(rd, rs, rt); return true;
		case 0x0C: armEmitPMULTW(rd, rs, rt); return true;
		case 0x0E: armEmitPCPYLD(rd, rs, rt); return true;
		case 0x10: armEmitPMADDH(rd, rs, rt); return true;
		case 0x11: armEmitPHMADH(rd, rs, rt); return true;
		case 0x12: armEmitPAND(rd, rs, rt); return true;
		case 0x13: armEmitPXOR(rd, rs, rt); return true;
		case 0x14: armEmitPMSUBH(rd, rs, rt); return true;
		case 0x15: armEmitPHMSBH(rd, rs, rt); return true;
		case 0x1A: armEmitPEXEH(rd, rt); return true;
		case 0x1B: armEmitPREVH(rd, rt); return true;
		case 0x1C: armEmitPMULTH(rd, rs, rt); return true;
		case 0x1E: armEmitPEXEW(rd, rt); return true;
		case 0x1F: armEmitPROT3W(rd, rt); return true;
		default:   return false;
	}
}

static bool recTranslateMMI3(u32 sa, u32 rd, u32 rs, u32 rt)
{
	// Indices mirror R5900OpcodeTables.cpp tbl_MMI3[(op>>6)&0x1F].
	switch (sa)
	{
		case 0x00: armEmitPMADDUW(rd, rs, rt); return true;
		case 0x03: armEmitPSRAVW(rd, rs, rt); return true;
		case 0x08: armEmitPMTHI(rs); return true;
		case 0x09: armEmitPMTLO(rs); return true;
		case 0x0A: armEmitPINTEH(rd, rs, rt); return true;
		case 0x0C: armEmitPMULTUW(rd, rs, rt); return true;
		case 0x0E: armEmitPCPYUD(rd, rs, rt); return true;
		case 0x12: armEmitPOR(rd, rs, rt); return true;
		case 0x13: armEmitPNOR(rd, rs, rt); return true;
		case 0x1A: armEmitPEXCH(rd, rt); return true;
		case 0x1B: armEmitPCPYH(rd, rt); return true;
		case 0x1E: armEmitPEXCW(rd, rt); return true;
		default:   return false;
	}
}

static bool recTranslateOp(u32 op, u32 pc)
{
	const u32 opcode = op >> 26;
	const u32 rs = (op >> 21) & 0x1f;
	const u32 rt = (op >> 16) & 0x1f;
	const u32 rd = (op >> 11) & 0x1f;
	const u32 funct = op & 0x3f;
	const s32 imm = static_cast<s16>(op);

	const u32 sa = (op >> 6) & 0x1f;

	switch (opcode)
	{
		// SPECIAL — R-type register-register ops (Phase 3.2 + 3.3)
		case 0x00:
			switch (funct)
			{
				// Shifts (Phase 3.3) — immediate
				case 0x00: armEmitSLL(rd, rt, sa); return true;
				case 0x02: armEmitSRL(rd, rt, sa); return true;
				case 0x03: armEmitSRA(rd, rt, sa); return true;
				// Shifts (Phase 3.3) — variable
				case 0x04: armEmitSLLV(rd, rt, rs); return true;
				case 0x06: armEmitSRLV(rd, rt, rs); return true;
				case 0x07: armEmitSRAV(rd, rt, rs); return true;
				// Arithmetic (Phase 3.2)
				case 0x20: armEmitADD(rd, rs, rt); return true;
				case 0x21: armEmitADDU(rd, rs, rt); return true;
				case 0x22: armEmitSUB(rd, rs, rt); return true;
				case 0x23: armEmitSUBU(rd, rs, rt); return true;
				case 0x24: armEmitAND(rd, rs, rt); return true;
				case 0x25: armEmitOR(rd, rs, rt); return true;
				case 0x26: armEmitXOR(rd, rs, rt); return true;
				case 0x27: armEmitNOR(rd, rs, rt); return true;
				case 0x2A: armEmitSLT(rd, rs, rt); return true;
				case 0x2B: armEmitSLTU(rd, rs, rt); return true;
				case 0x2C: armEmitDADD(rd, rs, rt); return true;
				case 0x2D: armEmitDADDU(rd, rs, rt); return true;
				case 0x2E: armEmitDSUB(rd, rs, rt); return true;
				case 0x2F: armEmitDSUBU(rd, rs, rt); return true;
				// Shifts (Phase 3.3) — variable 64-bit
				case 0x14: armEmitDSLLV(rd, rt, rs); return true;
				case 0x16: armEmitDSRLV(rd, rt, rs); return true;
				case 0x17: armEmitDSRAV(rd, rt, rs); return true;
				// Shifts (Phase 3.3) — immediate 64-bit + DS*32
				case 0x38: armEmitDSLL(rd, rt, sa); return true;
				case 0x3A: armEmitDSRL(rd, rt, sa); return true;
				case 0x3B: armEmitDSRA(rd, rt, sa); return true;
				case 0x3C: armEmitDSLL32(rd, rt, sa); return true;
				case 0x3E: armEmitDSRL32(rd, rt, sa); return true;
				case 0x3F: armEmitDSRA32(rd, rt, sa); return true;
				// Moves (Phase 3.4)
				case 0x0A: armEmitMOVZ(rd, rs, rt); return true;
				case 0x0B: armEmitMOVN(rd, rs, rt); return true;
				case 0x10: armEmitMFHI(rd); return true;
				case 0x11: armEmitMTHI(rs); return true;
				case 0x12: armEmitMFLO(rd); return true;
				case 0x13: armEmitMTLO(rs); return true;
				// Multiply/Divide (Phase 3.5)
				case 0x18: armEmitMULT(rd, rs, rt); return true;
				case 0x19: armEmitMULTU(rd, rs, rt); return true;
				case 0x1A: armEmitDIV(rs, rt); return true;
				case 0x1B: armEmitDIVU(rs, rt); return true;
				// SYNC (funct 0x0F): pipeline/memory barrier whose interpreter body is
				// EMPTY in this emulator (no EE pipeline/cache timing modelled — see
				// R5900OpcodeImpl SYNC()). Emit nothing instead of block-terminating and
				// single-stepping it; the emit loop still charges its cycles. By far the
				// dominant EE single-step op in real games (The Getaway: ~59% of them).
				case 0x0F: return true;
				// MFSA / MTSA: move between a GPR and the SA (funnel-shift amount) register.
				// Straight-line, no PC write, no exception, no live cycle — inline-interp
				// in-block like CACHE instead of block-terminating + single-stepping. The
				// caller flushed the GPR cache (cpuRegs holds rs); MFSA's rd write is
				// discarded from the cache/const trackers by their SPECIAL default case.
				case 0x28: armEmitMFSA(rd); return true; // MFSA
				case 0x29: armEmitMTSA(rs); return true; // MTSA
				default:   return false;
			}

		// MMI — second-pipeline multiply/divide (Phase 3.5) + multiply-accumulate
		// and the pipeline-1 HI/LO moves. Remaining MMI ops fall through to false.
		case 0x1C:
			switch (funct)
			{
				case 0x00: armEmitMADD(rd, rs, rt); return true;   // MADD
				case 0x01: armEmitMADDU(rd, rs, rt); return true;  // MADDU
				case 0x10: armEmitMFHI1(rd); return true;          // MFHI1
				case 0x11: armEmitMTHI1(rs); return true;          // MTHI1
				case 0x12: armEmitMFLO1(rd); return true;          // MFLO1
				case 0x13: armEmitMTLO1(rs); return true;          // MTLO1
				case 0x18: armEmitMULT1(rd, rs, rt); return true;
				case 0x19: armEmitMULTU1(rd, rs, rt); return true;
				case 0x1A: armEmitDIV1(rs, rt); return true;
				case 0x1B: armEmitDIVU1(rs, rt); return true;
				case 0x20: armEmitMADD1(rd, rs, rt); return true;  // MADD1
				case 0x21: armEmitMADDU1(rd, rs, rt); return true; // MADDU1
				// Direct tbl_MMI entries (indexed by funct = op & 0x3F).
				case 0x04: armEmitPLZCW(rd, rs); return true;
				// MMI0/1/2/3 SIMD sub-groups (Phase 5.4); sub-op in `sa`.
				// The sub-ops without a native generator — QFSRV (MMI1 0x1B, shift from the
				// runtime SA register), PDIVW (MMI2 0x0D), PDIVBW (MMI2 0x1D), PDIVUW (MMI3
				// 0x0D) — are straight-line register/HI/LO updates with no PC write, exception
				// or live-cycle read, so inline-interp them in-block instead of breaking the
				// block. QFSRV's rd write is discarded by the trackers' MMI case; the PDIVs
				// only write HI/LO, which the rec keeps in cpuRegs.
				case 0x08: return recTranslateMMI0(sa, rd, rs, rt);
				case 0x28:
					if (sa == 0x1B) { armEmitQFSRV(rd, rs, rt); return true; } // QFSRV
					return recTranslateMMI1(sa, rd, rs, rt);
				case 0x09:
					if (sa == 0x0D || sa == 0x1D) { recEmitInterpInline(op); return true; } // PDIVW / PDIVBW
					return recTranslateMMI2(sa, rd, rs, rt);
				case 0x29:
					if (sa == 0x0D) { recEmitInterpInline(op); return true; } // PDIVUW
					return recTranslateMMI3(sa, rd, rs, rt);
				// PMFHL variant is in `sa`; PMTHL is only defined for sa==0.
				case 0x30: return armEmitPMFHL(rd, sa);
				case 0x31: armEmitPMTHL(rs, sa); return true;
				// Parallel shifts by immediate (Phase 5.4 continuation).
				case 0x34: armEmitPSLLH(rd, rt, sa); return true;
				case 0x36: armEmitPSRLH(rd, rt, sa); return true;
				case 0x37: armEmitPSRAH(rd, rt, sa); return true;
				case 0x3C: armEmitPSLLW(rd, rt, sa); return true;
				case 0x3E: armEmitPSRLW(rd, rt, sa); return true;
				case 0x3F: armEmitPSRAW(rd, rt, sa); return true;
				default:   return false;
			}

		// COP1 (FPU). The sub-opcode is the rs field, S-format ops sub-decode on
		// funct. Remaining float arithmetic / compares / BC1 branches return false
		// and fall to the interpreter until they get native EE FPU semantics.
		// Operand mapping per R5900OpcodeTables: ft=rt, fs=rd, fd=sa.
		case 0x11:
			switch (rs)
			{
				case 0x00: armEmitMFC1(rt, rd); return true; // MFC1
				case 0x02: armEmitCFC1(rt, rd); return true; // CFC1
				case 0x04: armEmitMTC1(rd, rt); return true; // MTC1 (fs=rd)
				case 0x06: armEmitCTC1(rd, rt); return true; // CTC1 (fs=rd)
				case 0x10:                                   // COP1_S (single-precision)
					switch (funct)
					{
						// Float arithmetic (Phase 5.2b): ft=rt, fs=rd, fd=sa.
						case 0x00: armEmitADD_S(sa, rd, rt); return true; // ADD_S
						case 0x01: armEmitSUB_S(sa, rd, rt); return true; // SUB_S
						case 0x02: armEmitMUL_S(sa, rd, rt); return true; // MUL_S
						case 0x03: armEmitDIV_S(sa, rd, rt); return true; // DIV_S
						case 0x04: armEmitSQRT_S(sa, rt); return true;    // SQRT_S (ft=rt)
						case 0x16: armEmitRSQRT_S(sa, rd, rt); return true; // RSQRT_S
						case 0x18: armEmitADDA_S(rd, rt); return true;    // ADDA_S (-> ACC)
						case 0x19: armEmitSUBA_S(rd, rt); return true;    // SUBA_S (-> ACC)
						case 0x1A: armEmitMULA_S(rd, rt); return true;    // MULA_S (-> ACC)
						case 0x1C: armEmitMADD_S(sa, rd, rt); return true;  // MADD_S
						case 0x1D: armEmitMSUB_S(sa, rd, rt); return true;  // MSUB_S
						case 0x1E: armEmitMADDA_S(rd, rt); return true;     // MADDA_S (-> ACC)
						case 0x1F: armEmitMSUBA_S(rd, rt); return true;     // MSUBA_S (-> ACC)
						case 0x28: armEmitMAX_S(sa, rd, rt); return true;   // MAX_S
						case 0x29: armEmitMIN_S(sa, rd, rt); return true;   // MIN_S
						case 0x24: armEmitCVT_W(sa, rd); return true;       // CVT_W (fd=sa, fs=rd)
						case 0x30: armEmitC_F(rd, rt); return true;  // C.F  (set FCR31 C-bit; fs=rd, ft=rt)
						case 0x32: armEmitC_EQ(rd, rt); return true; // C.EQ
						case 0x34: armEmitC_LT(rd, rt); return true; // C.LT
						case 0x36: armEmitC_LE(rd, rt); return true; // C.LE
						// Bit-exact ops (Phase 5.2a).
						case 0x05: armEmitABS_S(sa, rd); return true; // ABS_S (fd=sa, fs=rd)
						case 0x06: armEmitMOV_S(sa, rd); return true; // MOV_S
						case 0x07: armEmitNEG_S(sa, rd); return true; // NEG_S
						default:   return false;
					}
				case 0x14: // COP1_W: only CVT_S (funct 0x20); fd=sa, fs=rd.
					if (funct == 0x20) { armEmitCVT_S(sa, rd); return true; }
					return false;
				default: return false;
			}

		// Immediate arithmetic (Phase 3.1)
		case 0x08: armEmitADDI(rt, rs, imm); return true;
		case 0x09: armEmitADDIU(rt, rs, imm); return true;
		case 0x0A: armEmitSLTI(rt, rs, imm); return true;
		case 0x0B: armEmitSLTIU(rt, rs, imm); return true;
		case 0x0C: armEmitANDI(rt, rs, static_cast<u16>(op)); return true;
		case 0x0D: armEmitORI(rt, rs, static_cast<u16>(op)); return true;
		case 0x0E: armEmitXORI(rt, rs, static_cast<u16>(op)); return true;
		case 0x0F: armEmitLUI(rt, static_cast<u16>(op)); return true;
		case 0x18: armEmitDADDI(rt, rs, imm); return true;
		case 0x19: armEmitDADDIU(rt, rs, imm); return true;

		// Scalar loads. The (bits, sign) pair drives the extend inside the helper:
		// LWU zero-extends a word, LD is a full 64-bit load (sign is irrelevant).
		case OP_LB:  armEmitLoadGpr(8,  true,  rt, rs, imm); return true;
		case OP_LBU: armEmitLoadGpr(8,  false, rt, rs, imm); return true;
		case OP_LH:  armEmitLoadGpr(16, true,  rt, rs, imm); return true;
		case OP_LHU: armEmitLoadGpr(16, false, rt, rs, imm); return true;
		case OP_LW:  armEmitLoadGpr(32, true,  rt, rs, imm); return true;
		case OP_LWU: armEmitLoadGpr(32, false, rt, rs, imm); return true;
		case OP_LD:  armEmitLoadGpr(64, false, rt, rs, imm); return true;

		// Scalar stores (the low `bits` bits of GPR[rt]).
		case OP_SB: armEmitStoreGpr(8,  rt, rs, imm); return true;
		case OP_SH: armEmitStoreGpr(16, rt, rs, imm); return true;
		case OP_SW: armEmitStoreGpr(32, rt, rs, imm); return true;
		case OP_SD: armEmitStoreGpr(64, rt, rs, imm); return true;

		// Unaligned load/store byte-merge forms (interpreter-exact; heavily used in
		// memcpy-style loops — previously interpreter single-steps).
		case 0x22: if (recTryFuseUnalignedLoad32(pc, /*is_lwl*/ true, rt, rs, imm)) return true;
			armEmitLWL(rt, rs, imm, pc); return true;
		case 0x26: if (recTryFuseUnalignedLoad32(pc, /*is_lwl*/ false, rt, rs, imm)) return true;
			armEmitLWR(rt, rs, imm, pc); return true;
		case 0x2A: if (recTryFuseUnalignedStore32(pc, /*is_swl*/ true, rt, rs, imm)) return true;
			armEmitSWL(rt, rs, imm, pc); return true;
		case 0x2E: if (recTryFuseUnalignedStore32(pc, /*is_swl*/ false, rt, rs, imm)) return true;
			armEmitSWR(rt, rs, imm, pc); return true;
		case 0x1A: if (recTryFuseUnalignedLoad(pc, /*is_ldl*/ true, rt, rs, imm)) return true;
			armEmitLDL(rt, rs, imm, pc); return true;
		case 0x1B: if (recTryFuseUnalignedLoad(pc, /*is_ldl*/ false, rt, rs, imm)) return true;
			armEmitLDR(rt, rs, imm, pc); return true;
		case 0x2C: if (recTryFuseUnalignedStore(pc, /*is_sdl*/ true, rt, rs, imm)) return true;
			armEmitSDL(rt, rs, imm, pc); return true;
		case 0x2D: if (recTryFuseUnalignedStore(pc, /*is_sdl*/ false, rt, rs, imm)) return true;
			armEmitSDR(rt, rs, imm, pc); return true;

		// 128-bit quadword load/store (16-byte aligned).
		case OP_LQ: armEmitLoadQuad(rt, rs, imm); return true;
		case OP_SQ: armEmitStoreQuad(rt, rs, imm); return true;

		// FPU load/store (Phase 5.2a) — 32-bit transfer between memory and FPR[rt].
		case OP_LWC1: armEmitLWC1(rt, rs, imm, pc); return true;
		case OP_SWC1: armEmitSWC1(rt, rs, imm, pc); return true;

		// CACHE (0x2F): EE data-cache hint/maintenance. It does real work in the
		// interpreter (Cache.cpp CACHE(): line invalidate/writeback, writes CP0.TagLo)
		// so it can't be a no-op — but it only reads rs, writes no GPR, never touches
		// cpuRegs.pc, raises no exception, and does NOT trigger code invalidation
		// (Cpu->Clear). So inline-interpret it in-block exactly like the COP0 ops below
		// instead of block-terminating + single-stepping. recTranslateOp runs after
		// recCacheFlushAll (recTranslateOpOptimized), so cpuRegs holds the current rs.
		// 2nd-most-dominant EE single-step op (The Getaway: ~39% of them).
		case 0x2F:
			return true; // Match x86 recCACHE() no-op (iR5900Misc.cpp:200); eliminates remaining 32.7k/s DXLTG interpin!

		// PREF (0x33): data prefetch hint. Its interpreter body is EMPTY (R5900OpcodeImpl
		// PREF(): the cache is not modelled), so emit nothing — exactly like SYNC — instead
		// of block-terminating + single-stepping. The emit loop still charges its cycles.
		case 0x33: return true;

		// REGIMM straight-line ops. The REGIMM branches and traps never reach here (the
		// emit loop intercepts them via recIsHandledBranch / recIsLikelyBranch / recIsTrap);
		// MTSAB (rt 0x18) / MTSAH (rt 0x19) only set the SA register from rs ^ imm — no GPR
		// write, PC write, exception or live cycle — so inline-interp them in-block like
		// CACHE. That keeps the MTSAB + QFSRV funnel-shift pair (unaligned 128-bit copies)
		// inside one compiled block.
		case 0x01:
			if (rt == 0x18) { armEmitMTSAB(rs, imm); return true; }
			if (rt == 0x19) { armEmitMTSAH(rs, imm); return true; }
			return false;

		// COP0 (Phase 5.1) — same inline-interpreter strategy as COP2: keep straight-line
		// COP0 ops in the block instead of breaking it + single-stepping. COP0 is not a
		// per-op perf item (see x86/iCOP0.cpp's note), so the win is purely avoiding block
		// fragmentation. We must NOT inline anything that:
		//   - writes cpuRegs.pc:       BC0 branches (rs==0x08), ERET (C0 funct 0x18);
		//   - needs a live cpuRegs.cycle: MFC0/MTC0 of Count (Rd==9) or the PERF counters
		//     (Rd==25). This rec only flushes cpuRegs.cycle at the block tail, so a
		//     mid-block read would be stale — COP0.cpp warns that two MFC0 Count in one
		//     block before the cycle update return increment 0 and games lock up;
		//   - gates interrupts with timing the x86 rec specifically branches after: EI/DI,
		//     WAIT.
		// Those stay on the interpreter single-step path (return false) here. NOTE: a
		// straight-line DI is intercepted earlier, in recRecompile's emit loop, and emitted
		// natively with the x86 recDI one-instruction delay (recIsCop0DI + recEmitCop0DI);
		// it only reaches this default→false path when it sits in a branch delay slot, where
		// x86 likewise skips the delay (g_recompilingDelaySlot) and the inline-interp DI here
		// just applies the Status update. MTC0 Status/Config
		// are fine to inline: the x86 rec doesn't force a branch after them either, so a
		// resulting interrupt is recognised at the block-tail event test just the same;
		// TLB writes call MapTLB→recClear, which is safe mid-block (targeted recLUT reset,
		// the running block keeps its valid host code and recompiles cleared slots on the
		// next dispatch).
		case 0x10:
			switch (rs)
			{
				case 0x00: // MFC0
					if (rd == 9 || rd == 25)
						return false; // Count / PERF need a live cpuRegs.cycle
					armEmitMFC0(rt, rd);
					return true;
				case 0x04: // MTC0
					if (rd == 9 || rd == 25)
						return false; // Count / PERF need a live cpuRegs.cycle
					armEmitMTC0(rd, rt);
					return true;
				case 0x10: // C0 — inline the TLB ops only
					switch (funct)
					{
						case 0x01: // TLBR
						case 0x02: // TLBWI
						case 0x06: // TLBWR
						case 0x08: // TLBP
							recEmitInterpInline(op);
							return true;
						default:
							return false; // ERET (0x18) writes PC; EI/DI/WAIT gate interrupts
					}
				default:
					return false; // BC0 branches (rs==0x08) + COP0_Unknown
			}

		// COP2 — VU0 macro mode. CpuVU0 is microVU0 (a recompiler), so a COP2 op may need
		// to finish/sync a deferred VU0 micro program before touching VU0 state. Macro mode
		// (Phase 7.9) drives that precise, analysis-driven sync via the M2 helpers + M1 flags.
		// Transfer ops ported natively as M3 lands them; the rest still inline the interpreter
		// (which self-syncs via _vu0FinishMicro) until M5 ports the ALU. The host-side
		// cpuRegs.code is set before the native handlers because their _Rt_/_Rd_ macros and
		// COP2_Interlock read it at emit time. The BC2 branches (rs==0x08) write cpuRegs.pc
		// and are emitted natively by recRecompile (recIsHandledBranch/recIsLikelyBranch +
		// recEmitBranch/armEmitBranchLikelyTest, Phase M4), which ends the block at them — so
		// they never reach here as a straight-line op (the case below is a defensive fallback).
		case 0x12:
			switch (rs)
			{
				case 0x01: // QMFC2 (M3.3) — native, memory-backed
					cpuRegs.code = op;
					recQMFC2();
					return true;
				case 0x02: // CFC2 (M3.1) — native, memory-backed
					cpuRegs.code = op;
					recCFC2();
					return true;
				case 0x05: // QMTC2 (M3.3) — native, memory-backed
					cpuRegs.code = op;
					recQMTC2();
					return true;
				case 0x06: // CTC2 (M3.2) — native, memory-backed
					cpuRegs.code = op;
					recCTC2();
					return true;
				case 0x08:
					return false; // BC2F/BC2T/BC2FL/BC2TL — handled natively as a block-terminating
					              // branch in recRecompile (M4); never reached here in practice.
				default:
					// SPECIAL1/SPECIAL2 macro ops. All the VU ALU/transfer families emit natively
					// via the microVU0 single-op emitters (M5.1-M5.4). Faithful to x86 recCOP2_SPEC1:
					// emit the FINISH prologue — mVUFinishVU0 on EEINST_COP2_{SYNC,FINISH}_VU0, a
					// full finish (ALU ops never lazy-SYNC and never interlock) — then the native
					// op. mVUFinishVU0 commits no cycles (so the macro ops are excluded from
					// recOpNeedsCycleFlush and their cycles ride forward).
					//
					// The else branch is reached only by CALLMS/CALLMSR (M5.5), which stay on the
					// interpreter by design — x86 emits them via INTERPRETATE_COP2_FUNC, not a
					// native macro. The inline-interp path is faithful: the interpreter
					// (vu0ExecMicro) self-finishes any running VU0 and launches the microprogram,
					// reading VU state from the memory the macro emitters keep committed — at least
					// as strong as x86's iFlushCall(FLUSH_FREE_XMM | FLUSH_FREE_VU0). The matching
					// cycle commit (x86's scaleblockcycles_clear before recCall) is emitted in
					// recRecompile via recCop2IsCallms/recEmitCommitBlockCycles. (An unknown/illegal
					// COP2 SPECIAL op would also land here and harmlessly run the interpreter.)
					cpuRegs.code = op; // _Fs_/_Ft_/_X_Y_Z_W read microVU0.code = cpuRegs.code
					if (recVUMacroIsMode0(op))
					{
						if (g_pCurInstInfo->info & (EEINST_COP2_SYNC_VU0 | EEINST_COP2_FINISH_VU0))
						{
							recVUMacroEndRun();
							mVUFinishVU0();
						}
						recVUMacroEmitMode0(op);
						if (s_eeCompilingDelaySlot)
							recVUMacroEndRun();
					}
					else if (recCop2IsCallms(op))
					{
						recVUMacroEndRun();
						if ((op & 0x3Fu) == 0x38u)
						{
							armAsm->Mov(RWARG1, (op >> 6) & 0x7FFFu);
							armEmitCall(reinterpret_cast<const void*>(recHelperVCALLMS));
						}
						else
						{
							armEmitCall(reinterpret_cast<const void*>(recHelperVCALLMSR));
						}
					}
					else
					{
						recVUMacroEndRun();
						recEmitInterpInline(op); // unknown COP2 SPECIAL op
					}
					return true;
			}

		// COP2 quadword load/store (VF[rt] ↔ memory). Native (M3.4): the analysis-driven
		// SYNC/FINISH dispatch + the vtlb quad path, targeting VU0.VF[rt]. No COP2_Interlock
		// (faithful to microVU_Macro.inl). cpuRegs.code set for the _Rt_/_Rs_/_Imm_ macros.
		case OP_LQC2:
			cpuRegs.code = op;
			recLQC2(pc);
			return true;
		case OP_SQC2:
			cpuRegs.code = op;
			recSQC2(pc);
			return true;

		default: return false;
	}
}

// --------------------------------------------------------------------------------------
//  Branch / jump compilation (Phase 4.3)
// --------------------------------------------------------------------------------------
// Decode a control-flow opcode at branchpc and emit the matching Phase 4.1/4.2
// generator (which writes cpuRegs.pc and any link register). Returns true if a
// generator handled it. The compile-time target/fallthrough/link constants follow
// the interpreter's macros with _PC_ == branchpc + 4 (the delay-slot address):
//   J/JAL  target = (instr_index << 2) | ((branchpc + 4) & 0xF0000000)
//   branch target = (branchpc + 4) + (s16(imm) << 2)
//   fallthrough / link = branchpc + 8
// Likely branches, coprocessor branches, and traps return false (interpreter
// fallback handles them, including their delay-slot semantics).
static bool recEmitBranch(u32 op, u32 branchpc, int rs_host = -1, int rt_host = -1, bool write_taken_w15 = false, bool* out_wrote_taken = nullptr, bool write_pc = true)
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

	if (out_wrote_taken)
		*out_wrote_taken = false;

	switch (opcode)
	{
		case 0x02: armEmitJ(jtarget, write_pc); return true;
		case 0x03: armEmitJAL(jtarget, linkpc, write_pc); return true;
		case 0x04: armEmitBEQ(rs, rt, btarget, fallthrough, rs_host, rt_host, write_taken_w15, write_pc); if (out_wrote_taken) *out_wrote_taken = write_taken_w15; return true;
		case 0x05: armEmitBNE(rs, rt, btarget, fallthrough, rs_host, rt_host, write_taken_w15, write_pc); if (out_wrote_taken) *out_wrote_taken = write_taken_w15; return true;
		case 0x06: armEmitBLEZ(rs, btarget, fallthrough, rs_host, write_taken_w15, write_pc); if (out_wrote_taken) *out_wrote_taken = write_taken_w15; return true;
		case 0x07: armEmitBGTZ(rs, btarget, fallthrough, rs_host, write_taken_w15, write_pc); if (out_wrote_taken) *out_wrote_taken = write_taken_w15; return true;

		case 0x00: // SPECIAL: JR / JALR
			if (funct == 0x08) { armEmitJR(rs, rs_host, write_pc); return true; }
			if (funct == 0x09) { armEmitJALR(rd, rs, linkpc, rs_host, write_pc); return true; }
			return false;

		case 0x01: // REGIMM: BLTZ / BGEZ / BLTZAL / BGEZAL (rt selector)
			switch (rt)
			{
				case 0x00: armEmitBLTZ(rs, btarget, fallthrough, rs_host, write_taken_w15, write_pc); if (out_wrote_taken) *out_wrote_taken = write_taken_w15; return true;
				case 0x01: armEmitBGEZ(rs, btarget, fallthrough, rs_host, write_taken_w15, write_pc); if (out_wrote_taken) *out_wrote_taken = write_taken_w15; return true;
				case 0x10: armEmitBLTZAL(rs, btarget, fallthrough, linkpc, write_taken_w15, write_pc, rs_host); if (out_wrote_taken) *out_wrote_taken = write_taken_w15; return true;
				case 0x11: armEmitBGEZAL(rs, btarget, fallthrough, linkpc, write_taken_w15, write_pc, rs_host); if (out_wrote_taken) *out_wrote_taken = write_taken_w15; return true;
				default: return false; // likely (BLTZL/...) + traps
			}

		case 0x11: // COP1: BC1 branches live under rs==0x08 (BC); rt selects tf/likely.
			if (rs == 0x08)
			{
				if (rt == 0x00) { armEmitBC1F(btarget, fallthrough, write_taken_w15, write_pc); if (out_wrote_taken) *out_wrote_taken = write_taken_w15; return true; }  // BC1F
				if (rt == 0x01) { armEmitBC1T(btarget, fallthrough, write_taken_w15, write_pc); if (out_wrote_taken) *out_wrote_taken = write_taken_w15; return true; }  // BC1T
			}
			return false; // BC1FL/BC1TL (likely) + non-branch COP1 ops

		case 0x12: // COP2: BC2 branches live under rs==0x08 (BC); rt selects tf/likely.
			if (rs == 0x08)
			{
				if (rt == 0x00) { armEmitBC2F(btarget, fallthrough, write_taken_w15, write_pc); if (out_wrote_taken) *out_wrote_taken = write_taken_w15; return true; }  // BC2F
				if (rt == 0x01) { armEmitBC2T(btarget, fallthrough, write_taken_w15, write_pc); if (out_wrote_taken) *out_wrote_taken = write_taken_w15; return true; }  // BC2T
			}
			return false; // BC2FL/BC2TL (likely) + COP2 transfer/macro ops (straight-line)

		case 0x10: // COP0: BC0 branches live under rs==0x08 (BC); rt selects tf/likely.
			if (rs == 0x08)
			{
				if (rt == 0x00) { armEmitBC0F(btarget, fallthrough, write_taken_w15, write_pc); if (out_wrote_taken) *out_wrote_taken = write_taken_w15; return true; }  // BC0F
				if (rt == 0x01) { armEmitBC0T(btarget, fallthrough, write_taken_w15, write_pc); if (out_wrote_taken) *out_wrote_taken = write_taken_w15; return true; }  // BC0T
			}
			return false; // BC0FL/BC0TL (likely) + COP0 transfer/TLB/DI ops (handled elsewhere)

		default: return false;
	}
}

static void recConstApplyBranchLink(u32 op, u32 branchpc, RecGprConstState& state)
{
	const u32 opcode = op >> 26;
	const u32 rd = (op >> 11) & 0x1f;
	const u32 rt = (op >> 16) & 0x1f;
	const u32 funct = op & 0x3f;
	const u32 linkpc = branchpc + 8;

	if (opcode == 0x03) // JAL
		recConstSetKnown(state, 31, linkpc);
	else if (opcode == 0x00 && funct == 0x09) // JALR
		recConstSetKnown(state, rd, linkpc);
	else if (opcode == 0x01 && (rt == 0x10 || rt == 0x11)) // BLTZAL / BGEZAL
		recConstSetKnown(state, 31, linkpc);
}

static bool recConstGetBranchSource(const RecGprConstState& state, u32 reg, bool link_before_read, u32 linkpc, u64* value)
{
	if (link_before_read && reg == 31)
	{
		*value = linkpc;
		return true;
	}

	if (!state.known[reg])
		return false;

	*value = state.value[reg];
	return true;
}

// Return a compile-time known next PC for branches whose condition is unconditional or
// collapses through tracked constants. The branch generator still emits the normal PC
// write; this is only used by the block tail to skip the generic dispatcher lookup.
// Conditional branches (incl. the likely and BC0/BC1/BC2 forms, and BLTZAL/BGEZAL) whose
// condition is only known at run time but whose two successors are compile-time constants:
// the branch target and the fallthrough past the delay slot. Feeds the two-way block tail
// (recEmitEventTestAndDispatch). J/JAL are fully known (recGetKnownBranchTarget) and
// JR/JALR have a register target, so neither qualifies.
static bool recGetStaticBranchTargets(u32 op, u32 branchpc, u32* taken, u32* fall)
{
	const u32 opcode = op >> 26;
	const u32 rs = (op >> 21) & 0x1f;
	const u32 rt = (op >> 16) & 0x1f;
	bool conditional = false;
	switch (opcode)
	{
		case 0x04: case 0x05: case 0x06: case 0x07: // BEQ BNE BLEZ BGTZ
		case 0x14: case 0x15: case 0x16: case 0x17: // BEQL BNEL BLEZL BGTZL
			conditional = true;
			break;
		case 0x01: // REGIMM: BLTZ BGEZ BLTZL BGEZL BLTZAL BGEZAL
			conditional = (rt == 0x00 || rt == 0x01 || rt == 0x02 || rt == 0x03 || rt == 0x10 || rt == 0x11);
			break;
		case 0x10: case 0x11: case 0x12: // BC0x / BC1x / BC2x (F, T, FL, TL)
			conditional = (rs == 0x08 && rt <= 0x03);
			break;
		default:
			break;
	}
	if (!conditional)
		return false;
	*taken = (branchpc + 4) + (static_cast<u32>(static_cast<s32>(static_cast<s16>(op))) << 2);
	*fall = branchpc + 8;
	return *taken != *fall;
}

static bool recGetKnownBranchTarget(u32 op, u32 branchpc, const RecGprConstState& state, u32* target)
{
	const u32 opcode = op >> 26;
	const u32 rs = (op >> 21) & 0x1f;
	const u32 rt = (op >> 16) & 0x1f;

	const u32 delaypc = branchpc + 4;
	const u32 jtarget = ((op & 0x03ffffff) << 2) | (delaypc & 0xf0000000u);
	const u32 btarget = delaypc + (static_cast<u32>(static_cast<s32>(static_cast<s16>(op))) << 2);
	const u32 fallthrough = branchpc + 8;
	const u32 linkpc = branchpc + 8;
	u64 lhs = 0;
	u64 rhs = 0;

	switch (opcode)
	{
		case 0x02: // J
		case 0x03: // JAL
			*target = jtarget;
			return true;

		case 0x04: // BEQ
			if (recConstGetBranchSource(state, rs, false, linkpc, &lhs) &&
				recConstGetBranchSource(state, rt, false, linkpc, &rhs))
			{
				*target = (lhs == rhs) ? btarget : fallthrough;
				return true;
			}
			return false;

		case 0x05: // BNE
			if (recConstGetBranchSource(state, rs, false, linkpc, &lhs) &&
				recConstGetBranchSource(state, rt, false, linkpc, &rhs))
			{
				*target = (lhs != rhs) ? btarget : fallthrough;
				return true;
			}
			return false;

		case 0x06: // BLEZ
			if (recConstGetBranchSource(state, rs, false, linkpc, &lhs))
			{
				*target = (static_cast<s64>(lhs) <= 0) ? btarget : fallthrough;
				return true;
			}
			return false;

		case 0x07: // BGTZ
			if (recConstGetBranchSource(state, rs, false, linkpc, &lhs))
			{
				*target = (static_cast<s64>(lhs) > 0) ? btarget : fallthrough;
				return true;
			}
			return false;

		case 0x01: // REGIMM
			switch (rt)
			{
				case 0x00: // BLTZ
				case 0x10: // BLTZAL
					if (!recConstGetBranchSource(state, rs, rt == 0x10, linkpc, &lhs))
						return false;
					*target = (static_cast<s64>(lhs) < 0) ? btarget : fallthrough;
					return true;
				case 0x01: // BGEZ
				case 0x11: // BGEZAL
					if (!recConstGetBranchSource(state, rs, rt == 0x11, linkpc, &lhs))
						return false;
					*target = (static_cast<s64>(lhs) >= 0) ? btarget : fallthrough;
					return true;
				default:
					return false;
			}

		default:
			return false;
	}
}

// Is this opcode a control-flow op we have a generator for? (Used to detect the
// block-terminating branch; everything else is either straight-line codegen or an
// interpreter fallback.)
static bool recIsHandledBranch(u32 op)
{
	const u32 opcode = op >> 26;
	const u32 funct = op & 0x3f;
	const u32 rs = (op >> 21) & 0x1f;
	const u32 rt = (op >> 16) & 0x1f;
	switch (opcode)
	{
		case 0x02: case 0x03: case 0x04: case 0x05: case 0x06: case 0x07:
			return true;
		case 0x00:
			return funct == 0x08 || funct == 0x09;
		case 0x01:
			return rt == 0x00 || rt == 0x01 || rt == 0x10 || rt == 0x11;
		case 0x11: // COP1: only BC1F/BC1T (rs==BC, rt 0/1); all other COP1 ops are straight-line.
			return rs == 0x08 && (rt == 0x00 || rt == 0x01);
		case 0x12: // COP2: only BC2F/BC2T (rs==BC, rt 0/1); all other COP2 ops are straight-line/macro.
			return rs == 0x08 && (rt == 0x00 || rt == 0x01);
		case 0x10: // COP0: only BC0F/BC0T (rs==BC, rt 0/1); MFC0/MTC0/TLB/DI handled elsewhere.
			return rs == 0x08 && (rt == 0x00 || rt == 0x01);
		default:
			return false;
	}
}

// Branch-likely forms (delay slot nullified when not taken). These get native
// codegen via armEmitBranchLikelyTest + a conditional skip over the delay-slot
// code in recRecompile; previously every one forced an interpreter single-step
// block (a C call + full dispatcher round-trip per execution).
static bool recIsLikelyBranch(u32 op)
{
	const u32 opcode = op >> 26;
	const u32 rs = (op >> 21) & 0x1f;
	const u32 rt = (op >> 16) & 0x1f;
	switch (opcode)
	{
		case 0x14: // BEQL
		case 0x15: // BNEL
		case 0x16: // BLEZL
		case 0x17: // BGTZL
			return true;
		case 0x01: // REGIMM: BLTZL / BGEZL
			return rt == 0x02 || rt == 0x03;
		case 0x11: // COP1: BC1FL / BC1TL
			return rs == 0x08 && (rt == 0x02 || rt == 0x03);
		case 0x12: // COP2: BC2FL / BC2TL
			return rs == 0x08 && (rt == 0x02 || rt == 0x03);
		case 0x10: // COP0: BC0FL / BC0TL
			return rs == 0x08 && (rt == 0x02 || rt == 0x03);
		default:
			return false;
	}
}

// COP0 DI (disable interrupts): COP0, CO (rs==0x10), funct 0x39.
static bool recIsCop0DI(u32 op)
{
	return (op >> 26) == 0x10 && ((op >> 21) & 0x1f) == 0x10 && (op & 0x3f) == 0x39;
}

// Ops the x86 rec routes through recBranchCall (iCOP0.cpp), which sets
// cpuRegs.nextEventCycle = cpuRegs.cycle so that _cpuEventTest_Shared is FORCED to run
// immediately after the op — not merely "if an event happens to be due". These are the
// interrupt-flow COP0 ops: ERET (CO funct 0x18, return-from-exception, clears EXL) and
// EI (CO funct 0x38, re-enable interrupts, sets Status.EIE). Both can make a previously
// masked INTC/DMAC interrupt (e.g. a completed GIF/VIF DMA or VBlank) deliverable, and
// the game expects it serviced at once. Without the force, this rec would defer delivery
// to the next naturally-scheduled event-test, running the next interrupt handler late and
// throwing EE-vs-GS timing off (misplaced textures — the symptom that motivated this).
// DI is excluded on purpose: x86's recDI does NOT branch (disabling needs no prompt
// service), and it is already emitted natively here via recIsCop0DI/recEmitCop0DI.
static bool recIsForcedEventTestOp(u32 op)
{
	if ((op >> 26) != 0x10 || ((op >> 21) & 0x1f) != 0x10)
		return false;
	const u32 funct = op & 0x3f;
	return funct == 0x18 /* ERET */ || funct == 0x38 /* EI */;
}

// True for MFC0/MTC0 of the Count (rd 9) or PERF (rd 25) registers — the COP0 ops the EE
// rec otherwise single-steps (recTranslateOpOptimized returns false for them) because
// they read a live cpuRegs.cycle this rec only flushes at the block tail. Games busy-poll
// Count for timing, so the single-step path can dominate EE (Jackie Chan Adventures: ~80%
// of EE fallbacks). recRecompile handles these by committing the block's accumulated cycles
// before an INLINE interp call (so the read is live), instead of the expensive single-step.
// Per-op commit also fixes the historic "two MFC0 Count in one block read the same stale
// value -> games lock up" hazard: each read now advances cpuRegs.cycle. Excludes BC0 / ERET
// / EI / DI / WAIT, which still single-step / block-terminate (they write PC or gate IRQs).
static bool recCop0NeedsLiveCycle(u32 op)
{
	if ((op >> 26) != 0x10)
		return false; // COP0
	const u32 rs = (op >> 21) & 0x1f;
	if (rs != 0x00 && rs != 0x04)
		return false; // MFC0 / MTC0 only (BC0 rs==0x08 + C0 rs==0x10 keep their paths)
	const u32 rd = (op >> 11) & 0x1f;
	return (rd == 9 || rd == 25); // Count / PERF
}

// MIPS trap ops: SPECIAL T{GE,GEU,LT,LTU,EQ,NE} (funct 0x30-0x34,0x36) and REGIMM
// T{GE,GEU,LT,LTU,EQ,NE}I (rt 0x08-0x0C,0x0E). Emitted natively (block-conditional)
// in recRecompile — see recEmitTrapCompareIfTrap.
static bool recIsTrap(u32 op)
{
	const u32 opcode = op >> 26;
	if (opcode == 0x00)
	{
		const u32 funct = op & 0x3f;
		return funct == 0x30 || funct == 0x31 || funct == 0x32 ||
		       funct == 0x33 || funct == 0x34 || funct == 0x36;
	}
	if (opcode == 0x01)
	{
		const u32 rt = (op >> 16) & 0x1f;
		return rt == 0x08 || rt == 0x09 || rt == 0x0A ||
		       rt == 0x0B || rt == 0x0C || rt == 0x0E;
	}
	return false;
}

// Can `op` be safely emitted inline as DI's one-instruction-delayed slot? The x86
// recDI compiles whatever follows DI before applying the interrupt-disable; on this
// rec the delayed op is emitted straight-line via recEmitOp (native, else inline
// interpreter), so it must be an op that is correct to splice mid-block in program
// order. That excludes control-flow / PC-writing / interrupt-gating / exception-
// raising / cycle-sensitive ops, for which we instead end the block at DI and let it
// single-step (DI then applies immediately — an accepted corner; a benign straight-
// line op is what virtually always follows a DI). Branches are caught by the
// recIsHandledBranch / recIsLikelyBranch checks the caller already does.
static bool recCop0DelayOpUnsafe(u32 op)
{
	const u32 opcode = op >> 26;
	const u32 funct = op & 0x3f;
	const u32 rs = (op >> 21) & 0x1f;
	const u32 rt = (op >> 16) & 0x1f;
	const u32 rd = (op >> 11) & 0x1f;
	switch (opcode)
	{
		case 0x00: // SPECIAL: SYSCALL / BREAK / traps (JR/JALR already caught as branches)
			return funct == 0x0C || funct == 0x0D || (funct >= 0x30 && funct <= 0x37);
		case 0x01: // REGIMM traps: TGEI/TGEIU/TLTI/TLTIU/TEQI/TNEI (rt 0x08-0x0F)
			return rt >= 0x08 && rt <= 0x0F;
		case 0x10: // COP0: BC0 (rs 0x08); CO ERET/EI/DI/WAIT; cycle-sensitive Count/PERF
			if (rs == 0x08)
				return true;
			if (rs == 0x10) // CO
				return funct == 0x18 || funct == 0x38 || funct == 0x39 || funct == 0x20;
			if ((rs == 0x00 || rs == 0x04) && (rd == 9 || rd == 25))
				return true;
			return false;
		case 0x12: // COP2 / VU0 macro — keep off the inline delay path
		case 0x36: // LQC2 — VU0-syncing
		case 0x3E: // SQC2 — VU0-syncing
			return true;
		default:
			return false;
	}
}

// --------------------------------------------------------------------------------------
//  Wait-loop (idle-loop) detection
// --------------------------------------------------------------------------------------
// A block that ends with a branch back to its own start and whose body carries NO
// register state between iterations (every written GPR derives only from memory
// loads / constants / regs not written in the loop) is a poll loop: its condition
// can only change through an external event (interrupt, DMA, MTVU). Spinning it
// one tiny block at a time until cpuRegs.nextEventCycle burns a full host core —
// the classic EE-at-99% heat case. For such blocks the dispatch tail bumps
// cpuRegs.cycle up to nextEventCycle when the branch was taken, so the next event
// fires after one iteration instead of millions. This mirrors the x86 rec's
// WaitLoop speedhack semantics; conditional loops are gated behind
// EmuConfig.Speedhacks.WaitLoop (default on), unconditional self-loops (which can
// ONLY exit via an event, making the skip exact) are always optimized.
//
// The dataflow check walks the body+delay ops in program order: an op may only
// read a register that is (a) never written in the loop, (b) $zero, or (c) already
// (re)defined earlier in this iteration from allowed sources. A loop-carried
// counter (`addiu t0,t0,-1`) reads its own previous-iteration value and is
// rejected, so calibration/delay loops keep their exact iteration counts.
static constexpr u32 REC_WAITLOOP_MAX_OPS = 8;

// Decode the GPRs an allowed op reads/writes. Returns false if the op is not in
// the allowed (side-effect-free, natively compiled) set.
static bool recWaitLoopClassifyOp(u32 op, u32* reads, u32* writes)
{
	const u32 opcode = op >> 26;
	const u32 rs = (op >> 21) & 0x1f;
	const u32 rt = (op >> 16) & 0x1f;
	const u32 rd = (op >> 11) & 0x1f;
	const u32 funct = op & 0x3f;

	*reads = 0;
	*writes = 0;

	if (op == 0) // NOP
		return true;

	switch (opcode)
	{
		case 0x00: // SPECIAL: pure ALU/shift/select subset only
			switch (funct)
			{
				case 0x00: case 0x02: case 0x03: // SLL/SRL/SRA
				case 0x38: case 0x3A: case 0x3B: // DSLL/DSRL/DSRA
				case 0x3C: case 0x3E: case 0x3F: // DSLL32/DSRL32/DSRA32
					*reads = (1u << rt);
					*writes = (1u << rd);
					return true;
				case 0x04: case 0x06: case 0x07: // SLLV/SRLV/SRAV
				case 0x14: case 0x16: case 0x17: // DSLLV/DSRLV/DSRAV
					*reads = (1u << rt) | (1u << rs);
					*writes = (1u << rd);
					return true;
				case 0x20: case 0x21: case 0x22: case 0x23: // ADD/ADDU/SUB/SUBU
				case 0x24: case 0x25: case 0x26: case 0x27: // AND/OR/XOR/NOR
				case 0x2A: case 0x2B:                       // SLT/SLTU
				case 0x2C: case 0x2D: case 0x2E: case 0x2F: // DADD/DADDU/DSUB/DSUBU
					*reads = (1u << rs) | (1u << rt);
					*writes = (1u << rd);
					return true;
				case 0x0A: case 0x0B: // MOVZ/MOVN (rd is read AND written)
					*reads = (1u << rs) | (1u << rt) | (1u << rd);
					*writes = (1u << rd);
					return true;
				default:
					return false;
			}

		case 0x08: case 0x09: case 0x0A: case 0x0B: // ADDI/ADDIU/SLTI/SLTIU
		case 0x0C: case 0x0D: case 0x0E:            // ANDI/ORI/XORI
		case 0x18: case 0x19:                       // DADDI/DADDIU
			*reads = (1u << rs);
			*writes = (1u << rt);
			return true;

		case 0x0F: // LUI (pure constant)
			*writes = (1u << rt);
			return true;

		case OP_LB: case OP_LBU: case OP_LH: case OP_LHU:
		case OP_LW: case OP_LWU: case OP_LD: // scalar loads: rt = mem[rs+imm]
			*reads = (1u << rs);
			*writes = (1u << rt);
			return true;

		default:
			return false;
	}
}

// Run the dataflow check over the loop body (+ branch sources + delay slot).
// `ops` are the straight-line body ops in order; `branch_reads` the GPRs the
// branch condition reads; `delay_op` the delay-slot instruction. Program order
// per iteration is: body ops, branch condition read, delay slot.
static bool recWaitLoopBodyIsPure(const u32* ops, u32 num_ops, u32 branch_reads, u32 delay_op)
{
	// +1 slot for the delay op.
	u32 op_reads[REC_WAITLOOP_MAX_OPS + 1];
	u32 op_writes[REC_WAITLOOP_MAX_OPS + 1];

	for (u32 i = 0; i < num_ops; i++)
	{
		if (!recWaitLoopClassifyOp(ops[i], &op_reads[i], &op_writes[i]))
			return false;
	}
	if (!recWaitLoopClassifyOp(delay_op, &op_reads[num_ops], &op_writes[num_ops]))
		return false;

	// All registers written anywhere in the loop (delay slot included — it runs
	// before the next iteration's body). $zero writes are discarded by codegen.
	u32 written = 0;
	for (u32 i = 0; i <= num_ops; i++)
		written |= op_writes[i] & ~1u;

	// Program-order scan: reading a written-in-loop register before it has been
	// redefined this iteration means loop-carried state (e.g. a decrementing
	// counter) -> reject.
	u32 defined = 0;
	for (u32 i = 0; i < num_ops; i++)
	{
		if (((op_reads[i] & ~1u) & written & ~defined) != 0)
			return false;
		defined |= op_writes[i] & ~1u;
	}
	// Branch condition reads happen after the body...
	if (((branch_reads & ~1u) & written & ~defined) != 0)
		return false;
	// ...and the delay slot runs last.
	if (((op_reads[num_ops] & ~1u) & written & ~defined) != 0)
		return false;

	return true;
}

// GPRs a handled branch op's condition reads.
static u32 recBranchConditionReads(u32 op)
{
	const u32 opcode = op >> 26;
	const u32 rs = (op >> 21) & 0x1f;
	const u32 rt = (op >> 16) & 0x1f;
	switch (opcode)
	{
		case 0x02: return 0;                          // J
		case 0x04: case 0x05: return (1u << rs) | (1u << rt); // BEQ/BNE
		case 0x06: case 0x07: return (1u << rs);      // BLEZ/BGTZ
		case 0x01: // REGIMM: BLTZ/BGEZ only — the AL forms write a link register.
			return (rt == 0x00 || rt == 0x01) ? (1u << rs) : 0xffffffffu;
		case 0x10: // COP0: BC0F/BC0T read CPCOND0 (DMAC STAT/PCR), not GPRs -> 0 GPR reads.
			// Lets the DMA-wait spin qualify as a wait-loop so the existing fast-forward
			// idle-skips it (the big win). CPCOND0 flips only at event-scheduled DMA
			// completion, so the skip lands exactly at the next event. Gated by the
			// WaitLoop speedhack (BC0 is left conditional in recBranchIsUnconditional).
			return (rs == 0x08 && (rt == 0x00 || rt == 0x01)) ? 0u : 0xffffffffu;
		default: return 0xffffffffu;                  // anything else: not a candidate
	}
}

// Is this branch unconditionally taken (compile-time)? Such a self-loop can only
// exit via an event, so skipping its cycles is exact, not a speedhack.
static bool recBranchIsUnconditional(u32 op)
{
	const u32 opcode = op >> 26;
	const u32 rs = (op >> 21) & 0x1f;
	const u32 rt = (op >> 16) & 0x1f;
	switch (opcode)
	{
		case 0x02: return true;                       // J
		case 0x04: return rs == rt;                   // BEQ r,r
		case 0x06: return rs == 0;                    // BLEZ $zero
		case 0x01: return rt == 0x01 && rs == 0;      // BGEZ $zero
		default: return false;
	}
}

// Emit cpuRegs.code = op, then call the interpreter's handler for `op`. Used for a
// delay-slot instruction the straight-line generators can't handle. Does NOT touch
// cpuRegs.pc (the branch generator already committed the next PC, and a normal
// delay-slot op never writes PC). RESTATEPTR(x19) is callee-saved across the call.
static bool Armee2EeProfEnabled()
{
	static const bool enabled = (std::getenv("ARMEE2_EE_PROF") != nullptr);
	return enabled;
}

static u64 Armee2EeThreadNs()
{
	struct timespec ts;
	clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
	return static_cast<u64>(ts.tv_sec) * 1000000000ull + static_cast<u64>(ts.tv_nsec);
}

static u64 s_prof_ee_recomp_ns = 0, s_prof_ee_recomp_cnt = 0;
static u64 s_prof_ee_interp1_cnt = 0, s_prof_ee_interpin_cnt = 0;
static u64 s_prof_ee_last_ns = 0;
static u32 s_prof_ee_poll_div = 0;

struct ProfOpSlot { u32 key; u64 count; };
static ProfOpSlot s_prof_interpin_ops[32];
static ProfOpSlot s_prof_interp1_ops[32];

static void Armee2ProfBumpOp(ProfOpSlot* tbl, u32 key)
{
	for (int i = 0; i < 32; i++)
	{
		if (tbl[i].key == key)
		{
			tbl[i].count++;
			return;
		}
		if (tbl[i].count == 0)
		{
			tbl[i].key = key;
			tbl[i].count = 1;
			return;
		}
	}
	tbl[31].count++;
}

static u32 Armee2ProfOpKey(u32 op)
{
	const u32 opc = op >> 26;
	if (opc == 0x00) return (opc << 24) | (op & 0x3f);             // SPECIAL: funct
	if (opc == 0x01) return (opc << 24) | ((op >> 16) & 0x1f);     // REGIMM: rt
	if (opc == 0x10) return (opc << 24) | (((op >> 21) & 0x1f) << 8) | (((op >> 11) & 0x1f) << 16) | (op & 0x3f); // COP0: rd,rs,funct
	if (opc == 0x11) return (opc << 24) | (((op >> 21) & 0x1f) << 8) | (op & 0x3f); // COP1: rs,funct
	if (opc == 0x12) return (opc << 24) | (((op >> 21) & 0x1f) << 8) | (op & 0x3f); // COP2: rs,funct
	if (opc == 0x1C) return (opc << 24) | (((op >> 6) & 0x1f) << 8) | (op & 0x3f);  // MMI: sa,funct
	return opc << 24;
}

static void Armee2ProfDumpTable(const char* name, ProfOpSlot* tbl)
{
	std::fprintf(stderr, "  %s:", name);
	for (int i = 0; i < 32; i++)
	{
		if (tbl[i].count == 0) break;
		std::fprintf(stderr, " %08x=%" PRIu64, tbl[i].key, tbl[i].count);
		tbl[i].key = 0;
		tbl[i].count = 0;
	}
	std::fprintf(stderr, "\n");
}

static void Armee2EeProfFlushIfDue(bool force_time)
{
	if (!force_time && ((++s_prof_ee_poll_div & 0x3fffu) != 0))
		return;
	const u64 now = Armee2EeThreadNs();
	if (s_prof_ee_last_ns == 0)
	{
		s_prof_ee_last_ns = now;
		return;
	}
	if ((now - s_prof_ee_last_ns) >= 1000000000ull)
	{
		std::fprintf(stderr,
			"[PROF EE] recomp=%.2fms (%" PRIu64 " blk) interp1=%" PRIu64 " interpin=%" PRIu64 "\n",
			s_prof_ee_recomp_ns * 1e-6, s_prof_ee_recomp_cnt,
			s_prof_ee_interp1_cnt, s_prof_ee_interpin_cnt);
		if (s_prof_ee_interp1_cnt) Armee2ProfDumpTable("i1", s_prof_interp1_ops);
		if (s_prof_ee_interpin_cnt) Armee2ProfDumpTable("ii", s_prof_interpin_ops);
		s_prof_ee_recomp_ns = s_prof_ee_recomp_cnt = 0;
		s_prof_ee_interp1_cnt = s_prof_ee_interpin_cnt = 0;
		s_prof_ee_last_ns = now;
	}
}

static void Armee2EeProfBumpOp(u64 is_inline, u32 key)
{
	if (is_inline)
	{
		s_prof_ee_interpin_cnt++;
		Armee2ProfBumpOp(s_prof_interpin_ops, key);
	}
	else
	{
		s_prof_ee_interp1_cnt++;
		Armee2ProfBumpOp(s_prof_interp1_ops, key);
	}
	Armee2EeProfFlushIfDue(false);
}

static void recEmitInterpInline(u32 op)
{
	if (Armee2EeProfEnabled())
	{
		armAsm->Mov(RXARG1, 1);
		armAsm->Mov(RWARG2, Armee2ProfOpKey(op));
		armEmitCall(reinterpret_cast<const void*>(Armee2EeProfBumpOp));
	}
	armAsm->Mov(RSCRATCHADDR.W(), op);
	armAsm->Str(RSCRATCHADDR.W(), a64::MemOperand(RESTATEPTR, EE_CODE_OFFSET));
	armEmitCall(reinterpret_cast<const void*>(R5900::GetInstruction(op).interpret));
}

// COP0 DI — clear Status.EIE (disable interrupts) under the same condition as
// Interpreter::COP0::DI and the x86 recDI (iCOP0.cpp): only when the CPU is in a
// privileged context, i.e. (Status & (EXL|ERL|EDI)) != 0  ||  Status.KSU == 0.
// This emits just the "DI takes effect" status update; the one-instruction delay
// the x86 rec applies (recompileNextInstruction before this) is reproduced by the
// caller in recRecompile, which emits the following guest instruction first.
//
// Emitted with only encodable logical immediates so VIXL never needs a scratch
// register, and the status word is held in RSCRATCHADDR.W() (x17, removed from the
// VIXL scratch pool in armStartBlock) — so it cannot be clobbered by an implicit
// VIXL temp. Touches only cpuRegs.CP0.n.Status (no guest GPRs), so it is safe to
// splice into the middle of a block after the delayed instruction.
static void recEmitCop0DI()
{
	const a64::Register status = RSCRATCHADDR.W();
	armAsm->Ldr(status, a64::MemOperand(RESTATEPTR, EE_COP0_STATUS_OFFSET));

	a64::Label do_clear, done;
	armAsm->Tst(status, 0x6);      // EXL | ERL set -> privileged, clear EIE
	armAsm->B(&do_clear, a64::ne);
	armAsm->Tst(status, 0x20000);  // EDI set -> clear EIE
	armAsm->B(&do_clear, a64::ne);
	armAsm->Tst(status, 0x18);     // KSU: non-zero == user/supervisor -> leave EIE
	armAsm->B(&done, a64::ne);
	armAsm->Bind(&do_clear);
	armAsm->Bic(status, status, 0x10000); // EIE
	armAsm->Str(status, a64::MemOperand(RESTATEPTR, EE_COP0_STATUS_OFFSET));
	armAsm->Bind(&done);
}

// Compile one straight-line or delay-slot instruction: const-folded/native generator
// if we have one, otherwise an inline interpreter call.
// Block cycles accumulated up to and including the current COP2/LQC2/SQC2 op, stashed by the
// emit loop (recRecompile) for the op's handler to hand to the M2 sync helpers. The faithful
// analog of x86's s_nBlockCycles fed to scaleblockcycles_clear(): the helpers commit it to
// cpuRegs.cycle only on a real SYNC (mVUSyncVU0 / the COP2_Interlock SYNC branch), and the emit
// loop clears the accumulator only then. FINISH-only / no-sync ops leave the cycles in the
// accumulator so they ride forward and survive _vu0FinishMicro's cpuRegs.cycle = VU0.cycle
// collapse (a pre-commit, as the old unconditional pre-flush did, would be lost there).
static u32 s_cop2RawCycles = 0;

static void recEmitOp(u32 op, RecGprConstState& const_state, RecGprCacheState& cache_state, u32 pc)
{
	// Used only for branch delay slots, which the main emit loop's COP2 cycle stash does not
	// reach. A COP2/LQC2/SQC2 op here would otherwise read a stale s_cop2RawCycles; zero it so
	// its sync helper commits nothing (the block ends right after the delay slot, so the block
	// tail commits the accumulated cycles for accounting). The VU catch-up still reads the
	// current cpuRegs.cycle. Harmless for non-COP2 ops (they ignore it).
	s_cop2RawCycles = 0;
	s_last_quad_kind = 0;
	s_last_quad_reg = 0;
	// recEmitOp compiles branch delay slots (and the DI-delayed op): disable LDL/LDR·SDL/SDR
	// pair fusion here — the peeked partner at pc+4 is not the executed-next instruction.
	s_eeCompilingDelaySlot = true;
	if (!recTranslateOpOptimized(op, const_state, cache_state, pc))
		recEmitInterpInline(op);
	s_eeCompilingDelaySlot = false;
}

// cpuRegs.pc = imm (block fallthrough / early-exit target).
static void recEmitWritePc(u32 pc)
{
	armAsm->Mov(RSCRATCHADDR.W(), pc);
	armAsm->Str(RSCRATCHADDR.W(), a64::MemOperand(RESTATEPTR, EE_PC_OFFSET));
}

// Tail-dispatch to a compile-time-known next PC. This deliberately stays an
// *indirect* jump through the block's recLUT slot rather than a direct B to the
// target block: the slot is the single point recClear/dyna_block_discard rewrite on
// SMC invalidation, so a stale block can never be entered through here. Emitting a
// direct block->block branch would require backpatching every inbound link on
// invalidation (x86-style linked-list per block) — do NOT change this to a direct
// jump without implementing that. The cost is only adrp+add+ldr+br, and the slot
// load is a same-cacheline hit in steady state.
extern std::atomic<bool> g_armee2_fast_fpu;

static bool recDelayOpCannotRedirectPc(u32 op, u32 delay_pc)
{
	if (op == 0)
		return true; // NOP
	const u32 opcode = op >> 26;
	switch (opcode)
	{
		case 0x08: case 0x09: case 0x0A: case 0x0B: // ADDI ADDIU SLTI SLTIU
		case 0x0C: case 0x0D: case 0x0E: case 0x0F: // ANDI ORI XORI LUI
		case 0x18: case 0x19:                       // DADDI DADDIU
			return true;
		case 0x00: // SPECIAL integer ALU/shift/move/muldiv/SYNC/MFSA/MTSA (no JR/JALR/SYSCALL/BREAK/traps)
		{
			const u32 funct = op & 0x3f;
			return (funct <= 0x07 && funct != 0x01) ||
				funct == 0x0A || funct == 0x0B || funct == 0x0F || // MOVZ, MOVN, SYNC
				(funct >= 0x10 && funct <= 0x13) ||
				(funct >= 0x18 && funct <= 0x1B) ||
				(funct >= 0x20 && funct <= 0x2F) ||
				funct == 0x28 || funct == 0x29 || // MFSA, MTSA
				funct == 0x38 || (funct >= 0x3A && funct <= 0x3F);
		}
		case 0x01: // REGIMM: MTSAB (0x18) / MTSAH (0x19) are native, zero-call, zero-w15
		{
			const u32 rt = (op >> 16) & 0x1f;
			return rt == 0x18 || rt == 0x19;
		}
		case 0x2F: case 0x33: // CACHE, PREF (no-ops)
			return true;
		case 0x1E: case 0x1F: // LQ, SQ
		case 0x20: case 0x21: case 0x22: case 0x23: case 0x24: case 0x25: case 0x26: case 0x27: // LB, LH, LWL, LW, LBU, LHU, LWR, LWU
		case 0x28: case 0x29: case 0x2B: // SB, SH, SW
		case 0x31: case 0x39: // LWC1, SWC1
		case 0x37: case 0x3F: // LD, SD
			// Aligned scalar/quad loads & stores (NOT unaligned LWL/LWR/LDL/LDR/SWL/SWR/SDL/SDR,
			// which use w15 in aR5900LoadStore.cpp). Safe only when backpatch fastmem is active
			// at this PC because RecStubs.cpp preserves x15 across backpatch/fault calls.
			return recUseBackpatchFastmem(delay_pc);
		case 0x11: // COP1 pure fast-FPU ops (zero C++ calls, never touch w15)
		{
			if (!g_armee2_fast_fpu.load(std::memory_order_relaxed))
				return false;
			const u32 rs = (op >> 21) & 0x1f;
			const u32 funct = op & 0x3f;
			if (rs == 0x00 || rs == 0x04)
				return true; // MFC1, MTC1
			if (rs == 0x14)
				return funct == 0x20; // CVT_S
			if (rs == 0x10)
			{
				switch (funct)
				{
					case 0x00: case 0x01: case 0x02: case 0x03: case 0x04:
					case 0x05: case 0x06: case 0x07: case 0x16: case 0x18:
					case 0x19: case 0x1A: case 0x1C: case 0x1D: case 0x1E:
					case 0x1F: case 0x24: case 0x28: case 0x29: case 0x30:
					case 0x32: case 0x34: case 0x36:
						return true;
					default:
						return false;
				}
			}
			return false;
		}
		case 0x1C: // Native MMI ops (zero C++ calls, never touch w15)
		{
			const u32 funct = op & 0x3f;
			switch (funct)
			{
				case 0x00: case 0x01: case 0x04:
				case 0x10: case 0x11: case 0x12: case 0x13:
				case 0x18: case 0x19: case 0x1A: case 0x1B:
				case 0x30: case 0x31: case 0x34: case 0x36:
				case 0x37: case 0x3C: case 0x3E: case 0x3F:
					return true;
				default:
					return false;
			}
		}
		default:
			return false;
	}
}

struct RecPendingFallback
{
	u32 pc = 0;
	u8* site = nullptr;
	a64::Label label;
};

static void recEmitDispatchToKnownPc(u32 pc, RecPendingFallback* fallbacks = nullptr, u32* num_fallbacks = nullptr)
{
	if (recBlockLinkEnabled() && fallbacks && num_fallbacks && *num_fallbacks < 16)
	{
		RecPendingFallback& fb = fallbacks[(*num_fallbacks)++];
		fb.pc = pc;
		fb.site = armGetCurrentCodePointer();
		armAsm->B(&fb.label);
		if (armGetCurrentCodePointer() - fb.site == 4)
			return;
		// Unexpected veneer/literal expansion: undo fallback registration and emit inline.
		(*num_fallbacks)--;
	}
	armMoveAddressToReg(RXARG3, recPtrToBlock(pc));
	armAsm->Ldr(RXARG3, a64::MemOperand(RXARG3));
	armAsm->Br(RXARG3);
}

static void recEmitPendingFallbacks(RecPendingFallback* fallbacks, u32 num_fallbacks)
{
	for (u32 i = 0; i < num_fallbacks; i++)
	{
		RecPendingFallback& fb = fallbacks[i];
		armAsm->Bind(&fb.label);
		u8* const fallback_addr = armGetCurrentCodePointer();
		// Compact stub: pass fb.pc directly in RWARG1 to DispatcherRegDirect, which stores
		// cpuRegs.pc only on the cold JITCompile / UnmappedRecLUTPage path.
		armAsm->Mov(RWARG1, fb.pc);
		armEmitJmp(DispatcherRegDirect);
		s_pendingLinks.push_back({fb.pc, fb.site, fallback_addr});
	}
}

// EE cycle scaling — mirrors iR5900.cpp scaleblockcycles_calculation() so block
// timing matches the x86 rec / interpreter for a given EECycleRate.
static u32 recScaleBlockCycles(u32 raw)
{
	const bool lowcycles = (raw <= 40);
	const s8 cyclerate = EmuConfig.Speedhacks.EECycleRate;
	u32 scale_cycles;

	if (cyclerate == 0 || lowcycles || cyclerate < -99 || cyclerate > 3)
		scale_cycles = raw >> 3;
	else if (cyclerate > 1)
		scale_cycles = raw >> (2 + cyclerate);
	else if (cyclerate == 1)
		scale_cycles = static_cast<u32>((raw >> 3) / 1.3f);
	else if (cyclerate == -1)
		scale_cycles = (raw <= 80 || raw > 168 ? 5 : 7) * raw / 32;
	else
		scale_cycles = ((5 + (-2 * (cyclerate + 1))) * raw) >> 5;

	return (scale_cycles < 1) ? 1 : scale_cycles;
}

// Commit the block's accumulated (scaled) cycles to cpuRegs.cycle, mirroring x86's
// scaleblockcycles_clear() add. Used by the CALLMS/CALLMSR path: x86's INTERPRETATE_COP2_FUNC
// does `cpuRegs.cycle += scaleblockcycles_clear()` immediately before calling the interpreter,
// so the VU0 microprogram it launches (vu0ExecMicro sets VU0.cycle = cpuRegs.cycle) starts at
// the correct EE time. This is the same commit emitted inside mVUSyncVU0, minus the VU0
// catch-up — a LAUNCH (unlike a FINISH) does not collapse cpuRegs.cycle, so the cycles must be
// committed here rather than ridden forward. RXVIXLSCRATCH (x16) is dead between ops.
static void recEmitCommitBlockCycles(u32 raw)
{
	if (raw == 0)
		return;
	armAsm->Ldr(RXVIXLSCRATCH, a64::MemOperand(RESTATEPTR, EE_CYCLE_OFFSET));
	armAsm->Add(RXVIXLSCRATCH, RXVIXLSCRATCH, recScaleBlockCycles(raw));
	armAsm->Str(RXVIXLSCRATCH, a64::MemOperand(RESTATEPTR, EE_CYCLE_OFFSET));
}

// --------------------------------------------------------------------------------------
//  MIPS trap opcodes — native codegen (block-conditional). The interpreter trap funcs
//  (R5900OpcodeImpl.cpp) compute "if (cond) trap()", and trap() does cpuRegs.pc -= 4 then
//  cpuException(0x34) which redirects pc to the exception vector. The recompiler can't
//  continue straight-line through a taken trap, so this mirrors x86's recBranchCall
//  treatment (block-terminating) — but only on the rare TAKEN path: we emit a native
//  64-bit compare and branch OVER the raise block when the trap is NOT taken (the common
//  case stays in-block, no dispatch). On the taken path we run the interpreter op (which
//  raises), commit the block's cycles, and tail into DispatcherEvent to service events and
//  re-dispatch from the new pc. The caller has already flushed+killed the GPR cache (so
//  memory is authoritative for both the compare and the interpreter), exactly like a
//  branch. RSCRATCHADDR(x17)=lhs, RXVIXLSCRATCH(x16)=rhs — dead scratch between ops; both
//  are consumed by the Cmp before the raise block (which reuses x17) runs.
//
//  The skip condition passed in is the INVERSE of the interpreter's trap-if test:
//   TGE/TGEI rs>=rt  -> skip lt   TGEU/TGEIU rs>=rt(u) -> skip lo
//   TLT/TLTI rs<rt   -> skip ge   TLTU/TLTIU rs<rt(u)  -> skip hs
//   TEQ/TEQI rs==rt  -> skip ne   TNE/TNEI   rs!=rt    -> skip eq
static void recEmitTrapRegCompare(u32 rs, u32 rt, a64::Condition skip_cond, a64::Label* skip)
{
	armAsm->Ldr(RSCRATCHADDR, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rs))); // GPR[rs].UD[0]
	if (rt == 0)
		armAsm->Cmp(RSCRATCHADDR, 0);
	else
	{
		armAsm->Ldr(RXVIXLSCRATCH, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt))); // GPR[rt].UD[0]
		armAsm->Cmp(RSCRATCHADDR, RXVIXLSCRATCH);
	}
	armAsm->B(skip, skip_cond);
}

static void recEmitTrapImmCompare(u32 rs, s32 imm, a64::Condition skip_cond, a64::Label* skip)
{
	armAsm->Ldr(RSCRATCHADDR, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rs))); // GPR[rs].UD[0]
	// _Imm_ is the sign-extended 16-bit immediate. The signed forms compare against the
	// s64 value; the unsigned forms (TGEIU/TLTIU) compare (u64)_Imm_, which is the same
	// bit pattern — only the branch condition differs.
	armAsm->Mov(RXVIXLSCRATCH, static_cast<u64>(static_cast<s64>(imm)));
	armAsm->Cmp(RSCRATCHADDR, RXVIXLSCRATCH);
	armAsm->B(skip, skip_cond);
}

// Emits the trap-condition compare + "branch over the raise block when NOT taken" for a
// trap op; returns false (emitting nothing) for a non-trap op. Decode mirrors recIsTrap.
static bool recEmitTrapCompareIfTrap(u32 op, a64::Label* skip)
{
	const u32 opcode = op >> 26;
	const u32 funct = op & 0x3f;
	const u32 rs = (op >> 21) & 0x1f;
	const u32 rt = (op >> 16) & 0x1f;
	const s32 imm = static_cast<s16>(op);
	if (opcode == 0x00) // SPECIAL register-form traps
	{
		switch (funct)
		{
			case 0x30: recEmitTrapRegCompare(rs, rt, a64::lt, skip); return true; // TGE
			case 0x31: recEmitTrapRegCompare(rs, rt, a64::lo, skip); return true; // TGEU
			case 0x32: recEmitTrapRegCompare(rs, rt, a64::ge, skip); return true; // TLT
			case 0x33: recEmitTrapRegCompare(rs, rt, a64::hs, skip); return true; // TLTU
			case 0x34: recEmitTrapRegCompare(rs, rt, a64::ne, skip); return true; // TEQ
			case 0x36: recEmitTrapRegCompare(rs, rt, a64::eq, skip); return true; // TNE
			default:   return false;
		}
	}
	if (opcode == 0x01) // REGIMM immediate-form traps
	{
		switch (rt)
		{
			case 0x08: recEmitTrapImmCompare(rs, imm, a64::lt, skip); return true; // TGEI
			case 0x09: recEmitTrapImmCompare(rs, imm, a64::lo, skip); return true; // TGEIU
			case 0x0A: recEmitTrapImmCompare(rs, imm, a64::ge, skip); return true; // TLTI
			case 0x0B: recEmitTrapImmCompare(rs, imm, a64::hs, skip); return true; // TLTIU
			case 0x0C: recEmitTrapImmCompare(rs, imm, a64::ne, skip); return true; // TEQI
			case 0x0E: recEmitTrapImmCompare(rs, imm, a64::eq, skip); return true; // TNEI
			default:   return false;
		}
	}
	return false;
}

// True for ops that run the interpreter inline AND need a live, current cpuRegs.cycle —
// COP2 / VU0-macro ops (opcode 0x12, excluding the BC2 branches which already single-step).
// The VU sync inside the COP2 handler reads cpuRegs.cycle, so the block's accumulated cycles
// must be committed first; x86 does this via `cpuRegs.cycle += scaleblockcycles_clear()` before
// every COP2 op (microVU_Macro.inl). Without it the VU kicks at a stale EE time and geometry
// is submitted a beat early/late (e.g. Crash Twinsanity object pop-in / overlap).
// True for COP2 / VU0-macro ops (opcode 0x12, excluding the BC2 branches) and the COP2 quad
// load/stores (LQC2/SQC2). Their macro-mode handlers may emit a VU0 catch-up sync that reads
// cpuRegs.cycle, so the emit loop stashes the block's accumulated cycles (s_cop2RawCycles) for
// the handler to pass into the M2 sync helpers. The helpers commit those cycles to cpuRegs.cycle
// exactly where x86 does — inside mVUSyncVU0 / the COP2_Interlock SYNC branch — and ONLY when the
// op actually syncs VU0. (The cycles must NOT be committed before a FINISH: _vu0FinishMicro
// overwrites cpuRegs.cycle with VU0.cycle (VU0.cpp), so a pre-commit would be lost; x86 keeps
// the uncommitted cycles in s_nBlockCycles so they ride past the finish.) See recRecompile.
static bool recOpNeedsCycleFlush(u32 op)
{
	if ((op >> 26) == 0x12)
	{
		if (((op >> 21) & 0x1f) == 0x08)
			return false; // BC2 branch — no sync / cycle commit (M4)
		// Native Mode-0 ALU ops (M5.1) only ever FINISH (mVUFinishVU0 commits nothing),
		// so their cycles must accumulate and ride forward to the next real sync / block
		// tail — not be stashed-and-cleared on EEINST_COP2_SYNC_VU0. Treat them like a
		// normal op. Transfer ops + still-inline-interp ALU ops keep the stash+clear path.
		return !recVUMacroIsMode0(op);
	}
	return (op >> 26) == OP_LQC2 || (op >> 26) == OP_SQC2;
}

// CALLMS (COP2 SPECIAL1 funct 0x38) / CALLMSR (0x39) — x86's only INTERPRETATE_COP2_FUNC ops
// (microVU_Macro.inl:295-296). M5.5 keeps them on the inline interpreter (faithful: the interp
// path self-finishes VU0 and launches the microprogram via vu0ExecMicro), but unlike the native
// FINISH macro ops they must commit the block cycles before the launch — see recRecompile. The
// rs>=0x10 guard restricts to CO/SPECIAL1 ops (excludes the transfer ops, whose low 6 bits are
// rd/sa, not a funct); funct 0x38/0x39 is always SPECIAL1 (SPECIAL2 is funct 0x3c-0x3f).
static bool recCop2IsCallms(u32 op)
{
	if ((op >> 26) != 0x12 || ((op >> 21) & 0x1f) < 0x10)
		return false;
	const u32 funct = op & 0x3f;
	return funct == 0x38 || funct == 0x39;
}

// --------------------------------------------------------------------------------------
//  Macro mode (Phase 7.9 / M2) — EE↔VU0 sync / interlock emit helpers
// --------------------------------------------------------------------------------------
// Faithful VIXL ports of microVU_Macro.inl's mVUFinishVU0 / mVUSyncVU0 / COP2_Interlock.
// These emit the *precise, analysis-driven* VU0 catch-up that x86 macro mode does, to
// replace the current blanket inline-interp self-sync (Phase 5.3). They are not wired
// into the COP2 path yet — M3 consumes the M1 EEINST_COP2_* flags through them — so they
// are [[maybe_unused]] for now (no behavior change this phase).
//
// Translation notes vs x86:
//   - No EE register allocator on ARM64, so the x86 iFlushCall(FLUSH_FOR_POSSIBLE_MICRO_EXEC)
//     / _freeX86reg(eax) calls have no equivalent — we are memory-backed and use the
//     caller-saved scratch GPRs directly (M3's transfer ops likewise spill to cpuRegs).
//   - x86's `rax` (block-cycle accumulator -> VU0 catch-up delta) maps to RXVIXLSCRATCH (x16),
//     which is dead before the ExecuteBlockJIT args are loaded into x0/x1.
//   - x86 scaleblockcycles_clear() is reproduced with recScaleBlockCycles(raw): the caller
//     passes the block's accumulated raw cycles (s_cop2RawCycles), the helper commits them to
//     cpuRegs.cycle here (its `if (raw != 0)` branch), and the emit loop clears its accumulator
//     iff this op syncs — see recOpNeedsCycleFlush / s_cop2RawCycles.
//   - xLoadFarAddr(arg1reg, CpuVU0) bakes the (stable, post-init) CpuVU0 object pointer as an
//     immediate; armMoveAddressToReg(RXARG1, CpuVU0) does the same. s_nBlockInterlocked is a
//     compile-time bool baked into arg2 just like x86.

extern void _vu0WaitMicro();

// Per-block "this block contains an interlocked (cpuRegs.code & 1) COP2 op" flag — x86's
// s_nBlockInterlocked. Set by COP2_Interlock, baked into the ExecuteBlockJIT `interlocked`
// arg, reset per block in recRecompile.
static bool s_nBlockInterlocked = false;

// mVUFinishVU0: if VU0 is running a micro program (VPU_STAT&1), finish it (run to E-bit).
static void mVUFinishVU0()
{
	armMoveAddressToReg(RSCRATCHADDR, &VU0.VI[REG_VPU_STAT].UL);
	armAsm->Ldr(RWARG3, a64::MemOperand(RSCRATCHADDR));
	a64::Label skipvuidle;
	armAsm->Tbz(RWARG3, 0, &skipvuidle); // VPU_STAT&1 == 0 -> nothing running
	armEmitCall(reinterpret_cast<const void*>(_vu0FinishMicro));
	armAsm->Bind(&skipvuidle);
}

// mVUSyncVU0: commit the block's cycles, then if VU0 is running and has fallen >=4 cycles
// behind the EE, run one VU0 block to catch it up (lazy sync, not a full finish).
static void mVUSyncVU0(u32 raw)
{
	const a64::Register rax = RXVIXLSCRATCH; // x16 (dead before the call args are set up)

	// scaleblockcycles_clear(): cpuRegs.cycle += scaled raw; keep the new value in rax.
	armAsm->Ldr(rax, a64::MemOperand(RESTATEPTR, EE_CYCLE_OFFSET));
	if (raw != 0)
	{
		armAsm->Add(rax, rax, recScaleBlockCycles(raw));
		armAsm->Str(rax, a64::MemOperand(RESTATEPTR, EE_CYCLE_OFFSET));
	}

	armMoveAddressToReg(RSCRATCHADDR, &VU0.VI[REG_VPU_STAT].UL);
	armAsm->Ldr(RWARG3, a64::MemOperand(RSCRATCHADDR));
	a64::Label skipvuidle;
	armAsm->Tbz(RWARG3, 0, &skipvuidle);

	// rax -= VU0.cycle  (and, under the VU-sync gamefixes, -= VU0.nextBlockCycles)
	armMoveAddressToReg(RSCRATCHADDR, &VU0.cycle);
	armAsm->Ldr(RXARG3, a64::MemOperand(RSCRATCHADDR));
	armAsm->Sub(rax, rax, RXARG3);
	if (EmuConfig.Gamefixes.VUSyncHack || EmuConfig.Gamefixes.FullVU0SyncHack)
	{
		armMoveAddressToReg(RSCRATCHADDR, &VU0.nextBlockCycles);
		armAsm->Ldr(RXARG3, a64::MemOperand(RSCRATCHADDR));
		armAsm->Sub(rax, rax, RXARG3);
	}

	a64::Label skip;
	armAsm->Cmp(rax, 4);
	armAsm->B(&skip, a64::lt); // < 4 cycles behind: don't bother running a block
	armMoveAddressToReg(RXARG1, CpuVU0);
	armAsm->Mov(RWARG2, s_nBlockInterlocked ? 1 : 0);
	armEmitCall(reinterpret_cast<const void*>(&BaseVUmicroCPU::ExecuteBlockJIT));
	armAsm->Bind(&skip);
	armAsm->Bind(&skipvuidle);
}

// COP2_Interlock: the cpuRegs.code & 1 interlocked path. For an interlocked op that the
// M1 MicroFinish pass flagged as needing sync (EEINST_COP2_SYNC_VU0), commit cycles and
// either run-to-catch-up + _vu0WaitMicro (M-bit sync) or _vu0FinishMicro.
static void COP2_Interlock(bool mBitSync, u32 raw)
{
	if (!(cpuRegs.code & 1))
		return;

	s_nBlockInterlocked = true;

	// We can safely skip the sync when nothing between CFC2/CTC2/COP2 ops can kick VU0.
	if (!(g_pCurInstInfo->info & EEINST_COP2_SYNC_VU0))
		return;

	const a64::Register rax = RXVIXLSCRATCH; // x16

	armAsm->Ldr(rax, a64::MemOperand(RESTATEPTR, EE_CYCLE_OFFSET));
	if (raw != 0)
	{
		armAsm->Add(rax, rax, recScaleBlockCycles(raw));
		armAsm->Str(rax, a64::MemOperand(RESTATEPTR, EE_CYCLE_OFFSET));
	}

	armMoveAddressToReg(RSCRATCHADDR, &VU0.VI[REG_VPU_STAT].UL);
	armAsm->Ldr(RWARG3, a64::MemOperand(RSCRATCHADDR));
	a64::Label skipvuidle;
	armAsm->Tbz(RWARG3, 0, &skipvuidle);

	if (mBitSync)
	{
		armMoveAddressToReg(RSCRATCHADDR, &VU0.cycle);
		armAsm->Ldr(RXARG3, a64::MemOperand(RSCRATCHADDR));
		armAsm->Sub(rax, rax, RXARG3);

		// Ratchet (and maybe others) flicker polygons under lazy COP2 sync unless the
		// micro resumption isn't deferred an extra EE block — hence the extra subtract.
		if (EmuConfig.Gamefixes.VUSyncHack || EmuConfig.Gamefixes.FullVU0SyncHack)
		{
			armMoveAddressToReg(RSCRATCHADDR, &VU0.nextBlockCycles);
			armAsm->Ldr(RXARG3, a64::MemOperand(RSCRATCHADDR));
			armAsm->Sub(rax, rax, RXARG3);
		}

		a64::Label skip;
		armAsm->Cmp(rax, 4);
		armAsm->B(&skip, a64::lt);
		armMoveAddressToReg(RXARG1, CpuVU0);
		armAsm->Mov(RWARG2, s_nBlockInterlocked ? 1 : 0);
		armEmitCall(reinterpret_cast<const void*>(&BaseVUmicroCPU::ExecuteBlockJIT));
		armAsm->Bind(&skip);

		armEmitCall(reinterpret_cast<const void*>(_vu0WaitMicro));
	}
	else
	{
		armEmitCall(reinterpret_cast<const void*>(_vu0FinishMicro));
	}
	armAsm->Bind(&skipvuidle);
}

// --------------------------------------------------------------------------------------
//  Macro mode (Phase 7.9 / M3) — native COP2 transfer ops (faithful, memory-backed)
// --------------------------------------------------------------------------------------
// Faithful ports of microVU_Macro.inl's recCFC2/recCTC2/recQMFC2/recQMTC2, with the x86
// register-allocator calls (_allocX86reg/_allocVFtoXMMreg/_checkXMMreg/_eeMoveGPRtoR…)
// replaced by direct, non-caching memory access: the emit loop has already flushed the EE
// GPR cache to memory before recTranslateOp runs (recTranslateOpOptimized: recCacheFlushAll),
// and recCacheApplyNativeEffects/recConstApplyNativeEffects kill the whole cache after a 0x12
// op, so reading/writing cpuRegs.GPR and VU0.VI straight from memory is correct. They read
// the *host-side* cpuRegs.code via the _Rt_/_Rd_ macros (and cpuRegs.code & 1 for interlock),
// so the recTranslateOp dispatch must `cpuRegs.code = op` before calling.
//
// Cycle accounting (faithful to x86): the emit loop does NOT pre-commit cpuRegs.cycle. Instead
// it stashes the block's accumulated raw cycles in s_cop2RawCycles and these handlers pass it to
// the M2 sync helpers, which commit it to cpuRegs.cycle (recScaleBlockCycles, x86's
// scaleblockcycles_clear) only on a real SYNC — inside mVUSyncVU0 / the COP2_Interlock SYNC
// branch — and the emit loop clears its accumulator only then. mVUFinishVU0 (and any op that
// doesn't SYNC) commits nothing, so the accumulated cycles ride forward to the next sync / block
// tail. This is essential: _vu0FinishMicro overwrites cpuRegs.cycle with VU0.cycle (VU0.cpp), so
// pre-committing before a finish (as an earlier unconditional pre-flush did) silently lost those
// cycles; x86 keeps them uncommitted in s_nBlockCycles for exactly this reason.

// recCFC2: VU0 control reg (VI[rd]) -> GPR[rt], with the interlock / lazy-sync prologue and
// the per-register sign/zero-extend the interpreter uses (CFC2 in VU0.cpp).
static void recCFC2()
{
	COP2_Interlock(false, s_cop2RawCycles);

	if (!_Rt_)
		return;

	if (!(cpuRegs.code & 1))
	{
		if (g_pCurInstInfo->info & EEINST_COP2_SYNC_VU0)
			mVUSyncVU0(s_cop2RawCycles);
		else if (g_pCurInstInfo->info & EEINST_COP2_FINISH_VU0)
			mVUFinishVU0();
	}

	const u32 rt = _Rt_;
	const u32 rd = _Rd_;
	const a64::Register val = RXVIXLSCRATCH; // x16 — dead after the sync calls above

	if (rd == 0)
	{
		// why would you read vi00? -> 0
		armAsm->Mov(val, 0);
	}
	else if (rd == REG_I)
	{
		// sign-extend the 32-bit VI[REG_I] into the 64-bit GPR
		armMoveAddressToReg(RSCRATCHADDR, &VU0.VI[REG_I].UL);
		armAsm->Ldr(val.W(), a64::MemOperand(RSCRATCHADDR));
		armAsm->Sxtw(val, val.W());
	}
	else if (rd == REG_R)
	{
		armMoveAddressToReg(RSCRATCHADDR, &VU0.VI[REG_R].UL);
		armAsm->Ldr(val.W(), a64::MemOperand(RSCRATCHADDR));
		armAsm->And(val, val, 0x7FFFFF);
	}
	else if (rd >= REG_STATUS_FLAG) // FixMe (x86): should R-Reg have upper 9 bits 0?
	{
		armMoveAddressToReg(RSCRATCHADDR, &VU0.VI[rd].UL);
		armAsm->Ldr(val.W(), a64::MemOperand(RSCRATCHADDR));
		armAsm->Sxtw(val, val.W());
	}
	else
	{
		// zero-extend the low 16 bits of VI[rd] (Ldrh zero-extends to W, W-write clears the
		// upper 32 of the X reg -> full 64-bit zero-extend)
		armMoveAddressToReg(RSCRATCHADDR, &VU0.VI[rd].UL);
		armAsm->Ldrh(val.W(), a64::MemOperand(RSCRATCHADDR));
	}

	armAsm->Str(val, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt)));
}

// recCTC2: GPR[rt] -> VU0 control reg (VI[rd]), with the interlock(mBitSync=1)/lazy-sync
// prologue and the per-register write semantics from microVU_Macro.inl:recCTC2 (NOT the
// interpreter CTC2 — macro mode's REG_STATUS path also broadcasts the denormalized sticky
// status flag into VU0.micro_statusflags, which microVU0 reads). Memory-backed: the x86
// register-allocator (eax/_eeMoveGPRtoR/_allocVFtoXMMreg) becomes direct GPR<->VI loads/
// stores. _Rd_ is a compile-time constant, so only one switch arm is ever emitted.
static void recCTC2()
{
	COP2_Interlock(true, s_cop2RawCycles);

	if (!_Rd_)
		return;

	if (!(cpuRegs.code & 1))
	{
		if (g_pCurInstInfo->info & EEINST_COP2_SYNC_VU0)
			mVUSyncVU0(s_cop2RawCycles);
		else if (g_pCurInstInfo->info & EEINST_COP2_FINISH_VU0)
			mVUFinishVU0();
	}

	const u32 rt = _Rt_;
	const u32 rd = _Rd_;

	switch (rd)
	{
		case REG_MAC_FLAG:
		case REG_TPC:
		case REG_VPU_STAT:
			break; // read-only regs

		case REG_R:
			// VI[R] = (GPR[rt] & 0x7FFFFF) | 0x3F800000
			armAsm->Ldr(RWARG1, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt)));
			armAsm->And(RWARG1, RWARG1, 0x7FFFFF);
			armAsm->Orr(RWARG1, RWARG1, 0x3F800000);
			armMoveAddressToReg(RSCRATCHADDR, &VU0.VI[REG_R].UL);
			armAsm->Str(RWARG1, a64::MemOperand(RSCRATCHADDR));
			break;

		case REG_STATUS_FLAG:
		{
			// VI[STATUS] = (VI[STATUS] & 0x3F) | (rt ? (GPR[rt] & 0xFC0) : 0)
			armMoveAddressToReg(RSCRATCHADDR, &VU0.VI[REG_STATUS_FLAG].UL);
			armAsm->Ldr(RWARG2, a64::MemOperand(RSCRATCHADDR));
			armAsm->And(RWARG2, RWARG2, 0x3F);
			if (rt)
			{
				armAsm->Ldr(RWARG1, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt)));
				armAsm->And(RWARG1, RWARG1, 0xFC0);
				armAsm->Orr(RWARG2, RWARG2, RWARG1);
			}
			armAsm->Str(RWARG2, a64::MemOperand(RSCRATCHADDR));

			// Update microVU's sticky status flags: denormalize VI[STATUS] and broadcast it
			// across all 4 lanes of VU0.micro_statusflags. Inline port of mVUallocSFLAGd
			// (aVU_Alloc.inl) — pure bit-math, no microVU reg-alloc — into reg=w0,tmp1=w1,tmp2=w2.
			armAsm->Mov(RWARG3, RWARG2);                        // tmp2 = updated VI[STATUS]
			armAsm->Mov(RWARG1, RWARG3);                        // reg
			armAsm->Lsr(RWARG1, RWARG1, 3);
			armAsm->And(RWARG1, RWARG1, 0x18);
			armAsm->Mov(RWARG2, RWARG3);                        // tmp1
			armAsm->Lsl(RWARG2, RWARG2, 11);
			armAsm->And(RWARG2, RWARG2, 0x1800);
			armAsm->Orr(RWARG1, RWARG1, RWARG2);
			armAsm->Lsl(RWARG3, RWARG3, 14);
			armAsm->And(RWARG3, RWARG3, 0x3cf0000);
			armAsm->Orr(RWARG1, RWARG1, RWARG3);

			armMoveAddressToReg(RSCRATCHADDR, &VU0.micro_statusflags[0]);
			armAsm->Dup(RQSCRATCH.V4S(), RWARG1);
			armAsm->Str(RQSCRATCH, a64::MemOperand(RSCRATCHADDR));
			break;
		}

		case REG_CMSAR1: // Execute VU1 Micro SubRoutine
			armAsm->Mov(RWARG1, 1);
			armEmitCall(reinterpret_cast<const void*>(vu1Finish));
			armAsm->Ldr(RWARG1, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt)));
			armEmitCall(reinterpret_cast<const void*>(vu1ExecMicro));
			break;

		case REG_FBRST:
		{
			if (!rt)
			{
				armMoveAddressToReg(RSCRATCHADDR, &VU0.VI[REG_FBRST].UL);
				armAsm->Str(a64::wzr, a64::MemOperand(RSCRATCHADDR));
				return;
			}

			// TEST_FBRST_RESET: GPR[rt] is stable in memory across the reset calls, so reload it
			// each time instead of pinning a callee-saved reg (x86 allocs MODE_CALLEESAVED).
			a64::Label skip0;
			armAsm->Ldr(RWVIXLSCRATCH, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt)));
			armAsm->Tst(RWVIXLSCRATCH, 0x002); // VU0 Reset
			armAsm->B(&skip0, a64::eq);
			armEmitCall(reinterpret_cast<const void*>(vu0ResetRegs));
			armAsm->Bind(&skip0);

			a64::Label skip1;
			armAsm->Ldr(RWVIXLSCRATCH, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt)));
			armAsm->Tst(RWVIXLSCRATCH, 0x200); // VU1 Reset
			armAsm->B(&skip1, a64::eq);
			armEmitCall(reinterpret_cast<const void*>(vu1ResetRegs));
			armAsm->Bind(&skip1);

			armAsm->Ldr(RWARG1, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt)));
			armAsm->And(RWARG1, RWARG1, 0x0C0C);
			armMoveAddressToReg(RSCRATCHADDR, &VU0.VI[REG_FBRST].UL);
			armAsm->Str(RWARG1, a64::MemOperand(RSCRATCHADDR));
			break;
		}

		case 0:
			break; // ignore writes to vi00

		default:
			// VI 1..15 are 16-bit (write US[0]); VI >= REG_STATUS_FLAG (incl. REG_I, whose
			// x86 FPR mirror at VF#33 == &VU0.VI[REG_I].F collapses to this memory store with
			// no VF cache) take the full 32-bit write.
			armMoveAddressToReg(RSCRATCHADDR, &VU0.VI[rd].UL);
			if (rd < REG_STATUS_FLAG)
			{
				armAsm->Ldrh(RWARG1, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt)));
				armAsm->Strh(RWARG1, a64::MemOperand(RSCRATCHADDR));
			}
			else
			{
				armAsm->Ldr(RWARG1, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt)));
				armAsm->Str(RWARG1, a64::MemOperand(RSCRATCHADDR));
			}
			break;
	}
}

// recQMFC2: VF[rd] (128-bit) -> GPR[rt] (128-bit). Interlock(false)/lazy-sync prologue, then a
// straight quad copy via RQSCRATCH. x86's vf00 cache special-case is moot memory-backed (no VF
// cache); reading VF[0] from memory is the real vf00.
static void recQMFC2()
{
	COP2_Interlock(false, s_cop2RawCycles);

	if (!_Rt_)
		return;

	if (!(cpuRegs.code & 1))
	{
		if (g_pCurInstInfo->info & EEINST_COP2_SYNC_VU0)
			mVUSyncVU0(s_cop2RawCycles);
		else if (g_pCurInstInfo->info & EEINST_COP2_FINISH_VU0)
			mVUFinishVU0();
	}

	armMoveAddressToReg(RSCRATCHADDR, &VU0.VF[_Rd_]);
	armAsm->Ldr(RQSCRATCH, a64::MemOperand(RSCRATCHADDR));
	armAsm->Str(RQSCRATCH, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(_Rt_)));
}

// recQMTC2: GPR[rt] (128-bit) -> VF[rd] (128-bit). Interlock(true)/lazy-sync prologue; vf00 is
// not writable (early-out), and rt==0 zeroes the destination.
static void recQMTC2()
{
	COP2_Interlock(true, s_cop2RawCycles);

	if (!_Rd_)
		return; // can't write vf00

	if (!(cpuRegs.code & 1))
	{
		if (g_pCurInstInfo->info & EEINST_COP2_SYNC_VU0)
			mVUSyncVU0(s_cop2RawCycles);
		else if (g_pCurInstInfo->info & EEINST_COP2_FINISH_VU0)
			mVUFinishVU0();
	}

	armMoveAddressToReg(RSCRATCHADDR, &VU0.VF[_Rd_]);
	if (_Rt_)
		armAsm->Ldr(RQSCRATCH, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(_Rt_)));
	else
		armAsm->Movi(RQSCRATCH.V4S(), 0);
	armAsm->Str(RQSCRATCH, a64::MemOperand(RSCRATCHADDR));
}

// recLQC2: memory[GPR[rs] + imm] (128-bit, 16-byte aligned) -> VF[rt]. Unlike the COP2
// transfer ops above there is NO COP2_Interlock (faithful to microVU_Macro.inl:recLQC2,
// which only does the analysis-driven SYNC/FINISH dispatch); the quad load reuses the
// non-cached vtlb quad path (armEmitVtlbReadQuad), the same slow path armEmitLoadQuad uses.
// Memory-backed: the EE GPR cache is flushed before recTranslateOp and killed after, so the
// effective address reads GPR[rs] straight from cpuRegs. LQC2 to vf00 (!_Rt_) discards.
static void recLQC2(u32 pc)
{
	if (g_pCurInstInfo->info & EEINST_COP2_SYNC_VU0)
		mVUSyncVU0(s_cop2RawCycles);
	else if (g_pCurInstInfo->info & EEINST_COP2_FINISH_VU0)
		mVUFinishVU0();

	// Effective address into the read helper's first argument register, 16-byte aligned
	// (the EE silently aligns 128-bit accesses; matches x86 recLQC2's xAND(arg1regd, ~0xF)).
	armEmitEffectiveAddr(RWARG1, _Rs_, _Imm_);
	armAsm->And(RWARG1, RWARG1, ~0x0F);

	if (recUseBackpatchFastmem(pc))
	{
		const u8* code_start = armGetCurrentCodePointer();
		armAsm->Ldr(RQSCRATCH, a64::MemOperand(RFASTMEMBASE, RXARG1));
		vtlb_AddLoadStoreInfo(reinterpret_cast<uptr>(code_start),
			static_cast<u32>(armGetCurrentCodePointer() - code_start), pc,
			/*gpr*/ 0, /*fpr*/ 0, RXARG1.GetCode(), RQSCRATCH.GetCode(),
			/*size*/ 128, /*sign*/ false, /*is_load*/ true, /*is_fpr*/ false);
	}
	else
	{
		// Perform the read even when discarding (vf00) — the access can have I/O side effects.
		// The call inside ReadQuad clobbers v0-v7/v16-v31, so the Mov to RQSCRATCH is after it.
		armEmitVtlbReadQuad(RQSCRATCH, RWARG1);
	}

	if (!_Rt_)
		return; // loading to vf00 -> toss away

	armMoveAddressToReg(RSCRATCHADDR, &VU0.VF[_Rt_]);
	armAsm->Str(RQSCRATCH, a64::MemOperand(RSCRATCHADDR));
}

// recSQC2: VF[rt] (128-bit) -> memory[GPR[rs] + imm] (16-byte aligned). No COP2_Interlock
// (faithful to microVU_Macro.inl:recSQC2 — SYNC/FINISH dispatch only). vf00 stores VU0.VF[0]
// (memory-backed: no microVU VF cache to special-case). Uses fastmem when eligible.
static void recSQC2(u32 pc)
{
	if (g_pCurInstInfo->info & EEINST_COP2_SYNC_VU0)
		mVUSyncVU0(s_cop2RawCycles);
	else if (g_pCurInstInfo->info & EEINST_COP2_FINISH_VU0)
		mVUFinishVU0();

	// Load VF[rt] (vf00 reads VU0.VF[0]) into the quad scratch before computing the address;
	// WriteQuad moves it to q0 before its call, so it only needs to live until then.
	armMoveAddressToReg(RSCRATCHADDR, &VU0.VF[_Rt_]);
	armAsm->Ldr(RQSCRATCH, a64::MemOperand(RSCRATCHADDR));

	// Effective address into the write helper's first argument register, 16-byte aligned.
	armEmitEffectiveAddr(RWARG1, _Rs_, _Imm_);
	armAsm->And(RWARG1, RWARG1, ~0x0F);

	if (recUseBackpatchFastmem(pc))
	{
		const u8* code_start = armGetCurrentCodePointer();
		armAsm->Str(RQSCRATCH, a64::MemOperand(RFASTMEMBASE, RXARG1));
		vtlb_AddLoadStoreInfo(reinterpret_cast<uptr>(code_start),
			static_cast<u32>(armGetCurrentCodePointer() - code_start), pc,
			/*gpr*/ 0, /*fpr*/ 0, RXARG1.GetCode(), RQSCRATCH.GetCode(),
			/*size*/ 128, /*sign*/ false, /*is_load*/ false, /*is_fpr*/ false);
	}
	else
	{
		armEmitVtlbWriteQuad(RWARG1, RQSCRATCH);
	}
}

// Install a freshly-compiled block's self-modifying-code protection and return the pointer
// to record in its recLUT slot. Direct port of x86 memory_protect_recompiled_code
// (iR5900.cpp), adapted to this port's body-first layout: the caller has already emitted
// the block body + dispatch tail (entry `body_entry`); for a manually-protected page we
// emit a checksum prologue AFTER the body and make THAT the block entry (it verifies the
// guest code and branches into the body).
//
// The whole point: on Apple Silicon the host page is 16 KB (4 KB on x86), so a single data
// write — e.g. an FMV frame the IPU/EE streams into RAM — can sit on the same page as
// compiled code and fault it. Tier 1 (Write) re-protects read-only and recompiles on every
// such write, which thrashes. Once a page has faulted it becomes Manual: we stop
// re-protecting it and instead self-check the code bytes on each block entry, so pure data
// writes no longer fault or invalidate. Blocks are kept within a single host page (see the
// page-boundary stop in recRecompile) so one page's mode governs the whole block.
//
// Assumes `body_entry` is the start of a real compiled block (not an interpreter
// single-step block — those re-read guest memory every run and need no protection).
static u8* recEmitManualProtection(u32 startpc, u32 endpc, u8* body_entry)
{
	const u32 size_bytes = endpc - startpc;
	const u32 size_words = size_bytes >> 2;

	// The kernel/EENULL thread-context pages alias one physical page across many virtual
	// mappings; always treat them as manual (matches x86).
	const bool contains_thread_stack = ((startpc >> 12) == 0x81) || ((startpc >> 12) == 0x80001);
	const vtlb_ProtectionMode mode = contains_thread_stack ? ProtMode_Manual : mmap_GetRamPageInfo(startpc);

	// Index into manual_page/counter by host RAM page, matching the vtlb's m_PageProtectInfo.
	const u32 rampage = static_cast<u32>(
		(reinterpret_cast<uptr>(PSM(startpc)) - reinterpret_cast<uptr>(eeMem->Main)) >> __pageshift);

	switch (mode)
	{
		case ProtMode_NotRequired:
			// ROM / unbacked — never written, nothing to protect.
			return body_entry;

		case ProtMode_None:
		case ProtMode_Write:
			// Cheap tier: write-protect the page so a future write faults and clears us.
			mmap_MarkCountedRamPage(startpc);
			manual_page[rampage] = 0;
			return body_entry;

		case ProtMode_Manual:
		default:
			break;
	}

	// Manual tier: emit the runtime self-check prologue. It becomes the block's entry.
	u8* const prologue = armGetCurrentCodePointer();
	a64::Label discard_stub;
	a64::Label page_reset_stub;
	bool need_discard_stub = false;
	bool need_reset_stub = false;

	// Compare compiled guest words against an inline literal table.
	// For >= 32B blocks, use NEON LDP Q (32B/iter, v27-v31 only — preserves v25-v26 FPU fmax cache)
	// and UMAXV.4S reduction into x12; shorter blocks and tails use scalar LDP/LDR.
	const u8* const base = static_cast<const u8*>(PSM(startpc));
	a64::Label ref_words_lbl;
	if (size_words > 0)
	{
		armMoveAddressToReg(a64::x9, base);
		armAsm->Adr(a64::x14, &ref_words_lbl);
		u32 off = 0;
		bool has_acc = false;
		if (size_bytes >= 32)
		{
			bool has_vacc = false;
			while (off + 32 <= size_bytes && off <= 992)
			{
				armAsm->Ldp(a64::q29, a64::q30, a64::MemOperand(a64::x9, off));
				armAsm->Ldp(a64::q31, a64::q27, a64::MemOperand(a64::x14, off));
				armAsm->Eor(a64::v29.V16B(), a64::v29.V16B(), a64::v31.V16B());
				armAsm->Eor(a64::v30.V16B(), a64::v30.V16B(), a64::v27.V16B());
				if (!has_vacc)
				{
					armAsm->Orr(a64::v28.V16B(), a64::v29.V16B(), a64::v30.V16B());
					has_vacc = true;
				}
				else
				{
					armAsm->Orr(a64::v29.V16B(), a64::v29.V16B(), a64::v30.V16B());
					armAsm->Orr(a64::v28.V16B(), a64::v28.V16B(), a64::v29.V16B());
				}
				off += 32;
			}
			if (off + 16 <= size_bytes && off <= 4080)
			{
				armAsm->Ldr(a64::q29, a64::MemOperand(a64::x9, off));
				armAsm->Ldr(a64::q31, a64::MemOperand(a64::x14, off));
				armAsm->Eor(a64::v29.V16B(), a64::v29.V16B(), a64::v31.V16B());
				armAsm->Orr(a64::v28.V16B(), a64::v28.V16B(), a64::v29.V16B());
				off += 16;
			}
			armAsm->Umaxv(a64::s28, a64::v28.V4S());
			armAsm->Fmov(a64::w12, a64::s28);
			has_acc = true;
		}
		while (off + 16 <= size_bytes)
		{
			armAsm->Ldp(a64::x10, a64::x11, a64::MemOperand(a64::x9, off));
			armAsm->Ldp(a64::x13, a64::x15, a64::MemOperand(a64::x14, off));
			if (!has_acc)
			{
				armAsm->Eor(a64::x12, a64::x10, a64::x13);
				armAsm->Eor(a64::x10, a64::x11, a64::x15);
				armAsm->Orr(a64::x12, a64::x12, a64::x10);
				has_acc = true;
			}
			else
			{
				armAsm->Eor(a64::x10, a64::x10, a64::x13);
				armAsm->Eor(a64::x11, a64::x11, a64::x15);
				armAsm->Orr(a64::x12, a64::x12, a64::x10);
				armAsm->Orr(a64::x12, a64::x12, a64::x11);
			}
			off += 16;
		}
		if (off + 8 <= size_bytes)
		{
			armAsm->Ldr(a64::x10, a64::MemOperand(a64::x9, off));
			armAsm->Ldr(a64::x13, a64::MemOperand(a64::x14, off));
			if (!has_acc)
			{
				armAsm->Eor(a64::x12, a64::x10, a64::x13);
				has_acc = true;
			}
			else
			{
				armAsm->Eor(a64::x10, a64::x10, a64::x13);
				armAsm->Orr(a64::x12, a64::x12, a64::x10);
			}
			off += 8;
		}
		if (off + 4 <= size_bytes)
		{
			armAsm->Ldr(a64::w10, a64::MemOperand(a64::x9, off));
			armAsm->Ldr(a64::w13, a64::MemOperand(a64::x14, off));
			if (!has_acc)
			{
				armAsm->Eor(a64::x12, a64::x10, a64::x13);
				has_acc = true;
			}
			else
			{
				armAsm->Eor(a64::w10, a64::w10, a64::w13);
				armAsm->Orr(a64::x12, a64::x12, a64::x10);
			}
		}
		if (has_acc)
		{
			armAsm->Cbnz(a64::x12, &discard_stub);
			need_discard_stub = true;
		}
	}

	// Counted heuristic: a Manual block that runs a lot periodically retries cheap
	// write-protection (in case the write that demoted the page was a one-off). After the
	// page has been retried enough times (manual_counter > 3) it stays Manual permanently.
	if (!contains_thread_stack && manual_counter[rampage] <= 3)
	{
		armMoveAddressToReg(a64::x9, &manual_page[rampage]);
		armAsm->Ldrh(a64::w10, a64::MemOperand(a64::x9));
		armAsm->Add(a64::w10, a64::w10, size_words);
		armAsm->Strh(a64::w10, a64::MemOperand(a64::x9)); // truncates to 16 bits, like x86 xADD ptr16
		armAsm->Tbnz(a64::w10, 16, &page_reset_stub);     // carry out of the 16-bit accumulator
		need_reset_stub = true;
	}

	armEmitJmp(body_entry);

	if (need_discard_stub)
	{
		armAsm->Bind(&discard_stub);
		armAsm->Mov(RWARG1, startpc);
		armAsm->Mov(RWARG2, size_bytes);
		armEmitJmp(DispatchBlockDiscard);
	}
	if (need_reset_stub)
	{
		armAsm->Bind(&page_reset_stub);
		armAsm->Mov(RWARG1, startpc);
		armAsm->Mov(RWARG2, size_bytes);
		armEmitJmp(DispatchPageReset);
	}
	if (need_discard_stub)
	{
		while (reinterpret_cast<uptr>(armGetCurrentCodePointer()) & 15)
			armAsm->dc32(0);
		armAsm->Bind(&ref_words_lbl);
		for (u32 off = 0; off < size_bytes; off += 4)
		{
			u32 w = 0;
			std::memcpy(&w, base + off, sizeof(w));
			armAsm->dc32(w);
		}
		if (size_bytes & 4)
			armAsm->dc32(0);
	}
	return prologue;
}

// --------------------------------------------------------------------------------------
//  Dispatcher stubs (Phase 4.4)
// --------------------------------------------------------------------------------------
// Entered when DispatcherReg looks up a guest PC whose 64 KB page has no recompiler
// slot array (scratchpad / hardware registers / TLB-mapped code we don't cover yet).
// Logs once and bails out of the rec via the exit fastjmp, mirroring x86 recError(0).
static void recExitUnmapped()
{
	Console.Error("ARM64 EE rec: jump to unmapped recLUT page (PC=0x%08x)", cpuRegs.pc);
	eeRecExitRequested = true;
	fastjmp_jmp(&s_jmp_buf, 1);
}

// Emit the four dispatcher stubs into one contiguous block at the head of the code
// cache. They reference each other by label (DispatcherEvent / JITCompile / Enter /
// Unmapped all fall through to DispatcherReg) and are recorded as raw entry pointers.
// Regenerated on every reset; because recLUT, recEventTest and recRecompile live at
// fixed addresses, regeneration is byte-identical at the same location — which is why
// recRecompile can reset the cache mid-compile and safely return into JITCompile.
static void recGenDispatchers()
{
	armSetAsmPtr(recPtr, recPtrEnd - recPtr, &s_const_pool);
	armStartBlock();

	a64::Label dispatcher_reg;
	a64::Label repin_and_dispatch;

	// Re-pin the persistent base registers — RESTATEPTR (x19) = &cpuRegs, REVTLBPTR (x21) =
	// vtlb vmap, RFASTMEMBASE (x28) = fastmem base — then fall into DispatcherReg. Only the
	// stubs below that make a C call branch here: the C++ callees they re-enter through
	// (recEventTest -> _cpuEventTest_Shared in particular, which services DMA/VIF and runs
	// other ARM64 JIT) do NOT preserve x19 across the call, so it can hold garbage when
	// they return. Block tails do NOT need this and jump straight to DispatcherReg: every
	// block tail reads cpuRegs through x19 (the cycle/event test) before it gets there, and
	// blocks rely on x19/x21/x28 surviving their own mid-block calls — exactly what the
	// known-PC tails (recEmitDispatchToKnownPc), which chain block->block with no re-pin at
	// all, already depend on. Keeping the re-pin out of DispatcherReg takes two address
	// materializations and two loads off every dynamic-target dispatch (JR/JALR returns).
	armAsm->Bind(&repin_and_dispatch);
	armMoveAddressToReg(RESTATEPTR, &cpuRegs);
	if (CHECK_FASTMEM)
		armLoadPtr(RFASTMEMBASE, &vtlb_private::vtlbdata.fastmem_base); // x28 = host-MMU fastmem base

	// DispatcherReg: 1024-entry L1 direct-mapped jump cache -> fallback recLUT lookup.
	DispatcherReg = armGetCurrentCodePointer();
	armAsm->Bind(&dispatcher_reg);
	a64::Label jc_miss;
	a64::Label jit_compile_lbl;
	a64::Label unmapped_lbl;
	armAsm->Ldr(RWARG1, a64::MemOperand(RESTATEPTR, EE_PC_OFFSET));    // x0 = pc (zero-extended)
	DispatcherRegDirect = armGetCurrentCodePointer();
	u8* const ee_rec_base = SysMemory::GetEERec();
	armMoveAddressToReg(RXARG3, s_eeJumpCache);                        // hoisted to hide pc load latency
	armAsm->Ubfx(RXARG2, RXARG1, 2, 10);                               // x1 = (pc >> 2) & 0x3FF
	armAsm->Add(RXARG2, RXARG3, a64::Operand(RXARG2, a64::LSL, 3));    // x1 = &s_eeJumpCache[idx] (8B entry)
	armAsm->Ldp(a64::w3, a64::w4, a64::MemOperand(RXARG2));            // w3 = cached_pc, w4 = rec_offset
	armMoveAddressToReg(a64::x5, ee_rec_base);
	armAsm->Cmp(a64::w3, RWARG1);
	armAsm->B(&jc_miss, a64::ne);
	armAsm->Add(a64::x4, a64::x4, a64::x5);
	armAsm->Br(a64::x4);
	armAsm->Bind(&jc_miss);
	armAsm->Lsr(a64::x5, RXARG1, 16);                                  // x5 = pc >> 16
	armMoveAddressToReg(RXARG3, recLUT);                               // x2 = &recLUT[0]
	armAsm->Ldr(RXARG3, a64::MemOperand(RXARG3, a64::x5, a64::LSL, 3));// x2 = recLUT[page]
	armAsm->Add(RXARG3, RXARG3, a64::Operand(RXARG1, a64::LSL, 1));    // x2 = base + pc*2
	armAsm->Ldr(RXARG3, a64::MemOperand(RXARG3));                      // x2 = fnptr
	// Only cache compiled blocks (never JITCompile or UnmappedRecLUTPage).
	a64::Label jc_store_pc_and_br;
	a64::Label jc_no_store;
	armAsm->Adr(a64::x5, &jit_compile_lbl);
	armAsm->Cmp(RXARG3, a64::x5);
	armAsm->B(&jc_store_pc_and_br, a64::eq);
	armAsm->Adr(a64::x5, &unmapped_lbl);
	armAsm->Cmp(RXARG3, a64::x5);
	armAsm->B(&jc_store_pc_and_br, a64::eq);
	armMoveAddressToReg(a64::x5, ee_rec_base);
	armAsm->Sub(a64::x5, RXARG3, a64::x5);
	armAsm->Stp(RWARG1, a64::w5, a64::MemOperand(RXARG2));
	armAsm->B(&jc_no_store);
	armAsm->Bind(&jc_store_pc_and_br);
	// Ensure cpuRegs.pc is authoritative for JITCompile / recExitUnmapped when entered via DispatcherRegDirect.
	armAsm->Str(RWARG1, a64::MemOperand(RESTATEPTR, EE_PC_OFFSET));
	armAsm->Bind(&jc_no_store);
	armAsm->Br(RXARG3);

	// DispatcherRegDirectMono: x0 = target pc, x1 = caller's s_eeMonoIC slot.
	// Resolves via s_eeJumpCache -> recLUT, populates *x1 for subsequent direct hits.
	a64::Label mono_jc_miss;
	DispatcherRegDirectMono = armGetCurrentCodePointer();
	armMoveAddressToReg(RXARG3, s_eeJumpCache);
	armAsm->Ubfx(a64::x6, RXARG1, 2, 10);
	armAsm->Add(a64::x6, RXARG3, a64::Operand(a64::x6, a64::LSL, 3));
	armAsm->Ldp(a64::w3, a64::w4, a64::MemOperand(a64::x6));
	armMoveAddressToReg(a64::x5, ee_rec_base);
	armAsm->Cmp(a64::w3, RWARG1);
	armAsm->B(&mono_jc_miss, a64::ne);
	armAsm->Stp(RWARG1, a64::w4, a64::MemOperand(RXARG2));
	armAsm->Add(a64::x4, a64::x4, a64::x5);
	armAsm->Br(a64::x4);
	armAsm->Bind(&mono_jc_miss);
	armAsm->Lsr(a64::x5, RXARG1, 16);
	armMoveAddressToReg(RXARG3, recLUT);
	armAsm->Ldr(RXARG3, a64::MemOperand(RXARG3, a64::x5, a64::LSL, 3));
	armAsm->Add(RXARG3, RXARG3, a64::Operand(RXARG1, a64::LSL, 1));
	armAsm->Ldr(RXARG3, a64::MemOperand(RXARG3));
	armAsm->Adr(a64::x5, &jit_compile_lbl);
	armAsm->Cmp(RXARG3, a64::x5);
	armAsm->B(&jc_store_pc_and_br, a64::eq);
	armAsm->Adr(a64::x5, &unmapped_lbl);
	armAsm->Cmp(RXARG3, a64::x5);
	armAsm->B(&jc_store_pc_and_br, a64::eq);
	armMoveAddressToReg(a64::x5, ee_rec_base);
	armAsm->Sub(a64::x5, RXARG3, a64::x5);
	armAsm->Stp(RWARG1, a64::w5, a64::MemOperand(a64::x6));
	armAsm->Stp(RWARG1, a64::w5, a64::MemOperand(RXARG2));
	armAsm->Br(RXARG3);

	// DispatcherEvent: run the EE event test, then re-pin (recEventTest clobbers x19) and
	// dispatch.
	DispatcherEvent = armGetCurrentCodePointer();
	armEmitCall(reinterpret_cast<const void*>(recEventTest));
	armAsm->B(&repin_and_dispatch);

	// JITCompile: compile the block at cpuRegs.pc (which sets its recLUT slot), then
	// re-dispatch — the slot now points at the freshly compiled block.
	JITCompile = armGetCurrentCodePointer();
	armAsm->Bind(&jit_compile_lbl);
	armAsm->Ldr(RWARG1, a64::MemOperand(RESTATEPTR, EE_PC_OFFSET));
	armEmitCall(reinterpret_cast<const void*>(recRecompile));
	armAsm->B(&repin_and_dispatch);

	// EnterRecompiledCode: the C entry point. Pin RESTATEPTR (x19) = &cpuRegs once,
	// then dispatch. We never return through here (exit is a fastjmp out of
	// recEventTest), so callee-saved registers need no preserving — fastjmp restores
	// recExecute's full context. Blocks therefore need no per-block prologue/epilogue.
	EnterRecompiledCode = armGetCurrentCodePointer();
	armAsm->B(&repin_and_dispatch);

	// UnmappedRecLUTPage: target for every word of an unmapped guest page.
	UnmappedRecLUTPage = armGetCurrentCodePointer();
	armAsm->Bind(&unmapped_lbl);
	armEmitCall(reinterpret_cast<const void*>(recExitUnmapped));
	armAsm->B(&repin_and_dispatch);

	// DispatchBlockDiscard / DispatchPageReset: the tails of a manually-protected block's
	// entry checksum (see recEmitManualProtection). The checksum prologue has already loaded
	// x0 = startpc and x1 = block size (bytes) and branches here on failure; we run the C
	// helper, then re-dispatch (the slot now points back at JITCompile, so it recompiles).
	DispatchBlockDiscard = armGetCurrentCodePointer();
	armEmitCall(reinterpret_cast<const void*>(dyna_block_discard));
	armAsm->B(&repin_and_dispatch);

	DispatchPageReset = armGetCurrentCodePointer();
	armEmitCall(reinterpret_cast<const void*>(dyna_page_reset));
	armAsm->B(&repin_and_dispatch);

	recPtr = armEndBlock();
	{
		const u8* dr = static_cast<const u8*>(DispatcherReg);
		const u8* drd = static_cast<const u8*>(DispatcherRegDirect);
		const u8* drdm = static_cast<const u8*>(DispatcherRegDirectMono);
		const u8* de = static_cast<const u8*>(DispatcherEvent);
		const u8* jc = static_cast<const u8*>(JITCompile);
		const u8* ec = static_cast<const u8*>(EnterRecompiledCode);
		const u8* um = static_cast<const u8*>(UnmappedRecLUTPage);
		const u8* dd = static_cast<const u8*>(DispatchBlockDiscard);
		const u8* dp = static_cast<const u8*>(DispatchPageReset);
		Armee2PerfMapEmit(dr, drd - dr, "ee_DispatcherReg");
		Armee2PerfMapEmit(drd, drdm - drd, "ee_DispatcherRegDirect");
		Armee2PerfMapEmit(drdm, de - drdm, "ee_DispatcherRegDirectMono");
		Armee2PerfMapEmit(de, jc - de, "ee_DispatcherEvent");
		Armee2PerfMapEmit(jc, ec - jc, "ee_JITCompile");
		Armee2PerfMapEmit(ec, um - ec, "ee_EnterRecompiledCode");
		Armee2PerfMapEmit(um, dd - um, "ee_UnmappedRecLUTPage");
		Armee2PerfMapEmit(dd, dp - dd, "ee_DispatchBlockDiscard");
		Armee2PerfMapEmit(dp, recPtr - dp, "ee_DispatchPageReset");
		if (s_ee_perf_map)
			std::fflush(s_ee_perf_map);
	}
}

// Emit a block's tail: charge the block's scaled guest cycles, then the inline event
// test. Mirrors iR5900.cpp iBranchTest (dynamic-target form): if (s64)(cycle -
// nextEventCycle) < 0 there is no event due, so jump straight back into the dispatcher
// (DispatcherReg re-reads cpuRegs.pc and chains into the next block); otherwise fall
// to DispatcherEvent to service events first. `add_cycles` is false for interpreter
// single-step blocks, which charge their own cycles inside intExecuteOneInst.
// `waitloop_selfpc`: non-zero marks this block as a detected wait/idle loop with
// the given start PC. The tail then checks whether the branch was taken back to
// the loop start and, if so, bumps cpuRegs.cycle up to nextEventCycle so the next
// event fires after one iteration instead of the EE busy-spinning host-side until
// the event (the main EE-at-99%/heat case for polling loops).
// `force_event`: mirror x86 recBranchCall — always run the event test (jump to
// DispatcherEvent) after this block instead of continuing straight on when no event is due.
// Set for interp-step EI/ERET (recIsForcedEventTestOp) so a now-unmasked pending interrupt
// is serviced immediately. Only meaningful on the dynamic-target (!known_dispatch_pc) tail.
// `two_way` (with `taken_pc` / `fall_pc`): the block ends in a conditional branch whose
// two possible successors are compile-time constants (the condition is runtime, the
// targets are not). Instead of funnelling through DispatcherReg — which recomputes the
// recLUT lookup from cpuRegs.pc and ends in ONE indirect `br` shared by every block exit
// in the program (poorly predicted) — compare cpuRegs.pc
// against each successor and tail through that successor's own recLUT slot, exactly like
// the known-PC tail (recEmitDispatchToKnownPc, so SMC invalidation stays safe: still an
// indirect jump through the slot, never a direct block->block link). Each exit gets its
// own branch-predictor entry. If cpuRegs.pc matches neither (e.g. an inline-interpreted
// delay-slot op raised an exception and redirected PC), fall back to DispatcherReg.
static void recEmitEventTestAndDispatch(u32 scaled_cycles, bool add_cycles, bool known_dispatch_pc, u32 dispatch_pc,
	u32 waitloop_selfpc = 0, bool force_event = false, bool two_way = false, u32 taken_pc = 0, u32 fall_pc = 0,
	bool two_way_delay_safe = false, bool two_way_has_taken_flag = false, bool deferred_pc = false,
	bool reg_dispatch_w15 = false)
{
	armAsm->Ldr(RXARG1, a64::MemOperand(RESTATEPTR, EE_CYCLE_OFFSET)); // x0 = cpuRegs.cycle (u64)
	if (add_cycles)
		armAsm->Add(RXARG1, RXARG1, scaled_cycles);
	armAsm->Ldr(RXARG2, a64::MemOperand(RESTATEPTR, EE_NEXTEVENTCYCLE_OFFSET));
	if (waitloop_selfpc != 0)
	{
		a64::Label no_bump;
		armAsm->Ldr(RWARG3, a64::MemOperand(RESTATEPTR, EE_PC_OFFSET));
		armAsm->Mov(RWARG4, waitloop_selfpc);
		armAsm->Cmp(RWARG3, RWARG4);
		armAsm->B(&no_bump, a64::ne); // branch not taken back to loop start: normal tail
		armAsm->Cmp(RXARG1, RXARG2);
		armAsm->Csel(RXARG1, RXARG2, RXARG1, a64::lt); // cycle = max(cycle, nextEventCycle)
		armAsm->Bind(&no_bump);
	}
	if (add_cycles || waitloop_selfpc != 0)
		armAsm->Str(RXARG1, a64::MemOperand(RESTATEPTR, EE_CYCLE_OFFSET));
	armAsm->Cmp(RXARG1, RXARG2);

	RecPendingFallback fallbacks[16];
	u32 num_fallbacks = 0;

	if (known_dispatch_pc)
	{
		if (deferred_pc && !force_event && waitloop_selfpc == 0)
		{
			a64::Label ev_due;
			armAsm->B(&ev_due, a64::pl);
			recEmitDispatchToKnownPc(dispatch_pc, fallbacks, &num_fallbacks);
			armAsm->Bind(&ev_due);
			armAsm->Mov(RSCRATCHADDR.W(), dispatch_pc);
			armAsm->Str(RSCRATCHADDR.W(), a64::MemOperand(RESTATEPTR, EE_PC_OFFSET));
			armEmitJmp(DispatcherEvent);
			recEmitPendingFallbacks(fallbacks, num_fallbacks);
			return;
		}
		armEmitCondBranch(a64::pl, DispatcherEvent); // event due => service before continuing
		recEmitDispatchToKnownPc(dispatch_pc, fallbacks, &num_fallbacks);
		recEmitPendingFallbacks(fallbacks, num_fallbacks);
		return;
	}

	if (two_way && !force_event)
	{
		if (deferred_pc && two_way_delay_safe && two_way_has_taken_flag && waitloop_selfpc == 0)
		{
			a64::Label ev_due;
			a64::Label not_taken;
			armAsm->B(&ev_due, a64::pl);
			armAsm->Cbz(a64::w15, &not_taken);
			recEmitDispatchToKnownPc(taken_pc, fallbacks, &num_fallbacks);
			armAsm->Bind(&not_taken);
			recEmitDispatchToKnownPc(fall_pc, fallbacks, &num_fallbacks);
			armAsm->Bind(&ev_due);
			armAsm->Mov(RSCRATCHADDR.W(), fall_pc);
			armAsm->Mov(RXVIXLSCRATCH.W(), taken_pc);
			armAsm->Cmp(a64::w15, 0);
			armAsm->Csel(RSCRATCHADDR.W(), RXVIXLSCRATCH.W(), RSCRATCHADDR.W(), a64::ne);
			armAsm->Str(RSCRATCHADDR.W(), a64::MemOperand(RESTATEPTR, EE_PC_OFFSET));
			armEmitJmp(DispatcherEvent);
			recEmitPendingFallbacks(fallbacks, num_fallbacks);
			return;
		}
		armEmitCondBranch(a64::pl, DispatcherEvent); // event due => service before continuing
		a64::Label not_taken;
		if (two_way_delay_safe && two_way_has_taken_flag)
		{
			armAsm->Cbz(a64::w15, &not_taken);
		}
		else
		{
			armAsm->Ldr(RWARG1, a64::MemOperand(RESTATEPTR, EE_PC_OFFSET));
			armAsm->Mov(RWARG2, taken_pc);
			armAsm->Cmp(RWARG1, RWARG2);
			armAsm->B(&not_taken, a64::ne);
		}
		recEmitDispatchToKnownPc(taken_pc, fallbacks, &num_fallbacks);
		armAsm->Bind(&not_taken);
		if (!two_way_delay_safe)
		{
			armAsm->Mov(RWARG2, fall_pc);
			armAsm->Cmp(RWARG1, RWARG2);
			armEmitCondBranch(a64::ne, DispatcherReg); // neither successor: generic lookup
		}
		recEmitDispatchToKnownPc(fall_pc, fallbacks, &num_fallbacks);
		recEmitPendingFallbacks(fallbacks, num_fallbacks);
		return;
	}

	if (reg_dispatch_w15 && !force_event)
	{
		RecJumpCacheEntry* const ic = &s_eeMonoIC[s_eeMonoICCursor++ & (kMonoICSize - 1)];
		a64::Label ev_due;
		a64::Label ic_miss;
		armAsm->B(&ev_due, a64::pl);
		armMoveAddressToReg(RXARG2, ic);
		armAsm->Ldp(a64::w3, a64::w4, a64::MemOperand(RXARG2));
		armMoveAddressToReg(a64::x5, SysMemory::GetEERec());
		armAsm->Cmp(a64::w3, a64::w15);
		armAsm->B(&ic_miss, a64::ne);
		armAsm->Add(a64::x4, a64::x4, a64::x5);
		armAsm->Br(a64::x4);
		armAsm->Bind(&ic_miss);
		armAsm->Mov(RWARG1, a64::w15);
		armEmitJmp(DispatcherRegDirectMono);
		armAsm->Bind(&ev_due);
		armAsm->Str(a64::w15, a64::MemOperand(RESTATEPTR, EE_PC_OFFSET));
		armEmitJmp(DispatcherEvent);
		return;
	}

	if (!force_event)
	{
		armEmitCondBranch(a64::mi, DispatcherReg); // N set => (cycle - nextEvent) < 0 => continue
	}
	armEmitJmp(DispatcherEvent); // force_event: unconditionally run _cpuEventTest_Shared (x86 recBranchCall)
}

// --------------------------------------------------------------------------------------
//  EEINST inst-cache (Phase 7.9 M0.2 — macro-mode analysis substrate)
// --------------------------------------------------------------------------------------
// Per-block instruction-info array, mirroring the x86 rec's s_pInstCache. The M1 COP2
// analysis passes write the EEINST_COP2_* bits here per instruction, and the macro-mode
// emit (M2/M3) reads them off g_pCurInstInfo. Indexed by (pc - startpc) >> 2.
//
// Unlike x86 (whose blocks run unbounded until a branch, so it mallocs+grows the cache),
// ARM64 blocks are capped to MAX_BLOCK_INSTS guest ops and one host page, so a fixed
// array suffices: + a branch delay slot + the x86-style end sentinel.
static constexpr u32 EE_INST_CACHE_SIZE = MAX_BLOCK_INSTS + 4;
static EEINST s_instCache[EE_INST_CACHE_SIZE];
static EEINST s_zeroInst = {};
static u32 s_eeEndBlock = 0; // first pc past the current block (x86 s_nEndBlock equiv.)

// LDL/LDR pair fusion (yaps2 1d6f80984a). One unaligned 64-bit fastmem load at the lower
// address replaces the LDL/LDR read-modify-merge dance (×2). The leading half emits it and
// sets s_eeUnalignedFused; the trailing partner (compiled next) consumes the flag. addr->x9
// (zero-extended), value->x10; a page-crossing/MMIO fault backpatches to the size-64 thunk,
// which redoes the read and resumes at the Str below. The fused range [X,X+7] is a subset of
// the bytes the two separate ops already touch, so no new fault surface.
static bool recTryFuseUnalignedLoad(u32 pc, bool is_ldl, u32 rt, u32 rs, s32 imm)
{
	if (s_eeUnalignedFused) { s_eeUnalignedFused = false; return true; } // trailing half: emit nothing

	if (rt == 0 || rt == rs || s_eeCompilingDelaySlot || !CHECK_FASTMEM ||
		(pc + 4) >= s_eeEndBlock || vtlb_IsFaultingPC(pc) || vtlb_IsFaultingPC(pc + 4))
		return false;

	const u32 partner = memRead32(pc + 4);
	const u32 partnerOp = partner >> 26;
	const u32 partnerRt = (partner >> 16) & 0x1f;
	const u32 partnerRs = (partner >> 21) & 0x1f;
	const s32 partnerImm = static_cast<s16>(partner & 0xffff);
	const u32 wantOp = is_ldl ? 0x1bu : 0x1au; // LDL(0x1A) pairs with LDR(0x1B), either order
	const s32 ldlImm = is_ldl ? imm : partnerImm;
	const s32 ldrImm = is_ldl ? partnerImm : imm;
	if (partnerOp != wantOp || partnerRt != rt || partnerRs != rs || (ldlImm - ldrImm) != 7)
		return false;

	armEmitEffectiveAddr(a64::w9, rs, ldrImm);
	const u8* code_start = armGetCurrentCodePointer();
	armAsm->Ldr(a64::x10, a64::MemOperand(RFASTMEMBASE, a64::x9));
	recRecordFastmem(code_start, pc, a64::w9.GetCode(), a64::x10.GetCode(), 64, /*sign*/ false, /*is_load*/ true);
	armAsm->Str(a64::x10, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt))); // low 64 bits; UD[1] preserved
	s_eeUnalignedFused = true;
	return true;
}

// 32-bit LWL/LWR pair fusion — single sign-extended 32-bit fastmem load.
static bool recTryFuseUnalignedLoad32(u32 pc, bool is_lwl, u32 rt, u32 rs, s32 imm)
{
	if (s_eeUnalignedFused) { s_eeUnalignedFused = false; return true; }

	if (rt == 0 || rt == rs || s_eeCompilingDelaySlot || !CHECK_FASTMEM ||
		(pc + 4) >= s_eeEndBlock || vtlb_IsFaultingPC(pc) || vtlb_IsFaultingPC(pc + 4))
		return false;

	const u32 partner = memRead32(pc + 4);
	const u32 partnerOp = partner >> 26;
	const u32 partnerRt = (partner >> 16) & 0x1f;
	const u32 partnerRs = (partner >> 21) & 0x1f;
	const s32 partnerImm = static_cast<s16>(partner & 0xffff);
	const u32 wantOp = is_lwl ? 0x26u : 0x22u; // LWL(0x22) pairs with LWR(0x26)
	const s32 lwlImm = is_lwl ? imm : partnerImm;
	const s32 lwrImm = is_lwl ? partnerImm : imm;
	if (partnerOp != wantOp || partnerRt != rt || partnerRs != rs || (lwlImm - lwrImm) != 3)
		return false;

	armEmitEffectiveAddr(a64::w9, rs, lwrImm);
	const u8* code_start = armGetCurrentCodePointer();
	armAsm->Ldrsw(a64::x10, a64::MemOperand(RFASTMEMBASE, a64::x9));
	recRecordFastmem(code_start, pc, a64::w9.GetCode(), a64::x10.GetCode(), 32, /*sign*/ true, /*is_load*/ true);
	armAsm->Str(a64::x10, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt))); // sign-extended 32->64
	s_eeUnalignedFused = true;
	return true;
}

// 32-bit SWL/SWR pair fusion — single 32-bit fastmem store.
static bool recTryFuseUnalignedStore32(u32 pc, bool is_swl, u32 rt, u32 rs, s32 imm)
{
	if (s_eeUnalignedFused) { s_eeUnalignedFused = false; return true; }

	if (s_eeCompilingDelaySlot || !CHECK_FASTMEM ||
		(pc + 4) >= s_eeEndBlock || vtlb_IsFaultingPC(pc) || vtlb_IsFaultingPC(pc + 4))
		return false;

	const u32 partner = memRead32(pc + 4);
	const u32 partnerOp = partner >> 26;
	const u32 partnerRt = (partner >> 16) & 0x1f;
	const u32 partnerRs = (partner >> 21) & 0x1f;
	const s32 partnerImm = static_cast<s16>(partner & 0xffff);
	const u32 wantOp = is_swl ? 0x2eu : 0x2au; // SWL(0x2A) pairs with SWR(0x2E)
	const s32 swlImm = is_swl ? imm : partnerImm;
	const s32 swrImm = is_swl ? partnerImm : imm;
	if (partnerOp != wantOp || partnerRt != rt || partnerRs != rs || (swlImm - swrImm) != 3)
		return false;

	armEmitEffectiveAddr(a64::w9, rs, swrImm);
	armAsm->Ldr(a64::w10, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt)));
	const u8* code_start = armGetCurrentCodePointer();
	armAsm->Str(a64::w10, a64::MemOperand(RFASTMEMBASE, a64::x9));
	recRecordFastmem(code_start, pc, a64::w9.GetCode(), a64::w10.GetCode(), 32, /*sign*/ false, /*is_load*/ false);
	s_eeUnalignedFused = true;
	return true;
}

// SDL/SDR pair fusion (yaps2 5f44e772d0) — the store twin of the load fusion above. One
// unaligned 64-bit fastmem store of GPR[rt] at the lower address. rt==0 stores the always-
// zero GPR[0]. Value is parked in x10 before the (faulting) Str so the size-64 store thunk
// redoes it from the recorded data register.
static bool recTryFuseUnalignedStore(u32 pc, bool is_sdl, u32 rt, u32 rs, s32 imm)
{
	if (s_eeUnalignedFused) { s_eeUnalignedFused = false; return true; } // trailing half: emit nothing

	if (s_eeCompilingDelaySlot || !CHECK_FASTMEM ||
		(pc + 4) >= s_eeEndBlock || vtlb_IsFaultingPC(pc) || vtlb_IsFaultingPC(pc + 4))
		return false;

	const u32 partner = memRead32(pc + 4);
	const u32 partnerOp = partner >> 26;
	const u32 partnerRt = (partner >> 16) & 0x1f;
	const u32 partnerRs = (partner >> 21) & 0x1f;
	const s32 partnerImm = static_cast<s16>(partner & 0xffff);
	const u32 wantOp = is_sdl ? 0x2du : 0x2cu; // SDL(0x2C) pairs with SDR(0x2D), either order
	const s32 sdlImm = is_sdl ? imm : partnerImm;
	const s32 sdrImm = is_sdl ? partnerImm : imm;
	if (partnerOp != wantOp || partnerRt != rt || partnerRs != rs || (sdlImm - sdrImm) != 7)
		return false;

	armEmitEffectiveAddr(a64::w9, rs, sdrImm);
	armAsm->Ldr(a64::x10, a64::MemOperand(RESTATEPTR, EE_GPR_OFFSET(rt)));
	const u8* code_start = armGetCurrentCodePointer();
	armAsm->Str(a64::x10, a64::MemOperand(RFASTMEMBASE, a64::x9));
	recRecordFastmem(code_start, pc, a64::w9.GetCode(), a64::x10.GetCode(), 64, /*sign*/ false, /*is_load*/ false);
	s_eeUnalignedFused = true;
	return true;
}

// Forward pre-scan of the block range, mirroring the x86 rec's s_nEndBlock walk
// (ix86-32/iR5900.cpp:2292) but matching THIS rec's actual block boundaries so the
// EEINST indices line up with what the emit loop below compiles. It over-approximates
// safely: it ends only at a control-flow op (branch/jump + delay slot), a host-page
// boundary, or the instruction cap — exactly the emit loop's terminators *except* the
// "un-compilable op ends the block early" case, which only makes the real block shorter.
// So the scanned range is always >= the emitted range, keeping every g_pCurInstInfo
// index in bounds. (No compile is attempted here — it is pure opcode inspection.)
static u32 recScanBlockEnd(u32 startpc, bool* out_has_cop2 = nullptr)
{
	u32 pc = startpc;
	u32 count = 0;
	bool has_cop2 = false;
	for (;;)
	{
		// Host-page boundary — same single-page-per-block rule as the emit loop.
		if (pc != startpc && (pc & ~__pagemask) != (startpc & ~__pagemask))
			break;

		if (count >= MAX_BLOCK_INSTS)
			break;

		const u32 op = memRead32(pc);
		const u32 op26 = op >> 26;
		if (op26 == 022 || op26 == 066 || op26 == 076) // COP2 / LQC2 / SQC2
			has_cop2 = true;
		count++;

		// Branch / branch-likely: the block ends after the delay slot (pc += 8), exactly
		// as the emit loop terminates. (A J/JAL/JR/JALR/Bcc or a likely Bccl.)
		if (recIsHandledBranch(op) || recIsLikelyBranch(op))
		{
			const u32 dop26 = memRead32(pc + 4) >> 26;
			if (dop26 == 022 || dop26 == 066 || dop26 == 076)
				has_cop2 = true;
			pc += 8;
			break;
		}

		pc += 4;
	}
	if (out_has_cop2)
		*out_has_cop2 = has_cop2;
	return pc;
}

// --------------------------------------------------------------------------------------
//  Block compiler (Phase 4.3 / 4.4)
// --------------------------------------------------------------------------------------
// Compile a straight-line run starting at startpc into one host block and install its
// entry into the recLUT slot for startpc. Unlike the Phase 4.3 version this block has
// NO prologue/epilogue and never RETs — RESTATEPTR is pinned once by EnterRecompiledCode
// and the block ends by branching into the dispatcher (via recEmitEventTestAndDispatch).
// The run:
//   - emits straight-line ops we can codegen inline;
//   - stops at the first control-flow op we have a generator for (branch + delay slot),
//     the branch generator having written cpuRegs.pc;
//   - if the *first* op is one we can't codegen, emits a one-shot block that single-steps
//     it through the interpreter (intExecuteOneInst handles its own PC/delay/cycles);
//   - otherwise ends at the next un-compilable op (or the length cap), writing cpuRegs.pc
//     so the next dispatch resumes there.

// Thunk carving for fastmem backpatch (FASTMEM F2). Carves a scratch code region from the
// EE code buffer with NO const pool, so armEmitJmp/armEmitCall inside the thunk inline the
// target through x16 rather than routing via a trampoline (x16 is scratch, clobbered by the
// call anyway). Thunks are permanent — they live until the next recResetRaw. Called only
// from the fault handler (vtlb_DynBackpatchLoadStore), never mid-block-emit.
u8* recBeginThunk()
{
	if (recPtr >= recPtrEnd)
		eeRecNeedsReset = true;
	armSetAsmPtr(recPtr, recPtrEnd - recPtr, nullptr);
	recPtr = armStartBlock();
	return recPtr;
}

u8* recEndThunk()
{
	u8* block_end = armEndBlock();
	pxAssert(block_end < recPtrEnd);
	recPtr = block_end;
	return block_end;
}

static void recRecompile(u32 startpc)
{
	armFprCacheReset();
	const u64 _ee_recomp_t0 = Armee2EeProfEnabled() ? Armee2EeThreadNs() : 0;
	struct EeRecompGuard
	{
		u64 start;
		~EeRecompGuard()
		{
			if (start)
			{
				const u64 now = Armee2EeThreadNs();
				s_prof_ee_recomp_ns += now - start;
				s_prof_ee_recomp_cnt++;
				Armee2EeProfFlushIfDue(true);
			}
		}
	} _recomp_guard{_ee_recomp_t0};
	const u32 hw_startpc = recHWAddr(startpc);

	// Reset the whole cache if the emit cursor has run within one block's worth of the
	// constant-pool tail. Doing it here (before emitting) is safe: the dispatcher stubs
	// regenerate byte-identically at the same addresses, so the JITCompile stub this
	// call returns into is unchanged. Mirrors x86 recRecompile.
	if (recPtr >= recPtrEnd - RECOMPILE_HEADROOM)
		eeRecNeedsReset = true;

	if (hw_startpc == VMManager::Internal::GetCurrentELFEntryPoint())
	{
		VMManager::Internal::EntryPointCompilingOnCPUThread();
	}

	if (eeRecNeedsReset)
		recResetRaw();

	armSetAsmPtr(recPtr, recPtrEnd - recPtr, &s_const_pool);
	u8* const entry = armStartBlock(8);

	if (hw_startpc == EELOAD_START)
	{
		const u32 mainjump = memRead32(EELOAD_START + 0x9c);
		if (mainjump >> 26 == 3) // JAL
			g_eeloadMain = ((EELOAD_START + 0xa0) & 0xf0000000U) | ((mainjump << 2) & 0x0fffffffu);
	}

	if (g_eeloadMain && hw_startpc == recHWAddr(g_eeloadMain))
	{
		armEmitCall(reinterpret_cast<const void*>(eeloadHook));
		if (VMManager::Internal::IsFastBootInProgress())
		{
			const u32 typeAexecjump = memRead32(EELOAD_START + 0x470);
			const u32 typeBexecjump = memRead32(EELOAD_START + 0x5b0);
			const u32 typeCexecjump = memRead32(EELOAD_START + 0x618);
			const u32 typeDexecjump = memRead32(EELOAD_START + 0x600);
			if ((typeBexecjump >> 26 == 3) || (typeCexecjump >> 26 == 3) || (typeDexecjump >> 26 == 3))
				g_eeloadExec = EELOAD_START + 0x2b8;
			else if (typeAexecjump >> 26 == 3)
				g_eeloadExec = EELOAD_START + 0x170;
			else
				Console.WriteLn("recRecompile: Could not enable launch arguments for fast boot mode; unidentified BIOS version! Please report this to the PCSX2 developers.");
		}
	}

	if (g_eeloadExec && hw_startpc == recHWAddr(g_eeloadExec))
	{
		armEmitCall(reinterpret_cast<const void*>(eeloadHook2));
	}

	u32 pc = startpc;
	u32 endpc = startpc;
	u32 raw_cycles = 0;
	// EE memory-speed multiplier: when the COP0 Config.DIE (i-cache enable) bit is clear, every
	// EE instruction costs double cycles. Read at compile time, matching the x86 rec's per-op
	// accounting in recompileNextInstruction (iR5900.cpp). Without it cpuRegs.cycle advances at
	// half rate whenever DIE is clear, so the EE runs ahead of the GS/VU/IOP/VBlank schedule.
	const u32 ee_cycle_mult = 2 - ((cpuRegs.CP0.n.Config >> 18) & 0x1);
	// Per-op cycle cost incl. the x86 rec's NOP special-case (a real NOP is treated as ~9 cycles).
	const auto eeOpCycles = [ee_cycle_mult](u32 opc) -> u32 {
		return (opc == 0 ? 9u : static_cast<u32>(R5900::GetInstruction(opc).cycles)) * ee_cycle_mult;
	};
	u32 compiled = 0;
	bool interp_step = false;
	bool force_event_test = false; // interp-step EI/ERET: force a post-op event test (x86 recBranchCall)
	bool known_dispatch_pc = false;
	u32 dispatch_pc = 0;
	bool deferred_pc = false; // skip writing cpuRegs.pc on the fast path (emitted in cold ev_due stub)
	bool two_way_dispatch = false; // conditional branch with two static successors
	bool two_way_delay_safe = false;
	bool two_way_has_taken_flag = false;
	bool reg_dispatch_w15 = false; // JR/JALR direct dispatch via w15 -> DispatcherRegDirect
	u32 two_way_taken = 0;
	u32 two_way_fall = 0;
	s_pendingLinks.clear();
	u32 waitloop_selfpc = 0;
	u32 waitloop_ops[REC_WAITLOOP_MAX_OPS];
	u32 waitloop_num_ops = 0;
	bool waitloop_possible = true;
	RecGprConstState const_state;
	RecGprCacheState cache_state;

	// Macro mode (M2): reset the per-block "contains an interlocked COP2 op" flag. Set by
	// COP2_Interlock during emit, baked into the VU0 ExecuteBlockJIT `interlocked` arg.
	s_nBlockInterlocked = false;

	// Build the per-block EEINST inst-cache (Phase 7.9 M0.2). Pre-scan the block range
	// and clear one EEINST slot per instruction so the M1 COP2 analysis passes have a
	// place to write and the emit loop can expose a g_pCurInstInfo per op. No emit/
	// behavior change yet — the flags computed here are not consumed until M3.
	bool block_has_cop2 = false;
	s_eeEndBlock = recScanBlockEnd(startpc, &block_has_cop2);
	// Sweep any LDL/LDR·SDL/SDR fusion residue from an aborted prior compile (the per-pair
	// gate otherwise guarantees the partner is consumed in the same block).
	s_eeUnalignedFused = false;
	if (block_has_cop2)
	{
		u32 ninst = (s_eeEndBlock - startpc) >> 2;
		if (ninst >= EE_INST_CACHE_SIZE)
			ninst = EE_INST_CACHE_SIZE - 1; // can't happen (range is capped) — defensive
		std::memset(s_instCache, 0, sizeof(EEINST) * (ninst + 1)); // +1: end sentinel
	}

	// Phase 7.9 M1 — COP2 macro-mode analysis passes. Only worth running when the block
	// actually contains COP2 / LQC2 / SQC2 ops (mirrors the x86 rec's has_cop2_instructions
	// gate). The passes write the EEINST_COP2_* bits into s_instCache using the no-offset
	// convention (base = s_instCache, instruction at pc -> s_instCache[(pc-startpc)>>2]),
	// matching the per-op g_pCurInstInfo the emit loop hands out below. The flags are
	// computed-ready but NOT consumed yet (consumption starts in M3) — no behavior change.
	// Call order matches x86 (MicroFinish then, under vuFlagHack, FlagHack).
	struct RecSideExit
	{
		u32 target_pc = 0;
		u32 raw_cycles = 0;
		RecGprCacheState gpr_cache;
		u8 fpr_guest[8] = {};
		u8 fpr_dirty[8] = {};
		a64::Label label;
	};
	static constexpr u32 kMaxSideExits = 4; // Cap at 4 to protect A73 64KB L1i & 48-entry L1 BTB
	static constexpr u32 kMaxSuperblockInsts = 128;
	RecSideExit side_exits[kMaxSideExits];
	u32 num_side_exits = 0;

	if (block_has_cop2)
	{
		R5900::COP2MicroFinishPass().Run(startpc, s_eeEndBlock, s_instCache);
		if (EmuConfig.Speedhacks.vuFlagHack)
			R5900::COP2FlagHackPass().Run(startpc, s_eeEndBlock, s_instCache);

		eeDumpCOP2AnnotatedBlock(startpc, s_eeEndBlock, s_instCache); // M1.3 (env-gated)
	}

	for (;;)
	{
		// Keep every block within a single host RAM page so its SMC protection mode (see
		// recEmitManualProtection) governs the whole block, and so a page-fault clear of
		// the block's page always hits the block's start slot. (A branch's delay slot may
		// still spill one word into the next page — an accepted corner, as on x86.)
		if (pc != startpc && (pc & ~__pagemask) != (startpc & ~__pagemask))
		{
			recVUMacroEndRun();
			recEmitWritePc(pc);
			known_dispatch_pc = true;
			dispatch_pc = pc;
			break;
		}

		const u32 op = memRead32(pc);

		// Point g_pCurInstInfo at this instruction's EEINST slot (M0.2). The pre-scan
		// guarantees the index is in bounds (its range >= the emitted range); clamp
		// defensively all the same. Consumed by the macro-mode COP2 emit from M3 on.
		if (block_has_cop2)
		{
			u32 idx = (pc - startpc) >> 2;
			if (idx >= EE_INST_CACHE_SIZE)
				idx = EE_INST_CACHE_SIZE - 1;
			g_pCurInstInfo = &s_instCache[idx];
		}
		else
		{
			g_pCurInstInfo = &s_zeroInst;
		}

		// COP0 DI — the interrupt-disable must take effect one instruction LATE, exactly as
		// the x86 recDI (iCOP0.cpp): emit the *following* guest instruction first, then the
		// Status.EIE clear. Without this delay several games disable IRQs one op too early
		// and hang at boot (Jak X, Namco 50th Anniversary, SpongeBob the Movie / Battle for
		// Bikini Bottom, The Incredibles (+ Rise of the Underminer), Soukou Kihei Armodyne,
		// Garfield: Saving Arlene, Tales of Fandom Vol. 2). The delayed op is emitted
		// straight-line in program order (recEmitOp), then recEmitCop0DI; the pair advances
		// pc by 8. A DI in a branch delay slot never reaches here (delay slots go through
		// recEmitOp, where DI inline-interprets immediately — matching x86's
		// g_recompilingDelaySlot path). If the following op can't be safely spliced inline
		// (control-flow / PC-writing / exception / cycle-sensitive), fall through to end the
		// block at DI and single-step it (rare; DI then applies immediately).
		if (recIsCop0DI(op))
		{
			recVUMacroEndRun();
			const u32 next_op = memRead32(pc + 4);
			if (!recIsHandledBranch(next_op) && !recIsLikelyBranch(next_op) &&
				!recCop0DelayOpUnsafe(next_op))
			{
				raw_cycles += eeOpCycles(op);

				// Compile the delayed instruction (point g_pCurInstInfo at its slot for any
				// analysis-driven emit), then apply DI after it has executed.
				{
					u32 nidx = ((pc + 4) - startpc) >> 2;
					if (nidx >= EE_INST_CACHE_SIZE)
						nidx = EE_INST_CACHE_SIZE - 1;
					g_pCurInstInfo = &s_instCache[nidx];
				}
				recEmitOp(next_op, const_state, cache_state, pc + 4);
				recVUMacroEndRun();
				recEmitCop0DI();
				raw_cycles += eeOpCycles(next_op);

				// A block containing a DI is not a poll loop.
				waitloop_possible = false;
				pc += 8;
				endpc = pc;
				compiled += 2;
				if (compiled >= MAX_BLOCK_INSTS)
				{
					known_dispatch_pc = true;
					dispatch_pc = pc;
					deferred_pc = true;
					break;
				}
				continue;
			}
			// else: fall through — recTranslateOpOptimized(DI) returns false below, so the
			// block ends here / single-steps DI (no cycles charged for DI on this path).
		}

		// MIPS trap ops (TGE/TLT/TEQ/TNE + immediate forms). Native, block-conditional:
		// emit a compare and, when the trap is NOT taken (the overwhelmingly common case),
		// branch over the raise block and STAY in-block — no block-terminate, no dispatch
		// round-trip (the regression that made these single-step every execution). On the
		// rare taken path we run the interpreter op (which raises via cpuException, setting
		// cpuRegs.pc to the exception vector), commit the block's cycles, and tail into the
		// dispatcher — mirroring x86's recBranchCall, but only for the taken path. We must
		// make memory authoritative first (the compare reads guest GPRs; the taken path's
		// interpreter reads cpuRegs), so flush + kill the GPR/const cache exactly as a
		// block-terminating branch does.
		// FlushCache / iFlushCache syscall skip (x86 recSYSCALL, ix86-32/iR5900.cpp) — MUST run
		// before the generic SPECIAL SYSCALL fast path below so FlushCache isn't dead-coded!
		if ((op >> 26) == 0 && (op & 0x3f) == 0x0C && // SPECIAL / SYSCALL
			const_state.known[3] &&
			(((const_state.value[3] & 0xFF) == 0x64) || ((const_state.value[3] & 0xFF) == 0x68)))
		{
			recVUMacroEndRun();
			raw_cycles += 5650; // flat, unscaled — the syscall body is not emitted (cache unmodelled)
			pc += 4;
			endpc = pc;
			if (++compiled >= MAX_BLOCK_INSTS)
			{
				known_dispatch_pc = true;
				dispatch_pc = pc;
				deferred_pc = true;
				break;
			}
			continue;
		}

		if (op == 0x0000000cu) // SPECIAL SYSCALL — direct call skips intExecuteOneInst wrapper
		{
			recVUMacroEndRun();
			raw_cycles += eeOpCycles(op);
			recCacheFlushAll(cache_state);
			recCacheKillAll(cache_state);
			armFprCacheFlushAll();
			armFprCacheKillAll();
			recConstKillAll(const_state);
			recEmitWritePc(pc + 4);
			armEmitCall(reinterpret_cast<const void*>(R5900::Interpreter::OpcodeImpl::SYSCALL));
			endpc = pc + 4;
			known_dispatch_pc = false;
			force_event_test = false;
			break;
		}

		if (op == 0x42000018u) // COP0 ERET — native return from exception + force event test
		{
			recVUMacroEndRun();
			raw_cycles += eeOpCycles(op);
			recEmitCop0ERET();
			endpc = pc + 4;
			known_dispatch_pc = false;
			force_event_test = true;
			break;
		}

		if (op == 0x42000038u) // COP0 EI — native set EIE=1 + force event test
		{
			recVUMacroEndRun();
			raw_cycles += eeOpCycles(op);
			recEmitCop0EI();
			pc += 4;
			endpc = pc;
			recEmitWritePc(pc);
			known_dispatch_pc = true;
			dispatch_pc = pc;
			force_event_test = true;
			break;
		}

		if (recIsTrap(op))
		{
			recVUMacroEndRun();
			raw_cycles += eeOpCycles(op);
			recCacheFlushAll(cache_state);
			recCacheKillAll(cache_state);
			armFprCacheFlushAll();
			armFprCacheKillAll();
			recConstKillAll(const_state);

			a64::Label skip;
			recEmitTrapCompareIfTrap(op, &skip);     // compare + B(skip) when NOT taken
			recEmitWritePc(pc + 4);                  // trap() does pc-=4 -> EPC = trap pc
			recEmitInterpInline(op);                 // trap taken: raise -> cpuRegs.pc = vector
			recEmitCommitBlockCycles(raw_cycles);    // commit cycles incl. the trap
			armEmitJmp(DispatcherEvent);             // event test + re-dispatch from cpuRegs.pc
			armAsm->Bind(&skip);                     // NOT taken: fall through, stay in-block

			waitloop_possible = false;               // a block with a trap is not a poll loop
			pc += 4;
			endpc = pc;
			if (++compiled >= MAX_BLOCK_INSTS)
			{
				known_dispatch_pc = true;
				dispatch_pc = pc;
				deferred_pc = true;
				break;
			}
			continue;
		}

		if (recIsHandledBranch(op))
		{
			recVUMacroEndRun();
			// Terminate the block: branch generator + delay slot + dispatch tail.
			raw_cycles += eeOpCycles(op);
			known_dispatch_pc = recGetKnownBranchTarget(op, pc, const_state, &dispatch_pc);
			if (!known_dispatch_pc)
				two_way_dispatch = recGetStaticBranchTargets(op, pc, &two_way_taken, &two_way_fall);
			const u32 delay_op = memRead32(pc + 4);
			two_way_delay_safe = recDelayOpCannotRedirectPc(delay_op, pc + 4);

			// Side-exit superblock: for a forward non-linking conditional branch within the
			// same 4 KB page, keep GPR/FPR/const caches LIVE on the fall-through path and
			// defer cache flush + cycle commit + event test to a cold taken side-exit stub.
			{
				const u32 bopc = op >> 26;
				const u32 brs = (op >> 21) & 0x1f;
				const u32 brt = (op >> 16) & 0x1f;
				const bool is_cond_nonlink =
					((bopc == 0x04 || bopc == 0x05) && brs != brt) ||
					bopc == 0x06 || bopc == 0x07 ||
					(bopc == 0x01 && (brt == 0x00 || brt == 0x01)) ||
					(bopc == 0x11 && brs == 0x08 && (brt == 0x00 || brt == 0x01));
				const bool is_uncond_nonlink =
					(bopc == 0x04 && brs == brt) || bopc == 0x02;
				const u32 next_pc = pc + 8;
				if (is_uncond_nonlink && known_dispatch_pc && two_way_delay_safe &&
					dispatch_pc > next_pc && (compiled + 4) < kMaxSuperblockInsts &&
					((dispatch_pc & ~__pagemask) == (startpc & ~__pagemask)))
				{
					bool next_has_cop2 = false;
					const u32 next_end = recScanBlockEnd(dispatch_pc, &next_has_cop2);
					if (!next_has_cop2 && next_end > dispatch_pc &&
						((next_end - startpc) >> 2) < (EE_INST_CACHE_SIZE - 1))
					{
						raw_cycles += eeOpCycles(delay_op);
						recEmitOp(delay_op, const_state, cache_state, pc + 4);

						known_dispatch_pc = false;
						two_way_dispatch = false;
						two_way_has_taken_flag = false;
						waitloop_possible = false;
						block_has_cop2 = false;
						pc = dispatch_pc;
						if (pc > endpc)
							endpc = pc;
						compiled += 2;
						s_eeEndBlock = next_end;
						continue;
					}
				}
				if (is_cond_nonlink && two_way_dispatch && two_way_delay_safe &&
					two_way_taken > next_pc && num_side_exits < kMaxSideExits &&
					(compiled + 4) < kMaxSuperblockInsts &&
					((next_pc & ~__pagemask) == (startpc & ~__pagemask)))
				{
					bool next_has_cop2 = false;
					const u32 next_end = recScanBlockEnd(next_pc, &next_has_cop2);
					if (!(next_end > next_pc && ((next_end - startpc) >> 2) < (EE_INST_CACHE_SIZE - 1)))
						next_has_cop2 = true;

					if (!next_has_cop2)
					{
						const int br_rs_idx = (bopc == 0x11) ? -1 : recCacheFind(cache_state, brs);
						const int br_rt_idx = (bopc == 0x11) ? -1 : recCacheFind(cache_state, brt);
						const int br_rs_host = br_rs_idx >= 0 ? REC_GPR_CACHE_REGS[br_rs_idx] : -1;
						const int br_rt_host = br_rt_idx >= 0 ? REC_GPR_CACHE_REGS[br_rt_idx] : -1;
						bool wrote_taken = false;
						recEmitBranch(op, pc, br_rs_host, br_rt_host, true, &wrote_taken, /*write_pc*/ false);
						if (wrote_taken)
						{
							raw_cycles += eeOpCycles(delay_op);
							recEmitOp(delay_op, const_state, cache_state, pc + 4);

							RecSideExit& se = side_exits[num_side_exits++];
							se.target_pc = two_way_taken;
							se.raw_cycles = raw_cycles;
							se.gpr_cache = cache_state;
							armFprCacheSnapshot(se.fpr_guest, se.fpr_dirty);
							armAsm->Cbnz(a64::w15, &se.label);

							// Reset block-end state for the fall-through continuation.
							known_dispatch_pc = false;
							two_way_dispatch = false;
							two_way_has_taken_flag = false;
							waitloop_possible = false;
							block_has_cop2 = false;
							pc = next_pc;
							if (next_pc > endpc)
								endpc = next_pc;
							compiled += 2;
							s_eeEndBlock = next_end;
							continue;
						}
					}
				}
			}

			// Detect wait-loop BEFORE emitting the branch so non-waitloop blocks can defer
			// writing cpuRegs.pc into the cold event-due stub.
			{
				const u32 opc = op >> 26;
				const u32 looptarget = (opc == 0x02) ?
					(((op & 0x03ffffff) << 2) | ((pc + 4) & 0xf0000000u)) :
					((pc + 4) + (static_cast<u32>(static_cast<s32>(static_cast<s16>(op))) << 2));
				const u32 cond_reads = recBranchConditionReads(op);
				const bool unconditional = recBranchIsUnconditional(op);

				if (looptarget == startpc && waitloop_possible && waitloop_num_ops == compiled &&
					cond_reads != 0xffffffffu && (unconditional || EmuConfig.Speedhacks.WaitLoop) &&
					recWaitLoopBodyIsPure(waitloop_ops, waitloop_num_ops, cond_reads, delay_op))
				{
					waitloop_selfpc = startpc;
				}
			}

			const bool is_jr_jalr = ((op >> 26) == 0 && ((op & 0x3f) == 0x08 || (op & 0x3f) == 0x09));
			reg_dispatch_w15 = is_jr_jalr && !known_dispatch_pc && (waitloop_selfpc == 0) && two_way_delay_safe;
			const bool can_defer_pc = reg_dispatch_w15 ||
				((waitloop_selfpc == 0) && two_way_delay_safe && (known_dispatch_pc || two_way_dispatch));
			deferred_pc = can_defer_pc && !reg_dispatch_w15;

			const int br_rs_idx = recCacheFind(cache_state, (op >> 21) & 0x1f);
			const int br_rt_idx = recCacheFind(cache_state, (op >> 16) & 0x1f);
			const int br_rs_host = br_rs_idx >= 0 ? REC_GPR_CACHE_REGS[br_rs_idx] : -1;
			const int br_rt_host = br_rt_idx >= 0 ? REC_GPR_CACHE_REGS[br_rt_idx] : -1;
			recEmitBranch(op, pc, br_rs_host, br_rt_host,
				two_way_dispatch && two_way_delay_safe, &two_way_has_taken_flag, !can_defer_pc);
			if (can_defer_pc && two_way_dispatch && !two_way_has_taken_flag)
				deferred_pc = false; // safety guard (shouldn't happen for handled two_way ops)
			{
				const u32 bopc = op >> 26;
				const u32 brt = (op >> 16) & 0x1f;
				const u32 brd = (op >> 11) & 0x1f;
				const u32 bfunct = op & 0x3f;
				if (bopc == 0x03 || (bopc == 0x01 && (brt == 0x10 || brt == 0x11)))
					recCacheDiscardGuest(cache_state, 31);
				else if (bopc == 0x00 && bfunct == 0x09)
					recCacheDiscardGuest(cache_state, brd);
			}
			recConstApplyBranchLink(op, pc, const_state);

			raw_cycles += eeOpCycles(delay_op);
			if ((delay_op >> 26) == 0x12) { armFprCacheFlushAll(); armFprCacheKillAll(); }
			recEmitOp(delay_op, const_state, cache_state, pc + 4); // delay slot — keeps warm GPR cache
			recCacheFlushAll(cache_state);
			recCacheKillAll(cache_state);
			armFprCacheFlushAll();
			armFprCacheKillAll();
			endpc = pc + 8;
			break;
		}

		if (recIsLikelyBranch(op))
		{
			recVUMacroEndRun();
			// Branch-likely: delay slot executes ONLY when taken. Emit the condition
			// test + PC select, then jump over the delay-slot code when not taken.
			// The cache/const state diverges across the two paths, so it is flushed
			// and discarded inside the taken path before the skip label.
			raw_cycles += eeOpCycles(op);

			const u32 btarget = (pc + 4) + (static_cast<u32>(static_cast<s32>(static_cast<s16>(op))) << 2);
			const u32 fallthrough = pc + 8;

			const u32 bl_opc = op >> 26;
			const int bl_rs_idx = (bl_opc == 0x10 || bl_opc == 0x11 || bl_opc == 0x12) ? -1 : recCacheFind(cache_state, (op >> 21) & 0x1f);
			const int bl_rt_idx = (bl_opc == 0x14 || bl_opc == 0x15) ? recCacheFind(cache_state, (op >> 16) & 0x1f) : -1;
			const int bl_rs_host = bl_rs_idx >= 0 ? REC_GPR_CACHE_REGS[bl_rs_idx] : -1;
			const int bl_rt_host = bl_rt_idx >= 0 ? REC_GPR_CACHE_REGS[bl_rt_idx] : -1;
			const a64::Condition taken = armEmitBranchLikelyTest(op, btarget, fallthrough, bl_rs_host, bl_rt_host);
			recCacheFlushAll(cache_state);
			recCacheKillAll(cache_state);
			armFprCacheFlushAll();
			armFprCacheKillAll();
			recConstKillAll(const_state);

			const u32 delay_op = memRead32(pc + 4);
			two_way_delay_safe = recDelayOpCannotRedirectPc(delay_op, pc + 4);
			raw_cycles += eeOpCycles(delay_op);
			if (delay_op != 0)
			{
				a64::Label skip_delay;
				armAsm->B(&skip_delay, a64::InvertCondition(taken));
				if ((delay_op >> 26) == 0x12) { armFprCacheFlushAll(); armFprCacheKillAll(); }
				recEmitOp(delay_op, const_state, cache_state, pc + 4);
				recCacheFlushAll(cache_state);
				recCacheKillAll(cache_state);
				armFprCacheFlushAll();
				armFprCacheKillAll();
				recConstKillAll(const_state);
				armAsm->Bind(&skip_delay);
			}
			endpc = pc + 8;
			two_way_dispatch = recGetStaticBranchTargets(op, pc, &two_way_taken, &two_way_fall);
			break;
		}

		// MFC0/MTC0 of Count(rd9)/PERF(rd25): commit the block's cycles (incl. this op) so
		// the read is live, clear the accumulator, then INLINE-interp in-block — instead of
		// the expensive single-step path (these were ~80% of Jackie Chan's EE fallbacks, a
		// Count busy-poll). Same commit-then-inline shape as the trap taken-path / CALLMS
		// launch; the per-op commit makes consecutive Count reads see an advancing
		// cpuRegs.cycle (no stale-value lock-up). See recCop0NeedsLiveCycle + the COP0 note
		// in recTranslateOpOptimized (where these otherwise return false to single-step).
		if (recCop0NeedsLiveCycle(op))
		{
			recVUMacroEndRun();
			raw_cycles += eeOpCycles(op);
			recEmitCommitBlockCycles(raw_cycles);
			raw_cycles = 0;
			// Flush + kill the GPR register cache / const tracking before the inline interp,
			// exactly like the trap path: MTC0 reads cpuRegs.GPR.r[rt] from memory (must be
			// authoritative) and MFC0 WRITES it — a stale cached copy in a callee-saved host
			// reg would survive the C call and shadow the Count value, silently breaking the
			// very poll loop this targets.
			recCacheFlushAll(cache_state);
			recCacheKillAll(cache_state);
			armFprCacheFlushAll();
			armFprCacheKillAll();
			recConstKillAll(const_state);
			recEmitInterpInline(op);
			waitloop_possible = false; // inline live-cycle op — not a wait-loop body
			pc += 4;
			endpc = pc;
			if (++compiled >= MAX_BLOCK_INSTS)
			{
				known_dispatch_pc = true;
				dispatch_pc = pc;
				deferred_pc = true;
				break;
			}
			continue;
		}

		// COP2 / VU0-macro ops: the cycle commit happens INSIDE the macro-mode sync helpers,
		// exactly where x86 does it (mVUSyncVU0 / the COP2_Interlock SYNC branch) and only for
		// ops that actually SYNC VU0. Stash the block's accumulated cycles (incl. this op's,
		// matching x86 order) for the handler to pass to the helper; clear the accumulator only
		// when a commit is emitted — iff the op syncs (EEINST_COP2_SYNC_VU0), which is the union
		// of both helpers' compile-time commit gate. FINISH-only / no-sync ops leave the cycles
		// in the accumulator so they ride forward (x86 keeps them in s_nBlockCycles), surviving
		// the _vu0FinishMicro cpuRegs.cycle = VU0.cycle collapse a pre-commit would have lost.
		const bool needs_cycle_flush = recOpNeedsCycleFlush(op);
		if (needs_cycle_flush)
		{
			recVUMacroEndRun();
			raw_cycles += eeOpCycles(op);
			s_cop2RawCycles = raw_cycles;
			if (recCop2IsCallms(op))
			{
				// CALLMS/CALLMSR are x86's only INTERPRETATE_COP2_FUNC ops: they commit the
				// scaled block cycles to cpuRegs.cycle and clear the accumulator
				// (scaleblockcycles_clear) BEFORE the inline interpreter runs vu0ExecMicro,
				// which sets VU0.cycle = cpuRegs.cycle — so the launched VU0 microprogram sees
				// the committed EE time. The native FINISH macro ops correctly ride cycles
				// forward (mVUFinishVU0 commits nothing; _vu0FinishMicro collapses cpuRegs.cycle),
				// but a LAUNCH does not collapse it, so for these two ops the cycles must be
				// committed here. Emitted before recTranslateOpOptimized's cache flush + interp
				// call below, mirroring x86's order (commit, then recCall(V##f)).
				recEmitCommitBlockCycles(s_cop2RawCycles);
				raw_cycles = 0;
			}
			else if (g_pCurInstInfo->info & EEINST_COP2_SYNC_VU0)
				raw_cycles = 0;
		}

		// Straight-line op we can codegen? (Generators decode from `op` directly;
		// they never read cpuRegs.code, so nothing to set here at compile time.)
		if (!((op >> 26) == 0x12 && ((op >> 21) & 0x1f) != 0x08 && recVUMacroIsMode0(op)))
			recVUMacroEndRun();
		if ((op >> 26) == 0x12)
		{
			armFprInvalidateFmax();
			const u32 crs = (op >> 21) & 0x1f;
			const bool fpr_safe_cop2 =
				recCop2IsCallms(op) ||
				crs == 0x01 || crs == 0x02 || crs == 0x05 || crs == 0x06 ||
				(crs != 0x08 && recVUMacroIsMode0(op));
			if (!fpr_safe_cop2)
			{
				// Unknown/interpreted COP2 ops may clobber v8-v15 (which overlap s8-s15 FPR cache slots).
				// Mode-0 macro ops keep v8-v15 gated in microRegAlloc::findFreeReg(Rec).
				armFprCacheFlushAll();
				armFprCacheKillAll();
			}
		}
		if (recTranslateOpOptimized(op, const_state, cache_state, pc))
		{
			// Record the body for wait-loop analysis (only short blocks qualify).
			if (waitloop_num_ops < REC_WAITLOOP_MAX_OPS)
				waitloop_ops[waitloop_num_ops++] = op;
			else
				waitloop_possible = false;

			if (!needs_cycle_flush)
				raw_cycles += eeOpCycles(op);
			pc += 4;
			endpc = pc;
			if (++compiled >= MAX_BLOCK_INSTS)
			{
				recVUMacroEndRun();
				known_dispatch_pc = true;
				dispatch_pc = pc;
				deferred_pc = true;
				break;
			}
			continue;
		}

		// Un-compilable op (likely branch / syscall / COP0 / MMI SIMD / ...).
		if (compiled == 0)
		{
			// Block starts on it — emit a one-shot interpreter single-step block. It
			// runs exactly one guest instruction (handling its own PC, delay slot and
			// cycle accounting), then re-dispatches via the tail. No compiled cycles to
			// charge (intExecuteOneInst does that itself).
			if (Armee2EeProfEnabled())
			{
				armAsm->Mov(RXARG1, 0);
				armAsm->Mov(RWARG2, Armee2ProfOpKey(op));
				armEmitCall(reinterpret_cast<const void*>(Armee2EeProfBumpOp));
			}
			armEmitCall(reinterpret_cast<const void*>(intExecuteOneInst));
			endpc = pc + 4;
			interp_step = true;
			// EI/ERET re-enable / return-from-interrupt: x86 recBranchCall forces an event
			// test so a now-unmasked pending interrupt fires immediately (see the helper).
			force_event_test = recIsForcedEventTestOp(op);
			break;
		}

		// End the block here; the next dispatch will single-step this op.
		known_dispatch_pc = true;
		dispatch_pc = pc;
		deferred_pc = true;
		break;
	}

	recVUMacroEndRun();
	s_last_quad_kind = 0;
	s_last_quad_reg = 0;
	recCacheFlushAll(cache_state);
	recCacheKillAll(cache_state);
	armFprCacheFlushAll();
	armFprCacheKillAll();

	if (pc > endpc)
		endpc = pc;
	recEmitEventTestAndDispatch(interp_step ? 0 : recScaleBlockCycles(raw_cycles), !interp_step,
		!interp_step && known_dispatch_pc, dispatch_pc, waitloop_selfpc, force_event_test,
		!interp_step && two_way_dispatch, two_way_taken, two_way_fall, two_way_delay_safe,
		two_way_has_taken_flag, deferred_pc, !interp_step && reg_dispatch_w15);

	// Emit cold taken side-exit stubs for forward conditional branches kept live in-block.
	for (u32 i = 0; i < num_side_exits; i++)
	{
		RecSideExit& se = side_exits[i];
		armAsm->Bind(&se.label);
		recCacheEmitFlushAll(se.gpr_cache);
		armFprCacheEmitFlushSnapshot(se.fpr_guest, se.fpr_dirty);
		recEmitEventTestAndDispatch(recScaleBlockCycles(se.raw_cycles), true,
			/*known_dispatch_pc*/ true, se.target_pc,
			/*waitloop_selfpc*/ 0, /*force_event*/ false,
			/*two_way*/ false, 0, 0, false, false, /*deferred_pc*/ true);
	}

	// Apply SMC protection (must emit any checksum prologue into this block's stream before
	// armEndBlock flushes it). `block_entry` is what subsequent dispatches jump to.
	u8* block_entry = entry;
	if (interp_step)
	{
		// Single-step interp blocks re-read guest memory each run -> no checksum needed.
		// Still keep the page's protection state consistent: mark a fresh page counted, but
		// never re-protect a page that's already Manual (that would revive the write-fault
		// thrash the Manual tier exists to avoid).
		const vtlb_ProtectionMode mode = mmap_GetRamPageInfo(startpc);
		if (mode == ProtMode_None || mode == ProtMode_Write)
			mmap_MarkCountedRamPage(startpc);
	}
	else
	{
		block_entry = recEmitManualProtection(startpc, endpc, entry);
	}

	recPtr = armEndBlock();
	if (s_ee_perf_map)
	{
		char name[48];
		if (block_entry != entry)
		{
			std::snprintf(name, sizeof(name), "ee_prot_0x%08x_%u", startpc, static_cast<u32>(entry - block_entry));
			Armee2PerfMapEmit(block_entry, entry - block_entry, name);
			std::snprintf(name, sizeof(name), "ee_0x%08x_%u", startpc, endpc - startpc);
			Armee2PerfMapEmit(entry, recPtr - entry, name);
		}
		else
		{
			std::snprintf(name, sizeof(name), "ee_0x%08x_%u", startpc, endpc - startpc);
			Armee2PerfMapEmit(entry, recPtr - entry, name);
		}
	}

	// Install the block so subsequent dispatches to startpc (and its address mirrors)
	// branch straight into it instead of recompiling.
	uptr* const self_slot = recPtrToBlock(startpc);
	const uptr block_addr = reinterpret_cast<uptr>(block_entry);
	*self_slot = block_addr;

	// Register this block's outbound direct links (and immediately link targets that are
	// already compiled, including self-loops).
	if (!s_pendingLinks.empty())
	{
		const uptr jit_compile = reinterpret_cast<uptr>(JITCompile);
		const uptr unmapped = reinterpret_cast<uptr>(UnmappedRecLUTPage);
		for (const RecPendingLink& pl : s_pendingLinks)
		{
			uptr* const target_slot = recPtrToBlock(pl.pc);
			const uptr target = *target_slot;
			if (target == unmapped)
				continue;
			auto& list = s_blockLinks[target_slot];
			if (list.size() < 256)
			{
				if (target != jit_compile)
					recPatchBranchSite(pl.site, target);
				list.push_back({pl.site, pl.fallback});
			}
		}
		s_pendingLinks.clear();
	}

	// Patch any previously compiled blocks that jump directly into this slot.
	if (auto it = s_blockLinks.find(self_slot); it != s_blockLinks.end())
	{
		for (const RecBlockLink& link : it->second)
			recPatchBranchSite(link.site, block_addr);
	}
}

static void recEventTest()
{
	_cpuEventTest_Shared();

	if (eeRecExitRequested)
	{
		eeRecExitRequested = false;
		fastjmp_jmp(&s_jmp_buf, 1);
	}
}

// C entry point. Pins the exit fastjmp target, then jumps into the generated
// EnterRecompiledCode stub, which establishes RESTATEPTR and runs blocks chained
// entirely in host code (block -> DispatcherReg -> block ...). Control only returns
// here via the fastjmp in recEventTest (state-check / exit request).
static void recExecute()
{
	if (eeRecNeedsReset || !EnterRecompiledCode)
		recResetRaw();

	if (fastjmp_set(&s_jmp_buf) != 0)
	{
		eeRecExecuting = false;
		return;
	}

	// Cancel-instruction landing pad. A single-stepped interp op (intExecuteOneInst)
	// that calls Cpu->CancelInstruction() (a vtlb TLB miss, an address error, or a met
	// MIPS trap) lands here via recCancelInstruction()'s fastjmp — NOT the s_jmp_buf
	// exit. cpuException has already rewritten cpuRegs.pc to the exception vector; we
	// just unwind the aborted interp call, charge a small fixed cycle (the faulting op
	// never reached intUpdateCPUCycles, so this guarantees forward progress and lets a
	// due event fire), run the event test, then fall through to re-enter the recompiled
	// code from the new pc. recEventTest honours a pending exit (fastjmp to s_jmp_buf).
	if (fastjmp_set(&s_cancel_jmp_buf) != 0)
	{
		cpuRegs.cycle += 8;
		recEventTest();
	}

	eeRecExecuting = true;
	reinterpret_cast<void (*)()>(reinterpret_cast<uintptr_t>(EnterRecompiledCode))();
	// EnterRecompiledCode never returns; the only way out is one of the fastjmps above.
}

static void recSafeExitExecution()
{
	// Ask the dispatcher loop to fastjmp out at the next event test. Forcing the
	// event cycle to 0 guarantees the test fires after the current block.
	eeRecExitRequested = true;
	cpuRegs.nextEventCycle = 0;
}

static void recCancelInstruction()
{
	// Raised when an interpreter single-step op (intExecuteOneInst) aborts the in-flight
	// guest instruction: a vtlb TLB miss (vtlb.cpp), an address error (R5900OpcodeImpl
	// RaiseAddressError), or a met MIPS trap whose handler faults. cpuException has
	// already rewritten cpuRegs.pc to the exception vector. We must NOT exit recExecute
	// (that stops the EE) — only unwind the aborted interp call and re-dispatch from the
	// new pc. Mirrors the interpreter's intCancelInstruction (both longjmp back into the
	// execution loop). Previously a hard pxFailRel: it "never happens" on x86 because the
	// x86 rec compiles everything and never single-steps a cancelling op, but this rec
	// does, so a met trap / TLB miss aborted the whole emulator (The Getaway boot crash).
	fastjmp_jmp(&s_cancel_jmp_buf, 1);
}

static void recClear(u32 addr, u32 size)
{
	// Targeted invalidation (Phase 4.5): reset only the recLUT slots covering
	// [addr, addr+size) back to JITCompile, so the next dispatch to any of those guest
	// words recompiles fresh. The orphaned host code for the discarded blocks is
	// reclaimed at the next full cache reset (when recPtr wraps past recPtrEnd in
	// recRecompile). This mirrors the x86 rec's per-range clear instead of the old
	// bring-up whole-cache reset: recResetRaw rebuilds the dispatchers AND rewrites the
	// entire multi-million-entry recLUT, and Cpu->Clear is called a page at a time
	// (MapTLB issues one 0x400 clear per mapped TLB page during BIOS setup), so a
	// whole-cache reset per call made boot effectively hang.
	//
	// Safe while executing: recClear is always invoked synchronously on the EE thread
	// (a store page-fault or an interpreted TLBWI), so there is no concurrent block. An
	// in-flight block whose slot we clear keeps running its still-valid host code to
	// completion, then re-dispatches through DispatcherReg, which recompiles the slot.
	if (!JITCompile)
		return; // rec not yet generated — nothing compiled to invalidate.

	recClearJumpCacheRange(addr, size);
	const bool has_links = !s_blockLinks.empty();
	const uptr jit_compile = reinterpret_cast<uptr>(JITCompile);
	const uptr unmapped = reinterpret_cast<uptr>(UnmappedRecLUTPage);
	const u32 start = addr & ~3u;
	const u32 end = addr + size;
	if (end <= start)
		return;

	// Fast-path single 64 KB page (covers every 4 KB page-fault clear).
	// Skip both redundant dirty stores and s_blockLinks.find() on uncompiled/unmapped slots.
	if ((start >> 16) == ((end - 1u) >> 16)) [[likely]]
	{
		uptr* slot = recPtrToBlock(start);
		const u32 count = (end - start + 3u) >> 2;
		const uint64x2_t v_jit = vdupq_n_u64(jit_compile);
		const uint64x2_t v_unm = vdupq_n_u64(unmapped);
		u32 i = 0;
		// 64B cache-line sweep (8 slots/iter, 1 UMINV move per 64B vs 8 lane moves).
		for (; i + 7u < count; i += 8u, slot += 8u)
		{
			const uint64x2_t v0 = vld1q_u64(reinterpret_cast<const uint64_t*>(&slot[0]));
			const uint64x2_t v1 = vld1q_u64(reinterpret_cast<const uint64_t*>(&slot[2]));
			const uint64x2_t v2 = vld1q_u64(reinterpret_cast<const uint64_t*>(&slot[4]));
			const uint64x2_t v3 = vld1q_u64(reinterpret_cast<const uint64_t*>(&slot[6]));
			const uint64x2_t eq0 = vorrq_u64(vceqq_u64(v0, v_jit), vceqq_u64(v0, v_unm));
			const uint64x2_t eq1 = vorrq_u64(vceqq_u64(v1, v_jit), vceqq_u64(v1, v_unm));
			const uint64x2_t eq2 = vorrq_u64(vceqq_u64(v2, v_jit), vceqq_u64(v2, v_unm));
			const uint64x2_t eq3 = vorrq_u64(vceqq_u64(v3, v_jit), vceqq_u64(v3, v_unm));
			const uint64x2_t all_eq = vandq_u64(vandq_u64(eq0, eq1), vandq_u64(eq2, eq3));
			if (vminvq_u32(vreinterpretq_u32_u64(all_eq)) == ~0u) [[likely]]
				continue;
			for (u32 k = 0; k < 8u; k++)
			{
				const uptr cur = slot[k];
				if (cur == jit_compile || cur == unmapped)
					continue;
				slot[k] = jit_compile;
				if (has_links)
				{
					if (auto it = s_blockLinks.find(&slot[k]); it != s_blockLinks.end())
					{
						for (const RecBlockLink& link : it->second)
							recPatchBranchSite(link.site, reinterpret_cast<uptr>(link.fallback));
						s_blockLinks.erase(it);
					}
				}
			}
		}
		for (; i < count; i++, slot++)
		{
			const uptr cur = *slot;
			if (cur != jit_compile && cur != unmapped)
			{
				*slot = jit_compile;
				if (has_links)
				{
					if (auto it = s_blockLinks.find(slot); it != s_blockLinks.end())
					{
						for (const RecBlockLink& link : it->second)
							recPatchBranchSite(link.site, reinterpret_cast<uptr>(link.fallback));
						s_blockLinks.erase(it);
					}
				}
			}
		}
		return;
	}

	for (u32 pc = start; pc < end; pc += 4)
	{
		uptr* const slot = recPtrToBlock(pc);
		const uptr cur = *slot;
		if (cur == jit_compile || cur == unmapped)
			continue;
		*slot = jit_compile;
		if (has_links)
		{
			if (auto it = s_blockLinks.find(slot); it != s_blockLinks.end())
			{
				for (const RecBlockLink& link : it->second)
					recPatchBranchSite(link.site, reinterpret_cast<uptr>(link.fallback));
				s_blockLinks.erase(it);
			}
		}
	}
}

// Called (via the DispatchBlockDiscard stub) when a manually-protected block fails its
// entry checksum: the guest code really changed, so throw the block away and recompile.
// `start` is the guest startpc, `sz` the block size in bytes. Mirrors x86 dyna_block_discard.
static void dyna_block_discard(u32 start, u32 sz)
{
	cpuRegs.pc = start;
	recClear(start, sz);
}

// Called (via the DispatchPageReset stub) when a counted manual block has run enough times
// to be worth retrying cheap write-protection: clear the whole page's blocks, bump the
// per-page retry counter, and re-arm vtlb write protection. Mirrors x86 dyna_page_reset.
static void dyna_page_reset(u32 start, u32 sz)
{
	cpuRegs.pc = start;
	recClear(start & ~__pagemask, __pagesize);
	const u32 rampage = static_cast<u32>(
		(reinterpret_cast<uptr>(PSM(start)) - reinterpret_cast<uptr>(eeMem->Main)) >> __pageshift);
	manual_counter[rampage]++;
	mmap_MarkCountedRamPage(start);
}

R5900cpu recCpu = {
	recReserve,
	recShutdown,

	recResetEE,
	recStep,
	recExecute,

	recSafeExitExecution,
	recCancelInstruction,
	recClear};
