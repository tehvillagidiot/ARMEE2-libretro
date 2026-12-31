// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "Common.h"
#include "Gif_Unit.h"
#include "MTVU.h"
#include <atomic>
#include <cstdlib>
#include <time.h>
#ifdef __linux__
#include <sys/mman.h>
#endif

extern std::atomic<u64> g_stall_waitvu_ns;
extern std::atomic<u64> g_stall_waitvu_cnt;

static inline u64 Armee2MonoNs_Mtvu()
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return static_cast<u64>(ts.tv_sec) * 1000000000ull + static_cast<u64>(ts.tv_nsec);
}
#include "VMManager.h"
#include "Vif_Dynarec.h"
#include "Vif_Unpack.h"

#include <thread>

VU_Thread vu1Thread;

#define MTVU_ALWAYS_KICK 0
#define MTVU_SYNC_MODE 0

// Rounds up a size in bytes for size in u32's
static __fi u32 size_u32(u32 x) { return (x + 3) >> 2; }

enum MTVU_EVENT
{
	MTVU_VU_EXECUTE,     // Execute VU program
	MTVU_VU_WRITE_MICRO, // Write to VU micro-mem
	MTVU_VU_WRITE_DATA,  // Write to VU data-mem
	MTVU_VU_WRITE_VIREGS,// Write to VU registers
	MTVU_VU_WRITE_VFREGS,// Write to VU registers
	MTVU_VIF_WRITE_COL,  // Write to Vif col reg
	MTVU_VIF_WRITE_ROW,  // Write to Vif row reg
	MTVU_VIF_UNPACK,     // Execute Vif Unpack
	MTVU_NULL_PACKET,    // Go back to beginning of buffer
	MTVU_RESET
};

// Calls the vif unpack functions from the MTVU thread
static void MTVU_Unpack(void* data, VIFregisters& vifRegs)
{
	u16 wl = vifRegs.cycle.wl > 0 ? vifRegs.cycle.wl : 256;
	bool isFill = vifRegs.cycle.cl < wl;
	if (newVifDynaRec)
		dVifUnpack<1>((u8*)data, isFill);
	else
		_nVifUnpack(1, (u8*)data, vifRegs.mode, isFill);
}

// Called on Saving/Loading states...
bool SaveStateBase::mtvuFreeze()
{
	if (!FreezeTag("MTVU"))
		return false;

	pxAssert(vu1Thread.IsDone());
	if (!IsSaving())
	{
		vu1Thread.Reset();
		vu1Thread.WriteCol(vif1);
		vu1Thread.WriteRow(vif1);
		vu1Thread.WriteMicroMem(0, VU1.Micro, 0x4000);
		vu1Thread.WriteDataMem(0, VU1.Mem, 0x4000);
		vu1Thread.WriteVIRegs(&VU1.VI[0]);
		vu1Thread.WriteVFRegs(&VU1.VF[0]);
	}
	for (size_t i = 0; i < 4; ++i)
	{
		unsigned int v = vu1Thread.vuCycles[i].load();
		Freeze(v);
	}

	u32 gsInterrupts = vu1Thread.mtvuInterrupts.load();
	Freeze(gsInterrupts);
	vu1Thread.mtvuInterrupts.store(gsInterrupts);
	u64 gsSignal = vu1Thread.gsSignal.load();
	Freeze(gsSignal);
	vu1Thread.gsSignal.store(gsSignal);
	u64 gsLabel = vu1Thread.gsLabel.load();
	Freeze(gsLabel);
	vu1Thread.gsLabel.store(gsLabel);

	Freeze(vu1Thread.vuCycleIdx);
	return IsOkay();
}

VU_Thread::VU_Thread()
{
	Reset();
#if defined(__linux__) && defined(MADV_HUGEPAGE)
	constexpr uintptr_t kHuge = 2u * 1024u * 1024u;
	const uintptr_t base = (reinterpret_cast<uintptr_t>(buffer) + (kHuge - 1u)) & ~(kHuge - 1u);
	const uintptr_t end = (reinterpret_cast<uintptr_t>(buffer) + sizeof(buffer)) & ~(kHuge - 1u);
	if (end > base)
		madvise(reinterpret_cast<void*>(base), end - base, MADV_HUGEPAGE);
#endif
}

VU_Thread::~VU_Thread()
{
	Close();
}

void VU_Thread::Open()
{
	if (IsOpen())
		return;

	Reset();
	semaEvent.Reset();
	m_shutdown_flag.store(false, std::memory_order_release);
	m_thread.SetStackSize(VMManager::EMU_THREAD_STACK_SIZE);
	m_thread.Start([this]() { ExecuteRingBuffer(); });
}

void VU_Thread::Close()
{
	if (!IsOpen())
		return;

	m_shutdown_flag.store(true, std::memory_order_release);
	semaEvent.NotifyOfWork();
	m_thread.Join();
}

void VU_Thread::Reset()
{
	vuCycleIdx = 0;
	m_ato_write_pos = 0;
	m_write_pos = 0;
	m_last_commit_pos = 0;
	m_ato_read_pos = 0;
	m_read_pos = 0;
	m_cached_read_pos = 0;
	std::memset(&vif, 0, sizeof(vif));
	std::memset(&vifRegs, 0, sizeof(vifRegs));
	for (size_t i = 0; i < 4; ++i)
		vu1Thread.vuCycles[i] = 0;
	vu1Thread.mtvuInterrupts = 0;
}

extern void Armee2PinThreadForRole(int role);

void VU_Thread::ExecuteRingBuffer()
{
	Threading::SetNameOfCurrentThread("MTVU");
	Armee2PinThreadForRole(2);
	Threading::SetCurrentThreadHighPerformance();

	for (;;)
	{
		semaEvent.WaitForWork();
		if (m_shutdown_flag.load(std::memory_order_acquire))
			break;

		s32 wp = GetWritePos();
		s32 last_commit = m_ato_read_pos.load(std::memory_order_relaxed);
		while (m_read_pos != wp)
		{
			bool force_commit = false;
			u32 tag = Read();
			switch (tag)
			{
				case MTVU_VU_EXECUTE:
				{
					VU1.cycle = 0;
					s32 addr = Read();
					vifRegs.top = Read();
					vifRegs.itop = Read();
					vuFBRST = Read();
					if (addr != -1)
						VU1.VI[REG_TPC].UL = addr & 0x7FF;
					CpuVU1->SetStartPC(VU1.VI[REG_TPC].UL << 3);
					CpuVU1->Execute(vu1RunCycles);
					gifUnit.gifPath[GIF_PATH_1].FinishGSPacketMTVU();
					semaXGkick.Post(); // Tell MTGS a path1 packet is complete
					vuCycles[vuCycleIdx].store(VU1.cycle, std::memory_order_release);
					vuCycleIdx = (vuCycleIdx + 1) & 3;
					force_commit = true;
					break;
				}
				case MTVU_VU_WRITE_MICRO:
				{
					u32 vu_micro_addr = Read();
					u32 size = Read();
					CpuVU1->Clear(vu_micro_addr, size);
					Read(&VU1.Micro[vu_micro_addr], size);
					break;
				}
				case MTVU_VU_WRITE_DATA:
				{
					u32 vu_data_addr = Read();
					u32 size = Read();
					Read(&VU1.Mem[vu_data_addr], size);
					break;
				}
				case MTVU_VU_WRITE_VIREGS:
					Read(&VU1.VI, size_u32(32));
					break;
				case MTVU_VU_WRITE_VFREGS:
					Read(&VU1.VF, size_u32(4*32));
					break;
				case MTVU_VIF_WRITE_COL:
					Read(&vif.MaskCol, sizeof(vif.MaskCol));
					break;
				case MTVU_VIF_WRITE_ROW:
					Read(&vif.MaskRow, sizeof(vif.MaskRow));
					break;
				case MTVU_VIF_UNPACK:
				{
					constexpr u32 vif_copy_size = static_cast<u32>(offsetof(vifStruct, StructEnd) - offsetof(vifStruct, tag));
					static_assert(vif_copy_size == 30, "vifStruct header size changed");
					const u8* s = reinterpret_cast<const u8*>(&buffer[m_read_pos]);
					u8* d = reinterpret_cast<u8*>(&vif.tag);
#if defined(__aarch64__) && defined(__ARM_NEON)
					vst1q_u8(d, vld1q_u8(s));
					std::memcpy(d + 16, s + 16, 14);
#else
					std::memcpy(d, s, vif_copy_size);
#endif
					m_read_pos += size_u32(vif_copy_size);
					ReadRegs(&vifRegs);
					u32 size = Read();
					if (size >= 64)
						__builtin_prefetch(&buffer[m_read_pos + 16], 0, 0);
					MTVU_Unpack(&buffer[m_read_pos], vifRegs);
					m_read_pos += size_u32(size);
					break;
				}
				case MTVU_NULL_PACKET:
					m_read_pos = 0;
					force_commit = true;
					break;
					jNO_DEFAULT;
			}

			if (force_commit || (m_read_pos - last_commit) >= 256)
			{
				CommitReadPos();
				last_commit = m_read_pos;
			}
			if (m_read_pos == wp)
				wp = GetWritePos();
		}
		if (m_read_pos != last_commit)
			CommitReadPos();
	}

	semaEvent.Kill();
}


// Should only be called by ReserveSpace()
__ri void VU_Thread::WaitOnSize(s32 size)
{
	// Fast check against EE-thread-local cached read pos to avoid cross-core cache-line bounce (Opt #22).
	// Strictly invalidated (-1) on ring wrap in ReserveSpace() so writer can never lap a stale cached readPos.
	if (m_cached_read_pos >= 0 &&
		(m_cached_read_pos <= m_write_pos || m_cached_read_pos > m_write_pos + size + _4kb)) [[likely]]
		return;
	for (;;)
	{
		s32 readPos = GetReadPos();
		m_cached_read_pos = readPos;
		if (readPos <= m_write_pos)
			break; // MTVU is reading in back of write_pos
		// FIXME greg: there is a bug somewhere in the queue pointer
		// management. It creates a deadlock/corruption in SotC intro (before
		// the first menu). I added a 4KB safety net which seem to avoid to
		// trigger the bug.
		// Note: a wait lock instead of a yield also helps to avoid the bug.
		if (readPos > m_write_pos + size + _4kb)
			break; // Enough free front space
		{          // Let MTVU run to free up buffer space
			KickStart();
			// Locking might trigger a full flush of the ring buffer. Yield
			// will be more aggressive, and only flush the minimal size.
			// Performance will be smoother but it will consume extra CPU cycle
			// on the EE thread (not an issue on 4 cores).
			std::this_thread::yield();
		}
	}
}

// Cold path for ReserveSpace() (inline fast path in MTVU.h handles non-wrap cached hits).
void VU_Thread::ReserveSpaceSlow(s32 size)
{
	pxAssert(m_write_pos < buffer_size);
	pxAssert(size < buffer_size);
	pxAssert(size > 0);

	if (m_write_pos + size > (buffer_size - 1))
	{
		WaitOnSize(1); // Size of MTVU_NULL_PACKET
		Write(MTVU_NULL_PACKET);
		// Reset local write pointer/position and invalidate cached read pos so next WaitOnSize re-syncs.
		m_write_pos = 0;
		m_cached_read_pos = -1;
		CommitWritePos();
	}

	WaitOnSize(size);
}

// Use this when reading read_pos from ee thread
__fi s32 VU_Thread::GetReadPos()
{
	return m_ato_read_pos.load(std::memory_order_acquire);
}

// Use this when reading write_pos from vu thread
__fi s32 VU_Thread::GetWritePos()
{
	return m_ato_write_pos.load(std::memory_order_acquire);
}

// Gets the effective write pointer after
__fi u32* VU_Thread::GetWritePtr()
{
	pxAssert(m_write_pos < buffer_size);
	return &buffer[m_write_pos];
}

__fi void VU_Thread::CommitReadPos()
{
	m_ato_read_pos.store(m_read_pos, std::memory_order_release);
}

__fi u32 VU_Thread::Read()
{
	u32 ret = buffer[m_read_pos];
	m_read_pos++;
	return ret;
}

__fi void VU_Thread::Read(void* dest, u32 size)
{
	memcpy(dest, &buffer[m_read_pos], size);
	m_read_pos += size_u32(size);
}

__fi void VU_Thread::ReadRegs(VIFregisters* dest)
{
	VIFregistersMTVU* src = (VIFregistersMTVU*)&buffer[m_read_pos];
	dest->cycle = src->cycle;
	dest->mode = src->mode;
	dest->num = src->num;
	dest->mask = src->mask;
	dest->itop = src->itop;
	dest->top = src->top;
	m_read_pos += size_u32(sizeof(VIFregistersMTVU));
}

__fi void VU_Thread::Write(u32 val)
{
	GetWritePtr()[0] = val;
	m_write_pos += 1;
}

__fi void VU_Thread::Write(const void* src, u32 size)
{
	memcpy(GetWritePtr(), src, size);
	m_write_pos += size_u32(size);
}

__fi void VU_Thread::WriteRegs(VIFregisters* src)
{
	VIFregistersMTVU* dest = (VIFregistersMTVU*)GetWritePtr();
	dest->cycle = src->cycle;
	dest->mode = src->mode;
	dest->num = src->num;
	dest->mask = src->mask;
	dest->top = src->top;
	dest->itop = src->itop;
	m_write_pos += size_u32(sizeof(VIFregistersMTVU));
}

// Returns Average number of vu Cycles from last 4 runs
// Used for vu cycle stealing hack
u32 VU_Thread::Get_vuCycles()
{
	return (vuCycles[0].load(std::memory_order_relaxed) +
			vuCycles[1].load(std::memory_order_relaxed) +
			vuCycles[2].load(std::memory_order_relaxed) +
			vuCycles[3].load(std::memory_order_relaxed)) >>
		   2;
}

void VU_Thread::Get_MTVUChanges()
{
	// Note: Atomic communication is with Gif_Unit.cpp Gif_HandlerAD_MTVU
	u32 interrupts = mtvuInterrupts.load(std::memory_order_relaxed);
	if (!interrupts)
		return;

	if (interrupts & InterruptFlagSignal)
	{
		std::atomic_thread_fence(std::memory_order_acquire);
		const u64 signal = gsSignal.load(std::memory_order_relaxed);
		// If load of signal was moved after clearing the flag, the other thread could write a new value before we load without noticing the double signal
		// Prevent that with release semantics
		mtvuInterrupts.fetch_and(~InterruptFlagSignal, std::memory_order_release);
		GUNIT_WARN("SIGNAL firing");
		const u32 signalMsk = (u32)(signal >> 32);
		const u32 signalData = (u32)signal;
		if (CSRreg.SIGNAL)
		{
			GUNIT_WARN("Queue SIGNAL");
			gifUnit.gsSIGNAL.queued = true;
			//DevCon.Warning("Firing pending signal");
			gifUnit.gsSIGNAL.data[0] = signalData;
			gifUnit.gsSIGNAL.data[1] = signalMsk;
		}
		else
		{
			CSRreg.SIGNAL = true;
			GSSIGLBLID.SIGID = (GSSIGLBLID.SIGID & ~signalMsk) | (signalData & signalMsk);

			if (!GSIMR.SIGMSK)
				gsIrq();
		}
	}
	if (interrupts & InterruptFlagFinish)
	{
		mtvuInterrupts.fetch_and(~InterruptFlagFinish, std::memory_order_relaxed);
		GUNIT_WARN("Finish firing");
		gifUnit.gsFINISH.gsFINISHFired = false;
		gifUnit.gsFINISH.gsFINISHPending = true;

		if (!gifUnit.checkPaths(false, true, true, true))
			Gif_FinishIRQ();
	}
	if (interrupts & InterruptFlagLabel)
	{
		mtvuInterrupts.fetch_and(~InterruptFlagLabel, std::memory_order_acquire);
		// If other thread updates gsLabel for a second interrupt, that's okay.  Worst case we think there's a label interrupt but gsLabel is 0
		// We do not want the exchange of gsLabel to move ahead of clearing the flag, or the other thread could add more work before we clear the flag, resulting in an update with the flag unset
		// acquire semantics should supply that guarantee
		const u64 label = gsLabel.exchange(0, std::memory_order_relaxed);
		GUNIT_WARN("LABEL firing");
		const u32 labelMsk = (u32)(label >> 32);
		const u32 labelData = (u32)label;
		GSSIGLBLID.LBLID = (GSSIGLBLID.LBLID & ~labelMsk) | (labelData & labelMsk);
	}
	if (interrupts & InterruptFlagVUEBit)
	{
		mtvuInterrupts.fetch_and(~InterruptFlagVUEBit, std::memory_order_relaxed);

		if(INSTANT_VU1)
			VU0.VI[REG_VPU_STAT].UL &= ~0xFF00;
		//DevCon.Warning("E-Bit registered %x", VU0.VI[REG_VPU_STAT].UL);
	}
	if (interrupts & InterruptFlagVUTBit)
	{
		mtvuInterrupts.fetch_and(~InterruptFlagVUTBit, std::memory_order_relaxed);
		VU0.VI[REG_VPU_STAT].UL &= ~0xFF00;
		VU0.VI[REG_VPU_STAT].UL |= 0x0400;
		//DevCon.Warning("T-Bit registered %x", VU0.VI[REG_VPU_STAT].UL);
		hwIntcIrq(7);
	}
}

void VU_Thread::KickStart()
{
	semaEvent.NotifyOfWork();
}

bool VU_Thread::IsDone()
{
	return GetReadPos() == GetWritePos();
}

void VU_Thread::WaitVU()
{
	MTVU_LOG("MTVU - WaitVU!");
	static const bool s_stall_prof = (std::getenv("ARMEE2_STALL_PROF") != nullptr);
	const u64 st0 = s_stall_prof ? Armee2MonoNs_Mtvu() : 0;
	FlushWritePos();
	if (!IsDone())
		KickStart();
	semaEvent.WaitForEmpty();
	if (st0)
	{
		g_stall_waitvu_ns.fetch_add(Armee2MonoNs_Mtvu() - st0, std::memory_order_relaxed);
		g_stall_waitvu_cnt.fetch_add(1, std::memory_order_relaxed);
	}
}

void VU_Thread::ExecuteVU(u32 vu_addr, u32 vif_top, u32 vif_itop, u32 fbrst)
{
	MTVU_LOG("MTVU - ExecuteVU!");
	if (HasPendingChanges()) [[unlikely]]
		Get_MTVUChanges(); // Clear any pending interrupts
	ReserveSpace(5);
	u32* dst = GetWritePtr();
	dst[0] = MTVU_VU_EXECUTE;
	dst[1] = vu_addr;
	dst[2] = vif_top;
	dst[3] = vif_itop;
	dst[4] = fbrst;
	m_write_pos += 5;
	CommitWritePos();
	gifUnit.TransferGSPacketData(GIF_TRANS_MTVU, NULL, 0);
	KickStart();
	const bool instant_vu1 = INSTANT_VU1;
	const int ee_skip = EmuConfig.Speedhacks.EECycleSkip;
	if (!instant_vu1 || ee_skip != 0) [[unlikely]]
	{
		u32 cycles = std::max(Get_vuCycles(), 4u);
		if (ee_skip != 0)
		{
			u32 skip_cycles = std::min(cycles, 3000u);
			cpuRegs.cycle += skip_cycles * ee_skip;
			VU0.cycle += skip_cycles * ee_skip;
		}
		if (!instant_vu1)
		{
			VU0.VI[REG_VPU_STAT].UL |= 0x100;
			CPU_INT(VU_MTVU_BUSY, cycles);
		}
	}
	if (HasPendingChanges()) [[unlikely]]
		Get_MTVUChanges();
}

void VU_Thread::VifUnpack(vifStruct& _vif, VIFregisters& _vifRegs, const u8* data, u32 size)
{
	MTVU_LOG("MTVU - VifUnpack!");
	constexpr u32 vif_copy_size = static_cast<u32>(offsetof(vifStruct, StructEnd) - offsetof(vifStruct, tag));
	static_assert(vif_copy_size == 30, "vifStruct header size changed");
	static_assert(sizeof(vifStruct) - offsetof(vifStruct, tag) >= 32, "vifStruct tail too short for 32B copy");
	const u32 total_words = 1 + size_u32(vif_copy_size) + size_u32(sizeof(VIFregistersMTVU)) + 1 + size_u32(size);
	ReserveSpace(static_cast<s32>(total_words));
	u32* out = GetWritePtr();
	*out++ = MTVU_VIF_UNPACK;
	{
		const u8* s = reinterpret_cast<const u8*>(&_vif.tag);
		u8* d = reinterpret_cast<u8*>(out);
#if defined(__aarch64__) && defined(__ARM_NEON)
		vst1q_u8(d, vld1q_u8(s));
		vst1q_u8(d + 16, vld1q_u8(s + 16));
#else
		std::memcpy(d, s, 32);
#endif
		out += size_u32(vif_copy_size);
	}
	{
		VIFregistersMTVU* dest = reinterpret_cast<VIFregistersMTVU*>(out);
		dest->cycle = _vifRegs.cycle;
		dest->mode = _vifRegs.mode;
		dest->num = _vifRegs.num;
		dest->mask = _vifRegs.mask;
		dest->top = _vifRegs.top;
		dest->itop = _vifRegs.itop;
		out += size_u32(sizeof(VIFregistersMTVU));
	}
	*out++ = size;
	if (size <= 64 && (size & 15u) == 0)
	{
		if (size == 16)
			std::memcpy(out, data, 16);
		else if (size == 32)
			std::memcpy(out, data, 32);
		else if (size == 48)
			std::memcpy(out, data, 48);
		else if (size == 64)
			std::memcpy(out, data, 64);
	}
	else
		std::memcpy(out, data, size);
	m_write_pos += static_cast<s32>(total_words);
	if ((m_write_pos - m_last_commit_pos) >= 1024)
		CommitWritePos();
}

void VU_Thread::VifUnpack(vifStruct& _vif, VIFregisters& _vifRegs, const u8* data0, u32 size0, const u8* data1, u32 size1)
{
	MTVU_LOG("MTVU - VifUnpack (2-seg)!");
	const u32 total = size0 + size1;
	constexpr u32 vif_copy_size = static_cast<u32>(offsetof(vifStruct, StructEnd) - offsetof(vifStruct, tag));
	static_assert(vif_copy_size == 30, "vifStruct header size changed");
	static_assert(sizeof(vifStruct) - offsetof(vifStruct, tag) >= 32, "vifStruct tail too short for 32B copy");
	const u32 total_words = 1 + size_u32(vif_copy_size) + size_u32(sizeof(VIFregistersMTVU)) + 1 + size_u32(total);
	ReserveSpace(static_cast<s32>(total_words));
	u32* out = GetWritePtr();
	*out++ = MTVU_VIF_UNPACK;
	{
		const u8* s = reinterpret_cast<const u8*>(&_vif.tag);
		u8* d = reinterpret_cast<u8*>(out);
#if defined(__aarch64__) && defined(__ARM_NEON)
		vst1q_u8(d, vld1q_u8(s));
		vst1q_u8(d + 16, vld1q_u8(s + 16));
#else
		std::memcpy(d, s, 32);
#endif
		out += size_u32(vif_copy_size);
	}
	{
		VIFregistersMTVU* dest = reinterpret_cast<VIFregistersMTVU*>(out);
		dest->cycle = _vifRegs.cycle;
		dest->mode = _vifRegs.mode;
		dest->num = _vifRegs.num;
		dest->mask = _vifRegs.mask;
		dest->top = _vifRegs.top;
		dest->itop = _vifRegs.itop;
		out += size_u32(sizeof(VIFregistersMTVU));
	}
	*out++ = total;
	u8* dst = reinterpret_cast<u8*>(out);
	if (size0 > 0)
		std::memcpy(dst, data0, size0);
	if (size1 > 0)
		std::memcpy(dst + size0, data1, size1);
	m_write_pos += static_cast<s32>(total_words);
	if ((m_write_pos - m_last_commit_pos) >= 1024)
		CommitWritePos();
}

void VU_Thread::WriteMicroMem(u32 vu_micro_addr, const void* data, u32 size)
{
	MTVU_LOG("MTVU - WriteMicroMem!");
	ReserveSpace(3 + size_u32(size));
	Write(MTVU_VU_WRITE_MICRO);
	Write(vu_micro_addr);
	Write(size);
	Write(data, size);
	CommitWritePos();
}

void VU_Thread::WriteDataMem(u32 vu_data_addr, const void* data, u32 size)
{
	MTVU_LOG("MTVU - WriteDataMem!");
	ReserveSpace(3 + size_u32(size));
	Write(MTVU_VU_WRITE_DATA);
	Write(vu_data_addr);
	Write(size);
	Write(data, size);
	CommitWritePos();
}

void VU_Thread::WriteVIRegs(REG_VI* viRegs)
{
	MTVU_LOG("MTVU - WriteRegs!");
	ReserveSpace(1 + size_u32(32));
	Write(MTVU_VU_WRITE_VIREGS);
	Write(viRegs, size_u32(32));
	CommitWritePos();
}

void VU_Thread::WriteVFRegs(VECTOR* vfRegs)
{
	MTVU_LOG("MTVU - WriteRegs!");
	ReserveSpace(1 + size_u32(32*4));
	Write(MTVU_VU_WRITE_VFREGS);
	Write(vfRegs, size_u32(32*4));
	CommitWritePos();
}

void VU_Thread::WriteCol(vifStruct& _vif)
{
	MTVU_LOG("MTVU - WriteCol!");
	ReserveSpace(1 + size_u32(sizeof(_vif.MaskCol)));
	Write(MTVU_VIF_WRITE_COL);
	Write(&_vif.MaskCol, sizeof(_vif.MaskCol));
	CommitWritePos();
}

void VU_Thread::WriteRow(vifStruct& _vif)
{
	MTVU_LOG("MTVU - WriteRow!");
	ReserveSpace(1 + size_u32(sizeof(_vif.MaskRow)));
	Write(MTVU_VIF_WRITE_ROW);
	Write(&_vif.MaskRow, sizeof(_vif.MaskRow));
	CommitWritePos();
}
