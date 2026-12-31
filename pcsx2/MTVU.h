// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once
#include "common/Threading.h"
#include "Vif.h"
#include "Vif_Dma.h"
#include "VUmicro.h"

#include <thread>

#define MTVU_LOG(...) do{} while(0)
//#define MTVU_LOG DevCon.WriteLn

// Notes:
// - This class should only be accessed from the EE thread...
// - buffer_size must be power of 2
// - ring-buffer has no complete pending packets when read_pos==write_pos
class VU_Thread final {
	static const s32 buffer_size = (_1mb * 16) / sizeof(s32);

	// Keep hot control fields BEFORE the 16 MB ring buffer so ARM64 emits single-instruction
	// immediate ldr/str offsets instead of mov/movk +0x1000084 across a 16 MB TLB/page gap.
	alignas(__cachelinesize) std::atomic<int> m_ato_read_pos;  // Only modified by VU thread
	alignas(__cachelinesize) std::atomic<int> m_ato_write_pos; // Only modified by EE thread
	alignas(__cachelinesize) int m_read_pos;                   // Local to VU thread
	alignas(__cachelinesize) int m_write_pos;                  // Local to EE thread (hot line)
	int m_last_commit_pos = 0;                                 // Last published release store
	int m_cached_read_pos = 0;                                 // EE-local cache of m_ato_read_pos
	alignas(__cachelinesize) Threading::WorkSema semaEvent;
	std::atomic_bool m_shutdown_flag{false};
	Threading::Thread m_thread;

public:
	alignas(__cachelinesize) std::atomic<u32> mtvuInterrupts; // Used for GS Signal, Finish etc, plus VU End/T-Bit
	std::atomic<u64> gsLabel; // Used for GS Label command
	std::atomic<u64> gsSignal; // Used for GS Signal command
	alignas(__cachelinesize) vifStruct vif;
	alignas(16) VIFregisters vifRegs;
	Threading::UserspaceSemaphore semaXGkick;
	alignas(__cachelinesize) std::atomic<unsigned int> vuCycles[4]; // Used for VU cycle stealing hack
	u32 vuCycleIdx; // Used for VU cycle stealing hack
	u32 vuFBRST;

private:
	alignas(__cachelinesize) u32 buffer[buffer_size];

public:

	enum InterruptFlag {
		InterruptFlagFinish = 1 << 0,
		InterruptFlagSignal = 1 << 1,
		InterruptFlagLabel  = 1 << 2,
		InterruptFlagVUEBit = 1 << 3,
		InterruptFlagVUTBit = 1 << 4,
	};

	VU_Thread();
	~VU_Thread();

	__fi const Threading::ThreadHandle& GetThreadHandle() const { return m_thread; }

	/// Returns true if the VU thread has been started.
	__fi bool IsOpen() const { return m_thread.Joinable(); }

	/// Ensures the VU thread is started.
	void Open();

	/// Shuts down the VU thread if it is currently running.
	void Close();

	void Reset();

	// Get MTVU to start processing its packets if it isn't already
	void KickStart();

	// Used for assertions...
	bool IsDone();

	// Waits till MTVU is done processing
	void WaitVU();

	__fi bool HasPendingChanges() const { return mtvuInterrupts.load(std::memory_order_relaxed) != 0; }
	__fi void FlushWritePos()
	{
		if (m_write_pos != m_last_commit_pos)
			CommitWritePos();
	}

	void Get_MTVUChanges();

	void ExecuteVU(u32 vu_addr, u32 vif_top, u32 vif_itop, u32 fbrst);

	void VifUnpack(vifStruct& _vif, VIFregisters& _vifRegs, const u8* data, u32 size);
	void VifUnpack(vifStruct& _vif, VIFregisters& _vifRegs, const u8* data0, u32 size0, const u8* data1, u32 size1);

	// Writes to VU's Micro Memory (size in bytes)
	void WriteMicroMem(u32 vu_micro_addr, const void* data, u32 size);

	// Writes to VU's Data Memory (size in bytes)
	void WriteDataMem(u32 vu_data_addr, const void* data, u32 size);

	void WriteVIRegs(REG_VI* viRegs);

	void WriteVFRegs(VECTOR* vfRegs);

	void WriteCol(vifStruct& _vif);

	void WriteRow(vifStruct& _vif);

private:
	void ExecuteRingBuffer();

	void WaitOnSize(s32 size);
	void ReserveSpaceSlow(s32 size);
	__fi void ReserveSpace(s32 size)
	{
		if (m_write_pos + size <= (buffer_size - 1) &&
			m_cached_read_pos >= 0 &&
			(m_cached_read_pos <= m_write_pos || m_cached_read_pos > m_write_pos + size + _4kb)) [[likely]]
			return;
		ReserveSpaceSlow(size);
	}

	s32 GetReadPos();
	s32 GetWritePos();

	u32* GetWritePtr();

	void CommitWritePos()
	{
		m_last_commit_pos = m_write_pos;
		m_ato_write_pos.store(m_write_pos, std::memory_order_release);
	}
	void CommitReadPos();

	u32 Read();
	void Read(void* dest, u32 size);
	void ReadRegs(VIFregisters* dest);

	void Write(u32 val);
	void Write(const void* src, u32 size);
	void WriteRegs(VIFregisters* src);

	u32 Get_vuCycles();
};

extern VU_Thread vu1Thread;
