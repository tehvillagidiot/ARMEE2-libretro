// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "common/Pcsx2Types.h"

#include <array>
#include <deque>

class StateWrapper;

class Sio2
{
public:
	std::array<u32, 16> CmdQueue; // 0x1f808200 - 0x1f80823f
	std::array<u32, 4> PortCtrl0; // 0x1f808240 - 0x1f80825f
	std::array<u32, 4> PortCtrl1; // 0x1f808240 - 0x1f80825f
	u32 dataIn; // 0x1f808260
	u32 dataOut; // 0x1f808264
	u32 ctrl; // 0x1f808268
	u32 CmdStat; // 0x1f80826c
	u32 PortStat; // 0x1f808270
	u32 FifoStat; // 0x1f808274
	u32 FifoTxPos; // 0x1f808278
	u32 FifoRxPos; // 0x1f80827c
	u32 iStat; // 0x1f808280

	u8 port = 0;

	// The current working index of the command queue. The queue is a 16 position
	// array of command descriptors. Each descriptor describes the port the command
	// is targeting, as well as the length of the command in bytes.
	bool queueRead = false;
	size_t queuePosition = 0;
	size_t commandLength = 0;
	size_t processedLength = 0;
	// Tracks the size of a single block of DMA11/DMA12 data. psxDma11 will set this prior
	// to doing writes, and Sio2::SetSend3 will clear this to ensure a non-DMA write into SIO2
	// does not accidentally use dmaBlockSize.
	size_t dmaBlockSize = 0;
	bool queueComplete = false;
	size_t transferBytes = 0;

	Sio2();
	~Sio2();

	bool Initialize();
	bool Shutdown();

	void SoftReset();
	bool DoState(StateWrapper& sw);

	void Interrupt();

	void SetCtrl(u32 value);
	void SetCmd(size_t position, u32 value);
	void SetCmdStat(u32 value);

	void Pad();
	void Multitap();
	void Infrared();

	friend void sio2DelayedInterrupt();
	void Memcard();

	void Write(u8 data);
	u8 Read();
};

class Sio2Fifo
{
public:
	Sio2Fifo() { m_buf.reserve(4096); }
	bool empty() const noexcept { return m_head >= m_buf.size(); }
	size_t size() const noexcept { return m_buf.size() - m_head; }
	u8 front() const noexcept { return m_buf[m_head]; }
	void pop_front() noexcept
	{
		m_head++;
		if (m_head >= m_buf.size())
		{
			m_buf.clear();
			m_head = 0;
		}
	}
	void push_back(u8 v) { m_buf.push_back(v); }
	void append_zeros(size_t n) { m_buf.insert(m_buf.end(), n, 0); }
	void clear() noexcept { m_buf.clear(); m_head = 0; }
	const u8* data() const noexcept { return m_buf.data() + m_head; }
	u8* mutable_data() noexcept { return m_buf.data() + m_head; }
	void resize_from_empty(size_t n) { m_buf.resize(n); m_head = 0; }

private:
	std::vector<u8> m_buf;
	size_t m_head = 0;
};

extern Sio2Fifo g_Sio2FifoIn;
extern Sio2Fifo g_Sio2FifoOut;
extern Sio2 g_Sio2;
extern void sio2DelayedInterrupt();
