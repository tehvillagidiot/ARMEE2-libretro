// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "Common.h"
#include "Gif_Unit.h"
#include "MTVU.h"
#include "Vif_Dma.h"
#include "Vif_Dynarec.h"
#include "Vif_Unpack.h"

//------------------------------------------------------------------
// VifCode Transfer Interpreter (Vif0/Vif1)
//------------------------------------------------------------------

// Interprets packet
_vifT void vifTransferLoop(u32* &data) {
	vifStruct& vifX = GetVifX;

	u32 pSize = vifX.vifpacketsize;

	int ret = 0;

	vifXRegs.stat.VPS |= VPS_TRANSFERRING;
	vifXRegs.stat.ER1  = false;
	const Fnptr_VifCmdHandler* const handlers = vifCmdHandler[idx];
	const Fnptr_VifCmdHandler unpack_fn = handlers[0x60];
	auto pick_handler = [&](u32 c) __attribute__((always_inline)) -> Fnptr_VifCmdHandler {
		return ((c & 0x60u) == 0x60u && c != 0x67u && c != 0x77u && c != 0x7bu) ? unpack_fn : handlers[c];
	};
	Fnptr_VifCmdHandler cur_handler = pick_handler(vifX.cmd & 0x7fu);
	//VIF_LOG("Starting VIF%d loop, pSize = %x, stalled = %x", idx, pSize, vifX.vifstalled.enabled );
	while (pSize > 0 && !vifX.vifstalled.enabled) {

		if(!vifX.cmd) { // Get new VifCode

			const u32 code = data[0];
			if(!vifXRegs.err.MII)
			{
				if(vifX.irq && !CHECK_VIF1STALLHACK)
					break;

				vifX.irq      |= code >> 31;
			}

			vifXRegs.code = code;
			vifX.cmd	  = code >> 24;
			const u32 c = vifX.cmd & 0x7fu;

			VIF_LOG("New VifCMD %x tagsize %x irq %d", vifX.cmd, vifX.tag.size, vifX.irq);
			if (IsDevBuild && TraceLogging.EE.VIFcode.IsActive()) {
				// Pass 2 means "log it"
				vifX.vifpacketsize = pSize;
				handlers[c](2, data);
			}
			// Collapse UNPACK pass 0 -> pass 1 directly to skip a loop iteration and indirect dispatch.
			if (!(IsDevBuild && TraceLogging.EE.VIFcode.IsActive()))
			{
				if ((c & 0x60u) == 0x60u && c != 0x67u && c != 0x77u && c != 0x7bu) [[likely]]
				{
					cur_handler = unpack_fn;
					const uint cl = vifXRegs.cycle.cl;
					const uint wl = vifXRegs.cycle.wl ? vifXRegs.cycle.wl : 256u;
					if (vifX.unpackcalls < 3 && wl <= cl) [[likely]]
					{
						vifX.unpackcalls++;
						vifX.usn = (code >> 14) & 0x01u;
						int vifNum = static_cast<int>((code >> 16) & 0xffu);
						if (vifNum == 0) vifNum = 256;
						vifXRegs.num = vifNum;
						const u8 gsize = nVifT[c & 0x0fu];
						vifX.tag.size = ((vifNum * gsize) + 3u) >> 2;
						u32 addr = code;
						if constexpr (idx == 1)
						{
							if ((addr >> 15) & 1u)
								addr += vif1Regs.tops;
						}
						vifX.tag.addr = (addr << 4) & (idx ? 0x3ff0u : 0xff0u);
						vifX.cl = 0;
						vifX.tag.cmd = vifX.cmd;
						vifX.pass = 1;
						vifX.start_aligned = 4u - ((pSize - 1u) & 0x3u);
					}
					else
					{
						vifX.vifpacketsize = pSize;
						vifUnpackSetup<idx>(data);
					}
					data += 1;
					pSize -= 1;
					if (pSize > 0 && !vifX.vifstalled.enabled) [[likely]]
					{
						vifX.vifpacketsize = pSize;
						ret = nVifUnpack<idx>(reinterpret_cast<const u8*>(data));
						data += ret;
						pSize -= ret;
						if (vifX.vifstalled.enabled) [[unlikely]]
						{
							int current_STR = idx ? vif1ch.chcr.STR : vif0ch.chcr.STR;
							if (!current_STR)
								DevCon.Warning("Warning! VIF%d stalled during FIFO transfer!", idx);
						}
					}
					continue;
				}
				// Inline ultra-hot single-word VIF commands (bit-exact with Vif_Codes.cpp) to skip indirect calls.
				// Note: c == 0x00 (NOP) is excluded because vifCode_Nop runs vifExecQueue + MSKPATH3 timing break.
				if (c >= 0x01u && c <= 0x05u && (idx == 1 || (c != 0x02u && c != 0x03u)))
				{
					if (c == 0x01u) // STCYCL (0.52% of EE!)
					{
						vifXRegs.cycle.cl = static_cast<u8>(code);
						vifXRegs.cycle.wl = static_cast<u8>(code >> 8);
					}
					else if (c == 0x05u) // STMOD
						vifXRegs.mode = code & 0x3u;
					else if (c == 0x04u) // ITOP
						vifXRegs.itops = code & 0x3ffu;
					else if constexpr (idx == 1)
					{
						if (c == 0x02u) // OFFSET
						{
							vif1Regs.stat.DBF = false;
							vif1Regs.ofst = code & 0x3ffu;
							vif1Regs.tops = vif1Regs.base;
						}
						else if (c == 0x03u) // BASE
							vif1Regs.base = code & 0x3ffu;
					}
					vifX.cmd = 0;
					vifX.pass = 0;
					data += 1;
					pSize -= 1;
					continue;
				}
				if (c == 0x20u && pSize >= 2) // STMASK (collapse pass 0 -> pass 1)
				{
					vifXRegs.mask = data[1];
					vifX.tag.size = 0;
					vifX.cmd = 0;
					vifX.pass = 0;
					data += 2;
					pSize -= 2;
					continue;
				}
				if ((c == 0x30u || c == 0x31u) && pSize >= 5) // STROW / STCOL (collapse pass 0 -> pass 1)
				{
					if (c == 0x30u)
					{
						std::memcpy(vifX.MaskRow._u32, data + 1, 16);
						if constexpr (idx == 1)
							vu1Thread.WriteRow(vifX);
					}
					else
					{
						std::memcpy(vifX.MaskCol._u32, data + 1, 16);
						if constexpr (idx == 1)
							vu1Thread.WriteCol(vifX);
					}
					vifX.tag.addr = 4;
					vifX.tag.size = 0;
					vifX.cmd = 0;
					vifX.pass = 0;
					data += 5;
					pSize -= 5;
					continue;
				}
				if constexpr (idx == 1)
				{
					if (c == 0x50u || c == 0x51u) // DIRECT / DIRECTHL (collapse pass 0 -> pass 1)
					{
						const int vifImm = static_cast<u16>(code);
						vif1.tag.size = vifImm ? (vifImm * 4u) : (65536u * 4u);
						vif1.pass = 1;
						data += 1;
						pSize -= 1;
						if (pSize > 0 && !vif1.vifstalled.enabled) [[likely]]
						{
							const GIF_TRANSFER_TYPE tranType = (c == 0x51u) ? GIF_TRANS_DIRECTHL : GIF_TRANS_DIRECT;
							const u32 bytes = std::min(pSize, vif1.tag.size) * 4u;
							const u32 transferred = gifUnit.TransferGSPacketData(tranType, reinterpret_cast<u8*>(data), bytes);
							vif1.tag.size -= transferred / 4u;
							vif1Regs.stat.VGW = false;
							if (bytes != transferred) [[unlikely]]
							{
								vif1.vifstalled.enabled = VifStallEnable(vif1ch);
								vif1.vifstalled.value = VIF_TIMING_BREAK;
								vif1Regs.stat.VGW = true;
								cur_handler = handlers[c];
								break;
							}
							if (vif1.tag.size == 0)
							{
								vif1.cmd = 0;
								vif1.pass = 0;
								vif1.vifstalled.enabled = VifStallEnable(vif1ch);
								vif1.vifstalled.value = VIF_TIMING_BREAK;
							}
							data += transferred / 4u;
							pSize -= transferred / 4u;
						}
						cur_handler = handlers[c];
						continue;
					}
				}
			}
			cur_handler = pick_handler(c);
		}

		if (vifX.cmd == 0) [[unlikely]]
		{
			ret = 1;
		}
		else if (cur_handler == unpack_fn) [[likely]]
		{
			vifX.vifpacketsize = pSize;
			ret = (vifX.pass == 1) ? nVifUnpack<idx>(reinterpret_cast<const u8*>(data)) : unpack_fn(vifX.pass, data);
		}
		else
		{
			vifX.vifpacketsize = pSize;
			ret = cur_handler(vifX.pass, data);
		}
		data   += ret;
		pSize  -= ret;
		if (vifX.vifstalled.enabled) [[unlikely]]
		{
			int current_STR = idx ? vif1ch.chcr.STR : vif0ch.chcr.STR;
			if (!current_STR)
				DevCon.Warning("Warning! VIF%d stalled during FIFO transfer!", idx);
		}
	}
	vifX.vifpacketsize = pSize;
}

_vifT static __fi bool vifTransfer(u32 *data, int size, bool TTE) {
	vifStruct& vifX = GetVifX;

	// irqoffset necessary to add up the right qws, or else will spin (spiderman)
	int transferred = vifX.irqoffset.enabled ? vifX.irqoffset.value : 0;

	vifX.vifpacketsize = size;
	vifTransferLoop<idx>(data);

	transferred += size - vifX.vifpacketsize;

	//Make this a minimum of 1 cycle so if it's the end of the packet it doesnt just fall through.
	//Metal Saga can do this, just to be safe :)
	if (!idx) g_vif0Cycles += std::max(1, (int)((transferred * BIAS) >> 2));
	else	  g_vif1Cycles += std::max(1, (int)((transferred * BIAS) >> 2));

	vifX.irqoffset.value = transferred & 3; // cannot lose the offset

	if (vifX.irq && vifX.cmd == 0) {
		VIF_LOG("Vif%d IRQ Triggering", idx);
		//Always needs to be set to return to the correct offset if there is data left.
		vifX.vifstalled.enabled = VifStallEnable(vifXch);
		vifX.vifstalled.value = VIF_IRQ_STALL;
	}

	if (!TTE) // *WARNING* - Tags CAN have interrupts! so lets just ignore the dma modifying stuffs (GT4)
	{
		transferred  = transferred >> 2;
		transferred = std::min((int)vifXch.qwc, transferred);
		vifXch.madr +=(transferred << 4);
		vifXch.qwc  -= transferred;

		hwDmacSrcTadrInc(vifXch);

		vifX.irqoffset.enabled = false;

		if(!vifXch.qwc)
			vifX.inprogress &= ~0x1;
		else if (vifX.irqoffset.value != 0)
			vifX.irqoffset.enabled = true;
	}
	else
	{
		if(vifX.irqoffset.value != 0){
			vifX.irqoffset.enabled = true;
		}else
			vifX.irqoffset.enabled = false;
	}

	if (vifX.queued_program) [[unlikely]]
		vifExecQueue(idx);

	if constexpr (idx == 1)
	{
		if (THREAD_VU1)
			vu1Thread.FlushWritePos();
	}

	return !vifX.vifstalled.enabled;
}

// When TTE is set to 1, MADR and QWC are not updated as part of the transfer.
bool VIF0transfer(u32 *data, int size, bool TTE) {
	return vifTransfer<0>(data, size, TTE);
}
bool VIF1transfer(u32 *data, int size, bool TTE) {
	return vifTransfer<1>(data, size, TTE);
}
