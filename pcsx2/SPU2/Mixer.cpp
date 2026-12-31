// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "Host/AudioStream.h"
#include "Common.h" // g_ArcadeMode
#include "SPU2/Debug.h"
#include "SPU2/defs.h"
#include "SPU2/spu2.h"
#include "SPU2/interpolate_table.h"

#include "common/Assertions.h"
#include <atomic>
#include <condition_variable>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

// LOOP/END sets the ENDX bit and sets NAX to LSA, and the voice is muted if LOOP is not set
// LOOP seems to only have any effect on the block with LOOP/END set, where it prevents muting the voice
// (the documented requirement that every block in a loop has the LOOP bit set is nonsense according to tests)
// LOOP/START sets LSA to NAX unless LSA was written manually since sound generation started
// (see LoopMode, the method by which this is achieved on the real SPU2 is unknown)
#define XAFLAG_LOOP_END (1ul << 0)
#define XAFLAG_LOOP (1ul << 1)
#define XAFLAG_LOOP_START (1ul << 2)

#if MULTI_ISA_COMPILE_ONCE
// decoded pcm data, used to cache the decoded data so that it needn't be decoded
// multiple times.  Cache chunks are decoded when the mixer requests the blocks, and
// invalided when DMA transfers and memory writes are performed.
PcmCacheEntry pcm_cache_data[pcm_BlockCount];
u8 pcm_cache_valid[pcm_BlockCount];

int g_counter_cache_hits = 0;
int g_counter_cache_misses = 0;
int g_counter_cache_ignores = 0;

// Asynchronous SPU2 mixer worker (Iter 21): runs MixCoreVoices + MixCore + DoReverb +
// spu2Output on an idle Cortex-A53 core (cpu0) while ReadInput / MADR / AutoDMA IRQs stay
// synchronous on the CPU thread. Drained via SPU2SyncMixWorker() before any register/DMA/
// savestate/KeyOn/KeyOff/IRQ interaction.
struct Spu2MixJob
{
	StereoOut32 input0;
	StereoOut32 input1;
	StereoOut32 raw_input0;
	u32 cycles;
	u16 out_pos;
	u8 play_mode;
};

static constexpr u32 SPU2_RING_SIZE = 2048;
static constexpr u32 SPU2_RING_MASK = SPU2_RING_SIZE - 1;
static Spu2MixJob s_mix_ring[SPU2_RING_SIZE];
alignas(64) static std::atomic<u32> s_mix_head{0};
alignas(64) static std::atomic<u32> s_mix_tail{0};
// Producer-only (EE/IOP core) indices grouped on their own cache line to avoid A73<->A53 bouncing.
alignas(64) static u32 s_mix_head_local = 0;
static u32 s_cached_mix_tail = 0;
alignas(64) static std::atomic<bool> s_mix_busy{false};
alignas(64) static std::atomic<bool> s_mix_sleeping{false};
alignas(64) static std::atomic<bool> s_mix_flush{false};
static std::atomic<bool> s_mix_stop{false};
alignas(64) static std::mutex s_mix_mtx;
static std::condition_variable s_mix_cv;
static std::condition_variable s_mix_sync_cv;
static std::thread s_mix_thread;
static bool s_mix_worker_started = false;
static void (*s_mix_core_body_fn)(const StereoOut32&, const StereoOut32&, const StereoOut32&, bool, u16, u32, u8) = nullptr;
#endif

MULTI_ISA_UNSHARED_START

static const s32 tbl_XA_Factor[16][2] =
	{
		{0, 0},
		{60, 0},
		{115, -52},
		{98, -55},
		{122, -60}};

static void __forceinline XA_decode_block(s16* buffer, const s16* block, s32& prev1, s32& prev2)
{
	const s32 header = *block;
	const s32 shift = (header & 0xF) + 16;
	const int id = header >> 4 & 0xF;
	if (id > 4 && SPU2::MsgToConsole())
		SPU2::ConLog("* SPU2: Unknown ADPCM coefficients table id %d\n", id);
	const s32 pred1 = tbl_XA_Factor[id][0];
	const s32 pred2 = tbl_XA_Factor[id][1];

	const s8* blockbytes = (s8*)&block[1];
	const s8* blockend = &blockbytes[13];

	for (; blockbytes <= blockend; ++blockbytes)
	{
		s32 data = ((*blockbytes) << 28) & 0xF0000000;
		s32 pcm = (data >> shift) + (((pred1 * prev1) + (pred2 * prev2) + 32) >> 6);

		pcm = std::clamp<s32>(pcm, -0x8000, 0x7fff);
		*(buffer++) = pcm;

		data = ((*blockbytes) << 24) & 0xF0000000;
		s32 pcm2 = (data >> shift) + (((pred1 * pcm) + (pred2 * prev1) + 32) >> 6);

		pcm2 = std::clamp<s32>(pcm2, -0x8000, 0x7fff);
		*(buffer++) = pcm2;

		prev2 = pcm;
		prev1 = pcm2;
	}
}

static void __forceinline IncrementNextA(V_Core& thiscore, uint voiceidx, bool irq_enabled)
{
	V_Voice& vc(thiscore.Voices[voiceidx]);

	// Important!  Both cores signal IRQ when an address is read, regardless of
	// which core actually reads the address.

	if (irq_enabled) [[unlikely]]
	{
		for (int i = 0; i < 2; i++)
		{
			if (Cores[i].IRQEnable && (vc.NextA == Cores[i].IRQA))
				SetIrqCall(i);
		}
	}

	vc.NextA++;
	vc.NextA &= 0xFFFFF;
}

static __forceinline void GetNextDataBuffered(V_Core& thiscore, uint voiceidx)
{
	V_Voice& vc(thiscore.Voices[voiceidx]);

	if (vc.SBuffer == nullptr)
	{
		const int cacheIdx = (vc.NextA & 0xFFFF8) / pcm_WordsPerBlock;
		PcmCacheEntry& cacheLine = pcm_cache_data[cacheIdx];
		vc.SBuffer = cacheLine.Sampledata;

		if (pcm_cache_valid[cacheIdx] && vc.Prev1 == cacheLine.Prev1 && vc.Prev2 == cacheLine.Prev2)
		{
			// Cached block!  Read from the cache directly.
			// Make sure to propagate the prev1/prev2 ADPCM:

			vc.Prev1 = vc.SBuffer[27];
			vc.Prev2 = vc.SBuffer[26];

			//ConLog( "* SPU2: Cache Hit! NextA=0x%x, cacheIdx=0x%x\n", vc.NextA, cacheIdx );

			if (IsDevBuild)
				g_counter_cache_hits++;
		}
		else
		{
			// Only flag the cache if it's a non-dynamic memory range.
			if (vc.NextA >= SPU2_DYN_MEMLINE)
			{
				pcm_cache_valid[cacheIdx] = 1;
				cacheLine.Prev1 = vc.Prev1;
				cacheLine.Prev2 = vc.Prev2;
			}

			if (IsDevBuild)
			{
				if (vc.NextA < SPU2_DYN_MEMLINE)
					g_counter_cache_ignores++;
				else
					g_counter_cache_misses++;
			}


			s16* memptr = GetMemPtr(vc.NextA & 0xFFFF8);
			XA_decode_block(vc.SBuffer, memptr, vc.Prev1, vc.Prev2);
		}
	}

	// Get the sample index for NextA, we have to subtract 1 to ignore the loop header
	const int sampleIdx = ((vc.NextA & (pcm_WordsPerBlock - 1)) - 1) * 4;
	const int wrpos = vc.DecPosWrite;
	vc.DecodeFifo[(wrpos + 0) & 31] = vc.SBuffer[sampleIdx + 0];
	vc.DecodeFifo[(wrpos + 1) & 31] = vc.SBuffer[sampleIdx + 1];
	vc.DecodeFifo[(wrpos + 2) & 31] = vc.SBuffer[sampleIdx + 2];
	vc.DecodeFifo[(wrpos + 3) & 31] = vc.SBuffer[sampleIdx + 3];
}

/////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////
//                                                                                     //

static __forceinline s32 ApplyVolume(s32 data, s32 volume)
{
	return (volume * data) >> 15;
}

static __forceinline StereoOut32 ApplyVolume(const StereoOut32& data, const V_VolumeLR& volume)
{
	return StereoOut32(
		ApplyVolume(data.Left, volume.Left),
		ApplyVolume(data.Right, volume.Right));
}

static __forceinline StereoOut32 ApplyVolume(const StereoOut32& data, const V_VolumeSlideLR& volume)
{
	return StereoOut32(
		ApplyVolume(data.Left, volume.Left.Value),
		ApplyVolume(data.Right, volume.Right.Value));
}

static __forceinline void UpdateBlockHeader(V_Core& thiscore, uint voiceidx, bool irq_enabled)
{
	V_Voice& vc(thiscore.Voices[voiceidx]);

	if (irq_enabled) [[unlikely]]
	{
		for (int i = 0; i < 2; i++)
			if (Cores[i].IRQEnable && Cores[i].IRQA == (vc.NextA & 0xFFFF8))
				SetIrqCall(i);
	}

	s16* memptr = GetMemPtr(vc.NextA & 0xFFFF8);
	vc.LoopFlags = *memptr >> 8; // grab loop flags from the upper byte.

	if ((vc.LoopFlags & XAFLAG_LOOP_START) && !vc.LoopMode)
	{
		vc.LoopStartA = vc.NextA & 0xFFFF8;
	}
}

static __forceinline void DecodeSamples(uint coreidx, uint voiceidx, bool irq_enabled)
{
	V_Core& thiscore(Cores[coreidx]);
	V_Voice& vc(thiscore.Voices[voiceidx]);

	// Update the block header on every audio frame
	UpdateBlockHeader(thiscore, voiceidx, irq_enabled);

	// When a voice is started at 0 pitch, NAX quickly advances to SSA + 5
	// So that would mean the decode buffer holds around 12 samples
	if (((int)(vc.DecPosWrite - vc.DecPosRead)) > 12) {
		// Sufficient data buffered
		return;
	}

	if (vc.ADSR.Phase > V_ADSR::PHASE_STOPPED)
	{
		GetNextDataBuffered(thiscore, voiceidx);
	}

	vc.DecPosWrite += 4;

	IncrementNextA(thiscore, voiceidx, irq_enabled);
	if ((vc.NextA & 7) == 0)
	{
		if (vc.LoopFlags & XAFLAG_LOOP_END)
		{
			thiscore.Regs.ENDX |= (1 << voiceidx);
			vc.NextA = vc.LoopStartA;
			if (!(vc.LoopFlags & XAFLAG_LOOP))
			{
				vc.Stop();

				if (IsDevBuild)
				{
					if (SPU2::MsgVoiceOff())
						SPU2::ConLog("* SPU2: Voice Off by EndPoint: %d \n", voiceidx);
				}
			}
		}

		IncrementNextA(thiscore, voiceidx, irq_enabled);
		vc.SBuffer = nullptr;
	}
}

static void __forceinline UpdatePitch(uint coreidx, uint voiceidx)
{
	V_Voice& vc(Cores[coreidx].Voices[voiceidx]);
	s32 pitch;

	// [Air] : re-ordered comparisons: Modulated is much more likely to be zero than voice,
	//   and so the way it was before it's have to check both voice and modulated values
	//   most of the time.  Now it'll just check Modulated and short-circuit past the voice
	//   check (not that it amounts to much, but eh every little bit helps).
	if ((vc.Modulated == 0) || (voiceidx == 0))
		pitch = vc.Pitch;
	else
		pitch = std::clamp((vc.Pitch * (32768 + Cores[coreidx].Voices[voiceidx - 1].OutX)) >> 15, 0, 0x3fff);

	pitch = std::min(pitch, 0x3FFF);
	vc.SP += pitch;
}

static __forceinline void CalculateADSR(V_Core& thiscore, uint voiceidx)
{
	V_Voice& vc(thiscore.Voices[voiceidx]);

	if (vc.ADSR.Phase == V_ADSR::PHASE_STOPPED)
	{
		vc.ADSR.Value = 0;
		return;
	}

	if (!vc.ADSR.Calculate(thiscore.Index | (voiceidx << 1)))
	{
		if (IsDevBuild)
		{
			if (SPU2::MsgVoiceOff())
				SPU2::ConLog("* SPU2: Voice Off by ADSR: %d \n", voiceidx);
		}
		vc.Stop();
	}

	pxAssume(vc.ADSR.Value >= 0); // ADSR should never be negative...
}

static __forceinline void ConsumeSamples(V_Core& thiscore, uint voiceidx)
{
	V_Voice& vc(thiscore.Voices[voiceidx]);

	int consumed = vc.SP >> 12;
	vc.SP &= 0xfff;
	vc.DecPosRead += consumed;
}

static __forceinline s32 GetVoiceValues(V_Core& thiscore, uint voiceidx)
{
	V_Voice& vc(thiscore.Voices[voiceidx]);

	const int phase = (vc.SP & 0x0ff0) >> 4;
	const int p0 = vc.DecPosRead & 31;
	const auto& t = interpTable[phase];
	if (p0 <= 28) [[likely]]
	{
		const s32* d = &vc.DecodeFifo[p0];
#if defined(__ARM_NEON)
		const int32x4_t tv = vmovl_s16(vld1_s16(t.data()));
		const int32x4_t dv = vld1q_s32(d);
		return vaddvq_s32(vshrq_n_s32(vmulq_s32(tv, dv), 15));
#else
		return ((t[0] * d[0]) >> 15) + ((t[1] * d[1]) >> 15) +
		       ((t[2] * d[2]) >> 15) + ((t[3] * d[3]) >> 15);
#endif
	}
	s32 out = 0;
	out += (t[0] * vc.DecodeFifo[(p0 + 0) & 31]) >> 15;
	out += (t[1] * vc.DecodeFifo[(p0 + 1) & 31]) >> 15;
	out += (t[2] * vc.DecodeFifo[(p0 + 2) & 31]) >> 15;
	out += (t[3] * vc.DecodeFifo[(p0 + 3) & 31]) >> 15;

	return out;
}

// This is Dr. Hell's noise algorithm as implemented in pcsxr
// Supposedly this is 100% accurate
static __forceinline void UpdateNoise(V_Core& thiscore)
{
	static const uint8_t noise_add[64] = {
		1, 0, 0, 1, 0, 1, 1, 0,
		1, 0, 0, 1, 0, 1, 1, 0,
		1, 0, 0, 1, 0, 1, 1, 0,
		1, 0, 0, 1, 0, 1, 1, 0,
		0, 1, 1, 0, 1, 0, 0, 1,
		0, 1, 1, 0, 1, 0, 0, 1,
		0, 1, 1, 0, 1, 0, 0, 1,
		0, 1, 1, 0, 1, 0, 0, 1};

	static const uint16_t noise_freq_add[5] = {
		0, 84, 140, 180, 210};


	u32 level = 0x8000 >> (thiscore.NoiseClk >> 2);
	level <<= 16;

	thiscore.NoiseCnt += 0x10000;

	thiscore.NoiseCnt += noise_freq_add[thiscore.NoiseClk & 3];
	if ((thiscore.NoiseCnt & 0xffff) >= noise_freq_add[4])
	{
		thiscore.NoiseCnt += 0x10000;
		thiscore.NoiseCnt -= noise_freq_add[thiscore.NoiseClk & 3];
	}

	if (thiscore.NoiseCnt >= level)
	{
		while (thiscore.NoiseCnt >= level)
			thiscore.NoiseCnt -= level;

		thiscore.NoiseOut = (thiscore.NoiseOut << 1) | noise_add[(thiscore.NoiseOut >> 10) & 63];
	}
}

static __forceinline s32 GetNoiseValues(V_Core& thiscore)
{
	return (s16)thiscore.NoiseOut;
}

/////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////
//                                                                                     //

// writes a signed value to the SPU2 ram
// Performs no cache invalidation -- use only for dynamic memory ranges
// of the SPU2 (between 0x0000 and SPU2_DYN_MEMLINE)
static __forceinline void spu2M_WriteFast(u32 addr, s16 value, bool irq_enabled = true)
{
	// Fixes some of the oldest hangs in pcsx2's history! :p
	if (irq_enabled && (Cores[0].IRQEnable | Cores[1].IRQEnable) != 0) [[unlikely]]
	{
		for (int i = 0; i < 2; i++)
		{
			if (Cores[i].IRQEnable && Cores[i].IRQA == addr)
				SetIrqCall(i);
		}
	}
// throw an assertion if the memory range is invalid:
#ifndef DEBUG_FAST
	pxAssume(addr < SPU2_DYN_MEMLINE);
#endif
	*GetMemPtr(addr) = value;
}


static __forceinline StereoOut32 MixVoice(uint coreidx, uint voiceidx, bool irq_enabled, u16 out_pos)
{
	V_Core& thiscore(Cores[coreidx]);
	V_Voice& vc(thiscore.Voices[voiceidx]);

	// Fast-skip fully stopped voices that have already flagged ENDX (or were never started)
	// when no SPU2 IRQ is enabled. Always update volume slide for VOLX accuracy.
	if (vc.ADSR.Phase == V_ADSR::PHASE_STOPPED && !irq_enabled)
	{
		vc.Volume.Update();
		DecodeSamples(coreidx, voiceidx, false);
		UpdatePitch(coreidx, voiceidx);
		ConsumeSamples(thiscore, voiceidx);
		if (voiceidx == 1)
			spu2M_WriteFast(((0 == coreidx) ? 0x400 : 0xc00) + out_pos, 0, false);
		else if (voiceidx == 3)
			spu2M_WriteFast(((0 == coreidx) ? 0x600 : 0xe00) + out_pos, 0, false);
		return StereoOut32::Empty;
	}

	// Most games don't use much volume slide effects.  So only call the UpdateVolume
	// methods when needed by checking the flag outside the method here...
	// (Note: Ys 6 : Ark of Nephistm uses these effects)

	vc.Volume.Update();

	DecodeSamples(coreidx, voiceidx, irq_enabled);

	StereoOut32 voiceOut(0, 0);
	s32 Value = 0;

	if (vc.ADSR.Phase > V_ADSR::PHASE_STOPPED)
	{
		if (vc.Noise)
			Value = GetNoiseValues(thiscore);
		else
			Value = GetVoiceValues(thiscore, voiceidx);

		// Update and Apply ADSR  (applies to normal and noise sources)

		CalculateADSR(thiscore, voiceidx);
		Value = ApplyVolume(Value, vc.ADSR.Value);
		vc.OutX = Value;

		if (IsDevBuild)
			DebugCores[coreidx].Voices[voiceidx].displayPeak = std::max(DebugCores[coreidx].Voices[voiceidx].displayPeak, (s32)vc.OutX);

		voiceOut = ApplyVolume(StereoOut32(Value, Value), vc.Volume);
	}

	// SPU2 Note: The spu2 continues to process voices for eternity, always, so we
	// have to run through all the motions of updating the voice regardless of it's
	// audible status.  Otherwise IRQs might not trigger and emulation might fail.

	UpdatePitch(coreidx, voiceidx);

	ConsumeSamples(thiscore, voiceidx);

	// Write-back of raw voice data (post ADSR applied)
	if (voiceidx == 1)
		spu2M_WriteFast(((0 == coreidx) ? 0x400 : 0xc00) + out_pos, Value, irq_enabled);
	else if (voiceidx == 3)
		spu2M_WriteFast(((0 == coreidx) ? 0x600 : 0xe00) + out_pos, Value, irq_enabled);

	return voiceOut;
}

static __forceinline void MixCoreVoices(VoiceMixSet& dest, const uint coreidx, bool irq_enabled, u16 out_pos)
{
	V_Core& thiscore(Cores[coreidx]);

	for (uint voiceidx = 0; voiceidx < V_Core::NumVoices; ++voiceidx)
	{
		const StereoOut32 VVal(MixVoice(coreidx, voiceidx, irq_enabled, out_pos));
		// Branchless accumulation frees A73 48-entry L1 BTB from unpredictable quiet/fading voice branches.
		dest.Dry.Left += VVal.Left & thiscore.VoiceGates[voiceidx].DryL;
		dest.Dry.Right += VVal.Right & thiscore.VoiceGates[voiceidx].DryR;
		dest.Wet.Left += VVal.Left & thiscore.VoiceGates[voiceidx].WetL;
		dest.Wet.Right += VVal.Right & thiscore.VoiceGates[voiceidx].WetR;
	}
}

static __forceinline StereoOut32 MixCore(const uint coreidx, const VoiceMixSet& inVoices, const StereoOut32& Input, const StereoOut32& Ext, bool irq_enabled, u16 out_pos, u32 revb_cycles)
{
	V_Core& thiscore(Cores[coreidx]);

	thiscore.MasterVol.Update();
	UpdateNoise(thiscore);

	// Saturate final result to standard 16 bit range.
	const VoiceMixSet Voices(clamp_mix(inVoices.Dry), clamp_mix(inVoices.Wet));

	// Write Mixed results To Output Area
	spu2M_WriteFast(((0 == thiscore.Index) ? 0x1000 : 0x1800) + out_pos, Voices.Dry.Left, irq_enabled);
	spu2M_WriteFast(((0 == thiscore.Index) ? 0x1200 : 0x1A00) + out_pos, Voices.Dry.Right, irq_enabled);
	spu2M_WriteFast(((0 == thiscore.Index) ? 0x1400 : 0x1C00) + out_pos, Voices.Wet.Left, irq_enabled);
	spu2M_WriteFast(((0 == thiscore.Index) ? 0x1600 : 0x1E00) + out_pos, Voices.Wet.Right, irq_enabled);

	// Write mixed results to logfile (if enabled)

#ifdef PCSX2_DEVBUILD
	WaveDump::WriteCore(thiscore.Index, CoreSrc_DryVoiceMix, Voices.Dry);
	WaveDump::WriteCore(thiscore.Index, CoreSrc_WetVoiceMix, Voices.Wet);
#endif

	// Mix in the Input data

	StereoOut32 TD(
		Input.Left & thiscore.DryGate.InpL,
		Input.Right & thiscore.DryGate.InpR);

	// Mix in the Voice data
	TD.Left += Voices.Dry.Left & thiscore.DryGate.SndL;
	TD.Right += Voices.Dry.Right & thiscore.DryGate.SndR;

	// Mix in the External (nothing/core0) data
	TD.Left += Ext.Left & thiscore.DryGate.ExtL;
	TD.Right += Ext.Right & thiscore.DryGate.ExtR;

	// ----------------------------------------------------------------------------
	//    Reverberation Effects Processing
	// ----------------------------------------------------------------------------
	// SPU2 has an FxEnable bit which seems to disable all reverb processing *and*
	// output, but does *not* disable the advancing buffers.  IRQs are not triggered
	// and reverb is rendered silent.
	//
	// Technically we should advance the buffers even when fx are disabled.  However
	// there are two things that make this very unlikely to matter:
	//
	//  1. Any SPU2 app wanting to avoid noise or pops needs to clear the reverb buffers
	//     when adjusting settings anyway; so the read/write positions in the reverb
	//     buffer after FxEnabled is set back to 1 doesn't really matter.
	//
	//  2. Writes to ESA (and possibly EEA) reset the buffer pointers to 0.
	//
	// On the other hand, updating the buffer is cheap and easy, so might as well. ;)

	StereoOut32 TW;

	// Mix Input, Voice, and External data:

	TW.Left = Input.Left & thiscore.WetGate.InpL;
	TW.Right = Input.Right & thiscore.WetGate.InpR;

	TW.Left += Voices.Wet.Left & thiscore.WetGate.SndL;
	TW.Right += Voices.Wet.Right & thiscore.WetGate.SndR;
	TW.Left += Ext.Left & thiscore.WetGate.ExtL;
	TW.Right += Ext.Right & thiscore.WetGate.ExtR;

#ifdef PCSX2_DEVBUILD
	WaveDump::WriteCore(thiscore.Index, CoreSrc_PreReverb, TW);
#endif

	StereoOut32 RV = thiscore.DoReverb(TW, revb_cycles);

#ifdef PCSX2_DEVBUILD
	WaveDump::WriteCore(thiscore.Index, CoreSrc_PostReverb, RV);
#endif

	// Mix Dry + Wet
	// (master volume is applied later to the result of both outputs added together).
	return TD + ApplyVolume(RV, thiscore.FxVol);
}

static __forceinline void spu2MixCoreBody(const StereoOut32& input0, const StereoOut32& input1, const StereoOut32& raw_input0, bool irq_enabled, u16 out_pos, u32 revb_cycles, u8 play_mode)
{
	// Todo: Replace me with memzero initializer!
	VoiceMixSet VoiceData[2] = {{StereoOut32(), StereoOut32()}, {StereoOut32(), StereoOut32()}}; // mixed voice data for each core.

	MixCoreVoices(VoiceData[0], 0, irq_enabled, out_pos);
	MixCoreVoices(VoiceData[1], 1, irq_enabled, out_pos);

	StereoOut32 Ext(MixCore(0, VoiceData[0], input0, StereoOut32::Empty, irq_enabled, out_pos, revb_cycles));

	if ((play_mode & 4) && g_ArcadeMode)
	{
		Ext.Left += raw_input0.Left;
		Ext.Right += raw_input0.Right;
	}

	if ((Cores[0].Mute != 0) || ((play_mode & 4) && !g_ArcadeMode))
		Ext = StereoOut32::Empty;
	else
	{
		Ext = ApplyVolume(clamp_mix(Ext), Cores[0].MasterVol);
	}

	// Commit Core 0 output to ram before mixing Core 1:
	spu2M_WriteFast(0x800 + out_pos, Ext.Left, irq_enabled);
	spu2M_WriteFast(0xA00 + out_pos, Ext.Right, irq_enabled);

#ifdef PCSX2_DEVBUILD
	WaveDump::WriteCore(0, CoreSrc_External, Ext);
#endif

	Ext = ApplyVolume(Ext, Cores[1].ExtVol);
	StereoOut32 Out(MixCore(1, VoiceData[1], input1, Ext, irq_enabled, out_pos, revb_cycles));

	if (play_mode & 8)
	{
		Out = Cores[1].ReadInput_HiFi();
	}
	else
	{
		Out = ApplyVolume(clamp_mix(Out), Cores[1].MasterVol);
	}

#ifdef PCSX2_DEVBUILD
	WaveDump::WriteCore(1, CoreSrc_External, Out);
#endif

	spu2Output(Out);
}

static __forceinline StereoOut32 spu2ReadCoreInputFast(int c, bool irq_enabled, u16 out_pos)
{
	V_Core& core = Cores[c];
	const u16 skip_mask = (c == 0 && PlayMode == 2) ? 0x7Fu : 0xFFu;
	if (!core.InputDataTransferred && !core.InputDataLeft && !(core.AutoDMACtrl & (c + 1)) &&
		!irq_enabled && (core.InpVol.Left | core.InpVol.Right) == 0 && (out_pos & skip_mask) != 0)
		return StereoOut32::Empty;
	return core.ReadInput();
}

void spu2Mix()
{
	const bool irq_enabled = (Cores[0].IRQEnable | Cores[1].IRQEnable) != 0;
	const u16 out_pos = OutPos;
	StereoOut32 RawInput0;
	if ((PlayMode & 4) && g_ArcadeMode)
	{
		StereoOut32 hifi = Cores[0].ReadInput_HiFi();
		RawInput0.Left = (s16)(hifi.Left & 0xFFFF);
		RawInput0.Right = (s16)(hifi.Left >> 16);
	}
	else
	{
		RawInput0 = spu2ReadCoreInputFast(0, irq_enabled, out_pos);
	}
	StereoOut32 InputData[2] =
		{
			ApplyVolume(RawInput0, Cores[0].InpVol),
			(PlayMode & 8) ? StereoOut32::Empty : ApplyVolume(spu2ReadCoreInputFast(1, irq_enabled, out_pos), Cores[1].InpVol)};

#ifdef PCSX2_DEVBUILD
	WaveDump::WriteCore(0, CoreSrc_Input, InputData[0]);
	WaveDump::WriteCore(1, CoreSrc_Input, InputData[1]);
#endif

	const u32 revb_cycles = Cycles;
	const u8 play_mode = PlayMode;

	if (s_mix_worker_started && !irq_enabled && !(play_mode & 8) && !SPU2::IsAudioCaptureActive())
	{
		const u32 head = s_mix_head_local;
		if (head - s_cached_mix_tail >= SPU2_RING_SIZE)
		{
			s_cached_mix_tail = s_mix_tail.load(std::memory_order_acquire);
			if (head - s_cached_mix_tail >= SPU2_RING_SIZE)
			{
				s_mix_head.store(head, std::memory_order_release);
				SPU2SyncMixWorker();
				s_cached_mix_tail = s_mix_tail.load(std::memory_order_acquire);
			}
		}
		Spu2MixJob& job = s_mix_ring[head & SPU2_RING_MASK];
		job.input0 = InputData[0];
		job.input1 = InputData[1];
		job.raw_input0 = RawInput0;
		job.cycles = revb_cycles;
		job.out_pos = out_pos;
		job.play_mode = play_mode;
		s_mix_head_local = head + 1;
	}
	else
	{
		SPU2SyncMixWorker();
		spu2MixCoreBody(InputData[0], InputData[1], RawInput0, irq_enabled, out_pos, revb_cycles, play_mode);
	}

	// Update AutoDMA output positioning
	OutPos = (OutPos + 1) & 0x1ff;

	if constexpr (IsDevBuild)
	{
		// used to throttle the output rate of cache stat reports
		static int p_cachestat_counter = 0;

		p_cachestat_counter++;
		if (p_cachestat_counter > (48000 * 10))
		{
			p_cachestat_counter = 0;
			if (SPU2::MsgCache())
			{
				SPU2::ConLog(" * SPU2 > CacheStats > Hits: %d  Misses: %d  Ignores: %d\n",
					g_counter_cache_hits,
					g_counter_cache_misses,
					g_counter_cache_ignores);
			}

			g_counter_cache_hits =
				g_counter_cache_misses =
					g_counter_cache_ignores = 0;
		}
	}
}

MULTI_ISA_UNSHARED_END

#if MULTI_ISA_COMPILE_ONCE
static bool s_mix_worker_enabled = false;

void SPU2StartMixWorker()
{
	if (s_mix_worker_started)
		return;
	const char* env = std::getenv("ARMEE2_SPU2_THREAD");
	s_mix_worker_enabled = (!env || env[0] != '0');
	if (!s_mix_worker_enabled)
		return;
	s_mix_core_body_fn = &isa_native::spu2MixCoreBody;
	s_mix_head.store(0, std::memory_order_relaxed);
	s_mix_tail.store(0, std::memory_order_relaxed);
	s_mix_head_local = 0;
	s_cached_mix_tail = 0;
	s_mix_busy.store(false, std::memory_order_relaxed);
	s_mix_sleeping.store(false, std::memory_order_relaxed);
	s_mix_flush.store(false, std::memory_order_relaxed);
	s_mix_stop.store(false, std::memory_order_relaxed);
	s_mix_worker_started = true;
	s_mix_thread = std::thread([]() {
#ifdef __linux__
		pthread_setname_np(pthread_self(), "SPU2Worker");
		extern void Armee2PinThreadForRole(int role);
		Armee2PinThreadForRole(5);
#endif
		for (;;)
		{
			u32 tail = s_mix_tail.load(std::memory_order_relaxed);
			u32 head = s_mix_head.load(std::memory_order_acquire);
			if (tail == head)
			{
				s_mix_busy.store(false, std::memory_order_release);
				if (s_mix_flush.load(std::memory_order_acquire))
				{
					std::lock_guard<std::mutex> lk(s_mix_mtx);
					s_mix_flush.store(false, std::memory_order_release);
					s_mix_sync_cv.notify_all();
				}
				std::unique_lock<std::mutex> lk(s_mix_mtx);
				s_mix_sleeping.store(true, std::memory_order_seq_cst);
				if (s_mix_tail.load(std::memory_order_relaxed) == s_mix_head.load(std::memory_order_seq_cst) &&
				    !s_mix_stop.load(std::memory_order_acquire))
				{
					s_mix_cv.wait(lk);
				}
				s_mix_sleeping.store(false, std::memory_order_release);
				if (s_mix_stop.load(std::memory_order_acquire) &&
				    s_mix_tail.load(std::memory_order_relaxed) == s_mix_head.load(std::memory_order_acquire))
				{
					break;
				}
				continue;
			}
			s_mix_busy.store(true, std::memory_order_release);
			while (tail != head)
			{
				const Spu2MixJob& job = s_mix_ring[tail & SPU2_RING_MASK];
				if (s_mix_core_body_fn)
					s_mix_core_body_fn(job.input0, job.input1, job.raw_input0, false, job.out_pos, job.cycles, job.play_mode);
				tail++;
			}
			// Publish s_mix_tail once per drained batch (cuts A73 SCU line bouncing 16x+).
			s_mix_tail.store(tail, std::memory_order_release);
		}
	});
}

void SPU2NotifyMixWorker()
{
	if (!s_mix_worker_started)
		return;
	const u32 head = s_mix_head_local;
	if (head != s_mix_head.load(std::memory_order_relaxed))
		s_mix_head.store(head, std::memory_order_release);
	if ((head - s_cached_mix_tail) >= 32)
	{
		s_cached_mix_tail = s_mix_tail.load(std::memory_order_acquire);
		if ((head - s_cached_mix_tail) >= 32 && s_mix_sleeping.load(std::memory_order_seq_cst))
		{
			std::lock_guard<std::mutex> lk(s_mix_mtx);
			s_mix_cv.notify_one();
		}
	}
}

void SPU2SyncMixWorker()
{
	if (!s_mix_worker_started)
		return;
	const u32 head = s_mix_head_local;
	if (head != s_mix_head.load(std::memory_order_relaxed))
		s_mix_head.store(head, std::memory_order_release);
	if (head == s_mix_tail.load(std::memory_order_acquire) &&
	    !s_mix_busy.load(std::memory_order_acquire))
	{
		s_cached_mix_tail = head;
		return;
	}
	std::unique_lock<std::mutex> lk(s_mix_mtx);
	s_mix_flush.store(true, std::memory_order_release);
	s_mix_cv.notify_one();
	s_mix_sync_cv.wait(lk, [head]() {
		return head == s_mix_tail.load(std::memory_order_acquire) &&
		       !s_mix_busy.load(std::memory_order_acquire);
	});
	s_cached_mix_tail = head;
}

void SPU2StopMixWorker()
{
	if (!s_mix_worker_started)
		return;
	SPU2SyncMixWorker();
	{
		std::lock_guard<std::mutex> lk(s_mix_mtx);
		s_mix_stop.store(true, std::memory_order_release);
		s_mix_cv.notify_one();
	}
	if (s_mix_thread.joinable())
		s_mix_thread.join();
	s_mix_worker_started = false;
}
#endif
