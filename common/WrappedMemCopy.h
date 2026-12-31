// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "common/Pcsx2Defs.h"

__ri static void MemCopy_SmallQwc(u128* dst, const u128* src, uint len)
{
	if (len <= 4) [[likely]]
	{
		for (uint i = 0; i < len; ++i)
			dst[i] = src[i];
		return;
	}
	memcpy(dst, src, len * 16);
}

[[maybe_unused]]
__ri static void MemCopy_WrappedDest(const u128* src, u128* destBase, uint& destStart, uint destSize, uint len)
{
	uint endpos = destStart + len;
	if (endpos <= destSize) [[likely]]
	{
		MemCopy_SmallQwc(&destBase[destStart], src, len);
		destStart = (endpos == destSize) ? 0 : endpos;
	}
	else
	{
		uint firstcopylen = destSize - destStart;
		MemCopy_SmallQwc(&destBase[destStart], src, firstcopylen);
		if (endpos < (destSize << 1)) [[likely]]
			destStart = endpos - destSize;
		else
			destStart = endpos % destSize;
		if (destStart > 0)
			MemCopy_SmallQwc(destBase, src + firstcopylen, destStart);
	}
}

[[maybe_unused]]
__ri static void MemCopy_WrappedSrc(const u128* srcBase, uint& srcStart, uint srcSize, u128* dest, uint len)
{
	uint endpos = srcStart + len;
	if (endpos <= srcSize) [[likely]]
	{
		MemCopy_SmallQwc(dest, &srcBase[srcStart], len);
		srcStart = (endpos == srcSize) ? 0 : endpos;
	}
	else
	{
		uint firstcopylen = srcSize - srcStart;
		MemCopy_SmallQwc(dest, &srcBase[srcStart], firstcopylen);
		if (endpos < (srcSize << 1)) [[likely]]
			srcStart = endpos - srcSize;
		else
			srcStart = endpos % srcSize;
		if (srcStart > 0)
			MemCopy_SmallQwc(dest + firstcopylen, srcBase, srcStart);
	}
}
