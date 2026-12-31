// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "common/Assertions.h"
#include "common/Pcsx2Defs.h"

#include "glad/gl.h"

#include <cstdint>
#include <memory>
#include <tuple>
#include <vector>

/// Provides a buffer for streaming data to the GPU, ideally in write-combined memory.
class GLStreamBuffer
{
public:
	virtual ~GLStreamBuffer();

	__fi GLuint GetGLBufferId() const { return m_buffer_id; }
	__fi GLenum GetGLTarget() const { return m_target; }
	__fi u32 GetSize() const { return m_size; }
	__fi bool IsPersistentMapped() const { return m_mapped_ptr != nullptr; }
	__fi u32 GetAllocGen() const { return m_alloc_gen; }

	void Bind();
	void Unbind();

	struct MappingResult
	{
		void* pointer;
		u32 buffer_offset;
		u32 index_aligned; // offset / alignment, suitable for base vertex
		u32 space_aligned; // remaining space / alignment
	};

	struct FastMapping
	{
		void* pointer;
		u32 buffer_offset;
		u32 index_aligned;
	};

	virtual MappingResult Map(u32 alignment, u32 min_size) = 0;
	virtual void Unmap(u32 used_size) = 0;
	virtual void FlushPending() {}
	virtual bool HasPendingFlush() const { return false; }

	template <u32 Alignment>
	__fi FastMapping MapPow2Fast(u32 min_size)
	{
		static_assert(Alignment != 0 && (Alignment & (Alignment - 1)) == 0);
		if (m_mapped_ptr)
		{
			u32 pos = m_position;
			if (pos > 0)
				pos = (pos + (Alignment - 1)) & ~(Alignment - 1);
			const u32 limit = m_available_block_end < m_size ? m_available_block_end : m_size;
			if (pos <= limit && min_size <= (limit - pos))
			{
				m_position = pos;
				return FastMapping{static_cast<void*>(m_mapped_ptr + pos), pos, pos >> __builtin_ctz(Alignment)};
			}
		}
		const MappingResult r = Map(Alignment, min_size);
		return FastMapping{r.pointer, r.buffer_offset, r.index_aligned};
	}

	__fi FastMapping MapPow2OffsetFast(u32 alignment, u32 align_mask, u32 min_size)
	{
		if (m_mapped_ptr && align_mask != UINT32_MAX)
		{
			u32 pos = m_position;
			if (pos > 0)
				pos = (pos + align_mask) & ~align_mask;
			const u32 limit = m_available_block_end < m_size ? m_available_block_end : m_size;
			if (pos <= limit && min_size <= (limit - pos))
			{
				m_position = pos;
				return FastMapping{static_cast<void*>(m_mapped_ptr + pos), pos, 0};
			}
		}
		const MappingResult r = Map(alignment, min_size);
		return FastMapping{r.pointer, r.buffer_offset, r.index_aligned};
	}

	__fi void UnmapFast(u32 used_size)
	{
		if (m_mapped_ptr)
		{
			pxAssert((m_position + used_size) <= m_size);
			if (!m_coherent && used_size > 0)
			{
				if (m_position < m_dirty_start)
					m_dirty_start = m_position;
				if (m_position + used_size > m_dirty_end)
					m_dirty_end = m_position + used_size;
				if (m_eager_flush)
					FlushPending();
			}
			m_position += used_size;
			return;
		}
		Unmap(used_size);
	}

	/// Returns the minimum granularity of blocks which sync objects will be created around.
	virtual u32 GetChunkSize() const = 0;

	static std::unique_ptr<GLStreamBuffer> Create(GLenum target, u32 size);

protected:
	GLStreamBuffer(GLenum target, GLuint buffer_id, u32 size);

	GLenum m_target;
	GLuint m_buffer_id;
	u32 m_size;
	// Non-null only for persistent BufferStorageStreamBuffer; enables non-virtual Map/Unmap fast path.
	u8* m_mapped_ptr = nullptr;
	u32 m_position = 0;
	u32 m_available_block_end = 0;
	u32 m_dirty_start = UINT32_MAX;
	u32 m_dirty_end = 0;
	u32 m_alloc_gen = 0;
	bool m_coherent = true;
	bool m_eager_flush = false;
};
