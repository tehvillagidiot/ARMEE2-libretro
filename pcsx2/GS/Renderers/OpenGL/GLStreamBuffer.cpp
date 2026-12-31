// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "GS/Renderers/OpenGL/GLStreamBuffer.h"
#include "GS/Renderers/OpenGL/GLState.h"

#include "common/BitUtils.h"
#include "common/AlignedMalloc.h"
#include "common/Assertions.h"

#include <array>
#include <cstdlib>
#include <cstring>

static __fi void SetBoundBufferCache(GLenum target, GLuint buffer_id)
{
	if (target == GL_ARRAY_BUFFER)
		GLState::array_buffer = buffer_id;
	else if (target == GL_UNIFORM_BUFFER)
		GLState::uniform_buffer = buffer_id;
	else if (target == GL_PIXEL_UNPACK_BUFFER)
		GLState::unpack_buffer = buffer_id;
}

GLStreamBuffer::GLStreamBuffer(GLenum target, GLuint buffer_id, u32 size)
	: m_target(target)
	, m_buffer_id(buffer_id)
	, m_size(size)
{
}

GLStreamBuffer::~GLStreamBuffer()
{
	glDeleteBuffers(1, &m_buffer_id);
}

void GLStreamBuffer::Bind()
{
	if (m_target == GL_ARRAY_BUFFER)
	{
		if (GLState::array_buffer == m_buffer_id)
			return;
		GLState::array_buffer = m_buffer_id;
	}
	else if (m_target == GL_UNIFORM_BUFFER)
	{
		if (GLState::uniform_buffer == m_buffer_id)
			return;
		GLState::uniform_buffer = m_buffer_id;
	}
	else if (m_target == GL_PIXEL_UNPACK_BUFFER)
	{
		if (GLState::unpack_buffer == m_buffer_id)
			return;
		GLState::unpack_buffer = m_buffer_id;
	}
	glBindBuffer(m_target, m_buffer_id);
}

void GLStreamBuffer::Unbind()
{
	if (m_target == GL_ARRAY_BUFFER)
	{
		if (GLState::array_buffer == 0)
			return;
		GLState::array_buffer = 0;
	}
	else if (m_target == GL_UNIFORM_BUFFER)
	{
		if (GLState::uniform_buffer == 0)
			return;
		GLState::uniform_buffer = 0;
	}
	else if (m_target == GL_PIXEL_UNPACK_BUFFER)
	{
		if (GLState::unpack_buffer == 0)
			return;
		GLState::unpack_buffer = 0;
	}
	glBindBuffer(m_target, 0);
}

namespace
{
	// Uses glBufferSubData() to update. Preferred for drivers which don't support {ARB,EXT}_buffer_storage.
	class BufferSubDataStreamBuffer final : public GLStreamBuffer
	{
	public:
		~BufferSubDataStreamBuffer() override { _aligned_free(m_cpu_buffer); }

		MappingResult Map(u32 alignment, u32 min_size) override
		{
			return MappingResult{static_cast<void*>(m_cpu_buffer), 0, 0, m_size / alignment};
		}

		void Unmap(u32 used_size) override
		{
			if (used_size == 0)
				return;

			glBindBuffer(m_target, m_buffer_id);
			glBufferSubData(m_target, 0, used_size, m_cpu_buffer);
		}

		u32 GetChunkSize() const override { return m_size; }

		static std::unique_ptr<GLStreamBuffer> Create(GLenum target, u32 size)
		{
			glGetError();

			GLuint buffer_id;
			glGenBuffers(1, &buffer_id);
			glBindBuffer(target, buffer_id);
			SetBoundBufferCache(target, buffer_id);
			glBufferData(target, size, nullptr, GL_STREAM_DRAW);

			GLenum err = glGetError();
			if (err != GL_NO_ERROR)
			{
				glBindBuffer(target, 0);
				SetBoundBufferCache(target, 0);
				glDeleteBuffers(1, &buffer_id);
				return {};
			}

			return std::unique_ptr<GLStreamBuffer>(new BufferSubDataStreamBuffer(target, buffer_id, size));
		}

	private:
		BufferSubDataStreamBuffer(GLenum target, GLuint buffer_id, u32 size)
			: GLStreamBuffer(target, buffer_id, size)
		{
			m_cpu_buffer = static_cast<u8*>(_aligned_malloc(size, 32));
			if (!m_cpu_buffer)
				pxFailRel("Failed to allocate CPU storage for GL buffer");
		}

		u8* m_cpu_buffer;
	};

	// Uses BufferData() to orphan the buffer after every update. Used on Mali where BufferSubData forces a sync.
	class BufferDataStreamBuffer final : public GLStreamBuffer
	{
	public:
		~BufferDataStreamBuffer() override { _aligned_free(m_cpu_buffer); }

		MappingResult Map(u32 alignment, u32 min_size) override
		{
			return MappingResult{static_cast<void*>(m_cpu_buffer), 0, 0, m_size / alignment};
		}

		void Unmap(u32 used_size) override
		{
			if (used_size == 0)
				return;

			glBindBuffer(m_target, m_buffer_id);
			glBufferData(m_target, used_size, m_cpu_buffer, GL_STREAM_DRAW);
		}

		u32 GetChunkSize() const override { return m_size; }

		static std::unique_ptr<GLStreamBuffer> Create(GLenum target, u32 size)
		{
			glGetError();

			GLuint buffer_id;
			glGenBuffers(1, &buffer_id);
			glBindBuffer(target, buffer_id);
			SetBoundBufferCache(target, buffer_id);
			glBufferData(target, size, nullptr, GL_STREAM_DRAW);

			GLenum err = glGetError();
			if (err != GL_NO_ERROR)
			{
				glBindBuffer(target, 0);
				SetBoundBufferCache(target, 0);
				glDeleteBuffers(1, &buffer_id);
				return {};
			}

			return std::unique_ptr<GLStreamBuffer>(new BufferDataStreamBuffer(target, buffer_id, size));
		}

	private:
		BufferDataStreamBuffer(GLenum target, GLuint buffer_id, u32 size)
			: GLStreamBuffer(target, buffer_id, size)
		{
			m_cpu_buffer = static_cast<u8*>(_aligned_malloc(size, 32));
			if (!m_cpu_buffer)
				pxFailRel("Failed to allocate CPU storage for GL buffer");
		}

		u8* m_cpu_buffer;
	};

	// Base class for implementations which require syncing.
	class SyncingStreamBuffer : public GLStreamBuffer
	{
	public:
		enum : u32
		{
			NUM_SYNC_POINTS = 16
		};

		virtual ~SyncingStreamBuffer() override
		{
			for (u32 i = m_available_block_index; i <= m_used_block_index; i++)
			{
				pxAssert(m_sync_objects[i]);
				glDeleteSync(m_sync_objects[i]);
			}
		}

	protected:
		SyncingStreamBuffer(GLenum target, GLuint buffer_id, u32 size)
			: GLStreamBuffer(target, buffer_id, size)
			, m_bytes_per_block((size + (NUM_SYNC_POINTS)-1) / NUM_SYNC_POINTS)
			, m_block_shift(((m_bytes_per_block & (m_bytes_per_block - 1u)) == 0) ? static_cast<u32>(__builtin_ctz(m_bytes_per_block)) : 0u)
		{
		}

		__fi u32 GetSyncIndexForOffset(u32 offset)
		{
			return m_block_shift ? (offset >> m_block_shift) : (offset / m_bytes_per_block);
		}

		__fi void AddSyncsForOffset(u32 offset)
		{
			const u32 end = GetSyncIndexForOffset(offset);
			for (; m_used_block_index < end; m_used_block_index++)
			{
				pxAssert(!m_sync_objects[m_used_block_index]);
				m_sync_objects[m_used_block_index] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
			}
		}

		__fi void WaitForSync(GLsync& sync)
		{
			glClientWaitSync(sync, GL_SYNC_FLUSH_COMMANDS_BIT, GL_TIMEOUT_IGNORED);
			glDeleteSync(sync);
			sync = nullptr;
		}

		__fi void EnsureSyncsWaitedForOffset(u32 offset)
		{
			const u32 end = std::min<u32>(GetSyncIndexForOffset(offset) + 1, NUM_SYNC_POINTS);
			for (; m_available_block_index < end; m_available_block_index++)
			{
				pxAssert(m_sync_objects[m_available_block_index]);
				WaitForSync(m_sync_objects[m_available_block_index]);
			}
		}

		void AllocateSpace(u32 size)
		{
			FlushPending();
			// add sync objects for writes since the last allocation
			AddSyncsForOffset(m_position);

			// wait for sync objects for the space we want to use
			EnsureSyncsWaitedForOffset(m_position + size);

			// wrap-around?
			if ((m_position + size) > m_size)
			{
				// current position ... buffer end
				AddSyncsForOffset(m_size);

				// rewind, and try again
				m_position = 0;

				// wait for the sync at the start of the buffer
				WaitForSync(m_sync_objects[0]);
				m_available_block_index = 1;

				// and however much more we need to satisfy the allocation
				EnsureSyncsWaitedForOffset(size);
				m_used_block_index = 0;
			}
			m_available_block_end = m_available_block_index * m_bytes_per_block;
			m_alloc_gen++;
		}

		u32 GetChunkSize() const override { return m_size / NUM_SYNC_POINTS; }

		u32 m_used_block_index = 0;
		u32 m_available_block_index = NUM_SYNC_POINTS;
		u32 m_bytes_per_block;
		u32 m_block_shift = 0;
		std::array<GLsync, NUM_SYNC_POINTS> m_sync_objects{};
	};

	class BufferStorageStreamBuffer : public SyncingStreamBuffer
	{
	public:
		~BufferStorageStreamBuffer() override
		{
			glBindBuffer(m_target, m_buffer_id);
			glUnmapBuffer(m_target);
			glBindBuffer(m_target, 0);
			SetBoundBufferCache(m_target, 0);
		}

		MappingResult Map(u32 alignment, u32 min_size) override
		{
			const bool is_pow2 = (alignment & (alignment - 1)) == 0;
			if (m_position > 0)
				m_position = is_pow2 ? ((m_position + alignment - 1) & ~(alignment - 1)) : Common::AlignUp(m_position, alignment);

			// Inline fast path: skip AllocateSpace() (2-4 integer divisions + sync loop)
			// when the allocation fits within the already-waited block range.
			if ((m_position + min_size) > m_available_block_end || (m_position + min_size) > m_size)
				AllocateSpace(min_size);
			pxAssert((m_position + min_size) <= m_available_block_end);

			const u32 free_space_in_block = m_available_block_end - m_position;
			u32 idx_aligned, space_aligned;
			if (is_pow2) [[likely]]
			{
				const u32 shift = static_cast<u32>(__builtin_ctz(alignment));
				idx_aligned = m_position >> shift;
				space_aligned = free_space_in_block >> shift;
			}
			else
			{
				idx_aligned = m_position / alignment;
				space_aligned = free_space_in_block / alignment;
			}
			return MappingResult{static_cast<void*>(m_mapped_ptr + m_position), m_position, idx_aligned, space_aligned};
		}

		void Unmap(u32 used_size) override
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
		}

		void FlushPending() override
		{
			if (m_coherent || m_dirty_end <= m_dirty_start)
				return;
			// m_index_stream_buffer is permanently bound as GL_ELEMENT_ARRAY_BUFFER in m_vao;
			// GLState tracks ARRAY/UNIFORM/PIXEL_UNPACK bindings to avoid redundant glBindBuffer calls.
			if (m_target != GL_ELEMENT_ARRAY_BUFFER)
				Bind();
			glFlushMappedBufferRange(m_target, m_dirty_start, m_dirty_end - m_dirty_start);
			m_dirty_start = UINT32_MAX;
			m_dirty_end = 0;
		}

		bool HasPendingFlush() const override
		{
			return !m_coherent && m_dirty_end > m_dirty_start;
		}

		static std::unique_ptr<GLStreamBuffer> Create(GLenum target, u32 size, bool coherent = true)
		{
			glGetError();

			GLuint buffer_id;
			glGenBuffers(1, &buffer_id);
			glBindBuffer(target, buffer_id);
			SetBoundBufferCache(target, buffer_id);

			const u32 flags = GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | (coherent ? GL_MAP_COHERENT_BIT : 0);
			const u32 map_flags = GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | (coherent ? 0 : GL_MAP_FLUSH_EXPLICIT_BIT);
			if (GLAD_GL_VERSION_4_4 || GLAD_GL_ARB_buffer_storage)
				glBufferStorage(target, size, nullptr, flags);
			else if (GLAD_GL_EXT_buffer_storage)
				glBufferStorageEXT(target, size, nullptr, flags);

			GLenum err = glGetError();
			if (err != GL_NO_ERROR)
			{
				glBindBuffer(target, 0);
				SetBoundBufferCache(target, 0);
				glDeleteBuffers(1, &buffer_id);
				return {};
			}

			u8* mapped_ptr = static_cast<u8*>(glMapBufferRange(target, 0, size, map_flags));
			pxAssertRel(mapped_ptr, "Persistent buffer was mapped");

			return std::unique_ptr<GLStreamBuffer>(
				new BufferStorageStreamBuffer(target, buffer_id, size, mapped_ptr, coherent));
		}

	private:
		BufferStorageStreamBuffer(GLenum target, GLuint buffer_id, u32 size, u8* mapped_ptr, bool coherent)
			: SyncingStreamBuffer(target, buffer_id, size)
		{
			m_mapped_ptr = mapped_ptr;
			m_coherent = coherent;
			static const bool eager = []() {
				const char* e = std::getenv("ARMEE2_GL_EAGER_FLUSH");
				return e && e[0] == '1';
			}();
			m_eager_flush = eager;
			m_available_block_end = m_available_block_index * m_bytes_per_block;
			m_alloc_gen++;
		}
	};
} // namespace

std::unique_ptr<GLStreamBuffer> GLStreamBuffer::Create(GLenum target, u32 size)
{
	// Runtime A/B test toggle for Panfrost / ARM64 non-coherent memory:
	//   coherent (default) : GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT
	//   flush              : GL_MAP_PERSISTENT_BIT + GL_MAP_FLUSH_EXPLICIT_BIT
	//   orphan             : BufferData() orphaning (noted above for Mali)
	//   subdata            : BufferSubData()
	static const char* const mode = std::getenv("ARMEE2_GL_STREAM_MODE");
	if (mode)
	{
		if (std::strcmp(mode, "orphan") == 0)
			return BufferDataStreamBuffer::Create(target, size);
		if (std::strcmp(mode, "subdata") == 0)
			return BufferSubDataStreamBuffer::Create(target, size);
	}

	std::unique_ptr<GLStreamBuffer> buf;
	if (GLAD_GL_VERSION_4_4 || GLAD_GL_ARB_buffer_storage || GLAD_GL_EXT_buffer_storage)
	{
		// Iter 24: default to non-coherent persistent mapping + explicit flush on Panfrost/ARM64
		// (+1.56 FPS / -1.12 ms avg / -3.33 ms max on Demo Mode). Set ARMEE2_GL_STREAM_MODE=coherent to override.
		const bool coherent = (mode && std::strcmp(mode, "coherent") == 0);
		buf = BufferStorageStreamBuffer::Create(target, size, coherent);
		if (buf)
			return buf;
	}

	// BufferSubData is slower on all drivers except NVIDIA...
	const char* vendor = reinterpret_cast<const char*>(glGetString(GL_VENDOR));
	if (std::strstr(vendor, "NVIDIA"))
		return BufferSubDataStreamBuffer::Create(target, size);
	else
		return BufferDataStreamBuffer::Create(target, size);
}
