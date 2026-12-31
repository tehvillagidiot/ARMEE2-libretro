// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "GS/Renderers/OpenGL/GSDeviceOGL.h"
#include "GS/Renderers/OpenGL/GSTextureOGL.h"
#include "GS/Renderers/OpenGL/GLState.h"
#include "GS/GSExtra.h"
#include "GS/GSPerfMon.h"
#include "GS/GSGL.h"

#include "common/Console.h"
#include "common/BitUtils.h"
#include "common/AlignedMalloc.h"
#include "common/StringUtil.h"

#include <cstdlib>

// Looking across a range of GPUs, the optimal copy alignment for Vulkan drivers seems
// to be between 1 (AMD/NV) and 64 (Intel). So, we'll go with 64 here.
static constexpr u32 TEXTURE_UPLOAD_ALIGNMENT = 64;

// The pitch alignment must be less or equal to the upload alignment.
// We need 32 here for AVX2, so 64 is also fine.
static constexpr u32 TEXTURE_UPLOAD_PITCH_ALIGNMENT = 64;

GSTextureOGL::GSTextureOGL(Usage usage, int width, int height, int levels, Format format, bool defer_gl)
{
	// OpenGL didn't like dimensions of size 0
	m_size.x = std::max(1, width);
	m_size.y = std::max(1, height);
	m_usage = usage;
	m_format = format;
	m_id_box = std::make_shared<std::atomic<GLuint>>(0);
	m_mipmap_levels = 1;

	// Bunch of constant parameter
	switch (m_format)
	{
		// 1 channel integer
		case Format::PrimID:
			m_gl_format = GL_R32F;
			m_int_format = GL_RED;
			m_int_type = GL_INT;
			m_int_shift = 2;
			break;
		case Format::UInt32:
			m_gl_format = GL_R32UI;
			m_int_format = GL_RED_INTEGER;
			m_int_type = GL_UNSIGNED_INT;
			m_int_shift = 2;
			break;
		case Format::UInt16:
			m_gl_format = GL_R16UI;
			m_int_format = GL_RED_INTEGER;
			m_int_type = GL_UNSIGNED_SHORT;
			m_int_shift = 1;
			break;

		// 1 channel normalized
		case Format::UNorm8:
			m_gl_format = GL_R8;
			m_int_format = GL_RED;
			m_int_type = GL_UNSIGNED_BYTE;
			m_int_shift = 0;
			break;
		
		// 1 channel float
		case Format::DepthColor:
			m_gl_format = GL_R32F;
			m_int_format = GL_RED;
			m_int_type = GL_FLOAT;
			m_int_shift = 2;
			break;

		// 4 channel normalized
		case Format::Color:
			m_gl_format = GL_RGBA8;
			m_int_format = GL_RGBA;
			m_int_type = GL_UNSIGNED_BYTE;
			m_int_shift = 2;
			break;

		// 4 channel normalized with 2 bits of alpha
		case Format::ColorHQ:
			m_gl_format = GL_RGB10_A2;
			m_int_format = GL_RGBA;
			m_int_type = GL_UNSIGNED_INT_2_10_10_10_REV;
			m_int_shift = 2;
			break;

		// 4 channel float
		case Format::ColorHDR:
			m_gl_format = GL_RGBA16F;
			m_int_format = GL_RGBA;
			m_int_type = GL_HALF_FLOAT;
			m_int_shift = 3;
			break;

		// 4 channel normalized  
		case Format::ColorClip:
			m_gl_format = GL_RGBA16;
			m_int_format = GL_RGBA;
			m_int_type = GL_UNSIGNED_SHORT;
			m_int_shift = 3;
			break;

		// Depth buffer
		case Format::DepthStencil:
		{
			if (!g_gs_device->Features().framebuffer_fetch)
			{
				m_gl_format = GL_DEPTH32F_STENCIL8;
				m_int_format = GL_DEPTH_STENCIL;
				m_int_type = GL_FLOAT_32_UNSIGNED_INT_24_8_REV;
				m_int_shift = 3; // 4 bytes for depth + 4 bytes for stencil by texels
			}
			else
			{
				m_gl_format = GL_DEPTH_COMPONENT32F;
				m_int_format = GL_DEPTH_COMPONENT;
				m_int_type = GL_FLOAT;
				m_int_shift = 2;
			}
		}
		break;

		case Format::BC1:
			m_gl_format = GL_COMPRESSED_RGBA_S3TC_DXT1_EXT;
			m_int_format = GL_COMPRESSED_RGBA_S3TC_DXT1_EXT;
			m_int_type = GL_UNSIGNED_BYTE;
			m_int_shift = 1;
			break;

		case Format::BC2:
			m_gl_format = GL_COMPRESSED_RGBA_S3TC_DXT3_EXT;
			m_int_format = GL_COMPRESSED_RGBA_S3TC_DXT3_EXT;
			m_int_type = GL_UNSIGNED_BYTE;
			m_int_shift = 1;
			break;

		case Format::BC3:
			m_gl_format = GL_COMPRESSED_RGBA_S3TC_DXT5_EXT;
			m_int_format = GL_COMPRESSED_RGBA_S3TC_DXT5_EXT;
			m_int_type = GL_UNSIGNED_BYTE;
			m_int_shift = 1;
			break;

		case Format::BC7:
			m_gl_format = GL_COMPRESSED_RGBA_BPTC_UNORM_ARB;
			m_int_format = GL_COMPRESSED_RGBA_BPTC_UNORM_ARB;
			m_int_type = GL_UNSIGNED_BYTE;
			m_int_shift = 1;
			break;

		case Format::Invalid:
			m_int_format = 0;
			m_int_type = 0;
			m_int_shift = 0;
			pxAssert(0);
	}

	// Only 32 bits input texture will be supported for mipmap
	if (IsTexture())
		m_mipmap_levels = levels;

	if (defer_gl)
		return;

	// Create a gl object (texture isn't allocated here)
	GLuint id = 0;
	glCreateTextures(GL_TEXTURE_2D, 1, &id);
	if (m_format == Format::UNorm8)
	{
		// Emulate DX behavior, beside it avoid special code in shader to differentiate
		// palette texture from a GL_RGBA target or a GL_R texture.
		glTextureParameteri(id, GL_TEXTURE_SWIZZLE_A, GL_RED);
	}

	glTextureStorage2D(id, m_mipmap_levels, m_gl_format, m_size.x, m_size.y);
	m_id_box->store(id, std::memory_order_release);
}

GSTextureOGL::~GSTextureOGL()
{
	if (GSDeviceOGL* dev = GSDeviceOGL::GetInstance(); dev && dev->ShouldDispatchGL())
	{
		if (dev->IsTextureInFlight(this))
			dev->WaitForTextureNotInFlight(this);
		std::shared_ptr<std::atomic<GLuint>> id_box = std::move(m_id_box);
		if (!id_box)
			return;
		dev->EnqueueAsyncFn([dev, id_box = std::move(id_box)] {
			const GLuint tex_id = id_box->load(std::memory_order_relaxed);
			if (tex_id == 0)
				return;
			dev->OMUnbindTextureByID(tex_id);
			for (GLuint& tex : GLState::tex_unit)
			{
				if (tex_id == tex)
					tex = 0;
			}
			glDeleteTextures(1, &tex_id);
		});
		return;
	}
	const GLuint tex_id = m_id_box ? m_id_box->load(std::memory_order_relaxed) : 0;
	if (tex_id == 0)
		return;
	// Textures aren't cleared from attachments on deletion.
	GSDeviceOGL::GetInstance()->OMUnbindTexture(this);

	// But they are unbound.
	for (GLuint& tex : GLState::tex_unit)
	{
		if (tex_id == tex)
			tex = 0;
	}

	glDeleteTextures(1, &tex_id);
}

void* GSTextureOGL::GetNativeHandle() const
{
	if (m_id_box->load(std::memory_order_acquire) == 0)
	{
		if (GSDeviceOGL* dev = GSDeviceOGL::GetInstance(); dev && dev->ShouldDispatchGL())
			dev->FlushGLWorker();
	}
	return reinterpret_cast<void*>(static_cast<uintptr_t>(m_id_box->load(std::memory_order_acquire)));
}

void GSTextureOGL::UpdateAsyncImpl(const GSVector4i& r, const void* data, int pitch, int layer)
{
	// Always runs on GLWorker with tightly packed bytes already staged in m_gl_arena
	// (immutable until m_gl_arena_tail advances after this call returns). Upload directly
	// to avoid a second full StrideMemCpy into the PBO, glFlushMappedBufferRange, and syncs.
	if (GLState::unpack_buffer != 0)
	{
		glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
		GLState::unpack_buffer = 0;
	}
	const u32 row_bytes = static_cast<u32>(r.width()) << m_int_shift;
	const GLint row_length = (static_cast<u32>(pitch) == row_bytes) ? 0 : (pitch >> m_int_shift);
	if (GLState::unpack_row_length != row_length)
	{
		GLState::unpack_row_length = row_length;
		glPixelStorei(GL_UNPACK_ROW_LENGTH, row_length);
	}
	const GLuint tex_id = GetID();
	GL_PUSH("Upload Texture %d", tex_id);
	g_perfmon.Put(GSPerfMon::TextureUploads, 1);
	glTextureSubImage2D(tex_id, layer, r.x, r.y, r.width(), r.height(), m_int_format, m_int_type, data);
}

bool GSTextureOGL::Update(const GSVector4i& r, const void* data, int pitch, int layer)
{
	pxAssert(!IsDepthStencil());

	if (layer >= m_mipmap_levels)
		return true;

	if (GSDeviceOGL* dev = GSDeviceOGL::GetInstance(); dev && dev->ShouldDispatchGL())
	{
		// Enqueue any pending clear/invalidate FIRST in strict FIFO order so subsequent
		// async upload lands after the clear without requiring a synchronous GL drain.
		dev->EnqueuePendingClear(this, true);
		if (!IsCompressedFormat() && r.width() > 0 && r.height() > 0)
		{
			const u32 row_bytes = static_cast<u32>(r.width()) << m_int_shift;
			if (dev->EnqueueTextureUpdate(this, r, data, pitch, row_bytes, layer))
			{
				m_needs_mipmaps_generated = true;
				return true;
			}
		}
		bool ret = false;
		dev->RunOnGLThread([&] { ret = Update(r, data, pitch, layer); }, 2);
		return ret;
	}

	// Default upload path for the texture is the Map/Unmap
	// This path is mostly used for palette. But also for texture that could
	// overflow the pbo buffer
	// Data upload is rather small typically 64B or 1024B. So don't bother with PBO
	// and directly send the data to the GL synchronously
	GSDeviceOGL::GetInstance()->CommitClear(this, true);

	const u32 preferred_pitch = Common::AlignUpPow2(r.width() << m_int_shift, TEXTURE_UPLOAD_PITCH_ALIGNMENT);
	const u32 map_size = r.height() * preferred_pitch;

#if 0
	if (r.height() == 1) {
		// Palette data. Transfer is small either 64B or 1024B.
		// Sometimes it is faster, sometimes slower.
		glTextureSubImage2D(m_texture_id, GL_TEX_LEVEL_0, r.x, r.y, r.width(), r.height(), m_int_format, m_int_type, data);
		return true;
	}
#endif

	const GLuint tex_id = GetID();
	GL_PUSH("Upload Texture %d", tex_id);
	g_perfmon.Put(GSPerfMon::TextureUploads, 1);

	// Don't use PBOs for huge texture uploads, let the driver sort it out.
	// Otherwise we'll just be syncing, or worse, crashing because the PBO routine above isn't great.
	GLStreamBuffer* const sb = GSDeviceOGL::GetInstance()->GetTextureUploadBuffer();
	if (IsCompressedFormat())
	{
		if (GLState::unpack_buffer != 0)
		{
			glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
			GLState::unpack_buffer = 0;
		}
		const u32 row_length = CalcUploadRowLengthFromPitch(pitch);
		const u32 upload_size = CalcUploadSize(r.height(), pitch);
		if (GLState::unpack_row_length != static_cast<GLint>(row_length))
		{
			GLState::unpack_row_length = static_cast<GLint>(row_length);
			glPixelStorei(GL_UNPACK_ROW_LENGTH, row_length);
		}
		glCompressedTextureSubImage2D(tex_id, layer, r.x, r.y, r.width(), r.height(), m_int_format, upload_size, data);
	}
	else if (!sb || map_size > sb->GetChunkSize())
	{
		if (GLState::unpack_buffer != 0)
		{
			glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
			GLState::unpack_buffer = 0;
		}
		const u32 row_bytes = static_cast<u32>(r.width()) << m_int_shift;
		const GLint row_length = (static_cast<u32>(pitch) == row_bytes) ? 0 : (pitch >> m_int_shift);
		if (GLState::unpack_row_length != row_length)
		{
			GLState::unpack_row_length = row_length;
			glPixelStorei(GL_UNPACK_ROW_LENGTH, row_length);
		}
		glTextureSubImage2D(tex_id, layer, r.x, r.y, r.width(), r.height(), m_int_format, m_int_type, data);
	}
	else
	{
		const auto map = sb->Map(TEXTURE_UPLOAD_ALIGNMENT, map_size);
		StringUtil::StrideMemCpy(map.pointer, preferred_pitch, data, pitch, r.width() << m_int_shift, r.height());
		sb->Unmap(map_size);
		const GLuint buf_id = sb->GetGLBufferId();
		if (sb->HasPendingFlush())
			sb->FlushPending();
		else if (GLState::unpack_buffer != buf_id)
			sb->Bind();

		const GLint row_length = static_cast<GLint>(CalcUploadRowLengthFromPitch(preferred_pitch));
		if (GLState::unpack_row_length != row_length)
		{
			GLState::unpack_row_length = row_length;
			glPixelStorei(GL_UNPACK_ROW_LENGTH, row_length);
		}

		glTextureSubImage2D(tex_id, layer, r.x, r.y, r.width(), r.height(), m_int_format, m_int_type,
			reinterpret_cast<void*>(static_cast<uintptr_t>(map.buffer_offset)));
	}

	m_needs_mipmaps_generated = true;

	return true;
}

bool GSTextureOGL::Map(GSMap& m, const GSVector4i* _r, int layer)
{
	if (layer >= m_mipmap_levels || IsCompressedFormat())
		return false;

	if (GSDeviceOGL* dev = GSDeviceOGL::GetInstance(); dev && dev->ShouldDispatchGL())
	{
		const GSVector4i r_chk = _r ? *_r : GSVector4i(0, 0, m_size.x, m_size.y);
		if (r_chk.width() > 0 && r_chk.height() > 0)
		{
			const u32 row_bytes = static_cast<u32>(r_chk.width()) << m_int_shift;
			if (static_cast<u64>(row_bytes) * static_cast<u64>(r_chk.height()) <= (4u * 1024u * 1024u))
				return false; // Route through async Update() (handles EnqueuePendingClear FIFO) instead of 2x sync Map/Unmap!
		}
		dev->EnqueuePendingClear(this, true);
		bool ret = false;
		dev->RunOnGLThread([&] { ret = Map(m, _r, layer); }, 2);
		return ret;
	}

	GSDeviceOGL::GetInstance()->CommitClear(this, true);

	GSVector4i r = _r ? *_r : GSVector4i(0, 0, m_size.x, m_size.y);
	// Will need some investigation
	pxAssert(r.width() != 0);
	pxAssert(r.height() != 0);

	const u32 pitch = Common::AlignUpPow2(r.width() << m_int_shift, TEXTURE_UPLOAD_PITCH_ALIGNMENT);
	m.pitch = pitch;

	if (IsTexture() || IsRenderTarget())
	{
		const u32 upload_size = CalcUploadSize(r.height(), pitch);
		GLStreamBuffer* sb = GSDeviceOGL::GetInstance()->GetTextureUploadBuffer();
		if (!sb || upload_size > sb->GetChunkSize())
			return false;

		GL_PUSH_("Upload Texture %d", GetID()); // POP is in Unmap
		g_perfmon.Put(GSPerfMon::TextureUploads, 1);

		const auto map = sb->Map(TEXTURE_UPLOAD_ALIGNMENT, upload_size);
		m.bits = static_cast<u8*>(map.pointer);

		// Save the area for the unmap
		m_r_x = r.x;
		m_r_y = r.y;
		m_r_w = r.width();
		m_r_h = r.height();
		m_layer = layer;
		m_map_offset = map.buffer_offset;

		return true;
	}

	return false;
}

void GSTextureOGL::Unmap()
{
	if (GSDeviceOGL* dev = GSDeviceOGL::GetInstance(); dev && dev->ShouldDispatchGL())
	{
		dev->RunOnGLThread([&] { Unmap(); }, 2);
		return;
	}
	if (IsTexture() || IsRenderTarget())
	{
		GSDeviceOGL::GetInstance()->CommitClear(this, true);

		const u32 pitch = Common::AlignUpPow2(m_r_w << m_int_shift, TEXTURE_UPLOAD_PITCH_ALIGNMENT);
		const u32 upload_size = pitch * m_r_h;
		GLStreamBuffer* sb = GSDeviceOGL::GetInstance()->GetTextureUploadBuffer();
		sb->Unmap(upload_size);
		const GLuint buf_id = sb->GetGLBufferId();
		if (sb->HasPendingFlush())
			sb->FlushPending();
		else if (GLState::unpack_buffer != buf_id)
			sb->Bind();

		const GLint row_length = static_cast<GLint>(CalcUploadRowLengthFromPitch(pitch));
		if (GLState::unpack_row_length != row_length)
		{
			GLState::unpack_row_length = row_length;
			glPixelStorei(GL_UNPACK_ROW_LENGTH, row_length);
		}

		glTextureSubImage2D(GetID(), m_layer, m_r_x, m_r_y, m_r_w, m_r_h, m_int_format, m_int_type,
			reinterpret_cast<void*>(static_cast<uintptr_t>(m_map_offset)));

		m_needs_mipmaps_generated = true;

		GL_POP(); // PUSH is in Map
	}
}

void GSTextureOGL::GenerateMipmap()
{
	if (GSDeviceOGL* dev = GSDeviceOGL::GetInstance(); dev && dev->ShouldDispatchGL())
	{
		u64 head;
		auto& slot = dev->AcquireGLSlot(head);
		slot.kind = GSDeviceOGL::GLCmdSlot::Kind::GenMipmap;
		slot.mip_tex = this;
		dev->PublishGLSlot(head, this);
		return;
	}
	pxAssert(m_mipmap_levels > 1);
	GSDeviceOGL::GetInstance()->CommitClear(this, true);
	glGenerateTextureMipmap(GetID());
}

#ifdef PCSX2_DEVBUILD

void GSTextureOGL::SetDebugName(std::string_view name)
{
	if (name.empty())
		return;

	if (GSDeviceOGL* dev = GSDeviceOGL::GetInstance(); dev && dev->ShouldDispatchGL())
	{
		m_debug_name = name;
		std::string name_copy(name);
		dev->EnqueueAsyncFn([this, name_copy = std::move(name_copy)] {
			if (glObjectLabel)
				glObjectLabel(GL_TEXTURE, GetID(), static_cast<GLsizei>(name_copy.length()), static_cast<const GLchar*>(name_copy.data()));
		}, this);
		return;
	}

	if (glObjectLabel)
		glObjectLabel(GL_TEXTURE, GetID(), static_cast<GLsizei>(name.length()), static_cast<const GLchar*>(name.data()));

	m_debug_name = name;
}

#endif

GSDownloadTextureOGL::GSDownloadTextureOGL(u32 width, u32 height, GSTexture::Format format)
	: GSDownloadTexture(width, height, format)
{
}

GSDownloadTextureOGL::~GSDownloadTextureOGL()
{
	if (m_buffer_id != 0)
	{
		if (GSDeviceOGL* dev = GSDeviceOGL::GetInstance(); dev && dev->ShouldDispatchGL())
		{
			dev->RunOnGLThread([this] {
				if (m_sync)
					glDeleteSync(m_sync);
				if (m_map_pointer)
				{
					glBindBuffer(GL_PIXEL_PACK_BUFFER, m_buffer_id);
					glUnmapBuffer(GL_PIXEL_PACK_BUFFER);
					glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
				}
				glDeleteBuffers(1, &m_buffer_id);
			});
			return;
		}
		if (m_sync)
			glDeleteSync(m_sync);

		if (m_map_pointer)
		{
			glBindBuffer(GL_PIXEL_PACK_BUFFER, m_buffer_id);
			glUnmapBuffer(GL_PIXEL_PACK_BUFFER);
			glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
		}

		glDeleteBuffers(1, &m_buffer_id);
	}
	else if (m_cpu_buffer)
	{
		_aligned_free(m_cpu_buffer);
	}
}

std::unique_ptr<GSDownloadTextureOGL> GSDownloadTextureOGL::Create(u32 width, u32 height, GSTexture::Format format)
{
	if (GSDeviceOGL* dev = GSDeviceOGL::GetInstance(); dev && dev->ShouldDispatchGL())
	{
		std::unique_ptr<GSDownloadTextureOGL> ret;
		dev->RunOnGLThread([&] { ret = Create(width, height, format); });
		return ret;
	}
	const u32 buffer_size = GetBufferSize(width, height, format, TEXTURE_UPLOAD_PITCH_ALIGNMENT);

	static const bool force_async_pbo = (std::getenv("ARMEE2_ASYNC_RB") != nullptr);
	const bool use_buffer_storage = (GLAD_GL_VERSION_4_4 || GLAD_GL_ARB_buffer_storage || GLAD_GL_EXT_buffer_storage) &&
	                                (force_async_pbo || !GSDeviceOGL::GetInstance()->IsDownloadPBODisabled());
	if (use_buffer_storage)
	{
		GLuint buffer_id;
		glGenBuffers(1, &buffer_id);
		glBindBuffer(GL_PIXEL_PACK_BUFFER, buffer_id);

		const u32 flags = GL_MAP_READ_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
		const u32 map_flags = GL_MAP_READ_BIT | GL_MAP_PERSISTENT_BIT;

		if (GLAD_GL_VERSION_4_4 || GLAD_GL_ARB_buffer_storage)
			glBufferStorage(GL_PIXEL_PACK_BUFFER, buffer_size, nullptr, flags);
		else if (GLAD_GL_EXT_buffer_storage)
			glBufferStorageEXT(GL_PIXEL_PACK_BUFFER, buffer_size, nullptr, flags);

		u8* buffer_map = static_cast<u8*>(glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0, buffer_size, map_flags));

		glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);

		if (!buffer_map)
		{
			Console.Error("Failed to map persistent download buffer");
			glDeleteBuffers(1, &buffer_id);
			return {};
		}

		std::unique_ptr<GSDownloadTextureOGL> ret(new GSDownloadTextureOGL(width, height, format));
		ret->m_buffer_id = buffer_id;
		ret->m_buffer_size = buffer_size;
		ret->m_map_pointer = buffer_map;
		return ret;
	}

	// Fallback to glReadPixels() + CPU buffer.
	u8* cpu_buffer = static_cast<u8*>(_aligned_malloc(buffer_size, VECTOR_ALIGNMENT));
	if (!cpu_buffer)
		return {};

	std::unique_ptr<GSDownloadTextureOGL> ret(new GSDownloadTextureOGL(width, height, format));
	ret->m_cpu_buffer = cpu_buffer;
	ret->m_map_pointer = cpu_buffer;
	return ret;
}

void GSDownloadTextureOGL::CopyFromTexture(
	const GSVector4i& drc, GSTexture* stex, const GSVector4i& src, u32 src_level, bool use_transfer_pitch)
{
	if (GSDeviceOGL* dev = GSDeviceOGL::GetInstance(); dev && dev->ShouldDispatchGL())
	{
		dev->EnqueuePendingClear(stex, true);
		dev->RunOnGLThread([&] { CopyFromTexture(drc, stex, src, src_level, use_transfer_pitch); });
		return;
	}
	GSTextureOGL* const glTex = static_cast<GSTextureOGL*>(stex);
	GSDeviceOGL::GetInstance()->CommitClear(glTex, true);

	pxAssert(glTex->GetFormat() == m_format);
	pxAssert(drc.width() == src.width() && drc.height() == src.height());
	pxAssert(src.z <= glTex->GetWidth() && src.w <= glTex->GetHeight());
	pxAssert(static_cast<u32>(drc.z) <= m_width && static_cast<u32>(drc.w) <= m_height);
	pxAssert(src_level < static_cast<u32>(glTex->GetMipmapLevels()));
	pxAssert((drc.left == 0 && drc.top == 0) || !use_transfer_pitch);

	u32 copy_offset, copy_size, copy_rows;
	m_current_pitch = GetTransferPitch(use_transfer_pitch ? static_cast<u32>(drc.width()) : m_width, TEXTURE_UPLOAD_PITCH_ALIGNMENT);
	GetTransferSize(drc, &copy_offset, &copy_size, &copy_rows);
	g_perfmon.Put(GSPerfMon::Readbacks, 1);

	glBindFramebuffer(GL_READ_FRAMEBUFFER, GSDeviceOGL::GetInstance()->GetFBORead());
	glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, glTex->GetID(), 0);

	const GLint pack_align = static_cast<GLint>(1u << glTex->GetIntShift());
	if (GLState::pack_alignment != pack_align)
	{
		GLState::pack_alignment = pack_align;
		glPixelStorei(GL_PACK_ALIGNMENT, pack_align);
	}
	const GLint pack_row_len = static_cast<GLint>(GSTexture::CalcUploadRowLengthFromPitch(m_format, m_current_pitch));
	if (GLState::pack_row_length != pack_row_len)
	{
		GLState::pack_row_length = pack_row_len;
		glPixelStorei(GL_PACK_ROW_LENGTH, pack_row_len);
	}

	if (!m_cpu_buffer)
	{
		// Read to PBO.
		glBindBuffer(GL_PIXEL_PACK_BUFFER, m_buffer_id);
	}

	glReadPixels(src.left, src.top, src.width(), src.height(), glTex->GetIntFormat(), glTex->GetIntType(), m_cpu_buffer + copy_offset);

	glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);

	if (m_cpu_buffer)
	{
		// If using CPU buffers, we never need to flush.
		m_needs_flush = false;
	}
	else
	{
		glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);

		// Create a sync object so we know when the GPU is done copying.
		if (m_sync)
			glDeleteSync(m_sync);

		m_sync = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
		m_needs_flush = true;
	}

	if (GLState::pack_row_length != 0)
	{
		GLState::pack_row_length = 0;
		glPixelStorei(GL_PACK_ROW_LENGTH, 0);
	}
}

bool GSDownloadTextureOGL::Map(const GSVector4i& read_rc)
{
	// Either always mapped, or CPU buffer.
	return true;
}

void GSDownloadTextureOGL::Unmap()
{
	// Either always mapped, or CPU buffer.
}

void GSDownloadTextureOGL::Flush()
{
	// If we're using CPU buffers, we did the readback synchronously...
	if (!m_needs_flush || !m_sync)
		return;

	if (GSDeviceOGL* dev = GSDeviceOGL::GetInstance(); dev && dev->ShouldDispatchGL())
	{
		dev->RunOnGLThread([&] { Flush(); });
		return;
	}

	m_needs_flush = false;

	glClientWaitSync(m_sync, GL_SYNC_FLUSH_COMMANDS_BIT, GL_TIMEOUT_IGNORED);
	glDeleteSync(m_sync);
	m_sync = {};
}

bool GSDownloadTextureOGL::IsReady()
{
	if (!m_needs_flush || !m_sync)
		return true;

	if (GSDeviceOGL* dev = GSDeviceOGL::GetInstance(); dev && dev->ShouldDispatchGL())
	{
		bool ret = false;
		dev->RunOnGLThread([&] { ret = IsReady(); });
		return ret;
	}

	const GLenum res = glClientWaitSync(m_sync, GL_SYNC_FLUSH_COMMANDS_BIT, 0);
	if (res == GL_ALREADY_SIGNALED || res == GL_CONDITION_SATISFIED)
	{
		glDeleteSync(m_sync);
		m_sync = {};
		m_needs_flush = false;
		return true;
	}
	return false;
}

#ifdef PCSX2_DEVBUILD

void GSDownloadTextureOGL::SetDebugName(std::string_view name)
{
	if (name.empty())
		return;

	if (glObjectLabel)
		glObjectLabel(GL_BUFFER, m_buffer_id, name.length(), name.data());
}

#endif