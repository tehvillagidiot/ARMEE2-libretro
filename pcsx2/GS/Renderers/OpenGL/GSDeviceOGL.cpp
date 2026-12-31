// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "GS/Renderers/OpenGL/GLContext.h"
#include "GS/Renderers/OpenGL/GSDeviceOGL.h"
#include "GS/Renderers/OpenGL/GLLibretro.h"
#include "GS/Renderers/OpenGL/GLState.h"
#include "GS/GSState.h"
#include "GS/GSGL.h"
#include "GS/GSPerfMon.h"
#include "GS/GSUtil.h"
#include "Host.h"

#include "common/Console.h"
#include "common/Error.h"
#include "common/ScopedGuard.h"
#include "common/StringUtil.h"

#include "imgui.h"
#include "IconsFontAwesome.h"

#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <pthread.h>
#include <sched.h>
#include <sstream>
#include <time.h>
#ifdef __linux__
#include <sys/mman.h>
#endif
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

static thread_local bool t_on_gl_worker = false;

extern std::atomic<u64> g_stall_glsync_ns;
extern std::atomic<u64> g_stall_glsync_cnt;
extern std::atomic<u64> g_stall_glsync_tags[4]; // 0=other, 1=RenderHW, 2=TexUpdate/Map, 3=Create/Destroy
extern std::atomic<bool> g_armee2_pin_n2;
extern int Armee2GetCpuForRole(int role);
extern void Armee2PinThreadForRole(int role);
std::atomic<int> g_armee2_gl_thread{1};
std::atomic<bool> g_armee2_fp16{true};
std::atomic<bool> g_armee2_gl_batch_flush{true};
extern std::atomic<u64> g_stall_glarena_ns;
extern std::atomic<u64> g_glw_busy_ns;
extern std::atomic<u64> g_glw_cmds;
extern std::atomic<u64> g_glw_spins;
extern std::atomic<u64> g_glw_sleeps;

static inline u64 Armee2MonoNs_GL()
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return static_cast<u64>(ts.tv_sec) * 1000000000ull + static_cast<u64>(ts.tv_nsec);
}

static inline u64 Armee2GLThreadNs()
{
	struct timespec ts;
	clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
	return static_cast<u64>(ts.tv_sec) * 1000000000ull + static_cast<u64>(ts.tv_nsec);
}

static bool Armee2GLProfileEnabled()
{
	static const bool enabled = (std::getenv("ARMEE2_PROFILE") != nullptr);
	return enabled;
}

static u64 s_prof_rhw_ns = 0, s_prof_rhw_cnt = 0;
static u64 s_prof_pres_ns = 0, s_prof_pres_cnt = 0;
static u64 s_prof_gl_last_ns = 0;
static void Armee2GLProfFlush()
{
	const u64 now = Armee2GLThreadNs();
	if (s_prof_gl_last_ns == 0)
	{
		s_prof_gl_last_ns = now;
		return;
	}
	if ((now - s_prof_gl_last_ns) >= 1000000000ull)
	{
		std::fprintf(stderr, "[PROF GS-GL] rhw=%.2fms (%" PRIu64 " calls) pres=%.2fms (%" PRIu64 " calls)\n",
			s_prof_rhw_ns * 1e-6, s_prof_rhw_cnt, s_prof_pres_ns * 1e-6, s_prof_pres_cnt);
		s_prof_rhw_ns = s_prof_rhw_cnt = s_prof_pres_ns = s_prof_pres_cnt = 0;
		s_prof_gl_last_ns = now;
	}
}

static constexpr u32 g_vs_pc_index        = 4;
static constexpr u32 kProgCacheSize       = 128;
struct alignas(32) ProgDirectEntry
{
	u64 key_lo;
	u64 key_hi;
	GLProgram* prog;
	u32 vs;
	u32 pad;
};
struct ProgDirectCache
{
	ProgDirectEntry entries[kProgCacheSize];
};
static ProgDirectCache s_prog_mru = {};

static __fi u32 Armee2HashProg(u64 ps_lo, u64 ps_hi, u8 vs_k)
{
#if defined(__ARM_FEATURE_CRC32)
	const u32 h = __crc32cd(__crc32cd(static_cast<u32>(vs_k), ps_lo), ps_hi);
	return h & (kProgCacheSize - 1u);
#else
	const u64 h = (ps_lo ^ (ps_hi * 0x9E3779B97F4A7C15ULL)) ^ (static_cast<u64>(vs_k) * 0x85EBCA6Bu);
	return static_cast<u32>((h ^ (h >> 32)) & (kProgCacheSize - 1u));
#endif
}

template <typename T, u32 Sets, u32 Ways = 2>
struct UBOOffsetCache
{
	static_assert((Sets & (Sets - 1u)) == 0 && Ways == 2);
	u32 valid_gen[Sets][Ways] = {};
	u32 tags[Sets][Ways] = {};
	u32 offsets[Sets][Ways] = {};
	u8 lru[Sets] = {};
	T data[Sets][Ways];
};
static UBOOffsetCache<GSHWDrawConfig::VSConstantBuffer, 32> s_vs_ubo_ring = {}; // 64 slots, 2-way
static UBOOffsetCache<GSHWDrawConfig::PSConstantBuffer, 16> s_ps_ubo_ring = {}; // 32 slots, 2-way

static __fi u32 Armee2HashUBO(const GSHWDrawConfig::VSConstantBuffer& cb)
{
	const u64* p = reinterpret_cast<const u64*>(&cb);
#if defined(__ARM_FEATURE_CRC32)
	u32 h0 = __crc32cd(0, p[0]);
	u32 h1 = __crc32d(0x9E3779B9u, p[1]);
	h0 = __crc32cd(h0, p[2]);
	h1 = __crc32d(h1, p[3]);
	h0 = __crc32cd(h0, p[4]);
	h1 = __crc32d(h1, p[5]);
	return h0 ^ (h1 << 13) ^ (h1 >> 19);
#else
	return static_cast<u32>((p[0] ^ p[2] ^ p[4]) ^ ((p[1] ^ p[3] ^ p[5]) * 0x9E3779B97F4A7C15ULL));
#endif
}

static __fi u32 Armee2HashUBO(const GSHWDrawConfig::PSConstantBuffer& cb)
{
	static_assert(sizeof(GSHWDrawConfig::PSConstantBuffer) == 272);
	const u64* p = reinterpret_cast<const u64*>(&cb);
#if defined(__ARM_FEATURE_CRC32)
	u32 h0 = 0, h1 = 0x9E3779B9u, h2 = 0xBF58476Du, h3 = 0x94D049BBu;
	for (size_t i = 0; i < 32; i += 4)
	{
		h0 = __crc32cd(h0, p[i]);
		h1 = __crc32d(h1, p[i + 1]);
		h2 = __crc32cd(h2, p[i + 2]);
		h3 = __crc32d(h3, p[i + 3]);
	}
	h0 = __crc32cd(h0, p[32]);
	h1 = __crc32d(h1, p[33]);
	const u32 a = h0 ^ (h2 << 13) ^ (h2 >> 19);
	const u32 b = h1 ^ (h3 << 7) ^ (h3 >> 25);
	return a ^ (b << 11) ^ (b >> 21);
#else
	u64 h = 0;
	for (size_t i = 0; i < 34; i++)
		h = (h * 0x9E3779B97F4A7C15ULL) ^ p[i];
	return static_cast<u32>(h ^ (h >> 32));
#endif
}
static constexpr u32 g_vs_ib_index        = 3;
static constexpr u32 g_vs_vb_index        = 2;
static constexpr u32 g_vs_cb_index        = 1;
static constexpr u32 g_ps_cb_index        = 0;

static constexpr u32 VERTEX_BUFFER_SIZE = 32 * 1024 * 1024;
static constexpr u32 INDEX_BUFFER_SIZE = 16 * 1024 * 1024;
static constexpr u32 UNIFORM_BUFFER_SIZE = 16 * 1024 * 1024; // Power-of-2 (1 MB blocks) -> zero UDIV on A73!
static constexpr u32 TEXTURE_UPLOAD_BUFFER_SIZE = 32 * 1024 * 1024;

struct UBOBindingCache
{
	GLuint buffer = 0;
	GLintptr offset = -1;
	GLsizeiptr size = 0;
};
static UBOBindingCache s_ubo_cache[8];

namespace ReplaceGL
{
	static void GLAPIENTRY ScissorIndexed(GLuint index, GLint left, GLint bottom, GLsizei width, GLsizei height)
	{
		glScissor(left, bottom, width, height);
	}

	static void GLAPIENTRY ViewportIndexedf(GLuint index, GLfloat x, GLfloat y, GLfloat w, GLfloat h)
	{
		glViewport(GLint(x), GLint(y), GLsizei(w), GLsizei(h));
	}

	static void GLAPIENTRY MemoryBarrierAsTextureBarrier()
	{
		glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
	}

	static void GLAPIENTRY TextureBarrier()
	{

	}

} // namespace ReplaceGL

namespace Emulate_DSA_EXT
{
	// Texture entry point
	static void GLAPIENTRY BindTextureUnit(GLuint unit, GLuint texture)
	{
		glBindMultiTextureEXT(GL_TEXTURE0 + unit, GL_TEXTURE_2D, texture);
	}

	static void GLAPIENTRY CreateTexture(GLenum target, GLsizei n, GLuint* textures)
	{
		glGenTextures(n, textures);
	}

	static void GLAPIENTRY TextureStorage(
		GLuint texture, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height)
	{
		glTextureStorage2DEXT(texture, GL_TEXTURE_2D, levels, internalformat, width, height);
	}

	static void GLAPIENTRY TextureSubImage(GLuint texture, GLint level, GLint xoffset, GLint yoffset, GLsizei width,
		GLsizei height, GLenum format, GLenum type, const void* pixels)
	{
		glTextureSubImage2DEXT(texture, GL_TEXTURE_2D, level, xoffset, yoffset, width, height, format, type, pixels);
	}

	static void GLAPIENTRY CopyTextureSubImage(GLuint texture, GLint level, GLint xoffset, GLint yoffset, GLint x, GLint y, GLsizei width, GLsizei height)
	{
		glCopyTextureSubImage2DEXT(texture, GL_TEXTURE_2D, level, xoffset, yoffset, x, y, width, height);
	}

	static void GLAPIENTRY CompressedTextureSubImage(GLuint texture, GLint level, GLint xoffset, GLint yoffset,
		GLsizei width, GLsizei height, GLenum format, GLsizei imageSize, const void* data)
	{
		glCompressedTextureSubImage2DEXT(texture, GL_TEXTURE_2D, level, xoffset, yoffset, width, height, format, imageSize, data);
	}

	static void GLAPIENTRY GetTexureImage(
		GLuint texture, GLint level, GLenum format, GLenum type, GLsizei bufSize, void* pixels)
	{
		glGetTextureImageEXT(texture, GL_TEXTURE_2D, level, format, type, pixels);
	}

	static void GLAPIENTRY TextureParameteri(GLuint texture, GLenum pname, GLint param)
	{
		glTextureParameteriEXT(texture, GL_TEXTURE_2D, pname, param);
	}

	static void GLAPIENTRY GenerateTextureMipmap(GLuint texture)
	{
		glGenerateTextureMipmapEXT(texture, GL_TEXTURE_2D);
	}

	// Misc entry point
	static void GLAPIENTRY CreateSamplers(GLsizei n, GLuint* samplers)
	{
		glGenSamplers(n, samplers);
	}

	// Replace function pointer to emulate DSA EXT behavior
	static void Init()
	{
		glBindTextureUnit = BindTextureUnit;
		glCreateTextures = CreateTexture;
		glTextureStorage2D = TextureStorage;
		glTextureSubImage2D = TextureSubImage;
		glCopyTextureSubImage2D = CopyTextureSubImage;
		glCompressedTextureSubImage2D = CompressedTextureSubImage;
		glGetTextureImage = GetTexureImage;
		glTextureParameteri = TextureParameteri;
		glGenerateTextureMipmap = GenerateTextureMipmap;
		glCreateSamplers = CreateSamplers;
	}
} // namespace Emulate_DSA_EXT

namespace Emulate_DSA
{
	// Texture entry point — PSSetShaderResource already updates GLState::tex_unit[unit]
	// before calling glBindTextureUnit, so always bind here while caching active_texture_unit.
	static void BindUnitInternal(GLuint unit, GLuint texture)
	{
		const GLuint cur = GLState::active_texture_unit;
		if (cur < std::size(GLState::tex_unit) && GLState::tex_unit[cur] == texture)
			return;
		for (GLuint u = 0; u < std::size(GLState::tex_unit); u++)
		{
			if (GLState::tex_unit[u] == texture)
			{
				GLState::active_texture_unit = u;
				glActiveTexture(GL_TEXTURE0 + u);
				return;
			}
		}
		if (cur != unit)
		{
			GLState::active_texture_unit = unit;
			glActiveTexture(GL_TEXTURE0 + unit);
		}
		if (unit < std::size(GLState::tex_unit))
			GLState::tex_unit[unit] = texture;
		glBindTexture(GL_TEXTURE_2D, texture);
	}

	static void GLAPIENTRY BindTextureUnit(GLuint unit, GLuint texture)
	{
		if (GLState::active_texture_unit != unit)
		{
			GLState::active_texture_unit = unit;
			glActiveTexture(GL_TEXTURE0 + unit);
		}
		if (unit < std::size(GLState::tex_unit))
			GLState::tex_unit[unit] = texture;
		glBindTexture(GL_TEXTURE_2D, texture);
	}

	static void GLAPIENTRY CreateTexture(GLenum target, GLsizei n, GLuint* textures)
	{
		glGenTextures(n, textures);
	}

	static void GLAPIENTRY TextureStorage(
		GLuint texture, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height)
	{
		BindUnitInternal(7, texture);
		glTexStorage2D(GL_TEXTURE_2D, levels, internalformat, width, height);
	}

	static void GLAPIENTRY TextureSubImage(GLuint texture, GLint level, GLint xoffset, GLint yoffset, GLsizei width,
		GLsizei height, GLenum format, GLenum type, const void* pixels)
	{
		BindUnitInternal(7, texture);
		glTexSubImage2D(GL_TEXTURE_2D, level, xoffset, yoffset, width, height, format, type, pixels);
	}

	static void GLAPIENTRY CopyTextureSubImage(GLuint texture, GLint level, GLint xoffset, GLint yoffset, GLint x, GLint y, GLsizei width, GLsizei height)
	{
		BindUnitInternal(7, texture);
		glCopyTexSubImage2D(GL_TEXTURE_2D, level, xoffset, yoffset, x, y, width, height);
	}

	static void GLAPIENTRY CompressedTextureSubImage(GLuint texture, GLint level, GLint xoffset, GLint yoffset,
		GLsizei width, GLsizei height, GLenum format, GLsizei imageSize, const void* data)
	{
		BindUnitInternal(7, texture);
		glCompressedTexSubImage2D(GL_TEXTURE_2D, level, xoffset, yoffset, width, height, format, imageSize, data);
	}

	static void GLAPIENTRY GetTexureImage(
		GLuint texture, GLint level, GLenum format, GLenum type, GLsizei bufSize, void* pixels)
	{
		BindUnitInternal(7, texture);
		glGetTexImage(GL_TEXTURE_2D, level, format, type, pixels);
	}

	static void GLAPIENTRY TextureParameteri(GLuint texture, GLenum pname, GLint param)
	{
		BindUnitInternal(7, texture);
		glTexParameteri(GL_TEXTURE_2D, pname, param);
	}

	static void GLAPIENTRY GenerateTextureMipmap(GLuint texture)
	{
		BindUnitInternal(7, texture);
		glGenerateMipmap(GL_TEXTURE_2D);
	}

	// Misc entry point
	static void GLAPIENTRY CreateSamplers(GLsizei n, GLuint* samplers)
	{
		glGenSamplers(n, samplers);
	}

	// Replace function pointer to emulate DSA behavior
	static void Init()
	{
		glBindTextureUnit = BindTextureUnit;
		glCreateTextures = CreateTexture;
		glTextureStorage2D = TextureStorage;
		glTextureSubImage2D = TextureSubImage;
		glCopyTextureSubImage2D = CopyTextureSubImage;
		glCompressedTextureSubImage2D = CompressedTextureSubImage;
		glGetTextureImage = GetTexureImage;
		glTextureParameteri = TextureParameteri;
		glGenerateTextureMipmap = GenerateTextureMipmap;
		glCreateSamplers = CreateSamplers;
	}
} // namespace Emulate_DSA

GSDeviceOGL::GSDeviceOGL() = default;

GSDeviceOGL::~GSDeviceOGL()
{
	pxAssert(!m_gl_context);
}

std::vector<GSAdapterInfo> GSDeviceOGL::GetAdapterInfo()
{
	std::vector<GSAdapterInfo> ret;

	// If OGL is currently active, query the live device directly.
	if (g_gs_device && g_gs_device->GetRenderAPI() == RenderAPI::OpenGL)
	{
		GSAdapterInfo ai;
		const std::string& live_name = static_cast<GSDeviceOGL*>(g_gs_device.get())->m_name;
		ai.name = live_name.empty() ? "OpenGL" : live_name;
		ai.max_texture_size = g_gs_device->GetMaxTextureSize();
		ai.max_upscale_multiplier = GSGetMaxUpscaleMultiplier(ai.max_texture_size);
		ret.emplace_back(std::move(ai));
		return ret;
	}

	static std::optional<GSAdapterInfo> s_cached_adapter;
	if (s_cached_adapter.has_value())
	{
		ret.emplace_back(*s_cached_adapter);
		return ret;
	}

	static bool s_logged_probe_failure = false;

	WindowInfo wi = {};
	wi.type = WindowInfo::Type::Surfaceless;

	Error error;
	std::unique_ptr<GLContext> context = GLContext::Create(wi, &error);
	if (!context)
	{
		if (!s_logged_probe_failure)
		{
			Console.WarningFmt("GL: Failed to query GL_MAX_TEXTURE_SIZE for adapter info: {}", error.GetDescription());
			s_logged_probe_failure = true;
		}
		return ret;
	}

	if (!context->MakeCurrent())
	{
		if (!s_logged_probe_failure)
		{
			Console.Warning("GL: Failed to make temporary context current while querying GL_MAX_TEXTURE_SIZE for adapter info.");
			s_logged_probe_failure = true;
		}
		return ret;
	}

	const ScopedGuard done_current([&context]() { context->DoneCurrent(); });

	GLint max_texture_size = 1024;
	glGetIntegerv(GL_MAX_TEXTURE_SIZE, &max_texture_size);

	GSAdapterInfo ai;
	const GLubyte* renderer_name = glGetString(GL_RENDERER);
	ai.name = renderer_name ? reinterpret_cast<const char*>(renderer_name) : "OpenGL";
	ai.max_texture_size = std::max(static_cast<u32>((max_texture_size > 0) ? max_texture_size : 1024), 1024u);
	ai.max_upscale_multiplier = GSGetMaxUpscaleMultiplier(ai.max_texture_size);
	s_cached_adapter = ai;
	ret.emplace_back(std::move(ai));
	return ret;
}

GSTexture* GSDeviceOGL::CreateSurface(GSTexture::Usage usage, int width, int height, int levels, GSTexture::Format format)
{
	if (ShouldDispatchGL())
	{
		pxAssert(GLAD_GL_ARB_shader_image_load_store || !GSTexture::IsShaderWrite(usage));
		auto* tex = new GSTextureOGL(usage, width, height, levels, format, /*defer_gl=*/true);
		std::shared_ptr<std::atomic<GLuint>> id_box = tex->GetIDBox();
		const GSTexture::Format fmt = tex->GetFormat();
		const GLenum gl_fmt = tex->GetGLFormat();
		const int mips = tex->GetMipmapLevels();
		const int w = tex->GetWidth();
		const int h = tex->GetHeight();
		EnqueueAsyncFn([id_box = std::move(id_box), fmt, gl_fmt, mips, w, h] {
			GLuint id = 0;
			glCreateTextures(GL_TEXTURE_2D, 1, &id);
			if (fmt == GSTexture::Format::UNorm8)
				glTextureParameteri(id, GL_TEXTURE_SWIZZLE_A, GL_RED);
			glTextureStorage2D(id, mips, gl_fmt, w, h);
			id_box->store(id, std::memory_order_release);
		}, tex);
		return tex;
	}
	GL_PUSH("Create surface");
	pxAssert(GLAD_GL_ARB_shader_image_load_store || !GSTexture::IsShaderWrite(usage));
	return new GSTextureOGL(usage, width, height, levels, format);
}

RenderAPI GSDeviceOGL::GetRenderAPI() const
{
	return RenderAPI::OpenGL;
}

bool GSDeviceOGL::HasSurface() const
{
	return m_window_info.type != WindowInfo::Type::Surfaceless;
}

void GSDeviceOGL::SetVSyncMode(GSVSyncMode mode, bool allow_present_throttle)
{
	if (ShouldDispatchGL())
	{
		RunOnGLThread([&] { SetVSyncMode(mode, allow_present_throttle); });
		return;
	}
	m_allow_present_throttle = allow_present_throttle;

	if (m_vsync_mode == mode)
		return;

	m_vsync_mode = mode;
	SetSwapInterval();
}

bool GSDeviceOGL::Create(GSVSyncMode vsync_mode, bool allow_present_throttle)
{
	if (!GSDevice::Create(vsync_mode, allow_present_throttle))
		return false;

	// GL is a pain and needs the window super early to create the context.
	if (!AcquireWindow(true))
		return false;

	Error error;
	m_gl_context = GLContext::Create(m_window_info, &error);
	if (!m_gl_context)
	{
		Console.ErrorFmt("GL: Failed to create any context: {}", error.GetDescription());
		return false;
	}

	if (!m_gl_context->MakeCurrent())
	{
		Console.Error("GL: Failed to make context current");
		return false;
	}

	m_is_gles = m_gl_context->IsGLES();



	if (!CheckFeatures())
		return false;


	// Store adapter name currently in use
	m_name = reinterpret_cast<const char*>(glGetString(GL_RENDERER));

	SetSwapInterval();

	// Render a frame as soon as possible to clear out whatever was previously being displayed.
	if (m_window_info.type != WindowInfo::Type::Surfaceless)
		RenderBlankFrame();

	if (!GSConfig.DisableShaderCache)
	{
		if (!m_shader_cache.Open(m_is_gles))
			Console.Warning("GL: Shader cache failed to open.");
	}
	else
	{
		Console.WriteLn("GL: Not using shader cache.");
	}

	// because of fbo bindings below...
	GLState::Clear();
	for (auto& c : s_ubo_cache)
		c = UBOBindingCache{};

	// ****************************************************************
	// Debug helper
	// ****************************************************************
	if (GSConfig.UseDebugDevice)
	{
		glDebugMessageCallback(DebugMessageCallback, nullptr);

		glDebugMessageControl(GL_DONT_CARE, GL_DONT_CARE, GL_DONT_CARE, 0, nullptr, true);
		// Useless info message on Nvidia driver
		static constexpr const GLuint ids[] = { 0x20004 };
		glDebugMessageControl(GL_DEBUG_SOURCE_API_ARB, GL_DEBUG_TYPE_OTHER_ARB, GL_DONT_CARE, std::size(ids), ids, false);

		// Uncomment synchronous if you want callstacks which match where the error occurred.
		glEnable(GL_DEBUG_OUTPUT);
		//glEnable(GL_DEBUG_OUTPUT_SYNCHRONOUS_ARB);
	}

	// WARNING it must be done after the control setup (at least on MESA)
	GL_PUSH("GSDeviceOGL::Create");

	// ****************************************************************
	// Various object
	// ****************************************************************
	{
		GL_PUSH("GSDeviceOGL::Various");

		glGenFramebuffers(1, &m_fbo);
		glGenFramebuffers(1, &m_fbo_read);
		glGenFramebuffers(1, &m_fbo_write);
		m_fbo_pool = {};
		m_fbo_pool_tick = 0;
		m_current_rt_fbo = m_fbo;

		OMSetFBO(m_fbo);

		// Always read from the first buffer
		glBindFramebuffer(GL_READ_FRAMEBUFFER, m_fbo_read);
		glReadBuffer(GL_COLOR_ATTACHMENT0);
		glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
	}

	// ****************************************************************
	// Vertex buffer state
	// ****************************************************************
	{
		GL_PUSH("GSDeviceOGL::Vertex Buffer");

		glGenVertexArrays(1, &m_vao);
		IASetVAO(m_vao);

		m_vertex_stream_buffer = GLStreamBuffer::Create(GL_ARRAY_BUFFER, VERTEX_BUFFER_SIZE);
		m_index_stream_buffer = GLStreamBuffer::Create(GL_ELEMENT_ARRAY_BUFFER, INDEX_BUFFER_SIZE);
		m_expand_index_stream_buffer = GLStreamBuffer::Create(GL_ARRAY_BUFFER, INDEX_BUFFER_SIZE);
		m_uniform_stream_buffer = GLStreamBuffer::Create(GL_UNIFORM_BUFFER, UNIFORM_BUFFER_SIZE);
		glGetIntegerv(GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT, &m_uniform_buffer_alignment);
		if (m_uniform_buffer_alignment > 0 && (m_uniform_buffer_alignment & (m_uniform_buffer_alignment - 1)) == 0)
			m_ubo_align_mask = static_cast<u32>(m_uniform_buffer_alignment - 1);
		else
			m_ubo_align_mask = UINT32_MAX;
		{
			const char* e = std::getenv("ARMEE2_FLUSH_BATCH");
			const int v = e ? std::atoi(e) : 512;
			m_flush_batch_draws = v > 0 ? static_cast<u32>(v) : 1u;
		}
		if (!m_vertex_stream_buffer || !m_index_stream_buffer || !m_expand_index_stream_buffer ||
			!m_uniform_stream_buffer)
		{
			Host::ReportErrorAsync("GS", "Failed to create vertex/index/uniform streaming buffers");
			return false;
		}

		m_vertex_stream_buffer->Bind();
		m_index_stream_buffer->Bind();

		// Force UBOs to be uploaded on first use.
		std::memset(static_cast<void*>(&m_vs_cb_cache), 0xFF, sizeof(m_vs_cb_cache));
		std::memset(static_cast<void*>(&m_ps_cb_cache), 0xFF, sizeof(m_ps_cb_cache));
		m_vs_cb_override_dirty = true;
		m_ps_cb_override_dirty = true;
		m_last_enq_cb_valid = false;

		static_assert(sizeof(GSVertexPT1) == sizeof(GSVertex), "wrong GSVertex size");
		for (u32 i = 0; i < 8; i++)
			glEnableVertexAttribArray(i);

		glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(GSVertexPT1), (const GLvoid*)(0));
		glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, sizeof(GSVertexPT1), (const GLvoid*)(16));
		glVertexAttribIPointer(2, 4, GL_UNSIGNED_BYTE, sizeof(GSVertex), (const GLvoid*)(8));
		glVertexAttribPointer(3, 1, GL_FLOAT, GL_FALSE, sizeof(GSVertex), (const GLvoid*)(12));
		glVertexAttribIPointer(4, 2, GL_UNSIGNED_SHORT, sizeof(GSVertex), (const GLvoid*)(16));
		glVertexAttribIPointer(5, 1, GL_UNSIGNED_INT, sizeof(GSVertex), (const GLvoid*)(20));
		glVertexAttribIPointer(6, 2, GL_UNSIGNED_SHORT, sizeof(GSVertex), (const GLvoid*)(24));
		glVertexAttribPointer(7, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(GSVertex), (const GLvoid*)(28));

		if (m_features.vs_expand)
		{
			glGenVertexArrays(1, &m_expand_vao);
			glBindVertexArray(m_expand_vao);
			IASetVAO(m_expand_vao);

			// Still need the vertex buffer bound, because uploads happen to GL_ARRAY_BUFFER.
			m_vertex_stream_buffer->Bind();

			std::unique_ptr<u8[]> expand_data = std::make_unique<u8[]>(EXPAND_BUFFER_SIZE);
			GenerateExpansionIndexBuffer(expand_data.get());
			glGenBuffers(1, &m_expand_ibo);
			glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, m_expand_ibo);
			glBufferData(GL_ELEMENT_ARRAY_BUFFER, EXPAND_BUFFER_SIZE, expand_data.get(), GL_STATIC_DRAW);
			glBindBufferRange(GL_SHADER_STORAGE_BUFFER, g_vs_vb_index, m_vertex_stream_buffer->GetGLBufferId(), 0, VERTEX_BUFFER_SIZE);
		}

		if (m_features.aa1)
		{
			glGenVertexArrays(1, &m_dummy_vao);
			glBindBufferRange(GL_SHADER_STORAGE_BUFFER, g_vs_ib_index, m_expand_index_stream_buffer->GetGLBufferId(), 0, INDEX_BUFFER_SIZE);
		}

		VSSetPushConstants(0, 0, true); // Avoid undefined data.
		CreateDirectRings();
	}

	// ****************************************************************
	// Pre Generate the different sampler object
	// ****************************************************************
	{
		GL_PUSH("GSDeviceOGL::Sampler");

		for (u32 key = 0; key < std::size(m_ps_ss); key++)
		{
			m_ps_ss[key] = CreateSampler(PSSamplerSelector(key));
		}
	}

	// these all share the same vertex shader
	const std::optional<std::string> convert_glsl = ReadShaderSource("shaders/opengl/convert.glsl");
	if (!convert_glsl.has_value())
	{
		Host::ReportErrorAsync("GS", "Failed to read shaders/opengl/convert.glsl.");
		return false;
	}

	// ****************************************************************
	// convert
	// ****************************************************************
	{
		GL_PUSH("GSDeviceOGL::Convert");

		m_convert.vs = GetShaderSource("vs_main", GL_VERTEX_SHADER, *convert_glsl);

		m_convert.ps.resize(ShaderConvertSelector::NUM_TOTAL_SHADERS);
		for (u32 i = 0; i < ShaderConvertSelector::NUM_TOTAL_SHADERS; i++)
		{
			const ShaderConvertSelector shader = ShaderConvertSelector::Get(i);

			const char* name = shader.EntryPoint();

			std::string macro;
			macro += fmt::format("#define PRIMID_MAX {}\n", GSShader::PRIMID_MAX);
			macro += fmt::format("#define PRIMID_MIN {}\n", GSShader::PRIMID_MIN);
			macro += fmt::format("#define HAS_BILN {}\n", static_cast<int>(shader.Biln()));
			macro += fmt::format("#define HAS_STENCIL_OUTPUT {}\n", static_cast<int>(shader.StencilOutput()));
			macro += fmt::format("#define HAS_INTEGER_OUTPUT {}\n", static_cast<int>(shader.IntegerOutputBpp() != 0));
			macro += fmt::format("#define HAS_DEPTH_OUTPUT {}\n", static_cast<int>(shader.DepthOutput()));
			macro += fmt::format("#define HAS_FLOAT32_INPUT {}\n", static_cast<int>(shader.Float32Input()));
			macro += fmt::format("#define HAS_FLOAT32_OUTPUT {}\n", static_cast<int>(shader.Float32Output()));

			const std::string ps(GetShaderSource(name, GL_FRAGMENT_SHADER, *convert_glsl, macro));

			GLProgram& prog = m_convert.ps[i];

			if (!m_shader_cache.GetProgram(&prog, m_convert.vs, ps))
				return false;

			prog.SetFormattedName("Convert pipeline (%s, mask=%x, depth=%d, biln=%d)",
				shader.Name(), shader.Mask(), static_cast<int>(shader.DepthOutput()),
				static_cast<int>(shader.Biln()));

			if (shader.Shader() == ShaderConvert::RGBA_TO_8I || shader.Shader() == ShaderConvert::RGB5A1_TO_8I)
			{
				prog.RegisterUniform("SBW");
				prog.RegisterUniform("DBW");
				prog.RegisterUniform("PSM");
				prog.RegisterUniform("ScaleFactor");
			}
			else if (shader.Shader() == ShaderConvert::YUV)
			{
				prog.RegisterUniform("EMOD");
			}
			else if (shader.Shader() == ShaderConvert::CLUT_4 || shader.Shader() == ShaderConvert::CLUT_8)
			{
				prog.RegisterUniform("offset");
				prog.RegisterUniform("scale");
			}
			else if (shader.Shader() == ShaderConvert::DOWNSAMPLE_COPY)
			{
				prog.RegisterUniform("ClampMin");
				prog.RegisterUniform("DownsampleFactor");
				prog.RegisterUniform("Weight");
				prog.RegisterUniform("StepMultiplier");
			}
		}

		const PSSamplerSelector point;
		m_convert.pt = GetSamplerID(point);

		PSSamplerSelector bilinear;
		bilinear.biln = true;
		m_convert.ln = GetSamplerID(bilinear);

		m_convert.dss = new GSDepthStencilOGL();
		m_convert.dss_write = new GSDepthStencilOGL();
		m_convert.dss_write->EnableDepth();
		m_convert.dss_write->SetDepth(GL_ALWAYS, true);
	}

	// ****************************************************************
	// present
	// ****************************************************************
	{
		GL_PUSH("GSDeviceOGL::Present");

		// these all share the same vertex shader
		const std::optional<std::string> shader = ReadShaderSource("shaders/opengl/present.glsl");
		if (!shader.has_value())
		{
			Host::ReportErrorAsync("GS", "Failed to read shaders/opengl/present.glsl.");
			return false;
		}

		std::string present_vs(GetShaderSource("vs_main", GL_VERTEX_SHADER, *shader));

		for (size_t i = 0; i < std::size(m_present); i++)
		{
			const char* name = ShaderEntryPoint(static_cast<PresentShader>(i));
			const std::string ps(GetShaderSource(name, GL_FRAGMENT_SHADER, *shader));
			if (!m_shader_cache.GetProgram(&m_present[i], present_vs, ps))
				return false;
			m_present[i].SetFormattedName("Present pipe %s", name);

			// This is a bit disgusting, but it saves allocating a UBO when no shaders currently need it.
			m_present[i].RegisterUniform("u_source_rect");
			m_present[i].RegisterUniform("u_target_rect");
			m_present[i].RegisterUniform("u_source_size");
			m_present[i].RegisterUniform("u_target_size");
			m_present[i].RegisterUniform("u_target_resolution");
			m_present[i].RegisterUniform("u_rcp_target_resolution");
			m_present[i].RegisterUniform("u_source_resolution");
			m_present[i].RegisterUniform("u_rcp_source_resolution");
			m_present[i].RegisterUniform("u_time");
		}
	}

	// ****************************************************************
	// merge
	// ****************************************************************
	{
		GL_PUSH("GSDeviceOGL::Merge");

		const std::optional<std::string> shader = ReadShaderSource("shaders/opengl/merge.glsl");
		if (!shader.has_value())
		{
			Host::ReportErrorAsync("GS", "Failed to read shaders/opengl/merge.glsl.");
			return false;
		}

		for (size_t i = 0; i < std::size(m_merge_obj.ps); i++)
		{
			const std::string ps(GetShaderSource(fmt::format("ps_main{}", i), GL_FRAGMENT_SHADER, *shader));
			if (!m_shader_cache.GetProgram(&m_merge_obj.ps[i], m_convert.vs, ps))
				return false;
			m_merge_obj.ps[i].SetFormattedName("Merge pipe %zu", i);
			m_merge_obj.ps[i].RegisterUniform("BGColor");
		}
	}

	// ****************************************************************
	// interlace
	// ****************************************************************
	{
		GL_PUSH("GSDeviceOGL::Interlace");

		const std::optional<std::string> shader = ReadShaderSource("shaders/opengl/interlace.glsl");
		if (!shader.has_value())
		{
			Host::ReportErrorAsync("GS", "Failed to read shaders/opengl/interlace.glsl.");
			return false;
		}

		for (size_t i = 0; i < std::size(m_interlace.ps); i++)
		{
			const std::string ps(GetShaderSource(fmt::format("ps_main{}", i), GL_FRAGMENT_SHADER, *shader));
			if (!m_shader_cache.GetProgram(&m_interlace.ps[i], m_convert.vs, ps))
				return false;
			m_interlace.ps[i].SetFormattedName("Merge pipe %zu", i);
			m_interlace.ps[i].RegisterUniform("ZrH");
		}
	}

	// ****************************************************************
	// Post processing
	// ****************************************************************
	if (!CompileShadeBoostProgram() || !CompileFXAAProgram())
		return false;

	if (GLAD_GL_VERSION_4_2 || GLAD_GL_ARB_shading_language_packing)
		m_features.cas_sharpening = CreateCASPrograms();

	// ****************************************************************
	// rasterization configuration
	// ****************************************************************
	{
		GL_PUSH("GSDeviceOGL::Rasterization");

		// ES has no glPolygonMode at all -- filled is the only mode it has, which
		// is what this asks for anyway.
		if (!m_is_gles)
			glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
		glDisable(GL_CULL_FACE);
		glEnable(GL_SCISSOR_TEST);
		glDisable(GL_MULTISAMPLE);

		glDisable(GL_DITHER); // Honestly I don't know!

		// Initialise stencil ref/mask.
		glStencilFunc(GLState::stencil_func, 1, 1);
	}

	// ****************************************************************
	// DATE
	// ****************************************************************
	{
		GL_PUSH("GSDeviceOGL::Date");

		m_date.dss = new GSDepthStencilOGL();
		m_date.dss->EnableStencil();
		m_date.dss->SetStencil(GL_ALWAYS, GL_REPLACE);

		for (size_t i = 0; i < std::size(m_date.primid_ps); i++)
		{
			std::string macro;
			macro += fmt::format("#define PRIMID_MAX {}\n", GSShader::PRIMID_MAX);
			macro += fmt::format("#define PRIMID_MIN {}\n", GSShader::PRIMID_MIN);

			const std::string ps(GetShaderSource(
				fmt::format("ps_primid_image_init_{}", i),
				GL_FRAGMENT_SHADER, *convert_glsl, macro));
			m_shader_cache.GetProgram(&m_date.primid_ps[i], m_convert.vs, ps);
			m_date.primid_ps[i].SetFormattedName("PrimID Destination Alpha Init %d", i);
		}
	}

	// ****************************************************************
	// Use DX coordinate convention
	// ****************************************************************

	// VS gl_position.z => [-1,-1]
	// FS depth => [0, 1]
	// because of -1 we loose lot of precision for small GS value
	// This extension allow FS depth to range from -1 to 1. So
	// gl_position.z could range from [0, 1]
	// Change depth convention
	// ES has no ARB_clip_control. GL_EXT_clip_control (Adreno, some Mali) is the
	// same call with the same enums -- but under its own name, so it has to be
	// spelled out rather than folded into the condition above. Without either,
	// the shaders remap z themselves; see HAS_CLIP_CONTROL in tfx_vgs.glsl,
	// which is gated on exactly this pair so the two always agree.
	if (GLAD_GL_VERSION_4_5 || GLAD_GL_ARB_clip_control)
		glClipControl(GL_LOWER_LEFT, GL_ZERO_TO_ONE);
	else if (m_is_gles && GLAD_GL_EXT_clip_control)
		glClipControlEXT(GL_LOWER_LEFT_EXT, GL_ZERO_TO_ONE_EXT);

	// ****************************************************************
	// HW renderer shader
	// ****************************************************************
	if (!CreateTextureFX())
		return false;

	// ****************************************************************
	// Pbo Pool allocation
	// ****************************************************************
	if (!m_bugs.buggy_pbo)
	{
		m_texture_upload_buffer = GLStreamBuffer::Create(GL_PIXEL_UNPACK_BUFFER, TEXTURE_UPLOAD_BUFFER_SIZE);
		if (m_texture_upload_buffer)
		{
			// Don't keep it bound, we'll re-bind when we need it.
			// Otherwise non-PBO texture uploads break. Yay for global state.
			m_texture_upload_buffer->Unbind();
			GLState::unpack_buffer = 0;
		}
		else
		{
			Console.Error("GL: Failed to create texture upload buffer. Using slow path.");
		}
	}

	if (!CreateImGuiProgram())
		return false;

	m_gpu_pipeline_statistics_supported = (GLAD_GL_ARB_pipeline_statistics_query != 0);

	// Basic to ensure structures are correctly packed
	static_assert(sizeof(VSSelector) == 1, "Wrong VSSelector size");
	static_assert(sizeof(PSSelector) == 16, "Wrong PSSelector size");
	static_assert(sizeof(PSSamplerSelector) == 1, "Wrong PSSamplerSelector size");
	static_assert(sizeof(OMDepthStencilSelector) == 1, "Wrong OMDepthStencilSelector size");
	static_assert(sizeof(OMColorMaskSelector) == 1, "Wrong OMColorMaskSelector size");

	Armee2PinThreadForRole(3);

	const int glt_mode = g_armee2_gl_thread.load(std::memory_order_relaxed);
	if (glt_mode > 0)
		StartGLWorker(glt_mode);

	return true;
}

bool GSDeviceOGL::ShouldDispatchGL() const
{
	return m_gl_worker_enabled && !t_on_gl_worker;
}

void GSDeviceOGL::StartGLWorker(int mode)
{
	if (m_gl_worker_enabled)
		return;

	m_gl_cmd_ring = std::make_unique<GLCmdSlot[]>(kGLCmdRingSize);
	m_gl_arena = std::make_unique<u8[]>(kGLArenaSize);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
	{
		constexpr uintptr_t kHuge = 2u * 1024u * 1024u;
		const uintptr_t base = (reinterpret_cast<uintptr_t>(m_gl_arena.get()) + (kHuge - 1u)) & ~(kHuge - 1u);
		const uintptr_t end = (reinterpret_cast<uintptr_t>(m_gl_arena.get()) + kGLArenaSize) & ~(kHuge - 1u);
		if (end > base)
			madvise(reinterpret_cast<void*>(base), end - base, MADV_HUGEPAGE);
	}
#endif
	m_gl_cmd_head.store(0, std::memory_order_relaxed);
	m_gl_cmd_tail.store(0, std::memory_order_relaxed);
	m_gl_arena_head = 0;
	m_gl_arena_tail.store(0, std::memory_order_relaxed);
	m_gl_arena_tail_cached = 0;
	m_gl_cmd_tail_cached = 0;
	m_gl_worker_still_valid = true;

	m_gl_context->DoneCurrent();
	m_gl_worker_enabled = true;
	std::atomic<bool> ready{false};
	std::atomic<bool> ok{false};
	m_gl_worker = std::thread([this, mode, &ready, &ok] {
		t_on_gl_worker = true;
#if defined(__linux__)
		if (g_armee2_pin_n2.load(std::memory_order_relaxed))
		{
			const int glw_cpu = Armee2GetCpuForRole(1);
			if (glw_cpu >= 0)
			{
				cpu_set_t set;
				CPU_ZERO(&set);
				CPU_SET(glw_cpu, &set);
#if defined(__ANDROID__)
				sched_setaffinity(0, sizeof(set), &set);
#else
				pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#endif
			}
		}
		pthread_setname_np(pthread_self(), "GLWorker");
#endif
		ok.store(m_gl_context->MakeCurrent(), std::memory_order_release);
		ready.store(true, std::memory_order_release);
		if (ok.load(std::memory_order_acquire))
			GLWorkerLoop(mode);
	});
	while (!ready.load(std::memory_order_acquire))
		std::this_thread::yield();
	if (!ok.load(std::memory_order_acquire))
	{
		m_gl_worker.join();
		m_gl_worker_enabled = false;
		m_gl_cmd_ring.reset();
		m_gl_arena.reset();
		m_gl_context->MakeCurrent();
		Console.Warning("GL: Failed to move EGL context to GLWorker thread; staying single-threaded.");
	}
	else
	{
		std::fprintf(stderr, "[ARMEE2] GLWorker started (mode=%d)\n", mode);
	}
}

void GSDeviceOGL::StopGLWorker(bool still_valid)
{
	if (!m_gl_worker_enabled)
		return;

	m_gl_worker_still_valid = still_valid;
	const u64 head = m_gl_cmd_head.load(std::memory_order_relaxed);
	while (head - m_gl_cmd_tail.load(std::memory_order_acquire) >= kGLCmdRingSize)
		__builtin_arm_yield();

	GLCmdSlot& slot = m_gl_cmd_ring[head & (kGLCmdRingSize - 1)];
	slot.kind = GLCmdSlot::Kind::Shutdown;
	slot.fn = nullptr;
	slot.done.store(false, std::memory_order_relaxed);
	m_gl_cmd_head.store(head + 1, std::memory_order_release);
	std::atomic_thread_fence(std::memory_order_seq_cst);
	if (m_gl_worker_sleeping.load(std::memory_order_acquire))
	{
		std::lock_guard<std::mutex> lk(m_gl_worker_mtx);
		m_gl_worker_cv.notify_one();
	}
	m_gl_worker.join();
	m_gl_worker_enabled = false;
	m_gl_cmd_ring.reset();
	m_gl_arena.reset();
}

static bool s_armee2_canon_zonly = []() {
	const char* e = std::getenv("ARMEE2_CANON_ZONLY");
	return !e || std::atoi(e) != 0;
}();

static __fi bool Armee2CanonZOnlyEnabled()
{
	return s_armee2_canon_zonly;
}

static __fi void Armee2CanonicalizeNoColorPS(GSHWDrawConfig::PSSelector& ps)
{
	if (!ps.no_color || !ps.no_color1 || ps.date != 0)
		return;
	ps.fog = 0;
	ps.dither = 0;
	ps.dither_adjust = 0;
	ps.round_inv = 0;
	ps.blend_hw = 0;
	ps.blend_mix = 0;
	ps.pabe = 0;
	ps.a_masked = 0;
	ps.colclip = 0;
	ps.colclip_hw = 0;
	ps.rta_correction = 0;
	ps.fba = 0;
	ps.dst_fmt = 0;
	ps.write_rg = 0;
	ps.fbmask = 0;
	ps.blend_a = ps.blend_b = ps.blend_c = ps.blend_d = 0;
	if (!ps.shuffle)
	{
		ps.shuffle_same = 0;
		ps.real16src = 0;
		ps.process_ba = 0;
		ps.process_rg = 0;
		ps.shuffle_across = 0;
	}
	if (ps.atst == GSHWDrawConfig::PS_ATST::NONE)
	{
		ps.tex_is_fb = 0;
		ps.aem_fmt = 0;
		ps.pal_fmt = 0;
		ps.depth_fmt = 0;
		ps.aem = 0;
		ps.iip = 0;
		ps.afail = GSHWDrawConfig::PS_AFAIL::KEEP;
		ps.fst = 0;
		ps.tfx = 4; // NEEDS_TEX is (PS_TFX != 4)
		ps.tcc = 0;
		ps.wms = 0;
		ps.wmt = 0;
		ps.adjs = 0;
		ps.adjt = 0;
		ps.ltf = 0;
		ps.rta_source_correction = 0;
		ps.channel = 0;
		ps.tcoffsethack = 0;
		ps.urban_chaos_hle = 0;
		ps.tales_of_abyss_hle = 0;
		ps.automatic_lod = 0;
		ps.manual_lod = 0;
		ps.point_sampler = 0;
		ps.region_rect = 0;
		ps.sw_aniso = 0;
		if (ps.aa1 != GSHWDrawConfig::PS_AA1::TRIANGLE_SW_Z)
			ps.aa1 = GSHWDrawConfig::PS_AA1::NONE;
		ps.abe = 0;
		ps.fixed_one_a = 0;
	}
	else if (ps.tcc == 0 && !ps.shuffle && !ps.aem)
	{
		// Only C.a is consumed by atst when tcc==0; texture/palette/sampler are dead.
		ps.tex_is_fb = 0;
		ps.aem_fmt = 0;
		ps.pal_fmt = 0;
		ps.depth_fmt = 0;
		ps.fst = 0;
		ps.tfx = 4;
		ps.wms = 0;
		ps.wmt = 0;
		ps.adjs = 0;
		ps.adjt = 0;
		ps.ltf = 0;
		ps.rta_source_correction = 0;
		ps.channel = 0;
		ps.tcoffsethack = 0;
		ps.urban_chaos_hle = 0;
		ps.tales_of_abyss_hle = 0;
		ps.automatic_lod = 0;
		ps.manual_lod = 0;
		ps.point_sampler = 0;
		ps.region_rect = 0;
		ps.sw_aniso = 0;
	}
	else if (ps.tfx == 1 && ps.tcc == 1 && !ps.shuffle &&
		ps.aa1 != GSHWDrawConfig::PS_AA1::LINE && ps.aa1 != GSHWDrawConfig::PS_AA1::TRIANGLE)
	{
		// DECAL ignores vertex color completely.
		ps.iip = 0;
	}
}

void GSDeviceOGL::CreateDirectRings()
{
	const char* mode = std::getenv("ARMEE2_GL_STREAM_MODE");
	if (mode && (std::strcmp(mode, "orphan") == 0 || std::strcmp(mode, "subdata") == 0 || std::strcmp(mode, "coherent") == 0))
		return;
	if (!(GLAD_GL_VERSION_4_4 || GLAD_GL_ARB_buffer_storage || GLAD_GL_EXT_buffer_storage))
		return;

	auto init_ring = [](GSDirectRing& r, GLenum target, u32 size) -> bool {
		glGetError();
		GLuint id = 0;
		glGenBuffers(1, &id);
		glBindBuffer(target, id);
		const u32 flags = GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT;
		const u32 map_flags = GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_FLUSH_EXPLICIT_BIT;
		if (GLAD_GL_VERSION_4_4 || GLAD_GL_ARB_buffer_storage)
			glBufferStorage(target, size, nullptr, flags);
		else
			glBufferStorageEXT(target, size, nullptr, flags);
		if (glGetError() != GL_NO_ERROR)
		{
			glBindBuffer(target, 0);
			if (target == GL_ARRAY_BUFFER)
				GLState::array_buffer = 0;
			glDeleteBuffers(1, &id);
			return false;
		}
		u8* ptr = static_cast<u8*>(glMapBufferRange(target, 0, size, map_flags));
		if (!ptr)
		{
			glBindBuffer(target, 0);
			if (target == GL_ARRAY_BUFFER)
				GLState::array_buffer = 0;
			glDeleteBuffers(1, &id);
			return false;
		}
		r.target = target;
		r.id = id;
		r.ptr = ptr;
		r.size = size;
		r.block_size = size / GSDirectRing::kBlocks;
		r.head = 0;
		r.tail_cached = 0;
		r.tail.store(0, std::memory_order_relaxed);
		r.need_space.store(false, std::memory_order_relaxed);
		r.consumed = 0;
		r.fenced_blocks = 0;
		r.retired_blocks = 0;
		r.dirty_start = UINT32_MAX;
		r.dirty_end = 0;
		r.dirty_wrap = UINT64_MAX;
		std::memset(r.syncs, 0, sizeof(r.syncs));
		return true;
	};

	glGenVertexArrays(1, &m_gs_vao);
	glBindVertexArray(m_gs_vao);
	GLState::vao = m_gs_vao;

	const bool vb_ok = init_ring(m_gs_vb, GL_ARRAY_BUFFER, kGSVbSize);
	const bool ib_ok = vb_ok && init_ring(m_gs_ib, GL_ELEMENT_ARRAY_BUFFER, kGSIbSize);
	if (!vb_ok || !ib_ok)
	{
		DestroyDirectRings();
		IASetVAO(m_vao);
		m_vertex_stream_buffer->Bind();
		return;
	}
	GLState::array_buffer = m_gs_vb.id;

	for (u32 i = 0; i < 8; i++)
		glEnableVertexAttribArray(i);
	glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(GSVertexPT1), (const GLvoid*)(0));
	glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, sizeof(GSVertexPT1), (const GLvoid*)(16));
	glVertexAttribIPointer(2, 4, GL_UNSIGNED_BYTE, sizeof(GSVertex), (const GLvoid*)(8));
	glVertexAttribPointer(3, 1, GL_FLOAT, GL_FALSE, sizeof(GSVertex), (const GLvoid*)(12));
	glVertexAttribIPointer(4, 2, GL_UNSIGNED_SHORT, sizeof(GSVertex), (const GLvoid*)(16));
	glVertexAttribIPointer(5, 1, GL_UNSIGNED_INT, sizeof(GSVertex), (const GLvoid*)(20));
	glVertexAttribIPointer(6, 2, GL_UNSIGNED_SHORT, sizeof(GSVertex), (const GLvoid*)(24));
	glVertexAttribPointer(7, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(GSVertex), (const GLvoid*)(28));

	IASetVAO(m_vao);
	m_vertex_stream_buffer->Bind();
}

void GSDeviceOGL::DestroyDirectRings()
{
	auto destroy_ring = [](GSDirectRing& r) {
		for (u32 i = 0; i < GSDirectRing::kBlocks; i++)
		{
			if (r.syncs[i])
			{
				glDeleteSync(r.syncs[i]);
				r.syncs[i] = nullptr;
			}
		}
		if (r.id)
		{
			if (r.ptr && r.target != GL_ELEMENT_ARRAY_BUFFER)
			{
				glBindBuffer(r.target, r.id);
				glUnmapBuffer(r.target);
				glBindBuffer(r.target, 0);
				if (r.target == GL_ARRAY_BUFFER)
					GLState::array_buffer = 0;
			}
			glDeleteBuffers(1, &r.id);
			r.id = 0;
		}
		r.ptr = nullptr;
		r.size = 0;
	};
	if (m_gs_vao && m_gs_ib.id && m_gs_ib.ptr)
	{
		glBindVertexArray(m_gs_vao);
		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, m_gs_ib.id);
		glUnmapBuffer(GL_ELEMENT_ARRAY_BUFFER);
		glBindVertexArray(0);
		GLState::vao = 0;
	}
	destroy_ring(m_gs_vb);
	destroy_ring(m_gs_ib);
	if (m_gs_vao)
	{
		glDeleteVertexArrays(1, &m_gs_vao);
		m_gs_vao = 0;
	}
}

void GSDeviceOGL::FlushDirectRing(GSDirectRing& r, GLuint vao_for_ebo)
{
	if (!r.ptr || r.dirty_end <= r.dirty_start)
		return;
	if (r.target == GL_ELEMENT_ARRAY_BUFFER)
	{
		const GLuint prev_vao = GLState::vao;
		if (prev_vao != vao_for_ebo)
			glBindVertexArray(vao_for_ebo);
		glFlushMappedBufferRange(GL_ELEMENT_ARRAY_BUFFER, r.dirty_start, r.dirty_end - r.dirty_start);
		if (prev_vao != vao_for_ebo)
			glBindVertexArray(prev_vao);
	}
	else
	{
		if (GLState::array_buffer != r.id)
		{
			GLState::array_buffer = r.id;
			glBindBuffer(GL_ARRAY_BUFFER, r.id);
		}
		glFlushMappedBufferRange(GL_ARRAY_BUFFER, r.dirty_start, r.dirty_end - r.dirty_start);
	}
	r.dirty_start = UINT32_MAX;
	r.dirty_end = 0;
}

void GSDeviceOGL::ServiceDirectRing(GSDirectRing& r, GLuint vao_for_ebo, bool force_wait)
{
	if (!r.ptr)
		return;
	FlushDirectRing(r, vao_for_ebo);
	const u64 done_blocks = r.consumed >> __builtin_ctz(r.block_size);
	while (r.fenced_blocks < done_blocks)
	{
		const u32 idx = static_cast<u32>(r.fenced_blocks & (GSDirectRing::kBlocks - 1));
		pxAssert(!r.syncs[idx]);
		r.syncs[idx] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
		r.fenced_blocks++;
	}
	bool moved = false;
	while (r.retired_blocks < r.fenced_blocks)
	{
		const u32 idx = static_cast<u32>(r.retired_blocks & (GSDirectRing::kBlocks - 1));
		GLsync s = r.syncs[idx];
		const GLenum res = force_wait
			? glClientWaitSync(s, GL_SYNC_FLUSH_COMMANDS_BIT, GL_TIMEOUT_IGNORED)
			: glClientWaitSync(s, 0, 0);
		if (res == GL_ALREADY_SIGNALED || res == GL_CONDITION_SATISFIED)
		{
			glDeleteSync(s);
			r.syncs[idx] = nullptr;
			r.retired_blocks++;
			moved = true;
			if (force_wait)
				break;
		}
		else
		{
			break;
		}
	}
	if (moved)
		r.tail.store(r.retired_blocks * static_cast<u64>(r.block_size), std::memory_order_release);
}

void GSDeviceOGL::GLWorkerLoop(int /*mode*/)
{
	static const bool s_stall_prof = (std::getenv("ARMEE2_STALL_PROF") != nullptr);
	static const int s_max_spins = []() {
		if (const char* e = std::getenv("ARMEE2_GLW_SPINS"))
			return std::max(0, std::atoi(e));
		return 1500;
	}();
	u64 tail = 0;
	u64 arena_tail = 0;
	int spins = 0;
	u64 local_spins = 0;
	for (;;)
	{
		u64 head = m_gl_cmd_head.load(std::memory_order_relaxed);
		if (tail == head)
		{
			if (m_gs_vb.need_space.load(std::memory_order_acquire))
				ServiceDirectRing(m_gs_vb, 0, true);
			if (m_gs_ib.need_space.load(std::memory_order_acquire))
				ServiceDirectRing(m_gs_ib, m_gs_vao, true);
			if (++spins < s_max_spins)
			{
				local_spins++;
				__builtin_arm_yield();
				continue;
			}
			m_gl_worker_sleeping.store(true, std::memory_order_release);
			std::atomic_thread_fence(std::memory_order_seq_cst);
			if (m_gl_cmd_head.load(std::memory_order_acquire) != tail)
			{
				m_gl_worker_sleeping.store(false, std::memory_order_relaxed);
				spins = 0;
				continue;
			}
			if (s_stall_prof)
			{
				g_glw_spins.fetch_add(local_spins, std::memory_order_relaxed);
				g_glw_sleeps.fetch_add(1, std::memory_order_relaxed);
				local_spins = 0;
			}
			std::unique_lock<std::mutex> lk(m_gl_worker_mtx);
			m_gl_worker_cv.wait(lk, [&] {
				return m_gl_cmd_head.load(std::memory_order_acquire) != tail ||
					m_gs_vb.need_space.load(std::memory_order_acquire) ||
					m_gs_ib.need_space.load(std::memory_order_acquire);
			});
			m_gl_worker_sleeping.store(false, std::memory_order_relaxed);
			spins = 0;
			continue;
		}
		std::atomic_thread_fence(std::memory_order_acquire);
		spins = 0;
		const u64 bt0 = s_stall_prof ? Armee2GLThreadNs() : 0;
		u64 drained = 0;
		bool arena_dirty = false;
		bool tail_dirty = false;
		bool should_exit = false;
		// Drain up to 128 consecutive async commands per acquire fence and coalesce
		// m_gl_arena_tail / m_gl_cmd_tail release stores to cut A73 L2 cache-line bouncing.
		while (tail != head && drained < 128u)
		{
			GLCmdSlot& slot = m_gl_cmd_ring[tail & (kGLCmdRingSize - 1)];
			switch (slot.kind)
			{
			case GLCmdSlot::Kind::RenderHW:
			{
				const u64 end_off = slot.arena_end;
				m_cur_gl_slot = &slot;
				RenderHWImpl(slot.cfg);
				m_cur_gl_slot = nullptr;
				if (!slot.direct_vb_ib && end_off > arena_tail)
				{
					arena_tail = end_off;
					arena_dirty = true;
				}
				break;
			}
			case GLCmdSlot::Kind::TexUpdate:
			{
				const u64 end_off = slot.arena_end;
				const auto& a = slot.tex_upd;
				a.tex->UpdateAsyncImpl(a.r, a.ptr, a.pitch, a.layer);
				if (end_off > arena_tail)
				{
					arena_tail = end_off;
					arena_dirty = true;
				}
				break;
			}
			case GLCmdSlot::Kind::PendingClear:
			{
				const auto& a = slot.pending_clear;
				ExecutePendingClear(a.t, a.st, a.is_ds, a.clear_depth, a.clear_color, a.use_write_fbo);
				break;
			}
			case GLCmdSlot::Kind::CopyRect:
			{
				const auto& a = slot.copy_rect;
				CopyRect(a.sTex, a.dTex, a.r, a.destX, a.destY);
				break;
			}
			case GLCmdSlot::Kind::StretchRect:
			{
				const auto& a = slot.stretch_rect;
				DoStretchRect(a.sTex, a.sRect, a.dTex, a.dRect, a.shader, a.filter);
				break;
			}
			case GLCmdSlot::Kind::PresentRect:
			{
				const auto& a = slot.present_rect;
				PresentRect(a.sTex, a.sRect, a.dTex, a.dRect, a.shader, a.shaderTime, a.filter);
				break;
			}
			case GLCmdSlot::Kind::BeginPresent:
				BeginPresentLibretro(slot.begin_present_bb);
				break;
			case GLCmdSlot::Kind::EndPresentAsync:
			{
				const auto& a = slot.end_present;
				EndPresentLibretroAsync(a.bb_idx, a.end_id, a.snap_idx);
				break;
			}
			case GLCmdSlot::Kind::UpdateCLUT:
			{
				const auto& a = slot.update_clut;
				UpdateCLUTTexture(a.sTex, a.sScale, a.offsetX, a.offsetY, a.dTex, a.dOffset, a.dSize);
				break;
			}
			case GLCmdSlot::Kind::ConvertIndexed:
			{
				const auto& a = slot.convert_indexed;
				ConvertToIndexedTexture(a.sTex, a.sScale, a.offsetX, a.offsetY, a.SBW, a.SPSM, a.dTex, a.DBW, a.DPSM);
				break;
			}
			case GLCmdSlot::Kind::FilteredDownsample:
			{
				const auto& a = slot.filtered_downsample;
				FilteredDownsampleTexture(a.sTex, a.dTex, a.downsample_factor, a.clamp_min, a.dRect);
				break;
			}
			case GLCmdSlot::Kind::GenMipmap:
				slot.mip_tex->GenerateMipmap();
				break;
			case GLCmdSlot::Kind::AsyncFn:
				slot.fn();
				slot.fn = nullptr;
				break;
			case GLCmdSlot::Kind::SyncFn:
				if (arena_dirty)
				{
					m_gl_arena_tail.store(arena_tail, std::memory_order_release);
					arena_dirty = false;
				}
				FlushPendingStreamBuffers();
				slot.fn();
				slot.fn = nullptr;
				slot.done.store(true, std::memory_order_release);
				{
					std::lock_guard<std::mutex> lk(m_gl_sync_mtx);
					m_gl_sync_cv.notify_one();
				}
				tail++;
				m_gl_cmd_tail.store(tail, std::memory_order_release);
				tail_dirty = false;
				drained++;
				goto drain_done;
			default:
				if (m_gl_worker_still_valid)
				{
					FlushPendingStreamBuffers();
					glFinish();
					m_gl_context->DoneCurrent();
				}
				else
				{
					m_gl_context->ReleaseThread();
				}
				tail++;
				m_gl_cmd_tail.store(tail, std::memory_order_release);
				tail_dirty = false;
				should_exit = true;
				goto drain_done;
			}
			tail++;
			tail_dirty = true;
			drained++;
		}
	drain_done:
		if (arena_dirty)
			m_gl_arena_tail.store(arena_tail, std::memory_order_release);
		if (tail_dirty)
			m_gl_cmd_tail.store(tail, std::memory_order_release);
		if (!should_exit)
		{
			if (m_gs_vb.need_space.load(std::memory_order_acquire))
				ServiceDirectRing(m_gs_vb, 0, true);
			if (m_gs_ib.need_space.load(std::memory_order_acquire))
				ServiceDirectRing(m_gs_ib, m_gs_vao, true);
		}
		if (bt0)
		{
			g_glw_busy_ns.fetch_add(Armee2GLThreadNs() - bt0, std::memory_order_relaxed);
			g_glw_cmds.fetch_add(drained, std::memory_order_relaxed);
			if (local_spins)
			{
				g_glw_spins.fetch_add(local_spins, std::memory_order_relaxed);
				local_spins = 0;
			}
		}
		if (should_exit)
			return;
	}
}

void GSDeviceOGL::RunOnGLThread(std::function<void()> fn, u8 tag, u8 sub)
{
	if (!ShouldDispatchGL())
	{
		fn();
		return;
	}
	static const bool s_stall_prof = (std::getenv("ARMEE2_STALL_PROF") != nullptr);
	const u64 st0 = s_stall_prof ? Armee2MonoNs_GL() : 0;
	const u64 head = m_gl_cmd_head.load(std::memory_order_relaxed);
	while (head - m_gl_cmd_tail.load(std::memory_order_acquire) >= kGLCmdRingSize)
		__builtin_arm_yield();

	GLCmdSlot& slot = m_gl_cmd_ring[head & (kGLCmdRingSize - 1)];
	slot.kind = GLCmdSlot::Kind::SyncFn;
	slot.fn = std::move(fn);
	slot.done.store(false, std::memory_order_relaxed);
	m_gl_cmd_head.store(head + 1, std::memory_order_release);
	std::atomic_thread_fence(std::memory_order_seq_cst);
	if (m_gl_worker_sleeping.load(std::memory_order_acquire))
	{
		std::lock_guard<std::mutex> lk(m_gl_worker_mtx);
		m_gl_worker_cv.notify_one();
	}
	int spins = 0;
	while (!slot.done.load(std::memory_order_acquire))
	{
		if (++spins < 6000)
		{
			__builtin_arm_yield();
			continue;
		}
		std::unique_lock<std::mutex> lk(m_gl_sync_mtx);
		m_gl_sync_cv.wait(lk, [&] { return slot.done.load(std::memory_order_acquire); });
		break;
	}
	if (st0)
	{
		const u64 dt = Armee2MonoNs_GL() - st0;
		g_stall_glsync_ns.fetch_add(dt, std::memory_order_relaxed);
		g_stall_glsync_cnt.fetch_add(1, std::memory_order_relaxed);
		g_stall_glsync_tags[tag & 3].fetch_add(1, std::memory_order_relaxed);
		if ((tag & 3) == 0)
		{
			static std::atomic<u64> s_oth_sub[10];
			static std::atomic<u64> s_oth_sub_ns[10];
			static std::atomic<u64> s_oth_tot{0};
			static std::atomic<u32> s_oth_prints{0};
			const u8 idx = (sub < 10) ? sub : 0;
			s_oth_sub[idx].fetch_add(1, std::memory_order_relaxed);
			s_oth_sub_ns[idx].fetch_add(dt, std::memory_order_relaxed);
			const u64 tot = s_oth_tot.fetch_add(1, std::memory_order_relaxed) + 1;
			if ((tot % 120) == 0 && s_oth_prints.fetch_add(1, std::memory_order_relaxed) < 5)
			{
				u64 c[10]; double ms[10];
				for (int i = 0; i < 10; i++) { c[i] = s_oth_sub[i].exchange(0); ms[i] = s_oth_sub_ns[i].exchange(0) * 1e-6; }
				std::fprintf(stderr,
					"[GLSYNC-OTH] flush=%llu(%.1fms) bp=%llu(%.1fms) ep_im=%llu(%.1fms) ep_tm=%llu(%.1fms) ep_nl=%llu(%.1fms) pr=%llu(%.1fms) dm=%llu(%.1fms) di=%llu(%.1fms) rw=%llu(%.1fms) misc=%llu(%.1fms)\n",
					(unsigned long long)c[1], ms[1], (unsigned long long)c[2], ms[2], (unsigned long long)c[3], ms[3],
					(unsigned long long)c[4], ms[4], (unsigned long long)c[5], ms[5], (unsigned long long)c[6], ms[6],
					(unsigned long long)c[7], ms[7], (unsigned long long)c[8], ms[8], (unsigned long long)c[9], ms[9],
					(unsigned long long)c[0], ms[0]);
			}
		}
	}
}

GSDeviceOGL::GLCmdSlot& GSDeviceOGL::AcquireGLSlot(u64& out_head)
{
	out_head = m_gl_cmd_head.load(std::memory_order_relaxed);
	if (out_head - m_gl_cmd_tail_cached >= kGLCmdRingSize) [[unlikely]]
	{
		while (out_head - (m_gl_cmd_tail_cached = m_gl_cmd_tail.load(std::memory_order_acquire)) >= kGLCmdRingSize)
			__builtin_arm_yield();
	}
	return m_gl_cmd_ring[out_head & (kGLCmdRingSize - 1)];
}

void GSDeviceOGL::PublishGLSlot(u64 head, GSTexture* t0, GSTexture* t1, GSTexture* t2, GSTexture* t3)
{
	const u64 seq = head + 1;
	if (t0) t0->m_gl_in_flight_seq = seq;
	if (t1) t1->m_gl_in_flight_seq = seq;
	if (t2) t2->m_gl_in_flight_seq = seq;
	if (t3) t3->m_gl_in_flight_seq = seq;
	// On ARMv8.0-A, STLR (seq_cst store) followed by LDAR (seq_cst load) is sequentially consistent
	// with zero separate DMB ISH pipeline drain!
	m_gl_cmd_head.store(seq, std::memory_order_seq_cst);
	if (m_gl_worker_sleeping.load(std::memory_order_seq_cst)) [[unlikely]]
	{
		std::lock_guard<std::mutex> lk(m_gl_worker_mtx);
		m_gl_worker_cv.notify_one();
	}
}

void GSDeviceOGL::EnqueueAsyncFn(std::function<void()> fn, GSTexture* t0, GSTexture* t1, GSTexture* t2, GSTexture* t3)
{
	if (!ShouldDispatchGL())
	{
		fn();
		return;
	}
	u64 head;
	GLCmdSlot& slot = AcquireGLSlot(head);
	slot.kind = GLCmdSlot::Kind::AsyncFn;
	slot.fn = std::move(fn);
	PublishGLSlot(head, t0, t1, t2, t3);
}

void GSDeviceOGL::ExecutePendingClear(GSTexture* t, GSTexture::State st, bool is_ds, float clear_depth, const GSVector4& clear_color, bool use_write_fbo)
{
	GSTextureOGL* T = static_cast<GSTextureOGL*>(t);
	// Always execute pending clears on m_fbo_write so we never clobber m_current_rt_fbo or
	// leave GLState::current_rt/ds out of sync with m_fbo's actual attachments!
	(void)use_write_fbo;
	const GLenum ds_attach = m_features.framebuffer_fetch ? GL_DEPTH_ATTACHMENT : GL_DEPTH_STENCIL_ATTACHMENT;
	OMSetFBO(m_fbo_write);
	glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER,
		is_ds ? ds_attach : GL_COLOR_ATTACHMENT0,
		GL_TEXTURE_2D, T->GetID(), 0);

	if (st == GSTexture::State::Invalidated)
	{
		if (GLAD_GL_VERSION_4_3 || m_is_gles)
		{
			const GLenum attachment = is_ds
				? (m_features.framebuffer_fetch ? GL_DEPTH_ATTACHMENT : GL_DEPTH_STENCIL_ATTACHMENT)
				: GL_COLOR_ATTACHMENT0;
			glInvalidateFramebuffer(GL_DRAW_FRAMEBUFFER, 1, &attachment);
		}
	}
	else
	{
		const bool need_scis_off = (GLState::scissor.x > 0 || GLState::scissor.y > 0 ||
			GLState::scissor.z < T->GetWidth() || GLState::scissor.w < T->GetHeight());
		if (need_scis_off)
			glDisable(GL_SCISSOR_TEST);
		if (is_ds)
		{
			if (GLState::depth_mask)
				glClearBufferfv(GL_DEPTH, 0, &clear_depth);
			else
			{
				glDepthMask(true);
				glClearBufferfv(GL_DEPTH, 0, &clear_depth);
				glDepthMask(false);
			}
		}
		else
		{
			const u32 old_color_mask = GLState::wrgba;
			OMSetColorMaskState();
			if (T->IsIntegerFormat())
			{
				if (T->IsUnsignedFormat())
					glClearBufferuiv(GL_COLOR, 0, clear_color.U32);
				else
					glClearBufferiv(GL_COLOR, 0, clear_color.I32);
			}
			else
			{
				glClearBufferfv(GL_COLOR, 0, clear_color.v);
			}
			OMSetColorMaskState(OMColorMaskSelector(old_color_mask));
		}
		if (need_scis_off)
			glEnable(GL_SCISSOR_TEST);
	}

	glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER,
		is_ds ? ds_attach : GL_COLOR_ATTACHMENT0,
		GL_TEXTURE_2D, 0, 0);
	OMSetFBO(m_current_rt_fbo ? m_current_rt_fbo : m_fbo);
}

void GSDeviceOGL::EnqueuePendingClear(GSTexture* t, bool use_write_fbo)
{
	if (!t || !t->IsRenderTargetOrDepthStencil())
		return;
	const GSTexture::State st = t->GetState();
	if (st == GSTexture::State::Dirty)
		return;

	const bool is_ds = t->IsDepthStencil();
	const float clear_depth = is_ds ? t->GetClearDepth() : 0.0f;
	const GSVector4 clear_color = (!is_ds && st == GSTexture::State::Cleared) ? t->GetClearForFormat() : GSVector4::zero();
	t->SetState(GSTexture::State::Dirty);

	u64 head;
	GLCmdSlot& slot = AcquireGLSlot(head);
	slot.kind = GLCmdSlot::Kind::PendingClear;
	slot.pending_clear = {t, st, is_ds, use_write_fbo, clear_depth, clear_color};
	PublishGLSlot(head, t);
}

bool GSDeviceOGL::EnqueueTextureUpdate(GSTextureOGL* tex, const GSVector4i& r, const void* data, int pitch, u32 row_bytes, int layer)
{
	const u32 height = static_cast<u32>(r.height());
	const u64 raw_total = static_cast<u64>(row_bytes) * static_cast<u64>(height);
	const u32 total = static_cast<u32>((raw_total + 15ull) & ~15ull);
	if (raw_total == 0 || raw_total > (kGLArenaSize >> 2))
		return false;

	u64 head_off = m_gl_arena_head;
	const u32 mod = static_cast<u32>(head_off & (kGLArenaSize - 1));
	const u32 pad = (mod + total > kGLArenaSize) ? (kGLArenaSize - mod) : 0u;
	const u64 alloc_start = head_off + pad;
	const u64 alloc_end = alloc_start + total;

	if (alloc_end - m_gl_arena_tail_cached > kGLArenaSize)
	{
		static const bool s_stall_prof = (std::getenv("ARMEE2_STALL_PROF") != nullptr);
		const u64 at0 = s_stall_prof ? Armee2MonoNs_GL() : 0;
		while (alloc_end - m_gl_arena_tail_cached > kGLArenaSize)
		{
			m_gl_arena_tail_cached = m_gl_arena_tail.load(std::memory_order_acquire);
			if (alloc_end - m_gl_arena_tail_cached > kGLArenaSize)
				__builtin_arm_yield();
		}
		if (at0)
			g_stall_glarena_ns.fetch_add(Armee2MonoNs_GL() - at0, std::memory_order_relaxed);
	}

	u8* dst = m_gl_arena.get() + (alloc_start & (kGLArenaSize - 1));
	if (static_cast<u32>(pitch) == row_bytes || height == 1)
		std::memcpy(dst, data, row_bytes * height);
	else
		StringUtil::StrideMemCpy(dst, row_bytes, data, pitch, row_bytes, height);
	m_gl_arena_head = alloc_end;

	const u64 cmd_head = m_gl_cmd_head.load(std::memory_order_relaxed);
	if (cmd_head - m_gl_cmd_tail_cached >= kGLCmdRingSize) [[unlikely]]
	{
		while (cmd_head - (m_gl_cmd_tail_cached = m_gl_cmd_tail.load(std::memory_order_acquire)) >= kGLCmdRingSize)
			__builtin_arm_yield();
	}

	GLCmdSlot& slot = m_gl_cmd_ring[cmd_head & (kGLCmdRingSize - 1)];
	slot.kind = GLCmdSlot::Kind::TexUpdate;
	slot.arena_end = alloc_end;
	slot.tex_upd = {tex, r, dst, static_cast<int>(row_bytes), layer};
	const u64 seq = cmd_head + 1;
	tex->m_gl_in_flight_seq = seq;
	m_gl_cmd_head.store(seq, std::memory_order_release);
	std::atomic_thread_fence(std::memory_order_seq_cst);
	if (m_gl_worker_sleeping.load(std::memory_order_acquire))
	{
		std::lock_guard<std::mutex> lk(m_gl_worker_mtx);
		m_gl_worker_cv.notify_one();
	}
	return true;
}

void GSDeviceOGL::FlushGLWorker()
{
	if (!ShouldDispatchGL())
		return;
	const u64 head = m_gl_cmd_head.load(std::memory_order_relaxed);
	if (m_gl_cmd_tail.load(std::memory_order_acquire) == head)
		return;
	RunOnGLThread([] {}, 0, 1);
}

void GSDeviceOGL::FlushAsyncQueue()
{
	FlushGLWorker();
}

bool GSDeviceOGL::IsTextureInFlight(const GSTexture* t) const
{
	return m_gl_worker_enabled && t && t->m_gl_in_flight_seq > m_gl_cmd_tail.load(std::memory_order_acquire);
}

void GSDeviceOGL::WaitForTextureNotInFlight(const GSTexture* t)
{
	if (!ShouldDispatchGL() || !t)
		return;
	const u64 seq = t->m_gl_in_flight_seq;
	if (m_gl_cmd_tail.load(std::memory_order_acquire) >= seq)
		return;
	if (m_gl_worker_sleeping.load(std::memory_order_acquire))
	{
		std::lock_guard<std::mutex> lk(m_gl_worker_mtx);
		m_gl_worker_cv.notify_one();
	}
	int spins = 0;
	while (m_gl_cmd_tail.load(std::memory_order_acquire) < seq)
	{
		if (++spins < 6000)
			__builtin_arm_yield();
		else
		{
			FlushGLWorker();
			break;
		}
	}
}

void GSDeviceOGL::EnqueueRenderHW(const GSHWDrawConfig& config)
{
	static const bool s_direct_vb = []() {
		const char* e = std::getenv("ARMEE2_DIRECT_VB");
		return !e || std::atoi(e) != 0;
	}();
	const u32 vbytes = static_cast<u32>(config.nverts * sizeof(GSVertexPT1));
	const u32 ibytes = static_cast<u32>(config.nindices * sizeof(u16));

	if (s_direct_vb && m_gs_vb.ptr && m_gs_ib.ptr &&
		config.vs.expand == GSHWDrawConfig::VSExpand::None &&
		vbytes <= (kGSVbSize >> 2) && ibytes <= (kGSIbSize >> 2))
	{
		auto alloc_direct = [this](GSDirectRing& r, u32 bytes, u64& out_start, u64& out_end) -> u8* {
			const u32 mod = static_cast<u32>(r.head & (r.size - 1u));
			const u32 pad = (mod + bytes > r.size) ? (r.size - mod) : 0u;
			out_start = r.head + pad;
			out_end = out_start + bytes;
			if (out_end - r.tail_cached > r.size)
			{
				static const bool s_stall_prof = (std::getenv("ARMEE2_STALL_PROF") != nullptr);
				const u64 at0 = s_stall_prof ? Armee2MonoNs_GL() : 0;
				bool flagged = false;
				while (out_end - r.tail_cached > r.size)
				{
					r.tail_cached = r.tail.load(std::memory_order_acquire);
					if (out_end - r.tail_cached > r.size)
					{
						if (!flagged)
						{
							r.need_space.store(true, std::memory_order_release);
							std::atomic_thread_fence(std::memory_order_seq_cst);
							if (m_gl_worker_sleeping.load(std::memory_order_acquire))
							{
								std::lock_guard<std::mutex> lk(m_gl_worker_mtx);
								m_gl_worker_cv.notify_one();
							}
							flagged = true;
						}
						__builtin_arm_yield();
					}
				}
				if (flagged)
					r.need_space.store(false, std::memory_order_release);
				if (at0)
					g_stall_glarena_ns.fetch_add(Armee2MonoNs_GL() - at0, std::memory_order_relaxed);
			}
			r.head = out_end;
			return r.ptr + (out_start & (r.size - 1u));
		};

		u64 v_start_off = 0, v_end_off = 0, i_start_off = 0, i_end_off = 0;
		u8* v_dst = alloc_direct(m_gs_vb, vbytes, v_start_off, v_end_off);
		u8* i_dst = alloc_direct(m_gs_ib, ibytes, i_start_off, i_end_off);

#if defined(__aarch64__) && defined(__ARM_NEON)
		if (config.nverts <= 16)
		{
			const u8* src = reinterpret_cast<const u8*>(config.verts);
			u8* dst = v_dst;
			for (u32 i = 0; i < config.nverts; i++, src += 32, dst += 32)
			{
				const uint32x4_t v0 = vld1q_u32(reinterpret_cast<const uint32_t*>(src));
				const uint32x4_t v1 = vld1q_u32(reinterpret_cast<const uint32_t*>(src + 16));
				vst1q_u32(reinterpret_cast<uint32_t*>(dst), v0);
				vst1q_u32(reinterpret_cast<uint32_t*>(dst + 16), v1);
			}
		}
		else
#endif
			std::memcpy(v_dst, config.verts, vbytes);

		if (ibytes <= 32)
		{
			const u8* src = reinterpret_cast<const u8*>(config.indices);
			u8* dst = i_dst;
			u32 rem = ibytes;
#if defined(__aarch64__) && defined(__ARM_NEON)
			if (rem >= 16)
			{
				vst1q_u8(dst, vld1q_u8(src)); src += 16; dst += 16; rem -= 16;
				if (rem >= 16) { vst1q_u8(dst, vld1q_u8(src)); src += 16; dst += 16; rem -= 16; }
			}
#endif
			if (rem >= 8) { std::memcpy(dst, src, 8); src += 8; dst += 8; rem -= 8; }
			if (rem >= 4) { std::memcpy(dst, src, 4); src += 4; dst += 4; rem -= 4; }
			if (rem >= 2) { std::memcpy(dst, src, 2); }
		}
		else
		{
			std::memcpy(i_dst, config.indices, ibytes);
		}

		const u64 cmd_head = m_gl_cmd_head.load(std::memory_order_relaxed);
		while (cmd_head - m_gl_cmd_tail.load(std::memory_order_acquire) >= kGLCmdRingSize)
			__builtin_arm_yield();

		GLCmdSlot& slot = m_gl_cmd_ring[cmd_head & (kGLCmdRingSize - 1)];
		slot.kind = GLCmdSlot::Kind::RenderHW;
		slot.cfg = config;
		slot.cfg.verts = nullptr;
		slot.cfg.indices = nullptr;
		slot.arena_end = 0;
		slot.direct_vb_ib = true;
		slot.v_start_off = v_start_off;
		slot.i_start_off = i_start_off;
		slot.v_start = static_cast<u32>((v_start_off & (kGSVbSize - 1u)) / sizeof(GSVertexPT1));
		slot.i_start = static_cast<u32>((i_start_off & (kGSIbSize - 1u)) / sizeof(u16));
		if (!m_last_enq_cb_valid)
		{
			m_last_enq_vs_cb = config.cb_vs;
			m_last_enq_ps_cb = config.cb_ps;
			m_last_enq_vs_hash = Armee2HashUBO(config.cb_vs);
			m_last_enq_ps_hash = Armee2HashUBO(config.cb_ps);
			m_last_enq_cb_valid = true;
			slot.vs_cb_dirty = true;
			slot.ps_cb_dirty = true;
		}
		else
		{
			slot.vs_cb_dirty = !(m_last_enq_vs_cb == config.cb_vs);
			if (slot.vs_cb_dirty)
			{
				m_last_enq_vs_cb = config.cb_vs;
				m_last_enq_vs_hash = Armee2HashUBO(config.cb_vs);
			}
			const bool ps_dead = Armee2CanonZOnlyEnabled() && config.ps.no_color && config.ps.no_color1 &&
				config.ps.date == 0 && config.ps.atst == GSHWDrawConfig::PS_ATST::NONE &&
				(!config.alpha_second_pass.enable || (config.alpha_second_pass.ps.no_color &&
					config.alpha_second_pass.ps.no_color1 && config.alpha_second_pass.ps.date == 0 &&
					config.alpha_second_pass.ps.atst == GSHWDrawConfig::PS_ATST::NONE));
			slot.ps_cb_dirty = !ps_dead && !(m_last_enq_ps_cb == config.cb_ps);
			if (slot.ps_cb_dirty)
			{
				m_last_enq_ps_cb = config.cb_ps;
				m_last_enq_ps_hash = Armee2HashUBO(config.cb_ps);
			}
		}
		slot.vs_cb_hash = m_last_enq_vs_hash;
		slot.ps_cb_hash = m_last_enq_ps_hash;
		slot.cb_hashed = true;
		const u64 seq = cmd_head + 1;
		if (config.rt) config.rt->m_gl_in_flight_seq = seq;
		if (config.ds) config.ds->m_gl_in_flight_seq = seq;
		if (config.tex) config.tex->m_gl_in_flight_seq = seq;
		if (config.pal) config.pal->m_gl_in_flight_seq = seq;
		m_gl_cmd_head.store(seq, std::memory_order_seq_cst);
		if (m_gl_worker_sleeping.load(std::memory_order_seq_cst)) [[unlikely]]
		{
			std::lock_guard<std::mutex> lk(m_gl_worker_mtx);
			m_gl_worker_cv.notify_one();
		}
		return;
	}

	const u32 vbytes_aligned = (vbytes + 15u) & ~15u;
	const u32 ibytes_aligned = (ibytes + 15u) & ~15u;
	const u32 total = vbytes_aligned + ibytes_aligned;
	if (total > (kGLArenaSize >> 2))
	{
		GSHWDrawConfig copy = config;
		RunOnGLThread([this, &copy] { RenderHWImpl(copy); });
		return;
	}

	u64 head_off = m_gl_arena_head;
	const u32 mod = static_cast<u32>(head_off & (kGLArenaSize - 1));
	const u32 pad = (mod + total > kGLArenaSize) ? (kGLArenaSize - mod) : 0u;
	const u64 alloc_start = head_off + pad;
	const u64 alloc_end = alloc_start + total;

	if (alloc_end - m_gl_arena_tail_cached > kGLArenaSize)
	{
		static const bool s_stall_prof = (std::getenv("ARMEE2_STALL_PROF") != nullptr);
		const u64 at0 = s_stall_prof ? Armee2MonoNs_GL() : 0;
		while (alloc_end - m_gl_arena_tail_cached > kGLArenaSize)
		{
			m_gl_arena_tail_cached = m_gl_arena_tail.load(std::memory_order_acquire);
			if (alloc_end - m_gl_arena_tail_cached > kGLArenaSize)
				__builtin_arm_yield();
		}
		if (at0)
			g_stall_glarena_ns.fetch_add(Armee2MonoNs_GL() - at0, std::memory_order_relaxed);
	}

	u8* dst = m_gl_arena.get() + (alloc_start & (kGLArenaSize - 1));
	std::memcpy(dst, config.verts, vbytes);
	std::memcpy(dst + vbytes_aligned, config.indices, ibytes);
	m_gl_arena_head = alloc_end;

	const u64 cmd_head = m_gl_cmd_head.load(std::memory_order_relaxed);
	if (cmd_head - m_gl_cmd_tail_cached >= kGLCmdRingSize) [[unlikely]]
	{
		while (cmd_head - (m_gl_cmd_tail_cached = m_gl_cmd_tail.load(std::memory_order_acquire)) >= kGLCmdRingSize)
			__builtin_arm_yield();
	}

	GLCmdSlot& slot = m_gl_cmd_ring[cmd_head & (kGLCmdRingSize - 1)];
	slot.kind = GLCmdSlot::Kind::RenderHW;
	slot.cfg = config;
	slot.cfg.verts = reinterpret_cast<const GSVertex*>(dst);
	slot.cfg.indices = reinterpret_cast<const u16*>(dst + vbytes_aligned);
	slot.arena_end = alloc_end;
	slot.direct_vb_ib = false;
	slot.vs_cb_dirty = true;
	slot.ps_cb_dirty = true;
	slot.cb_hashed = false;
	m_last_enq_cb_valid = false;
	const u64 seq = cmd_head + 1;
	if (config.rt)
		config.rt->m_gl_in_flight_seq = seq;
	if (config.ds)
		config.ds->m_gl_in_flight_seq = seq;
	if (config.tex)
		config.tex->m_gl_in_flight_seq = seq;
	if (config.pal)
		config.pal->m_gl_in_flight_seq = seq;
	m_gl_cmd_head.store(seq, std::memory_order_seq_cst);
	if (m_gl_worker_sleeping.load(std::memory_order_seq_cst)) [[unlikely]]
	{
		std::lock_guard<std::mutex> lk(m_gl_worker_mtx);
		m_gl_worker_cv.notify_one();
	}
}

bool GSDeviceOGL::AbandonContext(bool still_valid)
{
	if (!m_gl_context)
		return false;
	if (m_gl_context->IsAbandoned())
		return m_context_released;

	GLLibretro::AbortPacing();

	if (m_gl_worker_enabled)
	{
		StopGLWorker(still_valid);
		m_context_released = still_valid;
		m_gl_context->Abandon();
		return m_context_released;
	}

	if (still_valid)
	{
		// Retire what is already queued while the context can still run it,
		// then unbind it, so the teardown that follows runs with no context
		// current and its GL calls go nowhere.
		glFinish();
		m_gl_context->DoneCurrent();
		m_context_released = true;
	}
	else
	{
		// The display is already gone, so the ordinary unbind — which needs it
		// — is the call that hangs inside the driver. Ask the platform whether
		// it has any way to let go from here; on EGL it has none.
		m_context_released = m_gl_context->ReleaseThread();
	}

	m_gl_context->Abandon();
	return m_context_released;
}

void GSDeviceOGL::Destroy()
{
	if (m_gl_worker_enabled)
	{
		GLLibretro::AbortPacing();
		RunOnGLThread([this] {
			GSDevice::Destroy();
			DestroyTimestampQueries();
			DestroyPipelineStatisticsQueries();
			DestroyResources();
		});
		StopGLWorker(true);
		m_gl_context.reset();
		return;
	}

	GSDevice::Destroy();

	if (m_gl_context)
	{
		DestroyTimestampQueries();
		DestroyPipelineStatisticsQueries();
		DestroyResources();

		m_gl_context->DoneCurrent();
		m_gl_context.reset();
	}
}

bool GSDeviceOGL::CreateTextureFX()
{
	GL_PUSH("GSDeviceOGL::CreateTextureFX");

	std::optional<std::string> vertex_shader = ReadShaderSource("shaders/opengl/tfx_vgs.glsl");
	std::optional<std::string> fragment_shader = ReadShaderSource("shaders/opengl/tfx_fs.glsl");
	if (!vertex_shader.has_value() || !fragment_shader.has_value())
	{
		Host::ReportErrorAsync("GS", "Failed to read shaders/opengl/tfx_{vgs,fs}.glsl.");
		return false;
	}

	m_shader_tfx_vgs = std::move(*vertex_shader);
	m_shader_tfx_fs = std::move(*fragment_shader);

	// warning 1 sampler by image unit. So you cannot reuse m_ps_ss...
	m_palette_ss = CreateSampler(PSSamplerSelector(0));
	glBindSampler(1, m_palette_ss);

	// Enable all bits for stencil operations. Technically 1 bit is
	// enough but buffer is polluted with noise. Clear will be limited
	// to the mask.
	glStencilMask(0xFF);
	for (u32 key = 0; key < std::size(m_om_dss); key++)
	{
		m_om_dss[key] = CreateDepthStencil(OMDepthStencilSelector(key));
	}

	GLProgram::ResetLastProgram();
	return true;
}

bool GSDeviceOGL::CheckFeatures()
{
	bool vendor_id_amd = false;
	bool vendor_id_nvidia = false;
	bool vendor_id_intel = false;

	memset(&m_bugs, 0, sizeof(m_bugs));

	const char* vendor = (const char*)glGetString(GL_VENDOR);
	if (std::strstr(vendor, "Advanced Micro Devices") || std::strstr(vendor, "ATI Technologies Inc.") ||
		std::strstr(vendor, "ATI"))
	{
		Console.WriteLn(Color_StrongRed, "GL: AMD GPU detected.");
		vendor_id_amd = true;
	}
	else if (std::strstr(vendor, "NVIDIA Corporation"))
	{
		Console.WriteLn(Color_StrongGreen, "GL: NVIDIA GPU detected.");
		vendor_id_nvidia = true;
		m_bugs.broken_blend_coherency = true;
	}
	else if (std::strstr(vendor, "Intel"))
	{
		Console.WriteLn(Color_StrongBlue, "GL: Intel GPU detected.");
		vendor_id_intel = true;
	}

	GLint major_gl = 0;
	GLint minor_gl = 0;
	glGetIntegerv(GL_MAJOR_VERSION, &major_gl);
	glGetIntegerv(GL_MINOR_VERSION, &minor_gl);
	if (!m_is_gles && !GLAD_GL_VERSION_3_3)
	{
		Host::ReportErrorAsync(
			"GS", fmt::format(TRANSLATE_FS("GSDeviceOGL", "OpenGL renderer is not supported. Only OpenGL {}.{}\n was found"), major_gl, minor_gl));
		return false;
	}

	// Log extension string for debugging purposes.
	Console.WriteLn(fmt::format("GL_VENDOR: {}", reinterpret_cast<const char*>(glGetString(GL_VENDOR))));
	Console.WriteLn(fmt::format("GL_VERSION: {}", reinterpret_cast<const char*>(glGetString(GL_VERSION))));
	Console.WriteLn(fmt::format("GL_RENDERER: {}", reinterpret_cast<const char*>(glGetString(GL_RENDERER))));
	Console.WriteLn(fmt::format(
		"GL_SHADING_LANGUAGE_VERSION: {}", reinterpret_cast<const char*>(glGetString(GL_SHADING_LANGUAGE_VERSION))));
	std::string extensions = "GL_EXTENSIONS:";
	GLint num_extensions = 0;
	glGetIntegerv(GL_NUM_EXTENSIONS, &num_extensions);
	for (GLint i = 0; i < num_extensions; i++)
	{
		const char* ext = reinterpret_cast<const char*>(glGetStringi(GL_EXTENSIONS, i));
		if (ext)
		{
			extensions += ' ';
			extensions.append(ext);
		}
	}
	DbgConWriter.WriteLn(std::move(extensions));

	// All three are desktop-GL spellings. ES has its own answers below, and
	// demanding these of an ES context would reject every mobile GPU.
	if (!m_is_gles)
	{
		if (!GLAD_GL_ARB_shading_language_420pack)
		{
			Host::ReportFormattedErrorAsync(
				"GS", "GL_ARB_shading_language_420pack is not supported, this is required for the OpenGL renderer.");
			return false;
		}

		// The two OSD warnings that used to be here - copy_image and
		// clip_control missing - are gone with upstream's logging rework: both
		// are reported from the feature dump now, and on ES they said the ARB
		// name was missing while the EXT one the code actually uses was there.
	}


	if (!GLAD_GL_ARB_viewport_array)
	{
		glScissorIndexed = ReplaceGL::ScissorIndexed;
		glViewportIndexedf = ReplaceGL::ViewportIndexedf;
	}

	if (!GLAD_GL_ARB_texture_barrier)
	{
		// First try NV only barrier.
		// If that doesn't work then switch to multidraw fb copy.
		if (GLAD_GL_NV_texture_barrier)
			glTextureBarrier = glTextureBarrierNV;
		else
		{
			glTextureBarrier = ReplaceGL::TextureBarrier;
			m_features.multidraw_fb_copy = true;
		}
	}

	if (!GLAD_GL_VERSION_4_5 && !GLAD_GL_ARB_direct_state_access)
	{
		if (GLAD_GL_EXT_direct_state_access)
			Emulate_DSA_EXT::Init();
		else
			Emulate_DSA::Init();
	}

	// Two entry points every draw path calls unsuffixed, which are core only in
	// GL ES 3.2. A driver capped at ES 3.1 (ANGLE-over-Vulkan is the usual one)
	// leaves GLAD's unsuffixed pointer null while still offering the OES/EXT
	// variant, so the first draw jumps to null. Alias them, the same way
	// glTextureBarrier is aliased to the NV spelling above.
	if (!glDrawElementsBaseVertex)
	{
		if (GLAD_GL_OES_draw_elements_base_vertex && glDrawElementsBaseVertexOES)
			glDrawElementsBaseVertex = glDrawElementsBaseVertexOES;
		else if (GLAD_GL_EXT_draw_elements_base_vertex && glDrawElementsBaseVertexEXT)
			glDrawElementsBaseVertex = glDrawElementsBaseVertexEXT;
		else
			Console.Error("GL: glDrawElementsBaseVertex is unavailable (no core/OES/EXT) - draws will fail.");
	}

	if (!glColorMaski)
	{
		if (GLAD_GL_OES_draw_buffers_indexed && glColorMaskiOES)
			glColorMaski = glColorMaskiOES;
		else if (GLAD_GL_EXT_draw_buffers_indexed && glColorMaskiEXT)
			glColorMaski = glColorMaskiEXT;
		else
			Console.Error("GL: glColorMaski is unavailable (no core/OES/EXT) - draws will fail.");
	}

	// Don't use PBOs when we don't have ARB_buffer_storage, orphaning buffers probably ends up worse than just
	// using the normal texture update routines and letting the driver take care of it.
	// Desktop GL always has dual-source blending; on ES it is an extension. Without
	// it (Mali, for one) the renderer blends anything that needs SRC1 in the shader
	// instead, and the shaders drop the second colour output (DISABLE_DUAL_SOURCE).
	m_dual_source_blend =
		!m_is_gles || GLAD_GL_EXT_blend_func_extended || GLAD_GL_ARB_blend_func_extended;
	m_features.dual_source_blend = m_dual_source_blend;
	if (!m_dual_source_blend)
		Console.Warning("GL: No GL_EXT_blend_func_extended; blends that need dual source are done in the shader.");

	// PBOs only pay off when buffer_storage can pin a persistently-mapped staging
	// region; without it the orphaning fallback loses to just letting the driver
	// do the upload. EXT_buffer_storage is the ES spelling of the same thing.
	m_bugs.buggy_pbo = (std::getenv("ARMEE2_NO_UPLOAD_PBO") != nullptr) || (m_is_gles ?
		!GLAD_GL_EXT_buffer_storage :
		(!GLAD_GL_VERSION_4_4 && !GLAD_GL_ARB_buffer_storage && !GLAD_GL_EXT_buffer_storage));
	if (m_bugs.buggy_pbo)
		Console.Warning("GL: Not using PBOs for texture uploads because buffer_storage is unavailable.");

	// Give the user the option to disable PBO usage for downloads.
	// Most drivers seem to be faster with PBO.
	m_disable_download_pbo = Host::GetBoolSettingValue("EmuCore/GS", "DisableGLDownloadPBO", false);
	if (m_disable_download_pbo)
		Console.Warning("GL: Not using PBOs for texture downloads, this may reduce performance.");

	// optional features based on context
	m_features.broken_point_sampler = false;
	m_features.primitive_id = true;

	m_features.framebuffer_fetch = GLAD_GL_EXT_shader_framebuffer_fetch;
	if (m_features.framebuffer_fetch && GSConfig.DisableFramebufferFetch)
	{
		Host::AddOSDMessage(
			"Framebuffer fetch was found but is disabled. This will reduce performance.", Host::OSD_ERROR_DURATION);
		m_features.framebuffer_fetch = false;
	}

	if (GSConfig.OverrideTextureBarriers == 0)
	{
		m_features.texture_barrier = m_features.framebuffer_fetch; // Force Disabled
		m_features.multidraw_fb_copy = false;
		Host::AddOSDMessage(
			"Texture Barriers are disabled, blending will not be accurate.", Host::OSD_ERROR_DURATION);
	}
	else if (GSConfig.OverrideTextureBarriers == 1)
	{
		// No texture barriers supported so try to use memory barrier.
		// Not guaranteed to work so only enable it in Force Enabled mode.
		if (!GLAD_GL_ARB_texture_barrier && !GLAD_GL_NV_texture_barrier && GLAD_GL_ARB_shader_image_load_store)
			glTextureBarrier = ReplaceGL::MemoryBarrierAsTextureBarrier;

		m_features.texture_barrier = true; // Force Enabled
		m_features.multidraw_fb_copy = false;
	}
	else
		m_features.texture_barrier = m_features.framebuffer_fetch || GLAD_GL_ARB_texture_barrier || GLAD_GL_NV_texture_barrier;

	m_features.provoking_vertex_last = true;
	m_features.dxt_textures = GLAD_GL_EXT_texture_compression_s3tc;
	m_features.bptc_textures =
		GLAD_GL_VERSION_4_2 || GLAD_GL_ARB_texture_compression_bptc || GLAD_GL_EXT_texture_compression_bptc;
	m_features.prefer_new_textures = false;
	m_features.stencil_buffer = true;
	// Attachment can not be bound as read only unlike on dx11/12/vk,
	// and it's not always guaranteed to work properly even if depth write is disabled.
	m_features.test_and_sample_depth = false;
	// Auto select chooses depth-as-rt as it appears to be more compatible across hardware.
	m_features.depth_feedback = GSConfig.DepthFeedbackMode == GSDepthFeedbackMode::Depth;
	if (!m_features.texture_barrier && m_features.multidraw_fb_copy)
	{
		// Multidraw fb copy can do depth feedback just fine
		m_features.depth_feedback |= GSConfig.DepthFeedbackMode == GSDepthFeedbackMode::Auto;
	}

	if (GLAD_GL_VERSION_4_3 || GLAD_GL_ARB_shader_storage_buffer_object)
	{
		GLint max_vertex_ssbos = 0;
		glGetIntegerv(GL_MAX_VERTEX_SHADER_STORAGE_BLOCKS, &max_vertex_ssbos);
		DevCon.WriteLn("GL_MAX_VERTEX_SHADER_STORAGE_BLOCKS: %d", max_vertex_ssbos);
		m_features.vs_expand = (!GSConfig.DisableVertexShaderExpand && max_vertex_ssbos > 0);
	}

	GLint point_range[2] = {};
	glGetIntegerv(GL_ALIASED_POINT_SIZE_RANGE, point_range);
	m_features.point_expand =
		(point_range[0] <= GSConfig.UpscaleMultiplier && point_range[1] >= GSConfig.UpscaleMultiplier);
	m_features.line_expand = false;

	GLint max_texture_size = 1024;
	glGetIntegerv(GL_MAX_TEXTURE_SIZE, &max_texture_size);
	m_max_texture_size = std::max(1024u, static_cast<u32>(max_texture_size));

	// Unlikely to be supported on Windows if device is stuck on GL 3.3 which is usually equivalent to feature level 10.0.
	// This should also target any proprietary drivers on linux.
	// Open source drivers shouldn't be hit since they have different vendor names.
	if (m_is_gles || ((vendor_id_amd || vendor_id_nvidia || vendor_id_intel) && GLAD_GL_VERSION_3_3 && !GLAD_GL_VERSION_4_0))
		m_rgba16_unorm_hw_blend = false;
	else
		m_rgba16_unorm_hw_blend = true;

	m_features.aa1 = GSConfig.HWAA1 && m_features.vs_expand && m_features.feedback_loops();

	// Log the extension support.

	constexpr int LABEL_WIDTH = 26;
	constexpr int STATUS_WIDTH = 15;

	Console.WriteLnFmt(
		"GL: {1:<{0}} {3:<{2}} => Using: {4}",
		LABEL_WIDTH, "Viewport Array:",
		STATUS_WIDTH, GLAD_GL_ARB_viewport_array ? "Supported" : "Fallback",
		GLAD_GL_ARB_viewport_array ? "GL_ARB_viewport_array" : "Emulation");

	Console.WriteLnFmt(
		"GL: {1:<{0}} {3:<{2}} => Using: {4}",
		LABEL_WIDTH, "Direct State Access:",
		STATUS_WIDTH, GLAD_GL_VERSION_4_5 || GLAD_GL_ARB_direct_state_access || GLAD_GL_EXT_direct_state_access ? "Supported" : "Fallback",
		GLAD_GL_VERSION_4_5             ? "OpenGL 4.5 Core" :
		GLAD_GL_ARB_direct_state_access ? "GL_ARB_direct_state_access" :
		GLAD_GL_EXT_direct_state_access ? "GL_EXT_direct_state_access" :
										  "Emulation");

	Console.WriteLnFmt(
		"GL: {1:<{0}} {3:<{2}} => Using: {4}",
		LABEL_WIDTH, "Copy Image:",
		STATUS_WIDTH, GLAD_GL_VERSION_4_3 || GLAD_GL_ARB_copy_image || GLAD_GL_EXT_copy_image || GLAD_GL_NV_copy_image ? "Supported" : "Fallback",
		GLAD_GL_VERSION_4_3    ? "OpenGL 4.3 Core" :
		GLAD_GL_ARB_copy_image ? "GL_ARB_copy_image" :
		GLAD_GL_EXT_copy_image ? "GL_EXT_copy_image" :
								 "Framebuffer Copy");

	Console.WriteLnFmt(
		"GL: {1:<{0}} {3:<{2}} => Using: {4}",
		LABEL_WIDTH, "Clip Control:",
		STATUS_WIDTH, GLAD_GL_VERSION_4_5 || GLAD_GL_ARB_clip_control ? "Supported" : "Fallback",
		GLAD_GL_VERSION_4_5      ? "OpenGL 4.5 Core" :
		GLAD_GL_ARB_clip_control ? "GL_ARB_clip_control" :
								   "Shader Fallback");
	Console.WriteLnFmt(
		"GL: {1:<{0}} {3:<{2}} => Using: {4}",
		LABEL_WIDTH, "Conservative Depth:",
		STATUS_WIDTH, GLAD_GL_VERSION_4_2 || GLAD_GL_ARB_conservative_depth || GLAD_GL_AMD_conservative_depth ? "Supported" : "Not Supported",
		GLAD_GL_VERSION_4_2            ? "OpenGL 4.2 Core" :
		GLAD_GL_ARB_conservative_depth ? "GL_ARB_conservative_depth" :
		GLAD_GL_AMD_conservative_depth ? "GL_AMD_conservative_depth" :
										 "None");

	Console.WriteLnFmt(
		"GL: {1:<{0}} {3:<{2}} => Using: {4}",
		LABEL_WIDTH, "CAS Sharpening:",
		STATUS_WIDTH,
		(GLAD_GL_VERSION_4_2 || GLAD_GL_ARB_shading_language_packing) ?
			"Supported" :
			"Not Supported",
		GLAD_GL_VERSION_4_2 ?
			"OpenGL 4.2 Core" :
		GLAD_GL_ARB_shading_language_packing ?
			"GL_ARB_shading_language_packing" :
			"None");

	Console.WriteLnFmt(
		"GL: {1:<{0}} {3:<{2}} => Using: {4}",
		LABEL_WIDTH, "Texture Barriers:",
		STATUS_WIDTH, GSConfig.OverrideTextureBarriers == 0 ? "Forced Disabled" : GSConfig.OverrideTextureBarriers == 1 ? "Forced Enabled" :
																														  "Auto",
		GSConfig.OverrideTextureBarriers == 0 ? "Disabled" :
		GSConfig.OverrideTextureBarriers == 1 ?
												(!GLAD_GL_ARB_texture_barrier && !GLAD_GL_NV_texture_barrier &&
															GLAD_GL_ARB_shader_image_load_store ?
														"Memory Barrier (GL_ARB_shader_image_load_store)" :
													GLAD_GL_ARB_texture_barrier ? "GL_ARB_texture_barrier" :
													GLAD_GL_NV_texture_barrier  ? "GL_NV_texture_barrier" :
																				  "No Barriers") :
		m_features.framebuffer_fetch ? "Framebuffer Fetch" :
		GLAD_GL_ARB_texture_barrier  ? "GL_ARB_texture_barrier" :
		GLAD_GL_NV_texture_barrier   ? "GL_NV_texture_barrier" :
									   "Framebuffer Copy");

	Console.WriteLnFmt(
		"GL: {1:<{0}} {3:<{2}} => Using: {4}",
		LABEL_WIDTH, "RGBA16 HW Blending:",
		STATUS_WIDTH, m_rgba16_unorm_hw_blend ? "Supported" : "Fallback",
		m_rgba16_unorm_hw_blend ? "RGBA16 UNORM" : "RGBA16F Fallback");

	Console.WriteLnFmt(
		"GL: {1:<{0}} {3:<{2}} => Using: {4}",
		LABEL_WIDTH, "Point Expansion:",
		STATUS_WIDTH, m_features.point_expand ? "Supported" : (m_features.vs_expand ? "Fallback" : "Not Supported"),
		m_features.point_expand ? "Hardware" : (m_features.vs_expand ? "Vertex Expansion" : "None"));

	Console.WriteLnFmt(
		"GL: {1:<{0}} {3:<{2}} => Using: {4}",
		LABEL_WIDTH, "Line Expansion:",
		STATUS_WIDTH, m_features.line_expand ? "Supported" : (m_features.vs_expand ? "Fallback" : "Not Supported"),
		m_features.line_expand ? "Hardware" : (m_features.vs_expand ? "Vertex Expansion" : "None"));

	Console.WriteLnFmt(
		"GL: {1:<{0}} {3:<{2}} => Using: {4}",
		LABEL_WIDTH, "Sprite Expansion:",
		STATUS_WIDTH, m_features.vs_expand ? "Supported" : "Fallback",
		m_features.vs_expand ? "Vertex Expansion" : "CPU");

	Console.WriteLnFmt(
		"GL: {1:<{0}} {3:<{2}} => Using: {4}",
		LABEL_WIDTH, "DXTn Texture Compression:",
		STATUS_WIDTH, m_features.dxt_textures ? "Supported" : "Not Supported",
		GLAD_GL_EXT_texture_compression_s3tc ? "GL_EXT_texture_compression_s3tc" : "None");

	Console.WriteLnFmt(
		"GL: {1:<{0}} {3:<{2}} => Using: {4}",
		LABEL_WIDTH, "BC6/7 Texture Compression:",
		STATUS_WIDTH, m_features.bptc_textures ? "Supported" : "Not Supported",
		GLAD_GL_VERSION_4_2                  ? "OpenGL 4.2 Core" :
		GLAD_GL_ARB_texture_compression_bptc ? "GL_ARB_texture_compression_bptc" :
		GLAD_GL_EXT_texture_compression_bptc ? "GL_EXT_texture_compression_bptc" :
											   "None");

	return true;
}

void GSDeviceOGL::SetSwapInterval()
{
	if (m_window_info.type == WindowInfo::Type::Surfaceless)
		return;

	// OpenGL does not support mailbox, only effectively FIFO.
	// Fall back to manual throttling in this case.
	m_vsync_mode = (m_vsync_mode == GSVSyncMode::Mailbox) ? GSVSyncMode::FIFO : m_vsync_mode;

	// Window framebuffer has to be bound to call SetSwapInterval.
	const s32 interval = static_cast<s32>(m_vsync_mode == GSVSyncMode::FIFO);
	GLint current_fbo = 0;
	glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &current_fbo);
	glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);

	if (!m_gl_context->SetSwapInterval(interval))
		WARNING_LOG("GL: Failed to set swap interval to {}", interval);

	glBindFramebuffer(GL_DRAW_FRAMEBUFFER, current_fbo);
}

void GSDeviceOGL::DestroyResources()
{
	m_shader_cache.Close();

	// Before anything else: the frontend may still be holding the last
	// published texture, so stop handing it new ones first.
	GLLibretro::AbortPacing();
	for (std::unique_ptr<GSTextureOGL>& bb : m_libretro_bb)
		bb.reset();
	m_libretro_bb_idx = 0;
	m_libretro_end_submitted = 0;
	m_libretro_end_completed.store(0, std::memory_order_relaxed);
	for (auto& snap : m_imgui_snap)
		snap.valid = false;

	if (m_palette_ss != 0)
		glDeleteSamplers(1, &m_palette_ss);

	m_programs.clear();
	s_prog_mru = {};
	s_vs_ubo_ring = {};
	s_ps_ubo_ring = {};
	m_vs_cb_override_dirty = true;
	m_ps_cb_override_dirty = true;
	m_last_enq_cb_valid = false;
	m_last_program = nullptr;
	m_last_psel = {};

	for (GSDepthStencilOGL* ds : m_om_dss)
		delete ds;

	if (m_ps_ss[0] != 0)
		glDeleteSamplers(std::size(m_ps_ss), m_ps_ss);

	m_imgui.ps.Destroy();
	if (m_imgui.vao != 0)
		glDeleteVertexArrays(1, &m_imgui.vao);

	m_cas.upscale_ps.Destroy();
	m_cas.sharpen_ps.Destroy();

	m_shadeboost.ps.Destroy();

	for (GLProgram& prog : m_date.primid_ps)
		prog.Destroy();
	delete m_date.dss;

	m_fxaa.ps.Destroy();

	for (GLProgram& prog : m_present)
		prog.Destroy();

	for (auto& prog : m_convert.ps)
		prog.Destroy();

	delete m_convert.dss;
	delete m_convert.dss_write;

	for (GLProgram& prog : m_interlace.ps)
		prog.Destroy();

	for (GLProgram& prog : m_merge_obj.ps)
		prog.Destroy();

	m_uniform_stream_buffer.reset();

	DestroyDirectRings();
	glBindVertexArray(0);
	if (m_expand_ibo != 0)
		glDeleteVertexArrays(1, &m_expand_ibo);
	if (m_vao != 0)
		glDeleteVertexArrays(1, &m_vao);
	if (m_dummy_vao != 0)
		glDeleteVertexArrays(1, &m_dummy_vao);

	m_index_stream_buffer.reset();
	m_expand_index_stream_buffer.reset();
	m_vertex_stream_buffer.reset();
	m_texture_upload_buffer.reset();
	if (m_expand_ibo)
		glDeleteBuffers(1, &m_expand_ibo);

	for (FBOCacheEntry& e : m_fbo_pool)
	{
		if (e.fbo != 0)
			glDeleteFramebuffers(1, &e.fbo);
		e = {};
	}
	m_fbo_pool_tick = 0;
	m_current_rt_fbo = 0;

	if (m_fbo != 0)
	{
		glDeleteFramebuffers(1, &m_fbo);
		m_fbo = 0;
	}
	if (m_fbo_read != 0)
	{
		glDeleteFramebuffers(1, &m_fbo_read);
		m_fbo_read = 0;
	}
	if (m_fbo_write != 0)
	{
		glDeleteFramebuffers(1, &m_fbo_write);
		m_fbo_write = 0;
	}

	GLState::fbo = 0;
}

bool GSDeviceOGL::UpdateWindow()
{
	if (ShouldDispatchGL())
	{
		bool ret = false;
		RunOnGLThread([&] { ret = UpdateWindow(); });
		return ret;
	}
	pxAssert(m_gl_context);

	DestroySurface();

	if (!AcquireWindow(false))
		return false;

	if (!m_gl_context->ChangeSurface(m_window_info))
	{
		Console.Error("GL: Failed to change surface");
		return false;
	}

	m_window_info = m_gl_context->GetWindowInfo();

	if (m_window_info.type != WindowInfo::Type::Surfaceless)
	{
		// reset vsync rate, since it (usually) gets lost
		SetSwapInterval();
		RenderBlankFrame();
	}

	return true;
}

void GSDeviceOGL::ResizeWindow(u32 new_window_width, u32 new_window_height, float new_window_scale)
{
	if (ShouldDispatchGL())
	{
		RunOnGLThread([&] { ResizeWindow(new_window_width, new_window_height, new_window_scale); }, 0, 9);
		return;
	}
	if (GLLibretro::Active)
	{
		// The "window" is the backbuffer rendered for the frontend, so just
		// adopt the new size -- BeginPresent recreates the backbuffer to match
		// on the next frame.
		m_window_info.surface_width = new_window_width;
		m_window_info.surface_height = new_window_height;
		m_window_info.surface_scale = new_window_scale;
		return;
	}

	m_window_info.surface_scale = new_window_scale;
	if (m_window_info.type == WindowInfo::Type::Surfaceless ||
		(m_window_info.surface_width == new_window_width &&
			m_window_info.surface_height == new_window_height))
	{
		return;
	}

	m_gl_context->ResizeSurface(new_window_width, new_window_height);
	m_window_info = m_gl_context->GetWindowInfo();
}

bool GSDeviceOGL::SupportsExclusiveFullscreen() const
{
	return false;
}

void GSDeviceOGL::DestroySurface()
{
	if (ShouldDispatchGL())
	{
		RunOnGLThread([&] { DestroySurface(); });
		return;
	}
	m_window_info = {};
	if (!m_gl_context->ChangeSurface(m_window_info))
		Console.Error("GL: Failed to switch to surfaceless");
}

std::string GSDeviceOGL::GetDriverInfo() const
{
	if (ShouldDispatchGL())
	{
		std::string ret;
		const_cast<GSDeviceOGL*>(this)->RunOnGLThread([&] { ret = GetDriverInfo(); });
		return ret;
	}
	const char* gl_vendor = reinterpret_cast<const char*>(glGetString(GL_VENDOR));
	const char* gl_renderer = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
	const char* gl_version = reinterpret_cast<const char*>(glGetString(GL_VERSION));
	const char* gl_shading_language_version = reinterpret_cast<const char*>(glGetString(GL_SHADING_LANGUAGE_VERSION));
	return fmt::format(
		"OpenGL Context:\n{}\n{} {}\nGLSL: {}", gl_version, gl_vendor, gl_renderer, gl_shading_language_version);
}

void GSDeviceOGL::WaitForLibretroPresent(u64 target_id)
{
	if (m_libretro_end_completed.load(std::memory_order_acquire) >= target_id)
		return;
	if (m_gl_worker_sleeping.load(std::memory_order_acquire))
	{
		std::lock_guard<std::mutex> lk(m_gl_worker_mtx);
		m_gl_worker_cv.notify_one();
	}
	for (int spins = 0; spins < 200; spins++)
	{
		if (m_libretro_end_completed.load(std::memory_order_acquire) >= target_id)
			return;
		__builtin_arm_yield();
	}
	std::unique_lock<std::mutex> lk(m_libretro_end_mtx);
	m_libretro_end_waiting.store(true, std::memory_order_release);
	std::atomic_thread_fence(std::memory_order_seq_cst);
	m_libretro_end_cv.wait(lk, [&] {
		return m_libretro_end_completed.load(std::memory_order_acquire) >= target_id;
	});
	m_libretro_end_waiting.store(false, std::memory_order_relaxed);
}

GSDevice::PresentResult GSDeviceOGL::BeginPresentLibretro(u32 bb_idx)
{
	// Get the pipeline statistics for this frame before postprocessing.
	if (m_gpu_pipeline_statistics_enabled)
		PopPipelineStatisticsQuery();

	const GSVector2i size = GetWindowSize();

	std::unique_ptr<GSTextureOGL>& bb = m_libretro_bb[bb_idx];
	if (!bb || bb->GetWidth() != size.x || bb->GetHeight() != size.y)
	{
		bb = std::make_unique<GSTextureOGL>(
			GSTexture::RenderTarget, size.x, size.y, 1, GSTexture::Format::Color);
		if (!bb->GetID())
		{
			bb.reset();
			return PresentResult::FrameSkipped;
		}
	}

	OMSetRenderTargets(bb.get(), nullptr, nullptr);
	OMSetColorMaskState();

	glDisable(GL_SCISSOR_TEST);
	glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
	glClear(GL_COLOR_BUFFER_BIT);
	glEnable(GL_SCISSOR_TEST);

	SetViewport(size);
	SetScissor(GSVector4i::loadh(size));

	return PresentResult::OK;
}

GSDevice::PresentResult GSDeviceOGL::BeginPresent(bool frame_skip)
{
	if (frame_skip)
		return PresentResult::FrameSkipped;
	if (ShouldDispatchGL())
	{
		if (GLLibretro::Active)
		{
			const u32 bb_idx = m_libretro_bb_idx;
			const GSVector2i size = GetWindowSize();
			const auto& bb = m_libretro_bb[bb_idx];
			if (bb && bb->GetWidth() == size.x && bb->GetHeight() == size.y)
			{
				u64 head;
				GLCmdSlot& slot = AcquireGLSlot(head);
				slot.kind = GLCmdSlot::Kind::BeginPresent;
				slot.begin_present_bb = bb_idx;
				PublishGLSlot(head);
				return PresentResult::OK;
			}
			PresentResult ret = PresentResult::FrameSkipped;
			RunOnGLThread([&] { ret = BeginPresentLibretro(bb_idx); }, 0, 2);
			return ret;
		}
		PresentResult ret = PresentResult::FrameSkipped;
		RunOnGLThread([&] { ret = BeginPresent(frame_skip); }, 0, 2);
		return ret;
	}

	// Libretro: run a REAL present, just aimed at a backbuffer texture instead
	// of the window, so the whole normal path (aspect-correct PresentRect, TV
	// shaders, the ImGui OSD in EndPresent) works unchanged. EndPresent then
	// publishes the finished texture for retro_run to blit.
	if (GLLibretro::Active)
		return BeginPresentLibretro(m_libretro_bb_idx);

	if (m_window_info.type == WindowInfo::Type::Surfaceless)
		return PresentResult::FrameSkipped;

	// Get the pipeline statistics for this frame before postprocessing.
	if (m_gpu_pipeline_statistics_enabled)
		PopPipelineStatisticsQuery();

	const GSVector2i size = GetWindowSize();

	OMSetFBO(0);
	OMSetColorMaskState();

	glDisable(GL_SCISSOR_TEST);
	glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
	glClear(GL_COLOR_BUFFER_BIT);
	glEnable(GL_SCISSOR_TEST);

	SetViewport(size);
	SetScissor(GSVector4i::loadh(size));

	return PresentResult::OK;
}

void GSDeviceOGL::EndPresentLibretro(u32 bb_idx, u64 end_id, bool render_imgui, bool imgui_already_rendered)
{
	const u64 t0 = Armee2GLProfileEnabled() ? Armee2GLThreadNs() : 0;
	if (render_imgui)
		RenderImGui(imgui_already_rendered);

	if (m_gpu_timing_enabled)
		PopTimestampQuery();

	// The frontend reads the texture from its own context, on its own
	// thread, so ordering has to be spelled out: a fence it can wait on,
	// and a flush, without which the fence may never be submitted and the
	// wait never completes.
	GSTextureOGL* bb = m_libretro_bb[bb_idx].get();
	if (bb)
	{
		GLLibretro::Frame frame;
		frame.texture = bb->GetID();
		frame.width = static_cast<u32>(bb->GetWidth());
		frame.height = static_cast<u32>(bb->GetHeight());
		FlushPendingStreamBuffers();
		frame.fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
		glFlush();

		GLLibretro::PublishFrame(frame);
	}

	if (m_gpu_timing_enabled)
		KickTimestampQuery();

	if (m_gpu_pipeline_statistics_enabled)
		KickPipelineStatisticsQuery();

	m_libretro_end_completed.store(end_id, std::memory_order_release);
	std::atomic_thread_fence(std::memory_order_seq_cst);
	if (m_libretro_end_waiting.load(std::memory_order_acquire))
	{
		std::lock_guard<std::mutex> lk(m_libretro_end_mtx);
		m_libretro_end_cv.notify_one();
	}

	if (t0)
	{
		s_prof_pres_ns += Armee2GLThreadNs() - t0;
		s_prof_pres_cnt++;
		Armee2GLProfFlush();
	}
}

void GSDeviceOGL::EndPresentLibretroAsync(u32 bb_idx, u64 end_id, u32 snap_idx)
{
	const u64 t0 = Armee2GLProfileEnabled() ? Armee2GLThreadNs() : 0;
	const AsyncImGuiSnapshot& snap = m_imgui_snap[snap_idx];
	if (snap.valid)
		RenderImGuiSnapshot(snap);

	GSTextureOGL* bb = m_libretro_bb[bb_idx].get();
	if (bb)
	{
		GLLibretro::Frame frame;
		frame.texture = bb->GetID();
		frame.width = static_cast<u32>(bb->GetWidth());
		frame.height = static_cast<u32>(bb->GetHeight());
		FlushPendingStreamBuffers();
		frame.fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
		glFlush();

		GLLibretro::PublishFrame(frame);
	}

	m_libretro_end_completed.store(end_id, std::memory_order_release);
	std::atomic_thread_fence(std::memory_order_seq_cst);
	if (m_libretro_end_waiting.load(std::memory_order_acquire))
	{
		std::lock_guard<std::mutex> lk(m_libretro_end_mtx);
		m_libretro_end_cv.notify_one();
	}

	if (t0)
	{
		s_prof_pres_ns += Armee2GLThreadNs() - t0;
		s_prof_pres_cnt++;
		Armee2GLProfFlush();
	}
}

void GSDeviceOGL::EndPresent()
{
	if (ShouldDispatchGL())
	{
		if (GLLibretro::Active)
		{
			const u32 bb_idx = m_libretro_bb_idx;
			m_libretro_bb_idx = (m_libretro_bb_idx + 1) % kLibretroBackbuffers;
			const u64 end_id = ++m_libretro_end_submitted;
			if (!m_gpu_timing_enabled && !m_gpu_pipeline_statistics_enabled)
			{
				static_assert(sizeof(AsyncImGuiVert) == sizeof(ImDrawVert) && sizeof(u16) == sizeof(ImDrawIdx));
				ImGui::Render();
				const ImDrawData* draw_data = ImGui::GetDrawData();
				bool has_callback = false;
				if (draw_data && draw_data->CmdLists.Size > 0)
				{
					for (int n = 0; n < draw_data->CmdLists.Size && !has_callback; n++)
					{
						const ImDrawList* cl = draw_data->CmdLists[n];
						for (int i = 0; i < cl->CmdBuffer.Size; i++)
						{
							if (cl->CmdBuffer[i].UserCallback)
							{
								has_callback = true;
								break;
							}
						}
					}
				}
				if (!has_callback)
				{
					// Wait on end_id - 1 so at most 1 frame is queued ahead in kGLCmdRingSize=1024
					// (prevents GS busy-spinning on ring full while keeping 2-frame backbuffer safety).
					if (end_id > 1)
						WaitForLibretroPresent(end_id - 1);
					const u32 snap_idx = static_cast<u32>(end_id & 1u);
					AsyncImGuiSnapshot& snap = m_imgui_snap[snap_idx];
					if (draw_data && draw_data->CmdLists.Size > 0)
					{
						UpdateImGuiTextures();
						snap.lists.resize(static_cast<size_t>(draw_data->CmdLists.Size));
						for (int n = 0; n < draw_data->CmdLists.Size; n++)
						{
							const ImDrawList* src = draw_data->CmdLists[n];
							AsyncImGuiList& dst = snap.lists[static_cast<size_t>(n)];
							dst.vtx.resize(static_cast<size_t>(src->VtxBuffer.Size));
							if (src->VtxBuffer.Size > 0)
								std::memcpy(dst.vtx.data(), src->VtxBuffer.Data, static_cast<size_t>(src->VtxBuffer.Size) * sizeof(AsyncImGuiVert));
							dst.idx.resize(static_cast<size_t>(src->IdxBuffer.Size));
							if (src->IdxBuffer.Size > 0)
								std::memcpy(dst.idx.data(), src->IdxBuffer.Data, static_cast<size_t>(src->IdxBuffer.Size) * sizeof(u16));
							dst.cmds.resize(static_cast<size_t>(src->CmdBuffer.Size));
							for (int i = 0; i < src->CmdBuffer.Size; i++)
							{
								const ImDrawCmd& sc = src->CmdBuffer[i];
								AsyncImGuiCmd& dc = dst.cmds[static_cast<size_t>(i)];
								dc.clip_rect[0] = sc.ClipRect.x;
								dc.clip_rect[1] = sc.ClipRect.y;
								dc.clip_rect[2] = sc.ClipRect.z;
								dc.clip_rect[3] = sc.ClipRect.w;
								dc.texture_id = static_cast<GLuint>(sc.GetTexID());
								dc.elem_count = static_cast<u32>(sc.ElemCount);
								dc.idx_offset = static_cast<u32>(sc.IdxOffset);
								dc.vtx_offset = static_cast<u32>(sc.VtxOffset);
							}
						}
						snap.width = static_cast<float>(m_window_info.surface_width);
						snap.height = static_cast<float>(m_window_info.surface_height);
						snap.valid = true;
					}
					else
					{
						snap.valid = false;
					}
					{
						u64 head;
						GLCmdSlot& slot = AcquireGLSlot(head);
						slot.kind = GLCmdSlot::Kind::EndPresentAsync;
						slot.end_present = {bb_idx, snap_idx, end_id};
						PublishGLSlot(head);
					}
					return;
				}
				RunOnGLThread([this, bb_idx, end_id] { EndPresentLibretro(bb_idx, end_id, true, true); }, 0, 3);
				return;
			}
			RunOnGLThread([this, bb_idx, end_id] { EndPresentLibretro(bb_idx, end_id, true, false); }, 0, 4);
			return;
		}
		RunOnGLThread([&] { EndPresent(); }, 0, 5);
		return;
	}
	if (GLLibretro::Active)
	{
		const u32 bb_idx = m_libretro_bb_idx;
		m_libretro_bb_idx = (m_libretro_bb_idx + 1) % kLibretroBackbuffers;
		const u64 end_id = ++m_libretro_end_submitted;
		EndPresentLibretro(bb_idx, end_id, true, false);
		return;
	}

	const u64 t0 = Armee2GLProfileEnabled() ? Armee2GLThreadNs() : 0;
	RenderImGui();

	if (m_gpu_timing_enabled)
		PopTimestampQuery();

	m_gl_context->SwapBuffers();

	if (m_gpu_timing_enabled)
		KickTimestampQuery();

	if (m_gpu_pipeline_statistics_enabled)
		KickPipelineStatisticsQuery();

	if (t0)
	{
		s_prof_pres_ns += Armee2GLThreadNs() - t0;
		s_prof_pres_cnt++;
		Armee2GLProfFlush();
	}
}

void GSDeviceOGL::CreateTimestampQueries()
{
	glGenQueries(static_cast<u32>(m_timestamp_queries.size()), m_timestamp_queries.data());
	KickTimestampQuery();
}

void GSDeviceOGL::DestroyTimestampQueries()
{
	if (m_timestamp_queries[0] == 0)
		return;

	if (m_timestamp_query_started)
		glEndQuery(GL_TIME_ELAPSED);

	glDeleteQueries(static_cast<u32>(m_timestamp_queries.size()), m_timestamp_queries.data());
	m_timestamp_queries.fill(0);
	m_read_timestamp_query = 0;
	m_write_timestamp_query = 0;
	m_waiting_timestamp_queries = 0;
	m_timestamp_query_started = false;
}

void GSDeviceOGL::PopTimestampQuery()
{
	while (m_waiting_timestamp_queries > 0)
	{
		GLint available = 0;
		glGetQueryObjectiv(m_timestamp_queries[m_read_timestamp_query], GL_QUERY_RESULT_AVAILABLE, &available);

		if (!available)
			break;

		u64 result = 0;
		glGetQueryObjectui64v(m_timestamp_queries[m_read_timestamp_query], GL_QUERY_RESULT, &result);
		m_accumulated_gpu_time += static_cast<float>(static_cast<double>(result) / 1000000.0);
		m_read_timestamp_query = (m_read_timestamp_query + 1) % NUM_TIMESTAMP_QUERIES;
		m_waiting_timestamp_queries--;
	}

	if (m_timestamp_query_started)
	{
		glEndQuery(GL_TIME_ELAPSED);

		m_write_timestamp_query = (m_write_timestamp_query + 1) % NUM_TIMESTAMP_QUERIES;
		m_timestamp_query_started = false;
		m_waiting_timestamp_queries++;
	}
}

void GSDeviceOGL::KickTimestampQuery()
{
	if (m_timestamp_query_started || m_waiting_timestamp_queries == NUM_TIMESTAMP_QUERIES)
		return;

	glBeginQuery(GL_TIME_ELAPSED, m_timestamp_queries[m_write_timestamp_query]);
	m_timestamp_query_started = true;
}

bool GSDeviceOGL::SetGPUTimingEnabled(bool enabled)
{
	// ES has neither glGetQueryObjectiv nor glGetQueryObjectui64v; reading a
	// timestamp query there needs EXT_disjoint_timer_query and its u32 entry
	// point. Not wired up, so GPU timing is simply unavailable on ES rather
	// than calling through a null pointer once a frame.
	if (enabled && m_is_gles)
		return false;

	if (m_gpu_timing_enabled == enabled)
		return true;

	m_gpu_timing_enabled = enabled;
	if (m_gpu_timing_enabled)
		CreateTimestampQueries();
	else
		DestroyTimestampQueries();

	return true;
}

float GSDeviceOGL::GetAndResetAccumulatedGPUTime()
{
	const float value = m_accumulated_gpu_time;
	m_accumulated_gpu_time = 0.0f;
	return value;
}

void GSDeviceOGL::PopPipelineStatisticsQuery()
{
	while (m_waiting_pipeline_statistics_queries > 0)
	{
		GLint available[2] = {};
		glGetQueryObjectiv(m_pipeline_statistics_queries[m_read_pipeline_statistics_query][0], GL_QUERY_RESULT_AVAILABLE, &available[0]);
		glGetQueryObjectiv(m_pipeline_statistics_queries[m_read_pipeline_statistics_query][1], GL_QUERY_RESULT_AVAILABLE, &available[1]);

		if (!(available[0] && available[1]))
			break;

		GPUPipelineStatistics stats = {};
		glGetQueryObjectui64v(m_pipeline_statistics_queries[m_read_pipeline_statistics_query][0], GL_QUERY_RESULT, &stats.vs_invocations);
		glGetQueryObjectui64v(m_pipeline_statistics_queries[m_read_pipeline_statistics_query][1], GL_QUERY_RESULT, &stats.ps_invocations);
		m_accumulated_gpu_pipeline_statistics.vs_invocations += stats.vs_invocations;
		m_accumulated_gpu_pipeline_statistics.ps_invocations += stats.ps_invocations;
		m_read_pipeline_statistics_query = (m_read_pipeline_statistics_query + 1) % NUM_PIPELINE_STATISTICS_QUERIES;
		m_waiting_pipeline_statistics_queries--;
	}

	if (m_pipeline_statistics_query_started)
	{
		glEndQuery(GL_VERTEX_SHADER_INVOCATIONS_ARB);
		glEndQuery(GL_FRAGMENT_SHADER_INVOCATIONS_ARB);

		m_write_pipeline_statistics_query = (m_write_pipeline_statistics_query + 1) % NUM_TIMESTAMP_QUERIES;
		m_pipeline_statistics_query_started = false;
		m_waiting_pipeline_statistics_queries++;
	}
}

void GSDeviceOGL::KickPipelineStatisticsQuery()
{
	if (m_pipeline_statistics_query_started || m_waiting_pipeline_statistics_queries == NUM_PIPELINE_STATISTICS_QUERIES)
		return;

	glBeginQuery(GL_VERTEX_SHADER_INVOCATIONS_ARB, m_pipeline_statistics_queries[m_write_pipeline_statistics_query][0]);
	glBeginQuery(GL_FRAGMENT_SHADER_INVOCATIONS_ARB, m_pipeline_statistics_queries[m_write_pipeline_statistics_query][1]);
	m_pipeline_statistics_query_started = true;
}

void GSDeviceOGL::CreatePipelineStatisticsQueries()
{
	for (int i = 0; i < NUM_PIPELINE_STATISTICS_QUERIES; i++)
	{
		glGenQueries(2, m_pipeline_statistics_queries[i].data());
	}
	KickPipelineStatisticsQuery();
}

void GSDeviceOGL::DestroyPipelineStatisticsQueries()
{
	if (m_pipeline_statistics_queries[0][0] == 0)
		return;

	if (m_pipeline_statistics_query_started)
	{
		glEndQuery(GL_VERTEX_SHADER_INVOCATIONS_ARB);
		glEndQuery(GL_FRAGMENT_SHADER_INVOCATIONS_ARB);
	}

	for (size_t i = 0; i < m_pipeline_statistics_queries.size(); i++)
	{
		glDeleteQueries(2, m_pipeline_statistics_queries[i].data());
		m_pipeline_statistics_queries[i].fill(0);
	}
	m_read_pipeline_statistics_query = 0;
	m_write_pipeline_statistics_query = 0;
	m_waiting_pipeline_statistics_queries = 0;
	m_pipeline_statistics_query_started = false;
}

GPUPipelineStatistics GSDeviceOGL::GetAndResetAccumulatedGPUPipelineStatistics()
{
	GPUPipelineStatistics stats = m_accumulated_gpu_pipeline_statistics;
	m_accumulated_gpu_pipeline_statistics = {};
	return stats;
}

bool GSDeviceOGL::SetGPUPipelineStatisticsEnabled(bool enabled)
{
	if (m_gpu_pipeline_statistics_enabled == enabled)
		return true;

	// Same reason as SetGPUTimingEnabled: the result readers do not exist on ES.
	m_gpu_pipeline_statistics_enabled = enabled && m_gpu_pipeline_statistics_supported && !m_is_gles;

	if (m_gpu_pipeline_statistics_enabled)
		CreatePipelineStatisticsQueries();
	else
		DestroyPipelineStatisticsQueries();

	return (enabled == m_gpu_pipeline_statistics_enabled);
}

void GSDeviceOGL::FlushPendingStreamBuffers()
{
	m_pending_flush_draws = 0;
	if (m_vertex_stream_buffer)
		m_vertex_stream_buffer->FlushPending();
	if (m_index_stream_buffer && m_index_stream_buffer->HasPendingFlush())
	{
		// GL_ELEMENT_ARRAY_BUFFER is part of the currently bound VAO's state.
		// Never clobber m_expand_vao / m_dummy_vao / m_imgui.vao when flushing m_index_stream_buffer!
		const GLuint prev_vao = GLState::vao;
		if (prev_vao != m_vao)
			glBindVertexArray(m_vao);
		m_index_stream_buffer->FlushPending();
		if (prev_vao != m_vao)
			glBindVertexArray(prev_vao);
	}
	if (m_expand_index_stream_buffer)
		m_expand_index_stream_buffer->FlushPending();
	if (m_uniform_stream_buffer)
		m_uniform_stream_buffer->FlushPending();
	ServiceDirectRing(m_gs_vb, 0, false);
	ServiceDirectRing(m_gs_ib, m_gs_vao, false);
}

void GSDeviceOGL::DrawPrimitive()
{
	if (++m_pending_flush_draws >= m_flush_batch_draws)
		FlushPendingStreamBuffers();
	else if (!g_armee2_gl_batch_flush.load(std::memory_order_relaxed)) [[unlikely]]
	{
		if (m_vertex_stream_buffer && m_vertex_stream_buffer->HasPendingFlush())
			m_vertex_stream_buffer->FlushPending();
		if (m_uniform_stream_buffer && m_uniform_stream_buffer->HasPendingFlush())
			m_uniform_stream_buffer->FlushPending();
	}
	g_perfmon.Put(GSPerfMon::DrawCalls, 1);
	glDrawArrays(m_draw_topology, m_vertex.start, m_vertex.count);
}

void GSDeviceOGL::DrawIndexedPrimitive()
{
	DrawIndexedPrimitive(0, m_index.count);
}

void GSDeviceOGL::DrawIndexedPrimitive(int offset, int count)
{
	if (++m_pending_flush_draws >= m_flush_batch_draws)
		FlushPendingStreamBuffers();
	else if (!g_armee2_gl_batch_flush.load(std::memory_order_relaxed)) [[unlikely]]
	{
		if (m_cur_gl_slot && m_cur_gl_slot->direct_vb_ib)
		{
			FlushDirectRing(m_gs_vb, 0);
			FlushDirectRing(m_gs_ib, m_gs_vao);
		}
		else
		{
			if (m_vertex_stream_buffer && m_vertex_stream_buffer->HasPendingFlush())
				m_vertex_stream_buffer->FlushPending();
			if (m_index_stream_buffer && m_index_stream_buffer->HasPendingFlush())
			{
				const GLuint prev_vao = GLState::vao;
				if (prev_vao != m_vao)
					glBindVertexArray(m_vao);
				m_index_stream_buffer->FlushPending();
				if (prev_vao != m_vao)
					glBindVertexArray(prev_vao);
			}
		}
		if (m_uniform_stream_buffer && m_uniform_stream_buffer->HasPendingFlush())
			m_uniform_stream_buffer->FlushPending();
	}
	g_perfmon.Put(GSPerfMon::DrawCalls, 1);
	glDrawElementsBaseVertex(m_draw_topology, count, GL_UNSIGNED_SHORT,
		reinterpret_cast<void*>((static_cast<u32>(m_index.start) + static_cast<u32>(offset)) * sizeof(u16)),
		static_cast<GLint>(m_vertex.start));
}

void GSDeviceOGL::DrawIndexedPrimitiveVSExpand(int offset, int count, bool vs_indexing, int vs_indexing_expansion)
{
	g_perfmon.Put(GSPerfMon::DrawCalls, 1);
	if (vs_indexing)
	{
		VSSetPushConstants(m_vertex.start, m_index.start + offset);
		if (++m_pending_flush_draws >= m_flush_batch_draws)
			FlushPendingStreamBuffers();
		glDrawArrays(m_draw_topology, 0, count * vs_indexing_expansion);
	}
	else
	{
		VSSetPushConstants(m_vertex.start);
		if (++m_pending_flush_draws >= m_flush_batch_draws)
			FlushPendingStreamBuffers();
		glDrawElementsBaseVertex(m_draw_topology, count, GL_UNSIGNED_SHORT,
			reinterpret_cast<void*>((static_cast<u32>(m_index.start) + static_cast<u32>(offset)) * sizeof(u16)), 0);
	}
}

void GSDeviceOGL::Draw(const GSHWDrawConfig& config, int offset, int count)
{
	if (config.vs.expand != GSHWDrawConfig::VSExpand::None)
	{
		const bool vs_indexing = config.vs.UseVSExpandIndexBuffer();
		const u32 vs_indexing_expansion = GetExpansionFactor(config.vs.expand);
		DrawIndexedPrimitiveVSExpand(offset, count, vs_indexing, vs_indexing_expansion);
	}
	else
	{
		DrawIndexedPrimitive(offset, count);
	}
}

void GSDeviceOGL::Draw(const GSHWDrawConfig& config)
{
	Draw(config, 0, m_index.count);
}

void GSDeviceOGL::ClearRenderTargetNow(GSTexture* t, u32 c)
{
	GSTextureOGL* T = static_cast<GSTextureOGL*>(t);
	if (!T || !T->IsRenderTarget())
		return;

	glBindFramebuffer(GL_DRAW_FRAMEBUFFER, m_fbo_write);
	glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, T->GetID(), 0);
	glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER,
		m_features.framebuffer_fetch ? GL_DEPTH_ATTACHMENT : GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, 0, 0);

	glDisable(GL_SCISSOR_TEST);
	const u32 old_color_mask = GLState::wrgba;
	OMSetColorMaskState();
	const GSVector4 cv = GSVector4::unorm8(c);
	if (T->IsIntegerFormat())
	{
		const u32 vu[4] = {c & 0xFFu, (c >> 8) & 0xFFu, (c >> 16) & 0xFFu, (c >> 24) & 0xFFu};
		const s32 vi[4] = {static_cast<s32>(vu[0]), static_cast<s32>(vu[1]), static_cast<s32>(vu[2]), static_cast<s32>(vu[3])};
		if (T->IsUnsignedFormat())
			glClearBufferuiv(GL_COLOR, 0, vu);
		else
			glClearBufferiv(GL_COLOR, 0, vi);
	}
	else
	{
		glClearBufferfv(GL_COLOR, 0, cv.v);
	}
	OMSetColorMaskState(OMColorMaskSelector(old_color_mask));
	glEnable(GL_SCISSOR_TEST);

	glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, 0, 0);
	glBindFramebuffer(GL_DRAW_FRAMEBUFFER, GLState::fbo);
}

void GSDeviceOGL::CommitClear(GSTexture* t, bool use_write_fbo)
{
	if (m_gl_worker_enabled)
		return;
	GSTextureOGL* T = static_cast<GSTextureOGL*>(t);
	if (!T->IsRenderTargetOrDepthStencil() || T->GetState() == GSTexture::State::Dirty)
		return;

	if (use_write_fbo)
	{
		glBindFramebuffer(GL_DRAW_FRAMEBUFFER, m_fbo_write);
		glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
			t->IsRenderTarget() ? static_cast<GSTextureOGL*>(t)->GetID() : 0, 0);
		glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, m_features.framebuffer_fetch ? GL_DEPTH_ATTACHMENT : GL_DEPTH_STENCIL_ATTACHMENT,
			GL_TEXTURE_2D, t->IsDepthStencil() ? static_cast<GSTextureOGL*>(t)->GetID() : 0, 0);
	}
	else
	{
		OMSetFBO(m_fbo);
		m_current_rt_fbo = m_fbo;
		if (T->IsDepthStencil())
		{
			if (GLState::current_rt && GLState::current_rt->GetSize() != T->GetSize())
				OMAttachRt(nullptr);
			OMAttachDs(T);
		}
		else
		{
			if (GLState::current_ds && GLState::current_ds->GetSize() != T->GetSize())
				OMAttachDs(nullptr);
			OMAttachRt(T);
		}
	}

	if (T->GetState() == GSTexture::State::Invalidated)
	{
		// Core in GL 4.3 and in GL ES 3.0 alike; the desktop-only gate used to skip
		// every ES device, turning each "this content is dead" hint into a real
		// store on exactly the tilers that need it most.
		if (GLAD_GL_VERSION_4_3 || m_is_gles)
		{
			if (T->IsDepthStencil())
			{
				const GLenum attachments[] = {GL_DEPTH_STENCIL_ATTACHMENT};
				glInvalidateFramebuffer(GL_DRAW_FRAMEBUFFER, std::size(attachments), attachments);
			}
			else
			{
				const GLenum attachments[] = {GL_COLOR_ATTACHMENT0};
				glInvalidateFramebuffer(GL_DRAW_FRAMEBUFFER, std::size(attachments), attachments);
			}
		}
	}
	else
	{
		glDisable(GL_SCISSOR_TEST);

		if (T->IsDepthStencil())
		{
			const float d = T->GetClearDepth();
			if (GLState::depth_mask)
			{
				glClearBufferfv(GL_DEPTH, 0, &d);
			}
			else
			{
				glDepthMask(true);
				glClearBufferfv(GL_DEPTH, 0, &d);
				glDepthMask(false);
			}
		}
		else
		{
			const u32 old_color_mask = GLState::wrgba;
			OMSetColorMaskState();

			const GSVector4 c_unorm = T->GetClearForFormat();

			if (T->IsIntegerFormat())
			{
				if (T->IsUnsignedFormat())
					glClearBufferuiv(GL_COLOR, 0, c_unorm.U32);
				else
					glClearBufferiv(GL_COLOR, 0, c_unorm.I32);
			}
			else
			{
				glClearBufferfv(GL_COLOR, 0, c_unorm.v);
			}

			OMSetColorMaskState(OMColorMaskSelector(old_color_mask));
		}

		glEnable(GL_SCISSOR_TEST);
	}

	T->SetState(GSTexture::State::Dirty);

	if (use_write_fbo)
	{
		glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER,
			t->IsRenderTarget() ?
				GL_COLOR_ATTACHMENT0 :
				(m_features.framebuffer_fetch ? GL_DEPTH_ATTACHMENT : GL_DEPTH_STENCIL_ATTACHMENT),
			GL_TEXTURE_2D, 0, 0);
		glBindFramebuffer(GL_DRAW_FRAMEBUFFER, GLState::fbo);
	}
}

std::unique_ptr<GSDownloadTexture> GSDeviceOGL::CreateDownloadTexture(u32 width, u32 height, GSTexture::Format format)
{
	return GSDownloadTextureOGL::Create(width, height, format);
}

GLuint GSDeviceOGL::CreateSampler(PSSamplerSelector sel)
{
	GL_PUSH("Create Sampler");

	GLuint sampler;
	glCreateSamplers(1, &sampler);

	glSamplerParameteri(sampler, GL_TEXTURE_MAG_FILTER, sel.IsMagFilterLinear() ? GL_LINEAR : GL_NEAREST);
	if (!sel.UseMipmapFiltering())
	{
		glSamplerParameteri(sampler, GL_TEXTURE_MIN_FILTER, sel.IsMinFilterLinear() ? GL_LINEAR : GL_NEAREST);
	}
	else
	{
		if (sel.IsMipFilterLinear())
			glSamplerParameteri(sampler, GL_TEXTURE_MIN_FILTER, sel.IsMinFilterLinear() ? GL_LINEAR_MIPMAP_LINEAR : GL_NEAREST_MIPMAP_LINEAR);
		else
			glSamplerParameteri(sampler, GL_TEXTURE_MIN_FILTER, sel.IsMinFilterLinear() ? GL_LINEAR_MIPMAP_NEAREST : GL_NEAREST_MIPMAP_NEAREST);
	}

	glSamplerParameterf(sampler, GL_TEXTURE_MIN_LOD, -1000.0f);
	glSamplerParameterf(sampler, GL_TEXTURE_MAX_LOD, sel.lodclamp ? 0.25f : 1000.0f);

	if (sel.tau)
		glSamplerParameteri(sampler, GL_TEXTURE_WRAP_S, GL_REPEAT);
	else
		glSamplerParameteri(sampler, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	if (sel.tav)
		glSamplerParameteri(sampler, GL_TEXTURE_WRAP_T, GL_REPEAT);
	else
		glSamplerParameteri(sampler, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

	glSamplerParameteri(sampler, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);

	return sampler;
}

GLuint GSDeviceOGL::GetSamplerID(PSSamplerSelector ssel)
{
	return m_ps_ss[ssel.key];
}

GSDepthStencilOGL* GSDeviceOGL::CreateDepthStencil(OMDepthStencilSelector dssel)
{
	GSDepthStencilOGL* dss = new GSDepthStencilOGL();

	if (dssel.date)
	{
		dss->EnableStencil();
		if (dssel.date_one)
			dss->SetStencil(GL_EQUAL, GL_ZERO);
		else
			dss->SetStencil(GL_EQUAL, GL_KEEP);
	}

	if (dssel.ztst != ZTST_ALWAYS || dssel.zwe)
	{
		static const GLenum ztst[] =
		{
			GL_NEVER,
			GL_ALWAYS,
			GL_GEQUAL,
			GL_GREATER
		};
		dss->EnableDepth();
		dss->SetDepth(ztst[dssel.ztst], dssel.zwe);
	}

	return dss;
}

GSTexture* GSDeviceOGL::InitPrimDateTexture(GSTexture* rt, const GSVector4i& area, SetDATM datm)
{
	const GSVector2i& rtsize = rt->GetSize();

	GSTexture* tex = CreateRenderTarget(rtsize.x, rtsize.y, GSTexture::Format::PrimID, false);
	if (!tex)
		return nullptr;

	GL_PUSH("PrimID Destination Alpha Clear");
	DoStretchRect(rt, GSVector4(area) / GSVector4(rtsize).xyxy(), tex, GSVector4(area), m_date.primid_ps[static_cast<u8>(datm)], Nearest);
	return tex;
}

std::string GSDeviceOGL::GetShaderSource(const std::string_view entry, GLenum type, const std::string_view glsl_h_code, const std::string_view macro_sel)
{
	std::string src = GenGlslHeader(entry, type, macro_sel);
	src += glsl_h_code;
	return src;
}

std::string GSDeviceOGL::GenGlslHeader(const std::string_view entry, GLenum type, const std::string_view macro)
{
	std::string header;

	if (m_is_gles)
	{
		header = GLAD_GL_ES_VERSION_3_2 ? "#version 320 es\n" : "#version 310 es\n";

		// Vertex/fragment interface blocks (out/in SHADER {}) are core only in
		// GLSL ES 3.20. On an ES 3.1 context they have to be asked for, or every
		// TFX shader fails to compile and there is no valid program left to bind.
		if (!GLAD_GL_ES_VERSION_3_2)
		{
			if (GLAD_GL_EXT_shader_io_blocks)
				header += "#extension GL_EXT_shader_io_blocks : enable\n";
			else if (GLAD_GL_OES_shader_io_blocks)
				header += "#extension GL_OES_shader_io_blocks : enable\n";
		}

		if (GLAD_GL_EXT_blend_func_extended)
			header += "#extension GL_EXT_blend_func_extended : require\n";
		else if (GLAD_GL_ARB_blend_func_extended)
			header += "#extension GL_ARB_blend_func_extended : require\n";

		if (m_features.framebuffer_fetch && GLAD_GL_EXT_shader_framebuffer_fetch)
			header += "#extension GL_EXT_shader_framebuffer_fetch : require\n";

		// ES has no default precision for these, and no shader compiles without one.
		header += "precision highp float;\n";
		header += "precision highp int;\n";
		header += "precision highp sampler2D;\n";
		if (GLAD_GL_ES_VERSION_3_1)
			header += "precision highp sampler2DMS;\n";
		if (GLAD_GL_ES_VERSION_3_2)
			header += "precision highp usamplerBuffer;\n";

		const bool use_fp16 = g_armee2_fp16.load(std::memory_order_relaxed);
		header += use_fp16 ? "#define ARMEE2_FP16 1\n#define P_COL mediump\n" : "#define ARMEE2_FP16 0\n#define P_COL\n";

		if (!m_dual_source_blend)
			header += "#define DISABLE_DUAL_SOURCE\n";
	}
	// Intel's GL driver doesn't like the readonly qualifier with 3.3 GLSL.
	else if (GLAD_GL_VERSION_4_3)
	{
		header = "#version 430 core\n#define ARMEE2_FP16 0\n#define P_COL\n";
	}
	else if (GLAD_GL_VERSION_4_2)
	{
		header = "#version 420 core\n#define ARMEE2_FP16 0\n#define P_COL\n";
	}
	else
	{
		header = "#version 330 core\n#define ARMEE2_FP16 0\n#define P_COL\n";
		header += "#extension GL_ARB_shading_language_420pack : require\n";
	}

	if (!m_is_gles && m_features.vs_expand && !GLAD_GL_VERSION_4_3)
		header += "#extension GL_ARB_shader_storage_buffer_object: require\n";

	if (!m_is_gles && m_features.framebuffer_fetch && GLAD_GL_EXT_shader_framebuffer_fetch)
		header += "#extension GL_EXT_shader_framebuffer_fetch : require\n";

	if (m_features.framebuffer_fetch)
		header += "#define HAS_FRAMEBUFFER_FETCH 1\n";
	else
		header += "#define HAS_FRAMEBUFFER_FETCH 0\n";

	// Which spelling of framebuffer fetch the shaders may use, and whether the
	// Mali-specific workarounds apply. There is no Mali driver profiling here,
	// so that one is always off and the guarded hunks compile out.
	header += fmt::format(
		"#define HAS_EXT_SHADER_FRAMEBUFFER_FETCH {}\n", GLAD_GL_EXT_shader_framebuffer_fetch ? 1 : 0);
	header += fmt::format(
		"#define HAS_ARM_SHADER_FRAMEBUFFER_FETCH {}\n", GLAD_GL_ARM_shader_framebuffer_fetch ? 1 : 0);
	header += "#define GPU_PROFILE_MALI 0\n";

	// Desktop GLSL substitutes 0 for a macro that appears in an #if and was
	// never defined; GLSL ES calls that an error and refuses the shader. So
	// every name the .glsl files test has to exist, even the ones that are
	// always off here: features this tree does not carry (the ARM depth and
	// pixel-local-storage fetches, and the in-shader SRC1 blend path that
	// stands in for dual-source blending), plus VS_TME, which upstream PCSX2
	// leaves undefined too and has therefore always meant 0.
	header += "#define HAS_ARM_DEPTH_FETCH 0\n";
	header += "#define HAS_EXT_SHADER_PIXEL_LOCAL_STORAGE 0\n";
	header += "#define PS_BLEND_FACTOR_IN_ALPHA 0\n";
	header += "#define VS_TME 0\n";

	if (GLAD_GL_VERSION_4_2 || GLAD_GL_ARB_conservative_depth || GLAD_GL_AMD_conservative_depth)
	{
		if (!GLAD_GL_VERSION_4_2 && GLAD_GL_ARB_conservative_depth)
		{
			header += "#extension GL_ARB_conservative_depth : enable\n";
		}
		else if (!GLAD_GL_VERSION_4_2 && GLAD_GL_AMD_conservative_depth)
		{
			header += "#extension GL_AMD_conservative_depth : enable\n";
		}

		header += "#define PS_HAS_CONSERVATIVE_DEPTH 1\n";
	}
	else
	{
		header += "#define PS_HAS_CONSERVATIVE_DEPTH 0\n";
	}

	if (!m_features.texture_barrier && !m_features.multidraw_fb_copy)
	{
		header += "#define DEPTH_FEEDBACK_SUPPORT 0\n"; // None
	}
	else if (m_features.depth_feedback)
	{
		header += "#define DEPTH_FEEDBACK_SUPPORT 1\n"; // Depth
	}
	else
	{
		header += "#define DEPTH_FEEDBACK_SUPPORT 2\n"; // Depth as RT
	}

	// Must agree with the glClipControl call in Create(): core 4.5 or desktop
	// ARB, or ES with EXT. When none is there the shaders remap z into [-1,1].
	if (GLAD_GL_VERSION_4_5 || GLAD_GL_ARB_clip_control || (m_is_gles && GLAD_GL_EXT_clip_control))
		header += "#define HAS_CLIP_CONTROL 1\n";
	else
		header += "#define HAS_CLIP_CONTROL 0\n";

	if (!GLAD_GL_VERSION_4_2 && GLAD_GL_ARB_shading_language_packing)
	{
		header += "#extension GL_ARB_shading_language_packing : require\n";
	}

	// Allow to puts several shader in 1 files
	switch (type)
	{
		case GL_VERTEX_SHADER:
			header += "#define VERTEX_SHADER 1\n";
			break;
		case GL_GEOMETRY_SHADER:
			header += "#define GEOMETRY_SHADER 1\n";
			break;
		case GL_FRAGMENT_SHADER:
			header += "#define FRAGMENT_SHADER 1\n";
			break;
		default:
			pxAssert(0);
	}

	// Don't remove this, the recursive macro breaks some Intel drivers.
	if (entry != "main")
	{
		// Select the entry point ie the main function
		header += "#define ";
		header += entry;
		header += " main\n";
	}

	header += macro;

	// The three switches below come from ARMSX2's mobile driver-bug database,
	// which this tree does not carry; with them off these are the plain
	// expressions the shaders used to spell inline. They exist as functions so
	// the .glsl call sites are identical in both trees, which is what lets the
	// GLES-aware shaders be taken across unmodified.
	header += "#define DRIVER_REWRITE_BOOLEAN_NEGATION 0\n";
	header += "#define DRIVER_SCALARIZE_VECTOR_BITWISE_AND 0\n";
	header += "#define DRIVER_STORE_BITWISE_NEGATION_IN_TEMPORARY 0\n";

	// Emitted last, after every #extension directive above: GLSL requires those
	// to precede any non-preprocessor token, and these are real definitions.
	header += R"(
bool gpu_boolean_not(bool value)
{
#if DRIVER_REWRITE_BOOLEAN_NEGATION
	return value == false;
#else
	return !value;
#endif
}

uvec2 gpu_bitwise_and(uvec2 a, uvec2 b)
{
#if DRIVER_SCALARIZE_VECTOR_BITWISE_AND
	return uvec2(a.x & b.x, a.y & b.y);
#else
	return a & b;
#endif
}

uvec3 gpu_bitwise_and(uvec3 a, uvec3 b)
{
#if DRIVER_SCALARIZE_VECTOR_BITWISE_AND
	return uvec3(a.x & b.x, a.y & b.y, a.z & b.z);
#else
	return a & b;
#endif
}

uvec4 gpu_bitwise_and(uvec4 a, uvec4 b)
{
#if DRIVER_SCALARIZE_VECTOR_BITWISE_AND
	return uvec4(a.x & b.x, a.y & b.y, a.z & b.z, a.w & b.w);
#else
	return a & b;
#endif
}

ivec3 gpu_bitwise_and(ivec3 a, ivec3 b)
{
#if DRIVER_SCALARIZE_VECTOR_BITWISE_AND
	return ivec3(a.x & b.x, a.y & b.y, a.z & b.z);
#else
	return a & b;
#endif
}

uvec4 gpu_bitwise_not(uvec4 value)
{
#if DRIVER_STORE_BITWISE_NEGATION_IN_TEMPORARY
	uvec4 result = ~value;
	return result;
#else
	return ~value;
#endif
}
)";

	return header;
}

std::string GSDeviceOGL::GetVSSource(VSSelector sel)
{
	DevCon.WriteLn("GL: Compiling new vertex shader with selector 0x%" PRIX64, sel.key);

	std::string macro = fmt::format("#define VS_FST {}\n", static_cast<u32>(sel.fst))
		+ fmt::format("#define VS_IIP {}\n", static_cast<u32>(sel.iip))
		+ fmt::format("#define VS_POINT_SIZE {}\n", static_cast<u32>(sel.point_size))
		+ fmt::format("#define VS_EXPAND {}\n", static_cast<int>(sel.expand));

	std::string src = GenGlslHeader("vs_main", GL_VERTEX_SHADER, macro);
	src += m_shader_tfx_vgs;
	return src;
}

std::string GSDeviceOGL::GetPSSource(const PSSelector& sel)
{
	DevCon.WriteLn("GL: Compiling new pixel shader with selector 0x%016" PRIX64 "_%016" PRIX64, sel.key_hi, sel.key_lo);

	std::string macro = fmt::format("#define PS_FST {}\n", sel.fst)
		+ fmt::format("#define PS_WMS {}\n", sel.wms)
		+ fmt::format("#define PS_WMT {}\n", sel.wmt)
		+ fmt::format("#define PS_ADJS {}\n", sel.adjs)
		+ fmt::format("#define PS_ADJT {}\n", sel.adjt)
		+ fmt::format("#define PS_AEM_FMT {}\n", sel.aem_fmt)
		+ fmt::format("#define PS_PAL_FMT {}\n", sel.pal_fmt)
		+ fmt::format("#define PS_DST_FMT {}\n", sel.dst_fmt)
		+ fmt::format("#define PS_DEPTH_FMT {}\n", sel.depth_fmt)
		+ fmt::format("#define PS_CHANNEL_FETCH {}\n", sel.channel)
		+ fmt::format("#define PS_URBAN_CHAOS_HLE {}\n", sel.urban_chaos_hle)
		+ fmt::format("#define PS_TALES_OF_ABYSS_HLE {}\n", sel.tales_of_abyss_hle)
		+ fmt::format("#define PS_TEX_IS_FB {}\n", sel.tex_is_fb)
		+ fmt::format("#define PS_AEM {}\n", sel.aem)
		+ fmt::format("#define PS_TFX {}\n", sel.tfx)
		+ fmt::format("#define PS_TCC {}\n", sel.tcc)
		+ fmt::format("#define PS_ATST {}\n", static_cast<u32>(sel.atst))
		+ fmt::format("#define PS_AFAIL {}\n", static_cast<u32>(sel.afail))
		+ fmt::format("#define PS_FOG {}\n", sel.fog)
		+ fmt::format("#define PS_BLEND_HW {}\n", sel.blend_hw)
		+ fmt::format("#define PS_A_MASKED {}\n", sel.a_masked)
		+ fmt::format("#define PS_FBA {}\n", sel.fba)
		+ fmt::format("#define PS_LTF {}\n", sel.ltf)
		+ fmt::format("#define PS_AUTOMATIC_LOD {}\n", sel.automatic_lod)
		+ fmt::format("#define PS_MANUAL_LOD {}\n", sel.manual_lod)
		+ fmt::format("#define PS_COLCLIP {}\n", sel.colclip)
		+ fmt::format("#define PS_DATE {}\n", sel.date)
		+ fmt::format("#define PS_TCOFFSETHACK {}\n", sel.tcoffsethack)
		+ fmt::format("#define PS_REGION_RECT {}\n", sel.region_rect)
		+ fmt::format("#define PS_BLEND_A {}\n", sel.blend_a)
		+ fmt::format("#define PS_BLEND_B {}\n", sel.blend_b)
		+ fmt::format("#define PS_BLEND_C {}\n", sel.blend_c)
		+ fmt::format("#define PS_BLEND_D {}\n", sel.blend_d)
		+ fmt::format("#define PS_IIP {}\n", sel.iip)
		+ fmt::format("#define PS_SHUFFLE {}\n", sel.shuffle)
		+ fmt::format("#define PS_SHUFFLE_SAME {}\n", sel.shuffle_same)
		+ fmt::format("#define PS_PROCESS_BA {}\n", sel.process_ba)
		+ fmt::format("#define PS_PROCESS_RG {}\n", sel.process_rg)
		+ fmt::format("#define PS_SHUFFLE_ACROSS {}\n", sel.shuffle_across)
		+ fmt::format("#define PS_READ16_SRC {}\n", sel.real16src)
		+ fmt::format("#define PS_WRITE_RG {}\n", sel.write_rg)
		+ fmt::format("#define PS_FBMASK {}\n", sel.fbmask)
		+ fmt::format("#define PS_COLCLIP_HW {}\n", sel.colclip_hw)
		+ fmt::format("#define PS_RTA_CORRECTION {}\n", sel.rta_correction)
		+ fmt::format("#define PS_RTA_SRC_CORRECTION {}\n", sel.rta_source_correction)
		+ fmt::format("#define PS_DITHER {}\n", sel.dither)
		+ fmt::format("#define PS_DITHER_ADJUST {}\n", sel.dither_adjust)
		+ fmt::format("#define PS_ZCLAMP {}\n", sel.zclamp)
		+ fmt::format("#define PS_ZFLOOR {}\n", sel.zfloor)
		+ fmt::format("#define PS_BLEND_MIX {}\n", sel.blend_mix)
		+ fmt::format("#define PS_ROUND_INV {}\n", sel.round_inv)
		+ fmt::format("#define PS_FIXED_ONE_A {}\n", sel.fixed_one_a)
		+ fmt::format("#define PS_PABE {}\n", sel.pabe)
		+ fmt::format("#define PS_SCANMSK {}\n", sel.scanmsk)
		+ fmt::format("#define PS_NO_COLOR {}\n", sel.no_color)
		+ fmt::format("#define PS_NO_COLOR1 {}\n", sel.no_color1)
		+ fmt::format("#define PS_ZTST {}\n", sel.ztst)
		+ fmt::format("#define PS_AA1 {}\n", static_cast<u32>(sel.aa1))
		+ fmt::format("#define PS_ABE {}\n", sel.abe)
		+ fmt::format("#define PS_ANISOTROPIC_FILTERING {}\n", sel.sw_aniso)
		+ fmt::format("#define PS_ROV_COLOR {}\n", 0)
		+ fmt::format("#define PS_ROV_DEPTH {}\n", 0)
	;

	std::string src = GenGlslHeader("ps_main", GL_FRAGMENT_SHADER, macro);
	src += m_shader_tfx_fs;
	return src;
}

// Copy a sub part of texture (same as below but force a conversion)
void GSDeviceOGL::BlitRect(GSTexture* sTex, const GSVector4i& r, const GSVector2i& dsize, bool at_origin, Filter filter)
{
	g_perfmon.Put(GSPerfMon::TextureCopies, 1);

	CommitClear(sTex, true);

	GL_PUSH(fmt::format("CopyRectConv from {}", static_cast<GSTextureOGL*>(sTex)->GetID()).c_str());

	// NOTE: This previously used glCopyTextureSubImage2D(), but this appears to leak memory in
	// the loading screens of Evolution Snowboarding in Intel/NVIDIA drivers.
	glDisable(GL_SCISSOR_TEST);

	const GSVector4 float_r(r);

	GetConvertProgram(ShaderConvert::COPY).Bind();
	OMSetDepthStencilState(m_convert.dss);
	OMSetBlendState();
	OMSetColorMaskState();
	PSSetShaderResource(TEXTURE_TEXTURE, sTex);
	PSSetSamplerState(filter == Biln ? m_convert.ln : m_convert.pt);
	DrawStretchRect(float_r / (GSVector4(sTex->GetSize()).xyxy()), float_r, dsize);

	glEnable(GL_SCISSOR_TEST);
}

// Copy a sub part of a texture into another
void GSDeviceOGL::CopyRect(GSTexture* sTex, GSTexture* dTex, const GSVector4i& r, u32 destX, u32 destY)
{
	// Empty rect, abort copy before committing any clears.
	if (r.rempty())
	{
		GL_INS("GL: CopyRect rect empty.");
		return;
	}
	if (ShouldDispatchGL())
	{
		if (dTex->IsDepthStencil())
			InvalidateDSAsRT(dTex);
		EnqueuePendingClear(sTex, true);
		EnqueuePendingClear(dTex, true);
		u64 head;
		GLCmdSlot& slot = AcquireGLSlot(head);
		slot.kind = GLCmdSlot::Kind::CopyRect;
		slot.copy_rect = {sTex, dTex, r, destX, destY};
		PublishGLSlot(head, sTex, dTex);
		return;
	}

	if (!m_gl_worker_enabled && dTex->IsDepthStencil())
		InvalidateDSAsRT(dTex);

	const GLuint& sid = static_cast<GSTextureOGL*>(sTex)->GetID();
	const GLuint& did = static_cast<GSTextureOGL*>(dTex)->GetID();
	const GSVector4i dst_rect(0, 0, dTex->GetWidth(), dTex->GetHeight());
	const bool full_draw_copy = dst_rect.eq(r);

	// Source is cleared, if destination is a render target, we can carry the clear forward.
	if (!m_gl_worker_enabled && sTex->GetState() == GSTexture::State::Cleared)
	{
		if (dTex->IsRenderTargetOrDepthStencil() && ProcessClearsBeforeCopy(sTex, dTex, full_draw_copy))
			return;

		// Commit clear for the source texture.
		CommitClear(sTex, false);
	}

	g_perfmon.Put(GSPerfMon::TextureCopies, 1);
	GL_PUSH("CopyRect from %d to %d", sid, did);

	// Commit destination clear if partially overwritten (color only).
	if (!m_gl_worker_enabled && dTex->GetState() == GSTexture::State::Cleared && !full_draw_copy)
		CommitClear(dTex, false);

	if (GLAD_GL_VERSION_4_3 || GLAD_GL_ARB_copy_image)
	{
		glCopyImageSubData(sid, GL_TEXTURE_2D, 0, r.x, r.y, 0, did, GL_TEXTURE_2D,
			0, destX, destY, 0, r.width(), r.height(), 1);
	}
	else if (GLAD_GL_EXT_copy_image)
	{
		glCopyImageSubDataEXT(sid, GL_TEXTURE_2D, 0, r.x, r.y, 0, did, GL_TEXTURE_2D,
			0, destX, destY, 0, r.width(), r.height(), 1);
	}
	else if (GLAD_GL_NV_copy_image)
	{
		glCopyImageSubDataNV(sid, GL_TEXTURE_2D, 0, r.x, r.y, 0, did, GL_TEXTURE_2D,
			0, destX, destY, 0, r.width(), r.height(), 1);
	}
	else
	{
		const bool draw_in_depth = sTex->IsDepthStencil();
		const GLenum attachment = draw_in_depth ? GL_DEPTH_STENCIL_ATTACHMENT : GL_COLOR_ATTACHMENT0;

		// Bind attachments.
		glBindFramebuffer(GL_READ_FRAMEBUFFER, m_fbo_read);
		glFramebufferTexture2D(GL_READ_FRAMEBUFFER, attachment, GL_TEXTURE_2D, sid, 0);
		glReadBuffer(draw_in_depth ? GL_NONE : GL_COLOR_ATTACHMENT0);

		// Do copy.
		glCopyTextureSubImage2D(did, 0, destX, destY, r.x, r.y, r.width(), r.height());

		// Unbind attachments.
		if (draw_in_depth)
			glReadBuffer(GL_COLOR_ATTACHMENT0);
		glFramebufferTexture2D(GL_READ_FRAMEBUFFER, attachment, GL_TEXTURE_2D, 0, 0);
		glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
	}

	if (!m_gl_worker_enabled)
		dTex->SetState(GSTexture::State::Dirty);
}

void GSDeviceOGL::DoStretchRect(GSTexture* sTex, const GSVector4& sRect, GSTexture* dTex, const GSVector4& dRect,
	ShaderConvertSelector shader, Filter filter)
{
	if (ShouldDispatchGL())
	{
		EnqueuePendingClear(sTex, true);
		EnqueuePendingClear(dTex, true);
		u64 head;
		GLCmdSlot& slot = AcquireGLSlot(head);
		slot.kind = GLCmdSlot::Kind::StretchRect;
		slot.stretch_rect = {sTex, dTex, sRect, dRect, shader, filter};
		PublishGLSlot(head, sTex, dTex);
		return;
	}
	const u8 mask = shader.Mask();
	shader = shader.SetMask(); // Mask is handled separately from program.
	filter = shader.SupportsBilinear() ? Nearest : filter; // Don't allow HW bilinear if SW bilinear is needed.
	DoStretchRect(sTex, sRect, dTex, dRect, GetConvertProgram(shader), false, OMColorMaskSelector(mask), filter);
}

void GSDeviceOGL::DoStretchRect(GSTexture* sTex, const GSVector4& sRect, GSTexture* dTex, const GSVector4& dRect,
	const GLProgram& ps, Filter filter)
{
	DoStretchRect(sTex, sRect, dTex, dRect, ps, false, OMColorMaskSelector(), filter);
}

void GSDeviceOGL::DoStretchRect(GSTexture* sTex, const GSVector4& sRect, GSTexture* dTex, const GSVector4& dRect,
	const GLProgram& ps, bool alpha_blend, OMColorMaskSelector cms, Filter filter)
{
	CommitClear(sTex, true);

	const bool draw_in_depth = dTex->IsDepthStencil();

	// ************************************
	// Init
	// ************************************

	GL_PUSH("StretchRect from %d to %d", static_cast<GSTextureOGL*>(sTex)->GetID(), static_cast<GSTextureOGL*>(dTex)->GetID());
	if (draw_in_depth)
		OMSetRenderTargets(nullptr, nullptr, dTex);
	else
		OMSetRenderTargets(dTex, nullptr, nullptr);

	ps.Bind();

	// ************************************
	// om
	// ************************************

	if (draw_in_depth)
		OMSetDepthStencilState(m_convert.dss_write);
	else
		OMSetDepthStencilState(m_convert.dss);

	OMSetBlendState(alpha_blend, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_FUNC_ADD);
	OMSetColorMaskState(cms);

	// ************************************
	// Texture
	// ************************************

	PSSetShaderResource(TEXTURE_TEXTURE, sTex);
	PSSetSamplerState(filter == Biln ? m_convert.ln : m_convert.pt);

	// ************************************
	// Draw
	// ************************************
	DrawStretchRect(sRect, dRect, dTex->GetSize());
}

void GSDeviceOGL::PresentRect(GSTexture* sTex, const GSVector4& sRect, GSTexture* dTex, const GSVector4& dRect, PresentShader shader, float shaderTime, Filter filter)
{
	if (ShouldDispatchGL())
	{
		if (sTex)
			EnqueuePendingClear(sTex, true);
		if (dTex)
			EnqueuePendingClear(dTex, true);
		u64 head;
		GLCmdSlot& slot = AcquireGLSlot(head);
		slot.kind = GLCmdSlot::Kind::PresentRect;
		slot.present_rect = {sTex, dTex, sRect, dRect, shader, shaderTime, filter};
		PublishGLSlot(head, sTex, dTex);
		return;
	}
	CommitClear(sTex, true);

	const GSVector2i ds(dTex ? dTex->GetSize() : GSVector2i(GetWindowWidth(), GetWindowHeight()));
	DisplayConstantBuffer cb;
	cb.SetSource(sRect, sTex->GetSize());
	cb.SetTarget(dRect, ds);
	cb.SetTime(shaderTime);

	GLProgram& prog = m_present[static_cast<int>(shader)];
	prog.Bind();
	prog.Uniform4fv(0, cb.SourceRect.F32);
	prog.Uniform4fv(1, cb.TargetRect.F32);
	prog.Uniform2fv(2, &cb.SourceSize.x);
	prog.Uniform2fv(3, &cb.TargetSize.x);
	prog.Uniform2fv(4, &cb.TargetResolution.x);
	prog.Uniform2fv(5, &cb.RcpTargetResolution.x);
	prog.Uniform2fv(6, &cb.SourceResolution.x);
	prog.Uniform2fv(7, &cb.RcpSourceResolution.x);
	prog.Uniform1f(8, cb.TimeAndPad.x);

	OMSetDepthStencilState(m_convert.dss);
	OMSetBlendState(false);
	OMSetColorMaskState();

	PSSetShaderResource(TEXTURE_TEXTURE, sTex);
	PSSetSamplerState(filter == Biln ? m_convert.ln : m_convert.pt);

	// Flip y axis only when we render in the backbuffer
	// By default everything is render in the wrong order (ie dx).
	// 1/ consistency between several pass rendering (interlace)
	// 2/ in case some GS code expect thing in dx order.
	// Only flipping the backbuffer is transparent (I hope)...
	const GSVector4 flip_sr(sRect.xwzy());
	DrawStretchRect(flip_sr, dRect, ds);
}

void GSDeviceOGL::UpdateCLUTTexture(GSTexture* sTex, float sScale, u32 offsetX, u32 offsetY, GSTexture* dTex, u32 dOffset, u32 dSize)
{
	if (ShouldDispatchGL())
	{
		EnqueuePendingClear(sTex, true);
		EnqueuePendingClear(dTex, true);
		u64 head;
		GLCmdSlot& slot = AcquireGLSlot(head);
		slot.kind = GLCmdSlot::Kind::UpdateCLUT;
		slot.update_clut = {sTex, dTex, sScale, offsetX, offsetY, dOffset, dSize};
		PublishGLSlot(head, sTex, dTex);
		return;
	}
	CommitClear(sTex, false);

	const ShaderConvert shader = (dSize == 16) ? ShaderConvert::CLUT_4 : ShaderConvert::CLUT_8;
	GLProgram& prog = GetConvertProgram(shader);
	prog.Bind();
	prog.Uniform3ui(0, offsetX, offsetY, dOffset);
	prog.Uniform1f(1, sScale);

	OMSetDepthStencilState(m_convert.dss);
	OMSetBlendState(false);
	OMSetColorMaskState();
	OMSetRenderTargets(dTex, nullptr, nullptr);

	PSSetShaderResource(TEXTURE_TEXTURE, sTex);
	PSSetSamplerState(m_convert.pt);

	const GSVector4 dRect(0, 0, dSize, 1);
	DrawStretchRect(GSVector4::zero(), dRect, dTex->GetSize());
}

void GSDeviceOGL::ConvertToIndexedTexture(GSTexture* sTex, float sScale, u32 offsetX, u32 offsetY, u32 SBW, u32 SPSM, GSTexture* dTex, u32 DBW, u32 DPSM)
{
	if (ShouldDispatchGL())
	{
		EnqueuePendingClear(sTex, true);
		EnqueuePendingClear(dTex, true);
		u64 head;
		GLCmdSlot& slot = AcquireGLSlot(head);
		slot.kind = GLCmdSlot::Kind::ConvertIndexed;
		slot.convert_indexed = {sTex, dTex, sScale, offsetX, offsetY, SBW, SPSM, DBW, DPSM};
		PublishGLSlot(head, sTex, dTex);
		return;
	}
	CommitClear(sTex, false);

	const ShaderConvert shader = ((SPSM & 0xE) == 0) ? ShaderConvert::RGBA_TO_8I : ShaderConvert::RGB5A1_TO_8I;
	GLProgram& prog = GetConvertProgram(shader);
	prog.Bind();
	prog.Uniform1ui(0, SBW);
	prog.Uniform1ui(1, DBW);
	prog.Uniform1ui(2, SPSM);
	prog.Uniform1f(3, sScale);

	OMSetDepthStencilState(m_convert.dss);
	OMSetBlendState(false);
	OMSetColorMaskState();
	OMSetRenderTargets(dTex, nullptr, nullptr);

	PSSetShaderResource(TEXTURE_TEXTURE, sTex);
	PSSetSamplerState(m_convert.pt);

	const GSVector4 dRect(0, 0, dTex->GetWidth(), dTex->GetHeight());
	DrawStretchRect(GSVector4::zero(), dRect, dTex->GetSize());
}

void GSDeviceOGL::FilteredDownsampleTexture(GSTexture* sTex, GSTexture* dTex, u32 downsample_factor, const GSVector2i& clamp_min, const GSVector4& dRect)
{
	if (ShouldDispatchGL())
	{
		EnqueuePendingClear(sTex, true);
		EnqueuePendingClear(dTex, true);
		u64 head;
		GLCmdSlot& slot = AcquireGLSlot(head);
		slot.kind = GLCmdSlot::Kind::FilteredDownsample;
		slot.filtered_downsample = {sTex, dTex, downsample_factor, clamp_min, dRect};
		PublishGLSlot(head, sTex, dTex);
		return;
	}
	CommitClear(sTex, false);

	constexpr ShaderConvert shader = ShaderConvert::DOWNSAMPLE_COPY;
	GLProgram& prog = GetConvertProgram(shader);
	prog.Bind();
	prog.Uniform2iv(0, clamp_min.v);
	prog.Uniform1i(1, downsample_factor);
	prog.Uniform1f(2, static_cast<float>(downsample_factor * downsample_factor));
	prog.Uniform1f(3, (GSConfig.UserHacks_NativeScaling > GSNativeScaling::Aggressive) ? 2.0f : 1.0f);

	OMSetDepthStencilState(m_convert.dss);
	OMSetBlendState(false);
	OMSetColorMaskState();
	OMSetRenderTargets(dTex, nullptr, nullptr);

	PSSetShaderResource(TEXTURE_TEXTURE, sTex);
	PSSetSamplerState(m_convert.pt);

	//const GSVector4 dRect = GSVector4(dTex->GetRect());
	DrawStretchRect(GSVector4::zero(), dRect, dTex->GetSize());
}

void GSDeviceOGL::DrawStretchRect(const GSVector4& sRect, const GSVector4& dRect, const GSVector2i& ds)
{
	g_perfmon.Put(GSPerfMon::TextureCopies, 1);

	const float inv_x = 2.0f / ds.x;
	const float inv_y = 2.0f / ds.y;

	const float left = dRect.x * inv_x - 1.0f;
	const float right = dRect.z * inv_x - 1.0f;
	const float top = -1.0f + dRect.y * inv_y;
	const float bottom = -1.0f + dRect.w * inv_y;

	const GSVertexPT1 vertices[] =
	{
		{GSVector4(left  , top   , 0.0f, 0.0f) , GSVector2(sRect.x , sRect.y)} ,
		{GSVector4(right , top   , 0.0f, 0.0f) , GSVector2(sRect.z , sRect.y)} ,
		{GSVector4(left  , bottom, 0.0f, 0.0f) , GSVector2(sRect.x , sRect.w)} ,
		{GSVector4(right , bottom, 0.0f, 0.0f) , GSVector2(sRect.z , sRect.w)} ,
	};

	IASetVAO(m_vao);
	IASetVertexBuffer(vertices, 4);
	IASetPrimitiveTopology(GL_TRIANGLE_STRIP);
	DrawPrimitive();
}

void GSDeviceOGL::DrawMultiStretchRects(
	const MultiStretchRect* rects, u32 num_rects, GSTexture* dTex, ShaderConvertSelector shader)
{
	if (ShouldDispatchGL())
	{
		EnqueuePendingClear(dTex, true);
		for (u32 i = 0; i < num_rects; i++)
		{
			if (rects[i].src)
				EnqueuePendingClear(rects[i].src, true);
		}
		if (num_rects <= 64)
		{
			std::vector<MultiStretchRect> copy(rects, rects + num_rects);
			const u64 seq = m_gl_cmd_head.load(std::memory_order_relaxed) + 1;
			for (u32 i = 0; i < num_rects; i++)
			{
				if (rects[i].src)
					rects[i].src->m_gl_in_flight_seq = seq;
			}
			EnqueueAsyncFn([this, copy = std::move(copy), num_rects, dTex, shader]() {
				DrawMultiStretchRects(copy.data(), num_rects, dTex, shader);
			}, dTex);
			return;
		}
		RunOnGLThread([&] { DrawMultiStretchRects(rects, num_rects, dTex, shader); });
		return;
	}
	shader = shader.SetMask(); // Mask is handled separately from program.

	IASetVAO(m_vao);
	IASetPrimitiveTopology(GL_TRIANGLE_STRIP);
	OMSetDepthStencilState(shader.DepthOutput() ? m_convert.dss_write : m_convert.dss);
	OMSetBlendState(false);
	OMSetColorMaskState();
	if (!dTex->IsDepthStencil())
		OMSetRenderTargets(dTex, nullptr, nullptr);
	else
		OMSetRenderTargets(nullptr, nullptr, dTex);
	GetConvertProgram(shader).Bind();

	const GSVector2 ds(static_cast<float>(dTex->GetWidth()), static_cast<float>(dTex->GetHeight()));
	GSTexture* last_tex = rects[0].src;
	Filter last_filter = rects[0].filter;
	u8 last_wmask = rects[0].wmask.wrgba;

	u32 first = 0;
	u32 count = 1;

	for (u32 i = 1; i < num_rects; i++)
	{
		if (rects[i].src == last_tex && rects[i].filter == last_filter && rects[i].wmask.wrgba == last_wmask)
		{
			count++;
			continue;
		}

		DoMultiStretchRects(rects + first, count, ds);
		last_tex = rects[i].src;
		last_filter = rects[i].filter;
		last_wmask = rects[i].wmask.wrgba;
		first += count;
		count = 1;
	}

	DoMultiStretchRects(rects + first, count, ds);
}

void GSDeviceOGL::DoMultiStretchRects(const MultiStretchRect* rects, u32 num_rects, const GSVector2& ds)
{
	g_perfmon.Put(GSPerfMon::TextureCopies, 1);

	const u32 vertex_reserve_size = num_rects * 4 * sizeof(GSVertexPT1);
	const u32 index_reserve_size = num_rects * 6 * sizeof(u16);
	auto vertex_map = m_vertex_stream_buffer->Map(sizeof(GSVertexPT1), vertex_reserve_size);
	auto index_map = m_index_stream_buffer->Map(sizeof(u16), index_reserve_size);
	m_vertex.start = vertex_map.index_aligned;
	m_index.start = index_map.index_aligned;

	// Don't use primitive restart here, it ends up slower on some drivers.
	GSVertexPT1* verts = reinterpret_cast<GSVertexPT1*>(vertex_map.pointer);
	u16* idx = reinterpret_cast<u16*>(index_map.pointer);
	u32 icount = 0;
	u32 vcount = 0;
	for (u32 i = 0; i < num_rects; i++)
	{
		const GSVector4& sRect = rects[i].src_rect;
		const GSVector4& dRect = rects[i].dst_rect;

		const float inv_x = 2.0f / ds.x;
		const float inv_y = 2.0f / ds.y;

		const float left = dRect.x * inv_x - 1.0f;
		const float right = dRect.z * inv_x - 1.0f;
		const float top = -1.0f + dRect.y * inv_y;
		const float bottom = -1.0f + dRect.w * inv_y;

		const u32 vstart = vcount;
		verts[vcount++] = { GSVector4(left  , top   , 0.0f, 0.0f) , GSVector2(sRect.x , sRect.y) };
		verts[vcount++] = { GSVector4(right , top   , 0.0f, 0.0f) , GSVector2(sRect.z , sRect.y) };
		verts[vcount++] = { GSVector4(left  , bottom, 0.0f, 0.0f) , GSVector2(sRect.x , sRect.w) };
		verts[vcount++] = { GSVector4(right , bottom, 0.0f, 0.0f) , GSVector2(sRect.z , sRect.w) };

		if (i > 0)
			idx[icount++] = vstart;

		idx[icount++] = vstart;
		idx[icount++] = vstart + 1;
		idx[icount++] = vstart + 2;
		idx[icount++] = vstart + 3;
		idx[icount++] = vstart + 3;
	};

	m_vertex.count = vcount;
	m_index.count = icount;
	m_vertex_stream_buffer->Unmap(vcount * sizeof(GSVertexPT1));
	m_index_stream_buffer->Unmap(icount * sizeof(u16));

	PSSetShaderResource(TEXTURE_TEXTURE, rects[0].src);
	PSSetSamplerState(rects[0].filter == Biln ? m_convert.ln : m_convert.pt);
	OMSetColorMaskState(rects[0].wmask);
	DrawIndexedPrimitive();
}

void GSDeviceOGL::DoMerge(GSTexture* sTex[3], GSVector4* sRect, GSTexture* dTex, GSVector4* dRect, const GSRegPMODE& PMODE, const GSRegEXTBUF& EXTBUF, u32 c, const Filter filter)
{
	if (ShouldDispatchGL())
	{
		EnqueuePendingClear(sTex[0], true);
		EnqueuePendingClear(sTex[1], true);
		EnqueuePendingClear(sTex[2], true);
		EnqueuePendingClear(dTex, true);
		std::array<GSTexture*, 3> st{sTex[0], sTex[1], sTex[2]};
		std::array<GSVector4, 3> sr{sRect[0], sRect[1], sRect[2]};
		std::array<GSVector4, 3> dr{dRect[0], dRect[1], dRect[2]};
		EnqueueAsyncFn([this, st, sr, dTex, dr, PMODE, EXTBUF, c, filter]() mutable {
			DoMerge(st.data(), sr.data(), dTex, dr.data(), PMODE, EXTBUF, c, filter);
		}, sTex[0], sTex[1], sTex[2], dTex);
		return;
	}
	GL_PUSH("DoMerge");

	const GSVector4 full_r(0.0f, 0.0f, 1.0f, 1.0f);
	const bool feedback_write_2 = PMODE.EN2 && sTex[2] != nullptr && EXTBUF.FBIN == 1;
	const bool feedback_write_1 = PMODE.EN1 && sTex[2] != nullptr && EXTBUF.FBIN == 0;
	const bool feedback_write_2_but_blend_bg = feedback_write_2 && PMODE.SLBG == 1;

	// Merge the 2 source textures (sTex[0],sTex[1]). Final results go to dTex. Feedback write will go to sTex[2].
	// If either 2nd output is disabled or SLBG is 1, a background color will be used.
	// Note: background color is also used when outside of the unit rectangle area
	OMSetColorMaskState();
	if (m_gl_worker_enabled)
		ClearRenderTargetNow(dTex, c);
	else
		ClearRenderTarget(dTex, c);

	if (sTex[1] && (PMODE.SLBG == 0 || feedback_write_2_but_blend_bg))
	{
		// 2nd output is enabled and selected. Copy it to destination so we can blend it with 1st output
		// Note: value outside of dRect must contains the background color (c)
		StretchRect(sTex[1], sRect[1], dTex, PMODE.SLBG ? dRect[2] : dRect[1], ShaderConvert::COPY, filter);
	}

	// Upload constant to select YUV algo
	if (feedback_write_2 || feedback_write_1)
	{
		// Write result to feedback loop
		GetConvertProgram(ShaderConvert::YUV).Bind();
		GetConvertProgram(ShaderConvert::YUV).Uniform2i(0, EXTBUF.EMODA, EXTBUF.EMODC);
	}

	// Save 2nd output
	if (feedback_write_2)
		StretchRect(dTex, full_r, sTex[2], dRect[2], ShaderConvert::YUV, filter);

	// Restore background color to process the normal merge
	if (feedback_write_2_but_blend_bg)
	{
		if (m_gl_worker_enabled)
			ClearRenderTargetNow(dTex, c);
		else
			ClearRenderTarget(dTex, c);
	}

	if (sTex[0])
	{
		if (PMODE.AMOD == 1) // Keep the alpha from the 2nd output
			OMSetColorMaskState(OMColorMaskSelector(0x7));

		// 1st output is enabled. It must be blended
		if (PMODE.MMOD == 1)
		{
			// Blend with a constant alpha
			m_merge_obj.ps[1].Bind();
			m_merge_obj.ps[1].Uniform4fv(0, GSVector4::unorm8(c).v);
			DoStretchRect(sTex[0], sRect[0], dTex, dRect[0], m_merge_obj.ps[1], true, OMColorMaskSelector(), filter);
		}
		else
		{
			// Blend with 2 * input alpha
			DoStretchRect(sTex[0], sRect[0], dTex, dRect[0], m_merge_obj.ps[0], true, OMColorMaskSelector(), filter);
		}
	}

	if (feedback_write_1)
		StretchRect(dTex, full_r, sTex[2], dRect[2], ShaderConvert::YUV, filter);
}

void GSDeviceOGL::DoInterlace(GSTexture* sTex, const GSVector4& sRect, GSTexture* dTex, const GSVector4& dRect, ShaderInterlace shader, Filter filter, const InterlaceConstantBuffer& cb)
{
	if (ShouldDispatchGL())
	{
		EnqueuePendingClear(sTex, true);
		EnqueuePendingClear(dTex, true);
		EnqueueAsyncFn([this, sTex, sRect, dTex, dRect, shader, filter, cb] { DoInterlace(sTex, sRect, dTex, dRect, shader, filter, cb); }, sTex, dTex);
		return;
	}
	OMSetColorMaskState();

	m_interlace.ps[static_cast<int>(shader)].Bind();
	m_interlace.ps[static_cast<int>(shader)].Uniform4fv(0, cb.ZrH.F32);

	DoStretchRect(sTex, sRect, dTex, dRect, m_interlace.ps[static_cast<int>(shader)], filter);
}

bool GSDeviceOGL::CompileFXAAProgram()
{
	const std::string_view fxaa_macro = "#define FXAA_GLSL_130 1\n";
	const std::optional<std::string> shader = ReadShaderSource("shaders/common/fxaa.fx");
	if (!shader.has_value())
	{
		Console.Error("GL: Failed to read fxaa.fs");
		return false;
	}

	const std::string ps(GetShaderSource("main", GL_FRAGMENT_SHADER, shader->c_str(), fxaa_macro));
	std::optional<GLProgram> prog = m_shader_cache.GetProgram(m_convert.vs, ps);
	if (!prog.has_value())
	{
		Console.Error("GL: Failed to compile FXAA fragment shader");
		return false;
	}

	m_fxaa.ps = std::move(prog.value());
	return true;
}

void GSDeviceOGL::DoFXAA(GSTexture* sTex, GSTexture* dTex)
{
	if (ShouldDispatchGL())
	{
		EnqueuePendingClear(sTex, true);
		EnqueuePendingClear(dTex, true);
		EnqueueAsyncFn([this, sTex, dTex] { DoFXAA(sTex, dTex); }, sTex, dTex);
		return;
	}
	if (!m_fxaa.ps.IsValid())
		return;

	GL_PUSH("DoFxaa");

	OMSetColorMaskState();

	const GSVector2i s = dTex->GetSize();

	const GSVector4 sRect(0, 0, 1, 1);
	const GSVector4 dRect(0, 0, s.x, s.y);

	DoStretchRect(sTex, sRect, dTex, dRect, m_fxaa.ps, Biln);
}

bool GSDeviceOGL::CompileShadeBoostProgram()
{
	const std::optional<std::string> shader = ReadShaderSource("shaders/opengl/shadeboost.glsl");
	if (!shader.has_value())
	{
		Host::ReportErrorAsync("GS", "Failed to read shaders/opengl/shadeboost.glsl.");
		return false;
	}

	const std::string ps(GetShaderSource("ps_main", GL_FRAGMENT_SHADER, *shader));
	if (!m_shader_cache.GetProgram(&m_shadeboost.ps, m_convert.vs, ps))
		return false;
	m_shadeboost.ps.RegisterUniform("params");
	m_shadeboost.ps.SetName("Shadeboost pipe");
	return true;
}

void GSDeviceOGL::DoShadeBoost(GSTexture* sTex, GSTexture* dTex, const float params[4])
{
	if (ShouldDispatchGL())
	{
		std::array<float, 4> p{params[0], params[1], params[2], params[3]};
		EnqueuePendingClear(sTex, true);
		EnqueuePendingClear(dTex, true);
		EnqueueAsyncFn([this, sTex, dTex, p] { DoShadeBoost(sTex, dTex, p.data()); }, sTex, dTex);
		return;
	}
	GL_PUSH("DoShadeBoost");

	m_shadeboost.ps.Bind();
	m_shadeboost.ps.Uniform4fv(0, params);

	OMSetColorMaskState();

	const GSVector2i s = dTex->GetSize();

	const GSVector4 sRect(0, 0, 1, 1);
	const GSVector4 dRect(0, 0, s.x, s.y);

	DoStretchRect(sTex, sRect, dTex, dRect, m_shadeboost.ps, Nearest);
}

void GSDeviceOGL::SetupDATE(GSTexture* rt, GSTexture* ds, SetDATM datm, const GSVector4i& bbox)
{
	g_perfmon.Put(GSPerfMon::TextureCopies, 1);

	GL_PUSH("DATE First Pass");

	// sfex3 (after the capcom logo), vf4 (first menu fading in), ffxii shadows, rumble roses shadows, persona4 shadows

	OMSetRenderTargets(nullptr, nullptr, ds, &GLState::scissor);
	{
		constexpr GLint clear_color = 0;
		glClearBufferiv(GL_STENCIL, 0, &clear_color);
	}
	GetConvertProgram(SetDATMShader(datm)).Bind();

	// om

	OMSetDepthStencilState(m_date.dss);
	OMSetBlendState(false);
	OMSetColorMaskState();

	// ia

	const GSVector4 src = GSVector4(bbox) / GSVector4(ds->GetSize()).xyxy();
	const GSVector4 dst = src * 2.f - 1.f;

	const GSVertexPT1 vertices[] =
	{
		{GSVector4(dst.x, dst.y, 0.0f, 0.0f), GSVector2(src.x, src.y)},
		{GSVector4(dst.z, dst.y, 0.0f, 0.0f), GSVector2(src.z, src.y)},
		{GSVector4(dst.x, dst.w, 0.0f, 0.0f), GSVector2(src.x, src.w)},
		{GSVector4(dst.z, dst.w, 0.0f, 0.0f), GSVector2(src.z, src.w)},
	};

	IASetVAO(m_vao);
	IASetVertexBuffer(vertices, 4);
	IASetPrimitiveTopology(GL_TRIANGLE_STRIP);

	// Texture

	PSSetShaderResource(TEXTURE_TEXTURE, rt);
	PSSetSamplerState(m_convert.pt);

	DrawPrimitive();
}

template <u32 Index, typename T>
__fi static void WriteToStreamBuffer(GLStreamBuffer* sb, u32 align, u32 align_mask, const T& data)
{
	static_assert(Index < std::size(s_ubo_cache));
	constexpr u32 size = static_cast<u32>(sizeof(T));
	const auto res = sb->MapPow2OffsetFast(align, align_mask, size);
	std::memcpy(res.pointer, &data, size);
	sb->UnmapFast(size);

	const GLuint buf_id = sb->GetGLBufferId();
	const GLintptr off = static_cast<GLintptr>(res.buffer_offset);
	const GLsizeiptr sz = static_cast<GLsizeiptr>(size);
	s_ubo_cache[Index] = {buf_id, off, sz};
	GLState::uniform_buffer = buf_id;
	glBindBufferRange(GL_UNIFORM_BUFFER, Index, buf_id, off, sz);
}

template <u32 Index, typename T, u32 Sets, u32 Ways>
__fi static void WriteToStreamBufferCached(GLStreamBuffer* sb, UBOOffsetCache<T, Sets, Ways>& cache, u32 align, u32 align_mask, const T& data, u32 tag)
{
	static_assert(Index < std::size(s_ubo_cache));
	constexpr u32 size = static_cast<u32>(sizeof(T));
	const GLuint buf_id = sb->GetGLBufferId();
	if (sb->IsPersistentMapped())
	{
		const u32 cur_gen = sb->GetAllocGen();
		const u32 set = tag & (Sets - 1u);
		const u32 w0 = cache.lru[set] & 1u;
		const u32 w1 = w0 ^ 1u;
		if (cache.valid_gen[set][w0] == cur_gen && cache.tags[set][w0] == tag && cache.data[set][w0] == data)
		{
			const GLintptr off = static_cast<GLintptr>(cache.offsets[set][w0]);
			if (s_ubo_cache[Index].buffer != buf_id || s_ubo_cache[Index].offset != off)
			{
				s_ubo_cache[Index] = {buf_id, off, static_cast<GLsizeiptr>(size)};
				GLState::uniform_buffer = buf_id;
				glBindBufferRange(GL_UNIFORM_BUFFER, Index, buf_id, off, static_cast<GLsizeiptr>(size));
			}
			return;
		}
		if (cache.valid_gen[set][w1] == cur_gen && cache.tags[set][w1] == tag && cache.data[set][w1] == data)
		{
			cache.lru[set] = static_cast<u8>(w1);
			const GLintptr off = static_cast<GLintptr>(cache.offsets[set][w1]);
			if (s_ubo_cache[Index].buffer != buf_id || s_ubo_cache[Index].offset != off)
			{
				s_ubo_cache[Index] = {buf_id, off, static_cast<GLsizeiptr>(size)};
				GLState::uniform_buffer = buf_id;
				glBindBufferRange(GL_UNIFORM_BUFFER, Index, buf_id, off, static_cast<GLsizeiptr>(size));
			}
			return;
		}

		const auto res = sb->MapPow2OffsetFast(align, align_mask, size);
		std::memcpy(res.pointer, &data, size);
		sb->UnmapFast(size);

		// AllocateSpace() may have run inside MapPow2OffsetFast and bumped alloc_gen.
		const u32 post_gen = sb->GetAllocGen();
		cache.valid_gen[set][w1] = post_gen;
		cache.tags[set][w1] = tag;
		cache.offsets[set][w1] = res.buffer_offset;
		cache.data[set][w1] = data;
		cache.lru[set] = static_cast<u8>(w1);

		const GLintptr off = static_cast<GLintptr>(res.buffer_offset);
		s_ubo_cache[Index] = {buf_id, off, static_cast<GLsizeiptr>(size)};
		GLState::uniform_buffer = buf_id;
		glBindBufferRange(GL_UNIFORM_BUFFER, Index, buf_id, off, static_cast<GLsizeiptr>(size));
		return;
	}

	WriteToStreamBuffer<Index>(sb, align, align_mask, data);
}

void GSDeviceOGL::VSSetUniformBuffer(GSHWDrawConfig::VSConstantBuffer& cb)
{
	const u32 tag = (m_cur_gl_slot && m_cur_gl_slot->cb_hashed) ? m_cur_gl_slot->vs_cb_hash : Armee2HashUBO(cb);
	WriteToStreamBufferCached<g_vs_cb_index>(m_uniform_stream_buffer.get(), s_vs_ubo_ring,
		static_cast<u32>(m_uniform_buffer_alignment), m_ubo_align_mask, cb, tag);
}

void GSDeviceOGL::PSSetUniformBuffer(GSHWDrawConfig::PSConstantBuffer& cb)
{
	const u32 tag = (m_cur_gl_slot && m_cur_gl_slot->cb_hashed && !m_ps_cb_override_dirty) ? m_cur_gl_slot->ps_cb_hash : Armee2HashUBO(cb);
	WriteToStreamBufferCached<g_ps_cb_index>(m_uniform_stream_buffer.get(), s_ps_ubo_ring,
		static_cast<u32>(m_uniform_buffer_alignment), m_ubo_align_mask, cb, tag);
}

void GSDeviceOGL::VSSetPushConstants(u32 base_vertex, u32 base_index, bool force_update)
{
	GSHWDrawConfig::VSPushConstants vs_pc;
	vs_pc.base_vertex = base_vertex;
	vs_pc.base_index = base_index;

	if (m_vs_pc_cache.Update(vs_pc) || force_update)
	{
		WriteToStreamBuffer<g_vs_pc_index>(m_uniform_stream_buffer.get(),
			static_cast<u32>(m_uniform_buffer_alignment), m_ubo_align_mask, vs_pc);
	}
}

void GSDeviceOGL::IASetVAO(GLuint vao)
{
	if (GLState::vao == vao)
		return;

	GLState::vao = vao;
	glBindVertexArray(vao);
}

void GSDeviceOGL::IASetVertexBuffer(const void* vertices, size_t count, size_t align_multiplier)
{
	const u32 size = static_cast<u32>(count) * sizeof(GSVertexPT1);
	const GLStreamBuffer::FastMapping res = (align_multiplier == 1)
		? m_vertex_stream_buffer->MapPow2Fast<sizeof(GSVertexPT1)>(size)
		: [&]() {
			const auto r = m_vertex_stream_buffer->Map(static_cast<u32>(sizeof(GSVertexPT1) * align_multiplier), size);
			return GLStreamBuffer::FastMapping{r.pointer, r.buffer_offset, r.index_aligned};
		}();
#if defined(__aarch64__) && defined(__ARM_NEON)
	if (count <= 16)
	{
		const u8* src = static_cast<const u8*>(vertices);
		u8* dst = static_cast<u8*>(res.pointer);
		for (size_t i = 0; i < count; i++, src += 32, dst += 32)
		{
			const uint32x4_t v0 = vld1q_u32(reinterpret_cast<const uint32_t*>(src));
			const uint32x4_t v1 = vld1q_u32(reinterpret_cast<const uint32_t*>(src + 16));
			vst1q_u32(reinterpret_cast<uint32_t*>(dst), v0);
			vst1q_u32(reinterpret_cast<uint32_t*>(dst + 16), v1);
		}
	}
	else
#endif
		std::memcpy(res.pointer, vertices, size);
	m_vertex.start = res.index_aligned * align_multiplier;
	m_vertex.count = count;
	m_vertex_stream_buffer->UnmapFast(size);
}

void GSDeviceOGL::SetIndexBuffer(std::unique_ptr<GLStreamBuffer>& buffer, const void* index, size_t count)
{
	const u32 size = static_cast<u32>(count) * sizeof(u16);
	const GLStreamBuffer::FastMapping res = buffer->MapPow2Fast<sizeof(u16)>(size);
	m_index.start = res.index_aligned;
	m_index.count = count;
	if (size <= 32)
	{
		const u8* src = static_cast<const u8*>(index);
		u8* dst = static_cast<u8*>(res.pointer);
		u32 rem = size;
#if defined(__aarch64__) && defined(__ARM_NEON)
		if (rem >= 16)
		{
			vst1q_u8(dst, vld1q_u8(src));
			src += 16;
			dst += 16;
			rem -= 16;
			if (rem >= 16)
			{
				vst1q_u8(dst, vld1q_u8(src));
				src += 16;
				dst += 16;
				rem -= 16;
			}
		}
#endif
		if (rem >= 8)
		{
			std::memcpy(dst, src, 8);
			src += 8;
			dst += 8;
			rem -= 8;
		}
		if (rem >= 4)
		{
			std::memcpy(dst, src, 4);
			src += 4;
			dst += 4;
			rem -= 4;
		}
		if (rem >= 2)
			std::memcpy(dst, src, 2);
	}
	else
	{
		std::memcpy(res.pointer, index, size);
	}
	buffer->UnmapFast(size);
}

void GSDeviceOGL::IASetIndexBuffer(const void* index, size_t count)
{
	SetIndexBuffer(m_index_stream_buffer, index, count);
}

void GSDeviceOGL::VSSetIndexBuffer(const void* index, size_t count)
{
	SetIndexBuffer(m_expand_index_stream_buffer, index, count);
}

void GSDeviceOGL::IASetPrimitiveTopology(GLenum topology)
{
	m_draw_topology = topology;
}

void GSDeviceOGL::PSSetShaderResource(int i, GSTexture* sr)
{
	pxAssert(i < static_cast<int>(std::size(GLState::tex_unit)));

	const GLuint id = sr ?  static_cast<GSTextureOGL*>(sr)->GetID() : 0;
	if (GLState::tex_unit[i] != id)
	{
		GLState::tex_unit[i] = id;
		glBindTextureUnit(i, id);
	}
}

void GSDeviceOGL::PSSetSamplerState(GLuint ss)
{
	if (GLState::ps_ss != ss)
	{
		GLState::ps_ss = ss;
		glBindSampler(0, ss);
	}
}

void GSDeviceOGL::ClearSamplerCache()
{
	if (ShouldDispatchGL())
	{
		RunOnGLThread([&] { ClearSamplerCache(); });
		return;
	}
	glDeleteSamplers(std::size(m_ps_ss), m_ps_ss);

	for (u32 key = 0; key < std::size(m_ps_ss); key++)
	{
		m_ps_ss[key] = CreateSampler(PSSamplerSelector(key));
	}
}

bool GSDeviceOGL::CreateCASPrograms()
{
	std::optional<std::string> shader = ReadShaderSource("shaders/opengl/cas.glsl");
	if (!shader.has_value() || !GetCASShaderSource(&shader.value()))
	{
		Console.Error("GL: Failed to read cas.glsl");
		m_features.cas_sharpening = false;
		return false;
	}

	const std::array<std::pair<GLProgram*, const char*>, 2> programs = {{
		{&m_cas.upscale_ps, "#define CAS_SHARPEN_ONLY 0\n"},
		{&m_cas.sharpen_ps, "#define CAS_SHARPEN_ONLY 1\n"},
	}};

	for (const auto& [prog, macro] : programs)
	{
		const std::string ps(GetShaderSource("main", GL_FRAGMENT_SHADER, *shader, macro));
		if (!m_shader_cache.GetProgram(prog, m_convert.vs, ps))
		{
			Console.Error("GL: Failed to compile CAS program.");
			m_features.cas_sharpening = false;
			return false;
		}
	}

	const auto link_uniforms = [](GLProgram& prog) {
		prog.RegisterUniform("const0");
		prog.RegisterUniform("const1");
		prog.RegisterUniform("srcOffset");
	};

	link_uniforms(m_cas.upscale_ps);
	link_uniforms(m_cas.sharpen_ps);

	return true;
}

bool GSDeviceOGL::DoCAS(GSTexture* sTex, GSTexture* dTex, bool sharpen_only, const std::array<u32, NUM_CAS_CONSTANTS>& constants)
{
	if (ShouldDispatchGL())
	{
		bool ret = false;
		RunOnGLThread([&] { ret = DoCAS(sTex, dTex, sharpen_only, constants); });
		return ret;
	}
	GL_PUSH("DoCAS");

	OMSetColorMaskState();

	const GSVector2i s = dTex->GetSize();
	const GSVector4 sRect(0, 0, 1, 1);
	const GSVector4 dRect(0, 0, s.x, s.y);

	const GLProgram& prog = sharpen_only ? m_cas.sharpen_ps : m_cas.upscale_ps;
	prog.Bind();

	prog.Uniform4uiv(0, &constants[0]); // const0
	prog.Uniform4uiv(1, &constants[4]); // const1
	prog.Uniform2iv(2, reinterpret_cast<const s32*>(&constants[8])); // srcOffset

	DoStretchRect(sTex, sRect, dTex, dRect, prog, Nearest);

	return true;
}

bool GSDeviceOGL::CreateImGuiProgram()
{
	const std::optional<std::string> glsl = ReadShaderSource("shaders/opengl/imgui.glsl");
	if (!glsl.has_value())
	{
		Console.Error("GL: Failed to read imgui.glsl");
		return false;
	}

	std::optional<GLProgram> prog = m_shader_cache.GetProgram(
		GetShaderSource("vs_main", GL_VERTEX_SHADER, glsl.value()),
		GetShaderSource("ps_main", GL_FRAGMENT_SHADER, glsl.value()));
	if (!prog.has_value())
	{
		Console.Error("GL: Failed to compile imgui shaders");
		return false;
	}

	prog->SetName("ImGui Render");
	prog->RegisterUniform("ProjMtx");
	m_imgui.ps = std::move(prog.value());

	// Need a different VAO because the layout doesn't match GS
	glGenVertexArrays(1, &m_imgui.vao);
	glBindVertexArray(m_imgui.vao);
	m_vertex_stream_buffer->Bind();
	m_index_stream_buffer->Bind();

	glEnableVertexAttribArray(0);
	glEnableVertexAttribArray(1);
	glEnableVertexAttribArray(2);
	glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(ImDrawVert), (GLvoid*)offsetof(ImDrawVert, pos));
	glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, sizeof(ImDrawVert), (GLvoid*)offsetof(ImDrawVert, uv));
	glVertexAttribPointer(2, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(ImDrawVert), (GLvoid*)offsetof(ImDrawVert, col));

	glBindVertexArray(GLState::vao);
	return true;
}

void GSDeviceOGL::RenderImGuiSnapshot(const AsyncImGuiSnapshot& snap)
{
	if (!snap.valid || snap.lists.empty())
		return;

	constexpr float L = 0.0f;
	const float R = snap.width;
	constexpr float T = 0.0f;
	const float B = snap.height;

	// clang-format off
	const float ortho_projection[4][4] =
	{
		{ 2.0f/(R-L),   0.0f,         0.0f,   0.0f },
		{ 0.0f,         2.0f/(T-B),   0.0f,   0.0f },
		{ 0.0f,         0.0f,        -1.0f,   0.0f },
		{ (R+L)/(L-R),  (T+B)/(B-T),  0.0f,   1.0f },
	};
	// clang-format on

	m_imgui.ps.Bind();
	m_imgui.ps.UniformMatrix4fv(0, &ortho_projection[0][0]);
	IASetVAO(m_imgui.vao);
	OMSetBlendState(true, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_FUNC_ADD);
	OMSetDepthStencilState(m_convert.dss);
	PSSetSamplerState(m_convert.ln);

	GSVector4i last_scissor = GSVector4i::xffffffff();
	const s32 surf_h = static_cast<s32>(snap.height);

	for (const AsyncImGuiList& list : snap.lists)
	{
		if (list.vtx.empty() || list.idx.empty() || list.cmds.empty())
			continue;

		u32 vertex_start;
		{
			const u32 size = static_cast<u32>(list.vtx.size() * sizeof(AsyncImGuiVert));
			auto res = m_vertex_stream_buffer->Map(sizeof(AsyncImGuiVert), size);
			std::memcpy(res.pointer, list.vtx.data(), size);
			vertex_start = res.index_aligned;
			m_vertex_stream_buffer->Unmap(size);
		}

		IASetIndexBuffer(list.idx.data(), list.idx.size());
		FlushPendingStreamBuffers();

		for (const AsyncImGuiCmd& cmd : list.cmds)
		{
			const GSVector4 clip = GSVector4::load<false>(cmd.clip_rect);
			if ((clip.zwzw() <= clip.xyxy()).mask() != 0)
				continue;

			const GSVector4i iclip = GSVector4i(clip);
			if (!last_scissor.eq(iclip))
			{
				glScissor(iclip.x, surf_h - iclip.w, iclip.width(), iclip.height());
				last_scissor = iclip;
			}

			if (GLState::tex_unit[0] != cmd.texture_id)
			{
				GLState::tex_unit[0] = cmd.texture_id;
				glBindTextureUnit(0, cmd.texture_id);
			}

			glDrawElementsBaseVertex(GL_TRIANGLES, static_cast<GLsizei>(cmd.elem_count), GL_UNSIGNED_SHORT,
				reinterpret_cast<void*>(static_cast<intptr_t>((cmd.idx_offset + m_index.start) * sizeof(u16))),
				static_cast<GLint>(cmd.vtx_offset + vertex_start));
		}

		g_perfmon.Put(GSPerfMon::DrawCalls, static_cast<double>(list.cmds.size()));
	}

	IASetVAO(m_vao);
}

void GSDeviceOGL::RenderImGui(bool already_rendered)
{
	if (!already_rendered)
		ImGui::Render();
	const ImDrawData* draw_data = ImGui::GetDrawData();
	if (draw_data->CmdLists.Size == 0)
		return;

	UpdateImGuiTextures();

	constexpr float L = 0.0f;
	const float R = static_cast<float>(m_window_info.surface_width);
	constexpr float T = 0.0f;
	const float B = static_cast<float>(m_window_info.surface_height);

	// clang-format off
	const float ortho_projection[4][4] =
	{
		{ 2.0f/(R-L),   0.0f,         0.0f,   0.0f },
		{ 0.0f,         2.0f/(T-B),   0.0f,   0.0f },
		{ 0.0f,         0.0f,        -1.0f,   0.0f },
		{ (R+L)/(L-R),  (T+B)/(B-T),  0.0f,   1.0f },
	};
	// clang-format on

	m_imgui.ps.Bind();
	m_imgui.ps.UniformMatrix4fv(0, &ortho_projection[0][0]);
	IASetVAO(m_imgui.vao);
	OMSetBlendState(true, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_FUNC_ADD);
	OMSetDepthStencilState(m_convert.dss);
	PSSetSamplerState(m_convert.ln);

	// Need to flip the scissor due to lower-left on the window framebuffer
	GSVector4i last_scissor = GSVector4i::xffffffff();

	// Render command lists
	for (int n = 0; n < draw_data->CmdLists.Size; n++)
	{
		const ImDrawList* cmd_list = draw_data->CmdLists[n];

		// Different vertex format.
		u32 vertex_start;
		{
			const u32 size = static_cast<u32>(cmd_list->VtxBuffer.Size) * sizeof(ImDrawVert);
			auto res = m_vertex_stream_buffer->Map(sizeof(ImDrawVert), size);
			std::memcpy(res.pointer, cmd_list->VtxBuffer.Data, size);
			vertex_start = res.index_aligned;
			m_vertex_stream_buffer->Unmap(size);
		}

		IASetIndexBuffer(cmd_list->IdxBuffer.Data, cmd_list->IdxBuffer.Size);

		for (int cmd_i = 0; cmd_i < cmd_list->CmdBuffer.Size; cmd_i++)
		{
			const ImDrawCmd* pcmd = &cmd_list->CmdBuffer[cmd_i];
			pxAssert(!pcmd->UserCallback);

			const GSVector4 clip = GSVector4::load<false>(&pcmd->ClipRect);
			if ((clip.zwzw() <= clip.xyxy()).mask() != 0)
				continue;

			// Apply scissor/clipping rectangle (Y is inverted in OpenGL)
			const GSVector4i iclip = GSVector4i(clip);
			if (!last_scissor.eq(iclip))
			{
				glScissor(iclip.x, m_window_info.surface_height - iclip.w, iclip.width(), iclip.height());
				last_scissor = iclip;
			}

			// Since we don't have the GSTexture...
			const GLuint texture_id = static_cast<GLuint>(pcmd->GetTexID());
			if (GLState::tex_unit[0] != texture_id)
			{
				GLState::tex_unit[0] = texture_id;
				glBindTextureUnit(0, texture_id);
			}

			FlushPendingStreamBuffers();
			glDrawElementsBaseVertex(GL_TRIANGLES, (GLsizei)pcmd->ElemCount, GL_UNSIGNED_SHORT,
				(void*)(intptr_t)((pcmd->IdxOffset + m_index.start) * sizeof(ImDrawIdx)), pcmd->VtxOffset + vertex_start);
		}

		g_perfmon.Put(GSPerfMon::DrawCalls, cmd_list->CmdBuffer.Size);
	}

	IASetVAO(m_vao);
	glScissor(GLState::scissor.x, GLState::scissor.y, GLState::scissor.width(), GLState::scissor.height());
}

void GSDeviceOGL::RenderBlankFrame()
{
	glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
	glDisable(GL_SCISSOR_TEST);
	glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
	glClear(GL_COLOR_BUFFER_BIT);
	m_gl_context->SwapBuffers();
	glBindFramebuffer(GL_DRAW_FRAMEBUFFER, GLState::fbo);
	glEnable(GL_SCISSOR_TEST);
}

void GSDeviceOGL::OMAttachRt(GSTexture* rt)
{
	GLState::current_rt = static_cast<GSTextureOGL*>(rt);
	const GLuint id = rt ? static_cast<GSTextureOGL*>(rt)->GetID() : 0;
	GLState::current_rt_id = id;
	if (m_main_fbo_rt_id == id)
		return;
	m_main_fbo_rt_id = id;
	glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, id, 0);
}

void GSDeviceOGL::OMAttachDsAsRt(GSTexture* ds_as_rt)
{
	GLState::current_ds_as_rt = static_cast<GSTextureOGL*>(ds_as_rt);
	const GLuint id = ds_as_rt ? static_cast<GSTextureOGL*>(ds_as_rt)->GetID() : 0;
	GLState::current_ds_as_rt_id = id;
	if (m_main_fbo_ds_as_rt_id == id)
		return;
	m_main_fbo_ds_as_rt_id = id;
	glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, id, 0);
}

void GSDeviceOGL::OMAttachDs(GSTexture* ds)
{
	GLState::current_ds = static_cast<GSTextureOGL*>(ds);
	const GLuint id = ds ? static_cast<GSTextureOGL*>(ds)->GetID() : 0;
	GLState::current_ds_id = id;
	if (m_main_fbo_ds_id == id)
		return;
	m_main_fbo_ds_id = id;

	const GLenum target = m_features.framebuffer_fetch ? GL_DEPTH_ATTACHMENT : GL_DEPTH_STENCIL_ATTACHMENT;
	glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, target, GL_TEXTURE_2D, id, 0);
}

void GSDeviceOGL::OMSetFBO(GLuint fbo)
{
	if (GLState::fbo != fbo)
	{
		GLState::fbo = fbo;
		glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo);
	}
}

void GSDeviceOGL::OMSetDepthStencilState(GSDepthStencilOGL* dss)
{
	dss->SetupDepth();
	dss->SetupStencil();
}

void GSDeviceOGL::OMSetColorMaskState(OMColorMaskSelector sel)
{
	if (sel.wrgba != GLState::wrgba)
	{
		GLState::wrgba = sel.wrgba;

		glColorMaski(0, sel.wr, sel.wg, sel.wb, sel.wa);
	}
}

void GSDeviceOGL::OMUnbindTexture(GSTextureOGL* tex)
{
	if (!tex)
		return;
	const GLuint tex_id = tex->GetID();
	if (tex_id != 0)
	{
		OMUnbindTextureByID(tex_id);
		return;
	}
	if (GLState::current_rt != tex && GLState::current_ds_as_rt != tex && GLState::current_ds != tex)
		return;

	OMSetFBO(m_fbo);
	m_current_rt_fbo = m_fbo;
	if (GLState::current_rt == tex)
		OMAttachRt();
	if (GLState::current_ds_as_rt == tex)
		OMAttachDsAsRt();
	if (GLState::current_ds == tex)
		OMAttachDs();
}

void GSDeviceOGL::OMUnbindTextureByID(GLuint tex_id)
{
	if (tex_id == 0)
		return;

	const GLenum ds_target = m_features.framebuffer_fetch ? GL_DEPTH_ATTACHMENT : GL_DEPTH_STENCIL_ATTACHMENT;
	bool pool_touched = false;
	for (FBOCacheEntry& e : m_fbo_pool)
	{
		if (e.fbo == 0)
			continue;
		const bool mr = (e.rt_id == tex_id);
		const bool mdr = (e.ds_as_rt_id == tex_id);
		const bool md = (e.ds_id == tex_id);
		if (!mr && !mdr && !md)
			continue;
		pool_touched = true;
		OMSetFBO(e.fbo);
		if (mr)
		{
			glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, 0, 0);
			e.rt = nullptr;
			e.rt_id = 0;
		}
		if (mdr)
		{
			glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, 0, 0);
			e.ds_as_rt = nullptr;
			e.ds_as_rt_id = 0;
		}
		if (md)
		{
			glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, ds_target, GL_TEXTURE_2D, 0, 0);
			e.ds = nullptr;
			e.ds_id = 0;
		}
		if (e.fbo == m_current_rt_fbo)
		{
			if (mr) { GLState::current_rt = nullptr; GLState::current_rt_id = 0; }
			if (mdr) { GLState::current_ds_as_rt = nullptr; GLState::current_ds_as_rt_id = 0; }
			if (md) { GLState::current_ds = nullptr; GLState::current_ds_id = 0; }
		}
		e.last_used = 0;
	}

	const bool match_rt = (GLState::current_rt_id == tex_id) || (m_main_fbo_rt_id == tex_id);
	const bool match_ds_as_rt = (GLState::current_ds_as_rt_id == tex_id) || (m_main_fbo_ds_as_rt_id == tex_id);
	const bool match_ds = (GLState::current_ds_id == tex_id) || (m_main_fbo_ds_id == tex_id);
	if (match_rt || match_ds_as_rt || match_ds)
	{
		OMSetFBO(m_fbo);
		m_current_rt_fbo = m_fbo;
		if (match_rt)
			OMAttachRt();
		if (match_ds_as_rt)
			OMAttachDsAsRt();
		if (match_ds)
			OMAttachDs();
	}
	else if (pool_touched && m_current_rt_fbo != 0 && GLState::fbo != m_current_rt_fbo)
	{
		OMSetFBO(m_current_rt_fbo);
	}
}

void GSDeviceOGL::OMSetBlendState(bool enable, GLenum src_factor, GLenum dst_factor, GLenum op,
	GLenum src_factor_alpha, GLenum dst_factor_alpha, bool is_constant, u8 constant)
{
	if (enable)
	{
		if (!GLState::blend)
		{
			GLState::blend = true;
			glEnable(GL_BLEND);
		}

		if (is_constant && GLState::bf != constant)
		{
			GLState::bf = constant;
			const float bf = static_cast<float>(constant) / 128.0f;
			glBlendColor(bf, bf, bf, bf);
		}

		if (GLState::eq_RGB != op)
		{
			GLState::eq_RGB = op;
			glBlendEquationSeparate(op, GL_FUNC_ADD);
		}

		if (GLState::f_sRGB != src_factor || GLState::f_dRGB != dst_factor ||
			GLState::f_sA != src_factor_alpha || GLState::f_dA != dst_factor_alpha)
		{
			GLState::f_sRGB = src_factor;
			GLState::f_dRGB = dst_factor;
			GLState::f_sA = src_factor_alpha;
			GLState::f_dA = dst_factor_alpha;
			glBlendFuncSeparate(src_factor, dst_factor, src_factor_alpha, dst_factor_alpha);
		}
	}
	else
	{
		if (GLState::blend)
		{
			GLState::blend = false;
			glDisable(GL_BLEND);
		}
	}
}

void GSDeviceOGL::OMSetRenderTargets(GSTexture* rt, GSTexture* ds_as_rt, GSTexture* ds, const GSVector4i* scissor)
{
	if (rt != GLState::current_rt || ds_as_rt != GLState::current_ds_as_rt || ds != GLState::current_ds)
		FlushPendingStreamBuffers();
	const bool rt_changed = (rt != GLState::current_rt);
	const bool ds_as_rt_changed = (ds_as_rt != GLState::current_ds_as_rt) ||
		(!m_gl_worker_enabled && ds_as_rt && ds_as_rt->GetState() == GSTexture::State::Cleared); // See note about clearing below.
	const bool ds_changed = (ds != GLState::current_ds);

	// Fast path: when render targets are unchanged and none need clearing, skip redundant FBO/attach/clear/viewport work.
	if (!rt_changed && !ds_as_rt_changed && !ds_changed &&
		(m_gl_worker_enabled ||
			((!rt || rt->GetState() != GSTexture::State::Cleared) &&
			(!ds || ds->GetState() != GSTexture::State::Cleared))))
	{
		// ExecutePendingClear(..., use_write_fbo=true) leaves m_fbo_write bound.
		OMSetFBO(m_current_rt_fbo ? m_current_rt_fbo : m_fbo);
		if (rt || ds_as_rt || ds)
		{
			if (scissor)
				SetScissor(*scissor);
			else
			{
				const GSVector2i size = rt ? rt->GetSize() : (ds_as_rt ? ds_as_rt->GetSize() : ds->GetSize());
				SetScissor(GSVector4i::loadh(size));
			}
		}
		return;
	}

	g_perfmon.Put(GSPerfMon::RenderPasses, static_cast<double>(rt_changed || ds_as_rt_changed || ds_changed));

	const bool sync_needs_clear = !m_gl_worker_enabled &&
		((rt && rt->GetState() == GSTexture::State::Cleared) ||
		 (ds_as_rt && ds_as_rt->GetState() == GSTexture::State::Cleared) ||
		 (ds && ds->GetState() == GSTexture::State::Cleared));

	if (!sync_needs_clear && (rt || ds_as_rt || ds))
	{
		GSTextureOGL* rt_ogl = static_cast<GSTextureOGL*>(rt);
		GSTextureOGL* ds_as_rt_ogl = static_cast<GSTextureOGL*>(ds_as_rt);
		GSTextureOGL* ds_ogl = static_cast<GSTextureOGL*>(ds);
		const GLuint rt_id = rt_ogl ? rt_ogl->GetID() : 0;
		const GLuint ds_as_rt_id = ds_as_rt_ogl ? ds_as_rt_ogl->GetID() : 0;
		const GLuint ds_id = ds_ogl ? ds_ogl->GetID() : 0;

		FBOCacheEntry* hit = nullptr;
		FBOCacheEntry* victim = &m_fbo_pool[0];
		for (FBOCacheEntry& e : m_fbo_pool)
		{
			if (e.fbo != 0 && e.rt_id == rt_id && e.ds_as_rt_id == ds_as_rt_id && e.ds_id == ds_id)
			{
				hit = &e;
				break;
			}
			if (victim->fbo != 0 && (e.fbo == 0 || e.last_used < victim->last_used))
				victim = &e;
		}

		FBOCacheEntry* entry = hit;
		if (hit)
		{
			OMSetFBO(hit->fbo);
			hit->rt = rt_ogl;
			hit->ds_as_rt = ds_as_rt_ogl;
			hit->ds = ds_ogl;
			hit->last_used = ++m_fbo_pool_tick;
		}
		else
		{
			entry = victim;
			if (entry->fbo == 0)
			{
				glGenFramebuffers(1, &entry->fbo);
				entry->draw_buffers = 0;
			}
			OMSetFBO(entry->fbo);
			if (entry->rt_id != rt_id)
			{
				glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, rt_id, 0);
				entry->rt_id = rt_id;
			}
			if (entry->ds_as_rt_id != ds_as_rt_id)
			{
				glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, ds_as_rt_id, 0);
				entry->ds_as_rt_id = ds_as_rt_id;
			}
			if (entry->ds_id != ds_id)
			{
				const GLenum ds_target = m_features.framebuffer_fetch ? GL_DEPTH_ATTACHMENT : GL_DEPTH_STENCIL_ATTACHMENT;
				glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, ds_target, GL_TEXTURE_2D, ds_id, 0);
				entry->ds_id = ds_id;
			}
			entry->rt = rt_ogl;
			entry->ds_as_rt = ds_as_rt_ogl;
			entry->ds = ds_ogl;
			entry->last_used = ++m_fbo_pool_tick;
		}

		m_current_rt_fbo = entry->fbo;
		GLState::current_rt = rt_ogl;
		GLState::current_rt_id = rt_id;
		GLState::current_ds_as_rt = ds_as_rt_ogl;
		GLState::current_ds_as_rt_id = ds_as_rt_id;
		GLState::current_ds = ds_ogl;
		GLState::current_ds_id = ds_id;

		GLState::rt_written = rt_changed;
		GLState::ds_as_rt_written = ds_as_rt_changed;
		GLState::ds_written = ds_changed;

		if (ds)
		{
			if (!m_gl_worker_enabled && !ds_as_rt)
				InvalidateDSAsRT(ds);
			pxAssert(!ds_as_rt || m_ds_as_rt_orig == ds);
		}

		const GSVector2i size = rt ? rt->GetSize() : (ds_as_rt ? ds_as_rt->GetSize() : ds->GetSize());
		SetViewport(size);
		SetScissor(scissor ? *scissor : GSVector4i::loadh(size));

		const u32 new_draw_buffers = GLState::UpdateDrawBuffers();
		if (entry->draw_buffers != new_draw_buffers)
		{
			entry->draw_buffers = new_draw_buffers;
			static constexpr GLenum target[2] = { GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1 };
			glDrawBuffers(new_draw_buffers, target);
		}
		return;
	}

	// Split up to avoid unbind/bind calls when clearing.

	OMSetFBO(m_fbo);
	m_current_rt_fbo = m_fbo;

	GLState::rt_written = false;
	GLState::ds_as_rt_written = false;
	GLState::ds_written = false;

	if (rt)
	{
		OMAttachRt(rt);
		CommitClear(rt, false);
		GLState::rt_written = rt_changed;
	}
	else
		OMAttachRt();

	if (ds_as_rt)
	{
		OMAttachDsAsRt(ds_as_rt);
		// Clearing DS as RT on the main FBO appears to cause problems so use the alternate FBO.
		CommitClear(ds_as_rt, true);
		GLState::ds_as_rt_written = ds_as_rt_changed;
	}
	else
		OMAttachDsAsRt();

	if (ds)
	{
		OMAttachDs(ds);
		CommitClear(ds, false);
		GLState::ds_written = ds_changed;

		// Invalidate DS as RT if we're updating DS alone.
		if (!m_gl_worker_enabled && !ds_as_rt)
			InvalidateDSAsRT(ds);

		// Make sure something didn't go wrong with DS as RT caching.
		pxAssert(!ds_as_rt || m_ds_as_rt_orig == ds);
	}
	else
		OMAttachDs();

	if (rt || ds_as_rt || ds)
	{
		const GSVector2i size = rt ? rt->GetSize() : (ds_as_rt ? ds_as_rt->GetSize() : ds->GetSize());
		SetViewport(size);
		SetScissor(scissor ? *scissor : GSVector4i::loadh(size));
	}

	const u32 main_draw_buffers = GLState::UpdateDrawBuffers();
	if (m_main_fbo_draw_buffers != main_draw_buffers)
	{
		m_main_fbo_draw_buffers = main_draw_buffers;
		// Always write to the first and second buffer
		static constexpr GLenum target[2] = { GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1 };
		glDrawBuffers(main_draw_buffers, target);
	}
}

void GSDeviceOGL::SetViewport(const GSVector2i& viewport)
{
	if (GLState::viewport != viewport)
	{
		GLState::viewport = viewport;
		glViewport(0, 0, viewport.x, viewport.y);
	}
}

void GSDeviceOGL::SetScissor(const GSVector4i& scissor)
{
	if (!GLState::scissor.eq(scissor))
	{
		GLState::scissor = scissor;
		glScissor(scissor.x, scissor.y, scissor.width(), scissor.height());
	}
}

void GSDeviceOGL::SetupPipeline(const ProgramSelector& psel_in)
{
	const bool canon_zonly = Armee2CanonZOnlyEnabled() && psel_in.ps.no_color && psel_in.ps.no_color1 && psel_in.ps.date == 0;
	ProgramSelector canon_psel;
	const ProgramSelector* psel_ptr = &psel_in;
	if (canon_zonly || psel_in.vs.tme || (psel_in.ps.tfx == 4 && psel_in.vs.fst)) [[unlikely]]
	{
		canon_psel = psel_in;
		canon_psel.vs.tme = 0; // GenGlslHeader hardcodes #define VS_TME 0
		if (canon_zonly)
			Armee2CanonicalizeNoColorPS(canon_psel.ps);
		if (canon_psel.ps.tfx == 4)
		{
			canon_psel.vs.fst = 0; // VSout.t_int.zw unused when !NEEDS_TEX
			if (canon_zonly && canon_psel.ps.atst == GSHWDrawConfig::PS_ATST::NONE)
				canon_psel.vs.iip = 0;
		}
		else if (canon_zonly && canon_psel.ps.tfx == 1 && canon_psel.ps.tcc == 1 && !canon_psel.ps.shuffle &&
			canon_psel.ps.aa1 != GSHWDrawConfig::PS_AA1::LINE && canon_psel.ps.aa1 != GSHWDrawConfig::PS_AA1::TRIANGLE)
		{
			canon_psel.vs.iip = 0;
		}
		psel_ptr = &canon_psel;
	}
	const ProgramSelector& psel = *psel_ptr;

	if (m_last_program && m_last_psel == psel)
	{
		m_last_program->Bind();
		return;
	}

	const u64 ps_lo = psel.ps.key_lo;
	const u64 ps_hi = psel.ps.key_hi;
	const u8 vs_k = psel.vs.key;
	const u32 slot = Armee2HashProg(ps_lo, ps_hi, vs_k);
	ProgDirectEntry& e = s_prog_mru.entries[slot];
	if (e.prog && e.key_lo == ps_lo && e.key_hi == ps_hi && e.vs == vs_k)
	{
		m_last_psel = psel;
		m_last_program = e.prog;
		m_last_program->Bind();
		return;
	}

	auto it = m_programs.find(psel);
	if (it != m_programs.end())
	{
		m_last_psel = psel;
		m_last_program = &it->second;
		e.key_lo = ps_lo;
		e.key_hi = ps_hi;
		e.vs = vs_k;
		e.prog = &it->second;
		it->second.Bind();
		return;
	}

	const std::string vs(GetVSSource(psel.vs));
	const std::string ps(GetPSSource(psel.ps));

	GLProgram prog;
	m_shader_cache.GetProgram(&prog, vs, ps);
	it = m_programs.emplace(psel, std::move(prog)).first;
	m_last_psel = psel;
	m_last_program = &it->second;
	e.key_lo = ps_lo;
	e.key_hi = ps_hi;
	e.vs = vs_k;
	e.prog = &it->second;
	it->second.Bind();
}

void GSDeviceOGL::SetupSampler(PSSamplerSelector ssel)
{
	PSSetSamplerState(m_ps_ss[ssel.key]);
}

GLuint GSDeviceOGL::GetPaletteSamplerID()
{
	return m_palette_ss;
}

void GSDeviceOGL::SetupOM(OMDepthStencilSelector dssel)
{
	OMSetDepthStencilState(m_om_dss[dssel.key]);
}

// clang-format off
static constexpr std::array<GLenum, 16> s_gl_blend_factors = { {
	GL_SRC_COLOR, GL_ONE_MINUS_SRC_COLOR, GL_DST_COLOR, GL_ONE_MINUS_DST_COLOR,
	GL_SRC1_COLOR, GL_ONE_MINUS_SRC1_COLOR, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA,
	GL_DST_ALPHA, GL_ONE_MINUS_DST_ALPHA, GL_SRC1_ALPHA, GL_ONE_MINUS_SRC1_ALPHA,
	GL_CONSTANT_COLOR, GL_ONE_MINUS_CONSTANT_COLOR, GL_ONE, GL_ZERO
} };
static constexpr std::array<GLenum, 3> s_gl_blend_ops = { {
		GL_FUNC_ADD, GL_FUNC_SUBTRACT, GL_FUNC_REVERSE_SUBTRACT
} };
// clang-format on

void GSDeviceOGL::RenderHW(GSHWDrawConfig& config)
{
	if (ShouldDispatchGL())
	{
		if (config.ds && !config.ps.IsFeedbackLoopDepth())
			InvalidateDSAsRT(config.ds);
		const bool barriers_ok = (!config.require_one_barrier && !config.require_full_barrier) || m_features.texture_barrier;
		const bool can_async =
			!config.ps.colclip_hw &&
			config.destination_alpha != GSHWDrawConfig::DestinationAlphaMode::PrimIDTracking &&
			!config.ps.IsFeedbackLoopDepth() &&
			(config.rt || config.ds) &&
			barriers_ok &&
			!GetColorClipTexture() &&
			config.nverts > 0 && config.nindices > 0;
		EnqueuePendingClear(config.rt, true);
		EnqueuePendingClear(config.ds, true);
		EnqueuePendingClear(config.tex, true);
		EnqueuePendingClear(config.pal, true);
		if (can_async)
		{
			EnqueueRenderHW(config);
			return;
		}
		if (config.ps.IsFeedbackLoopDepth())
			EnqueuePendingClear(m_ds_as_rt, true);
		if (GSTexture* cc = GetColorClipTexture())
			EnqueuePendingClear(cc, true);
		RunOnGLThread([this, &config] { RenderHWImpl(config); }, 1);
		return;
	}
	RenderHWImpl(config);
}

void GSDeviceOGL::RenderHWImpl(GSHWDrawConfig& config)
{
	const u64 t0 = Armee2GLProfileEnabled() ? Armee2GLThreadNs() : 0;
	struct RhwProfGuard
	{
		u64 start;
		~RhwProfGuard()
		{
			if (start)
			{
				s_prof_rhw_ns += Armee2GLThreadNs() - start;
				s_prof_rhw_cnt++;
				Armee2GLProfFlush();
			}
		}
	} _prof_guard{t0};

	if (!GLState::scissor.eq(config.scissor))
	{
		glScissor(config.scissor.x, config.scissor.y, config.scissor.width(), config.scissor.height());
		GLState::scissor = config.scissor;
	}

	if (!m_gl_worker_enabled && config.tex && (m_features.texture_barrier || (config.tex != config.rt)))
	{
		GSTextureOGL* T = static_cast<GSTextureOGL*>(config.tex);
		if (T->IsRenderTargetOrDepthStencil() && T->GetState() != GSTexture::State::Dirty)
			CommitClear(config.tex, true);
	}
	if (!m_gl_worker_enabled && config.pal)
	{
		GSTextureOGL* T = static_cast<GSTextureOGL*>(config.pal);
		if (T->IsRenderTargetOrDepthStencil() && T->GetState() != GSTexture::State::Dirty)
			CommitClear(config.pal, true);
	}

	const GSVector2i rtsize = (config.rt ? config.rt : config.ds)->GetSize();
	GSTexture* colclip_rt = g_gs_device->GetColorClipTexture();
	GSTexture* draw_rt = config.rt;
	GSTexture* draw_ds = config.ds;
	GSTexture* draw_ds_as_rt = config.ps.IsFeedbackLoopDepth() ? m_ds_as_rt : nullptr;
	GSTexture* draw_rt_clone = nullptr;
	GSTexture* draw_ds_clone = nullptr;
	GSTexture* primid_texture = nullptr;

	if (colclip_rt)
	{
		if (config.colclip_mode == GSHWDrawConfig::ColClipMode::EarlyResolve)
		{
			const GSVector2i size = config.rt->GetSize();
			const GSVector4 dRect(config.colclip_update_area);
			const GSVector4 sRect = dRect / GSVector4(size.x, size.y).xyxy();
			StretchRect(colclip_rt, sRect, config.rt, dRect, ShaderConvert::COLCLIP_RESOLVE, Nearest);
			Recycle(colclip_rt);

			g_gs_device->SetColorClipTexture(nullptr);

			colclip_rt = nullptr;
		}
		else
		{
			config.ps.colclip_hw = 1;
		}
	}

	if (config.ps.colclip_hw)
	{
		if (!colclip_rt)
		{
			config.colclip_update_area = config.drawarea;

			colclip_rt = CreateFeedbackTarget(rtsize.x, rtsize.y, m_rgba16_unorm_hw_blend ? GSTexture::Format::ColorClip : GSTexture::Format::ColorHDR, false);

			if (!colclip_rt)
			{
				Console.Warning("GL: Failed to allocate ColorClip render target, aborting draw.");

				return;
			}

			g_gs_device->SetColorClipTexture(colclip_rt);

			const GSVector4 dRect = GSVector4((config.colclip_mode == GSHWDrawConfig::ColClipMode::ConvertOnly) ? GSVector4i::loadh(rtsize) : config.drawarea);
			const GSVector4 sRect = dRect / GSVector4(rtsize.x, rtsize.y).xyxy();
			StretchRect(config.rt, sRect, colclip_rt, dRect, ShaderConvert::COLCLIP_INIT, Nearest);
		}

		draw_rt = colclip_rt ? colclip_rt : config.rt;
	}

	// Destination Alpha Setup
	const bool need_barrier = config.require_one_barrier || (config.require_full_barrier && m_features.feedback_loops());
	switch (config.destination_alpha)
	{
		case GSHWDrawConfig::DestinationAlphaMode::Off:
		case GSHWDrawConfig::DestinationAlphaMode::Full:
			break; // No setup
		case GSHWDrawConfig::DestinationAlphaMode::PrimIDTracking:
			primid_texture = InitPrimDateTexture(colclip_rt ? colclip_rt : config.rt, config.drawarea, config.datm);
			if (!primid_texture)
			{
				Console.Warning("GL: Failed to allocate DATE image, aborting draw.");
				return;
			}
			break;
		case GSHWDrawConfig::DestinationAlphaMode::StencilOne:
			if (need_barrier)
			{
				// Cleared after RT bind.
				break;
			}
			[[fallthrough]];
		case GSHWDrawConfig::DestinationAlphaMode::Stencil:
			SetupDATE(colclip_rt ? colclip_rt : config.rt, config.ds, config.datm, config.drawarea);
			break;
	}

	const u64 tp_ia = 0;
	(void)tp_ia;
	if (m_cur_gl_slot && m_cur_gl_slot->direct_vb_ib)
	{
		if (GLState::vao != m_gs_vao)
			IASetVAO(m_gs_vao);
		m_vertex.start = m_cur_gl_slot->v_start;
		m_vertex.count = config.nverts;
		m_index.start = m_cur_gl_slot->i_start;
		m_index.count = config.nindices;

		const u32 vbytes = static_cast<u32>(config.nverts * sizeof(GSVertexPT1));
		const u32 ibytes = static_cast<u32>(config.nindices * sizeof(u16));
		auto mark_dirty = [this](GSDirectRing& r, u64 start_off, u32 bytes, GLuint vao_for_ebo) {
			const u64 wrap = start_off >> __builtin_ctz(r.size);
			const u32 mod = static_cast<u32>(start_off & (r.size - 1u));
			if (r.dirty_end > r.dirty_start && wrap != r.dirty_wrap)
				FlushDirectRing(r, vao_for_ebo);
			r.dirty_wrap = wrap;
			if (mod < r.dirty_start) r.dirty_start = mod;
			if (mod + bytes > r.dirty_end) r.dirty_end = mod + bytes;
		};
		mark_dirty(m_gs_vb, m_cur_gl_slot->v_start_off, vbytes, 0);
		mark_dirty(m_gs_ib, m_cur_gl_slot->i_start_off, ibytes, m_gs_vao);
	}
	else
	{
		IASetVertexBuffer(config.verts, config.nverts, GetVertexAlignment(config.vs.expand));

		if (config.vs.UseFixedExpandIndexBuffer())
		{
			if (GLState::vao != m_expand_vao)
				IASetVAO(m_expand_vao);
			m_index.start = 0;
			m_index.count = config.nindices;
		}
		else if (config.vs.UseVSExpandIndexBuffer())
		{
			if (GLState::vao != m_dummy_vao)
				IASetVAO(m_dummy_vao); // Unbind vertex buffer from IA to prevent unwanted fetches.
			VSSetIndexBuffer(config.indices, config.nindices);
		}
		else
		{
			if (GLState::vao != m_vao)
				IASetVAO(m_vao);
			IASetIndexBuffer(config.indices, config.nindices);
		}
	}

	GLenum topology = 0;
	switch (config.topology)
	{
		case GSHWDrawConfig::Topology::Point:    topology = GL_POINTS;    break;
		case GSHWDrawConfig::Topology::Line:     topology = GL_LINES;     break;
		case GSHWDrawConfig::Topology::Triangle: topology = GL_TRIANGLES; break;
	}
	IASetPrimitiveTopology(topology);

	const bool ps2_active = config.alpha_second_pass.enable;
	const bool canon_en = Armee2CanonZOnlyEnabled();
	const bool p1_zonly_no_atst = canon_en && config.ps.no_color && config.ps.no_color1 &&
		config.ps.date == 0 && config.ps.atst == GSHWDrawConfig::PS_ATST::NONE;
	const bool p2_zonly_no_atst = ps2_active && canon_en && config.alpha_second_pass.ps.no_color &&
		config.alpha_second_pass.ps.no_color1 && config.alpha_second_pass.ps.date == 0 &&
		config.alpha_second_pass.ps.atst == GSHWDrawConfig::PS_ATST::NONE;
	const bool p1_zonly_no_tex = p1_zonly_no_atst || (canon_en && config.ps.no_color && config.ps.no_color1 &&
		config.ps.date == 0 && config.ps.tcc == 0 && !config.ps.shuffle && !config.ps.aem);
	const bool p2_zonly_no_tex = p2_zonly_no_atst || (ps2_active && canon_en && config.alpha_second_pass.ps.no_color &&
		config.alpha_second_pass.ps.no_color1 && config.alpha_second_pass.ps.date == 0 &&
		config.alpha_second_pass.ps.tcc == 0 && !config.alpha_second_pass.ps.shuffle && !config.alpha_second_pass.ps.aem);
	const bool p1_no_tex = (config.ps.tfx == 4) || (config.ps.tex_is_fb != 0) || p1_zonly_no_tex;
	const bool p2_no_tex = !ps2_active || (config.alpha_second_pass.ps.tfx == 4) ||
		(config.alpha_second_pass.ps.tex_is_fb != 0) || p2_zonly_no_tex;
	const bool need_tex = !(p1_no_tex && p2_no_tex);
	const bool need_pal = (!p1_no_tex && config.ps.pal_fmt != 0) ||
		(ps2_active && !p2_no_tex && config.alpha_second_pass.ps.pal_fmt != 0);
	const bool need_sampler = (!p1_no_tex && config.ps.region_rect == 0 && config.ps.channel == 0 && config.ps.depth_fmt == 0) ||
		(ps2_active && !p2_no_tex && config.alpha_second_pass.ps.region_rect == 0 &&
			config.alpha_second_pass.ps.channel == 0 && config.alpha_second_pass.ps.depth_fmt == 0);

	if (need_tex && config.tex && (m_features.texture_barrier || config.tex_hazard == GSHWDrawConfig::TEX_HAZARD_NONE))
	{
		const GLuint id = static_cast<GSTextureOGL*>(config.tex)->GetID();
		if (GLState::tex_unit[TEXTURE_TEXTURE] != id)
		{
			GLState::tex_unit[TEXTURE_TEXTURE] = id;
			glBindTextureUnit(TEXTURE_TEXTURE, id);
		}
	}
	if (need_pal && config.pal)
	{
		const GLuint id = static_cast<GSTextureOGL*>(config.pal)->GetID();
		if (GLState::tex_unit[TEXTURE_PALETTE] != id)
		{
			GLState::tex_unit[TEXTURE_PALETTE] = id;
			glBindTextureUnit(TEXTURE_PALETTE, id);
		}
	}
	if (m_features.texture_barrier && (config.require_one_barrier || config.require_full_barrier))
		PSSetShaderResource(TEXTURE_RT, colclip_rt ? colclip_rt : config.rt);
	if (m_features.texture_barrier && (config.require_one_barrier || config.require_full_barrier) && config.ps.IsFeedbackLoopDepth())
		PSSetShaderResource(TEXTURE_DEPTH, m_features.depth_feedback ? config.ds : draw_ds_as_rt);

	if (need_sampler)
	{
		const GLuint ss = m_ps_ss[config.sampler.key];
		if (GLState::ps_ss != ss)
		{
			GLState::ps_ss = ss;
			glBindSampler(0, ss);
		}
	}

	const bool use_enq_cb = m_cur_gl_slot && m_cur_gl_slot->cb_hashed;
	if (!use_enq_cb)
	{
		m_vs_cb_override_dirty = true;
		m_ps_cb_override_dirty = true;
	}
	if (!use_enq_cb || m_cur_gl_slot->vs_cb_dirty || m_vs_cb_override_dirty)
	{
		if (use_enq_cb)
			m_vs_cb_override_dirty = false;
		if (m_vs_cb_cache.Update(config.cb_vs))
			VSSetUniformBuffer(m_vs_cb_cache);
	}
	const bool p1_no_ps_cb = p1_zonly_no_atst && !config.ps.zclamp && !config.ps.zfloor && !config.ps.IsFeedbackLoopDepth();
	const bool p2_no_ps_cb = !ps2_active || (p2_zonly_no_atst && !config.alpha_second_pass.ps.zclamp &&
		!config.alpha_second_pass.ps.zfloor && !config.alpha_second_pass.ps.IsFeedbackLoopDepth());
	if (!(p1_no_ps_cb && p2_no_ps_cb))
	{
		if (!use_enq_cb || m_cur_gl_slot->ps_cb_dirty || m_ps_cb_override_dirty)
		{
			const bool was_override = m_ps_cb_override_dirty;
			if (use_enq_cb)
				m_ps_cb_override_dirty = false;
			if (m_ps_cb_cache.Update(config.cb_ps))
			{
				const u32 tag = (use_enq_cb && !was_override) ? m_cur_gl_slot->ps_cb_hash : Armee2HashUBO(m_ps_cb_cache);
				WriteToStreamBufferCached<g_ps_cb_index>(m_uniform_stream_buffer.get(), s_ps_ubo_ring,
					static_cast<u32>(m_uniform_buffer_alignment), m_ubo_align_mask, m_ps_cb_cache, tag);
			}
		}
	}
	else if (!use_enq_cb || m_cur_gl_slot->ps_cb_dirty)
	{
		m_ps_cb_override_dirty = true;
	}

	ProgramSelector psel;
	psel.vs = config.vs;
	psel.vs.tme = 0; // GenGlslHeader hardcodes #define VS_TME 0
	psel.ps.key_hi = config.ps.key_hi;
	psel.ps.key_lo = config.ps.key_lo;

	SetupPipeline(psel);

	// In Time Crisis:
	// 1. Fullscreen sprite reads depth and writes alpha (rt_hazard_barrier true from config.ds == config.tex)
	// 2. Fullscreen sprite writes gray, rta hw blend blends based on dst alpha.
	// On Nvidia, 2 seems to not pick up the data written by 1 unless we add a second barrier.
	// Pretty sure GL is supposed to guarantee that the blend unit is coherent with previous pixel write out, so calling this a bug.
	bool broken_blend_coherency_barrier = false;
	if (m_bugs.broken_blend_coherency)
		broken_blend_coherency_barrier = (config.IsFeedbackLoopRT(psel.ps) || psel.ps.blend_c == 1) && GLState::current_rt == config.rt;
	if (config.require_one_barrier || !m_features.texture_barrier)
	{
		broken_blend_coherency_barrier = false;
	}

	// additional non-pipeline config stuff
	const bool point_size_enabled = config.vs.point_size;
	if (GLState::point_size != point_size_enabled)
	{
		if (point_size_enabled)
			glEnable(GL_PROGRAM_POINT_SIZE);
		else
			glDisable(GL_PROGRAM_POINT_SIZE);
		GLState::point_size = point_size_enabled;
	}
	if (config.topology == GSHWDrawConfig::Topology::Line)
	{
		const float line_width = config.line_expand ? config.cb_ps.ScaleFactor.z : 1.0f;
		if (GLState::line_width != line_width)
		{
			GLState::line_width = line_width;
			glLineWidth(line_width);
		}
	}

	if (primid_texture)
	{
		GL_PUSH("Destination Alpha PrimID Init");

		OMSetRenderTargets(primid_texture, nullptr, config.ds, &config.scissor);
		OMColorMaskSelector mask;
		mask.wrgba = 0;
		mask.wr = true;
		OMSetColorMaskState(mask);
		OMSetBlendState(true, GL_ONE, GL_ONE, GL_MIN);
		OMDepthStencilSelector dss = config.depth;
		dss.zwe = 0; // Don't write depth
		SetupOM(dss);

		// Compute primitiveID max that pass the date test (Draw without barrier)
		Draw(config);

		psel.ps.date = 3;
		config.alpha_second_pass.ps.date = 3;
		SetupPipeline(psel);
		PSSetShaderResource(TEXTURE_PRIMID, primid_texture);
	}

	if (draw_ds_as_rt)
	{
		// We must clear the blend equation of any dual source blending factors or
		// it may interact badly with MRTs, even if blending is disabled.
		OMSetBlendState(true);
	}

	// Inline fast-path: skip virtual Map/Unmap/memcmp/glBindBufferRange when blend is already disabled.
	if (config.blend.IsEffective(config.colormask))
	{
		OMSetBlendState(config.blend.enable, s_gl_blend_factors[config.blend.src_factor],
			s_gl_blend_factors[config.blend.dst_factor], s_gl_blend_ops[config.blend.op],
			s_gl_blend_factors[config.blend.src_factor_alpha], s_gl_blend_factors[config.blend.dst_factor_alpha],
			config.blend.constant_enable, config.blend.constant);
	}
	else if (GLState::blend && (config.colormask.wrgba != 0 || draw_ds_as_rt))
	{
		OMSetBlendState();
	}

	// Clear texture binding when it's bound to RT or DS.
	if ((!config.tex || !need_tex) && ((draw_rt && static_cast<GSTextureOGL*>(draw_rt)->GetID() == GLState::tex_unit[0]) ||
		(draw_ds && static_cast<GSTextureOGL*>(draw_ds)->GetID() == GLState::tex_unit[0])))
		PSSetShaderResource(TEXTURE_TEXTURE, nullptr);

	// Avoid changing framebuffer just to switch from rt+depth to rt and vice versa.
	bool fb_optimization_needs_barrier = false;
	if (!(draw_rt || draw_ds_as_rt) && draw_ds && GLState::current_rt && config.tex != GLState::current_rt && GLState::current_rt->GetSize() == draw_ds->GetSize())
	{
		draw_rt = GLState::current_rt;
		fb_optimization_needs_barrier = !GLState::rt_written && GLState::current_ds == draw_ds;
	}
	else if (!(draw_ds || draw_ds_as_rt) && draw_rt && GLState::current_ds && config.tex != GLState::current_ds && GLState::current_ds->GetSize() == draw_rt->GetSize())
	{
		draw_ds = GLState::current_ds;
		fb_optimization_needs_barrier = !GLState::ds_written && GLState::current_rt == draw_rt;
	}

	// Be careful of the rt already being bound and the blend using the RT without a barrier.
	if (fb_optimization_needs_barrier && broken_blend_coherency_barrier)
	{
		// Ensure all depth writes are finished before sampling
		GL_INS("GL: Texture barrier to flush depth or rt before reading");
		g_perfmon.Put(GSPerfMon::Barriers, 1);
		FlushPendingStreamBuffers();
		glTextureBarrier();
	}

	const bool rt_feedbackloop_pass1 = config.IsFeedbackLoopRT(config.ps);
	const bool rt_feedbackloop_pass2 = config.IsFeedbackLoopRT(config.alpha_second_pass.ps);
	if (draw_rt && !m_features.texture_barrier && (((config.require_one_barrier || (config.require_full_barrier && m_features.multidraw_fb_copy)) &&
		(rt_feedbackloop_pass1 || rt_feedbackloop_pass2))))
	{
		// Requires a copy of the RT.
		draw_rt_clone = CreateTexture(rtsize.x, rtsize.y, 1, draw_rt->GetFormat(), true);

		if (!draw_rt_clone)
			Console.Warning("GL: Failed to allocate temp texture for RT copy.");
	}

	const bool ds_feedbackloop_pass1 = config.ps.IsFeedbackLoopDepth();
	const bool ds_feedbackloop_pass2 = config.alpha_second_pass.ps.IsFeedbackLoopDepth();
	if (draw_ds && !m_features.texture_barrier && m_features.depth_feedback &&
		(config.require_one_barrier || (config.require_full_barrier && m_features.multidraw_fb_copy)) && (ds_feedbackloop_pass1 || ds_feedbackloop_pass2))
	{
		// Requires a copy of the DS.
		draw_ds_clone = CreateTexture(rtsize.x, rtsize.y, 1, draw_ds->GetFormat(), true);

		if (!draw_ds_clone)
			Console.Warning("GL: Failed to allocate temp texture for DS copy.");
	}

	OMSetRenderTargets(draw_rt, draw_ds_as_rt, draw_ds, &config.scissor);
	if (config.colormask.wrgba != GLState::wrgba)
		OMSetColorMaskState(config.colormask);
	SetupOM(config.depth);

	// Clear stencil as close as possible to the RT bind, to avoid framebuffer swaps.
	if (config.destination_alpha == GSHWDrawConfig::DestinationAlphaMode::StencilOne && need_barrier)
	{
		constexpr GLint clear_color = 1;
		glClearBufferiv(GL_STENCIL, 0, &clear_color);
	}

	SendHWDraw(config, rt_feedbackloop_pass1 ? draw_rt_clone : nullptr, draw_rt, ds_feedbackloop_pass1 ? draw_ds_clone : nullptr, draw_ds,
		config.require_one_barrier, config.require_full_barrier);

	if (config.blend_multi_pass.enable)
	{
		if (config.blend.IsEffective(config.colormask))
		{
			OMSetBlendState(config.blend_multi_pass.blend.enable, s_gl_blend_factors[config.blend_multi_pass.blend.src_factor],
				s_gl_blend_factors[config.blend_multi_pass.blend.dst_factor], s_gl_blend_ops[config.blend_multi_pass.blend.op],
				s_gl_blend_factors[config.blend_multi_pass.blend.src_factor_alpha], s_gl_blend_factors[config.blend_multi_pass.blend.dst_factor_alpha],
				config.blend_multi_pass.blend.constant_enable, config.blend_multi_pass.blend.constant);
		}
		else
		{
			OMSetBlendState();
		}
		psel.ps.no_color1 = config.blend_multi_pass.no_color1;
		psel.ps.blend_hw = config.blend_multi_pass.blend_hw;
		psel.ps.dither = config.blend_multi_pass.dither;
		SetupPipeline(psel);
		Draw(config);
	}

	if (config.alpha_second_pass.enable)
	{
		// cbuffer will definitely be dirty if aref changes, no need to check it
		if (config.cb_ps.FogColor_AREF.a != config.alpha_second_pass.ps_aref)
		{
			config.cb_ps.FogColor_AREF.a = config.alpha_second_pass.ps_aref;
			m_ps_cb_cache = config.cb_ps;
			m_ps_cb_override_dirty = true;
			WriteToStreamBufferCached<g_ps_cb_index>(m_uniform_stream_buffer.get(), s_ps_ubo_ring,
				static_cast<u32>(m_uniform_buffer_alignment), m_ubo_align_mask, m_ps_cb_cache, Armee2HashUBO(m_ps_cb_cache));
		}

		psel.ps = config.alpha_second_pass.ps;
		SetupPipeline(psel);
		OMSetColorMaskState(config.alpha_second_pass.colormask);
		if (config.blend.IsEffective(config.alpha_second_pass.colormask))
		{
			OMSetBlendState(config.blend.enable, s_gl_blend_factors[config.blend.src_factor],
				s_gl_blend_factors[config.blend.dst_factor], s_gl_blend_ops[config.blend.op],
				s_gl_blend_factors[config.blend.src_factor_alpha], s_gl_blend_factors[config.blend.dst_factor_alpha],
				config.blend.constant_enable, config.blend.constant);
		}
		else if (config.alpha_second_pass.colormask.wrgba != 0 || draw_ds_as_rt)
		{
			OMSetBlendState();
		}
		const bool one_barrier = config.alpha_second_pass.require_one_barrier && m_features.feedback_loops();
		SetupOM(config.alpha_second_pass.depth);
		SendHWDraw(config, rt_feedbackloop_pass2 ? draw_rt_clone : nullptr, draw_rt, ds_feedbackloop_pass2 ? draw_ds_clone : nullptr, draw_ds,
			one_barrier, config.alpha_second_pass.require_full_barrier);
	}

	if (colclip_rt)
	{
		config.colclip_update_area = config.colclip_update_area.runion(config.drawarea);

		if ((config.colclip_mode == GSHWDrawConfig::ColClipMode::ResolveOnly || config.colclip_mode == GSHWDrawConfig::ColClipMode::ConvertAndResolve))
		{
			const GSVector2i size = config.rt->GetSize();
			const GSVector4 dRect(config.colclip_update_area);
			const GSVector4 sRect = dRect / GSVector4(size.x, size.y).xyxy();
			StretchRect(colclip_rt, sRect, config.rt, dRect, ShaderConvert::COLCLIP_RESOLVE, Nearest);
			Recycle(colclip_rt);

			g_gs_device->SetColorClipTexture(nullptr);
		}
	}

	if (draw_rt_clone)
		Recycle(draw_rt_clone);
	if (draw_ds_clone)
		Recycle(draw_ds_clone);
	if (primid_texture)
		Recycle(primid_texture);

	// Advance direct ring consumed high-water mark ONLY AFTER all draws reading this slot
	// have been submitted to GL, so ServiceDirectRing never fences a block pre-draw!
	if (m_cur_gl_slot && m_cur_gl_slot->direct_vb_ib)
	{
		const u64 v_end = m_cur_gl_slot->v_start_off + static_cast<u64>(config.nverts) * sizeof(GSVertexPT1);
		const u64 i_end = m_cur_gl_slot->i_start_off + static_cast<u64>(config.nindices) * sizeof(u16);
		if (v_end > m_gs_vb.consumed) m_gs_vb.consumed = v_end;
		if (i_end > m_gs_ib.consumed) m_gs_ib.consumed = i_end;
	}
}

void GSDeviceOGL::FeedbackCopyAndBind(const GSHWDrawConfig& config,
	GSTexture* rt, GSTexture* rt_clone, GSTexture* ds, GSTexture* ds_clone, const GSVector4i& copyarea)
{
	if (rt_clone)
	{
		CopyRect(rt, rt_clone, copyarea, copyarea.left, copyarea.top);
		PSSetShaderResource(2, rt_clone);
		if (config.tex_hazard == GSHWDrawConfig::TEX_HAZARD_RT)
			PSSetShaderResource(0, rt_clone);
	}
	if (ds_clone)
	{
		CopyRect(ds, ds_clone, copyarea, copyarea.left, copyarea.top);
		PSSetShaderResource(4, ds_clone);
		if (config.tex_hazard == GSHWDrawConfig::TEX_HAZARD_DEPTH)
			PSSetShaderResource(0, ds_clone);
	}
}

// Choose the best copy area based on the hazards and whether we need RT and/or DS copies.
void GSDeviceOGL::FeedbackCopyAndBind(const GSHWDrawConfig& config,
	GSTexture* rt, GSTexture* rt_clone, GSTexture* ds, GSTexture* ds_clone,
	const GSVector4i& copyarea, const GSVector4i& samplearea)
{
	const GSVector4i rtsize = (rt ? rt : ds)->GetRect();

	if (config.tex_hazard != GSHWDrawConfig::TEX_HAZARD_NONE)
	{
		const GSVector4i union_rect = config.drawarea.runion(config.samplearea);
		const u32 size_union = union_rect.width() * union_rect.height();
		const u32 size_indiv = config.drawarea.width() * config.drawarea.height() +
			config.samplearea.width() * config.samplearea.height();

		// Do an individual copy if the union is larger than the sum of individual areas.
		if (size_union > size_indiv)
		{
			FeedbackCopyAndBind(config, rt, rt_clone, ds, ds_clone, ProcessCopyArea(rtsize, config.drawarea));
			FeedbackCopyAndBind(config, rt, rt_clone, ds, ds_clone, ProcessCopyArea(rtsize, config.samplearea));
		}
		else
		{
			FeedbackCopyAndBind(config, rt, rt_clone, ds, ds_clone, ProcessCopyArea(rtsize, union_rect));
		}
	}
	else
	{
		// No RT/DS hazards so just need the draw area.
		FeedbackCopyAndBind(config, rt, rt_clone, ds, ds_clone, ProcessCopyArea(rtsize, config.drawarea));
	}
}

void GSDeviceOGL::SendHWDraw(const GSHWDrawConfig& config,
	GSTexture* draw_rt_clone, GSTexture* draw_rt, GSTexture* draw_ds_clone, GSTexture* draw_ds,
	const bool one_barrier, const bool full_barrier)
{
#ifdef PCSX2_DEVBUILD
	if ((one_barrier || full_barrier) && !(config.IsFeedbackLoopRT(config.ps) || config.IsFeedbackLoopDepth(config.ps))) [[unlikely]]
		Console.Warning("OpenGL: Possible unnecessary barrier detected.");
#endif

	if (full_barrier)
	{
		pxAssert(config.drawlist && !config.drawlist->empty());
		
		const u32 indices_per_prim = config.indices_per_prim;
		const u32 draw_list_size = static_cast<u32>(config.drawlist->size());

		if (m_features.texture_barrier)
			g_perfmon.Put(GSPerfMon::Barriers, static_cast<u32>(draw_list_size));
		else
			pxAssert(config.drawlist_bbox && static_cast<u32>(config.drawlist_bbox->size()) == draw_list_size);

		if (!m_features.texture_barrier && config.tex_hazard != config.TEX_HAZARD_NONE)
			FeedbackCopyAndBind(config, draw_rt, draw_rt_clone, draw_ds, draw_ds_clone, config.samplearea);

		for (u32 n = 0, p = 0; n < draw_list_size; n++)
		{
			const u32 count = config.drawlist->at(n) * indices_per_prim;

			if (m_features.texture_barrier)
			{
				FlushPendingStreamBuffers();
		glTextureBarrier();
			}
			else
			{
				const GSVector4i bbox = config.drawlist_bbox->at(n).rintersect(config.drawarea);
				FeedbackCopyAndBind(config, draw_rt, draw_rt_clone, draw_ds, draw_ds_clone, bbox);
			}

			Draw(config, p, count);
			p += count;
		}

		return;
	}

	if (one_barrier)
	{
		if (m_features.texture_barrier)
		{
			g_perfmon.Put(GSPerfMon::Barriers, 1);
			FlushPendingStreamBuffers();
		glTextureBarrier();
		}
		else
		{
			// Optimization: For alpha second pass we can reuse the copy snapshot from the first pass.
			FeedbackCopyAndBind(config, draw_rt, draw_rt_clone, draw_ds, draw_ds_clone, config.drawarea, config.samplearea);
		}
	}

	Draw(config);
}

// Note: used as a callback of DebugMessageCallback. Don't change the signature
void GSDeviceOGL::DebugMessageCallback(GLenum gl_source, GLenum gl_type, GLuint id, GLenum gl_severity, GLsizei gl_length, const GLchar* gl_message, const void* userParam)
{
	std::string message(gl_message, gl_length >= 0 ? gl_length : strlen(gl_message));
	std::string type, severity, source;
	switch (gl_type)
	{
		case GL_DEBUG_TYPE_ERROR_ARB               : type = "Error"; break;
		case GL_DEBUG_TYPE_DEPRECATED_BEHAVIOR_ARB : type = "Deprecated bhv"; break;
		case GL_DEBUG_TYPE_UNDEFINED_BEHAVIOR_ARB  : type = "Undefined bhv"; break;
		case GL_DEBUG_TYPE_PORTABILITY_ARB         : type = "Portability"; break;
		case GL_DEBUG_TYPE_PERFORMANCE_ARB         : type = "Perf"; break;
		case GL_DEBUG_TYPE_OTHER_ARB               : type = "Oth"; break;
		case GL_DEBUG_TYPE_PUSH_GROUP              : return; // Don't print message injected by myself
		case GL_DEBUG_TYPE_POP_GROUP               : return; // Don't print message injected by myself
		default                                    : type = "TTT"; break;
	}
	switch (gl_severity)
	{
		case GL_DEBUG_SEVERITY_HIGH_ARB   : severity = "High"; break;
		case GL_DEBUG_SEVERITY_MEDIUM_ARB : severity = "Mid"; break;
		case GL_DEBUG_SEVERITY_LOW_ARB    : severity = "Low"; break;
		default:
			if (id == 0xFEAD)
				severity = "Cache";
			else if (id == 0xB0B0)
				severity = "REG";
			else if (id == 0xD0D0)
				severity = "EXTRA";
			break;
	}
	switch (gl_source)
	{
		case GL_DEBUG_SOURCE_API_ARB             : source = "API"; break;
		case GL_DEBUG_SOURCE_WINDOW_SYSTEM_ARB   : source = "WINDOW"; break;
		case GL_DEBUG_SOURCE_SHADER_COMPILER_ARB : source = "COMPILER"; break;
		case GL_DEBUG_SOURCE_THIRD_PARTY_ARB     : source = "3rdparty"; break;
		case GL_DEBUG_SOURCE_APPLICATION_ARB     : source = "Application"; break;
		case GL_DEBUG_SOURCE_OTHER_ARB           : source = "Others"; break;
		default                                  : source = "???"; break;
	}

	// Don't spam noisy information on the terminal
	if (gl_severity != GL_DEBUG_SEVERITY_NOTIFICATION && gl_source != GL_DEBUG_SOURCE_APPLICATION)
	{
		Console.Error("T:%s\tID:%d\tS:%s\t=> %s", type.c_str(), GSState::s_n, severity.c_str(), message.c_str());
	}
}

#ifdef ENABLE_OGL_DEBUG
static int s_debugGroupDepth = 0;
#endif
void GSDeviceOGL::PushDebugGroup(const char* fmt, ...)
{
#ifdef ENABLE_OGL_DEBUG
	if (!glPushDebugGroup || !GSConfig.UseDebugDevice)
		return;

	std::va_list ap;
	va_start(ap, fmt);
	const std::string buf(StringUtil::StdStringFromFormatV(fmt, ap));
	va_end(ap);

	if (!buf.empty())
	{
		glPushDebugGroup(GL_DEBUG_SOURCE_APPLICATION, 0xBAD, -1, buf.c_str());

		// Make sure the calls succeed first.
		if (glGetError() == GL_NO_ERROR)
			s_debugGroupDepth++;
	}
#endif
}

void GSDeviceOGL::PopDebugGroup()
{
#ifdef ENABLE_OGL_DEBUG
	if (!glPopDebugGroup || !GSConfig.UseDebugDevice || (s_debugGroupDepth <= 0))
		return;

	glPopDebugGroup();
	s_debugGroupDepth--;
#endif
}

void GSDeviceOGL::InsertDebugMessage(DebugMessageCategory category, const char* fmt, ...)
{
#ifdef ENABLE_OGL_DEBUG
	if (!glDebugMessageInsert || !GSConfig.UseDebugDevice)
		return;

	GLenum type, id, severity;
	switch (category)
	{
	case GSDevice::DebugMessageCategory::Cache:
			type = GL_DEBUG_TYPE_OTHER;
			id = 0xFEAD;
			severity = GL_DEBUG_SEVERITY_NOTIFICATION;
		break;
	case GSDevice::DebugMessageCategory::Reg:
		type = GL_DEBUG_TYPE_OTHER;
		id = 0xB0B0;
		severity = GL_DEBUG_SEVERITY_NOTIFICATION;
		break;
	case GSDevice::DebugMessageCategory::Debug:
		type = GL_DEBUG_TYPE_OTHER;
		id = 0xD0D0;
		severity = GL_DEBUG_SEVERITY_NOTIFICATION;
		break;
	case GSDevice::DebugMessageCategory::Message:
		type = GL_DEBUG_TYPE_ERROR;
		id = 0xDEAD;
		severity = GL_DEBUG_SEVERITY_MEDIUM;
		break;
	case GSDevice::DebugMessageCategory::Performance:
	default:
		type = GL_DEBUG_TYPE_PERFORMANCE;
		id = 0xFEE1;
		severity = GL_DEBUG_SEVERITY_NOTIFICATION;
		break;
	}

	std::va_list ap;
	va_start(ap, fmt);
	const std::string buf(StringUtil::StdStringFromFormatV(fmt, ap));
	va_end(ap);
	if (!buf.empty())
		glDebugMessageInsert(GL_DEBUG_SOURCE_APPLICATION, type, id, severity, buf.size(), buf.c_str());
#endif
}
