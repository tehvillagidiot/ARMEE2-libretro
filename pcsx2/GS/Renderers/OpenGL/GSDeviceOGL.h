// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "GS/Renderers/Common/GSDevice.h"
#include "GS/Renderers/OpenGL/GLProgram.h"
#include "GS/Renderers/OpenGL/GLShaderCache.h"
#include "GS/Renderers/OpenGL/GLState.h"
#include "GS/Renderers/OpenGL/GLStreamBuffer.h"
#include "GS/Renderers/OpenGL/GSTextureOGL.h"
#include "GS/GS.h"

#include "common/HashCombine.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

class GLContext;

class GSDepthStencilOGL
{
	bool m_depth_enable;
	GLenum m_depth_func;
	bool m_depth_mask;
	// Note front face and back might be split but it seems they have same parameter configuration
	bool m_stencil_enable;
	GLenum m_stencil_func;
	GLenum m_stencil_spass_dpass_op;

public:
	GSDepthStencilOGL()
		: m_depth_enable(false)
		, m_depth_func(GL_ALWAYS)
		, m_depth_mask(0)
		, m_stencil_enable(false)
		, m_stencil_func(0)
		, m_stencil_spass_dpass_op(GL_KEEP)
	{
	}

	void EnableDepth() { m_depth_enable = true; }
	void EnableStencil() { m_stencil_enable = true; }

	void SetDepth(GLenum func, bool mask)
	{
		m_depth_func = func;
		m_depth_mask = mask;
	}
	void SetStencil(GLenum func, GLenum pass)
	{
		m_stencil_func = func;
		m_stencil_spass_dpass_op = pass;
	}

	void SetupDepth()
	{
		if (GLState::depth != m_depth_enable)
		{
			GLState::depth = m_depth_enable;
			if (m_depth_enable)
				glEnable(GL_DEPTH_TEST);
			else
				glDisable(GL_DEPTH_TEST);
		}

		if (m_depth_enable)
		{
			if (GLState::depth_func != m_depth_func)
			{
				GLState::depth_func = m_depth_func;
				glDepthFunc(m_depth_func);
			}
			if (GLState::depth_mask != m_depth_mask)
			{
				GLState::depth_mask = m_depth_mask;
				glDepthMask((GLboolean)m_depth_mask);
			}
		}
	}

	void SetupStencil()
	{
		if (GLState::stencil != m_stencil_enable)
		{
			GLState::stencil = m_stencil_enable;
			if (m_stencil_enable)
				glEnable(GL_STENCIL_TEST);
			else
				glDisable(GL_STENCIL_TEST);
		}

		if (m_stencil_enable)
		{
			// Note: here the mask control which bitplane is considered by the operation
			if (GLState::stencil_func != m_stencil_func)
			{
				GLState::stencil_func = m_stencil_func;
				glStencilFunc(m_stencil_func, 1, 1);
			}
			if (GLState::stencil_pass != m_stencil_spass_dpass_op)
			{
				GLState::stencil_pass = m_stencil_spass_dpass_op;
				glStencilOp(GL_KEEP, GL_KEEP, m_stencil_spass_dpass_op);
			}
		}
	}

	bool IsMaskEnable() { return m_depth_mask != GL_FALSE; }
};

class GSDeviceOGL final : public GSDevice
{
	friend class GSTextureOGL;
public:
	using VSSelector = GSHWDrawConfig::VSSelector;
	using PSSelector = GSHWDrawConfig::PSSelector;
	using PSSamplerSelector = GSHWDrawConfig::SamplerSelector;
	using OMDepthStencilSelector = GSHWDrawConfig::DepthStencilSelector;
	using OMColorMaskSelector = GSHWDrawConfig::ColorMaskSelector;

	enum TextureUnit : u32
	{
		TEXTURE_TEXTURE,
		TEXTURE_PALETTE,
		TEXTURE_RT,
		TEXTURE_PRIMID,
		TEXTURE_DEPTH,
	};

	struct alignas(16) ProgramSelector
	{
		PSSelector ps;
		VSSelector vs;
		u8 pad[15];

		__fi bool operator==(const ProgramSelector& p) const
		{
			return ps.key_lo == p.ps.key_lo && ps.key_hi == p.ps.key_hi && vs.key == p.vs.key;
		}
		__fi bool operator!=(const ProgramSelector& p) const { return !(*this == p); }
	};
	static_assert(sizeof(ProgramSelector) == 32, "Program selector is 32 bytes");
	static_assert(offsetof(ProgramSelector, pad) + sizeof(ProgramSelector::pad) == sizeof(ProgramSelector));

	struct ProgramSelectorHash
	{
		__fi std::size_t operator()(const ProgramSelector& p) const noexcept
		{
#if defined(__ARM_FEATURE_CRC32)
			uint32_t h = __crc32cd(0, p.ps.key_lo);
			h = __crc32cd(h, p.ps.key_hi);
			return static_cast<std::size_t>(__crc32cb(h, p.vs.key));
#else
			std::size_t h = 0;
			HashCombine(h, p.vs.key, p.ps.key_hi, p.ps.key_lo);
			return h;
#endif
		}
	};

private:
	static constexpr u8 NUM_TIMESTAMP_QUERIES = 5;
	static constexpr u8 NUM_PIPELINE_STATISTICS_QUERIES = 5;

	std::unique_ptr<GLContext> m_gl_context;

	struct
	{
		bool buggy_pbo              : 1; ///< Avoid PBOs and just use glTextureSubImage2D with immediate data
		bool broken_blend_coherency : 1; ///< Issue on Nvidia GPUs where some blend modes don't seem to be properly coherent, see comment in RenderHW
	} m_bugs;

	bool m_disable_download_pbo = false;
	bool m_rgba16_unorm_hw_blend = false;

	// Whether the context is GL ES rather than desktop GL. ES is missing whole
	// features this renderer otherwise assumes, so it is not a variant of the
	// desktop path so much as a set of holes the code below works around.
	bool m_is_gles = false;
	// Desktop GL always has dual-source blending; ES only has it as an
	// extension. Recorded because the shader header has to say when it is gone.
	bool m_dual_source_blend = true;

	GLuint m_fbo = 0; // frame buffer container
	GLuint m_fbo_read = 0; // frame buffer container only for reading
	GLuint m_fbo_write = 0;	// frame buffer container only for writing

	static constexpr u32 kFBOPoolSize = 16;
	struct FBOCacheEntry
	{
		GLuint fbo = 0;
		GSTextureOGL* rt = nullptr;
		GSTextureOGL* ds_as_rt = nullptr;
		GSTextureOGL* ds = nullptr;
		GLuint rt_id = 0;
		GLuint ds_as_rt_id = 0;
		GLuint ds_id = 0;
		u64 last_used = 0;
		u32 draw_buffers = 0;
	};
	std::array<FBOCacheEntry, kFBOPoolSize> m_fbo_pool = {};
	u64 m_fbo_pool_tick = 0;
	GLuint m_current_rt_fbo = 0;

	// Libretro: there is no window to present into, so the present pass draws
	// into one of these instead and hands it to the frontend. Rotated rather
	// than reused, because the blit the frontend issues from its own context
	// is not ordered against the GS thread's next frame.
	static constexpr u32 kLibretroBackbuffers = 3;
	std::array<std::unique_ptr<GSTextureOGL>, kLibretroBackbuffers> m_libretro_bb;
	u32 m_libretro_bb_idx = 0;
	u64 m_libretro_end_submitted = 0;
	std::atomic<u64> m_libretro_end_completed{0};
	std::atomic<bool> m_libretro_end_waiting{false};
	std::mutex m_libretro_end_mtx;
	std::condition_variable m_libretro_end_cv;
	bool m_context_released = false;

	struct AsyncImGuiVert
	{
		float x, y, u, v;
		u32 col;
	};
	struct AsyncImGuiCmd
	{
		float clip_rect[4];
		GLuint texture_id;
		u32 elem_count;
		u32 idx_offset;
		u32 vtx_offset;
	};
	struct AsyncImGuiList
	{
		std::vector<AsyncImGuiVert> vtx;
		std::vector<u16> idx;
		std::vector<AsyncImGuiCmd> cmds;
	};
	struct AsyncImGuiSnapshot
	{
		std::vector<AsyncImGuiList> lists;
		float width = 0.0f;
		float height = 0.0f;
		bool valid = false;
	};
	std::array<AsyncImGuiSnapshot, 2> m_imgui_snap;

	PresentResult BeginPresentLibretro(u32 bb_idx);
	void EndPresentLibretro(u32 bb_idx, u64 end_id, bool render_imgui, bool imgui_already_rendered);
	void EndPresentLibretroAsync(u32 bb_idx, u64 end_id, u32 snap_idx);
	void RenderImGuiSnapshot(const AsyncImGuiSnapshot& snap);
	void WaitForLibretroPresent(u64 target_id);

public:
	// Libretro: the frontend threw away the context this device's own context
	// shares with, taking the EGL display -- and the driver state both live in
	// -- with it. Give up the context: afterwards this device can only be
	// destroyed, never drawn with.
	//
	// still_valid says whether the frontend has yet to do the deed, which is
	// the difference between unbinding the context properly and not daring to
	// touch it at all. The frontend does not reliably say (RetroArch never
	// calls context_destroy for a GL core when it rebuilds its video driver),
	// so both cases have to work.
	//
	// Returns whether the thread's binding was actually given up, and so
	// whether a replacement device can be built on this thread at all.
	bool AbandonContext(bool still_valid);

private:

	std::unique_ptr<GLStreamBuffer> m_texture_upload_buffer;

	std::unique_ptr<GLStreamBuffer> m_vertex_stream_buffer;
	std::unique_ptr<GLStreamBuffer> m_index_stream_buffer;
	std::unique_ptr<GLStreamBuffer> m_expand_index_stream_buffer;
	GLuint m_expand_ibo = 0;
	GLuint m_vao = 0;
	GLuint m_expand_vao = 0;
	GLuint m_dummy_vao = 0;
	GLenum m_draw_topology = 0;

	std::unique_ptr<GLStreamBuffer> m_uniform_stream_buffer;
	GLint m_uniform_buffer_alignment = 0;
	u32 m_ubo_align_mask = UINT32_MAX;

	struct
	{
		GLProgram ps[2]; // program object
	} m_merge_obj;

	struct
	{
		GLProgram ps[NUM_INTERLACE_SHADERS]; // program object
	} m_interlace;

	struct
	{
		std::string vs;
		std::vector<GLProgram> ps; // program object
		GLuint ln = 0; // sampler object
		GLuint pt = 0; // sampler object
		GSDepthStencilOGL* dss = nullptr;
		GSDepthStencilOGL* dss_write = nullptr;
	} m_convert;

	GLProgram& GetConvertProgram(ShaderConvertSelector shader)
	{
		return m_convert.ps[shader.Index()];
	}

	GLProgram& GetConvertProgram(ShaderConvert shader)
	{
		return m_convert.ps[ShaderConvertSelector(shader).Index()];
	}

	GLProgram m_present[static_cast<int>(PresentShader::Count)];

	struct
	{
		GLProgram ps;
	} m_fxaa;

	struct
	{
		GSDepthStencilOGL* dss = nullptr;
		GLProgram primid_ps[4];
	} m_date;

	struct
	{
		GLProgram ps;
	} m_shadeboost;

	struct
	{
		GLProgram upscale_ps;
		GLProgram sharpen_ps;
	} m_cas;

	struct
	{
		GLProgram ps;
		GLuint vao = 0;
	} m_imgui;

	GLuint m_ps_ss[1 << 8];
	GSDepthStencilOGL* m_om_dss[1 << 5] = {};
	std::unordered_map<ProgramSelector, GLProgram, ProgramSelectorHash> m_programs;
	ProgramSelector m_last_psel = {};
	GLProgram* m_last_program = nullptr;
	GLShaderCache m_shader_cache;

	GLuint m_palette_ss = 0;

	std::array<GLuint, NUM_TIMESTAMP_QUERIES> m_timestamp_queries = {};
	float m_accumulated_gpu_time = 0.0f;
	u8 m_read_timestamp_query = 0;
	u8 m_write_timestamp_query = 0;
	u8 m_waiting_timestamp_queries = 0;
	bool m_timestamp_query_started = false;
	bool m_gpu_timing_enabled = false;

	std::array<std::array<GLuint, 2>, NUM_PIPELINE_STATISTICS_QUERIES> m_pipeline_statistics_queries = {};
	GPUPipelineStatistics m_accumulated_gpu_pipeline_statistics = {};
	u8 m_read_pipeline_statistics_query = 0;
	u8 m_write_pipeline_statistics_query = 0;
	u8 m_waiting_pipeline_statistics_queries = 0;
	bool m_pipeline_statistics_query_started = false;
	bool m_gpu_pipeline_statistics_enabled = false;
	bool m_gpu_pipeline_statistics_supported = false;

	GSHWDrawConfig::VSConstantBuffer m_vs_cb_cache;
	GSHWDrawConfig::PSConstantBuffer m_ps_cb_cache;
	GSHWDrawConfig::VSPushConstants m_vs_pc_cache;

	std::string m_shader_tfx_vgs;
	std::string m_shader_tfx_fs;

	bool CheckFeatures();

	void SetSwapInterval();
	void DestroyResources();

	void CreateTimestampQueries();
	void DestroyTimestampQueries();
	void PopTimestampQuery();
	void KickTimestampQuery();

	// Async GL worker thread (ARMEE2_GL_THREAD=1: cpu2, 2: cpu0,1, 3: cpu0,1,2)
	struct GLCmdSlot
	{
		enum class Kind : u8
		{
			RenderHW,
			TexUpdate,
			PendingClear,
			CopyRect,
			StretchRect,
			PresentRect,
			BeginPresent,
			EndPresentAsync,
			UpdateCLUT,
			ConvertIndexed,
			FilteredDownsample,
			GenMipmap,
			AsyncFn,
			SyncFn,
			Shutdown
		};
		struct PendingClearArgs { GSTexture* t; GSTexture::State st; bool is_ds; bool use_write_fbo; float clear_depth; GSVector4 clear_color; };
		struct CopyRectArgs { GSTexture* sTex; GSTexture* dTex; GSVector4i r; u32 destX; u32 destY; };
		struct StretchRectArgs { GSTexture* sTex; GSTexture* dTex; GSVector4 sRect; GSVector4 dRect; ShaderConvertSelector shader; Filter filter; };
		struct PresentRectArgs { GSTexture* sTex; GSTexture* dTex; GSVector4 sRect; GSVector4 dRect; PresentShader shader; float shaderTime; Filter filter; };
		struct EndPresentArgs { u32 bb_idx; u32 snap_idx; u64 end_id; };
		struct UpdateCLUTArgs { GSTexture* sTex; GSTexture* dTex; float sScale; u32 offsetX; u32 offsetY; u32 dOffset; u32 dSize; };
		struct ConvertIndexedArgs { GSTexture* sTex; GSTexture* dTex; float sScale; u32 offsetX; u32 offsetY; u32 SBW; u32 SPSM; u32 DBW; u32 DPSM; };
		struct FilteredDownsampleArgs { GSTexture* sTex; GSTexture* dTex; u32 downsample_factor; GSVector2i clamp_min; GSVector4 dRect; };
		struct TexUpdateArgs { GSTextureOGL* tex; GSVector4i r; const void* ptr; int pitch; int layer; };

		Kind kind = Kind::RenderHW;
		GSHWDrawConfig cfg;
		u64 arena_end = 0;
		u64 v_start_off = 0;
		u64 i_start_off = 0;
		u32 v_start = 0;
		u32 i_start = 0;
		u32 vs_cb_hash = 0;
		u32 ps_cb_hash = 0;
		bool direct_vb_ib = false;
		bool vs_cb_dirty = true;
		bool ps_cb_dirty = true;
		bool cb_hashed = false;
		union
		{
			TexUpdateArgs tex_upd;
			PendingClearArgs pending_clear;
			CopyRectArgs copy_rect;
			StretchRectArgs stretch_rect;
			PresentRectArgs present_rect;
			u32 begin_present_bb;
			EndPresentArgs end_present;
			UpdateCLUTArgs update_clut;
			ConvertIndexedArgs convert_indexed;
			FilteredDownsampleArgs filtered_downsample;
			GSTextureOGL* mip_tex;
		};
		std::function<void()> fn;
		std::atomic<bool> done{false};
		GLCmdSlot() : mip_tex(nullptr) {}
		~GLCmdSlot() {}
	};
	static constexpr u32 kGLCmdRingSize = 1024; // power of 2 (~676 KB, fits inside 1 MB shared L2)
	static constexpr u32 kGLArenaSize = 16 * 1024 * 1024;
	bool m_gl_worker_enabled = false;
	bool m_gl_worker_still_valid = true;
	std::thread m_gl_worker;
	std::unique_ptr<GLCmdSlot[]> m_gl_cmd_ring;
	std::unique_ptr<u8[]> m_gl_arena;
	alignas(64) std::atomic<u64> m_gl_cmd_head{0};
	alignas(64) std::atomic<u64> m_gl_cmd_tail{0};
	alignas(64) std::atomic<u64> m_gl_arena_tail{0};
	// GS-thread-only cached arena cursors isolated from GLWorker-written tail atomics.
	alignas(64) u64 m_gl_arena_head = 0;
	u64 m_gl_arena_tail_cached = 0;
	u64 m_gl_cmd_tail_cached = 0;
	alignas(64) std::mutex m_gl_worker_mtx;
	std::condition_variable m_gl_worker_cv;
	std::mutex m_gl_sync_mtx;
	std::condition_variable m_gl_sync_cv;
	alignas(64) std::atomic<bool> m_gl_worker_sleeping{false};

	void StartGLWorker(int mode);
	void StopGLWorker(bool still_valid);
	void GLWorkerLoop(int mode);
	void EnqueueRenderHW(const GSHWDrawConfig& config);
	void RenderHWImpl(GSHWDrawConfig& config);

	// Zero-copy direct GS -> persistent-mapped VBO/EBO SPSC rings (eliminates 2nd memcpy on GLWorker).
	struct GSDirectRing
	{
		static constexpr u32 kBlocks = 16;
		GLenum target = 0;
		GLuint id = 0;
		u8* ptr = nullptr;
		u32 size = 0;
		u32 block_size = 0;
		alignas(64) u64 head = 0;
		u64 tail_cached = 0;
		alignas(64) std::atomic<u64> tail{0};
		std::atomic<bool> need_space{false};
		alignas(64) u64 consumed = 0;
		u64 fenced_blocks = 0;
		u64 retired_blocks = 0;
		u32 dirty_start = UINT32_MAX;
		u32 dirty_end = 0;
		u64 dirty_wrap = UINT64_MAX;
		GLsync syncs[kBlocks] = {};
	};
	static constexpr u32 kGSVbSize = 16 * 1024 * 1024;
	static constexpr u32 kGSIbSize = 8 * 1024 * 1024;
	GSDirectRing m_gs_vb;
	GSDirectRing m_gs_ib;
	GLuint m_gs_vao = 0;
	const GLCmdSlot* m_cur_gl_slot = nullptr;
	GSHWDrawConfig::VSConstantBuffer m_last_enq_vs_cb{};
	GSHWDrawConfig::PSConstantBuffer m_last_enq_ps_cb{};
	u32 m_last_enq_vs_hash = 0;
	u32 m_last_enq_ps_hash = 0;
	bool m_last_enq_cb_valid = false;
	bool m_vs_cb_override_dirty = true;
	bool m_ps_cb_override_dirty = true;

	// Track m_fbo's own attachments/draw_buffers independently from m_fbo_pool (GLState::current_*).
	GLuint m_main_fbo_rt_id = 0;
	GLuint m_main_fbo_ds_as_rt_id = 0;
	GLuint m_main_fbo_ds_id = 0;
	u32 m_main_fbo_draw_buffers = 0;

	void CreateDirectRings();
	void DestroyDirectRings();
	void FlushDirectRing(GSDirectRing& r, GLuint vao_for_ebo);
	void ServiceDirectRing(GSDirectRing& r, GLuint vao_for_ebo, bool force_wait);

	GSTexture* CreateSurface(GSTexture::Usage usage, int width, int height, int levels, GSTexture::Format format) override;

	void CreatePipelineStatisticsQueries();
	void DestroyPipelineStatisticsQueries();
	void PopPipelineStatisticsQuery();
	void KickPipelineStatisticsQuery();

	void DoMerge(GSTexture* sTex[3], GSVector4* sRect, GSTexture* dTex, GSVector4* dRect, const GSRegPMODE& PMODE, const GSRegEXTBUF& EXTBUF, u32 c, const Filter filter) override;
	void DoInterlace(GSTexture* sTex, const GSVector4& sRect, GSTexture* dTex, const GSVector4& dRect, ShaderInterlace shader, Filter filter, const InterlaceConstantBuffer& cb) override;

	bool CompileFXAAProgram();
	void DoFXAA(GSTexture* sTex, GSTexture* dTex) override;

	bool CompileShadeBoostProgram();
	void DoShadeBoost(GSTexture* sTex, GSTexture* dTex, const float params[4]) override;

	bool CreateCASPrograms();
	bool DoCAS(GSTexture* sTex, GSTexture* dTex, bool sharpen_only, const std::array<u32, NUM_CAS_CONSTANTS>& constants) override;

	bool CreateImGuiProgram();
	void RenderImGui(bool already_rendered = false);
	void RenderBlankFrame();

	void OMAttachRt(GSTexture* rt = nullptr);
	void OMAttachDsAsRt(GSTexture* ds_as_rt = nullptr);
	void OMAttachDs(GSTexture* ds = nullptr);
	void OMSetFBO(GLuint fbo);

	void DrawStretchRect(const GSVector4& sRect, const GSVector4& dRect, const GSVector2i& ds);

	void SetIndexBuffer(std::unique_ptr<GLStreamBuffer>& buffer, const void* index, size_t count);

protected:
	using GSDevice::DoStretchRect; // Suppress overloaded virtual function warning
	virtual void DoStretchRect(GSTexture* sTex, const GSVector4& sRect, GSTexture* dTex, const GSVector4& dRect,
		ShaderConvertSelector shader, Filter filter) override;
public:
	GSDeviceOGL();
	virtual ~GSDeviceOGL();
	static std::vector<GSAdapterInfo> GetAdapterInfo();

	__fi static GSDeviceOGL* GetInstance() { return static_cast<GSDeviceOGL*>(g_gs_device.get()); }

	// Used by OpenGL, so the same calling convention is required.
	static void GLAPIENTRY DebugMessageCallback(GLenum gl_source, GLenum gl_type, GLuint id, GLenum gl_severity, GLsizei gl_length, const GLchar* gl_message, const void* userParam);

	__fi bool IsDownloadPBODisabled() const { return m_disable_download_pbo; }
	__fi u32 GetFBORead() const { return m_fbo_read; }
	__fi u32 GetFBOWrite() const { return m_fbo_write; }
	__fi GLStreamBuffer* GetTextureUploadBuffer() const { return m_texture_upload_buffer.get(); }
	void CommitClear(GSTexture* t, bool use_write_fbo);

	RenderAPI GetRenderAPI() const override;
	bool HasSurface() const override;

	bool Create(GSVSyncMode vsync_mode, bool allow_present_throttle) override;
	void Destroy() override;
	void FlushAsyncQueue() override;
	bool IsTextureInFlight(const GSTexture* t) const override;
	void WaitForTextureNotInFlight(const GSTexture* t) override;
	bool ClearNeedsInFlightWait() const override { return !m_gl_worker_enabled; }
	void ClearRenderTargetNow(GSTexture* t, u32 c);
	bool ShouldDispatchGL() const;
	void RunOnGLThread(std::function<void()> fn, u8 tag = 0, u8 sub = 0);
	void EnqueueAsyncFn(std::function<void()> fn, GSTexture* t0 = nullptr, GSTexture* t1 = nullptr, GSTexture* t2 = nullptr, GSTexture* t3 = nullptr);
	void ExecutePendingClear(GSTexture* t, GSTexture::State st, bool is_ds, float clear_depth, const GSVector4& clear_color, bool use_write_fbo);
	GLCmdSlot& AcquireGLSlot(u64& out_head);
	void PublishGLSlot(u64 head, GSTexture* t0 = nullptr, GSTexture* t1 = nullptr, GSTexture* t2 = nullptr, GSTexture* t3 = nullptr);
	void EnqueuePendingClear(GSTexture* t, bool use_write_fbo);
	bool EnqueueTextureUpdate(GSTextureOGL* tex, const GSVector4i& r, const void* data, int pitch, u32 row_bytes, int layer);
	void FlushGLWorker();

	bool UpdateWindow() override;
	void ResizeWindow(u32 new_window_width, u32 new_window_height, float new_window_scale) override;
	bool SupportsExclusiveFullscreen() const override;
	void DestroySurface() override;
	std::string GetDriverInfo() const override;

	void SetVSyncMode(GSVSyncMode mode, bool allow_present_throttle) override;

	PresentResult BeginPresent(bool frame_skip) override;
	void EndPresent() override;

	bool SetGPUTimingEnabled(bool enabled) override;
	float GetAndResetAccumulatedGPUTime() override;

	bool SetGPUPipelineStatisticsEnabled(bool enabled) override;
	GPUPipelineStatistics GetAndResetAccumulatedGPUPipelineStatistics() override;

	// Helpers and utility draws.
	void DrawPrimitive();
	void DrawIndexedPrimitive();
	void DrawIndexedPrimitive(int offset, int count);
	void DrawIndexedPrimitiveVSExpand(int offset, int count, bool vs_indexing, int vs_indexing_expansion);
	void FlushPendingStreamBuffers();
	u32 m_pending_flush_draws = 0;
	u32 m_flush_batch_draws = 64;

	// Main GS primitive draws.
	void Draw(const GSHWDrawConfig& config);
	void Draw(const GSHWDrawConfig& config, int offset, int count);

	std::unique_ptr<GSDownloadTexture> CreateDownloadTexture(u32 width, u32 height, GSTexture::Format format) override;

	GSTexture* InitPrimDateTexture(GSTexture* rt, const GSVector4i& area, SetDATM datm);

	void CopyRect(GSTexture* sTex, GSTexture* dTex, const GSVector4i& r, u32 destX, u32 destY) override;

	void PushDebugGroup(const char* fmt, ...) override;
	void PopDebugGroup() override;
	void InsertDebugMessage(DebugMessageCategory category, const char* fmt, ...) override;

	// BlitRect *does* mess with GL state, be sure to re-bind.
	void BlitRect(GSTexture* sTex, const GSVector4i& r, const GSVector2i& dsize, bool at_origin, Filter filter);

	void DoStretchRect(GSTexture* sTex, const GSVector4& sRect, GSTexture* dTex, const GSVector4& dRect, const GLProgram& ps, Filter filter);
	void DoStretchRect(GSTexture* sTex, const GSVector4& sRect, GSTexture* dTex, const GSVector4& dRect, const GLProgram& ps, bool alpha_blend, OMColorMaskSelector cms, Filter filter);
	void PresentRect(GSTexture* sTex, const GSVector4& sRect, GSTexture* dTex, const GSVector4& dRect, PresentShader shader, float shaderTime, Filter filter) override;
	void UpdateCLUTTexture(GSTexture* sTex, float sScale, u32 offsetX, u32 offsetY, GSTexture* dTex, u32 dOffset, u32 dSize) override;
	void ConvertToIndexedTexture(GSTexture* sTex, float sScale, u32 offsetX, u32 offsetY, u32 SBW, u32 SPSM, GSTexture* dTex, u32 DBW, u32 DPSM) override;
	void FilteredDownsampleTexture(GSTexture* sTex, GSTexture* dTex, u32 downsample_factor, const GSVector2i& clamp_min, const GSVector4& dRect) override;

	void DrawMultiStretchRects(const MultiStretchRect* rects, u32 num_rects, GSTexture* dTex, ShaderConvertSelector shader) override;
	void DoMultiStretchRects(const MultiStretchRect* rects, u32 num_rects, const GSVector2& ds);

	void RenderHW(GSHWDrawConfig& config) override;
	void FeedbackCopyAndBind(const GSHWDrawConfig& config,
		GSTexture* rt, GSTexture* rt_clone, GSTexture* ds, GSTexture* ds_clone, const GSVector4i& copyarea);
	void FeedbackCopyAndBind(const GSHWDrawConfig& config,
		GSTexture* rt, GSTexture* rt_clone, GSTexture* ds, GSTexture* ds_clone,
		const GSVector4i& copyarea, const GSVector4i& samplearea);
	void SendHWDraw(const GSHWDrawConfig& config,
		GSTexture* draw_rt_clone, GSTexture* draw_rt, GSTexture* draw_ds_clone, GSTexture* draw_ds,
		const bool one_barrier, const bool full_barrier);
	void SetupDATE(GSTexture* rt, GSTexture* ds, SetDATM datm, const GSVector4i& bbox);

	void VSSetUniformBuffer(GSHWDrawConfig::VSConstantBuffer& cb);
	void PSSetUniformBuffer(GSHWDrawConfig::PSConstantBuffer& cb);
	void VSSetPushConstants(u32 base_vertex, u32 base_index = 0, bool force_update = false);

	void IASetVAO(GLuint vao);
	void IASetPrimitiveTopology(GLenum topology);
	void IASetVertexBuffer(const void* vertices, size_t count, size_t align_multiplier = 1);
	void IASetIndexBuffer(const void* index, size_t count);
	void VSSetIndexBuffer(const void* index, size_t count);

	void PSSetShaderResource(int i, GSTexture* sr);
	void PSSetSamplerState(GLuint ss);
	void ClearSamplerCache() override;

	void OMSetDepthStencilState(GSDepthStencilOGL* dss);
	void OMSetBlendState(bool enable = false, GLenum src_factor = GL_ONE, GLenum dst_factor = GL_ZERO, GLenum op = GL_FUNC_ADD,
		GLenum src_factor_alpha = GL_ONE, GLenum dst_factor_alpha = GL_ZERO, bool is_constant = false, u8 constant = 0);
	void OMSetRenderTargets(GSTexture* rt, GSTexture* ds_as_rt, GSTexture* ds, const GSVector4i* scissor = nullptr);
	void OMSetColorMaskState(OMColorMaskSelector sel = OMColorMaskSelector());
	void OMUnbindTexture(GSTextureOGL* tex);
	void OMUnbindTextureByID(GLuint tex_id);

	void SetViewport(const GSVector2i& viewport);
	void SetScissor(const GSVector4i& scissor);

	bool CreateTextureFX();
	std::string GetShaderSource(const std::string_view entry, GLenum type, const std::string_view glsl_h_code,
		const std::string_view macro_sel = std::string_view());
	std::string GenGlslHeader(const std::string_view entry, GLenum type, const std::string_view macro);
	std::string GetVSSource(VSSelector sel);
	std::string GetPSSource(const PSSelector& sel);
	GLuint CreateSampler(PSSamplerSelector sel);
	GSDepthStencilOGL* CreateDepthStencil(OMDepthStencilSelector dssel);

	void SetupPipeline(const ProgramSelector& psel);
	void SetupSampler(PSSamplerSelector ssel);
	void SetupOM(OMDepthStencilSelector dssel);
	GLuint GetSamplerID(PSSamplerSelector ssel);
	GLuint GetPaletteSamplerID();
};
