// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "GS/GSVector.h"

#include "glad/gl.h"

class GSTextureOGL;

namespace GLState
{
	extern GLuint vao; // vertex array object
	extern GLuint fbo; // frame buffer object
	extern GSVector2i viewport;
	extern GSVector4i scissor;

	extern bool point_size;
	extern float line_width;

	extern bool blend;
	extern u16 eq_RGB;
	extern u16 f_sRGB;
	extern u16 f_dRGB;
	extern u16 f_sA;
	extern u16 f_dA;
	extern u8 bf;
	extern u8 wrgba;

	extern bool depth;
	extern GLenum depth_func;
	extern bool depth_mask;

	extern bool stencil;
	extern GLenum stencil_func;
	extern GLenum stencil_pass;

	extern GLuint ps_ss; // sampler

	extern GSTextureOGL* current_rt; // render target
	extern GSTextureOGL* current_ds_as_rt; // Depth-Stencil as color
	extern GSTextureOGL* current_ds; // Depth-Stencil
	extern GLuint current_rt_id;
	extern GLuint current_ds_as_rt_id;
	extern GLuint current_ds_id;

	extern u32 draw_buffers; // Number of color attachments to framebuffer.

	extern bool rt_written; // Render Target written
	extern bool ds_as_rt_written; // Depth Stencil as RT written
	extern bool ds_written; // Depth Stencil written

	extern GLuint tex_unit[8]; // shader input texture
	extern GLuint active_texture_unit;
	extern GLint unpack_row_length;
	extern GLuint unpack_buffer;
	extern GLuint array_buffer;
	extern GLuint uniform_buffer;
	extern GLint pack_alignment;
	extern GLint pack_row_length;

	extern u32 UpdateDrawBuffers();
	extern void Clear();
} // namespace GLState
