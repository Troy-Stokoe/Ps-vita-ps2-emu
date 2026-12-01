#pragma once
// Gpu::CDevice over OpenGL (vitaGL on the Vita, Mesa on the PC): the GL calls the GS renderer and the UI
// made before the GPU API, behaviour unchanged (docs/GXM_RENDERER.md stage 1).
#include "Gpu.h"

namespace GpuGl
{
	//Generic batches through one GLSL program (gs_shaders) instead of the fixed-function texture
	//environment; with it, vertices in a ring of GPU buffers (gs_vertex_ring)
	//GL is the device in use (false with GXM: the renderer's GL calls not ported yet do nothing, GlGuard.h)
	inline bool g_active = true;
	extern bool g_batchProgram;
	extern bool g_vertexRing;
	//Vita read-backs: copied from the texture's memory with NEON after vitaGL's sync (readback_neon), each
	//also read by glReadPixels and compared (readback_neon_check)
	extern bool g_readbackNeon;
	extern bool g_readbackNeonCheck;
	extern uint64_t g_readbacksNeon, g_readbacksGl, g_readbackNeonDiffers;
	extern uint64_t g_ringDraws, g_ringBytes, g_ringOverflows;
	//The batch program's sources (also used by the renderer's shader self test)
	extern const char* const g_batchVertexShader;
	extern const char* const g_batchFragmentShader;

	std::unique_ptr<Gpu::CDevice> Create();
	//The GL state a DrawBatch with this state leaves (for GL work outside the device while the renderer is ported)
	void ApplyDrawState(Gpu::CDevice&, const Gpu::DRAW_STATE&);
	//The GL names behind a handle (GL-only code paths: diagnostics, vitaGL specifics)
	uint32_t TextureName(Gpu::Texture);
	uint32_t FramebufferName(Gpu::Target);
	uint32_t DepthBufferName(Gpu::Target);
}
