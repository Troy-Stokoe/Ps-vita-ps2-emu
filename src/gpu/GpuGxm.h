#pragma once
// Gpu::CDevice on native GXM (docs/GXM_RENDERER.md stage 2): display, textures and targets in GPU
// memory, scenes begun lazily and ended on target changes, read-backs and Present, fences by scene,
// generic batches as Cg shader variants, renderer-written Cg programs. Vita only.

#include "Gpu.h"

#if defined(__vita__)
#include <string>

namespace Gpu
{
	//The native GXM device (owns GXM: vitaGL cannot run in the same process)
	std::unique_ptr<CDevice> CreateGxm();
	//Where compiled shaders (GXP) are cached (default ux0:data/VitaPS2/gxp); before Init
	void SetGxmShaderCacheDir(const char* path);
	//Diagnostics of a GXM device: errors seen (GXM calls that failed), shaders compiled and loaded from the cache
	std::string GxmDiagnostics(CDevice&);
	//The API self test (gxm_selftest.txt holding "api"): every CDevice call, pixels checked, draw costs
	std::string GxmApiSelfTest();
	//gxm_readback_cached: a target read back by the CPU moves to cached LPDDR (CPU reads at cached speed after a
	//cache sync, instead of ~170 MB/s uncached); 0 = stays where it is
	extern bool g_gxmReadBackCached;
}
#endif
