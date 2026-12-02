#pragma once
// Native GXM renderer core (docs/GXM_RENDERER.md): the GXM device, GPU memory, the shader patcher,
// Cg shaders compiled on the device (SceShaccCg), render targets and scenes. Vita only.

#include <cstdint>
#include <string>
#include <vector>

#if defined(__vita__)
#include <psp2/gxm.h>
#include <psp2/kernel/sysmem.h>

namespace Gxm
{
	//GPU-visible memory: a kernel block mapped for the GPU (sceGxmMapMemory)
	struct MEMORY
	{
		SceUID uid = -1;
		void* base = nullptr;
		uint32_t size = 0;
		uint32_t usseOffset = 0; //vertex/fragment USSE blocks: the offset GXM gives them
		explicit operator bool() const
		{
			return base != nullptr;
		}
	};
	enum class MemKind
	{
		Lpddr,        //USER_RW_UNCACHE: CPU reads and writes, GPU reads and writes
		LpddrCached,  //USER_RW: CPU cached (write then flush before the GPU reads)
		Cdram,        //USER_CDRAM_RW: video memory
		PhyContNc,    //USER_MAIN_PHYCONT_NC_RW: physically contiguous, uncached
		VertexUsse,   //vertex shader code (sceGxmMapVertexUsseMemory)
		FragmentUsse, //fragment shader code (sceGxmMapFragmentUsseMemory)
	};
	MEMORY Alloc(MemKind, uint32_t size, uint32_t gpuAttribs = SCE_GXM_MEMORY_ATTRIB_READ | SCE_GXM_MEMORY_ATTRIB_WRITE);
	void Free(MEMORY&, MemKind);

	//Loads the runtime shader compiler (libshacccg.suprx) once
	bool LoadShaderCompiler(std::string& error);
	//Cg source to a GXP binary
	bool CompileCg(const char* source, bool fragment, std::vector<uint8_t>& gxp, std::string& error);

	class CDevice
	{
	public:
		//displayCallback: run by GXM for each display queue entry (callbackDataSize bytes of data); nullptr = offscreen only
		bool Init(std::string& error, void (*displayCallback)(const void*) = nullptr, uint32_t callbackDataSize = 4);
		void Term();
		SceGxmContext* Context() const
		{
			return m_context;
		}
		SceGxmShaderPatcher* Patcher() const
		{
			return m_patcher;
		}

	private:
		SceGxmContext* m_context = nullptr;
		SceGxmShaderPatcher* m_patcher = nullptr;
		void* m_hostMem = nullptr;
		MEMORY m_vdm, m_vertexRing, m_fragmentRing, m_fragmentUsseRing;
		MEMORY m_patcherBuffer, m_patcherVertexUsse, m_patcherFragmentUsse;
		bool m_initialized = false;
	};

	//A color target (A8B8G8R8, linear, CPU readable) with a D24S8 depth buffer
	struct TARGET
	{
		uint32_t width = 0, height = 0, stride = 0;
		SceGxmRenderTarget* renderTarget = nullptr;
		MEMORY color, depth;
		SceGxmColorSurface colorSurface;
		SceGxmDepthStencilSurface depthSurface;
	};
	bool CreateTarget(TARGET&, uint32_t width, uint32_t height, std::string& error);
	void DestroyTarget(TARGET&);

	//Stage 0 (gxm_selftest): device, shaders, draws into a target, pixels checked, cost per draw
	std::string SelfTest();
}
#endif
