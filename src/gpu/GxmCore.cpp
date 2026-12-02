// Native GXM renderer core (docs/GXM_RENDERER.md, stage 0).
#include "GxmCore.h"

#if defined(__vita__)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <psp2/kernel/modulemgr.h>
#include <psp2/kernel/processmgr.h>
#include <psp2/shacccg.h>

namespace
{
	uint32_t AlignUp(uint32_t value, uint32_t alignment)
	{
		return (value + alignment - 1) & ~(alignment - 1);
	}

	void* PatcherHostAlloc(void*, SceSize size)
	{
		return std::malloc(size);
	}

	void PatcherHostFree(void*, void* mem)
	{
		std::free(mem);
	}

	void DisplayQueueCallback(const void*)
	{
		//Stage 0 draws offscreen only: no display swaps yet
	}

	bool g_compilerLoaded = false;

	//The compiler reads the source through this callback (no files)
	const char* g_cgSource = nullptr;
	SceShaccCgSourceFile g_cgFile;

	SceShaccCgSourceFile* OpenCgFile(const char* fileName, const SceShaccCgSourceLocation*, const SceShaccCgCompileOptions*, const char**)
	{
		g_cgFile.fileName = fileName;
		g_cgFile.text = g_cgSource;
		g_cgFile.size = static_cast<SceUInt32>(std::strlen(g_cgSource));
		return &g_cgFile;
	}

	void ReleaseCgFile(const SceShaccCgSourceFile*, const SceShaccCgCompileOptions*)
	{
	}
}

Gxm::MEMORY Gxm::Alloc(MemKind kind, uint32_t size, uint32_t gpuAttribs)
{
	MEMORY memory;
	SceKernelMemBlockType type = SCE_KERNEL_MEMBLOCK_TYPE_USER_RW_UNCACHE;
	uint32_t alignment = 4096;
	switch(kind)
	{
	case MemKind::LpddrCached:
		type = SCE_KERNEL_MEMBLOCK_TYPE_USER_RW;
		break;
	case MemKind::PhyContNc:
		type = SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_NC_RW;
		alignment = 1024 * 1024;
		break;
	case MemKind::Cdram:
		type = SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW;
		alignment = 256 * 1024;
		break;
	default:
		break;
	}
	size = AlignUp(size, alignment);
	SceUID uid = sceKernelAllocMemBlock("gxm", type, size, nullptr);
	if(uid < 0) return memory;
	void* base = nullptr;
	if(sceKernelGetMemBlockBase(uid, &base) < 0)
	{
		sceKernelFreeMemBlock(uid);
		return memory;
	}
	int result = 0;
	unsigned int offset = 0;
	if(kind == MemKind::VertexUsse) result = sceGxmMapVertexUsseMemory(base, size, &offset);
	else if(kind == MemKind::FragmentUsse) result = sceGxmMapFragmentUsseMemory(base, size, &offset);
	else result = sceGxmMapMemory(base, size, static_cast<SceGxmMemoryAttribFlags>(gpuAttribs));
	if(result < 0)
	{
		sceKernelFreeMemBlock(uid);
		return memory;
	}
	memory.uid = uid;
	memory.base = base;
	memory.size = size;
	memory.usseOffset = offset;
	return memory;
}

void Gxm::Free(MEMORY& memory, MemKind kind)
{
	if(!memory.base) return;
	if(kind == MemKind::VertexUsse) sceGxmUnmapVertexUsseMemory(memory.base);
	else if(kind == MemKind::FragmentUsse) sceGxmUnmapFragmentUsseMemory(memory.base);
	else sceGxmUnmapMemory(memory.base);
	sceKernelFreeMemBlock(memory.uid);
	memory = MEMORY();
}

bool Gxm::LoadShaderCompiler(std::string& error)
{
	if(g_compilerLoaded) return true;
	static const char* paths[] = {"ur0:data/libshacccg.suprx", "ur0:data/external/libshacccg.suprx"};
	for(const char* path : paths)
	{
		int status = 0;
		SceUID module = sceKernelLoadStartModule(path, 0, nullptr, 0, nullptr, &status);
		if(module >= 0)
		{
			sceShaccCgSetDefaultAllocator(std::malloc, std::free);
			g_compilerLoaded = true;
			return true;
		}
	}
	error = "libshacccg.suprx not found in ur0:data or ur0:data/external";
	return false;
}

bool Gxm::CompileCg(const char* source, bool fragment, std::vector<uint8_t>& gxp, std::string& error)
{
	if(!LoadShaderCompiler(error)) return false;
	g_cgSource = source;
	SceShaccCgCompileOptions options;
	sceShaccCgInitializeCompileOptions(&options);
	options.mainSourceFile = "main.cg";
	options.targetProfile = fragment ? SCE_SHACCCG_PROFILE_FP : SCE_SHACCCG_PROFILE_VP;
	options.entryFunctionName = "main";
	options.locale = SCE_SHACCCG_ENGLISH;
	options.useFx = 1;
	options.optimizationLevel = 3;
	options.useFastmath = 1;
	options.useFastint = 1;
	options.warningLevel = 0;
	SceShaccCgCallbackList callbacks;
	sceShaccCgInitializeCallbackList(&callbacks, SCE_SHACCCG_TRIVIAL);
	callbacks.openFile = OpenCgFile;
	callbacks.releaseFile = ReleaseCgFile;
	const SceShaccCgCompileOutput* output = sceShaccCgCompileProgram(&options, &callbacks, 0);
	if(!output)
	{
		error = "the compiler returned nothing";
		return false;
	}
	bool ok = output->programData && output->programSize;
	if(ok)
	{
		gxp.assign(output->programData, output->programData + output->programSize);
	}
	else
	{
		error.clear();
		for(int n = 0; n < output->diagnosticCount; n++)
		{
			const auto& d = output->diagnostics[n];
			char line[512];
			std::snprintf(line, sizeof(line), "%s line %u: %s\n", (d.level == SCE_SHACCCG_DIAGNOSTIC_LEVEL_ERROR) ? "error" : "note",
			              d.location ? d.location->lineNumber : 0, d.message ? d.message : "");
			error += line;
		}
		if(error.empty()) error = "compile failed";
	}
	sceShaccCgDestroyCompileOutput(output);
	return ok;
}

bool Gxm::CDevice::Init(std::string& error, void (*displayCallback)(const void*), uint32_t callbackDataSize)
{
	SceGxmInitializeParams init;
	std::memset(&init, 0, sizeof(init));
	init.flags = 0;
	init.displayQueueMaxPendingCount = 2;
	init.displayQueueCallback = displayCallback ? displayCallback : DisplayQueueCallback;
	init.displayQueueCallbackDataSize = callbackDataSize;
	init.parameterBufferSize = SCE_GXM_DEFAULT_PARAMETER_BUFFER_SIZE;
	int result = sceGxmInitialize(&init);
	if(result < 0)
	{
		char text[64];
		std::snprintf(text, sizeof(text), "sceGxmInitialize: %08X", result);
		error = text;
		return false;
	}
	m_initialized = true;

	m_vdm = Alloc(MemKind::Lpddr, SCE_GXM_DEFAULT_VDM_RING_BUFFER_SIZE, SCE_GXM_MEMORY_ATTRIB_READ);
	m_vertexRing = Alloc(MemKind::Lpddr, SCE_GXM_DEFAULT_VERTEX_RING_BUFFER_SIZE, SCE_GXM_MEMORY_ATTRIB_READ);
	m_fragmentRing = Alloc(MemKind::Lpddr, SCE_GXM_DEFAULT_FRAGMENT_RING_BUFFER_SIZE, SCE_GXM_MEMORY_ATTRIB_READ);
	m_fragmentUsseRing = Alloc(MemKind::FragmentUsse, SCE_GXM_DEFAULT_FRAGMENT_USSE_RING_BUFFER_SIZE);
	if(!m_vdm || !m_vertexRing || !m_fragmentRing || !m_fragmentUsseRing)
	{
		error = "ring buffer memory";
		return false;
	}
	m_hostMem = std::malloc(SCE_GXM_MINIMUM_CONTEXT_HOST_MEM_SIZE);
	SceGxmContextParams context;
	std::memset(&context, 0, sizeof(context));
	context.hostMem = m_hostMem;
	context.hostMemSize = SCE_GXM_MINIMUM_CONTEXT_HOST_MEM_SIZE;
	context.vdmRingBufferMem = m_vdm.base;
	context.vdmRingBufferMemSize = SCE_GXM_DEFAULT_VDM_RING_BUFFER_SIZE;
	context.vertexRingBufferMem = m_vertexRing.base;
	context.vertexRingBufferMemSize = SCE_GXM_DEFAULT_VERTEX_RING_BUFFER_SIZE;
	context.fragmentRingBufferMem = m_fragmentRing.base;
	context.fragmentRingBufferMemSize = SCE_GXM_DEFAULT_FRAGMENT_RING_BUFFER_SIZE;
	context.fragmentUsseRingBufferMem = m_fragmentUsseRing.base;
	context.fragmentUsseRingBufferMemSize = SCE_GXM_DEFAULT_FRAGMENT_USSE_RING_BUFFER_SIZE;
	context.fragmentUsseRingBufferOffset = m_fragmentUsseRing.usseOffset;
	result = sceGxmCreateContext(&context, &m_context);
	if(result < 0)
	{
		char text[64];
		std::snprintf(text, sizeof(text), "sceGxmCreateContext: %08X", result);
		error = text;
		return false;
	}

	//Patched programs: one a shader variant and blend state (GpuGxm)
	const uint32_t patcherBufferSize = 1024 * 1024, patcherUsseSize = 1024 * 1024;
	m_patcherBuffer = Alloc(MemKind::Lpddr, patcherBufferSize, SCE_GXM_MEMORY_ATTRIB_READ);
	m_patcherVertexUsse = Alloc(MemKind::VertexUsse, patcherUsseSize);
	m_patcherFragmentUsse = Alloc(MemKind::FragmentUsse, patcherUsseSize);
	if(!m_patcherBuffer || !m_patcherVertexUsse || !m_patcherFragmentUsse)
	{
		error = "shader patcher memory";
		return false;
	}
	SceGxmShaderPatcherParams patcher;
	std::memset(&patcher, 0, sizeof(patcher));
	patcher.hostAllocCallback = PatcherHostAlloc;
	patcher.hostFreeCallback = PatcherHostFree;
	patcher.bufferMem = m_patcherBuffer.base;
	patcher.bufferMemSize = m_patcherBuffer.size;
	patcher.vertexUsseMem = m_patcherVertexUsse.base;
	patcher.vertexUsseMemSize = m_patcherVertexUsse.size;
	patcher.vertexUsseOffset = m_patcherVertexUsse.usseOffset;
	patcher.fragmentUsseMem = m_patcherFragmentUsse.base;
	patcher.fragmentUsseMemSize = m_patcherFragmentUsse.size;
	patcher.fragmentUsseOffset = m_patcherFragmentUsse.usseOffset;
	result = sceGxmShaderPatcherCreate(&patcher, &m_patcher);
	if(result < 0)
	{
		char text[64];
		std::snprintf(text, sizeof(text), "sceGxmShaderPatcherCreate: %08X", result);
		error = text;
		return false;
	}
	return true;
}

void Gxm::CDevice::Term()
{
	if(m_context) sceGxmFinish(m_context);
	if(m_patcher) sceGxmShaderPatcherDestroy(m_patcher);
	m_patcher = nullptr;
	Free(m_patcherBuffer, MemKind::Lpddr);
	Free(m_patcherVertexUsse, MemKind::VertexUsse);
	Free(m_patcherFragmentUsse, MemKind::FragmentUsse);
	if(m_context) sceGxmDestroyContext(m_context);
	m_context = nullptr;
	Free(m_vdm, MemKind::Lpddr);
	Free(m_vertexRing, MemKind::Lpddr);
	Free(m_fragmentRing, MemKind::Lpddr);
	Free(m_fragmentUsseRing, MemKind::FragmentUsse);
	std::free(m_hostMem);
	m_hostMem = nullptr;
	if(m_initialized) sceGxmTerminate();
	m_initialized = false;
}

bool Gxm::CreateTarget(TARGET& target, uint32_t width, uint32_t height, std::string& error)
{
	target.width = width;
	target.height = height;
	target.stride = AlignUp(width, 8);
	SceGxmRenderTargetParams params;
	std::memset(&params, 0, sizeof(params));
	params.width = static_cast<uint16_t>(width);
	params.height = static_cast<uint16_t>(height);
	params.scenesPerFrame = 1;
	params.multisampleMode = SCE_GXM_MULTISAMPLE_NONE;
	params.driverMemBlock = -1;
	int result = sceGxmCreateRenderTarget(&params, &target.renderTarget);
	if(result < 0)
	{
		char text[64];
		std::snprintf(text, sizeof(text), "sceGxmCreateRenderTarget: %08X", result);
		error = text;
		return false;
	}
	target.color = Alloc(MemKind::Lpddr, target.stride * height * 4);
	uint32_t depthWidth = AlignUp(width, SCE_GXM_TILE_SIZEX), depthHeight = AlignUp(height, SCE_GXM_TILE_SIZEY);
	target.depth = Alloc(MemKind::Lpddr, depthWidth * depthHeight * 4);
	if(!target.color || !target.depth)
	{
		error = "target memory";
		return false;
	}
	sceGxmColorSurfaceInit(&target.colorSurface, SCE_GXM_COLOR_FORMAT_A8B8G8R8, SCE_GXM_COLOR_SURFACE_LINEAR, SCE_GXM_COLOR_SURFACE_SCALE_NONE,
	                       SCE_GXM_OUTPUT_REGISTER_SIZE_32BIT, width, height, target.stride, target.color.base);
	sceGxmDepthStencilSurfaceInit(&target.depthSurface, SCE_GXM_DEPTH_STENCIL_FORMAT_S8D24, SCE_GXM_DEPTH_STENCIL_SURFACE_TILED, depthWidth,
	                              target.depth.base, nullptr);
	return true;
}

void Gxm::DestroyTarget(TARGET& target)
{
	if(target.renderTarget) sceGxmDestroyRenderTarget(target.renderTarget);
	target.renderTarget = nullptr;
	Free(target.color, MemKind::Lpddr);
	Free(target.depth, MemKind::Lpddr);
}

namespace
{
	const char* g_testVertex =
	    "void main(float2 aPosition, float4 aColor, uniform float4 uScale, out float4 oPosition : POSITION, out float4 oColor : COLOR)\n"
	    "{\n"
	    "	oPosition = float4(aPosition * uScale.xy + uScale.zw, 0.5, 1.0);\n"
	    "	oColor = aColor;\n"
	    "}\n";
	const char* g_testFragment =
	    "float4 main(float4 vColor : COLOR) : COLOR\n"
	    "{\n"
	    "	return vColor;\n"
	    "}\n";

	struct TEST_VERTEX
	{
		float x, y;
		uint32_t color;
	};

	uint64_t NowUs()
	{
		return sceKernelGetProcessTimeWide();
	}
}

std::string Gxm::SelfTest()
{
	std::string report;
	auto note = [&](const char* format, auto... args) {
		char line[512];
		std::snprintf(line, sizeof(line), format, args...);
		report += line;
	};
	CDevice device;
	std::string error;
	uint64_t t0 = NowUs();
	if(!device.Init(error))
	{
		note("device: %s\n", error.c_str());
		device.Term();
		return report;
	}
	note("device: ok (%llu us)\n", static_cast<unsigned long long>(NowUs() - t0));

	std::vector<uint8_t> vgxp, fgxp;
	t0 = NowUs();
	if(!CompileCg(g_testVertex, false, vgxp, error) || !CompileCg(g_testFragment, true, fgxp, error))
	{
		note("compile: %s\n", error.c_str());
		device.Term();
		return report;
	}
	note("compile: ok, vertex %u bytes, fragment %u bytes (%llu us)\n", static_cast<unsigned>(vgxp.size()), static_cast<unsigned>(fgxp.size()),
	     static_cast<unsigned long long>(NowUs() - t0));
	auto vprog = reinterpret_cast<const SceGxmProgram*>(vgxp.data());
	auto fprog = reinterpret_cast<const SceGxmProgram*>(fgxp.data());
	if(sceGxmProgramCheck(vprog) < 0 || sceGxmProgramCheck(fprog) < 0)
	{
		note("program check failed\n");
		device.Term();
		return report;
	}
	SceGxmShaderPatcherId vid, fid;
	sceGxmShaderPatcherRegisterProgram(device.Patcher(), vprog, &vid);
	sceGxmShaderPatcherRegisterProgram(device.Patcher(), fprog, &fid);
	auto position = sceGxmProgramFindParameterByName(vprog, "aPosition");
	auto color = sceGxmProgramFindParameterByName(vprog, "aColor");
	auto scale = sceGxmProgramFindParameterByName(vprog, "uScale");
	if(!position || !color || !scale)
	{
		note("parameters not found (%p %p %p)\n", position, color, scale);
		device.Term();
		return report;
	}
	SceGxmVertexAttribute attributes[2];
	attributes[0].streamIndex = 0;
	attributes[0].offset = 0;
	attributes[0].format = SCE_GXM_ATTRIBUTE_FORMAT_F32;
	attributes[0].componentCount = 2;
	attributes[0].regIndex = static_cast<uint16_t>(sceGxmProgramParameterGetResourceIndex(position));
	attributes[1].streamIndex = 0;
	attributes[1].offset = 8;
	attributes[1].format = SCE_GXM_ATTRIBUTE_FORMAT_U8N;
	attributes[1].componentCount = 4;
	attributes[1].regIndex = static_cast<uint16_t>(sceGxmProgramParameterGetResourceIndex(color));
	SceGxmVertexStream stream;
	stream.stride = sizeof(TEST_VERTEX);
	stream.indexSource = SCE_GXM_INDEX_SOURCE_INDEX_16BIT;
	SceGxmVertexProgram* vertexProgram = nullptr;
	SceGxmFragmentProgram* fragmentProgram = nullptr;
	int result = sceGxmShaderPatcherCreateVertexProgram(device.Patcher(), vid, attributes, 2, &stream, 1, &vertexProgram);
	int result2 = sceGxmShaderPatcherCreateFragmentProgram(device.Patcher(), fid, SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4, SCE_GXM_MULTISAMPLE_NONE,
	                                                       nullptr, vprog, &fragmentProgram);
	if(result < 0 || result2 < 0)
	{
		note("programs: %08X %08X\n", result, result2);
		device.Term();
		return report;
	}

	TARGET target;
	if(!CreateTarget(target, 512, 512, error))
	{
		note("target: %s\n", error.c_str());
		DestroyTarget(target);
		device.Term();
		return report;
	}

	//Vertex and index memory (GPU readable, written by the CPU)
	const uint32_t batches = 2000, perBatch = 64;
	MEMORY vertexMemory = Alloc(MemKind::Lpddr, (batches * perBatch + 16) * sizeof(TEST_VERTEX), SCE_GXM_MEMORY_ATTRIB_READ);
	MEMORY indexMemory = Alloc(MemKind::Lpddr, perBatch * 2 + 64, SCE_GXM_MEMORY_ATTRIB_READ);
	if(!vertexMemory || !indexMemory)
	{
		note("vertex memory\n");
		DestroyTarget(target);
		device.Term();
		return report;
	}
	auto* indices = static_cast<uint16_t*>(indexMemory.base);
	for(uint32_t n = 0; n < perBatch; n++) indices[n] = static_cast<uint16_t>(n);
	auto* vertices = static_cast<TEST_VERTEX*>(vertexMemory.base);
	SceGxmContext* ctx = device.Context();
	float scaleValues[4] = {2.0f / 512.0f, -2.0f / 512.0f, -1.0f, 1.0f}; //pixels to clip space, y down

	//1. Pixels: a full target quad in dark grey, then a red triangle on the left half and a green one on the right
	{
		TEST_VERTEX* v = vertices;
		auto quad = [&](float x0, float y0, float x1, float y1, uint32_t c) {
			*v++ = {x0, y0, c};
			*v++ = {x1, y0, c};
			*v++ = {x0, y1, c};
			*v++ = {x1, y0, c};
			*v++ = {x1, y1, c};
			*v++ = {x0, y1, c};
		};
		quad(0, 0, 512, 512, 0xFF202020);
		*v++ = {16, 16, 0xFF0000FF};
		*v++ = {240, 16, 0xFF0000FF};
		*v++ = {16, 496, 0xFF0000FF};
		*v++ = {272, 16, 0xFF00FF00};
		*v++ = {496, 16, 0xFF00FF00};
		*v++ = {496, 496, 0xFF00FF00};
		sceGxmBeginScene(ctx, 0, target.renderTarget, nullptr, nullptr, nullptr, &target.colorSurface, &target.depthSurface);
		sceGxmSetVertexProgram(ctx, vertexProgram);
		sceGxmSetFragmentProgram(ctx, fragmentProgram);
		void* uniforms = nullptr;
		sceGxmReserveVertexDefaultUniformBuffer(ctx, &uniforms);
		sceGxmSetUniformDataF(uniforms, scale, 0, 4, scaleValues);
		sceGxmSetVertexStream(ctx, 0, vertices);
		sceGxmDraw(ctx, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U16, indices, 12);
		sceGxmEndScene(ctx, nullptr, nullptr);
		sceGxmFinish(ctx);
		const uint32_t* pixels = static_cast<const uint32_t*>(target.color.base);
		auto at = [&](uint32_t x, uint32_t y) { return pixels[y * target.stride + x]; };
		struct PROBE
		{
			uint32_t x, y, expected;
			const char* what;
		};
		const PROBE probes[] = {{40, 100, 0xFF0000FF, "red triangle"}, {470, 100, 0xFF00FF00, "green triangle"},
		                        {250, 480, 0xFF202020, "background"}, {5, 5, 0xFF202020, "corner"}};
		uint32_t bad = 0;
		for(const auto& p : probes)
		{
			uint32_t got = at(p.x, p.y);
			if(got != p.expected) bad++;
			note("pixel %s (%u,%u): %08X, expected %08X\n", p.what, p.x, p.y, got, p.expected);
		}
		note("pixels: %s\n", bad ? "MISMATCH" : "ok");
	}

	//2. Cost per draw: batches of 64 vertices (21 triangles), each with its own uniforms and stream, as the
	//GS renderer's batches
	{
		TEST_VERTEX* v = vertices;
		for(uint32_t b = 0; b < batches; b++)
			for(uint32_t n = 0; n < perBatch; n++)
				*v++ = {static_cast<float>((b * 7 + n * 13) % 512), static_cast<float>((b * 11 + n * 5) % 512), 0xFF000000u | (b * 2654435761u)};
		uint64_t begin = NowUs();
		sceGxmBeginScene(ctx, 0, target.renderTarget, nullptr, nullptr, nullptr, &target.colorSurface, &target.depthSurface);
		sceGxmSetVertexProgram(ctx, vertexProgram);
		sceGxmSetFragmentProgram(ctx, fragmentProgram);
		for(uint32_t b = 0; b < batches; b++)
		{
			void* uniforms = nullptr;
			sceGxmReserveVertexDefaultUniformBuffer(ctx, &uniforms);
			sceGxmSetUniformDataF(uniforms, scale, 0, 4, scaleValues);
			sceGxmSetVertexStream(ctx, 0, vertices + b * perBatch);
			sceGxmDraw(ctx, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U16, indices, 63);
		}
		uint64_t submitted = NowUs();
		sceGxmEndScene(ctx, nullptr, nullptr);
		sceGxmFinish(ctx);
		uint64_t finished = NowUs();
		note("draws: %u batches of %u vertices: CPU %.2f us a draw (%llu us), GPU done %llu us later\n", batches, perBatch,
		     static_cast<double>(submitted - begin) / batches, static_cast<unsigned long long>(submitted - begin),
		     static_cast<unsigned long long>(finished - submitted));
	}

	sceGxmShaderPatcherReleaseVertexProgram(device.Patcher(), vertexProgram);
	sceGxmShaderPatcherReleaseFragmentProgram(device.Patcher(), fragmentProgram);
	sceGxmShaderPatcherUnregisterProgram(device.Patcher(), vid);
	sceGxmShaderPatcherUnregisterProgram(device.Patcher(), fid);
	Free(vertexMemory, MemKind::Lpddr);
	Free(indexMemory, MemKind::Lpddr);
	DestroyTarget(target);
	device.Term();
	note("done\n");
	return report;
}
#endif
