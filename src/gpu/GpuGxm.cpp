// Gpu::CDevice on native GXM (docs/GXM_RENDERER.md stage 2; the contract is Gpu.h).
//
// Scenes: BindTarget only records the target; the first draw (or clear) begins a GXM scene on it, and
// a change of target, a read-back, a copy from it or Present ends it. A scene that resumes the same
// binding (after a read-back or a copy broke it) loads the color (GXM always does) and the depth
// (depth surfaces force load and store), so a scene break is invisible to the renderer.
//
// Fences: every scene ends with a fragment notification writing its serial number; resources remember
// the last scene that read or wrote them, and the CPU waits for that scene only when it must.
//
// Memory: textures, targets and buffers come from a heap of GPU-mapped LPDDR chunks; vertices and
// indices the backend copies (client memory) go to a ring released by scene, AllocTransient to a ring
// released by frame (Present). The screen is three CDRAM buffers shown through the display queue.
#include "GpuGxm.h"

#if defined(__vita__)
#include "GxmCore.h"
#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <tuple>
#include <unordered_map>
#include <vector>
#include <arm_neon.h>
#include <psp2/display.h>
#include <psp2/io/fcntl.h>
#include <psp2/io/stat.h>
#include <psp2/kernel/processmgr.h>
#include <psp2/kernel/sysmem.h>
#include <psp2/kernel/threadmgr.h>

using namespace Gpu;

namespace
{
	const uint32_t SCREEN_BUFFERS = 3;
	const uint32_t HEAP_CHUNK_SIZE = 16 * 1024 * 1024;
	const uint32_t FRAME_RING_SIZE = 16 * 1024 * 1024; //AllocTransient (released by frame)
	const uint32_t DRAW_RING_SIZE = 8 * 1024 * 1024;   //copies of client vertices and indices (released by scene)
	const uint32_t SEQUENCE_COUNT = 65536;             //indices 0..65535 for draws without indices
	std::string g_cacheDir = "ux0:data/VitaPS2/gxp";

	uint32_t AlignUp(uint32_t value, uint32_t alignment)
	{
		return (value + alignment - 1) & ~(alignment - 1);
	}

	//Copies into uncached GPU memory in 64-byte NEON blocks (whole bursts for the write buffer)
	void CopyToGpu(void* destination, const void* source, uint32_t size)
	{
		auto* d = static_cast<uint8_t*>(destination);
		auto* s = static_cast<const uint8_t*>(source);
		while(size >= 64)
		{
			uint8x16_t a = vld1q_u8(s), b = vld1q_u8(s + 16), c = vld1q_u8(s + 32), e = vld1q_u8(s + 48);
			vst1q_u8(d, a);
			vst1q_u8(d + 16, b);
			vst1q_u8(d + 32, c);
			vst1q_u8(d + 48, e);
			s += 64;
			d += 64;
			size -= 64;
		}
		if(size) std::memcpy(d, s, size);
	}

}
namespace Gpu
{
	bool g_gxmReadBackCached = false;
}
namespace
{
	//Copies out of uncached GPU memory: 128 bytes a vldm/vstm (much faster than memcpy's loads there)
	void CopyFromGpu(void* destination, const void* source, uint32_t size)
	{
		auto* d = static_cast<uint8_t*>(destination);
		auto* s = static_cast<const uint8_t*>(source);
		uint32_t blocks = size / 128;
		for(uint32_t i = 0; i < blocks; i++)
		{
			asm volatile("vldm %[s]!, {d0-d15}\n\tvstm %[d]!, {d0-d15}\n\t"
			             : [s] "+r"(s), [d] "+r"(d)
			             :
			             : "d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8", "d9", "d10", "d11", "d12", "d13", "d14", "d15", "memory");
		}
		if(size % 128) std::memcpy(d, s, size % 128);
	}

	//Rows into GPU memory: one copy when both sides are contiguous
	void CopyRows(uint8_t* destination, uint32_t destinationStride, const void* source, uint32_t sourceStride, uint32_t rowBytes, uint32_t rows)
	{
		if((destinationStride == rowBytes) && (sourceStride == rowBytes))
		{
			CopyToGpu(destination, source, rowBytes * rows);
			return;
		}
		for(uint32_t row = 0; row < rows; row++)
			CopyToGpu(destination + row * destinationStride, static_cast<const uint8_t*>(source) + row * sourceStride, rowBytes);
	}

	uint64_t NowUs()
	{
		return sceKernelGetProcessTimeWide();
	}

	//---- Display queue: the buffer GXM finished goes to the screen
	struct DISPLAY_DATA
	{
		void* address;
		uint32_t width, height, stride;
		uint32_t waitVblank;
	};

	void DisplayCallback(const void* data)
	{
		auto display = static_cast<const DISPLAY_DATA*>(data);
		SceDisplayFrameBuf frameBuffer;
		std::memset(&frameBuffer, 0, sizeof(frameBuffer));
		frameBuffer.size = sizeof(frameBuffer);
		frameBuffer.base = display->address;
		frameBuffer.pitch = display->stride;
		frameBuffer.pixelformat = SCE_DISPLAY_PIXELFORMAT_A8B8G8R8;
		frameBuffer.width = display->width;
		frameBuffer.height = display->height;
		sceDisplaySetFrameBuf(&frameBuffer, SCE_DISPLAY_SETBUF_NEXTFRAME);
		if(display->waitVblank) sceDisplayWaitVblankStart();
	}

	//---- GPU memory heap: chunks mapped for the GPU, first fit with coalescing
	struct ALLOCATION
	{
		int32_t chunk = -1;
		uint32_t offset = 0, size = 0;
		uint8_t* cpu = nullptr;
		uint8_t heap = 0; //CGxmDevice::m_heaps index
		explicit operator bool() const
		{
			return cpu != nullptr;
		}
	};

	class CHeap
	{
	public:
		void Init(Gxm::MemKind kind, uint8_t index)
		{
			m_kind = kind;
			m_index = index;
		}
		SceUID Uid(int32_t chunk) const
		{
			return m_chunks[chunk].memory.uid;
		}
		ALLOCATION Alloc(uint32_t size, uint32_t alignment)
		{
			size = AlignUp(std::max<uint32_t>(size, 1), 16);
			for(uint32_t pass = 0; pass < 2; pass++)
			{
				//Best fit: the smallest free block that holds it (keeps large blocks for large textures)
				int32_t bestChunk = -1;
				uint32_t bestKey = 0, bestWaste = 0xFFFFFFFFu;
				for(size_t c = 0; c < m_chunks.size(); c++)
				{
					auto& chunk = m_chunks[c];
					if(!chunk.memory) continue;
					for(const auto& block : chunk.free)
					{
						uint32_t start = AlignUp(block.first, alignment);
						uint32_t end = block.first + block.second;
						if(start + size > end) continue;
						uint32_t waste = block.second - size;
						if(waste < bestWaste)
						{
							bestWaste = waste;
							bestChunk = static_cast<int32_t>(c);
							bestKey = block.first;
							if(waste == 0) break;
						}
					}
					if(bestWaste == 0) break;
				}
				if(bestChunk >= 0)
				{
					auto& chunk = m_chunks[bestChunk];
					auto it = chunk.free.find(bestKey);
					uint32_t start = AlignUp(it->first, alignment);
					uint32_t end = it->first + it->second;
					uint32_t before = start - it->first, after = end - (start + size);
					uint32_t freeStart = it->first;
					chunk.free.erase(it);
					if(before) chunk.free[freeStart] = before;
					if(after) chunk.free[start + size] = after;
					ALLOCATION allocation;
					allocation.chunk = bestChunk;
					allocation.offset = start;
					allocation.size = size;
					allocation.cpu = static_cast<uint8_t*>(chunk.memory.base) + start;
					allocation.heap = m_index;
					m_used += size;
					return allocation;
				}
				if(pass == 1) break;
				//A new chunk: 16 MB, else smaller ones down to what this needs (the system may have no 16 MB block left)
				CHUNK chunk;
				uint32_t needed = AlignUp(size + alignment, 4096);
				for(uint32_t chunkSize = std::max(HEAP_CHUNK_SIZE, needed); !chunk.memory; chunkSize /= 2)
				{
					if(chunkSize < needed) chunkSize = needed;
					chunk.memory = Gxm::Alloc(m_kind, chunkSize);
					if(chunk.memory || (chunkSize == needed)) break;
				}
				if(!chunk.memory) return ALLOCATION();
				chunk.free[0] = chunk.memory.size;
				m_total += chunk.memory.size;
				m_chunks.push_back(std::move(chunk));
			}
			return ALLOCATION();
		}
		//Diagnostics: chunks, total and largest free block
		void Describe(char* text, size_t size) const
		{
			uint32_t largest = 0, blocks = 0;
			for(const auto& chunk : m_chunks)
				for(const auto& block : chunk.free)
				{
					largest = std::max(largest, block.second);
					blocks++;
				}
			std::snprintf(text, size, "%u chunks %llu KB, free %llu KB in %u blocks (largest %u KB)", static_cast<unsigned>(m_chunks.size()),
			              static_cast<unsigned long long>(m_total / 1024), static_cast<unsigned long long>((m_total - m_used) / 1024), blocks, largest / 1024);
		}

		void Free(const ALLOCATION& allocation)
		{
			if(!allocation) return;
			auto& chunk = m_chunks[allocation.chunk];
			uint32_t start = allocation.offset, size = allocation.size;
			m_used -= size;
			auto next = chunk.free.lower_bound(start);
			if(next != chunk.free.end() && (start + size == next->first))
			{
				size += next->second;
				next = chunk.free.erase(next);
			}
			if(next != chunk.free.begin())
			{
				auto previous = std::prev(next);
				if(previous->first + previous->second == start)
				{
					previous->second += size;
					return;
				}
			}
			chunk.free[start] = size;
		}

		uint64_t FreeBytes() const
		{
			return m_total - m_used;
		}

		void Term()
		{
			for(auto& chunk : m_chunks) Gxm::Free(chunk.memory, m_kind);
			m_chunks.clear();
			m_total = m_used = 0;
		}

	private:
		struct CHUNK
		{
			Gxm::MEMORY memory;
			std::map<uint32_t, uint32_t> free;
		};
		std::vector<CHUNK> m_chunks;
		Gxm::MemKind m_kind = Gxm::MemKind::Lpddr;
		uint8_t m_index = 0;
		uint64_t m_total = 0, m_used = 0;
	};

	//---- Ring of GPU memory, released in segments (each closed with the fence after which it is free)
	struct RING
	{
		Gxm::MEMORY memory;
		uint32_t head = 0, tail = 0;
		bool open = false; //data allocated since the last Close
		std::deque<std::pair<uint32_t, uint32_t>> pending; //(segment end, fence)

		bool Empty() const
		{
			return pending.empty() && !open;
		}
		template <typename COMPLETE>
		void Reclaim(COMPLETE complete)
		{
			while(!pending.empty() && complete(pending.front().second))
			{
				tail = pending.front().first;
				pending.pop_front();
			}
			if(Empty()) head = tail = 0;
		}
		uint8_t* Fit(uint32_t size, uint32_t alignment)
		{
			uint32_t start = AlignUp(head, alignment);
			if(Empty())
			{
				if(size > memory.size) return nullptr;
				start = 0;
			}
			else if(head >= tail)
			{
				//Live data in [tail, head): space at the end, else at the start (strictly below tail)
				if(start + size > memory.size)
				{
					if(size >= tail) return nullptr;
					start = 0;
				}
			}
			else
			{
				//Live data in [tail, end) and [0, head)
				if(start + size >= tail) return nullptr;
			}
			head = start + size;
			open = true;
			return static_cast<uint8_t*>(memory.base) + start;
		}
		void Close(uint32_t fence)
		{
			if(!open) return;
			pending.emplace_back(head, fence);
			open = false;
		}
	};

	uint64_t Hash64(const char* text, uint64_t seed)
	{
		uint64_t hash = 14695981039346656037ull ^ seed;
		for(const char* p = text; *p; p++)
		{
			hash ^= static_cast<uint8_t>(*p);
			hash *= 1099511628211ull;
		}
		return hash;
	}

	//---- Shader sources
	const char* g_batchVertexCg =
	    "void main(float4 aPosition, float4 aColor, float2 aTex, float aFog,\n"
	    "	uniform float4 uScale, uniform float4 uDepth,\n"
	    "	out float4 oPosition : POSITION, out float4 vColor : TEXCOORD0, out float2 vTex : TEXCOORD1, out float vFog : TEXCOORD2,\n"
	    "	out float oPointSize : PSIZE)\n"
	    "{\n"
	    "	oPointSize = 1.0;\n"
	    "	oPosition = float4(aPosition.x * uScale.x + aPosition.w * uScale.z, aPosition.y * uScale.y + aPosition.w * uScale.w,\n"
	    "		aPosition.z * uDepth.x + aPosition.w * uDepth.y, aPosition.w);\n"
	    "	vColor = aColor;\n"
	    "	vTex = aTex;\n"
	    "	vFog = (uDepth.z > 0.5) ? saturate((aFog * 256.0 - 0.5) * (1.0 / 255.0)) : 1.0;\n"
	    "}\n";
	const char* g_clearVertexCg =
	    "void main(float2 aPosition, uniform float4 uDepth, out float4 oPosition : POSITION)\n"
	    "{\n"
	    "	oPosition = float4(aPosition, uDepth.x, 1.0);\n"
	    "}\n";
	const char* g_clearFragmentCg =
	    "float4 main(uniform float4 uColor) : COLOR\n"
	    "{\n"
	    "	return uColor;\n"
	    "}\n";
	const char* g_copyVertexCg =
	    "void main(float2 aPosition, float2 aTex, out float4 oPosition : POSITION, out float2 vTex : TEXCOORD0)\n"
	    "{\n"
	    "	oPosition = float4(aPosition, 0.5, 1.0);\n"
	    "	vTex = aTex;\n"
	    "}\n";
	const char* g_copyFragmentCg =
	    "float4 main(float2 vTex : TEXCOORD0, uniform sampler2D uTex) : COLOR\n"
	    "{\n"
	    "	return tex2D(uTex, vTex);\n"
	    "}\n";

	//How a batch fragment is made, from DRAW_STATE (Gpu.h: the fixed-function path's formula)
	enum class TextureFunction : uint32_t
	{
		None,     //rgb = color
		Modulate, //rgb = tex * color * 2
		Decal,    //rgb = tex
	};
	enum class AlphaSource : uint32_t
	{
		Vertex,             //color.a * 2
		Texture,            //tex.a * scale (TCC, decal: 1 doubled, else 2)
		TextureTimesVertex, //tex.a * color.a * scale (TCC, modulate: 2 doubled, else 4)
		Constant,           //fixValue
	};

	//Batch fragment variants: what g_batchFragmentShader (GSH_Hardware.cpp) computes with its uniforms,
	//specialised. Key: texture function (3 bits), alpha source (2), fog (1), alpha test (4: Compare + 1, 0 = none),
	//scissor by discard (1)
	enum : uint32_t
	{
		KEY_TFX_SHIFT = 0,
		KEY_ALPHA_SHIFT = 3,
		KEY_FOG = 1 << 5,
		KEY_TEST_SHIFT = 6,
		KEY_SCISSOR = 1 << 10,
	};

	bool KeyTextured(uint32_t key)
	{
		auto tfx = static_cast<TextureFunction>((key >> KEY_TFX_SHIFT) & 7);
		auto alpha = static_cast<AlphaSource>((key >> KEY_ALPHA_SHIFT) & 3);
		return (tfx != TextureFunction::None) || (alpha == AlphaSource::Texture) || (alpha == AlphaSource::TextureTimesVertex);
	}

	//Color arithmetic in half (16% less GPU time on a full-screen layer than float); texture coordinates and the
	//alpha test's comparison in float
	std::string BatchFragmentCg(uint32_t key)
	{
		auto tfx = static_cast<TextureFunction>((key >> KEY_TFX_SHIFT) & 7);
		auto alpha = static_cast<AlphaSource>((key >> KEY_ALPHA_SHIFT) & 3);
		uint32_t test = (key >> KEY_TEST_SHIFT) & 15;
		bool textured = KeyTextured(key);
		std::string s = "half4 main(half4 vColor : TEXCOORD0, float2 vTex : TEXCOORD1, half vFog : TEXCOORD2";
		if(key & KEY_SCISSOR) s += ", float4 vPos : WPOS";
		if(textured) s += ", uniform sampler2D uTex";
		s += ", uniform float4 uParams, uniform float4 uFog, uniform float4 uScissor) : COLOR\n{\n";
		if(textured) s += "	half4 t = (half4)tex2D(uTex, vTex);\n";
		switch(tfx)
		{
		case TextureFunction::None: s += "	half3 rgb = vColor.rgb;\n"; break;
		case TextureFunction::Modulate: s += "	half3 rgb = t.rgb * vColor.rgb * 2.0h;\n"; break;
		case TextureFunction::Decal: s += "	half3 rgb = t.rgb;\n"; break;
		}
		switch(alpha)
		{
		case AlphaSource::Vertex: s += "	half a = vColor.a * 2.0h;\n"; break;
		case AlphaSource::Texture: s += "	half a = t.a * (half)uParams.x;\n"; break;
		case AlphaSource::TextureTimesVertex: s += "	half a = t.a * vColor.a * (half)uParams.x;\n"; break;
		case AlphaSource::Constant: s += "	half a = (half)uParams.y;\n"; break;
		}
		s += "	rgb = min(rgb, half3(1.0h, 1.0h, 1.0h));\n	a = min(a, 1.0h);\n	float af = a;\n";
		if(key & KEY_FOG) s += "	rgb = lerp((half3)uFog.rgb, rgb, vFog);\n";
		if(test)
		{
			switch(static_cast<Compare>(test - 1))
			{
			case Compare::Less: s += "	if(af >= uParams.z) discard;\n"; break;
			case Compare::Equal: s += "	if(abs(af - uParams.z) >= (0.5 / 255.0)) discard;\n"; break;
			case Compare::LessEqual: s += "	if(af > uParams.z) discard;\n"; break;
			case Compare::Greater: s += "	if(af <= uParams.z) discard;\n"; break;
			case Compare::NotEqual: s += "	if(abs(af - uParams.z) < (0.5 / 255.0)) discard;\n"; break;
			case Compare::GreaterEqual: s += "	if(af < uParams.z) discard;\n"; break;
			default: break;
			}
		}
		if(key & KEY_SCISSOR) s += "	if((vPos.x < uScissor.x) || (vPos.y < uScissor.y) || (vPos.x >= uScissor.z) || (vPos.y >= uScissor.w)) discard;\n";
		s += "	return half4(rgb, a);\n}\n";
		return s;
	}

	SceGxmBlendFactor ToGxm(BlendFactor factor)
	{
		switch(factor)
		{
		case BlendFactor::Zero: return SCE_GXM_BLEND_FACTOR_ZERO;
		case BlendFactor::One: return SCE_GXM_BLEND_FACTOR_ONE;
		case BlendFactor::SrcColor: return SCE_GXM_BLEND_FACTOR_SRC_COLOR;
		case BlendFactor::OneMinusSrcColor: return SCE_GXM_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
		case BlendFactor::SrcAlpha: return SCE_GXM_BLEND_FACTOR_SRC_ALPHA;
		case BlendFactor::OneMinusSrcAlpha: return SCE_GXM_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
		case BlendFactor::DstColor: return SCE_GXM_BLEND_FACTOR_DST_COLOR;
		case BlendFactor::OneMinusDstColor: return SCE_GXM_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
		case BlendFactor::DstAlpha: return SCE_GXM_BLEND_FACTOR_DST_ALPHA;
		case BlendFactor::OneMinusDstAlpha: return SCE_GXM_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
		}
		return SCE_GXM_BLEND_FACTOR_ONE;
	}

	SceGxmBlendFunc ToGxm(BlendOp op)
	{
		switch(op)
		{
		case BlendOp::Add: return SCE_GXM_BLEND_FUNC_ADD;
		case BlendOp::Subtract: return SCE_GXM_BLEND_FUNC_SUBTRACT;
		case BlendOp::ReverseSubtract: return SCE_GXM_BLEND_FUNC_REVERSE_SUBTRACT;
		case BlendOp::Min: return SCE_GXM_BLEND_FUNC_MIN;
		case BlendOp::Max: return SCE_GXM_BLEND_FUNC_MAX;
		}
		return SCE_GXM_BLEND_FUNC_ADD;
	}

	SceGxmDepthFunc ToGxm(Compare compare)
	{
		switch(compare)
		{
		case Compare::Never: return SCE_GXM_DEPTH_FUNC_NEVER;
		case Compare::Less: return SCE_GXM_DEPTH_FUNC_LESS;
		case Compare::Equal: return SCE_GXM_DEPTH_FUNC_EQUAL;
		case Compare::LessEqual: return SCE_GXM_DEPTH_FUNC_LESS_EQUAL;
		case Compare::Greater: return SCE_GXM_DEPTH_FUNC_GREATER;
		case Compare::NotEqual: return SCE_GXM_DEPTH_FUNC_NOT_EQUAL;
		case Compare::GreaterEqual: return SCE_GXM_DEPTH_FUNC_GREATER_EQUAL;
		case Compare::Always: return SCE_GXM_DEPTH_FUNC_ALWAYS;
		}
		return SCE_GXM_DEPTH_FUNC_ALWAYS;
	}

	SceGxmAttributeFormat ToGxm(AttribFormat format)
	{
		switch(format)
		{
		case AttribFormat::F32: return SCE_GXM_ATTRIBUTE_FORMAT_F32;
		case AttribFormat::U8N: return SCE_GXM_ATTRIBUTE_FORMAT_U8N;
		case AttribFormat::S16: return SCE_GXM_ATTRIBUTE_FORMAT_S16;
		case AttribFormat::U16: return SCE_GXM_ATTRIBUTE_FORMAT_U16;
		case AttribFormat::S16N: return SCE_GXM_ATTRIBUTE_FORMAT_S16N;
		}
		return SCE_GXM_ATTRIBUTE_FORMAT_F32;
	}

	//Blend state and color mask as a key (SceGxmBlendInfo is 4 bytes); NO_BLEND: no blend info (plain writes)
	const uint32_t NO_BLEND = 0xFFFFFFFFu;
	uint32_t BlendKey(const BLEND& blend, const bool colorMask[4])
	{
		uint8_t mask = (colorMask[0] ? SCE_GXM_COLOR_MASK_R : 0) | (colorMask[1] ? SCE_GXM_COLOR_MASK_G : 0) |
		               (colorMask[2] ? SCE_GXM_COLOR_MASK_B : 0) | (colorMask[3] ? SCE_GXM_COLOR_MASK_A : 0);
		if(!blend.enabled && (mask == SCE_GXM_COLOR_MASK_ALL)) return NO_BLEND;
		SceGxmBlendInfo info;
		std::memset(&info, 0, sizeof(info));
		info.colorMask = mask;
		if(blend.enabled)
		{
			info.colorFunc = ToGxm(blend.colorOp);
			info.alphaFunc = ToGxm(blend.alphaOp);
			info.colorSrc = ToGxm(blend.colorSrc);
			info.colorDst = ToGxm(blend.colorDst);
			info.alphaSrc = ToGxm(blend.alphaSrc);
			info.alphaDst = ToGxm(blend.alphaDst);
		}
		else
		{
			info.colorFunc = SCE_GXM_BLEND_FUNC_NONE;
			info.alphaFunc = SCE_GXM_BLEND_FUNC_NONE;
			info.colorSrc = SCE_GXM_BLEND_FACTOR_ONE;
			info.colorDst = SCE_GXM_BLEND_FACTOR_ZERO;
			info.alphaSrc = SCE_GXM_BLEND_FACTOR_ONE;
			info.alphaDst = SCE_GXM_BLEND_FACTOR_ZERO;
		}
		uint32_t key;
		std::memcpy(&key, &info, sizeof(key));
		return key;
	}

	class CGxmDevice : public CDevice
	{
	public:
		~CGxmDevice() override
		{
			Shutdown();
		}
		Backend GetBackend() const override
		{
			return Backend::Gxm;
		}
		bool Init(uint32_t screenWidth, uint32_t screenHeight, std::string& error) override;
		void Shutdown() override;

		void BeginScreen(uint32_t clearColor) override;
		void Present(bool waitVblank) override;
		void Finish() override;
		uint64_t FrameNumber() const override
		{
			return m_frame;
		}

		Texture CreateTexture(uint32_t width, uint32_t height, TextureFormat, const void* pixels) override;
		void SetTextureImage(Texture, uint32_t width, uint32_t height, const void* pixels) override;
		void UpdateTexture(Texture, uint32_t x, uint32_t y, uint32_t width, uint32_t height, const void* pixels, uint32_t strideBytes) override;
		void DestroyTexture(Texture) override;
		void* TextureData(Texture, uint32_t& strideBytes) override;

		Target CreateTarget(Texture color, bool depth) override;
		void DestroyTarget(Target) override;
		Texture TargetColor(Target) const override;
		void BindTarget(Target, bool loadDepth) override;
		void Viewport(int32_t x, int32_t y, uint32_t width, uint32_t height) override;
		void ClearColor(uint32_t rgba) override;
		void ClearDepth(float depth) override;
		void CopyTargetToTexture(Target source, int32_t sx, int32_t sy, Texture destination, int32_t dx, int32_t dy, uint32_t width, uint32_t height) override;
		void ReadPixels(Target, int32_t x, int32_t y, uint32_t width, uint32_t height, void* pixels) override;
		void SyncTarget(Target) override;

		Buffer CreateBuffer(uint32_t size) override;
		void* MapBuffer(Buffer) override;
		void UnmapBuffer(Buffer) override;
		void DestroyBuffer(Buffer) override;
		TRANSIENT AllocTransient(uint32_t size) override;

		void DrawBatch(const DRAW_STATE&, Primitive, const VERTICES&) override;

		Program CreateProgram(const PROGRAM_DESC&, std::string& error) override;
		void DestroyProgram(Program) override;
		void SetUniform(Program, uint32_t index, const float* values, uint32_t count) override;
		void Draw(Program, const PIPELINE&, Primitive, const VERTICES&) override;

		uint64_t FreeGpuMemory() const override;

		std::string Diagnostics() const;
		//Costs since the last profile line (gxm_profile_on.txt next to the shader cache folder: gxm_profile.txt every 120 frames)
		struct STATS
		{
			uint64_t waitUs = 0, waits = 0, readUs = 0, readBytes = 0, reads = 0;
			uint64_t uploadUs = 0, uploadBytes = 0, updates = 0, setImages = 0, orphans = 0, textures = 0;
			uint64_t allocUs = 0, allocs = 0, renderTargetUs = 0, renderTargets = 0, targets = 0;
			uint64_t finishUs = 0, finishes = 0, copyBytes = 0, scenes = 0;
			uint64_t allocWaits = 0, readMoves = 0;
			uint64_t depthScenes = 0, depthClearsAsBackground = 0;
			uint64_t batches = 0, batchDiscardAlpha = 0, batchDiscardScissor = 0;
			uint64_t beginUs = 0, endUs = 0, drawPrepareUs = 0, drawUniformUs = 0, drawIssueUs = 0, uniformBytes = 0;
		};
		STATS m_stats;
		//Why scenes end (profile): set for the length of a call, read by EndScene
		enum END_REASON : uint8_t
		{
			END_OTHER,
			END_BIND,        //BindTarget to another target (or depth coming into use)
			END_READBACK,    //ReadPixels, SyncTarget
			END_COPY_SOURCE, //CopyTargetToTexture from the open scene's target
			END_COPY_SCENE,  //CopyTargetToTexture's own scene on the destination
			END_PRESENT,
			END_TEXTURE,     //SetTextureImage, UpdateTexture, DestroyTexture, TextureData on a texture in use
			END_TARGET,      //DestroyTarget
			END_FINISH,
			END_RING,        //the copy ring full
			END_DEPTH_CLEAR, //a ClearDepth with no draw stored
			END_MEMORY,      //GPU memory waits, MapBuffer
			END_COUNT
		};
		uint8_t m_endReason = END_OTHER;
		struct END_REASON_SCOPE
		{
			uint8_t& reason;
			uint8_t previous;
			END_REASON_SCOPE(uint8_t& r, uint8_t value)
			    : reason(r)
			    , previous(r)
			{
				if(reason == END_OTHER) reason = value;
			}
			~END_REASON_SCOPE()
			{
				reason = previous;
			}
		};
		uint64_t m_sceneEnds[END_COUNT] = {};
		uint32_t m_sceneDraws = 0;           //draws (and clears, copies) in the open scene
		uint32_t m_bindToWidth = 0, m_bindToHeight = 0;
		struct BIND_SWITCH
		{
			uint64_t count = 0, draws = 0, few = 0; //few: scenes of 2 draws or fewer
		};
		std::map<uint64_t, BIND_SWITCH> m_bindSwitches; //from width, height -> to width, height
		//Scene reordering ceiling (profile): each scene of a Present with the texture it draws into and the
		//textures its draws read; CPU reads and writes of textures go in as entries of their own (pseudo).
		//At the Present, a scene going back to a target drawn earlier in it could join that earlier scene
		//when nothing between reads that target or writes what the scene reads
		struct SCENE_LOG
		{
			const void* writes = nullptr;
			std::vector<const void*> reads;
			bool pseudo = false;
		};
		std::vector<SCENE_LOG> m_sceneLog;
		std::vector<const void*> m_sceneReads;
		bool m_sceneLogSkipRead = false;
		uint64_t m_reorderScenes = 0, m_reorderRevisits = 0, m_reorderFree = 0, m_reorderSame = 0;
		const void* SceneLogKey(Texture handle)
		{
			return handle ? static_cast<const void*>(GetTexture(handle)) : static_cast<const void*>(&m_screenWidth);
		}
		void SceneLogPseudo(const void* writes, const void* reads)
		{
			if(!m_profileFile) return;
			SCENE_LOG entry;
			entry.pseudo = true;
			entry.writes = writes;
			if(reads) entry.reads.push_back(reads);
			m_sceneLog.push_back(std::move(entry));
		}
		void AnalyzeSceneLog();
		enum CALL
		{
			CALL_CreateTexture,
			CALL_SetTextureImage,
			CALL_UpdateTexture,
			CALL_DestroyTexture,
			CALL_TextureData,
			CALL_CreateTarget,
			CALL_DestroyTarget,
			CALL_BindTarget,
			CALL_ClearColor,
			CALL_ClearDepth,
			CALL_CopyTargetToTexture,
			CALL_ReadPixels,
			CALL_SyncTarget,
			CALL_CreateBuffer,
			CALL_MapBuffer,
			CALL_DestroyBuffer,
			CALL_AllocTransient,
			CALL_DrawBatch,
			CALL_Draw,
			CALL_SetUniform,
			CALL_Present,
			CALL_COUNT
		};
		uint64_t m_callUs[CALL_COUNT] = {}, m_calls[CALL_COUNT] = {};
		//Time in a public call (profile on only; nested calls count in both)
		struct CALL_TIMER
		{
			CGxmDevice* device;
			uint32_t call;
			uint64_t start;
			CALL_TIMER(CGxmDevice* d, uint32_t c)
			    : device(d->m_profileFile ? d : nullptr)
			    , call(c)
			    , start(d->m_profileFile ? NowUs() : 0)
			{
			}
			~CALL_TIMER()
			{
				if(!device) return;
				device->m_callUs[call] += NowUs() - start;
				device->m_calls[call]++;
			}
		};
		FILE* m_profileFile = nullptr;
		uint64_t m_profileStart = 0;
		void WriteProfile();
		//GPU timeline: when each scene was submitted and when the GPU finished it (polled every m_gpuPollUs)
		enum : uint32_t
		{
			TIMELINE = 4096
		};
		uint64_t m_submitUs[TIMELINE] = {};
		volatile uint64_t m_doneUs[TIMELINE] = {};
		uint32_t m_sceneKind[TIMELINE] = {}; //width << 17 | height << 1 | depth
		volatile bool m_timerRun = false;
		SceUID m_timerThread = -1;
		uint32_t m_gpuPollUs = 200;
		uint32_t m_timelineNext = 1; //next scene to account for in the profile
		uint64_t m_timelineLastDone = 0;
		static int GpuTimerThread(SceSize, void* argument)
		{
			auto device = *static_cast<CGxmDevice**>(argument);
			uint32_t last = *device->m_notify;
			while(device->m_timerRun)
			{
				uint32_t value = *device->m_notify;
				if(value != last)
				{
					uint64_t now = NowUs();
					for(uint32_t scene = last + 1; static_cast<int32_t>(value - scene) >= 0; scene++) device->m_doneUs[scene % TIMELINE] = now;
					last = value;
				}
				sceKernelDelayThread(device->m_gpuPollUs);
			}
			return 0;
		}
		//Self test: scissors by region clip only (true) or with the discard variant where not tile aligned (false)
		bool m_regionClipExact = false;
		uint32_t m_errors = 0;
		uint32_t m_allocFailures = 0;
		//Self test: DrawBatch time by stage (geometry and scene, programs and state, texture and uniforms, draws)
		//Where target colors and depth buffers live: 0 uncached LPDDR, 1 cached LPDDR (read-backs synced by
		//sceKernelSyncVMDomain: correct, but a 1 MB read took 17.6 ms, 5.6 uncached), 2 CDRAM (the GPU's fast memory)
		uint8_t m_targetHeap = 2;
		//Where textures live (same numbering; CDRAM: GPU reads off the LPDDR bus the CPU uses)
		uint8_t m_textureHeap = 0; //LPDDR: CDRAM sampled only ~6% faster in RE4 and filled CDRAM, pushing targets to LPDDR (2x a scene)
		//The vertex and transient rings: CDRAM (GPU vertex reads), LPDDR when CDRAM has no room
		Gxm::MemKind m_frameRingKind = Gxm::MemKind::Lpddr, m_drawRingKind = Gxm::MemKind::Lpddr;
		//scenesPerFrame of render target objects (a scene more than these in flight on one waits for the GPU)
		uint32_t m_scenesPerFrame = 8; //16 refused (805B0003)
		//CopyTargetToTexture's own scene covers the copied rectangle only (a sub-surface; false: the whole destination)
		bool m_copySubSurface = true;
		//A target read back moves its color to LPDDR (read 200 MB/s against 170 from CDRAM), once
		bool m_readBackToLpddr = false; //off: LPDDR scenes cost the GPU 2x (1.96 against 0.88 ms on 512x448), and the GPU backlog is what read-backs wait on
		//Fence waits spin this long before sleeping (us)
		uint64_t m_spinUs = 2000;
		uint32_t m_firstRenderTargetError = 0, m_refusedScenesPerFrame = 0; //GXM refused a render target with this many scenes
		bool m_profileOn = false;
		//Self test: us a call of sceGxmSetFragmentProgram alternating between the cached batch programs (0 when fewer than 2)
		//Self test: the texture sampled as swizzled (contents not reordered: GPU cost only), nearest, repeat
		void ForceSwizzled(Texture handle)
		{
			TEXTURE* texture = GetTexture(handle);
			if(!texture) return;
			SAMPLER sampler;
			sampler.wrapS = sampler.wrapT = Wrap::Repeat;
			sceGxmTextureInitSwizzled(&texture->desc, texture->memory.cpu, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR, texture->width, texture->height, 0);
			sceGxmTextureSetUAddrMode(&texture->desc, SCE_GXM_TEXTURE_ADDR_REPEAT);
			sceGxmTextureSetVAddrMode(&texture->desc, SCE_GXM_TEXTURE_ADDR_REPEAT);
			texture->descSampler = sampler;
			texture->descValid = true;
		}
		double BenchFragmentSwitch()
		{
			std::vector<SceGxmFragmentProgram*> programs;
			for(auto& entry : m_batchPrograms)
				if(entry.second.program) programs.push_back(entry.second.program);
			if((programs.size() < 2) || !EnsureScene()) return 0;
			uint64_t begin = NowUs();
			for(uint32_t n = 0; n < 2000; n++) sceGxmSetFragmentProgram(m_context, programs[n % programs.size()]);
			double result = static_cast<double>(NowUs() - begin) / 2000;
			m_setFragment = nullptr;
			m_fragmentUniformOwner = nullptr;
			m_stateValid = false;
			return result;
		}
		uint64_t m_profile[4] = {};

	private:
		struct SHADER
		{
			std::vector<uint8_t> gxp;
			SceGxmShaderPatcherId id = nullptr;
			const SceGxmProgram* Program() const
			{
				return reinterpret_cast<const SceGxmProgram*>(gxp.data());
			}
		};
		struct TEXTURE
		{
			bool used = false;
			uint32_t width = 0, height = 0, stride = 0;
			TextureFormat format = TextureFormat::Rgba8;
			ALLOCATION memory;
			uint32_t lastRead = 0, lastWrite = 0; //scenes
			SceGxmTexture desc;
			SAMPLER descSampler;
			bool descValid = false;
			bool defined = false; //contents written (else nothing to keep when moved)
		};
		struct TARGET
		{
			bool used = false;
			Texture color = 0;
			bool depth = false;
			ALLOCATION depthMemory;
			SceGxmDepthStencilSurface depthSurface;
			SceGxmRenderTarget* renderTarget = nullptr;
			uint32_t lastScene = 0;
			uint32_t depthWidth = 0, depthHeight = 0; //tile-aligned size of the depth memory
		};
		struct BUFFER
		{
			bool used = false;
			ALLOCATION memory;
			uint32_t lastRead = 0;
		};
		struct BATCH_FRAGMENT
		{
			SHADER* shader = nullptr;
			const SceGxmProgramParameter *params = nullptr, *fog = nullptr, *scissor = nullptr;
			int32_t textureUnit = -1;
			bool hasUniforms = false;
		};
		struct UNIFORM
		{
			const SceGxmProgramParameter *vertex = nullptr, *fragment = nullptr;
			uint32_t size = 4;
			uint32_t count = 4; //floats set last (uploaded: arrays only partly used keep their old values on the GPU side too)
			std::vector<float> values = std::vector<float>(4, 0.0f);
		};
		struct PROGRAM
		{
			bool used = false;
			SHADER *vertexShader = nullptr, *fragmentShader = nullptr;
			SceGxmVertexProgram* vertexProgram = nullptr;
			uint16_t stride = 0;
			std::vector<UNIFORM> uniforms;
			int32_t samplerUnits[MAX_SAMPLERS] = {-1, -1};
			bool vertexUniforms = false, fragmentUniforms = false;
		};
		struct SCREEN_BUFFER
		{
			Gxm::MEMORY memory;
			SceGxmColorSurface surface;
			SceGxmSyncObject* sync = nullptr;
		};
		//A draw after geometry preparation: stream address, primitive, indices
		struct DRAW_PART
		{
			const uint8_t* stream;
			SceGxmPrimitiveType primitive;
			const uint16_t* indices;
			uint32_t count;
		};

		void Fail(const char* what, int code);
		bool IsComplete(uint32_t fence) const
		{
			return static_cast<int32_t>(*m_notify - fence) >= 0;
		}
		void WaitFence(uint32_t fence);
		void ProcessDeferred();
		void FreeLater(const ALLOCATION& allocation, uint32_t fence);
		uint32_t Later(uint32_t a, uint32_t b) const
		{
			return (static_cast<int32_t>(a - b) >= 0) ? a : b;
		}
		ALLOCATION HeapAlloc(uint32_t size, uint32_t alignment, uint8_t heap = 0);
		uint8_t* DrawRingAlloc(uint32_t size, uint32_t alignment);
		SceGxmRenderTarget* RenderTargetFor(uint32_t width, uint32_t height);

		bool EnsureScene();
		bool BeginScene(const SceGxmColorSurface* color, SceGxmDepthStencilSurface* depth, SceGxmRenderTarget* renderTarget, SceGxmSyncObject* sync);
		void EndScene();
		void InvalidateState()
		{
			m_stateValid = false;
		}
		void SetPrograms(const SceGxmVertexProgram* vertex, const SceGxmFragmentProgram* fragment);
		void SetDepth(bool test, Compare func, bool write);
		void SetCull(SceGxmCullMode cull);
		void SetPolygon(Primitive primitive);
		void SetViewportState(float x, float y, float width, float height);
		void SetRegion(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1);
		void ApplyViewport()
		{
			SetViewportState(static_cast<float>(m_viewX), static_cast<float>(m_viewY), static_cast<float>(m_viewWidth), static_cast<float>(m_viewHeight));
		}

		SHADER* GetShader(const char* source, bool fragment, std::string& error);
		void ReleaseShader(SHADER*);
		SceGxmFragmentProgram* GetFragmentProgram(SHADER*, uint32_t blendKey, const SceGxmProgram* vertexProgram);
		SceGxmVertexProgram* PatchVertexProgram(SHADER*, const SceGxmVertexAttribute*, uint32_t count, uint16_t stride);
		BATCH_FRAGMENT* GetBatchFragment(uint32_t key);
		const SceGxmTexture* TextureDesc(TEXTURE&, const SAMPLER&);

		bool AllocDepth(TARGET&, uint32_t width, uint32_t height);
		bool PrepareGeometry(Primitive, const VERTICES&, uint32_t stride);
		bool TryPrepareGeometry(Primitive, const VERTICES&, uint32_t stride);
		void IssueGeometry(const VERTICES&);
		void CopyQuad(float* vertices, const SceGxmTexture* source, float u0, float v0, float u1, float v1, float x0, float y0, float x1, float y1);
		void ClearQuad(uint32_t rgba, bool color, float depth);

		TEXTURE* GetTexture(Texture handle)
		{
			return (handle && handle < m_textures.size() && m_textures[handle].used) ? &m_textures[handle] : nullptr;
		}
		TARGET* GetTarget(Target handle)
		{
			return (handle && handle < m_targets.size() && m_targets[handle].used) ? &m_targets[handle] : nullptr;
		}
		BUFFER* GetBuffer(Buffer handle)
		{
			return (handle && handle < m_buffers.size() && m_buffers[handle].used) ? &m_buffers[handle] : nullptr;
		}
		PROGRAM* GetProgram(Program handle)
		{
			return (handle && handle < m_programs.size() && m_programs[handle].used) ? &m_programs[handle] : nullptr;
		}
		void PrepareCpuAccess(TEXTURE&);

		Gxm::CDevice m_core;
		SceGxmContext* m_context = nullptr;
		SceGxmShaderPatcher* m_patcher = nullptr;
		bool m_initialized = false;
		volatile unsigned int* m_notify = nullptr;
		uint32_t m_nextScene = 1;     //serial of the open (or next) scene
		uint32_t m_lastSubmitted = 0; //serial of the last scene ended

		//Display
		SCREEN_BUFFER m_screen[SCREEN_BUFFERS];
		SceGxmRenderTarget* m_screenTarget = nullptr;
		uint32_t m_screenWidth = 0, m_screenHeight = 0, m_screenStride = 0;
		uint32_t m_front = 0, m_back = 1;
		uint32_t m_screenLastScene = 0;
		uint64_t m_frame = 0;
		std::deque<uint32_t> m_frameFences;

		//Memory
		CHeap m_heaps[3]; //0: LPDDR uncached; 1: LPDDR cached (kept coherent with sceKernelSyncVMDomain); 2: CDRAM
		uint64_t HeapFreeBytes() const
		{
			return m_heaps[0].FreeBytes() + m_heaps[1].FreeBytes() + m_heaps[2].FreeBytes();
		}
		void HeapFree(const ALLOCATION& allocation)
		{
			m_heaps[allocation.heap].Free(allocation);
		}
		//Cached memory and the GPU: CPU writes written back, stale lines dropped (no-op for uncached memory)
		void SyncCpu(const ALLOCATION& allocation, uint32_t offset, uint32_t size)
		{
			if((allocation.heap != 1) || !size) return;
			int result = sceKernelSyncVMDomain(m_heaps[1].Uid(allocation.chunk), allocation.cpu + offset, size);
			if(result < 0) Fail("sceKernelSyncVMDomain", result);
		}
		RING m_frameRing, m_drawRing;
		ALLOCATION m_sequence;
		std::vector<std::pair<uint32_t, ALLOCATION>> m_deferred;

		std::vector<TEXTURE> m_textures = std::vector<TEXTURE>(1);
		std::vector<TARGET> m_targets = std::vector<TARGET>(1);
		std::vector<BUFFER> m_buffers = std::vector<BUFFER>(1);
		std::vector<PROGRAM> m_programs = std::vector<PROGRAM>(1);
		std::map<uint32_t, SceGxmRenderTarget*> m_renderTargets;

		//Scene
		bool m_sceneOpen = false;
		Target m_bound = 0;
		bool m_boundLoadDepth = false;
		bool m_boundFirstScene = true;
		//ClearDepth before the bound target's scene began: the next scene starts at this depth instead of loading
		bool m_pendingDepthClear = false;
		float m_pendingDepthValue = 0;
		void FlushPendingDepthClear()
		{
			if(!m_pendingDepthClear || m_sceneOpen) return;
			END_REASON_SCOPE endReason(m_endReason, END_DEPTH_CLEAR);
			//A scene with the clear drawn (GXM stores nothing for a scene without draws)
			float value = m_pendingDepthValue;
			m_pendingDepthClear = false;
			ClearQuad(0, false, value);
			if(m_sceneOpen) EndScene();
			m_pendingDepthClear = false;
		}
		uint32_t m_sceneWidth = 0, m_sceneHeight = 0;
		bool m_sceneDepth = false;
		Texture m_sceneColor = 0; //the texture the open scene draws into (0: screen or none)
		SceGxmColorSurface m_colorSurface;
		int32_t m_viewX = 0, m_viewY = 0;
		uint32_t m_viewWidth = 0, m_viewHeight = 0;

		//GXM state set in the open scene
		bool m_stateValid = false;
		const SceGxmVertexProgram* m_setVertex = nullptr;
		const SceGxmFragmentProgram* m_setFragment = nullptr;
		SceGxmDepthFunc m_setDepthFunc = SCE_GXM_DEPTH_FUNC_ALWAYS;
		SceGxmDepthWriteMode m_setDepthWrite = SCE_GXM_DEPTH_WRITE_DISABLED;
		SceGxmCullMode m_setCull = SCE_GXM_CULL_NONE;
		SceGxmPolygonMode m_setPolygon = SCE_GXM_POLYGON_MODE_TRIANGLE_FILL;
		float m_setViewport[4] = {};
		bool m_setViewportScreen = false;
		uint32_t m_setRegion[4] = {};

		//Shaders
		std::unordered_map<uint64_t, SHADER*> m_shaders;
		std::map<std::tuple<SHADER*, uint32_t, const SceGxmProgram*>, SceGxmFragmentProgram*> m_fragmentPrograms;
		std::vector<SceGxmVertexProgram*> m_vertexPrograms;
		std::unordered_map<uint32_t, BATCH_FRAGMENT> m_batchFragments;
		SHADER *m_batchVertexShader = nullptr, *m_clearVertexShader = nullptr, *m_clearFragmentShader = nullptr;
		SHADER *m_copyVertexShader = nullptr, *m_copyFragmentShader = nullptr;
		SceGxmVertexProgram *m_batchVertexProgram = nullptr, *m_clearVertexProgram = nullptr, *m_copyVertexProgram = nullptr;
		const SceGxmProgramParameter *m_batchScale = nullptr, *m_batchDepth = nullptr;
		const SceGxmProgramParameter *m_clearDepthParam = nullptr, *m_clearColorParam = nullptr;
		int32_t m_copyTextureUnit = 0;
		uint32_t m_lastBatchKey = 0xFFFFFFFFu;
		struct BATCH_PROGRAM
		{
			BATCH_FRAGMENT* fragment = nullptr;
			SceGxmFragmentProgram* program = nullptr;
		};
		std::unordered_map<uint64_t, BATCH_PROGRAM> m_batchPrograms;
		BATCH_PROGRAM* m_lastBatch = nullptr;
		enum
		{
			MRU_SIZE = 8
		};
		uint64_t m_mruKeys[MRU_SIZE] = {};
		BATCH_PROGRAM* m_mruPrograms[MRU_SIZE] = {};
		uint32_t m_mruNext = 0;
		//The texture last given to the batch programs' unit (skipped when the same)
		SceGxmTexture m_batchTexture;
		int32_t m_batchTextureUnit = -1;
		uint64_t m_lastBatchFullKey = 0;
		//What the reserved default uniform buffers hold (nullptr: reserve again)
		const SHADER *m_vertexUniformOwner = nullptr, *m_fragmentUniformOwner = nullptr;
		float m_vertexUniformValues[8] = {}, m_fragmentUniformValues[12] = {};
		BATCH_FRAGMENT* m_lastBatchFragment = nullptr;

		//Geometry of the draw being prepared
		std::vector<DRAW_PART> m_parts;
		Buffer m_partBuffers[2] = {};

		//Diagnostics
		std::string m_firstError;
		uint32_t m_compiled = 0, m_cacheLoaded = 0, m_scenes = 0;
	};

	void CGxmDevice::Fail(const char* what, int code)
	{
		m_errors++;
		if(m_firstError.empty())
		{
			char text[160];
			std::snprintf(text, sizeof(text), "%s: %08X", what, static_cast<uint32_t>(code));
			m_firstError = text;
		}
	}

	void CGxmDevice::AnalyzeSceneLog()
	{
		const auto& log = m_sceneLog;
		for(size_t j = 0; j < log.size(); j++)
		{
			if(log[j].pseudo) continue;
			m_reorderScenes++;
			const void* target = log[j].writes;
			size_t i = SIZE_MAX;
			for(size_t k = j; k-- > 0;)
				if(log[k].writes == target)
				{
					i = k;
					break;
				}
			if((i == SIZE_MAX) || log[i].pseudo) continue;
			bool between = false, dependency = false;
			for(size_t k = i + 1; k < j; k++)
			{
				if(!log[k].pseudo) between = true;
				if(std::find(log[k].reads.begin(), log[k].reads.end(), target) != log[k].reads.end()) dependency = true;
				if(log[k].writes && (std::find(log[j].reads.begin(), log[j].reads.end(), log[k].writes) != log[j].reads.end())) dependency = true;
			}
			if(!between)
			{
				m_reorderSame++;
				continue;
			}
			m_reorderRevisits++;
			if(!dependency) m_reorderFree++;
		}
		m_sceneLog.clear();
		m_sceneReads.clear();
	}

	void CGxmDevice::WriteProfile()
	{
		uint64_t now = NowUs();
		double frames = 120.0;
		auto ms = [&](uint64_t us) { return static_cast<double>(us) / 1000.0 / frames; };
		auto per = [&](uint64_t count) { return static_cast<double>(count) / frames; };
		const auto& s = m_stats;
		std::fprintf(m_profileFile,
		             "frame %llu (%.1f ms a frame), per frame: wait %.2f ms (%.1f), read %.2f ms (%.1f, %.0f KB), upload %.2f ms (%.0f KB; update %.1f, setImage %.1f, "
		             "orphan %.1f, create %.1f), alloc %.2f ms (%.1f), render targets %.2f ms (%.2f), targets %.2f, finish %.2f ms (%.2f), client copies %.0f KB, "
		             "scenes %.1f, heap free %llu KB\n",
		             static_cast<unsigned long long>(m_frame), ms(now - m_profileStart), ms(s.waitUs), per(s.waits), ms(s.readUs), per(s.reads),
		             per(s.readBytes) / 1024, ms(s.uploadUs), per(s.uploadBytes) / 1024, per(s.updates), per(s.setImages), per(s.orphans), per(s.textures),
		             ms(s.allocUs), per(s.allocs), ms(s.renderTargetUs), per(s.renderTargets), per(s.targets), ms(s.finishUs), per(s.finishes),
		             per(s.copyBytes) / 1024, per(m_scenes - s.scenes), static_cast<unsigned long long>(HeapFreeBytes() / 1024));
		std::fprintf(m_profileFile, "  scenes with depth %.1f (started by a clear %.1f); scenes: begin %.2f ms, end %.2f ms; Draw: geometry %.2f ms, uniforms %.2f ms (%.0f KB), issue %.2f ms\n", per(s.depthScenes),
		             per(s.depthClearsAsBackground), ms(s.beginUs), ms(s.endUs),
		             ms(s.drawPrepareUs), ms(s.drawUniformUs), per(s.uniformBytes) / 1024, ms(s.drawIssueUs));
		{
			//Scenes completed since the last line: busy = time from max(submit, previous done) to done
			uint64_t busy = 0, latency = 0, counted = 0;
			std::map<uint32_t, std::pair<uint64_t, uint64_t>> byKind; //busy us, scenes
			uint32_t done = *m_notify;
			for(uint32_t scene = m_timelineNext; static_cast<int32_t>(done - scene) >= 0; scene++)
			{
				uint32_t slot = scene % TIMELINE;
				uint64_t submit = m_submitUs[slot], finished = m_doneUs[slot];
				if(!submit || !finished || (finished < submit)) continue;
				uint64_t start = std::max(submit, m_timelineLastDone);
				uint64_t spent = (finished > start) ? finished - start : 0;
				busy += spent;
				latency += finished - submit;
				counted++;
				auto& kind = byKind[m_sceneKind[slot]];
				kind.first += spent;
				kind.second++;
				m_timelineLastDone = std::max(m_timelineLastDone, finished);
				m_timelineNext = scene + 1;
			}
			std::fprintf(m_profileFile, "  GPU (polled every %u us): busy %.2f ms a frame, %.0f scenes timed, submit to done %.2f ms average; busy by scene (w x h, depth: ms a frame, scenes a frame, ms a scene):",
			             m_gpuPollUs, ms(busy), per(counted), counted ? static_cast<double>(latency) / counted / 1000.0 : 0.0);
			std::vector<std::pair<uint32_t, std::pair<uint64_t, uint64_t>>> kinds(byKind.begin(), byKind.end());
			std::sort(kinds.begin(), kinds.end(), [](const auto& a, const auto& b) { return a.second.first > b.second.first; });
			for(size_t n = 0; n < std::min<size_t>(kinds.size(), 10); n++)
			{
				uint32_t k = kinds[n].first;
				std::fprintf(m_profileFile, " %ux%u%s: %.2f, %.2f, %.2f;", k >> 17, (k >> 1) & 0xFFFF, (k & 1) ? " d" : "", ms(kinds[n].second.first), per(kinds[n].second.second),
				             static_cast<double>(kinds[n].second.first) / std::max<uint64_t>(kinds[n].second.second, 1) / 1000.0);
			}
			std::fprintf(m_profileFile, "\n");
		}
		std::fprintf(m_profileFile, "  DrawBatch a frame %.1f; with discard: alpha test %.1f, unaligned scissor %.1f\n", per(s.batches), per(s.batchDiscardAlpha), per(s.batchDiscardScissor));
		static const char* endNames[] = {"other", "bind", "readback", "copy source", "copy scene", "present", "texture", "target destroyed", "finish", "copy ring", "depth clear", "memory"};
		std::fprintf(m_profileFile, "  scene ends a frame:");
		for(uint32_t n = 0; n < END_COUNT; n++)
			if(m_sceneEnds[n]) std::fprintf(m_profileFile, " %s %.2f", endNames[n], per(m_sceneEnds[n]));
		std::fprintf(m_profileFile, "\n  bind switches a frame (from -> to: count, draws a scene, scenes of <= 2 draws):");
		std::vector<std::pair<uint64_t, BIND_SWITCH>> switches(m_bindSwitches.begin(), m_bindSwitches.end());
		std::sort(switches.begin(), switches.end(), [](const auto& a, const auto& b) { return a.second.count > b.second.count; });
		for(size_t n = 0; n < std::min<size_t>(switches.size(), 10); n++)
		{
			uint64_t key = switches[n].first;
			const auto& entry = switches[n].second;
			std::fprintf(m_profileFile, " %ux%u->%ux%u: %.2f, %.1f, %.2f;", static_cast<unsigned>(key >> 48), static_cast<unsigned>((key >> 32) & 0xFFFF),
			             static_cast<unsigned>((key >> 16) & 0xFFFF), static_cast<unsigned>(key & 0xFFFF), per(entry.count),
			             static_cast<double>(entry.draws) / std::max<uint64_t>(entry.count, 1), per(entry.few));
		}
		std::fprintf(m_profileFile, "\n");
		std::fprintf(m_profileFile, "  scene reordering ceiling a frame: scenes %.2f, back to a target drawn earlier in the frame %.2f (no dependency in between %.2f), same target again %.2f\n",
		             per(m_reorderScenes), per(m_reorderRevisits), per(m_reorderFree), per(m_reorderSame));
		m_reorderScenes = m_reorderRevisits = m_reorderFree = m_reorderSame = 0;
		std::memset(m_sceneEnds, 0, sizeof(m_sceneEnds));
		m_bindSwitches.clear();
		static const char* callNames[] = {"CreateTexture", "SetTextureImage", "UpdateTexture", "DestroyTexture", "TextureData", "CreateTarget", "DestroyTarget", "BindTarget", "ClearColor", "ClearDepth", "CopyTargetToTexture", "ReadPixels", "SyncTarget", "CreateBuffer", "MapBuffer", "DestroyBuffer", "AllocTransient", "DrawBatch", "Draw", "SetUniform", "Present"};
		std::fprintf(m_profileFile, "  calls, ms a frame (count):");
		for(uint32_t n = 0; n < CALL_COUNT; n++)
			if(m_calls[n]) std::fprintf(m_profileFile, " %s %.2f (%.1f)", callNames[n], ms(m_callUs[n]), per(m_calls[n]));
		std::fprintf(m_profileFile, "\n");
		std::memset(m_callUs, 0, sizeof(m_callUs));
		std::memset(m_calls, 0, sizeof(m_calls));
		std::fflush(m_profileFile);
		m_stats = STATS();
		m_stats.scenes = m_scenes;
		m_profileStart = now;
	}

	std::string CGxmDevice::Diagnostics() const
	{
		char text[320];
		std::snprintf(text, sizeof(text), "errors %u%s%s, shaders compiled %u, from cache %u, scenes %u, frames %llu, heap free %llu KB\n", m_errors,
		              m_firstError.empty() ? "" : " (first: ", m_firstError.empty() ? "" : (m_firstError + ")").c_str(), m_compiled, m_cacheLoaded, m_scenes,
		              static_cast<unsigned long long>(m_frame), static_cast<unsigned long long>(HeapFreeBytes() / 1024));
		std::string result = text;
		const char* names[] = {"LPDDR", "LPDDR cached", "CDRAM"};
		for(uint32_t n = 0; n < 3; n++)
		{
			char heap[200];
			m_heaps[n].Describe(heap, sizeof(heap));
			result += std::string("  heap ") + names[n] + ": " + heap + "\n";
		}
		char more[160];
		std::snprintf(more, sizeof(more), "  allocation failures %u, deferred frees pending %u\n", m_allocFailures, static_cast<unsigned>(m_deferred.size()));
		return result + more;
	}

	//---------------------------------------------------------------------------------------------
	// Init, shutdown, fences, memory

	bool CGxmDevice::Init(uint32_t screenWidth, uint32_t screenHeight, std::string& error)
	{
		if(!m_core.Init(error, DisplayCallback, sizeof(DISPLAY_DATA)))
		{
			m_core.Term();
			return false;
		}
		m_initialized = true;
		m_context = m_core.Context();
		m_patcher = m_core.Patcher();
		m_notify = sceGxmGetNotificationRegion();
		m_notify[0] = 0;
		m_nextScene = 1;
		m_lastSubmitted = 0;
		sceIoMkdir(g_cacheDir.c_str(), 0777);
		{
			std::string data = g_cacheDir.substr(0, g_cacheDir.find_last_of('/'));
			SceIoStat stat;
			if(sceIoGetstat((data + "/gxm_profile_on.txt").c_str(), &stat) >= 0) m_profileFile = std::fopen((data + "/gxm_profile.txt").c_str(), "w");
			if(m_profileFile)
			{
				m_timerRun = true;
				m_timerThread = sceKernelCreateThread("gxm_gpu_timer", GpuTimerThread, 64, 4096, 0, 0, nullptr);
				CGxmDevice* self = this;
				if(m_timerThread >= 0) sceKernelStartThread(m_timerThread, sizeof(self), &self);
			}
			m_profileStart = NowUs();
		}

		m_frameRingKind = m_drawRingKind = Gxm::MemKind::Lpddr; //CDRAM: no measurable gain, CDRAM kept for targets
		m_frameRing.memory = Gxm::Alloc(m_frameRingKind, FRAME_RING_SIZE);
		if(!m_frameRing.memory) m_frameRingKind = Gxm::MemKind::Lpddr, m_frameRing.memory = Gxm::Alloc(Gxm::MemKind::Lpddr, FRAME_RING_SIZE);
		m_drawRing.memory = Gxm::Alloc(m_drawRingKind, DRAW_RING_SIZE);
		if(!m_drawRing.memory) m_drawRingKind = Gxm::MemKind::Lpddr, m_drawRing.memory = Gxm::Alloc(Gxm::MemKind::Lpddr, DRAW_RING_SIZE);
		m_heaps[0].Init(Gxm::MemKind::Lpddr, 0);
		m_heaps[1].Init(Gxm::MemKind::LpddrCached, 1);
		m_heaps[2].Init(Gxm::MemKind::Cdram, 2);
		m_sequence = m_heaps[0].Alloc(SEQUENCE_COUNT * 2, 16);
		if(!m_frameRing.memory || !m_drawRing.memory || !m_sequence)
		{
			error = "ring memory";
			return false;
		}
		auto* sequence = reinterpret_cast<uint16_t*>(m_sequence.cpu);
		for(uint32_t n = 0; n < SEQUENCE_COUNT; n++) sequence[n] = static_cast<uint16_t>(n);

		//Screen: three buffers in CDRAM
		m_screenWidth = screenWidth;
		m_screenHeight = screenHeight;
		m_screenStride = AlignUp(screenWidth, 64);
		for(auto& buffer : m_screen)
		{
			buffer.memory = Gxm::Alloc(Gxm::MemKind::Cdram, m_screenStride * screenHeight * 4);
			if(!buffer.memory)
			{
				error = "screen memory";
				return false;
			}
			std::memset(buffer.memory.base, 0, buffer.memory.size);
			sceGxmColorSurfaceInit(&buffer.surface, SCE_GXM_COLOR_FORMAT_A8B8G8R8, SCE_GXM_COLOR_SURFACE_LINEAR, SCE_GXM_COLOR_SURFACE_SCALE_NONE,
			                       SCE_GXM_OUTPUT_REGISTER_SIZE_32BIT, screenWidth, screenHeight, m_screenStride, buffer.memory.base);
			int result = sceGxmSyncObjectCreate(&buffer.sync);
			if(result < 0)
			{
				error = "sceGxmSyncObjectCreate";
				return false;
			}
		}
		{
			uint32_t spf = m_scenesPerFrame;
			m_scenesPerFrame = 1; //the screen: one scene a frame (the UI)
			m_screenTarget = RenderTargetFor(screenWidth, screenHeight);
			m_scenesPerFrame = spf;
		}
		if(!m_screenTarget)
		{
			error = "screen render target: " + m_firstError;
			return false;
		}
		m_front = 0;
		m_back = 1;
		DISPLAY_DATA first = {m_screen[m_front].memory.base, screenWidth, screenHeight, m_screenStride, 0};
		DisplayCallback(&first);

		//Fixed shaders
		m_batchVertexShader = GetShader(g_batchVertexCg, false, error);
		m_clearVertexShader = m_batchVertexShader ? GetShader(g_clearVertexCg, false, error) : nullptr;
		m_clearFragmentShader = m_clearVertexShader ? GetShader(g_clearFragmentCg, true, error) : nullptr;
		m_copyVertexShader = m_clearFragmentShader ? GetShader(g_copyVertexCg, false, error) : nullptr;
		m_copyFragmentShader = m_copyVertexShader ? GetShader(g_copyFragmentCg, true, error) : nullptr;
		if(!m_copyFragmentShader)
		{
			error = "shaders: " + error;
			return false;
		}
		{
			auto program = m_batchVertexShader->Program();
			const char* names[] = {"aPosition", "aColor", "aTex", "aFog"};
			const uint16_t offsets[] = {offsetof(BATCH_VERTEX, x), offsetof(BATCH_VERTEX, r), offsetof(BATCH_VERTEX, s), offsetof(BATCH_VERTEX, fogS)};
			const SceGxmAttributeFormat formats[] = {SCE_GXM_ATTRIBUTE_FORMAT_F32, SCE_GXM_ATTRIBUTE_FORMAT_U8N, SCE_GXM_ATTRIBUTE_FORMAT_F32, SCE_GXM_ATTRIBUTE_FORMAT_F32};
			const uint8_t components[] = {4, 4, 2, 1};
			SceGxmVertexAttribute attributes[4];
			uint32_t count = 0;
			for(uint32_t n = 0; n < 4; n++)
			{
				auto param = sceGxmProgramFindParameterByName(program, names[n]);
				if(!param) continue;
				attributes[count].streamIndex = 0;
				attributes[count].offset = offsets[n];
				attributes[count].format = formats[n];
				attributes[count].componentCount = components[n];
				attributes[count].regIndex = static_cast<uint16_t>(sceGxmProgramParameterGetResourceIndex(param));
				count++;
			}
			m_batchVertexProgram = PatchVertexProgram(m_batchVertexShader, attributes, count, sizeof(BATCH_VERTEX));
			m_batchScale = sceGxmProgramFindParameterByName(program, "uScale");
			m_batchDepth = sceGxmProgramFindParameterByName(program, "uDepth");
		}
		{
			auto program = m_clearVertexShader->Program();
			SceGxmVertexAttribute attribute;
			attribute.streamIndex = 0;
			attribute.offset = 0;
			attribute.format = SCE_GXM_ATTRIBUTE_FORMAT_F32;
			attribute.componentCount = 2;
			attribute.regIndex = static_cast<uint16_t>(sceGxmProgramParameterGetResourceIndex(sceGxmProgramFindParameterByName(program, "aPosition")));
			m_clearVertexProgram = PatchVertexProgram(m_clearVertexShader, &attribute, 1, 8);
			m_clearDepthParam = sceGxmProgramFindParameterByName(program, "uDepth");
			m_clearColorParam = sceGxmProgramFindParameterByName(m_clearFragmentShader->Program(), "uColor");
		}
		{
			auto program = m_copyVertexShader->Program();
			SceGxmVertexAttribute attributes[2];
			const char* names[] = {"aPosition", "aTex"};
			for(uint32_t n = 0; n < 2; n++)
			{
				attributes[n].streamIndex = 0;
				attributes[n].offset = static_cast<uint16_t>(n * 8);
				attributes[n].format = SCE_GXM_ATTRIBUTE_FORMAT_F32;
				attributes[n].componentCount = 2;
				attributes[n].regIndex = static_cast<uint16_t>(sceGxmProgramParameterGetResourceIndex(sceGxmProgramFindParameterByName(program, names[n])));
			}
			m_copyVertexProgram = PatchVertexProgram(m_copyVertexShader, attributes, 2, 16);
			auto sampler = sceGxmProgramFindParameterByName(m_copyFragmentShader->Program(), "uTex");
			m_copyTextureUnit = sampler ? static_cast<int32_t>(sceGxmProgramParameterGetResourceIndex(sampler)) : 0;
		}
		if(!m_batchVertexProgram || !m_clearVertexProgram || !m_copyVertexProgram)
		{
			error = "vertex programs: " + m_firstError;
			return false;
		}
		m_viewX = m_viewY = 0;
		m_viewWidth = screenWidth;
		m_viewHeight = screenHeight;
		if(m_profileFile)
		{
			std::fprintf(m_profileFile, "init ok %s", Diagnostics().c_str());
			std::fflush(m_profileFile);
		}
		return true;
	}

	void CGxmDevice::Shutdown()
	{
		if(!m_initialized) return;
		if(m_sceneOpen) EndScene();
		sceGxmFinish(m_context);
		sceGxmDisplayQueueFinish();
		for(auto& [key, program] : m_fragmentPrograms) sceGxmShaderPatcherReleaseFragmentProgram(m_patcher, program);
		m_fragmentPrograms.clear();
		for(auto program : m_vertexPrograms) sceGxmShaderPatcherReleaseVertexProgram(m_patcher, program);
		m_vertexPrograms.clear();
		for(auto& [key, shader] : m_shaders)
		{
			sceGxmShaderPatcherUnregisterProgram(m_patcher, shader->id);
			delete shader;
		}
		m_shaders.clear();
		m_batchFragments.clear();
		m_batchPrograms.clear();
		m_lastBatch = nullptr;
		std::memset(m_mruPrograms, 0, sizeof(m_mruPrograms));
		m_lastBatchFragment = nullptr;
		m_lastBatchKey = 0xFFFFFFFFu;
		for(auto& [key, target] : m_renderTargets) sceGxmDestroyRenderTarget(target);
		m_renderTargets.clear();
		for(auto& buffer : m_screen)
		{
			if(buffer.sync) sceGxmSyncObjectDestroy(buffer.sync);
			buffer.sync = nullptr;
			Gxm::Free(buffer.memory, Gxm::MemKind::Cdram);
		}
		Gxm::Free(m_frameRing.memory, m_frameRingKind);
		Gxm::Free(m_drawRing.memory, m_drawRingKind);
		m_heaps[0].Term();
		m_heaps[1].Term();
		m_heaps[2].Term();
		m_textures.assign(1, TEXTURE());
		m_targets.assign(1, TARGET());
		m_buffers.assign(1, BUFFER());
		m_programs.assign(1, PROGRAM());
		m_deferred.clear();
		m_core.Term();
		m_initialized = false;
		if(m_timerThread >= 0)
		{
			m_timerRun = false;
			sceKernelWaitThreadEnd(m_timerThread, nullptr, nullptr);
			sceKernelDeleteThread(m_timerThread);
			m_timerThread = -1;
		}
		if(m_profileFile) std::fclose(m_profileFile);
		m_profileFile = nullptr;
	}

	void CGxmDevice::WaitFence(uint32_t fence)
	{
		if(fence == 0) return;
		if(m_sceneOpen && (fence == m_nextScene)) EndScene();
		if(static_cast<int32_t>(fence - m_lastSubmitted) > 0) return; //never submitted
		if(IsComplete(fence)) return;
		uint64_t start = NowUs();
		//Spin first (a thread sleep wakes late), then sleep in short steps
		while(!IsComplete(fence) && (NowUs() - start < m_spinUs))
		{
		}
		while(!IsComplete(fence)) sceKernelDelayThread(20);
		m_stats.waitUs += NowUs() - start;
		m_stats.waits++;
	}

	void CGxmDevice::ProcessDeferred()
	{
		size_t kept = 0;
		for(size_t n = 0; n < m_deferred.size(); n++)
		{
			if(IsComplete(m_deferred[n].first))
				HeapFree(m_deferred[n].second);
			else
				m_deferred[kept++] = m_deferred[n];
		}
		m_deferred.resize(kept);
	}

	void CGxmDevice::FreeLater(const ALLOCATION& allocation, uint32_t fence)
	{
		if(!allocation) return;
		if(IsComplete(fence))
			HeapFree(allocation);
		else
			m_deferred.emplace_back(fence, allocation);
	}

	ALLOCATION CGxmDevice::HeapAlloc(uint32_t size, uint32_t alignment, uint8_t heap)
	{
		END_REASON_SCOPE endReason(m_endReason, END_MEMORY);
		uint64_t start = NowUs();
		ALLOCATION allocation = m_heaps[heap].Alloc(size, alignment);
		if(!allocation && !m_deferred.empty())
		{
			//Storage freed late (renamed or destroyed textures still read by the GPU): what is done goes back
			ProcessDeferred();
			allocation = m_heaps[heap].Alloc(size, alignment);
		}
		//The other GPU memory (cached LPDDR stays where it was asked for)
		if(!allocation && (heap != 1)) allocation = m_heaps[(heap == 2) ? 0 : 2].Alloc(size, alignment);
		if(!allocation && !m_deferred.empty())
		{
			//Wait for the deferred frees in fence order, only until the allocation fits
			m_stats.allocWaits++;
			std::sort(m_deferred.begin(), m_deferred.end(), [this](const auto& a, const auto& b) { return static_cast<int32_t>(a.first - b.first) < 0; });
			while(!allocation && !m_deferred.empty())
			{
				WaitFence(m_deferred.front().first);
				ProcessDeferred();
				allocation = m_heaps[heap].Alloc(size, alignment);
				if(!allocation && (heap != 1)) allocation = m_heaps[(heap == 2) ? 0 : 2].Alloc(size, alignment);
			}
		}
		m_stats.allocUs += NowUs() - start;
		m_stats.allocs++;
		if(!allocation)
		{
			m_allocFailures++;
			Fail("GPU memory", static_cast<int>(size));
		}
		return allocation;
	}

	uint8_t* CGxmDevice::DrawRingAlloc(uint32_t size, uint32_t alignment)
	{
		for(;;)
		{
			m_drawRing.Reclaim([this](uint32_t fence) { return IsComplete(fence); });
			if(uint8_t* data = m_drawRing.Fit(size, alignment)) return data;
			if(m_drawRing.pending.empty()) return nullptr; //all of it in the open scene
			WaitFence(m_drawRing.pending.front().second);
		}
	}

	SceGxmRenderTarget* CGxmDevice::RenderTargetFor(uint32_t width, uint32_t height)
	{
		uint32_t key = (width << 16) | height;
		auto it = m_renderTargets.find(key);
		if(it != m_renderTargets.end()) return it->second;
		SceGxmRenderTargetParams params;
		std::memset(&params, 0, sizeof(params));
		params.width = static_cast<uint16_t>(width);
		params.height = static_cast<uint16_t>(height);
		params.scenesPerFrame = m_scenesPerFrame;
		params.multisampleMode = SCE_GXM_MULTISAMPLE_NONE;
		params.driverMemBlock = -1;
		SceGxmRenderTarget* target = nullptr;
		uint64_t start = NowUs();
		int result = sceGxmCreateRenderTarget(&params, &target);
		//Fewer scenes in flight when GXM refuses (driver memory)
		while((result < 0) && (params.scenesPerFrame > 1))
		{
			if(m_firstRenderTargetError == 0) m_firstRenderTargetError = static_cast<uint32_t>(result), m_refusedScenesPerFrame = params.scenesPerFrame;
			params.scenesPerFrame /= 2;
			result = sceGxmCreateRenderTarget(&params, &target);
		}
		m_stats.renderTargetUs += NowUs() - start;
		m_stats.renderTargets++;
		if(result < 0)
		{
			Fail("sceGxmCreateRenderTarget", result);
			return nullptr;
		}
		m_renderTargets[key] = target;
		return target;
	}

	uint64_t CGxmDevice::FreeGpuMemory() const
	{
		SceKernelFreeMemorySizeInfo info;
		std::memset(&info, 0, sizeof(info));
		info.size = sizeof(info);
		sceKernelGetFreeMemorySize(&info);
		return HeapFreeBytes() + info.size_user;
	}

	//---------------------------------------------------------------------------------------------
	// Shaders

	CGxmDevice::SHADER* CGxmDevice::GetShader(const char* source, bool fragment, std::string& error)
	{
		uint64_t key = Hash64(source, fragment ? 0x46524147u : 0x56455254u);
		auto it = m_shaders.find(key);
		if(it != m_shaders.end()) return it->second;
		auto shader = new SHADER();
		char path[256];
		std::snprintf(path, sizeof(path), "%s/%016llx.gxp", g_cacheDir.c_str(), static_cast<unsigned long long>(key));
		if(FILE* file = std::fopen(path, "rb"))
		{
			std::fseek(file, 0, SEEK_END);
			long size = std::ftell(file);
			std::fseek(file, 0, SEEK_SET);
			if(size > 0)
			{
				shader->gxp.resize(size);
				if(std::fread(shader->gxp.data(), 1, size, file) != static_cast<size_t>(size)) shader->gxp.clear();
			}
			std::fclose(file);
			if(!shader->gxp.empty() && (sceGxmProgramCheck(shader->Program()) < 0)) shader->gxp.clear();
			if(!shader->gxp.empty()) m_cacheLoaded++;
		}
		if(shader->gxp.empty())
		{
			if(!Gxm::CompileCg(source, fragment, shader->gxp, error))
			{
				delete shader;
				m_errors++;
				if(m_firstError.empty()) m_firstError = "shader compile: " + error.substr(0, 300);
				return nullptr;
			}
			m_compiled++;
			if(FILE* file = std::fopen(path, "wb"))
			{
				std::fwrite(shader->gxp.data(), 1, shader->gxp.size(), file);
				std::fclose(file);
			}
		}
		int result = sceGxmShaderPatcherRegisterProgram(m_patcher, shader->Program(), &shader->id);
		if(result < 0)
		{
			Fail("sceGxmShaderPatcherRegisterProgram", result);
			error = "register program";
			delete shader;
			return nullptr;
		}
		m_shaders[key] = shader;
		return shader;
	}

	SceGxmVertexProgram* CGxmDevice::PatchVertexProgram(SHADER* shader, const SceGxmVertexAttribute* attributes, uint32_t count, uint16_t stride)
	{
		SceGxmVertexStream stream;
		stream.stride = stride;
		stream.indexSource = SCE_GXM_INDEX_SOURCE_INDEX_16BIT;
		SceGxmVertexProgram* program = nullptr;
		int result = sceGxmShaderPatcherCreateVertexProgram(m_patcher, shader->id, attributes, count, &stream, 1, &program);
		if(result < 0)
		{
			Fail("sceGxmShaderPatcherCreateVertexProgram", result);
			return nullptr;
		}
		m_vertexPrograms.push_back(program);
		return program;
	}

	SceGxmFragmentProgram* CGxmDevice::GetFragmentProgram(SHADER* shader, uint32_t blendKey, const SceGxmProgram* vertexProgram)
	{
		auto key = std::make_tuple(shader, blendKey, vertexProgram);
		auto it = m_fragmentPrograms.find(key);
		if(it != m_fragmentPrograms.end()) return it->second;
		SceGxmBlendInfo info;
		std::memcpy(&info, &blendKey, sizeof(info));
		SceGxmFragmentProgram* program = nullptr;
		int result = sceGxmShaderPatcherCreateFragmentProgram(m_patcher, shader->id, SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4, SCE_GXM_MULTISAMPLE_NONE,
		                                                      (blendKey == NO_BLEND) ? nullptr : &info, vertexProgram, &program);
		if(result < 0)
		{
			Fail("sceGxmShaderPatcherCreateFragmentProgram", result);
			program = nullptr;
		}
		m_fragmentPrograms[key] = program;
		return program;
	}

	CGxmDevice::BATCH_FRAGMENT* CGxmDevice::GetBatchFragment(uint32_t key)
	{
		if(key == m_lastBatchKey) return m_lastBatchFragment;
		auto it = m_batchFragments.find(key);
		if(it == m_batchFragments.end())
		{
			BATCH_FRAGMENT fragment;
			std::string error;
			std::string source = BatchFragmentCg(key);
			fragment.shader = GetShader(source.c_str(), true, error);
			if(fragment.shader)
			{
				auto program = fragment.shader->Program();
				fragment.params = sceGxmProgramFindParameterByName(program, "uParams");
				fragment.fog = sceGxmProgramFindParameterByName(program, "uFog");
				fragment.scissor = sceGxmProgramFindParameterByName(program, "uScissor");
				auto sampler = sceGxmProgramFindParameterByName(program, "uTex");
				fragment.textureUnit = sampler ? static_cast<int32_t>(sceGxmProgramParameterGetResourceIndex(sampler)) : -1;
				fragment.hasUniforms = sceGxmProgramGetDefaultUniformBufferSize(program) != 0;
			}
			it = m_batchFragments.emplace(key, fragment).first;
		}
		m_lastBatchKey = key;
		m_lastBatchFragment = it->second.shader ? &it->second : nullptr;
		return m_lastBatchFragment;
	}

	const SceGxmTexture* CGxmDevice::TextureDesc(TEXTURE& texture, const SAMPLER& sampler)
	{
		if(m_profileFile && m_sceneOpen && !m_sceneLogSkipRead) m_sceneReads.push_back(&texture);
		if(!texture.descValid || (texture.descSampler.filter != sampler.filter) || (texture.descSampler.wrapS != sampler.wrapS) ||
		   (texture.descSampler.wrapT != sampler.wrapT))
		{
			auto format = (texture.format == TextureFormat::R8) ? SCE_GXM_TEXTURE_FORMAT_U8_RRRR : SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR;
			int result = sceGxmTextureInitLinear(&texture.desc, texture.memory.cpu, format, texture.width, texture.height, 0);
			if(result < 0) Fail("sceGxmTextureInitLinear", result);
			auto filter = (sampler.filter == Filter::Linear) ? SCE_GXM_TEXTURE_FILTER_LINEAR : SCE_GXM_TEXTURE_FILTER_POINT;
			sceGxmTextureSetMinFilter(&texture.desc, filter);
			sceGxmTextureSetMagFilter(&texture.desc, filter);
			sceGxmTextureSetUAddrMode(&texture.desc, (sampler.wrapS == Wrap::Repeat) ? SCE_GXM_TEXTURE_ADDR_REPEAT : SCE_GXM_TEXTURE_ADDR_CLAMP);
			sceGxmTextureSetVAddrMode(&texture.desc, (sampler.wrapT == Wrap::Repeat) ? SCE_GXM_TEXTURE_ADDR_REPEAT : SCE_GXM_TEXTURE_ADDR_CLAMP);
			texture.descSampler = sampler;
			texture.descValid = true;
		}
		return &texture.desc;
	}

	//---------------------------------------------------------------------------------------------
	// Scenes and state

	bool CGxmDevice::BeginScene(const SceGxmColorSurface* color, SceGxmDepthStencilSurface* depth, SceGxmRenderTarget* renderTarget, SceGxmSyncObject* sync)
	{
		uint64_t start = m_profileFile ? NowUs() : 0;
		int result = sceGxmBeginScene(m_context, 0, renderTarget, nullptr, nullptr, sync, color, depth);
		if(m_profileFile) m_stats.beginUs += NowUs() - start;
		if(result < 0)
		{
			Fail("sceGxmBeginScene", result);
			return false;
		}
		m_sceneOpen = true;
		m_scenes++;
		InvalidateState();
		m_vertexUniformOwner = m_fragmentUniformOwner = nullptr;
		m_batchTextureUnit = -1;
		return true;
	}

	bool CGxmDevice::EnsureScene()
	{
		if(m_sceneOpen) return true;
		if(m_bound == 0)
		{
			if(!BeginScene(&m_screen[m_back].surface, nullptr, m_screenTarget, m_screen[m_back].sync)) return false;
			m_sceneWidth = m_screenWidth;
			m_sceneHeight = m_screenHeight;
			m_sceneDepth = false;
			m_sceneColor = 0;
			m_screenLastScene = m_nextScene;
			m_boundFirstScene = false;
			return true;
		}
		TARGET* target = GetTarget(m_bound);
		TEXTURE* color = target ? GetTexture(target->color) : nullptr;
		if(!color) return false;
		auto renderTarget = RenderTargetFor(color->width, color->height);
		if(!renderTarget) return false;
		//The color grew (SetTextureImage): a depth buffer that covers it (its contents start again)
		if(target->depth && ((target->depthWidth < color->width) || (target->depthHeight < color->height)) && !AllocDepth(*target, color->width, color->height)) return false;
		sceGxmColorSurfaceInit(&m_colorSurface, SCE_GXM_COLOR_FORMAT_A8B8G8R8, SCE_GXM_COLOR_SURFACE_LINEAR, SCE_GXM_COLOR_SURFACE_SCALE_NONE,
		                       SCE_GXM_OUTPUT_REGISTER_SIZE_32BIT, color->width, color->height, color->stride / 4, color->memory.cpu);
		//Depth (Gpu.h BindTarget): bound without loadDepth, the scene has no depth surface at all (no load, no
		//store: the renderer does not use it until it binds the target with loadDepth again). Bound with it, depth
		//is loaded and stored, except that a ClearDepth before the scene's first draw starts it at that value
		//instead of loading (the background depth)
		SceGxmDepthStencilSurface* depth = nullptr;
		if(target->depth && m_boundLoadDepth)
		{
			bool load = !m_pendingDepthClear;
			sceGxmDepthStencilSurfaceSetBackgroundDepth(&target->depthSurface, m_pendingDepthClear ? m_pendingDepthValue : 1.0f);
			sceGxmDepthStencilSurfaceSetForceLoadMode(&target->depthSurface, load ? SCE_GXM_DEPTH_STENCIL_FORCE_LOAD_ENABLED : SCE_GXM_DEPTH_STENCIL_FORCE_LOAD_DISABLED);
			depth = &target->depthSurface;
			if(!load) m_stats.depthClearsAsBackground++;
		}
		m_pendingDepthClear = false;
		if(!BeginScene(&m_colorSurface, depth, renderTarget, nullptr)) return false;
		if(depth) m_stats.depthScenes++;
		m_sceneWidth = color->width;
		m_sceneHeight = color->height;
		m_sceneDepth = depth != nullptr;
		m_sceneColor = target->color;
		color->lastWrite = m_nextScene;
		target->lastScene = m_nextScene;
		m_boundFirstScene = false;
		return true;
	}

	void CGxmDevice::EndScene()
	{
		if(!m_sceneOpen) return;
		m_sceneEnds[m_endReason]++;
		if(m_profileFile)
		{
			SCENE_LOG entry;
			entry.writes = SceneLogKey(m_sceneColor);
			entry.reads.swap(m_sceneReads);
			m_sceneLog.push_back(std::move(entry));
		}
		if(m_profileFile && (m_endReason == END_BIND))
		{
			uint64_t key = (static_cast<uint64_t>(m_sceneWidth) << 48) | (static_cast<uint64_t>(m_sceneHeight) << 32) | (m_bindToWidth << 16) | m_bindToHeight;
			auto& entry = m_bindSwitches[key];
			entry.count++;
			entry.draws += m_sceneDraws;
			if(m_sceneDraws <= 2) entry.few++;
		}
		m_sceneDraws = 0;
		SceGxmNotification notification;
		notification.address = m_notify;
		notification.value = m_nextScene;
		if(m_profileFile)
		{
			uint32_t slot = m_nextScene % TIMELINE;
			m_submitUs[slot] = NowUs();
			m_doneUs[slot] = 0;
			m_sceneKind[slot] = (m_sceneWidth << 17) | (m_sceneHeight << 1) | (m_sceneDepth ? 1 : 0);
		}
		uint64_t start = m_profileFile ? NowUs() : 0;
		int result = sceGxmEndScene(m_context, nullptr, &notification);
		if(m_profileFile) m_stats.endUs += NowUs() - start;
		if(result < 0) Fail("sceGxmEndScene", result);
		m_drawRing.Close(m_nextScene);
		m_lastSubmitted = m_nextScene;
		m_nextScene++;
		m_sceneOpen = false;
		m_sceneColor = 0;
	}

	void CGxmDevice::SetPrograms(const SceGxmVertexProgram* vertex, const SceGxmFragmentProgram* fragment)
	{
		if(!m_stateValid || (vertex != m_setVertex))
		{
			sceGxmSetVertexProgram(m_context, vertex);
			m_vertexUniformOwner = nullptr; //a reservation belongs to the program it was made for
			m_setVertex = vertex;
		}
		if(!m_stateValid || (fragment != m_setFragment))
		{
			sceGxmSetFragmentProgram(m_context, fragment);
			m_fragmentUniformOwner = nullptr;
			m_setFragment = fragment;
		}
	}

	void CGxmDevice::SetDepth(bool test, Compare func, bool write)
	{
		SceGxmDepthFunc gxmFunc = SCE_GXM_DEPTH_FUNC_ALWAYS;
		SceGxmDepthWriteMode gxmWrite = SCE_GXM_DEPTH_WRITE_DISABLED;
		if(test && m_sceneDepth)
		{
			gxmFunc = ToGxm(func);
			gxmWrite = write ? SCE_GXM_DEPTH_WRITE_ENABLED : SCE_GXM_DEPTH_WRITE_DISABLED;
		}
		if(!m_stateValid || (gxmFunc != m_setDepthFunc))
		{
			sceGxmSetFrontDepthFunc(m_context, gxmFunc);
			m_setDepthFunc = gxmFunc;
		}
		if(!m_stateValid || (gxmWrite != m_setDepthWrite))
		{
			sceGxmSetFrontDepthWriteEnable(m_context, gxmWrite);
			m_setDepthWrite = gxmWrite;
		}
	}

	void CGxmDevice::SetCull(SceGxmCullMode cull)
	{
		if(!m_stateValid || (cull != m_setCull))
		{
			sceGxmSetCullMode(m_context, cull);
			m_setCull = cull;
		}
	}

	void CGxmDevice::SetPolygon(Primitive primitive)
	{
		SceGxmPolygonMode mode = SCE_GXM_POLYGON_MODE_TRIANGLE_FILL;
		if(primitive == Primitive::Points)
			mode = SCE_GXM_POLYGON_MODE_POINT_01UV;
		else if((primitive == Primitive::Lines) || (primitive == Primitive::LineStrip))
			mode = SCE_GXM_POLYGON_MODE_LINE;
		if(!m_stateValid || (mode != m_setPolygon))
		{
			sceGxmSetFrontPolygonMode(m_context, mode);
			sceGxmSetBackPolygonMode(m_context, mode);
			m_setPolygon = mode;
		}
	}

	void CGxmDevice::SetViewportState(float x, float y, float width, float height)
	{
		bool screen = (m_bound == 0);
		if(m_stateValid && (x == m_setViewport[0]) && (y == m_setViewport[1]) && (width == m_setViewport[2]) && (height == m_setViewport[3]) &&
		   (screen == m_setViewportScreen))
			return;
		//NDC -1..1 to the viewport, y = -1 at memory row y (as GL with the renderer's targets), depth as GL's
		//default depth range (window depth = z * 0.5 + 0.5). The screen as GL's default framebuffer: y = +1 at
		//the top (memory row 0), the viewport's y from the bottom (the UI's quads, the game's picture among
		//them, were upside down without this)
		if(screen)
			sceGxmSetViewport(m_context, x + width * 0.5f, width * 0.5f, static_cast<float>(m_screenHeight) - (y + height * 0.5f), -height * 0.5f, 0.5f, 0.5f);
		else
			sceGxmSetViewport(m_context, x + width * 0.5f, width * 0.5f, y + height * 0.5f, height * 0.5f, 0.5f, 0.5f);
		m_setViewportScreen = screen;
		m_setViewport[0] = x;
		m_setViewport[1] = y;
		m_setViewport[2] = width;
		m_setViewport[3] = height;
	}

	void CGxmDevice::SetRegion(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1)
	{
		if(m_stateValid && (x0 == m_setRegion[0]) && (y0 == m_setRegion[1]) && (x1 == m_setRegion[2]) && (y1 == m_setRegion[3])) return;
		sceGxmSetRegionClip(m_context, SCE_GXM_REGION_CLIP_OUTSIDE, x0, y0, x1, y1);
		m_setRegion[0] = x0;
		m_setRegion[1] = y0;
		m_setRegion[2] = x1;
		m_setRegion[3] = y1;
	}

	//---------------------------------------------------------------------------------------------
	// Frames and display

	void CGxmDevice::BeginScreen(uint32_t clearColor)
	{
		BindTarget(0, false);
		ClearColor(clearColor);
	}

	void CGxmDevice::Present(bool waitVblank)
	{
		END_REASON_SCOPE endReason(m_endReason, END_PRESENT);
		CALL_TIMER callTimer(this, CALL_Present);
		FlushPendingDepthClear();
		//The screen's scene ends here (an empty frame still shows the back buffer)
		if(m_sceneOpen) EndScene();
		if(m_profileFile) AnalyzeSceneLog();
		DISPLAY_DATA data = {m_screen[m_back].memory.base, m_screenWidth, m_screenHeight, m_screenStride, waitVblank ? 1u : 0u};
		int result = sceGxmDisplayQueueAddEntry(m_screen[m_front].sync, m_screen[m_back].sync, &data);
		if(result < 0) Fail("sceGxmDisplayQueueAddEntry", result);
		m_front = m_back;
		m_back = (m_back + 1) % SCREEN_BUFFERS;
		//What AllocTransient gave this frame is free once its last scene is done
		m_frameRing.Close(m_lastSubmitted);
		m_frameFences.push_back(m_lastSubmitted);
		//At most two frames in flight
		while(m_frameFences.size() > 2)
		{
			WaitFence(m_frameFences.front());
			m_frameFences.pop_front();
		}
		ProcessDeferred();
		m_frame++;
		if(m_profileFile && ((m_frame % 120) == 0)) WriteProfile();
		if(m_bound == 0) m_boundFirstScene = true;
	}

	void CGxmDevice::Finish()
	{
		END_REASON_SCOPE endReason(m_endReason, END_FINISH);
		uint64_t start = NowUs();
		FlushPendingDepthClear();
		if(m_sceneOpen) EndScene();
		sceGxmFinish(m_context);
		m_stats.finishUs += NowUs() - start;
		m_stats.finishes++;
		ProcessDeferred();
	}

	//---------------------------------------------------------------------------------------------
	// Textures

	Texture CGxmDevice::CreateTexture(uint32_t width, uint32_t height, TextureFormat format, const void* pixels)
	{
		CALL_TIMER callTimer(this, CALL_CreateTexture);
		if(!width || !height) return 0;
		uint32_t bpp = (format == TextureFormat::R8) ? 1 : 4;
		TEXTURE texture;
		texture.used = true;
		texture.width = width;
		texture.height = height;
		texture.format = format;
		texture.stride = AlignUp(width, 8) * bpp; //GXM's linear texture stride
		texture.memory = HeapAlloc(texture.stride * height, 256, m_textureHeap);
		if(!texture.memory) return 0;
		texture.defined = pixels != nullptr;
		if(pixels)
		{
			uint64_t start = NowUs();
			CopyRows(texture.memory.cpu, texture.stride, pixels, width * bpp, width * bpp, height);
			m_stats.uploadUs += NowUs() - start;
			m_stats.uploadBytes += width * height * bpp;
		}
		m_stats.textures++;
		for(size_t n = 1; n < m_textures.size(); n++)
		{
			if(!m_textures[n].used)
			{
				m_textures[n] = texture;
				return static_cast<Texture>(n);
			}
		}
		m_textures.push_back(texture);
		return static_cast<Texture>(m_textures.size() - 1);
	}

	void CGxmDevice::SetTextureImage(Texture handle, uint32_t width, uint32_t height, const void* pixels)
	{
		SceneLogPseudo(SceneLogKey(handle), nullptr); //scene reordering ceiling: a CPU write
		END_REASON_SCOPE endReason(m_endReason, END_TEXTURE);
		CALL_TIMER callTimer(this, CALL_SetTextureImage);
		TEXTURE* texture = GetTexture(handle);
		if(!texture || !width || !height) return;
		if(m_sceneOpen && (m_sceneColor == handle)) EndScene();
		uint32_t bpp = (texture->format == TextureFormat::R8) ? 1 : 4;
		uint32_t stride = AlignUp(width, 8) * bpp;
		uint64_t start = NowUs();
		m_stats.setImages++;
		bool idle = IsComplete(texture->lastRead) && IsComplete(texture->lastWrite);
		if(!idle || (texture->memory.size < stride * height) || (texture->memory.size > 4 * stride * height + 65536))
		{
			//New storage; the old goes once the GPU is done with it
			ALLOCATION memory = HeapAlloc(stride * height, 256, texture->memory.heap);
			if(!memory) return;
			FreeLater(texture->memory, Later(texture->lastRead, texture->lastWrite));
			texture->memory = memory;
			if(!idle) m_stats.orphans++;
		}
		ALLOCATION memory = texture->memory;
		texture->width = width;
		texture->height = height;
		texture->stride = stride;
		texture->lastRead = texture->lastWrite = *m_notify; //complete
		texture->descValid = false;
		if(pixels)
		{
			CopyRows(memory.cpu, stride, pixels, width * bpp, width * bpp, height);
		}
		if(pixels) SyncCpu(memory, 0, stride * height);
		texture->defined = pixels != nullptr;
		m_stats.uploadUs += NowUs() - start;
		if(pixels) m_stats.uploadBytes += width * height * bpp;
	}

	void CGxmDevice::UpdateTexture(Texture handle, uint32_t x, uint32_t y, uint32_t width, uint32_t height, const void* pixels, uint32_t strideBytes)
	{
		SceneLogPseudo(SceneLogKey(handle), nullptr); //scene reordering ceiling: a CPU write
		END_REASON_SCOPE endReason(m_endReason, END_TEXTURE);
		CALL_TIMER callTimer(this, CALL_UpdateTexture);
		TEXTURE* texture = GetTexture(handle);
		if(!texture || !pixels) return;
		if((x >= texture->width) || (y >= texture->height)) return;
		width = std::min(width, texture->width - x);
		height = std::min(height, texture->height - y);
		uint32_t bpp = (texture->format == TextureFormat::R8) ? 1 : 4;
		if(!strideBytes) strideBytes = width * bpp;
		uint64_t start = NowUs();
		m_stats.updates++;
		if(!IsComplete(texture->lastWrite)) WaitFence(texture->lastWrite);
		if(!IsComplete(texture->lastRead))
		{
			//The GPU still reads the old texels: new memory (the rest copied over), the old freed after the reads
			ALLOCATION memory = HeapAlloc(texture->stride * texture->height, 256, texture->memory.heap);
			if(memory)
			{
				bool whole = (x == 0) && (y == 0) && (width == texture->width) && (height == texture->height);
				if(!whole) SyncCpu(texture->memory, 0, texture->stride * texture->height);
				if(!whole) CopyFromGpu(memory.cpu, texture->memory.cpu, texture->stride * texture->height);
				if(!whole) SyncCpu(memory, 0, texture->stride * texture->height);
				m_stats.orphans++;
				FreeLater(texture->memory, texture->lastRead);
				texture->memory = memory;
				texture->descValid = false;
			}
			else
			{
				WaitFence(texture->lastRead);
			}
		}
		CopyRows(texture->memory.cpu + y * texture->stride + x * bpp, texture->stride, pixels, strideBytes, width * bpp, height);
		SyncCpu(texture->memory, y * texture->stride, height * texture->stride);
		texture->defined = true;
		m_stats.uploadUs += NowUs() - start;
		m_stats.uploadBytes += width * height * bpp;
	}

	void CGxmDevice::DestroyTexture(Texture handle)
	{
		END_REASON_SCOPE endReason(m_endReason, END_TEXTURE);
		CALL_TIMER callTimer(this, CALL_DestroyTexture);
		TEXTURE* texture = GetTexture(handle);
		if(!texture) return;
		if(m_sceneOpen && (m_sceneColor == handle)) EndScene();
		FreeLater(texture->memory, Later(texture->lastRead, texture->lastWrite));
		*texture = TEXTURE();
	}

	void CGxmDevice::PrepareCpuAccess(TEXTURE& texture)
	{
		if(!IsComplete(texture.lastWrite)) WaitFence(texture.lastWrite);
		if(!IsComplete(texture.lastRead)) WaitFence(texture.lastRead);
	}

	void* CGxmDevice::TextureData(Texture handle, uint32_t& strideBytes)
	{
		SceneLogPseudo(SceneLogKey(handle), SceneLogKey(handle)); //scene reordering ceiling: a CPU read and write
		END_REASON_SCOPE endReason(m_endReason, END_TEXTURE);
		CALL_TIMER callTimer(this, CALL_TextureData);
		TEXTURE* texture = GetTexture(handle);
		if(!texture) return nullptr;
		PrepareCpuAccess(*texture);
		SyncCpu(texture->memory, 0, texture->stride * texture->height);
		strideBytes = texture->stride;
		return texture->memory.cpu;
	}

	//---------------------------------------------------------------------------------------------
	// Targets

	bool CGxmDevice::AllocDepth(TARGET& target, uint32_t width, uint32_t height)
	{
		uint32_t depthWidth = AlignUp(width, SCE_GXM_TILE_SIZEX), depthHeight = AlignUp(height, SCE_GXM_TILE_SIZEY);
		ALLOCATION memory = HeapAlloc(depthWidth * depthHeight * 4, 4096, (m_targetHeap == 2) ? 2 : 0);
		if(!memory) return false;
		if(target.depthMemory) FreeLater(target.depthMemory, target.lastScene);
		target.depthMemory = memory;
		target.depthWidth = depthWidth;
		target.depthHeight = depthHeight;
		sceGxmDepthStencilSurfaceInit(&target.depthSurface, SCE_GXM_DEPTH_STENCIL_FORMAT_S8D24, SCE_GXM_DEPTH_STENCIL_SURFACE_TILED, depthWidth, memory.cpu, nullptr);
		sceGxmDepthStencilSurfaceSetBackgroundDepth(&target.depthSurface, 1.0f);
		sceGxmDepthStencilSurfaceSetForceStoreMode(&target.depthSurface, SCE_GXM_DEPTH_STENCIL_FORCE_STORE_ENABLED);
		target.depth = true;
		return true;
	}

	Target CGxmDevice::CreateTarget(Texture colorHandle, bool depth)
	{
		CALL_TIMER callTimer(this, CALL_CreateTarget);
		m_stats.targets++;
		TEXTURE* color = GetTexture(colorHandle);
		if(!color || (color->format != TextureFormat::Rgba8)) return 0;
		if(m_targetHeap && (color->memory.heap != m_targetHeap))
		{
			ALLOCATION memory = HeapAlloc(color->stride * color->height, 256, m_targetHeap);
			if(memory)
			{
				if(color->defined)
				{
					PrepareCpuAccess(*color);
					CopyFromGpu(memory.cpu, color->memory.cpu, color->stride * color->height);
					SyncCpu(memory, 0, color->stride * color->height);
				}
				FreeLater(color->memory, Later(color->lastRead, color->lastWrite));
				color->memory = memory;
				color->descValid = false;
			}
		}
		TARGET target;
		target.used = true;
		target.color = colorHandle;
		target.renderTarget = RenderTargetFor(color->width, color->height);
		if(!target.renderTarget) return 0;
		if(depth && !AllocDepth(target, color->width, color->height)) return 0;
		for(size_t n = 1; n < m_targets.size(); n++)
		{
			if(!m_targets[n].used)
			{
				m_targets[n] = target;
				return static_cast<Target>(n);
			}
		}
		m_targets.push_back(target);
		return static_cast<Target>(m_targets.size() - 1);
	}

	void CGxmDevice::DestroyTarget(Target handle)
	{
		END_REASON_SCOPE endReason(m_endReason, END_TARGET);
		CALL_TIMER callTimer(this, CALL_DestroyTarget);
		TARGET* target = GetTarget(handle);
		if(!target) return;
		if(m_bound == handle)
		{
			m_pendingDepthClear = false;
			if(m_sceneOpen) EndScene();
			m_bound = 0;
			m_boundFirstScene = true;
		}
		FreeLater(target->depthMemory, target->lastScene);
		*target = TARGET();
	}

	Texture CGxmDevice::TargetColor(Target handle) const
	{
		return (handle && handle < m_targets.size() && m_targets[handle].used) ? m_targets[handle].color : 0;
	}

	void CGxmDevice::BindTarget(Target handle, bool loadDepth)
	{
		END_REASON_SCOPE endReason(m_endReason, END_BIND);
		m_bindToWidth = m_bindToHeight = 0;
		if(handle == 0)
		{
			m_bindToWidth = m_screenWidth;
			m_bindToHeight = m_screenHeight;
		}
		else if(TEXTURE* to = GetTexture(TargetColor(handle)))
		{
			m_bindToWidth = to->width;
			m_bindToHeight = to->height;
		}
		CALL_TIMER callTimer(this, CALL_BindTarget);
		if(handle && !GetTarget(handle)) return;
		if(handle == m_bound)
		{
			if(m_sceneOpen)
			{
				//Drawing goes on in the open scene, unless depth comes into use: a scene with a depth surface
				if(!loadDepth || m_boundLoadDepth) return;
				EndScene();
			}
			if(!loadDepth) m_pendingDepthClear = false; //depth contents may be lost (Gpu.h)
		}
		else
		{
			FlushPendingDepthClear();
			if(m_sceneOpen) EndScene();
		}
		m_bound = handle;
		m_boundLoadDepth = loadDepth;
		m_boundFirstScene = true;
	}

	void CGxmDevice::Viewport(int32_t x, int32_t y, uint32_t width, uint32_t height)
	{
		m_viewX = x;
		m_viewY = y;
		m_viewWidth = width;
		m_viewHeight = height;
	}

	void CGxmDevice::ClearQuad(uint32_t rgba, bool color, float depth)
	{
		//Vertices before the scene's state: an allocation may end the scene
		float* vertices = reinterpret_cast<float*>(DrawRingAlloc(4 * 8, 8));
		if(!vertices)
		{
			EndScene();
			vertices = reinterpret_cast<float*>(DrawRingAlloc(4 * 8, 8));
			if(!vertices) return;
		}
		const float quad[8] = {-1, -1, 1, -1, -1, 1, 1, 1};
		std::memcpy(vertices, quad, sizeof(quad));
		if(!EnsureScene()) return;
		BLEND noBlend;
		bool mask[4] = {color, color, color, color};
		auto fragment = GetFragmentProgram(m_clearFragmentShader, BlendKey(noBlend, mask), m_clearVertexShader->Program());
		if(!fragment) return;
		SetPrograms(m_clearVertexProgram, fragment);
		SetDepth(!color, Compare::Always, !color);
		SetCull(SCE_GXM_CULL_NONE);
		SetPolygon(Primitive::TriangleStrip);
		SetViewportState(0, 0, static_cast<float>(m_sceneWidth), static_cast<float>(m_sceneHeight));
		SetRegion(0, 0, m_sceneWidth - 1, m_sceneHeight - 1);
		m_stateValid = true;
		void* uniforms = nullptr;
		m_vertexUniformOwner = m_fragmentUniformOwner = nullptr;
		m_batchTextureUnit = -1;
		sceGxmReserveVertexDefaultUniformBuffer(m_context, &uniforms);
		float depthValues[4] = {depth * 2.0f - 1.0f, 0, 0, 0}; //window depth 'depth'
		sceGxmSetUniformDataF(uniforms, m_clearDepthParam, 0, 4, depthValues);
		sceGxmReserveFragmentDefaultUniformBuffer(m_context, &uniforms);
		float colorValues[4] = {static_cast<float>(rgba & 0xFF) / 255.0f, static_cast<float>((rgba >> 8) & 0xFF) / 255.0f,
		                        static_cast<float>((rgba >> 16) & 0xFF) / 255.0f, static_cast<float>(rgba >> 24) / 255.0f};
		sceGxmSetUniformDataF(uniforms, m_clearColorParam, 0, 4, colorValues);
		sceGxmSetVertexStream(m_context, 0, vertices);
		sceGxmDraw(m_context, SCE_GXM_PRIMITIVE_TRIANGLE_STRIP, SCE_GXM_INDEX_FORMAT_U16, m_sequence.cpu, 4);
		m_sceneDraws++;
	}

	void CGxmDevice::ClearColor(uint32_t rgba)
	{
		CALL_TIMER callTimer(this, CALL_ClearColor);
		ClearQuad(rgba, true, 0);
	}

	void CGxmDevice::ClearDepth(float depth)
	{
		CALL_TIMER callTimer(this, CALL_ClearDepth);
		if(m_bound == 0) return;
		TARGET* target = GetTarget(m_bound);
		if(!target || !target->depth) return;
		if(!m_boundLoadDepth) return; //depth not in use (Gpu.h BindTarget)
		if(!m_sceneOpen)
		{
			m_pendingDepthClear = true;
			m_pendingDepthValue = depth;
			return;
		}
		ClearQuad(0, false, depth);
	}

	void CGxmDevice::CopyQuad(float* vertices, const SceGxmTexture* source, float u0, float v0, float u1, float v1, float x0, float y0, float x1, float y1)
	{
		const float quad[16] = {x0, y0, u0, v0, x1, y0, u1, v0, x0, y1, u0, v1, x1, y1, u1, v1};
		std::memcpy(vertices, quad, sizeof(quad));
		BLEND noBlend;
		bool mask[4] = {true, true, true, true};
		auto fragment = GetFragmentProgram(m_copyFragmentShader, BlendKey(noBlend, mask), m_copyVertexShader->Program());
		if(!fragment) return;
		SetPrograms(m_copyVertexProgram, fragment);
		SetDepth(false, Compare::Always, false);
		SetCull(SCE_GXM_CULL_NONE);
		SetPolygon(Primitive::TriangleStrip);
		SetViewportState(0, 0, static_cast<float>(m_sceneWidth), static_cast<float>(m_sceneHeight));
		SetRegion(0, 0, m_sceneWidth - 1, m_sceneHeight - 1);
		m_stateValid = true;
		m_vertexUniformOwner = m_fragmentUniformOwner = nullptr;
		m_batchTextureUnit = -1;
		sceGxmSetFragmentTexture(m_context, m_copyTextureUnit, source);
		sceGxmSetVertexStream(m_context, 0, vertices);
		sceGxmDraw(m_context, SCE_GXM_PRIMITIVE_TRIANGLE_STRIP, SCE_GXM_INDEX_FORMAT_U16, m_sequence.cpu, 4);
		m_sceneDraws++;
	}

	void CGxmDevice::CopyTargetToTexture(Target sourceHandle, int32_t sx, int32_t sy, Texture destinationHandle, int32_t dx, int32_t dy, uint32_t width, uint32_t height)
	{
		END_REASON_SCOPE endReason(m_endReason, END_COPY_SOURCE);
		CALL_TIMER callTimer(this, CALL_CopyTargetToTexture);
		TEXTURE* destination = GetTexture(destinationHandle);
		if(!destination || (destination->format != TextureFormat::Rgba8) || !width || !height) return;
		//Vertices first: an allocation may end the open scene
		float* quad = reinterpret_cast<float*>(DrawRingAlloc(4 * 16, 8));
		if(!quad)
		{
			EndScene();
			quad = reinterpret_cast<float*>(DrawRingAlloc(4 * 16, 8));
			if(!quad) return;
		}
		//The source's texels (the screen: a texture over the back buffer)
		SceGxmTexture screenDesc;
		const SceGxmTexture* sourceDesc = nullptr;
		uint32_t sourceWidth = 0, sourceHeight = 0;
		TEXTURE* source = nullptr;
		SAMPLER nearest;
		if(sourceHandle == 0)
		{
			if(m_sceneOpen && (m_bound == 0)) EndScene();
			sceGxmTextureInitLinearStrided(&screenDesc, m_screen[m_back].memory.base, SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR, m_screenWidth, m_screenHeight, m_screenStride * 4);
			sceGxmTextureSetMinFilter(&screenDesc, SCE_GXM_TEXTURE_FILTER_POINT);
			sceGxmTextureSetMagFilter(&screenDesc, SCE_GXM_TEXTURE_FILTER_POINT);
			sceGxmTextureSetUAddrMode(&screenDesc, SCE_GXM_TEXTURE_ADDR_CLAMP);
			sceGxmTextureSetVAddrMode(&screenDesc, SCE_GXM_TEXTURE_ADDR_CLAMP);
			sourceDesc = &screenDesc;
			sourceWidth = m_screenWidth;
			sourceHeight = m_screenHeight;
		}
		else
		{
			TARGET* target = GetTarget(sourceHandle);
			source = target ? GetTexture(target->color) : nullptr;
			if(!source || (source == destination)) return;
			if(m_sceneOpen && (m_sceneColor == target->color)) EndScene();
			m_sceneLogSkipRead = true; //the copy's own scene reads it (below)
			sourceDesc = TextureDesc(*source, nearest);
			m_sceneLogSkipRead = false;
			sourceWidth = source->width;
			sourceHeight = source->height;
		}
		float u0 = static_cast<float>(sx) / sourceWidth, v0 = static_cast<float>(sy) / sourceHeight;
		float u1 = static_cast<float>(sx + static_cast<int32_t>(width)) / sourceWidth, v1 = static_cast<float>(sy + static_cast<int32_t>(height)) / sourceHeight;
		float x0 = static_cast<float>(dx) / destination->width * 2 - 1, y0 = static_cast<float>(dy) / destination->height * 2 - 1;
		float x1 = static_cast<float>(dx + static_cast<int32_t>(width)) / destination->width * 2 - 1;
		float y1 = static_cast<float>(dy + static_cast<int32_t>(height)) / destination->height * 2 - 1;
		if(m_sceneOpen && (m_sceneColor == destinationHandle))
		{
			//The destination is being drawn: the copy goes into its scene
			if(m_profileFile) m_sceneReads.push_back(source ? static_cast<const void*>(source) : SceneLogKey(0));
			CopyQuad(quad, sourceDesc, u0, v0, u1, v1, x0, y0, x1, y1);
		}
		else
		{
			//A scene of its own on the destination; the bound target resumes afterwards (color and depth loaded)
			if(m_sceneOpen) EndScene();
			//The scene covers the copied rectangle only (a color surface from its first pixel, a render target
			//object of its size): the GPU loads and stores those tiles, not the whole texture
			int32_t cx0 = std::max(dx, 0), cy0 = std::max(dy, 0);
			int32_t cx1 = std::min(dx + static_cast<int32_t>(width), static_cast<int32_t>(destination->width));
			int32_t cy1 = std::min(dy + static_cast<int32_t>(height), static_cast<int32_t>(destination->height));
			if((cx1 <= cx0) || (cy1 <= cy0)) return;
			uint32_t surfaceX = 0, surfaceY = 0, surfaceWidth = destination->width, surfaceHeight = destination->height;
			if(m_copySubSurface)
			{
				surfaceX = cx0;
				surfaceY = cy0;
				surfaceWidth = cx1 - cx0;
				surfaceHeight = cy1 - cy0;
				x0 = static_cast<float>(dx - cx0) / surfaceWidth * 2 - 1;
				y0 = static_cast<float>(dy - cy0) / surfaceHeight * 2 - 1;
				x1 = static_cast<float>(dx + static_cast<int32_t>(width) - cx0) / surfaceWidth * 2 - 1;
				y1 = static_cast<float>(dy + static_cast<int32_t>(height) - cy0) / surfaceHeight * 2 - 1;
			}
			auto renderTarget = RenderTargetFor(surfaceWidth, surfaceHeight);
			if(!renderTarget) return;
			sceGxmColorSurfaceInit(&m_colorSurface, SCE_GXM_COLOR_FORMAT_A8B8G8R8, SCE_GXM_COLOR_SURFACE_LINEAR, SCE_GXM_COLOR_SURFACE_SCALE_NONE,
			                       SCE_GXM_OUTPUT_REGISTER_SIZE_32BIT, surfaceWidth, surfaceHeight, destination->stride / 4,
			                       destination->memory.cpu + surfaceY * destination->stride + surfaceX * 4);
			if(!BeginScene(&m_colorSurface, nullptr, renderTarget, nullptr)) return;
			m_sceneWidth = surfaceWidth;
			m_sceneHeight = surfaceHeight;
			m_sceneDepth = false;
			m_sceneColor = destinationHandle;
			destination->lastWrite = m_nextScene;
			if(m_profileFile) m_sceneReads.push_back(source ? static_cast<const void*>(source) : SceneLogKey(0));
			CopyQuad(quad, sourceDesc, u0, v0, u1, v1, x0, y0, x1, y1);
			if(source) source->lastRead = m_nextScene;
			m_endReason = END_COPY_SCENE;
			EndScene();
			return;
		}
		if(source) source->lastRead = m_nextScene;
	}

	void CGxmDevice::SyncTarget(Target handle)
	{
		if(m_profileFile && handle && GetTarget(handle)) SceneLogPseudo(nullptr, SceneLogKey(GetTarget(handle)->color)); //scene reordering ceiling: a CPU read
		END_REASON_SCOPE endReason(m_endReason, END_READBACK);
		CALL_TIMER callTimer(this, CALL_SyncTarget);
		if(handle == 0)
		{
			if(m_sceneOpen && (m_bound == 0)) EndScene();
			WaitFence(m_screenLastScene);
			return;
		}
		TARGET* target = GetTarget(handle);
		TEXTURE* color = target ? GetTexture(target->color) : nullptr;
		if(!color) return;
		if(!IsComplete(color->lastWrite)) WaitFence(color->lastWrite);
	}

	void CGxmDevice::ReadPixels(Target handle, int32_t x, int32_t y, uint32_t width, uint32_t height, void* pixels)
	{
		if(m_profileFile && handle && GetTarget(handle)) SceneLogPseudo(nullptr, SceneLogKey(GetTarget(handle)->color)); //scene reordering ceiling: a CPU read
		END_REASON_SCOPE endReason(m_endReason, END_READBACK);
		CALL_TIMER callTimer(this, CALL_ReadPixels);
		SyncTarget(handle);
		const uint8_t* base = nullptr;
		uint32_t stride = 0, targetWidth = 0, targetHeight = 0;
		if(handle == 0)
		{
			base = static_cast<const uint8_t*>(m_screen[m_back].memory.base);
			stride = m_screenStride * 4;
			targetWidth = m_screenWidth;
			targetHeight = m_screenHeight;
		}
		else
		{
			TEXTURE* color = GetTexture(TargetColor(handle));
			if(!color) return;
			//A target read back goes to LPDDR for good (CPU reads 200 MB/s there, 170 from CDRAM); the GPU is done
			//with its last scene (SyncTarget), its texels move once
			uint8_t readHeap = g_gxmReadBackCached ? 1 : 0;
			if((m_readBackToLpddr || g_gxmReadBackCached) && (color->memory.heap != readHeap))
			{
				if(!IsComplete(color->lastRead)) WaitFence(color->lastRead);
				ALLOCATION memory = HeapAlloc(color->stride * color->height, 256, readHeap);
				if(memory && (memory.heap == readHeap))
				{
					SyncCpu(color->memory, 0, color->stride * color->height);
					CopyFromGpu(memory.cpu, color->memory.cpu, color->stride * color->height);
					SyncCpu(memory, 0, color->stride * color->height); //written back before the GPU uses it
					FreeLater(color->memory, Later(color->lastRead, color->lastWrite));
					color->memory = memory;
					color->descValid = false;
					m_stats.readMoves++;
				}
				else if(memory)
				{
					HeapFree(memory);
				}
			}
			base = color->memory.cpu;
			stride = color->stride;
			targetWidth = color->width;
			targetHeight = color->height;
		}
		if((x < 0) || (y < 0) || (static_cast<uint32_t>(x) + width > targetWidth) || (static_cast<uint32_t>(y) + height > targetHeight)) return;
		if(handle != 0)
		{
			TEXTURE* color = GetTexture(TargetColor(handle));
			SyncCpu(color->memory, y * stride, height * stride);
		}
		uint64_t start = NowUs();
		if((x == 0) && (width * 4 == stride))
			CopyFromGpu(pixels, base + y * stride, height * stride);
		else
			for(uint32_t row = 0; row < height; row++) CopyFromGpu(static_cast<uint8_t*>(pixels) + row * width * 4, base + (y + row) * stride + x * 4, width * 4);
		m_stats.readUs += NowUs() - start;
		m_stats.readBytes += width * height * 4;
		m_stats.reads++;
	}

	//---------------------------------------------------------------------------------------------
	// Buffers and transient memory

	Buffer CGxmDevice::CreateBuffer(uint32_t size)
	{
		CALL_TIMER callTimer(this, CALL_CreateBuffer);
		BUFFER buffer;
		buffer.used = true;
		buffer.memory = HeapAlloc(size, 256);
		if(!buffer.memory) return 0;
		for(size_t n = 1; n < m_buffers.size(); n++)
		{
			if(!m_buffers[n].used)
			{
				m_buffers[n] = buffer;
				return static_cast<Buffer>(n);
			}
		}
		m_buffers.push_back(buffer);
		return static_cast<Buffer>(m_buffers.size() - 1);
	}

	void* CGxmDevice::MapBuffer(Buffer handle)
	{
		END_REASON_SCOPE endReason(m_endReason, END_MEMORY);
		CALL_TIMER callTimer(this, CALL_MapBuffer);
		BUFFER* buffer = GetBuffer(handle);
		if(!buffer) return nullptr;
		if(!IsComplete(buffer->lastRead)) WaitFence(buffer->lastRead);
		return buffer->memory.cpu;
	}

	void CGxmDevice::UnmapBuffer(Buffer)
	{
		//GPU-mapped uncached memory: nothing to flush
	}

	void CGxmDevice::DestroyBuffer(Buffer handle)
	{
		CALL_TIMER callTimer(this, CALL_DestroyBuffer);
		BUFFER* buffer = GetBuffer(handle);
		if(!buffer) return;
		FreeLater(buffer->memory, buffer->lastRead);
		*buffer = BUFFER();
	}

	TRANSIENT CGxmDevice::AllocTransient(uint32_t size)
	{
		CALL_TIMER callTimer(this, CALL_AllocTransient);
		TRANSIENT transient;
		for(;;)
		{
			m_frameRing.Reclaim([this](uint32_t fence) { return IsComplete(fence); });
			if(uint8_t* data = m_frameRing.Fit(size, 16))
			{
				transient.cpu = data;
				transient.offset = static_cast<uint32_t>(data - static_cast<uint8_t*>(m_frameRing.memory.base));
				return transient;
			}
			if(m_frameRing.pending.empty()) return transient; //this frame has it all
			WaitFence(m_frameRing.pending.front().second);
		}
	}

	//---------------------------------------------------------------------------------------------
	// Draws

	bool CGxmDevice::TryPrepareGeometry(Primitive primitive, const VERTICES& v, uint32_t stride)
	{
		m_parts.clear();
		m_partBuffers[0] = m_partBuffers[1] = 0;
		//Vertex stream
		const uint8_t* stream = nullptr;
		if(v.transient.cpu)
		{
			stream = static_cast<const uint8_t*>(v.transient.cpu) + v.baseVertex * static_cast<int32_t>(stride);
		}
		else if(v.buffer)
		{
			BUFFER* buffer = GetBuffer(v.buffer);
			if(!buffer) return true;
			stream = buffer->memory.cpu + v.bufferOffset + v.baseVertex * static_cast<int32_t>(stride);
			m_partBuffers[0] = v.buffer;
		}
		else if(v.cpu)
		{
			uint32_t size = v.count * stride;
			uint8_t* copy = DrawRingAlloc(size, 16);
			if(!copy) return false;
			CopyToGpu(copy, static_cast<const uint8_t*>(v.cpu) + v.baseVertex * static_cast<int32_t>(stride), size);
			m_stats.copyBytes += size;
			stream = copy;
		}
		else
		{
			return true;
		}
		SceGxmPrimitiveType gxmPrimitive = SCE_GXM_PRIMITIVE_TRIANGLES;
		switch(primitive)
		{
		case Primitive::Points: gxmPrimitive = SCE_GXM_PRIMITIVE_POINTS; break;
		case Primitive::Lines:
		case Primitive::LineStrip: gxmPrimitive = SCE_GXM_PRIMITIVE_LINES; break;
		case Primitive::Triangles: gxmPrimitive = SCE_GXM_PRIMITIVE_TRIANGLES; break;
		case Primitive::TriangleStrip: gxmPrimitive = SCE_GXM_PRIMITIVE_TRIANGLE_STRIP; break;
		case Primitive::TriangleFan: gxmPrimitive = SCE_GXM_PRIMITIVE_TRIANGLE_FAN; break;
		}
		//Line strips become line lists (GXM has none)
		auto lineList = [this](const uint16_t* source, uint32_t count) -> const uint16_t* {
			if(count < 2) return nullptr;
			auto* indices = reinterpret_cast<uint16_t*>(DrawRingAlloc((count - 1) * 4, 16));
			if(!indices) return nullptr;
			for(uint32_t n = 0; n + 1 < count; n++)
			{
				indices[n * 2] = source ? source[n] : static_cast<uint16_t>(n);
				indices[n * 2 + 1] = source ? source[n + 1] : static_cast<uint16_t>(n + 1);
			}
			return indices;
		};
		if(v.indexType == IndexType::U16)
		{
			const uint16_t* indices = nullptr;
			uint32_t count = v.indexCount;
			if(!count) return true;
			if(v.indices)
			{
				indices = v.indices;
			}
			else
			{
				BUFFER* buffer = GetBuffer(v.indexBuffer);
				if(!buffer) return true;
				indices = reinterpret_cast<const uint16_t*>(buffer->memory.cpu + v.indexOffset);
				m_partBuffers[1] = v.indexBuffer;
			}
			if(primitive == Primitive::LineStrip)
			{
				if(count < 2) return true;
				indices = lineList(indices, count);
				if(!indices) return false;
				count = (count - 1) * 2;
			}
			else if(v.indices)
			{
				auto* copy = reinterpret_cast<uint16_t*>(DrawRingAlloc(count * 2, 16));
				if(!copy) return false;
				CopyToGpu(copy, v.indices, count * 2);
				indices = copy;
			}
			m_parts.push_back({stream, gxmPrimitive, indices, count});
			return true;
		}
		//No indices: the sequence 0..65535, in pieces when longer
		uint32_t count = v.count;
		const uint16_t* sequence = reinterpret_cast<const uint16_t*>(m_sequence.cpu);
		uint32_t maxLength = SEQUENCE_COUNT, overlap = 0;
		switch(primitive)
		{
		case Primitive::Lines: maxLength = SEQUENCE_COUNT - 2; break;
		case Primitive::Triangles: maxLength = SEQUENCE_COUNT - 1; break; //65535: a multiple of 3
		case Primitive::TriangleStrip: overlap = 2; break;
		case Primitive::LineStrip: overlap = 1; break;
		case Primitive::TriangleFan:
			if(count > SEQUENCE_COUNT)
			{
				Fail("triangle fan longer than 65536", static_cast<int>(count));
				count = SEQUENCE_COUNT;
			}
			break;
		default: break;
		}
		for(uint32_t first = 0; first < count;)
		{
			uint32_t length = std::min(count - first, maxLength);
			const uint16_t* indices = sequence;
			uint32_t indexCount = length;
			if(primitive == Primitive::LineStrip)
			{
				if(length < 2) break;
				indices = lineList(nullptr, length);
				if(!indices) return false;
				indexCount = (length - 1) * 2;
			}
			m_parts.push_back({stream + first * stride, gxmPrimitive, indices, indexCount});
			if(first + length >= count) break;
			first += length - overlap;
		}
		return true;
	}

	bool CGxmDevice::PrepareGeometry(Primitive primitive, const VERTICES& v, uint32_t stride)
	{
		END_REASON_SCOPE endReason(m_endReason, END_RING);
		if(TryPrepareGeometry(primitive, v, stride)) return true;
		//The copy ring is full with this scene's data: end the scene (it resumes) and try again
		EndScene();
		if(TryPrepareGeometry(primitive, v, stride)) return true;
		Fail("draw larger than the copy ring", static_cast<int>(v.count * stride));
		m_parts.clear();
		return false;
	}

	void CGxmDevice::IssueGeometry(const VERTICES&)
	{
		m_sceneDraws++;
		for(auto handle : m_partBuffers)
			if(BUFFER* buffer = GetBuffer(handle)) buffer->lastRead = m_nextScene;
		for(const auto& part : m_parts)
		{
			sceGxmSetVertexStream(m_context, 0, part.stream);
			int result = sceGxmDraw(m_context, part.primitive, SCE_GXM_INDEX_FORMAT_U16, part.indices, part.count);
			if(result < 0) Fail("sceGxmDraw", result);
		}
	}

	void CGxmDevice::DrawBatch(const DRAW_STATE& state, Primitive primitive, const VERTICES& vertices)
	{
		CALL_TIMER callTimer(this, CALL_DrawBatch);
		uint64_t profile0 = m_profileOn ? NowUs() : 0;
		if(state.alphaTest.enabled && (state.alphaTest.func == Compare::Never)) return; //nothing passes
		if(!PrepareGeometry(primitive, vertices, sizeof(BATCH_VERTEX)) || m_parts.empty()) return;
		if(!EnsureScene()) return;
		uint64_t profile1 = m_profileOn ? NowUs() : 0;
		//Scissor: region clip, plus a discard in the shader where the clip is coarser than the rectangle
		uint32_t x0 = 0, y0 = 0, x1 = m_sceneWidth, y1 = m_sceneHeight; //x1, y1 exclusive
		bool scissorDiscard = false;
		if(state.scissor)
		{
			int32_t sx0 = std::max(state.scissorX, 0), sy0 = std::max(state.scissorY, 0);
			int32_t sx1 = std::min(state.scissorX + state.scissorWidth, static_cast<int32_t>(m_sceneWidth));
			int32_t sy1 = std::min(state.scissorY + state.scissorHeight, static_cast<int32_t>(m_sceneHeight));
			if((sx1 <= sx0) || (sy1 <= sy0)) return;
			x0 = sx0, y0 = sy0, x1 = sx1, y1 = sy1;
			auto aligned = [](uint32_t value, uint32_t size, uint32_t limit) { return ((value % size) == 0) || (value >= limit); };
			scissorDiscard = !m_regionClipExact && !(aligned(x0, SCE_GXM_TILE_SIZEX, m_sceneWidth) && aligned(y0, SCE_GXM_TILE_SIZEY, m_sceneHeight) &&
			                                         aligned(x1, SCE_GXM_TILE_SIZEX, m_sceneWidth) && aligned(y1, SCE_GXM_TILE_SIZEY, m_sceneHeight));
		}
		//The fixed-function formula (Gpu.h DRAW_STATE) as a variant and its constants
		bool decal = state.textured && state.decal;
		TextureFunction textureFunction = !state.textured ? TextureFunction::None : decal ? TextureFunction::Decal : TextureFunction::Modulate;
		AlphaSource alphaSource = AlphaSource::Vertex;
		float alphaScale = 1, alphaConstant = 0;
		if(state.fixAlpha)
		{
			alphaSource = AlphaSource::Constant;
			alphaConstant = state.fixValue;
		}
		else if(state.textured && state.textureAlpha && !decal)
		{
			alphaSource = AlphaSource::TextureTimesVertex;
			alphaScale = state.textureAlphaDoubled ? 2.0f : 4.0f;
		}
		else if(state.textured && state.textureAlpha)
		{
			alphaSource = AlphaSource::Texture;
			alphaScale = state.textureAlphaDoubled ? 1.0f : 2.0f;
		}
		uint32_t key = (static_cast<uint32_t>(textureFunction) << KEY_TFX_SHIFT) | (static_cast<uint32_t>(alphaSource) << KEY_ALPHA_SHIFT) |
		               (state.fog ? KEY_FOG : 0) | (scissorDiscard ? KEY_SCISSOR : 0);
		if(state.alphaTest.enabled && (state.alphaTest.func != Compare::Always)) key |= (static_cast<uint32_t>(state.alphaTest.func) + 1) << KEY_TEST_SHIFT;
		m_stats.batches++;
		if(key & (15 << KEY_TEST_SHIFT)) m_stats.batchDiscardAlpha++;
		if(key & KEY_SCISSOR) m_stats.batchDiscardScissor++;
		TEXTURE* texture = nullptr;
		if(KeyTextured(key))
		{
			texture = GetTexture(state.texture);
			if(!texture) return;
		}
		//Variant and blend state: one lookup (the last one remembered)
		uint64_t fullKey = (static_cast<uint64_t>(key) << 32) | BlendKey(state.blend, state.colorMask);
		if(!m_lastBatch || (fullKey != m_lastBatchFullKey))
		{
			//Recently used first (a hash of 64 bits divides in software on the Cortex-A9)
			BATCH_PROGRAM* found = nullptr;
			for(uint32_t n = 0; n < MRU_SIZE; n++)
			{
				if(m_mruPrograms[n] && (m_mruKeys[n] == fullKey))
				{
					found = m_mruPrograms[n];
					break;
				}
			}
			if(!found)
			{
				auto it = m_batchPrograms.find(fullKey);
			if(it == m_batchPrograms.end())
			{
				BATCH_PROGRAM entry;
				entry.fragment = GetBatchFragment(key);
				entry.program = entry.fragment ? GetFragmentProgram(entry.fragment->shader, static_cast<uint32_t>(fullKey), m_batchVertexShader->Program()) : nullptr;
				it = m_batchPrograms.emplace(fullKey, entry).first;
			}
				found = &it->second;
				m_mruKeys[m_mruNext] = fullKey;
				m_mruPrograms[m_mruNext] = found;
				m_mruNext = (m_mruNext + 1) % MRU_SIZE;
			}
			m_lastBatch = found;
			m_lastBatchFullKey = fullKey;
		}
		BATCH_FRAGMENT* fragment = m_lastBatch->fragment;
		auto fragmentProgram = m_lastBatch->program;
		if(!fragment || !fragmentProgram) return;
		SetPrograms(m_batchVertexProgram, fragmentProgram);
		SetDepth(state.depth.test, state.depth.func, state.depth.write);
		SetCull(SCE_GXM_CULL_NONE);
		SetPolygon(primitive);
		ApplyViewport();
		SetRegion(x0, y0, x1 - 1, y1 - 1);
		m_stateValid = true;
		uint64_t profile2 = m_profileOn ? NowUs() : 0;
		if(texture && (fragment->textureUnit >= 0))
		{
			const SceGxmTexture* desc = TextureDesc(*texture, state.sampler);
			if((m_batchTextureUnit != fragment->textureUnit) || (std::memcmp(&m_batchTexture, desc, sizeof(m_batchTexture)) != 0))
			{
				sceGxmSetFragmentTexture(m_context, fragment->textureUnit, desc);
				m_batchTexture = *desc;
				m_batchTextureUnit = fragment->textureUnit;
			}
			texture->lastRead = m_nextScene;
		}
		//Positions are in clip space already (the shader's transform kept for other conventions)
		float scale[4] = {1.0f, 1.0f, 0.0f, 0.0f};
		float depth[4] = {1.0f, 0.0f, state.fog ? 1.0f : 0.0f, 0.0f};
		//Default uniform buffers are reserved again only when their values or the program change (a
		//reservation stays for the draws after it)
		void* uniforms = nullptr;
		float vertexValues[8] = {scale[0], scale[1], scale[2], scale[3], depth[0], depth[1], depth[2], depth[3]};
		if((m_vertexUniformOwner != m_batchVertexShader) || (std::memcmp(vertexValues, m_vertexUniformValues, sizeof(vertexValues)) != 0))
		{
			sceGxmReserveVertexDefaultUniformBuffer(m_context, &uniforms);
			sceGxmSetUniformDataF(uniforms, m_batchScale, 0, 4, scale);
			sceGxmSetUniformDataF(uniforms, m_batchDepth, 0, 4, depth);
			std::memcpy(m_vertexUniformValues, vertexValues, sizeof(vertexValues));
			m_vertexUniformOwner = m_batchVertexShader;
		}
		if(fragment->hasUniforms)
		{
			float values[12] = {alphaScale, alphaConstant, state.alphaTest.reference, 0};
			if(fragment->fog)
			{
				float fog[4] = {static_cast<float>(state.fogColor & 0xFF) / 255.0f, static_cast<float>((state.fogColor >> 8) & 0xFF) / 255.0f,
				                static_cast<float>((state.fogColor >> 16) & 0xFF) / 255.0f, 0};
				std::memcpy(values + 4, fog, sizeof(fog));
			}
			if(fragment->scissor)
			{
				float scissor[4] = {static_cast<float>(x0), static_cast<float>(y0), static_cast<float>(x1), static_cast<float>(y1)};
				std::memcpy(values + 8, scissor, sizeof(scissor));
			}
			if((m_fragmentUniformOwner != fragment->shader) || (std::memcmp(values, m_fragmentUniformValues, sizeof(values)) != 0))
			{
				sceGxmReserveFragmentDefaultUniformBuffer(m_context, &uniforms);
				if(fragment->params) sceGxmSetUniformDataF(uniforms, fragment->params, 0, 4, values);
				if(fragment->fog) sceGxmSetUniformDataF(uniforms, fragment->fog, 0, 4, values + 4);
				if(fragment->scissor) sceGxmSetUniformDataF(uniforms, fragment->scissor, 0, 4, values + 8);
				std::memcpy(m_fragmentUniformValues, values, sizeof(values));
				m_fragmentUniformOwner = fragment->shader;
			}
		}
		uint64_t profile3 = m_profileOn ? NowUs() : 0;
		IssueGeometry(vertices);
		if(m_profileOn)
		{
			uint64_t profile4 = NowUs();
			m_profile[0] += profile1 - profile0;
			m_profile[1] += profile2 - profile1;
			m_profile[2] += profile3 - profile2;
			m_profile[3] += profile4 - profile3;
		}
	}

	//---------------------------------------------------------------------------------------------
	// Renderer-written programs

	Program CGxmDevice::CreateProgram(const PROGRAM_DESC& desc, std::string& error)
	{
		if(!desc.cgVertex || !desc.cgFragment)
		{
			error = std::string(desc.name) + ": no Cg source";
			return 0;
		}
		PROGRAM program;
		program.used = true;
		program.vertexShader = GetShader(desc.cgVertex, false, error);
		if(!program.vertexShader)
		{
			error = std::string(desc.name) + " vertex: " + error;
			return 0;
		}
		program.fragmentShader = GetShader(desc.cgFragment, true, error);
		if(!program.fragmentShader)
		{
			error = std::string(desc.name) + " fragment: " + error;
			return 0;
		}
		auto vertexProgram = program.vertexShader->Program();
		auto fragmentProgram = program.fragmentShader->Program();
		SceGxmVertexAttribute attributes[MAX_ATTRIBUTES];
		uint32_t count = 0;
		for(uint32_t n = 0; n < std::min<uint32_t>(desc.attributeCount, MAX_ATTRIBUTES); n++)
		{
			const auto& attribute = desc.attributes[n];
			auto param = attribute.name ? sceGxmProgramFindParameterByName(vertexProgram, attribute.name) : nullptr;
			if(!param) continue; //not used by the program
			attributes[count].streamIndex = 0;
			attributes[count].offset = attribute.offset;
			attributes[count].format = ToGxm(attribute.format);
			attributes[count].componentCount = attribute.components;
			attributes[count].regIndex = static_cast<uint16_t>(sceGxmProgramParameterGetResourceIndex(param));
			count++;
		}
		program.stride = desc.stride;
		program.vertexProgram = PatchVertexProgram(program.vertexShader, attributes, count, desc.stride);
		if(!program.vertexProgram)
		{
			error = std::string(desc.name) + ": vertex program patch failed";
			return 0;
		}
		for(uint32_t n = 0; n < std::min<uint32_t>(desc.uniformCount, MAX_UNIFORMS); n++)
		{
			UNIFORM uniform;
			if(desc.uniforms[n])
			{
				uniform.vertex = sceGxmProgramFindParameterByName(vertexProgram, desc.uniforms[n]);
				uniform.fragment = sceGxmProgramFindParameterByName(fragmentProgram, desc.uniforms[n]);
			}
			uniform.size = desc.uniformSizes[n] ? desc.uniformSizes[n] : 4;
			uniform.count = uniform.size;
			uniform.values.assign(uniform.size, 0.0f);
			program.uniforms.push_back(uniform);
		}
		for(uint32_t n = 0; n < std::min<uint32_t>(desc.samplerCount, MAX_SAMPLERS); n++)
		{
			auto param = desc.samplers[n] ? sceGxmProgramFindParameterByName(fragmentProgram, desc.samplers[n]) : nullptr;
			program.samplerUnits[n] = param ? static_cast<int32_t>(sceGxmProgramParameterGetResourceIndex(param)) : -1;
		}
		program.vertexUniforms = sceGxmProgramGetDefaultUniformBufferSize(vertexProgram) != 0;
		program.fragmentUniforms = sceGxmProgramGetDefaultUniformBufferSize(fragmentProgram) != 0;
		for(size_t n = 1; n < m_programs.size(); n++)
		{
			if(!m_programs[n].used)
			{
				m_programs[n] = std::move(program);
				return static_cast<Program>(n);
			}
		}
		m_programs.push_back(std::move(program));
		return static_cast<Program>(m_programs.size() - 1);
	}

	void CGxmDevice::DestroyProgram(Program handle)
	{
		PROGRAM* program = GetProgram(handle);
		if(!program) return;
		//Shaders and patched programs stay cached (other programs may share them; GXM may still use them)
		*program = PROGRAM();
	}

	void CGxmDevice::SetUniform(Program handle, uint32_t index, const float* values, uint32_t count)
	{
		CALL_TIMER callTimer(this, CALL_SetUniform);
		PROGRAM* program = GetProgram(handle);
		if(!program || (index >= program->uniforms.size()) || !values) return;
		auto& uniform = program->uniforms[index];
		uniform.count = std::min<uint32_t>(count, uniform.size);
		std::memcpy(uniform.values.data(), values, uniform.count * sizeof(float));
	}

	void CGxmDevice::Draw(Program handle, const PIPELINE& pipeline, Primitive primitive, const VERTICES& vertices)
	{
		CALL_TIMER callTimer(this, CALL_Draw);
		PROGRAM* program = GetProgram(handle);
		if(!program) return;
		uint64_t t0 = m_profileFile ? NowUs() : 0;
		if(!PrepareGeometry(primitive, vertices, program->stride) || m_parts.empty()) return;
		uint64_t t1 = m_profileFile ? NowUs() : 0;
		if(m_profileFile) m_stats.drawPrepareUs += t1 - t0;
		if(!EnsureScene()) return;
		uint32_t x0 = 0, y0 = 0, x1 = m_sceneWidth, y1 = m_sceneHeight;
		if(pipeline.scissor)
		{
			int32_t sx0 = std::max(pipeline.scissorX, 0), sy0 = std::max(pipeline.scissorY, 0);
			int32_t sx1 = std::min(pipeline.scissorX + pipeline.scissorWidth, static_cast<int32_t>(m_sceneWidth));
			int32_t sy1 = std::min(pipeline.scissorY + pipeline.scissorHeight, static_cast<int32_t>(m_sceneHeight));
			if((sx1 <= sx0) || (sy1 <= sy0)) return;
			x0 = sx0, y0 = sy0, x1 = sx1, y1 = sy1;
		}
		auto fragmentProgram = GetFragmentProgram(program->fragmentShader, BlendKey(pipeline.blend, pipeline.colorMask), program->vertexShader->Program());
		if(!fragmentProgram) return;
		SetPrograms(program->vertexProgram, fragmentProgram);
		SetDepth(pipeline.depth.test, pipeline.depth.func, pipeline.depth.write);
		//GL's clockwise (window y up) is GXM's counter-clockwise (y down) with the same rows
		SetCull(!pipeline.cull ? SCE_GXM_CULL_NONE : pipeline.cullClockwise ? SCE_GXM_CULL_CCW : SCE_GXM_CULL_CW);
		SetPolygon(primitive);
		ApplyViewport();
		SetRegion(x0, y0, x1 - 1, y1 - 1);
		m_stateValid = true;
		for(uint32_t n = 0; n < MAX_SAMPLERS; n++)
		{
			if(program->samplerUnits[n] < 0) continue;
			TEXTURE* texture = GetTexture(pipeline.textures[n]);
			if(!texture) continue;
			sceGxmSetFragmentTexture(m_context, program->samplerUnits[n], TextureDesc(*texture, pipeline.samplers[n]));
			texture->lastRead = m_nextScene;
		}
		void* vertexUniforms = nullptr;
		void* fragmentUniforms = nullptr;
		m_vertexUniformOwner = m_fragmentUniformOwner = nullptr;
		m_batchTextureUnit = -1;
		uint64_t t2 = m_profileFile ? NowUs() : 0;
		if(program->vertexUniforms) sceGxmReserveVertexDefaultUniformBuffer(m_context, &vertexUniforms);
		if(program->fragmentUniforms) sceGxmReserveFragmentDefaultUniformBuffer(m_context, &fragmentUniforms);
		for(const auto& uniform : program->uniforms)
		{
			if(uniform.vertex && vertexUniforms) sceGxmSetUniformDataF(vertexUniforms, uniform.vertex, 0, uniform.count, uniform.values.data());
			if(uniform.fragment && fragmentUniforms) sceGxmSetUniformDataF(fragmentUniforms, uniform.fragment, 0, uniform.count, uniform.values.data());
		}
		uint64_t t3 = m_profileFile ? NowUs() : 0;
		IssueGeometry(vertices);
		if(m_profileFile)
		{
			m_stats.drawUniformUs += t3 - t2;
			m_stats.drawIssueUs += NowUs() - t3;
			for(const auto& uniform : program->uniforms) m_stats.uniformBytes += uniform.count * 4;
		}
	}
}

std::unique_ptr<CDevice> Gpu::CreateGxm()
{
	return std::make_unique<CGxmDevice>();
}

void Gpu::SetGxmShaderCacheDir(const char* path)
{
	g_cacheDir = path;
}

std::string Gpu::GxmDiagnostics(CDevice& device)
{
	if(device.GetBackend() != Backend::Gxm) return std::string();
	return static_cast<CGxmDevice&>(device).Diagnostics();
}

#include "GpuGxm.selftest.inl"
#endif
