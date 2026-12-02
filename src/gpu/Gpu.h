#pragma once
// The GPU API the GS renderer and the UI draw through (docs/GXM_RENDERER.md, stages 1 and 2).
//
// Two implementations:
//   GpuGl  (src/gpu/GpuGl.cpp):  OpenGL as the renderer used it before (vitaGL on the Vita, Mesa on the
//                                PC). Behaviour unchanged: the reference for pixel comparisons.
//   GpuGxm (src/gpu/GpuGxm.cpp): native GXM on the Vita (GxmCore.h).
// `gpu=gl|gxm` picks one at start-up (Gpu::Create). Everything is called from one thread (the GS/UI thread).
//
// Draws are described by what they mean for the PS2 (DRAW_STATE: texture function, fog, alpha test,
// blending, depth), not as GL calls: GpuGl turns them into the GL state the renderer set before
// (fixed-function texture environment or the batch program, as now), GpuGxm into Cg shaders and GXM
// state. Programs the renderer writes itself (world, retained world, alpha CLUT) come with a GLSL and a
// Cg source.
//
// Handles are small integers, 0 = none. Coordinates are pixels from the top-left of a target or texture
// unless said otherwise.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace Gpu
{
	typedef uint32_t Texture;
	typedef uint32_t Target;
	typedef uint32_t Buffer;
	typedef uint32_t Program;

	enum class Backend
	{
		Gl,
		Gxm,
	};

	enum class TextureFormat : uint8_t
	{
		Rgba8, //R, G, B, A bytes in memory order
		R8,    //one byte a texel (alpha CLUT index textures); read as (r, r, r, r) by programs
	};

	enum class Filter : uint8_t
	{
		Nearest,
		Linear,
	};

	enum class Wrap : uint8_t
	{
		Clamp,
		Repeat,
	};

	struct SAMPLER
	{
		Filter filter = Filter::Nearest;
		Wrap wrapS = Wrap::Clamp;
		Wrap wrapT = Wrap::Clamp;
	};

	enum class Compare : uint8_t
	{
		Never,
		Less,
		Equal,
		LessEqual,
		Greater,
		NotEqual,
		GreaterEqual,
		Always,
	};

	enum class BlendFactor : uint8_t
	{
		Zero,
		One,
		SrcColor,
		OneMinusSrcColor,
		SrcAlpha,
		OneMinusSrcAlpha,
		DstColor,
		OneMinusDstColor,
		DstAlpha,
		OneMinusDstAlpha,
	};

	enum class BlendOp : uint8_t
	{
		Add,
		Subtract,        //src - dst
		ReverseSubtract, //dst - src
		Min,
		Max,
	};

	enum class Primitive : uint8_t
	{
		Points,
		Lines,
		LineStrip,
		Triangles,
		TriangleStrip,
		TriangleFan,
	};

	struct BLEND
	{
		bool enabled = false;
		BlendOp colorOp = BlendOp::Add, alphaOp = BlendOp::Add;
		BlendFactor colorSrc = BlendFactor::One, colorDst = BlendFactor::Zero;
		BlendFactor alphaSrc = BlendFactor::One, alphaDst = BlendFactor::Zero;
	};

	struct DEPTH
	{
		bool test = false;
		Compare func = Compare::Always;
		bool write = false;
	};

	struct ALPHA_TEST
	{
		bool enabled = false;
		Compare func = Compare::Always;
		float reference = 0; //against the fragment alpha (0..1, as DRAW_STATE makes it)
	};

	//Everything about a generic batch draw besides its vertices (the renderer's ApplyState result).
	//The fragment, as the fixed-function path makes it (GS colors: 0x80 = 1.0; every step saturates to 0..1):
	//  rgb   = textured ? (decal ? tex.rgb : tex.rgb * color.rgb * 2) : color.rgb
	//  alpha = fixAlpha ? fixValue
	//        : (textured && textureAlpha && !decal) ? tex.a * color.a * (textureAlphaDoubled ? 2 : 4)
	//        : (textured && textureAlpha) ? tex.a * (textureAlphaDoubled ? 1 : 2)
	//        : color.a * 2
	//  fog:  rgb = rgb * f + fogColor * (1 - f), f = fog factor of the vertex (BATCH_VERTEX::fogS, 0..1)
	//  then the alpha test (fragment alpha against alphaTest.reference), then blending
	struct DRAW_STATE
	{
		bool textured = false;
		bool decal = false;               //TFX DECAL (else MODULATE)
		bool textureAlpha = false;        //TCC
		bool textureAlphaDoubled = false; //texture alpha already expanded (0x80 -> 0xFF)
		bool fixAlpha = false;            //alpha = fixValue (blend FIX carried in the fragment alpha)
		float fixValue = 0;
		Texture texture = 0;
		SAMPLER sampler;
		bool fog = false;
		uint32_t fogColor = 0; //0x00BBGGRR
		ALPHA_TEST alphaTest;
		DEPTH depth;
		BLEND blend;
		bool colorMask[4] = {true, true, true, true};
		bool scissor = false;
		int32_t scissorX = 0, scissorY = 0, scissorWidth = 0, scissorHeight = 0; //GL convention: from the bottom-left
	};

	//The renderer's batch vertex (GSH_Hardware BATCH_VERTEX): position x, y, z, w in clip space (already
	//projected; w = 1/q for perspective textures), color bytes r, g, b, a (0x80 = 1.0), texture s, t
	//(normalised), fog: fogS = the fog factor (0 fogged .. 1 clear, (fog + 0.5) / 256), fogT unused
	struct BATCH_VERTEX
	{
		float x, y, z, w;
		uint8_t r, g, b, a;
		float s, t;
		float fogS, fogT;
	};

	//Vertex attributes of renderer-written programs
	enum class AttribFormat : uint8_t
	{
		F32,
		U8N,  //unsigned bytes normalised to 0..1
		S16,
		U16,
		S16N,
	};

	struct ATTRIBUTE
	{
		const char* name = nullptr; //as in both sources
		AttribFormat format = AttribFormat::F32;
		uint8_t components = 4;
		uint16_t offset = 0;
	};

	enum : uint32_t
	{
		MAX_ATTRIBUTES = 8,
		MAX_UNIFORMS = 16,
		MAX_SAMPLERS = 2,
	};

	//A program the renderer writes itself: both sources, its vertex layout (one interleaved stream),
	//its uniforms (float vectors, set by index in this order) and samplers (units 0, 1 in this order)
	struct PROGRAM_DESC
	{
		const char* name = "";
		const char* glslVertex = nullptr;
		const char* glslFragment = nullptr;
		const char* cgVertex = nullptr;
		const char* cgFragment = nullptr;
		ATTRIBUTE attributes[MAX_ATTRIBUTES];
		uint32_t attributeCount = 0;
		uint16_t stride = 0;
		const char* uniforms[MAX_UNIFORMS] = {};
		uint16_t uniformSizes[MAX_UNIFORMS] = {}; //floats: 1-4, 16 for a 4x4 matrix, more for arrays (0: 4)
		uint32_t uniformCount = 0;
		const char* samplers[MAX_SAMPLERS] = {};
		uint32_t samplerCount = 0;
	};

	//Pipeline state for renderer-written programs (generic batches carry theirs in DRAW_STATE)
	struct PIPELINE
	{
		DEPTH depth;
		BLEND blend;
		bool colorMask[4] = {true, true, true, true};
		bool scissor = false;
		int32_t scissorX = 0, scissorY = 0, scissorWidth = 0, scissorHeight = 0;
		bool cull = false;
		bool cullClockwise = false;
		Texture textures[MAX_SAMPLERS] = {};
		SAMPLER samplers[MAX_SAMPLERS];
	};

	//Memory written by the CPU and read by the GPU for draws issued before the next EndFrame, plus
	//the frames in flight (GL: a ring of GL buffers or client memory; GXM: GPU-mapped memory). nullptr when
	//full: flush, or draw from client memory with a smaller size.
	struct TRANSIENT
	{
		void* cpu = nullptr;
		Buffer buffer = 0;   //GL: the buffer object (0: client memory at 'cpu')
		uint32_t offset = 0; //in 'buffer'
	};

	enum class IndexType : uint8_t
	{
		None,
		U16,
	};

	struct VERTICES
	{
		const void* cpu = nullptr; //client memory (copied by the backend when needed) ...
		TRANSIENT transient;       //... or transient memory (no copy)
		Buffer buffer = 0;         //... or a persistent buffer ...
		uint32_t bufferOffset = 0; //... at this byte offset
		uint32_t count = 0;        //vertices (draw without indices) or the vertices the indices reach
		int32_t baseVertex = 0;
		IndexType indexType = IndexType::None;
		const uint16_t* indices = nullptr; //client memory, or ...
		Buffer indexBuffer = 0;            //... a persistent buffer at this offset
		uint32_t indexOffset = 0;
		uint32_t indexCount = 0;
	};

	class CDevice
	{
	public:
		virtual ~CDevice() = default;
		virtual Backend GetBackend() const = 0;
		virtual bool Init(uint32_t screenWidth, uint32_t screenHeight, std::string& error) = 0;
		virtual void Shutdown() = 0;

		//---- Frames and display
		//The UI draws into the screen target (Target 0) between BeginScreen and Present
		virtual void BeginScreen(uint32_t clearColor) = 0;
		virtual void Present(bool waitVblank) = 0;
		//The GPU done with everything submitted (read-backs, diagnostics)
		virtual void Finish() = 0;
		virtual uint64_t FrameNumber() const = 0;

		//---- Textures
		virtual Texture CreateTexture(uint32_t width, uint32_t height, TextureFormat, const void* pixels) = 0;
		//New storage for a texture (size and contents; pixels may be nullptr: undefined contents)
		virtual void SetTextureImage(Texture, uint32_t width, uint32_t height, const void* pixels) = 0;
		virtual void UpdateTexture(Texture, uint32_t x, uint32_t y, uint32_t width, uint32_t height, const void* pixels, uint32_t strideBytes) = 0;
		virtual void DestroyTexture(Texture) = 0;
		//The texels in memory (row stride in bytes), when the CPU can reach them (nullptr: not possible);
		//a texture drawn into must be synchronised first (SyncTarget)
		virtual void* TextureData(Texture, uint32_t& strideBytes) = 0;

		//---- Render targets: a color texture, optionally a depth buffer (D24S8)
		virtual Target CreateTarget(Texture color, bool depth) = 0;
		virtual void DestroyTarget(Target) = 0;
		virtual Texture TargetColor(Target) const = 0;
		//Later draws go to this target (0: the screen). 'loadDepth': the target's depth matters (kept from its
		//previous draws: GXM loads it at the scene start and stores it at the end; vitaGL cannot load it: see
		//ApplyState). false: depth is not used until the target is bound again with true, and its contents may be
		//lost (GXM neither loads nor stores it; a later scene with depth starts undefined: clear it first)
		virtual void BindTarget(Target, bool loadDepth) = 0;
		virtual void Viewport(int32_t x, int32_t y, uint32_t width, uint32_t height) = 0;
		virtual void ClearColor(uint32_t rgba) = 0;
		virtual void ClearDepth(float depth) = 0;
		//Copies part of a target's color into a texture (glCopyTexSubImage2D)
		virtual void CopyTargetToTexture(Target source, int32_t sx, int32_t sy, Texture destination, int32_t dx, int32_t dy, uint32_t width, uint32_t height) = 0;
		//The target's pixels (RGBA8, rows top-down) after everything drawn into it
		virtual void ReadPixels(Target, int32_t x, int32_t y, uint32_t width, uint32_t height, void* pixels) = 0;
		//What the GPU drew into the target is in its texture's memory (TextureData) after this
		virtual void SyncTarget(Target) = 0;

		//---- Buffers (persistent vertex and index data: the retained world)
		virtual Buffer CreateBuffer(uint32_t size) = 0;
		virtual void* MapBuffer(Buffer) = 0; //CPU writes, then Unmap before drawing from it
		virtual void UnmapBuffer(Buffer) = 0;
		virtual void DestroyBuffer(Buffer) = 0;
		virtual TRANSIENT AllocTransient(uint32_t size) = 0;

		//---- Generic batches (BATCH_VERTEX)
		virtual void DrawBatch(const DRAW_STATE&, Primitive, const VERTICES&) = 0;

		//---- Renderer-written programs
		virtual Program CreateProgram(const PROGRAM_DESC&, std::string& error) = 0;
		virtual void DestroyProgram(Program) = 0;
		//Uniforms by index into PROGRAM_DESC::uniforms; the values stay until changed
		virtual void SetUniform(Program, uint32_t index, const float* values, uint32_t count) = 0;
		virtual void Draw(Program, const PIPELINE&, Primitive, const VERTICES&) = 0;

		//---- Diagnostics
		virtual uint64_t FreeGpuMemory() const = 0;
	};

	std::unique_ptr<CDevice> Create(Backend);
	//The device the renderer and UI use (set at start-up)
	CDevice& Device();
	bool HasDevice();
	void SetDevice(CDevice*);
}
