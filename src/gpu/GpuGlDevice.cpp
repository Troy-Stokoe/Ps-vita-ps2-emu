// Gpu::CDevice over OpenGL (docs/GXM_RENDERER.md stage 1): what GSH_Hardware and the UI did with GL.
#include "GpuGlDevice.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>
#include "../gs/hw/GpuGl.h"
#if defined(__vita__)
#include <psp2/gxm.h>
#endif

bool GpuGl::g_batchProgram = false;
bool GpuGl::g_vertexRing = true;
bool GpuGl::g_readbackNeon = true;
bool GpuGl::g_readbackNeonCheck = false;
uint64_t GpuGl::g_readbacksNeon = 0, GpuGl::g_readbacksGl = 0, GpuGl::g_readbackNeonDiffers = 0;
uint64_t GpuGl::g_ringDraws = 0, GpuGl::g_ringBytes = 0, GpuGl::g_ringOverflows = 0;

// Ordinary batches (gs_shaders): the fixed-function texture combiner, fog unit and alpha test in one
// program. Same arithmetic as the fixed-function setup: colors are bytes / 255 (0x80 = 1.0 after the
// doubling), fog interpolates towards the fog color by the ramp's value at fogS.
const char* const GpuGl::g_batchVertexShader =
    "attribute vec4 aPosition;\n"
    "attribute vec4 aColor;\n"
    "attribute vec2 aTex;\n"
    "attribute float aFog;\n"
    "uniform float uFogOn;\n"
    "varying vec4 vColor;\n"
    "varying vec2 vTex;\n"
    "varying float vFog;\n"
    "void main()\n"
    "{\n"
    "	gl_Position = aPosition;\n"
    "	vColor = aColor;\n"
    "	vTex = aTex;\n"
    "	vFog = (uFogOn > 0.5) ? clamp((aFog * 256.0 - 0.5) * (1.0 / 255.0), 0.0, 1.0) : 1.0;\n"
    "}\n";
const char* const GpuGl::g_batchFragmentShader =
    "uniform sampler2D uTex;\n"
    "uniform vec4 uMode;\n"
    "uniform vec4 uFog;\n"
    "uniform vec4 uAlpha;\n"
    "varying vec4 vColor;\n"
    "varying vec2 vTex;\n"
    "varying float vFog;\n"
    "void main()\n"
    "{\n"
    "	vec4 t = texture2D(uTex, vTex);\n"
    "	vec3 rgb = vColor.rgb;\n"
    "	if(uMode.x > 1.5) rgb = t.rgb;\n"
    "	else if(uMode.x > 0.5) rgb = t.rgb * vColor.rgb * 2.0;\n"
    "	float a = vColor.a * 2.0;\n"
    "	if(uMode.y > 2.5) a = uMode.w;\n"
    "	else if(uMode.y > 1.5) a = t.a * vColor.a * uMode.z;\n"
    "	else if(uMode.y > 0.5) a = t.a * uMode.z;\n"
    "	rgb = min(rgb, vec3(1.0));\n"
    "	a = min(a, 1.0);\n"
    "	rgb = mix(uFog.rgb, rgb, vFog);\n"
    // A float, not a bool: vitaGL's GLSL translation crashed the link on the bool form (Vita)
    "	float fail = 0.0;\n"
    "	if(uAlpha.x > 0.5)\n"
    "	{\n"
    "		if(uAlpha.x < 1.5) fail = 1.0;\n"
    "		else if(uAlpha.x < 2.5) fail = (a < uAlpha.y) ? 0.0 : 1.0;\n"
    "		else if(uAlpha.x < 3.5) fail = (abs(a - uAlpha.y) < (0.5 / 255.0)) ? 0.0 : 1.0;\n"
    "		else if(uAlpha.x < 4.5) fail = (a > uAlpha.y) ? 0.0 : 1.0;\n"
    "		else fail = (abs(a - uAlpha.y) >= (0.5 / 255.0)) ? 0.0 : 1.0;\n"
    "	}\n"
    "	if(fail > 0.5) discard;\n"
    "	gl_FragColor = vec4(rgb, a);\n"
    "}\n";

namespace
{
	using namespace Gpu;
	using namespace GpuGl;

	GLenum ToGl(Compare c)
	{
		static const GLenum table[] = {GL_NEVER, GL_LESS, GL_EQUAL, GL_LEQUAL, GL_GREATER, GL_NOTEQUAL, GL_GEQUAL, GL_ALWAYS};
		return table[static_cast<int>(c)];
	}

	GLenum ToGl(BlendFactor f)
	{
		static const GLenum table[] = {GL_ZERO, GL_ONE, GL_SRC_COLOR, GL_ONE_MINUS_SRC_COLOR, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA,
		                               GL_DST_COLOR, GL_ONE_MINUS_DST_COLOR, GL_DST_ALPHA, GL_ONE_MINUS_DST_ALPHA};
		return table[static_cast<int>(f)];
	}

	GLenum ToGl(BlendOp op)
	{
		switch(op)
		{
		case BlendOp::Subtract: return GL_FUNC_SUBTRACT;
		case BlendOp::ReverseSubtract: return GL_FUNC_REVERSE_SUBTRACT;
#ifdef GL_MIN
		case BlendOp::Min: return GL_MIN;
		case BlendOp::Max: return GL_MAX;
#endif
		default: return GL_FUNC_ADD;
		}
	}

	GLenum ToGl(Primitive p)
	{
		static const GLenum table[] = {GL_POINTS, GL_LINES, GL_LINE_STRIP, GL_TRIANGLES, GL_TRIANGLE_STRIP, GL_TRIANGLE_FAN};
		return table[static_cast<int>(p)];
	}

	struct TARGET_ENTRY
	{
		GLuint framebuffer = 0;
		GLuint color = 0;
		GLuint depth = 0;
		bool live = false;
	};

	struct PROGRAM_ENTRY
	{
		GLuint program = 0;
		PROGRAM_DESC desc;
		GLint uniforms[MAX_UNIFORMS] = {};
		GLint samplers[MAX_SAMPLERS] = {};
		bool live = false;
	};

	std::vector<TARGET_ENTRY> g_targets(1); //0: the screen
	std::vector<PROGRAM_ENTRY> g_programs(1);

	class CGlDevice : public CDevice
	{
	public:
		Backend GetBackend() const override
		{
			return Backend::Gl;
		}

		bool Init(uint32_t screenWidth, uint32_t screenHeight, std::string&) override
		{
			m_screenWidth = screenWidth;
			m_screenHeight = screenHeight;
			//Fog: a ramp whose alpha at s is the fog factor (texture unit 1)
			std::vector<uint32_t> ramp(256);
			for(uint32_t i = 0; i < 256; i++) ramp[i] = 0x00FFFFFF | (i << 24);
			glGenTextures(1, &m_fogRamp);
			glBindTexture(GL_TEXTURE_2D, m_fogRamp);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 256, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, ramp.data());
			//Untextured draws still go through the texture combiner (for the alpha scale): a 1x1 white texture
			uint32_t white = 0xFFFFFFFF;
			glGenTextures(1, &m_white);
			glBindTexture(GL_TEXTURE_2D, m_white);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, &white);
			glBindTexture(GL_TEXTURE_2D, 0);
			return true;
		}

		void Shutdown() override
		{
			if(m_fogRamp) glDeleteTextures(1, &m_fogRamp);
			if(m_white) glDeleteTextures(1, &m_white);
			m_fogRamp = m_white = 0;
			if(m_batch) glDeleteProgram(m_batch);
			m_batch = 0;
			if(m_ring[0]) glDeleteBuffers(RING_COUNT, m_ring);
			std::memset(m_ring, 0, sizeof(m_ring));
		}

		void BeginScreen(uint32_t clearColor) override
		{
			glBindFramebuffer(GL_FRAMEBUFFER, 0);
			glViewport(0, 0, m_screenWidth, m_screenHeight);
			glDisable(GL_SCISSOR_TEST);
			glClearColor((clearColor & 0xFF) / 255.0f, ((clearColor >> 8) & 0xFF) / 255.0f, ((clearColor >> 16) & 0xFF) / 255.0f, 1.0f);
			glClear(GL_COLOR_BUFFER_BIT);
			m_boundTarget = 0;
		}

		void Present(bool) override
		{
#if defined(__vita__)
			vglSwapBuffers(GL_FALSE);
#endif
			m_frame++;
		}

		void Finish() override
		{
			glFinish();
		}

		uint64_t FrameNumber() const override
		{
#if defined(__vita__)
			return vglGetFrameNumber();
#else
			return m_frame;
#endif
		}

		Texture CreateTexture(uint32_t width, uint32_t height, TextureFormat, const void* pixels) override
		{
			GLuint texture = 0;
			glGenTextures(1, &texture);
			glBindTexture(GL_TEXTURE_2D, texture);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
			m_boundTexture = texture;
			return texture;
		}

		void SetTextureImage(Texture texture, uint32_t width, uint32_t height, const void* pixels) override
		{
			BindTexture0(texture);
			glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
		}

		void UpdateTexture(Texture texture, uint32_t x, uint32_t y, uint32_t width, uint32_t height, const void* pixels, uint32_t strideBytes) override
		{
			BindTexture0(texture);
			if(strideBytes && (strideBytes != width * 4))
			{
				const uint8_t* row = static_cast<const uint8_t*>(pixels);
				for(uint32_t r = 0; r < height; r++, row += strideBytes)
					glTexSubImage2D(GL_TEXTURE_2D, 0, x, y + r, width, 1, GL_RGBA, GL_UNSIGNED_BYTE, row);
				return;
			}
			glTexSubImage2D(GL_TEXTURE_2D, 0, x, y, width, height, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
		}

		void DestroyTexture(Texture texture) override
		{
			GLuint name = texture;
			if(name) glDeleteTextures(1, &name);
			if(m_boundTexture == texture) m_boundTexture = 0;
		}

		void* TextureData(Texture texture, uint32_t& strideBytes) override
		{
#if defined(__vita__)
			BindTexture0(texture);
			SceGxmTexture* gxm = vglGetGxmTexture(GL_TEXTURE_2D);
			void* data = vglGetTexDataPointer(GL_TEXTURE_2D);
			if(!gxm || !data || (sceGxmTextureGetType(gxm) != SCE_GXM_TEXTURE_LINEAR) ||
			   (sceGxmTextureGetFormat(gxm) != SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR))
				return nullptr;
			strideBytes = ((sceGxmTextureGetWidth(gxm) + 7) & ~7u) * 4;
			return data;
#else
			(void)texture;
			strideBytes = 0;
			return nullptr;
#endif
		}

		Target CreateTarget(Texture color, bool depth) override
		{
			TARGET_ENTRY t;
			t.live = true;
			t.color = color;
			GLint width = 0, height = 0;
			BindTexture0(color);
#if !defined(__vita__)
			glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &width);
			glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_HEIGHT, &height);
#else
			if(SceGxmTexture* gxm = vglGetGxmTexture(GL_TEXTURE_2D))
			{
				width = sceGxmTextureGetWidth(gxm);
				height = sceGxmTextureGetHeight(gxm);
			}
#endif
			if(depth)
			{
				glGenRenderbuffers(1, &t.depth);
				glBindRenderbuffer(GL_RENDERBUFFER, t.depth);
				glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, width, height);
			}
			glGenFramebuffers(1, &t.framebuffer);
			glBindFramebuffer(GL_FRAMEBUFFER, t.framebuffer);
			glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, color, 0);
			if(depth) glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, t.depth);
			for(Target i = 1; i < g_targets.size(); i++)
			{
				if(g_targets[i].live) continue;
				g_targets[i] = t;
				m_boundTarget = i;
				return i;
			}
			g_targets.push_back(t);
			m_boundTarget = static_cast<Target>(g_targets.size() - 1);
			return m_boundTarget;
		}

		void DestroyTarget(Target target) override
		{
			if(!target || (target >= g_targets.size()) || !g_targets[target].live) return;
			auto& t = g_targets[target];
			if(m_boundTarget == target)
			{
				glBindFramebuffer(GL_FRAMEBUFFER, 0);
				m_boundTarget = 0;
			}
			glDeleteFramebuffers(1, &t.framebuffer);
			if(t.depth) glDeleteRenderbuffers(1, &t.depth);
			t = TARGET_ENTRY();
		}

		Texture TargetColor(Target target) const override
		{
			return (target < g_targets.size()) ? g_targets[target].color : 0;
		}

		void BindTarget(Target target, bool) override
		{
			glBindFramebuffer(GL_FRAMEBUFFER, (target < g_targets.size()) ? g_targets[target].framebuffer : 0);
			m_boundTarget = target;
		}

		void Viewport(int32_t x, int32_t y, uint32_t width, uint32_t height) override
		{
			glViewport(x, y, width, height);
		}

		void ClearColor(uint32_t rgba) override
		{
			glDisable(GL_SCISSOR_TEST);
			glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
			glClearColor((rgba & 0xFF) / 255.0f, ((rgba >> 8) & 0xFF) / 255.0f, ((rgba >> 16) & 0xFF) / 255.0f, (rgba >> 24) / 255.0f);
			glClear(GL_COLOR_BUFFER_BIT);
			m_stateValid = false;
		}

		void ClearDepth(float depth) override
		{
			glDisable(GL_SCISSOR_TEST);
			glDepthMask(GL_TRUE);
			glClearDepth(depth);
			glClear(GL_DEPTH_BUFFER_BIT);
			m_stateValid = false;
		}

		void CopyTargetToTexture(Target source, int32_t sx, int32_t sy, Texture destination, int32_t dx, int32_t dy, uint32_t width, uint32_t height) override
		{
			BindTarget(source, true);
			BindTexture0(destination);
			glCopyTexSubImage2D(GL_TEXTURE_2D, 0, dx, dy, sx, sy, width, height);
		}

		void ReadPixels(Target target, int32_t x, int32_t y, uint32_t width, uint32_t height, void* pixels) override
		{
			BindTarget(target, true);
#if defined(__vita__)
			if(g_readbackNeon && target)
			{
				uint32_t sync = 0;
				glReadPixels(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &sync); //vitaGL's scene end and GPU wait
				uint32_t stride = 0;
				const uint8_t* data = static_cast<const uint8_t*>(TextureData(g_targets[target].color, stride));
				SceGxmTexture* gxm = vglGetGxmTexture(GL_TEXTURE_2D);
				uint32_t texHeight = gxm ? sceGxmTextureGetHeight(gxm) : 0;
				if(data && texHeight && (static_cast<uint32_t>(y) + height <= texHeight))
				{
					//Rows as vitaGL's glReadPixels returns them: the rectangle at y holds the texture's memory
					//rows height - y - h .. height - y - 1, in memory order
					uint32_t firstRow = texHeight - y - height;
					for(uint32_t row = 0; row < height; row++)
					{
						const uint8_t* s = data + (firstRow + row) * stride + x * 4;
						uint8_t* d = static_cast<uint8_t*>(pixels) + row * width * 4;
						uint32_t bytes = width * 4, blocks = bytes / 128;
						for(uint32_t i = 0; i < blocks; i++)
						{
							asm volatile("vldm %[s]!, {d0-d15}\n\tvstm %[d]!, {d0-d15}\n\t"
							             : [s] "+r"(s), [d] "+r"(d)
							             :
							             : "d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8", "d9", "d10", "d11", "d12", "d13", "d14", "d15", "memory");
						}
						std::memcpy(d, s, bytes - blocks * 128);
					}
					g_readbacksNeon++;
					if(g_readbackNeonCheck)
					{
						std::vector<uint32_t> check(width * height);
						glReadPixels(x, y, width, height, GL_RGBA, GL_UNSIGNED_BYTE, check.data());
						const uint32_t* p = static_cast<const uint32_t*>(pixels);
						for(uint32_t i = 0; i < width * height; i++) g_readbackNeonDiffers += (check[i] != p[i]) ? 1 : 0;
					}
					return;
				}
			}
#endif
			g_readbacksGl++;
			glReadPixels(x, y, width, height, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
		}

		void SyncTarget(Target target) override
		{
			BindTarget(target, true);
			uint32_t sync = 0;
			glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &sync);
		}

		Buffer CreateBuffer(uint32_t size) override
		{
			GLuint buffer = 0;
			glGenBuffers(1, &buffer);
			glBindBuffer(GL_ARRAY_BUFFER, buffer);
			glBufferData(GL_ARRAY_BUFFER, size, nullptr, GL_STATIC_DRAW);
			glBindBuffer(GL_ARRAY_BUFFER, 0);
			return buffer;
		}

		void* MapBuffer(Buffer buffer) override
		{
			glBindBuffer(GL_ARRAY_BUFFER, buffer);
#if defined(__vita__)
			void* p = glMapBuffer(GL_ARRAY_BUFFER, GL_WRITE_ONLY);
#else
			void* p = glMapBuffer(GL_ARRAY_BUFFER, GL_WRITE_ONLY);
#endif
			glBindBuffer(GL_ARRAY_BUFFER, 0);
			return p;
		}

		void UnmapBuffer(Buffer buffer) override
		{
			glBindBuffer(GL_ARRAY_BUFFER, buffer);
			glUnmapBuffer(GL_ARRAY_BUFFER);
			glBindBuffer(GL_ARRAY_BUFFER, 0);
		}

		void DestroyBuffer(Buffer buffer) override
		{
			GLuint name = buffer;
			if(name) glDeleteBuffers(1, &name);
		}

		TRANSIENT AllocTransient(uint32_t size) override
		{
			TRANSIENT t;
			if(!g_vertexRing || m_ringFailed) return t;
			if(!m_ring[0])
			{
				glGenBuffers(RING_COUNT, m_ring);
				for(uint32_t i = 0; i < RING_COUNT; i++)
				{
					glBindBuffer(GL_ARRAY_BUFFER, m_ring[i]);
					//STATIC: vitaGL's plain GPU memory (DYNAMIC and STREAM can come from its scratch pool, which lives three frames)
					glBufferData(GL_ARRAY_BUFFER, RING_SIZE, nullptr, GL_STATIC_DRAW);
#if defined(__vita__)
					//vitaGL hands out the buffer's memory itself, without any synchronization: mapped once, written directly
					m_ringMemory[i] = static_cast<uint8_t*>(glMapBufferRange(GL_ARRAY_BUFFER, 0, RING_SIZE, GL_MAP_WRITE_BIT));
					if(!m_ringMemory[i]) m_ringFailed = true;
#else
					m_ringShadow[i].resize(RING_SIZE);
					m_ringMemory[i] = m_ringShadow[i].data();
#endif
				}
				glBindBuffer(GL_ARRAY_BUFFER, 0);
				if(m_ringFailed) return t;
			}
			//A buffer per GPU frame, reused RING_COUNT frames later (vitaGL frees objects the GPU used 4 frames
			//after their last use: the GPU is done by then)
			uint64_t frame = FrameNumber();
			if(frame != m_ringFrame)
			{
				m_ringFrame = frame;
				m_ringCurrent = (m_ringCurrent + 1) % RING_COUNT;
				m_ringOffset = 0;
			}
			if(m_ringOffset + size > RING_SIZE)
			{
				g_ringOverflows++;
				return t;
			}
			g_ringDraws++;
			g_ringBytes += size;
			t.cpu = m_ringMemory[m_ringCurrent] + m_ringOffset;
			t.buffer = m_ring[m_ringCurrent];
			t.offset = m_ringOffset;
			//Whole batch vertices: the next draw's offset is a vertex index (base vertex on the Vita)
			m_ringOffset += size;
			m_ringOffset += (sizeof(BATCH_VERTEX) - (m_ringOffset % sizeof(BATCH_VERTEX))) % sizeof(BATCH_VERTEX);
			m_ringPending = true;
			return t;
		}

		void DrawBatch(const DRAW_STATE& state, Primitive primitive, const VERTICES& v) override
		{
			ApplyCommon(state.depth, state.blend, state.colorMask, state.scissor, state.scissorX, state.scissorY, state.scissorWidth,
			            state.scissorHeight);
			glDisable(GL_CULL_FACE);
			BindTexture0(state.texture ? state.texture : m_white);
			ApplySampler(state.sampler);
			if(g_batchProgram && BuildBatchProgram())
			{
				DrawBatchProgram(state, primitive, v);
				return;
			}
			ApplyFixedFunction(state);
			const GLsizei stride = sizeof(BATCH_VERTEX);
			const uint8_t* base = static_cast<const uint8_t*>(v.cpu ? v.cpu : v.transient.cpu);
			glVertexPointer(4, GL_FLOAT, stride, base + offsetof(BATCH_VERTEX, x));
			glColorPointer(4, GL_UNSIGNED_BYTE, stride, base + offsetof(BATCH_VERTEX, r));
			glTexCoordPointer(2, GL_FLOAT, stride, base + offsetof(BATCH_VERTEX, s));
			if(state.fog)
			{
				glClientActiveTexture(GL_TEXTURE1);
				glEnableClientState(GL_TEXTURE_COORD_ARRAY);
				glTexCoordPointer(2, GL_FLOAT, stride, base + offsetof(BATCH_VERTEX, fogS));
				glClientActiveTexture(GL_TEXTURE0);
			}
			if(v.indexType == IndexType::U16)
				glDrawElements(ToGl(primitive), v.indexCount, GL_UNSIGNED_SHORT, v.indices);
			else
				glDrawArrays(ToGl(primitive), v.baseVertex, v.count);
			if(state.fog)
			{
				glClientActiveTexture(GL_TEXTURE1);
				glDisableClientState(GL_TEXTURE_COORD_ARRAY);
				glClientActiveTexture(GL_TEXTURE0);
			}
		}

		Program CreateProgram(const PROGRAM_DESC& desc, std::string& error) override
		{
			auto compile = [&](GLenum type, const char* source) -> GLuint {
				GLuint shader = glCreateShader(type);
				glShaderSource(shader, 1, &source, nullptr);
				glCompileShader(shader);
				GLint ok = 0;
				glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
				if(!ok)
				{
					char log[512] = {};
					glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
					error = std::string(desc.name) + ": " + log;
					glDeleteShader(shader);
					return 0;
				}
				return shader;
			};
			GLuint vs = compile(GL_VERTEX_SHADER, desc.glslVertex);
			GLuint fs = vs ? compile(GL_FRAGMENT_SHADER, desc.glslFragment) : 0;
			if(!vs || !fs)
			{
				if(vs) glDeleteShader(vs);
				return 0;
			}
			PROGRAM_ENTRY p;
			p.desc = desc;
			p.program = glCreateProgram();
			glAttachShader(p.program, vs);
			glAttachShader(p.program, fs);
			for(uint32_t i = 0; i < desc.attributeCount; i++) glBindAttribLocation(p.program, i, desc.attributes[i].name);
			glLinkProgram(p.program);
			GLint ok = 0;
			glGetProgramiv(p.program, GL_LINK_STATUS, &ok);
			glDeleteShader(vs);
			glDeleteShader(fs);
			if(!ok)
			{
				error = std::string(desc.name) + ": link failed";
				glDeleteProgram(p.program);
				return 0;
			}
			for(uint32_t i = 0; i < desc.uniformCount; i++) p.uniforms[i] = glGetUniformLocation(p.program, desc.uniforms[i]);
			for(uint32_t i = 0; i < desc.samplerCount; i++) p.samplers[i] = glGetUniformLocation(p.program, desc.samplers[i]);
			glUseProgram(p.program);
			for(uint32_t i = 0; i < desc.samplerCount; i++) glUniform1i(p.samplers[i], i);
			glUseProgram(0);
			p.live = true;
			for(Program i = 1; i < g_programs.size(); i++)
			{
				if(g_programs[i].live) continue;
				g_programs[i] = p;
				return i;
			}
			g_programs.push_back(p);
			return static_cast<Program>(g_programs.size() - 1);
		}

		void DestroyProgram(Program program) override
		{
			if(!program || (program >= g_programs.size()) || !g_programs[program].live) return;
			glDeleteProgram(g_programs[program].program);
			g_programs[program] = PROGRAM_ENTRY();
		}

		void SetUniform(Program program, uint32_t index, const float* values, uint32_t count) override
		{
			const auto& p = g_programs[program];
			glUseProgram(p.program);
			GLint location = p.uniforms[index];
			switch(count)
			{
			case 1: glUniform1f(location, values[0]); break;
			case 2: glUniform2f(location, values[0], values[1]); break;
			case 3: glUniform3f(location, values[0], values[1], values[2]); break;
			case 16: glUniformMatrix4fv(location, 1, GL_FALSE, values); break;
			default:
				if(count % 4 == 0) glUniform4fv(location, count / 4, values);
				break;
			}
		}

		void Draw(Program program, const PIPELINE& pipeline, Primitive primitive, const VERTICES& v) override
		{
			const auto& p = g_programs[program];
			ApplyCommon(pipeline.depth, pipeline.blend, pipeline.colorMask, pipeline.scissor, pipeline.scissorX, pipeline.scissorY,
			            pipeline.scissorWidth, pipeline.scissorHeight);
			if(pipeline.cull)
			{
				glEnable(GL_CULL_FACE);
				glFrontFace(pipeline.cullClockwise ? GL_CCW : GL_CW);
				glCullFace(GL_BACK);
			}
			else
			{
				glDisable(GL_CULL_FACE);
			}
			for(uint32_t i = p.desc.samplerCount; i-- > 0;)
			{
				glActiveTexture(GL_TEXTURE0 + i);
				glBindTexture(GL_TEXTURE_2D, pipeline.textures[i]);
				ApplySampler(pipeline.samplers[i]);
			}
			m_boundTexture = pipeline.textures[0];
			glUseProgram(p.program);
			glDisableClientState(GL_VERTEX_ARRAY);
			glDisableClientState(GL_COLOR_ARRAY);
			glDisableClientState(GL_TEXTURE_COORD_ARRAY);
			const uint8_t* base = nullptr;
			GLint baseVertex = v.baseVertex;
			Buffer buffer = v.buffer ? v.buffer : v.transient.buffer;
			uint32_t offset = v.buffer ? v.bufferOffset : v.transient.offset;
			if(buffer)
			{
				glBindBuffer(GL_ARRAY_BUFFER, buffer);
#if defined(__vita__)
				//vitaGL: attribute offsets are 16 bits: the draw starts at the first vertex instead
				baseVertex += static_cast<GLint>(offset / p.desc.stride);
#else
				base = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(offset));
#endif
			}
			else
			{
				base = static_cast<const uint8_t*>(v.cpu ? v.cpu : v.transient.cpu);
			}
			for(uint32_t i = 0; i < p.desc.attributeCount; i++)
			{
				const auto& a = p.desc.attributes[i];
				GLenum type = GL_FLOAT;
				GLboolean normalised = GL_FALSE;
				switch(a.format)
				{
				case AttribFormat::U8N: type = GL_UNSIGNED_BYTE, normalised = GL_TRUE; break;
				case AttribFormat::S16: type = GL_SHORT; break;
				case AttribFormat::U16: type = GL_UNSIGNED_SHORT; break;
				case AttribFormat::S16N: type = GL_SHORT, normalised = GL_TRUE; break;
				default: break;
				}
				glEnableVertexAttribArray(i);
				glVertexAttribPointer(i, a.components, type, normalised, p.desc.stride, base + a.offset);
			}
			DrawVertices(primitive, v, baseVertex);
			for(uint32_t i = 0; i < p.desc.attributeCount; i++) glDisableVertexAttribArray(i);
			if(buffer) glBindBuffer(GL_ARRAY_BUFFER, 0);
			if(v.indexBuffer) glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
			glUseProgram(0);
			glEnableClientState(GL_VERTEX_ARRAY);
			glEnableClientState(GL_COLOR_ARRAY);
			glEnableClientState(GL_TEXTURE_COORD_ARRAY);
			if(p.desc.samplerCount > 1) glActiveTexture(GL_TEXTURE0);
		}

		uint64_t FreeGpuMemory() const override
		{
#if defined(__vita__)
			return vglMemFree(VGL_MEM_ALL);
#else
			return 0;
#endif
		}

		GLuint WhiteTexture() const
		{
			return m_white;
		}

		//The GL state a draw with this state leaves (GpuGl::ApplyDrawState)
		void ApplyDrawState(const DRAW_STATE& state)
		{
			ApplyCommon(state.depth, state.blend, state.colorMask, state.scissor, state.scissorX, state.scissorY, state.scissorWidth,
			            state.scissorHeight);
			glDisable(GL_CULL_FACE);
			BindTexture0(state.texture ? state.texture : m_white);
			ApplySampler(state.sampler);
			if(g_batchProgram) glDisable(GL_ALPHA_TEST);
			else ApplyFixedFunction(state);
		}

	private:
		enum : uint32_t
		{
			RING_COUNT = 4,
			RING_SIZE = 4 * 1024 * 1024,
		};

		void BindTexture0(Texture texture)
		{
			glBindTexture(GL_TEXTURE_2D, texture);
			m_boundTexture = texture;
		}

		void ApplySampler(const SAMPLER& s)
		{
			GLint filter = (s.filter == Filter::Linear) ? GL_LINEAR : GL_NEAREST;
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, (s.wrapS == Wrap::Repeat) ? GL_REPEAT : GL_CLAMP_TO_EDGE);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, (s.wrapT == Wrap::Repeat) ? GL_REPEAT : GL_CLAMP_TO_EDGE);
		}

		void ApplyCommon(const DEPTH& depth, const BLEND& blend, const bool colorMask[4], bool scissor, int32_t sx, int32_t sy, int32_t sw, int32_t sh)
		{
			if(scissor)
			{
				glEnable(GL_SCISSOR_TEST);
				glScissor(sx, sy, std::max(sw, 0), std::max(sh, 0));
			}
			else
			{
				glDisable(GL_SCISSOR_TEST);
			}
			if(depth.test)
			{
				glEnable(GL_DEPTH_TEST);
				glDepthFunc(ToGl(depth.func));
			}
			else
			{
				glDisable(GL_DEPTH_TEST);
			}
			glDepthMask(depth.write ? GL_TRUE : GL_FALSE);
			glColorMask(colorMask[0], colorMask[1], colorMask[2], colorMask[3]);
			if(blend.enabled)
			{
				glEnable(GL_BLEND);
				glBlendEquationSeparate(ToGl(blend.colorOp), ToGl(blend.alphaOp));
				glBlendFuncSeparate(ToGl(blend.colorSrc), ToGl(blend.colorDst), ToGl(blend.alphaSrc), ToGl(blend.alphaDst));
			}
			else
			{
				glDisable(GL_BLEND);
			}
		}

		void ApplyFixedFunction(const DRAW_STATE& s)
		{
			if(s.alphaTest.enabled)
			{
				glEnable(GL_ALPHA_TEST);
				glAlphaFunc(ToGl(s.alphaTest.func), s.alphaTest.reference);
			}
			else
			{
				glDisable(GL_ALPHA_TEST);
			}
			//Texture combiner: GS colors have 0x80 = 1.0
			bool textured = s.textured;
			bool decal = textured && s.decal;
			glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_COMBINE);
			if(textured && !decal)
			{
				glTexEnvi(GL_TEXTURE_ENV, GL_COMBINE_RGB, GL_MODULATE);
				glTexEnvi(GL_TEXTURE_ENV, GL_SRC0_RGB, GL_TEXTURE);
				glTexEnvi(GL_TEXTURE_ENV, GL_SRC1_RGB, GL_PRIMARY_COLOR);
				glTexEnvf(GL_TEXTURE_ENV, GL_RGB_SCALE, 2.0f);
			}
			else
			{
				glTexEnvi(GL_TEXTURE_ENV, GL_COMBINE_RGB, GL_REPLACE);
				glTexEnvi(GL_TEXTURE_ENV, GL_SRC0_RGB, textured ? GL_TEXTURE : GL_PRIMARY_COLOR);
				glTexEnvf(GL_TEXTURE_ENV, GL_RGB_SCALE, 1.0f);
			}
			if(s.fixAlpha)
			{
				float envColor[4] = {0, 0, 0, s.fixValue};
				glTexEnvfv(GL_TEXTURE_ENV, GL_TEXTURE_ENV_COLOR, envColor);
				glTexEnvi(GL_TEXTURE_ENV, GL_COMBINE_ALPHA, GL_REPLACE);
				glTexEnvi(GL_TEXTURE_ENV, GL_SRC0_ALPHA, GL_CONSTANT);
				glTexEnvf(GL_TEXTURE_ENV, GL_ALPHA_SCALE, 1.0f);
			}
			else if(textured && s.textureAlpha && !decal)
			{
				glTexEnvi(GL_TEXTURE_ENV, GL_COMBINE_ALPHA, GL_MODULATE);
				glTexEnvi(GL_TEXTURE_ENV, GL_SRC0_ALPHA, GL_TEXTURE);
				glTexEnvi(GL_TEXTURE_ENV, GL_SRC1_ALPHA, GL_PRIMARY_COLOR);
				glTexEnvf(GL_TEXTURE_ENV, GL_ALPHA_SCALE, s.textureAlphaDoubled ? 2.0f : 4.0f);
			}
			else
			{
				glTexEnvi(GL_TEXTURE_ENV, GL_COMBINE_ALPHA, GL_REPLACE);
				bool textureAlpha = textured && s.textureAlpha;
				glTexEnvi(GL_TEXTURE_ENV, GL_SRC0_ALPHA, textureAlpha ? GL_TEXTURE : GL_PRIMARY_COLOR);
				glTexEnvf(GL_TEXTURE_ENV, GL_ALPHA_SCALE, (textureAlpha && s.textureAlphaDoubled) ? 1.0f : 2.0f);
			}
			//Fog: texture unit 1, previous * f + fogColor * (1 - f)
			glActiveTexture(GL_TEXTURE1);
			if(s.fog)
			{
				glEnable(GL_TEXTURE_2D);
				glBindTexture(GL_TEXTURE_2D, m_fogRamp);
				float fogColor[4] = {static_cast<float>(s.fogColor & 0xFF) / 255.0f, static_cast<float>((s.fogColor >> 8) & 0xFF) / 255.0f,
				                     static_cast<float>((s.fogColor >> 16) & 0xFF) / 255.0f, 1.0f};
				glTexEnvfv(GL_TEXTURE_ENV, GL_TEXTURE_ENV_COLOR, fogColor);
				glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_COMBINE);
				glTexEnvi(GL_TEXTURE_ENV, GL_COMBINE_RGB, GL_INTERPOLATE);
				glTexEnvi(GL_TEXTURE_ENV, GL_SRC0_RGB, GL_PREVIOUS);
				glTexEnvi(GL_TEXTURE_ENV, GL_OPERAND0_RGB, GL_SRC_COLOR);
				glTexEnvi(GL_TEXTURE_ENV, GL_SRC1_RGB, GL_CONSTANT);
				glTexEnvi(GL_TEXTURE_ENV, GL_OPERAND1_RGB, GL_SRC_COLOR);
				glTexEnvi(GL_TEXTURE_ENV, GL_SRC2_RGB, GL_TEXTURE);
				glTexEnvi(GL_TEXTURE_ENV, GL_OPERAND2_RGB, GL_SRC_ALPHA);
				glTexEnvf(GL_TEXTURE_ENV, GL_RGB_SCALE, 1.0f);
				glTexEnvi(GL_TEXTURE_ENV, GL_COMBINE_ALPHA, GL_REPLACE);
				glTexEnvi(GL_TEXTURE_ENV, GL_SRC0_ALPHA, GL_PREVIOUS);
				glTexEnvi(GL_TEXTURE_ENV, GL_OPERAND0_ALPHA, GL_SRC_ALPHA);
				glTexEnvf(GL_TEXTURE_ENV, GL_ALPHA_SCALE, 1.0f);
			}
			else
			{
				glDisable(GL_TEXTURE_2D);
			}
			glActiveTexture(GL_TEXTURE0);
		}

		bool BuildBatchProgram()
		{
			if(m_batch) return true;
			if(m_batchFailed) return false;
			PROGRAM_DESC desc;
			desc.name = "batch";
			desc.glslVertex = g_batchVertexShader;
			desc.glslFragment = g_batchFragmentShader;
			desc.attributes[0] = {"aPosition", AttribFormat::F32, 4, static_cast<uint16_t>(offsetof(BATCH_VERTEX, x))};
			desc.attributes[1] = {"aColor", AttribFormat::U8N, 4, static_cast<uint16_t>(offsetof(BATCH_VERTEX, r))};
			desc.attributes[2] = {"aTex", AttribFormat::F32, 2, static_cast<uint16_t>(offsetof(BATCH_VERTEX, s))};
			desc.attributes[3] = {"aFog", AttribFormat::F32, 1, static_cast<uint16_t>(offsetof(BATCH_VERTEX, fogS))};
			desc.attributeCount = 4;
			desc.stride = sizeof(BATCH_VERTEX);
			desc.uniforms[0] = "uMode";
			desc.uniforms[1] = "uFog";
			desc.uniforms[2] = "uAlpha";
			desc.uniforms[3] = "uFogOn";
			desc.uniformCount = 4;
			desc.samplers[0] = "uTex";
			desc.samplerCount = 1;
			std::string error;
			m_batchHandle = CreateProgram(desc, error);
			if(!m_batchHandle)
			{
				std::fprintf(stderr, "GpuGl: batch program: %s\n", error.c_str());
				m_batchFailed = true;
				return false;
			}
			m_batch = g_programs[m_batchHandle].program;
			return true;
		}

		void DrawBatchProgram(const DRAW_STATE& s, Primitive primitive, const VERTICES& v)
		{
			glDisable(GL_ALPHA_TEST);
			bool decal = s.textured && s.decal;
			float rgbMode = !s.textured ? 0.0f : decal ? 2.0f : 1.0f;
			float alphaMode = 0, alphaScale = 1, alphaConstant = 0;
			if(s.fixAlpha)
			{
				alphaMode = 3;
				alphaConstant = s.fixValue;
			}
			else if(s.textured && s.textureAlpha && !decal)
			{
				alphaMode = 2;
				alphaScale = s.textureAlphaDoubled ? 2.0f : 4.0f;
			}
			else if(s.textured && s.textureAlpha)
			{
				alphaMode = 1;
				alphaScale = s.textureAlphaDoubled ? 1.0f : 2.0f;
			}
			float test = 0;
			if(s.alphaTest.enabled)
			{
				switch(s.alphaTest.func)
				{
				case Compare::Never: test = 1; break;
				case Compare::Less: test = 2; break;
				case Compare::Equal: test = 3; break;
				case Compare::Greater: test = 4; break;
				case Compare::NotEqual: test = 5; break;
				default: test = 0; break;
				}
			}
			const float mode[4] = {rgbMode, alphaMode, alphaScale, alphaConstant};
			const float fog[4] = {static_cast<float>(s.fogColor & 0xFF) / 255.0f, static_cast<float>((s.fogColor >> 8) & 0xFF) / 255.0f,
			                      static_cast<float>((s.fogColor >> 16) & 0xFF) / 255.0f, 0.0f};
			const float alpha[4] = {test, s.alphaTest.reference, 0, 0};
			const float fogOn = s.fog ? 1.0f : 0.0f;
			SetUniform(m_batchHandle, 0, mode, 4);
			SetUniform(m_batchHandle, 1, fog, 4);
			SetUniform(m_batchHandle, 2, alpha, 4);
			SetUniform(m_batchHandle, 3, &fogOn, 1);
			PIPELINE pipeline;
			pipeline.depth = s.depth;
			pipeline.blend = s.blend;
			std::copy(s.colorMask, s.colorMask + 4, pipeline.colorMask);
			pipeline.scissor = s.scissor;
			pipeline.scissorX = s.scissorX;
			pipeline.scissorY = s.scissorY;
			pipeline.scissorWidth = s.scissorWidth;
			pipeline.scissorHeight = s.scissorHeight;
			pipeline.textures[0] = s.texture ? s.texture : m_white;
			pipeline.samplers[0] = s.sampler;
			//Vertices in the ring buffer: one copy (from client memory vitaGL copies the interleaved array once
			//per attribute at every draw)
			VERTICES drawn = v;
			if(v.cpu && !v.buffer)
			{
				uint32_t bytes = v.count * sizeof(BATCH_VERTEX);
				TRANSIENT t = AllocTransient(bytes);
				if(t.cpu)
				{
					std::memcpy(t.cpu, static_cast<const uint8_t*>(v.cpu) + v.baseVertex * sizeof(BATCH_VERTEX), bytes);
					drawn.cpu = nullptr;
					drawn.transient = t;
					drawn.baseVertex = 0;
#if !defined(__vita__)
					glBindBuffer(GL_ARRAY_BUFFER, t.buffer);
					glBufferSubData(GL_ARRAY_BUFFER, t.offset, bytes, t.cpu);
					glBindBuffer(GL_ARRAY_BUFFER, 0);
#endif
				}
			}
			Draw(m_batchHandle, pipeline, primitive, drawn);
		}

		void DrawVertices(Primitive primitive, const VERTICES& v, GLint baseVertex)
		{
			if(v.indexType == IndexType::U16)
			{
				const void* indices = v.indices;
				if(v.indexBuffer)
				{
					glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, v.indexBuffer);
					indices = reinterpret_cast<const void*>(static_cast<uintptr_t>(v.indexOffset));
				}
				if(baseVertex != 0)
					glDrawElementsBaseVertex(ToGl(primitive), v.indexCount, GL_UNSIGNED_SHORT, indices, baseVertex);
				else
					glDrawElements(ToGl(primitive), v.indexCount, GL_UNSIGNED_SHORT, indices);
			}
			else
			{
				glDrawArrays(ToGl(primitive), baseVertex, v.count);
			}
		}

		uint32_t m_screenWidth = 0, m_screenHeight = 0;
		GLuint m_fogRamp = 0, m_white = 0;
		GLuint m_batch = 0;
		Program m_batchHandle = 0;
		bool m_batchFailed = false;
		Texture m_boundTexture = 0;
		Target m_boundTarget = 0;
		bool m_stateValid = false;
		uint64_t m_frame = 0;
		GLuint m_ring[RING_COUNT] = {};
		uint8_t* m_ringMemory[RING_COUNT] = {};
		std::vector<uint8_t> m_ringShadow[RING_COUNT];
		bool m_ringFailed = false;
		bool m_ringPending = false;
		uint64_t m_ringFrame = ~0ULL;
		uint32_t m_ringCurrent = 0, m_ringOffset = 0;
	};
}

void GpuGl::ApplyDrawState(Gpu::CDevice& device, const Gpu::DRAW_STATE& state)
{
	static_cast<CGlDevice&>(device).ApplyDrawState(state);
}

std::unique_ptr<Gpu::CDevice> GpuGl::Create()
{
	return std::make_unique<CGlDevice>();
}

uint32_t GpuGl::TextureName(Gpu::Texture texture)
{
	return texture;
}

uint32_t GpuGl::FramebufferName(Gpu::Target target)
{
	return (target < g_targets.size()) ? g_targets[target].framebuffer : 0;
}

uint32_t GpuGl::DepthBufferName(Gpu::Target target)
{
	return (target < g_targets.size()) ? g_targets[target].depth : 0;
}

namespace
{
	Gpu::CDevice* g_device = nullptr;
}

Gpu::CDevice& Gpu::Device()
{
	return *g_device;
}

bool Gpu::HasDevice()
{
	return g_device != nullptr;
}

void Gpu::SetDevice(CDevice* device)
{
	g_device = device;
}
