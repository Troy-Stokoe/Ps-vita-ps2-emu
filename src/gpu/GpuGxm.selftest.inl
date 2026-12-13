// GpuGxm API self test (gxm_selftest.txt holding "api"): every CDevice call through GpuGxm, pixels
// checked by read-back, draw costs. Included at the end of GpuGxm.cpp (it reaches CGxmDevice's test
// switches).

namespace
{
	uint32_t Rgba(uint32_t r, uint32_t g, uint32_t b, uint32_t a)
	{
		return r | (g << 8) | (b << 16) | (a << 24);
	}

	struct API_TEST
	{
		std::string report;
		uint32_t passed = 0, failed = 0;

		template <typename... ARGS>
		void Note(const char* format, ARGS... args)
		{
			char line[512];
			std::snprintf(line, sizeof(line), format, args...);
			report += line;
		}
		//Every channel within 'tolerance'
		bool Check(const char* what, uint32_t got, uint32_t expected, uint32_t tolerance = 0)
		{
			bool ok = true;
			for(uint32_t c = 0; c < 4; c++)
			{
				int32_t a = (got >> (c * 8)) & 0xFF, b = (expected >> (c * 8)) & 0xFF;
				if(std::abs(a - b) > static_cast<int32_t>(tolerance)) ok = false;
			}
			if(ok)
				passed++;
			else
				failed++;
			Note("%s %s: %08X (expected %08X)\n", ok ? "ok  " : "FAIL", what, got, expected);
			return ok;
		}
		bool CheckTrue(const char* what, bool value, const char* detail = "")
		{
			if(value)
				passed++;
			else
				failed++;
			Note("%s %s%s\n", value ? "ok  " : "FAIL", what, detail);
			return value;
		}
	};

	//Batch vertices are in clip space: pixels of the current viewport (rows from memory row 0, GL's bottom) to NDC
	float g_viewWidth = 64, g_viewHeight = 64;
	float ToClipX(float x)
	{
		return x / g_viewWidth * 2 - 1;
	}
	float ToClipY(float y)
	{
		return y / g_viewHeight * 2 - 1;
	}

	//Two triangles covering x0..x1, y0..y1 (pixels), one color, window depth z, texture coordinates s0..s1, t0..t1
	void Quad(std::vector<BATCH_VERTEX>& out, float x0, float y0, float x1, float y1, uint32_t rgba, float z = 0.5f, float s0 = 0, float t0 = 0, float s1 = 1,
	          float t1 = 1, float fog = 1.0f)
	{
		auto vertex = [&](float x, float y, float s, float t) {
			BATCH_VERTEX v;
			v.x = ToClipX(x);
			v.y = ToClipY(y);
			v.z = z * 2 - 1;
			v.w = 1;
			v.r = rgba & 0xFF;
			v.g = (rgba >> 8) & 0xFF;
			v.b = (rgba >> 16) & 0xFF;
			v.a = rgba >> 24;
			v.s = s;
			v.t = t;
			v.fogS = fog;
			v.fogT = 0.5f;
			return v;
		};
		BATCH_VERTEX tl = vertex(x0, y0, s0, t0), tr = vertex(x1, y0, s1, t0), bl = vertex(x0, y1, s0, t1), br = vertex(x1, y1, s1, t1);
		out.insert(out.end(), {tl, tr, bl, tr, br, bl});
	}
}

std::string Gpu::GxmApiSelfTest()
{
	API_TEST test;
	auto device = std::make_unique<CGxmDevice>();
	auto& gpu = *device;
	std::string error;
	uint64_t t0 = NowUs();
	if(!gpu.Init(960, 544, error))
	{
		test.Note("Init: %s\n", error.c_str());
		return test.report;
	}
	test.Note("Init: ok (%llu us) %s", static_cast<unsigned long long>(NowUs() - t0), gpu.Diagnostics().c_str());
	test.CheckTrue("GetBackend", gpu.GetBackend() == Backend::Gxm);

	auto pixel = [&](Target target, int32_t x, int32_t y) {
		uint32_t value = 0;
		gpu.ReadPixels(target, x, y, 1, 1, &value);
		return value;
	};
	auto View = [&](uint32_t width, uint32_t height) {
		gpu.Viewport(0, 0, width, height);
		g_viewWidth = static_cast<float>(width);
		g_viewHeight = static_cast<float>(height);
	};
	auto draw = [&](const DRAW_STATE& state, const std::vector<BATCH_VERTEX>& vertices, Primitive primitive = Primitive::Triangles) {
		VERTICES v;
		v.cpu = vertices.data();
		v.count = static_cast<uint32_t>(vertices.size());
		gpu.DrawBatch(state, primitive, v);
	};
	const uint32_t RED = Rgba(255, 0, 0, 0x80), CLEAR = Rgba(0x10, 0x20, 0x30, 0xFF);
	char what[160];

	//---- Textures
	{
		uint32_t texels[6 * 4];
		for(uint32_t n = 0; n < 24; n++) texels[n] = Rgba(n * 10, 255 - n * 10, n, 0xFF);
		Texture texture = gpu.CreateTexture(6, 4, TextureFormat::Rgba8, texels);
		uint32_t stride = 0;
		auto data = static_cast<const uint8_t*>(gpu.TextureData(texture, stride));
		test.CheckTrue("CreateTexture/TextureData Rgba8 6x4: stride 32", data && (stride == 32));
		if(data)
		{
			test.Check("texel (5,3)", *reinterpret_cast<const uint32_t*>(data + 3 * stride + 5 * 4), texels[3 * 6 + 5]);
			uint32_t patch[4] = {Rgba(1, 2, 3, 4), Rgba(5, 6, 7, 8), Rgba(9, 10, 11, 12), Rgba(13, 14, 15, 16)};
			gpu.UpdateTexture(texture, 1, 1, 2, 2, patch, 8);
			data = static_cast<const uint8_t*>(gpu.TextureData(texture, stride));
			test.Check("UpdateTexture (2,2)", *reinterpret_cast<const uint32_t*>(data + 2 * stride + 2 * 4), patch[3]);
			test.Check("UpdateTexture leaves (3,2)", *reinterpret_cast<const uint32_t*>(data + 2 * stride + 3 * 4), texels[2 * 6 + 3]);
		}
		gpu.DestroyTexture(texture);
		uint8_t indices[5 * 3];
		for(uint32_t n = 0; n < 15; n++) indices[n] = static_cast<uint8_t>(n * 17);
		Texture r8 = gpu.CreateTexture(5, 3, TextureFormat::R8, indices);
		data = static_cast<const uint8_t*>(gpu.TextureData(r8, stride));
		test.CheckTrue("R8 5x3: stride 8", data && (stride == 8) && (data[2 * 8 + 4] == indices[14]));
		gpu.DestroyTexture(r8);
		//SetTextureImage: new size and contents
		Texture resized = gpu.CreateTexture(4, 4, TextureFormat::Rgba8, nullptr);
		uint32_t wide[10 * 2];
		for(uint32_t n = 0; n < 20; n++) wide[n] = Rgba(n, n * 2, n * 3, 0xFF);
		gpu.SetTextureImage(resized, 10, 2, wide);
		data = static_cast<const uint8_t*>(gpu.TextureData(resized, stride));
		test.CheckTrue("SetTextureImage 10x2: stride 64", data && (stride == 64));
		if(data) test.Check("SetTextureImage texel (9,1)", *reinterpret_cast<const uint32_t*>(data + stride + 9 * 4), wide[19]);
		//A target whose color gets new storage: drawn at the new size, with depth
		gpu.SetTextureImage(resized, 16, 16, nullptr);
		Target resizedTarget = gpu.CreateTarget(resized, true);
		gpu.SetTextureImage(resized, 64, 32, nullptr);
		gpu.BindTarget(resizedTarget, true);
		View(64, 32);
		gpu.ClearColor(Rgba(1, 1, 1, 1));
		gpu.ClearDepth(0.5f);
		std::vector<BATCH_VERTEX> v;
		Quad(v, 40, 16, 64, 32, Rgba(0, 0xFF, 0, 0x80), 0.6f);
		DRAW_STATE state;
		state.depth.test = true;
		state.depth.func = Compare::GreaterEqual;
		state.depth.write = true;
		draw(state, v);
		test.Check("target after SetTextureImage 64x32, depth", pixel(resizedTarget, 60, 30), Rgba(0, 0xFF, 0, 0xFF));
		test.Check("target after SetTextureImage, cleared", pixel(resizedTarget, 2, 2), Rgba(1, 1, 1, 1));
		gpu.DestroyTarget(resizedTarget);
		gpu.DestroyTexture(resized);
	}

	//---- A 64x64 target with depth: clears, batches
	Texture colorTexture = gpu.CreateTexture(64, 64, TextureFormat::Rgba8, nullptr);
	Target target = gpu.CreateTarget(colorTexture, true);
	test.CheckTrue("CreateTarget/TargetColor", target && (gpu.TargetColor(target) == colorTexture));
	gpu.BindTarget(target, true);
	View(64, 64);
	gpu.ClearColor(CLEAR);
	gpu.ClearDepth(0.0f);
	test.Check("ClearColor", pixel(target, 32, 32), CLEAR);
	{
		DRAW_STATE state;
		std::vector<BATCH_VERTEX> v;
		Quad(v, 8, 8, 24, 24, RED);
		draw(state, v);
		test.Check("untextured quad inside", pixel(target, 10, 10), Rgba(255, 0, 0, 255));
		test.Check("untextured quad edge (23,23)", pixel(target, 23, 23), Rgba(255, 0, 0, 255));
		test.Check("untextured quad outside (24,24)", pixel(target, 24, 24), CLEAR);
	}
	//Texture functions and alpha sources (texture 2x2, one texel color)
	{
		uint32_t texels[4];
		for(auto& t : texels) t = Rgba(0x80, 0x40, 0x20, 0x40);
		Texture texture = gpu.CreateTexture(2, 2, TextureFormat::Rgba8, texels);
		struct CASE
		{
			const char* name;
			bool textured, decal, tcc, doubled, fix;
			float fixValue;
			uint32_t vertex, expected;
		};
		const CASE cases[] = {
		    {"modulate, vertex alpha", true, false, false, false, false, 0, Rgba(0x80, 0x80, 0x80, 0x40), Rgba(0x80, 0x40, 0x20, 0x80)},
		    {"modulate x0.5 color", true, false, false, false, false, 0, Rgba(0x40, 0x40, 0x40, 0x80), Rgba(0x40, 0x20, 0x10, 0xFF)},
		    {"decal, TCC (x2)", true, true, true, false, false, 0, Rgba(0, 0, 0, 0), Rgba(0x80, 0x40, 0x20, 0x80)},
		    {"modulate, TCC (texture*vertex x4)", true, false, true, false, false, 0, Rgba(0x80, 0x80, 0x80, 0x40), Rgba(0x80, 0x40, 0x20, 0x40)},
		    {"modulate, TCC doubled (x2)", true, false, true, true, false, 0, Rgba(0x80, 0x80, 0x80, 0x80), Rgba(0x80, 0x40, 0x20, 0x40)},
		    {"decal, TCC doubled (x1)", true, true, true, true, false, 0, Rgba(0, 0, 0, 0), Rgba(0x80, 0x40, 0x20, 0x40)},
		    {"untextured, fix alpha 0.25", false, false, false, false, true, 0.25f, Rgba(0x20, 0x40, 0x60, 0x80), Rgba(0x20, 0x40, 0x60, 0x40)},
		    {"modulate, TCC, fix alpha wins 0.5", true, false, true, false, true, 0.5f, Rgba(0x80, 0x80, 0x80, 0x10), Rgba(0x80, 0x40, 0x20, 0x80)},
		};
		int32_t x = 0;
		for(const auto& c : cases)
		{
			DRAW_STATE state;
			state.textured = c.textured;
			state.decal = c.decal;
			state.textureAlpha = c.tcc;
			state.textureAlphaDoubled = c.doubled;
			state.fixAlpha = c.fix;
			state.fixValue = c.fixValue;
			state.texture = texture;
			std::vector<BATCH_VERTEX> v;
			Quad(v, static_cast<float>(x), 32, static_cast<float>(x + 8), 40, c.vertex);
			draw(state, v);
			std::snprintf(what, sizeof(what), "batch %s", c.name);
			test.Check(what, pixel(target, x + 4, 36), c.expected, 1);
			x += 8;
		}
		//Linear filter halfway between two texels, repeat wrap
		uint32_t ramp[4] = {Rgba(0, 0, 0, 255), Rgba(200, 0, 0, 255), Rgba(0, 0, 0, 255), Rgba(200, 0, 0, 255)};
		Texture rampTexture = gpu.CreateTexture(2, 2, TextureFormat::Rgba8, ramp);
		DRAW_STATE state;
		state.textured = state.decal = state.textureAlpha = state.textureAlphaDoubled = true;
		state.texture = rampTexture;
		std::vector<BATCH_VERTEX> v;
		//s = 0.5 everywhere (between texel centres 0.25 and 0.75): (0 + 200) / 2
		Quad(v, 48, 48, 50, 50, RED, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f);
		state.sampler.filter = Filter::Linear;
		draw(state, v);
		test.Check("linear filter", pixel(target, 49, 49), Rgba(100, 0, 0, 255), 2);
		v.clear();
		Quad(v, 52, 48, 54, 50, RED, 0.5f, 1.25f, 0.5f, 1.25f, 0.5f);
		state.sampler.filter = Filter::Nearest;
		state.sampler.wrapS = Wrap::Repeat;
		draw(state, v);
		test.Check("repeat wrap s 1.25 (nearest: texel 0; clamp would give texel 1)", pixel(target, 53, 49), Rgba(0, 0, 0, 255));
		gpu.DestroyTexture(rampTexture);
		gpu.DestroyTexture(texture);
	}
	//Fog, alpha test, blending, color mask
	{
		DRAW_STATE state;
		state.fog = true;
		state.fogColor = 0x0000FF00;
		std::vector<BATCH_VERTEX> v;
		Quad(v, 0, 0, 4, 4, RED, 0.5f, 0, 0, 1, 1, 0.5f / 256.0f); //fully fogged
		Quad(v, 4, 0, 8, 4, RED, 0.5f, 0, 0, 1, 1, 255.5f / 256.0f); //clear
		draw(state, v);
		test.Check("fog full", pixel(target, 1, 1), Rgba(0, 255, 0, 255));
		test.Check("fog none", pixel(target, 5, 1), Rgba(255, 0, 0, 255));

		DRAW_STATE alpha;
		alpha.alphaTest.enabled = true;
		alpha.alphaTest.func = Compare::Greater;
		alpha.alphaTest.reference = 0.5f;
		v.clear();
		Quad(v, 56, 0, 60, 4, Rgba(255, 255, 0, 0x20)); //a 0.25: fails
		Quad(v, 60, 0, 64, 4, Rgba(255, 255, 0, 0x60)); //a 0.75: passes
		draw(alpha, v);
		test.Check("alpha test Greater fails", pixel(target, 57, 1), CLEAR);
		test.Check("alpha test Greater passes", pixel(target, 61, 1), Rgba(255, 255, 0, 0xC0), 1);
		alpha.alphaTest.func = Compare::Equal;
		alpha.alphaTest.reference = 0x40 * 2 / 255.0f;
		v.clear();
		Quad(v, 56, 4, 60, 8, Rgba(255, 0, 255, 0x40));
		Quad(v, 60, 4, 64, 8, Rgba(255, 0, 255, 0x41));
		draw(alpha, v);
		test.Check("alpha test Equal passes", pixel(target, 57, 5), Rgba(255, 0, 255, 0x80), 1);
		test.Check("alpha test Equal fails", pixel(target, 61, 5), CLEAR);

		DRAW_STATE blend;
		blend.blend.enabled = true;
		blend.blend.colorSrc = BlendFactor::SrcAlpha;
		blend.blend.colorDst = BlendFactor::OneMinusSrcAlpha;
		blend.blend.alphaSrc = BlendFactor::One;
		blend.blend.alphaDst = BlendFactor::Zero;
		v.clear();
		Quad(v, 40, 0, 44, 4, Rgba(255, 0, 0, 0x40)); //a 0.5
		draw(blend, v);
		test.Check("blend src alpha", pixel(target, 41, 1), Rgba((255 + 0x10) / 2, 0x20 / 2, 0x30 / 2, 0x80), 2);
		blend.blend.colorOp = BlendOp::ReverseSubtract; //dst - src
		blend.blend.colorSrc = BlendFactor::One;
		blend.blend.colorDst = BlendFactor::One;
		v.clear();
		Quad(v, 44, 0, 48, 4, Rgba(0x08, 0x08, 0x08, 0x80));
		draw(blend, v);
		test.Check("blend reverse subtract", pixel(target, 45, 1), Rgba(0x08, 0x18, 0x28, 0xFF), 1);

		DRAW_STATE mask;
		mask.colorMask[0] = mask.colorMask[2] = mask.colorMask[3] = false;
		v.clear();
		Quad(v, 48, 0, 52, 4, Rgba(255, 255, 255, 0x80));
		draw(mask, v);
		test.Check("color mask green only", pixel(target, 49, 1), Rgba(0x10, 255, 0x30, 0xFF));
	}
	//Scissor (5,40)-(10,43), not tile aligned: region clip alone, then with the shader's discard
	{
		for(int pass = 0; pass < 2; pass++)
		{
			gpu.m_regionClipExact = (pass == 0);
			gpu.ClearColor(CLEAR);
			DRAW_STATE state;
			state.scissor = true;
			state.scissorX = 5;
			state.scissorY = 40;
			state.scissorWidth = 5;
			state.scissorHeight = 3;
			std::vector<BATCH_VERTEX> v;
			Quad(v, 0, 32, 32, 64, Rgba(0, 0, 255, 0x80));
			draw(state, v);
			uint32_t inside = pixel(target, 5, 40), inside2 = pixel(target, 9, 42), left = pixel(target, 4, 41), right = pixel(target, 10, 41),
			         above = pixel(target, 6, 39), below = pixel(target, 6, 43);
			bool exact = (inside == Rgba(0, 0, 255, 255)) && (inside2 == inside) && (left == CLEAR) && (right == CLEAR) && (above == CLEAR) && (below == CLEAR);
			std::snprintf(what, sizeof(what), " (inside %08X %08X, left %08X right %08X above %08X below %08X)", inside, inside2, left, right, above, below);
			if(pass == 0)
				test.Note("info region clip alone exact: %s%s\n", exact ? "yes" : "no", what);
			else
				test.CheckTrue("scissor with discard exact", exact, what);
		}
		gpu.m_regionClipExact = false;
	}
	//Depth: GEQUAL as the PS2, kept across scenes with loadDepth, a read-back in the middle
	{
		gpu.ClearColor(CLEAR);
		gpu.ClearDepth(0.5f);
		DRAW_STATE state;
		state.depth.test = true;
		state.depth.func = Compare::GreaterEqual;
		state.depth.write = true;
		std::vector<BATCH_VERTEX> v;
		Quad(v, 0, 0, 16, 16, Rgba(255, 0, 0, 0x80), 0.4f); //fails against 0.5
		Quad(v, 16, 0, 32, 16, Rgba(0, 255, 0, 0x80), 0.6f); //passes, writes 0.6
		draw(state, v);
		test.Check("depth GEQUAL 0.4 vs clear 0.5 fails", pixel(target, 4, 4), CLEAR);
		test.Check("depth GEQUAL 0.6 passes", pixel(target, 20, 4), Rgba(0, 255, 0, 255));
		//The read-back ended the scene: the next draw resumes it, depth loaded
		v.clear();
		Quad(v, 16, 0, 32, 16, Rgba(0, 0, 255, 0x80), 0.55f); //0.55 < 0.6: fails if the depth came back
		draw(state, v);
		test.Check("depth kept after a read-back (scene resumed)", pixel(target, 20, 4), Rgba(0, 255, 0, 255));
		//Read, draw over the same pixels, read again: the second read must not see the first (cached target memory)
		for(uint32_t round = 0; round < 3; round++)
		{
			const uint32_t colors[3] = {Rgba(200, 0, 0, 0x80), Rgba(0, 0, 200, 0x80), Rgba(0, 200, 0, 0x80)};
			v.clear();
			Quad(v, 40, 8, 48, 16, colors[round]);
			draw(DRAW_STATE(), v);
			uint32_t row[64];
			gpu.ReadPixels(target, 0, 12, 64, 1, row);
			uint32_t expected = (colors[round] & 0x00FFFFFF) | 0xFF000000;
			std::snprintf(what, sizeof(what), "read after drawing over a read row, round %u", round);
			test.Check(what, row[44], expected);
		}
		//Another target in between, then back with loadDepth
		Texture otherColor = gpu.CreateTexture(32, 32, TextureFormat::Rgba8, nullptr);
		Target other = gpu.CreateTarget(otherColor, false);
		gpu.BindTarget(other, false);
		View(32, 32);
		gpu.ClearColor(Rgba(9, 9, 9, 9));
		gpu.BindTarget(target, true);
		View(64, 64);
		v.clear();
		Quad(v, 16, 0, 24, 16, Rgba(255, 0, 255, 0x80), 0.58f); //fails against the stored 0.6
		Quad(v, 24, 0, 32, 16, Rgba(255, 255, 255, 0x80), 0.62f); //passes
		draw(state, v);
		test.Check("BindTarget loadDepth: 0.58 vs stored 0.6 fails", pixel(target, 20, 4), Rgba(0, 255, 0, 255));
		test.Check("BindTarget loadDepth: 0.62 passes", pixel(target, 28, 4), Rgba(255, 255, 255, 255));
		test.Check("other target cleared", pixel(other, 3, 3), Rgba(9, 9, 9, 9));
		//Without loadDepth the target has no depth in use (Gpu.h): a depth-tested draw just draws, and the stored
		//depth is left as it was (no store)
		gpu.BindTarget(other, false);
		gpu.ClearColor(Rgba(9, 9, 9, 9));
		gpu.BindTarget(target, false);
		v.clear();
		Quad(v, 32, 0, 40, 8, Rgba(255, 255, 255, 0x80), 0.1f);
		Quad(v, 16, 0, 24, 16, Rgba(0, 255, 255, 0x80), 0.1f); //depth write ignored: 0.6 stays stored here
		draw(state, v);
		test.Check("BindTarget without loadDepth: no depth test", pixel(target, 34, 4), Rgba(255, 255, 255, 255));
		gpu.BindTarget(other, false);
		gpu.ClearColor(Rgba(9, 9, 9, 9));
		gpu.BindTarget(target, true);
		v.clear();
		Quad(v, 16, 0, 24, 16, Rgba(255, 0, 255, 0x80), 0.58f);
		draw(state, v);
		test.Check("depth stored before kept through a binding without loadDepth", pixel(target, 20, 4), Rgba(0, 255, 255, 255));
		//ClearDepth before the scene's first draw: the scene starts at that depth (no load)
		gpu.BindTarget(other, false);
		gpu.ClearColor(Rgba(9, 9, 9, 9));
		gpu.BindTarget(target, true);
		gpu.ClearDepth(0.7f);
		v.clear();
		Quad(v, 40, 0, 48, 8, Rgba(255, 0, 0, 0x80), 0.65f);
		Quad(v, 48, 0, 56, 8, Rgba(0, 0, 255, 0x80), 0.75f);
		draw(state, v);
		test.Check("ClearDepth first in a scene: 0.65 vs 0.7 fails", pixel(target, 44, 4), CLEAR);
		test.Check("ClearDepth first in a scene: 0.75 passes", pixel(target, 52, 4), Rgba(0, 0, 255, 255));
		//A ClearDepth with no draw after it, then another target: the cleared depth is stored all the same
		gpu.BindTarget(target, true);
		gpu.ClearDepth(0.3f);
		gpu.BindTarget(other, false);
		gpu.ClearColor(Rgba(9, 9, 9, 9));
		gpu.BindTarget(target, true);
		v.clear();
		Quad(v, 56, 8, 60, 16, Rgba(255, 0, 0, 0x80), 0.25f);
		Quad(v, 60, 8, 64, 16, Rgba(0, 0, 255, 0x80), 0.35f);
		draw(state, v);
		test.Check("ClearDepth alone, stored for the next binding: 0.25 vs 0.3 fails", pixel(target, 57, 12), CLEAR);
		test.Check("ClearDepth alone, stored for the next binding: 0.35 passes", pixel(target, 61, 12), Rgba(0, 0, 255, 255));
		//Depth test off, depth write: ignored as GL (no test, no write)
		gpu.BindTarget(target, true);
		gpu.DestroyTarget(other);
		gpu.DestroyTexture(otherColor);
	}
	//Primitives
	{
		gpu.ClearColor(CLEAR);
		DRAW_STATE state;
		auto vertex = [](float x, float y, uint32_t rgba) {
			BATCH_VERTEX v = {};
			v.x = ToClipX(x);
			v.y = ToClipY(y);
			v.z = 0.0f;
			v.w = 1;
			v.r = rgba & 0xFF;
			v.g = (rgba >> 8) & 0xFF;
			v.b = (rgba >> 16) & 0xFF;
			v.a = rgba >> 24;
			v.fogS = 1;
			return v;
		};
		const uint32_t WHITE = Rgba(255, 255, 255, 0x80);
		draw(state, {vertex(40.5f, 40.5f, WHITE)}, Primitive::Points);
		std::snprintf(what, sizeof(what), " (40,40) %08X, (41,40) %08X, (39,40) %08X, (40,41) %08X", pixel(target, 40, 40), pixel(target, 41, 40),
		              pixel(target, 39, 40), pixel(target, 40, 41));
		test.CheckTrue("point at (40,40)", pixel(target, 40, 40) == Rgba(255, 255, 255, 255), what);
		draw(state, {vertex(2, 50.5f, WHITE), vertex(30, 50.5f, WHITE)}, Primitive::Lines);
		std::snprintf(what, sizeof(what), " (10,50) %08X, (10,49) %08X, (10,51) %08X", pixel(target, 10, 50), pixel(target, 10, 49), pixel(target, 10, 51));
		test.CheckTrue("line on row 50", pixel(target, 10, 50) == Rgba(255, 255, 255, 255), what);
		draw(state, {vertex(2, 54.5f, WHITE), vertex(30, 54.5f, WHITE), vertex(30, 62.5f, WHITE)}, Primitive::LineStrip);
		test.CheckTrue("line strip segment 1", pixel(target, 10, 54) == Rgba(255, 255, 255, 255));
		std::snprintf(what, sizeof(what), " (30,58) %08X (29,58) %08X", pixel(target, 30, 58), pixel(target, 29, 58));
		test.CheckTrue("line strip segment 2", (pixel(target, 30, 58) == Rgba(255, 255, 255, 255)) || (pixel(target, 29, 58) == Rgba(255, 255, 255, 255)), what);
		const uint32_t GREEN = Rgba(0, 255, 0, 0x80), BLUE = Rgba(0, 0, 255, 0x80);
		draw(state, {vertex(40, 48, GREEN), vertex(48, 48, GREEN), vertex(40, 56, GREEN), vertex(48, 56, GREEN)}, Primitive::TriangleStrip);
		test.Check("triangle strip", pixel(target, 46, 54), Rgba(0, 255, 0, 255));
		draw(state, {vertex(52, 48, BLUE), vertex(60, 48, BLUE), vertex(60, 56, BLUE), vertex(52, 56, BLUE)}, Primitive::TriangleFan);
		test.Check("triangle fan", pixel(target, 53, 54), Rgba(0, 0, 255, 255));
		//Indices from client memory with a base vertex
		std::vector<BATCH_VERTEX> v;
		Quad(v, 0, 0, 1, 1, RED); //skipped by baseVertex
		v.resize(2);
		v.push_back(vertex(40, 58, BLUE));
		v.push_back(vertex(48, 58, BLUE));
		v.push_back(vertex(40, 64, BLUE));
		v.push_back(vertex(48, 64, BLUE));
		const uint16_t indices[6] = {0, 1, 2, 1, 3, 2};
		VERTICES iv;
		iv.cpu = v.data();
		iv.baseVertex = 2;
		iv.count = 4;
		iv.indexType = IndexType::U16;
		iv.indices = indices;
		iv.indexCount = 6;
		gpu.DrawBatch(state, Primitive::Triangles, iv);
		test.Check("indexed with base vertex", pixel(target, 44, 61), Rgba(0, 0, 255, 255));
	}
	//Buffers and transient memory
	{
		gpu.ClearColor(CLEAR);
		Buffer vertexBuffer = gpu.CreateBuffer(64 * sizeof(BATCH_VERTEX));
		Buffer indexBuffer = gpu.CreateBuffer(64);
		std::vector<BATCH_VERTEX> v;
		Quad(v, 0, 0, 16, 16, Rgba(0x30, 0x60, 0x90, 0x80));
		auto mapped = static_cast<BATCH_VERTEX*>(gpu.MapBuffer(vertexBuffer));
		auto mappedIndices = static_cast<uint16_t*>(gpu.MapBuffer(indexBuffer));
		test.CheckTrue("CreateBuffer/MapBuffer", mapped && mappedIndices);
		if(mapped && mappedIndices)
		{
			std::memcpy(mapped + 10, v.data(), v.size() * sizeof(BATCH_VERTEX));
			for(uint16_t n = 0; n < 6; n++) mappedIndices[4 + n] = n;
			gpu.UnmapBuffer(vertexBuffer);
			gpu.UnmapBuffer(indexBuffer);
			VERTICES bv;
			bv.buffer = vertexBuffer;
			bv.bufferOffset = 0;
			bv.baseVertex = 10;
			bv.count = 6;
			bv.indexType = IndexType::U16;
			bv.indexBuffer = indexBuffer;
			bv.indexOffset = 8;
			bv.indexCount = 6;
			gpu.DrawBatch(DRAW_STATE(), Primitive::Triangles, bv);
			test.Check("buffer vertices and indices", pixel(target, 8, 8), Rgba(0x30, 0x60, 0x90, 0xFF));
			//Map again after the draw: waits for the GPU, then rewrite and draw elsewhere
			mapped = static_cast<BATCH_VERTEX*>(gpu.MapBuffer(vertexBuffer));
			v.clear();
			Quad(v, 16, 0, 32, 16, Rgba(0x90, 0x60, 0x30, 0x80));
			std::memcpy(mapped + 10, v.data(), v.size() * sizeof(BATCH_VERTEX));
			gpu.UnmapBuffer(vertexBuffer);
			gpu.DrawBatch(DRAW_STATE(), Primitive::Triangles, bv);
			test.Check("buffer rewritten", pixel(target, 20, 8), Rgba(0x90, 0x60, 0x30, 0xFF));
			test.Check("buffer first draw kept", pixel(target, 8, 8), Rgba(0x30, 0x60, 0x90, 0xFF));
		}
		gpu.DestroyBuffer(vertexBuffer);
		gpu.DestroyBuffer(indexBuffer);
		TRANSIENT transient = gpu.AllocTransient(6 * sizeof(BATCH_VERTEX));
		test.CheckTrue("AllocTransient", transient.cpu != nullptr);
		if(transient.cpu)
		{
			v.clear();
			Quad(v, 32, 0, 48, 16, Rgba(0x11, 0x22, 0x33, 0x80));
			std::memcpy(transient.cpu, v.data(), v.size() * sizeof(BATCH_VERTEX));
			VERTICES tv;
			tv.transient = transient;
			tv.count = 6;
			gpu.DrawBatch(DRAW_STATE(), Primitive::Triangles, tv);
			test.Check("transient vertices", pixel(target, 40, 8), Rgba(0x11, 0x22, 0x33, 0xFF));
		}
	}
	//Copies and read-backs: CopyTargetToTexture into a plain texture (own scene) and into the bound target (same scene)
	{
		std::vector<uint32_t> zeros(32 * 32, 0);
		Texture copy = gpu.CreateTexture(32, 32, TextureFormat::Rgba8, zeros.data());
		gpu.CopyTargetToTexture(target, 30, 2, copy, 1, 1, 12, 10); //(40,8) -> (11,7)
		uint32_t stride = 0;
		auto data = static_cast<const uint8_t*>(gpu.TextureData(copy, stride));
		test.Check("CopyTargetToTexture", data ? *reinterpret_cast<const uint32_t*>(data + 7 * stride + 11 * 4) : 0, Rgba(0x11, 0x22, 0x33, 0xFF));
		test.Check("CopyTargetToTexture outside", data ? *reinterpret_cast<const uint32_t*>(data + 0 * stride + 0 * 4) : 1, 0);
		//Into the bound target's own texture from another target
		Texture sourceColor = gpu.CreateTexture(16, 16, TextureFormat::Rgba8, nullptr);
		Target source = gpu.CreateTarget(sourceColor, false);
		gpu.BindTarget(source, false);
		View(16, 16);
		gpu.ClearColor(Rgba(0xAA, 0xBB, 0xCC, 0xDD));
		gpu.BindTarget(target, true);
		View(64, 64);
		std::vector<BATCH_VERTEX> v;
		Quad(v, 0, 32, 8, 40, Rgba(1, 2, 3, 0x80));
		draw(DRAW_STATE(), v); //scene open on the target
		gpu.CopyTargetToTexture(source, 0, 0, colorTexture, 50, 50, 4, 4);
		test.Check("CopyTargetToTexture into the open scene", pixel(target, 52, 52), Rgba(0xAA, 0xBB, 0xCC, 0xDD));
		test.Check("draw before the copy kept", pixel(target, 4, 36), Rgba(1, 2, 3, 0xFF));
		//SyncTarget then the texture's memory directly
		draw(DRAW_STATE(), v);
		gpu.SyncTarget(target);
		data = static_cast<const uint8_t*>(gpu.TextureData(colorTexture, stride));
		test.Check("SyncTarget + TextureData", data ? *reinterpret_cast<const uint32_t*>(data + 52 * stride + 52 * 4) : 0, Rgba(0xAA, 0xBB, 0xCC, 0xDD));
		uint32_t block[4 * 3];
		gpu.ReadPixels(target, 50, 50, 4, 3, block);
		test.Check("ReadPixels block", block[2 * 4 + 3], Rgba(0xAA, 0xBB, 0xCC, 0xDD));
		gpu.DestroyTarget(source);
		gpu.DestroyTexture(sourceColor);
		gpu.DestroyTexture(copy);
	}
	//Renderer-written programs: matrix and color uniforms, a sampler, an R8 texture read as rrrr, culling
	{
		gpu.BindTarget(target, false);
		View(64, 64);
		gpu.ClearColor(CLEAR);
		PROGRAM_DESC desc;
		desc.name = "test";
		desc.cgVertex =
		    "void main(float2 aPosition, float2 aTex, float4 aColor, uniform float4x4 uMatrix, uniform float4 uOffset,\n"
		    "	out float4 oPosition : POSITION, out float2 vTex : TEXCOORD0, out float4 vColor : TEXCOORD1)\n"
		    "{\n"
		    "	oPosition = mul(uMatrix, float4(aPosition, 0.5, 1.0)) + uOffset;\n"
		    "	vTex = aTex;\n"
		    "	vColor = aColor;\n"
		    "}\n";
		desc.cgFragment =
		    "float4 main(float2 vTex : TEXCOORD0, float4 vColor : TEXCOORD1, uniform sampler2D uTex, uniform sampler2D uIndex, uniform float4 uColor) : COLOR\n"
		    "{\n"
		    "	return tex2D(uTex, vTex) * vColor * uColor + float4(0.0, 0.0, tex2D(uIndex, vTex).a, 0.0);\n"
		    "}\n";
		desc.attributes[0] = {"aPosition", AttribFormat::F32, 2, 0};
		desc.attributes[1] = {"aTex", AttribFormat::F32, 2, 8};
		desc.attributes[2] = {"aColor", AttribFormat::U8N, 4, 16};
		desc.attributeCount = 3;
		desc.stride = 20;
		desc.uniforms[0] = "uMatrix";
		desc.uniformSizes[0] = 16;
		desc.uniforms[1] = "uOffset";
		desc.uniformSizes[1] = 4;
		desc.uniforms[2] = "uColor";
		desc.uniformSizes[2] = 4;
		desc.uniformCount = 3;
		desc.samplers[0] = "uTex";
		desc.samplers[1] = "uIndex";
		desc.samplerCount = 2;
		t0 = NowUs();
		Program program = gpu.CreateProgram(desc, error);
		test.CheckTrue("CreateProgram", program != 0, error.c_str());
		test.Note("info CreateProgram %llu us\n", static_cast<unsigned long long>(NowUs() - t0));
		if(program)
		{
			//Pixels to NDC by the matrix (rows: Cg's mul(M, v)), offset 0
			float matrix[16] = {2.0f / 64, 0, 0, -1, 0, 2.0f / 64, 0, -1, 0, 0, 1, 0, 0, 0, 0, 1};
			float offset[4] = {0, 0, 0, 0};
			float color[4] = {1, 0.5f, 1, 1};
			gpu.SetUniform(program, 0, matrix, 16);
			gpu.SetUniform(program, 1, offset, 4);
			gpu.SetUniform(program, 2, color, 4);
			uint32_t white[4] = {0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF};
			Texture texture = gpu.CreateTexture(2, 2, TextureFormat::Rgba8, white);
			uint8_t index[4] = {0x40, 0x40, 0x40, 0x40};
			Texture indexTexture = gpu.CreateTexture(2, 2, TextureFormat::R8, index);
			struct V
			{
				float x, y, s, t;
				uint32_t color;
			};
			const uint32_t c = Rgba(0x80, 0x80, 0x00, 0xFF);
			V quad[6] = {{0, 0, 0, 0, c}, {16, 0, 1, 0, c}, {0, 16, 0, 1, c}, {16, 0, 1, 0, c}, {16, 16, 1, 1, c}, {0, 16, 0, 1, c}};
			PIPELINE pipeline;
			pipeline.textures[0] = texture;
			pipeline.textures[1] = indexTexture;
			VERTICES pv;
			pv.cpu = quad;
			pv.count = 6;
			gpu.Draw(program, pipeline, Primitive::Triangles, pv);
			test.Check("program draw (matrix, uniforms, samplers, R8 as rrrr)", pixel(target, 8, 8), Rgba(0x80, 0x40, 0x40, 0xFF), 1);
			//Culling: the quad's triangles are clockwise on screen (y down) = counter-clockwise for GL (y up)
			V moved[6];
			for(int n = 0; n < 6; n++) moved[n] = quad[n], moved[n].x += 20;
			pv.cpu = moved;
			pipeline.cull = true;
			pipeline.cullClockwise = true;
			gpu.Draw(program, pipeline, Primitive::Triangles, pv);
			bool visibleCw = pixel(target, 28, 8) != CLEAR;
			for(int n = 0; n < 6; n++) moved[n].x += 20;
			pipeline.cullClockwise = false;
			gpu.Draw(program, pipeline, Primitive::Triangles, pv);
			bool visibleCcw = pixel(target, 48, 8) != CLEAR;
			test.CheckTrue("cull GL-clockwise keeps a GL-counter-clockwise quad", visibleCw);
			test.CheckTrue("cull GL-counter-clockwise removes it", !visibleCcw);
			gpu.DestroyTexture(texture);
			gpu.DestroyTexture(indexTexture);
			gpu.DestroyProgram(program);
		}
	}
	//The screen: BeginScreen, a draw, read-back, Present
	{
		gpu.BeginScreen(Rgba(0x20, 0x00, 0x40, 0xFF));
		View(960, 544);
		std::vector<BATCH_VERTEX> v;
		Quad(v, 100, 100, 300, 200, Rgba(0x00, 0xC0, 0x00, 0x80));
		draw(DRAW_STATE(), v);
		test.Check("screen clear", pixel(0, 10, 10), Rgba(0x20, 0x00, 0x40, 0xFF));
		test.Check("screen draw", pixel(0, 150, 150), Rgba(0x00, 0xC0, 0x00, 0xFF));
		uint64_t frame = gpu.FrameNumber();
		t0 = NowUs();
		for(int n = 0; n < 60; n++)
		{
			gpu.BeginScreen(Rgba(0x20, 0x00, 0x40, 0xFF));
			View(960, 544);
			v.clear();
			Quad(v, static_cast<float>(100 + n * 8), 100, static_cast<float>(300 + n * 8), 300, Rgba(0x00, 0xC0, 0x00, 0x80));
			draw(DRAW_STATE(), v);
			gpu.Present(true);
		}
		uint64_t elapsed = NowUs() - t0;
		test.CheckTrue("FrameNumber counts Presents", gpu.FrameNumber() == frame + 60);
		test.Note("info 60 frames with vblank wait: %.2f ms a frame\n", elapsed / 60000.0);
	}
	//Draw costs: 2000 batches of 63 vertices (21 triangles) each with its state, into a 512x512 target
	{
		Texture bigColor = gpu.CreateTexture(512, 512, TextureFormat::Rgba8, nullptr);
		Target big = gpu.CreateTarget(bigColor, true);
		uint32_t texels[64];
		for(auto& t : texels) t = 0xFF808080;
		Texture texture = gpu.CreateTexture(8, 8, TextureFormat::Rgba8, texels);
		const uint32_t batches = 2000, perBatch = 63;
		std::vector<BATCH_VERTEX> vertices(batches * perBatch);
		for(uint32_t b = 0; b < batches; b++)
			for(uint32_t n = 0; n < perBatch; n++)
			{
				auto& v = vertices[b * perBatch + n];
				v = {};
				v.x = static_cast<float>((b * 7 + n * 13) % 512) / 256.0f - 1;
				v.y = static_cast<float>((b * 11 + n * 5) % 512) / 256.0f - 1;
				v.z = static_cast<float>(n % 7) / 3.5f - 1;
				v.w = 1;
				v.r = static_cast<uint8_t>(b);
				v.g = static_cast<uint8_t>(n * 3);
				v.b = 0x40;
				v.a = 0x80;
				v.s = static_cast<float>(n & 1);
				v.t = static_cast<float>((n >> 1) & 1);
				v.fogS = 1;
			}
		DRAW_STATE states[4];
		states[1].textured = true;
		states[1].texture = texture;
		states[2].blend.enabled = true;
		states[2].blend.colorSrc = BlendFactor::SrcAlpha;
		states[2].blend.colorDst = BlendFactor::OneMinusSrcAlpha;
		states[3].depth.test = true;
		states[3].depth.func = Compare::GreaterEqual;
		states[3].depth.write = true;
		states[3].alphaTest.enabled = true;
		states[3].alphaTest.func = Compare::Greater;
		states[3].alphaTest.reference = 0.1f;
		gpu.BindTarget(big, true);
		View(512, 512);
		gpu.ClearColor(0);
		gpu.ClearDepth(0);
		//Warm-up: every variant compiled and patched
		for(uint32_t s = 0; s < 4; s++) draw(states[s], std::vector<BATCH_VERTEX>(vertices.begin(), vertices.begin() + perBatch));
		gpu.Finish();
		//Vertices written beforehand into a buffer (mode 3: the API alone)
		Buffer prewritten = gpu.CreateBuffer(static_cast<uint32_t>(vertices.size() * sizeof(BATCH_VERTEX)));
		if(void* mapped = gpu.MapBuffer(prewritten)) std::memcpy(mapped, vertices.data(), vertices.size() * sizeof(BATCH_VERTEX));
		//Copies alone (63 vertices, 2268 bytes): memcpy and NEON into uncached GPU memory, memcpy into cached memory
		for(int kind = 0; kind < 3; kind++)
		{
			Gxm::MEMORY cached;
			if(kind == 2) cached = Gxm::Alloc(Gxm::MemKind::LpddrCached, static_cast<uint32_t>(vertices.size() * sizeof(BATCH_VERTEX)));
			uint64_t begin = NowUs();
			for(uint32_t b = 0; b < batches; b++)
			{
				const void* source = &vertices[(b & 15) * perBatch]; //hot in the cache, as a batch just written
				uint32_t size = perBatch * sizeof(BATCH_VERTEX);
				if(kind == 2)
				{
					if(cached) std::memcpy(static_cast<uint8_t*>(cached.base) + b * size, source, size);
					continue;
				}
				TRANSIENT t = gpu.AllocTransient(size);
				if(!t.cpu) continue;
				if(kind == 0)
					std::memcpy(t.cpu, source, size);
				else
					CopyToGpu(t.cpu, source, size);
			}
			const char* names[] = {"memcpy to uncached", "NEON 64-byte blocks to uncached", "memcpy to cached"};
			test.Note("info copies alone, %s: %.2f us a batch of 63 vertices\n", names[kind], static_cast<double>(NowUs() - begin) / batches);
			Gxm::Free(cached, Gxm::MemKind::LpddrCached);
			gpu.Present(false);
		}
		for(int run = 0; run < 10; run++) //modes 0-4 untimed inside, then again with the stage timers (each read costs ~0.8 us)
		{
			int mode = run % 5;
			gpu.m_profileOn = (run >= 5);
			std::memset(gpu.m_profile, 0, sizeof(gpu.m_profile));
			gpu.BindTarget(big, true);
			uint64_t begin = NowUs();
			for(uint32_t b = 0; b < batches; b++)
			{
				VERTICES v;
				v.count = perBatch;
				if(mode >= 3)
				{
					v.buffer = prewritten;
					v.baseVertex = static_cast<int32_t>(b * perBatch);
				}
				else if(mode == 2)
				{
					v.transient = gpu.AllocTransient(perBatch * sizeof(BATCH_VERTEX));
					if(!v.transient.cpu) break;
					std::memcpy(v.transient.cpu, &vertices[(b & 15) * perBatch], perBatch * sizeof(BATCH_VERTEX));
				}
				else
				{
					v.cpu = &vertices[(b & 15) * perBatch];
				}
				gpu.DrawBatch(states[((mode == 0) || (mode == 4)) ? 0 : (b & 3)], Primitive::Triangles, v);
			}
			uint64_t submitted = NowUs();
			gpu.Finish();
			uint64_t finished = NowUs();
			const char* names[] = {"one state, client vertices (copied)", "4 states alternating, client vertices", "4 states, AllocTransient written in place", "4 states, vertices prewritten in a Buffer",
			                       "one state, vertices prewritten in a Buffer"};
			if(!gpu.m_profileOn) test.Note("info draws (%s): CPU %.2f us a draw (%llu us), GPU done %llu us later\n", names[mode], static_cast<double>(submitted - begin) / batches,
			          static_cast<unsigned long long>(submitted - begin), static_cast<unsigned long long>(finished - submitted));
			if(gpu.m_profileOn) test.Note("info   %s, by stage with timers (us a draw): geometry+scene %.2f, programs+state %.2f, texture+uniforms %.2f, draw calls %.2f\n", names[mode], gpu.m_profile[0] / 2000.0,
			          gpu.m_profile[1] / 2000.0, gpu.m_profile[2] / 2000.0, gpu.m_profile[3] / 2000.0);
			gpu.m_profileOn = false;
			gpu.Present(false);
		}
		gpu.BindTarget(big, true);
		test.Note("info sceGxmSetFragmentProgram alone, programs alternating: %.2f us a call\n", gpu.BenchFragmentSwitch());
		gpu.Finish();
		{
			std::vector<uint32_t> pixels(512 * 512);
			uint64_t begin = NowUs();
			gpu.ReadPixels(big, 0, 0, 512, 512, pixels.data());
			uint64_t whole = NowUs() - begin;
			begin = NowUs();
			for(uint32_t row = 0; row < 64; row++) gpu.ReadPixels(big, 100, row * 8, 300, 1, pixels.data());
			test.Note("info ReadPixels 512x512 (GPU idle): %llu us; 64 reads of 300x1: %llu us\n", static_cast<unsigned long long>(whole),
			          static_cast<unsigned long long>(NowUs() - begin));
		}
		//CPU reads by memory type (1 MB, 128-byte NEON blocks)
		{
			std::vector<uint8_t> out(1024 * 1024);
			const Gxm::MemKind kinds[] = {Gxm::MemKind::Lpddr, Gxm::MemKind::Cdram, Gxm::MemKind::PhyContNc, Gxm::MemKind::LpddrCached};
			const char* names[] = {"LPDDR uncached", "CDRAM", "LPDDR phycont uncached", "LPDDR cached (no sync)"};
			for(uint32_t k = 0; k < 4; k++)
			{
				Gxm::MEMORY memory = Gxm::Alloc(kinds[k], 1024 * 1024);
				if(!memory)
				{
					test.Note("info read %s: no memory\n", names[k]);
					continue;
				}
				std::memset(memory.base, 0x5A, 1024 * 1024);
				//Writes: 16 times the same 64 KB (hot in the cache), as uploads of a batch or texture just made
				uint64_t begin = NowUs();
				for(uint32_t n = 0; n < 16; n++) CopyToGpu(static_cast<uint8_t*>(memory.base) + n * 65536, out.data(), 65536);
				test.Note("info write 1 MB to %s: NEON %llu us\n", names[k], static_cast<unsigned long long>(NowUs() - begin));
				begin = NowUs();
				CopyFromGpu(out.data(), memory.base, 1024 * 1024);
				uint64_t neon = NowUs() - begin;
				begin = NowUs();
				std::memcpy(out.data(), memory.base, 1024 * 1024);
				uint64_t plain = NowUs() - begin;
				//256-byte blocks (d0-d31)
				begin = NowUs();
				{
					const uint8_t* s = static_cast<const uint8_t*>(memory.base);
					uint8_t* d = out.data();
					for(uint32_t i = 0; i < 4096; i++)
						asm volatile("vldm %[s]!, {d0-d15}\n\tvldm %[s]!, {d16-d31}\n\tvstm %[d]!, {d0-d15}\n\tvstm %[d]!, {d16-d31}\n\t"
						             : [s] "+r"(s), [d] "+r"(d)
						             :
						             : "d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8", "d9", "d10", "d11", "d12", "d13", "d14", "d15", "d16", "d17", "d18",
						               "d19", "d20", "d21", "d22", "d23", "d24", "d25", "d26", "d27", "d28", "d29", "d30", "d31", "memory");
				}
				uint64_t wide = NowUs() - begin;
				//32-byte ldm/stm of 8 registers
				begin = NowUs();
				{
					const uint32_t* s = static_cast<const uint32_t*>(memory.base);
					uint32_t* d = reinterpret_cast<uint32_t*>(out.data());
					for(uint32_t i = 0; i < 32768; i++, s += 8, d += 8)
					{
						uint32_t a = s[0], b = s[1], c = s[2], e = s[3], f = s[4], g = s[5], h = s[6], j = s[7];
						d[0] = a, d[1] = b, d[2] = c, d[3] = e, d[4] = f, d[5] = g, d[6] = h, d[7] = j;
					}
				}
				test.Note("info read 1 MB from %s: NEON 128 B %llu us, NEON 256 B %llu us, 32 B words %llu us, memcpy %llu us\n", names[k],
				          static_cast<unsigned long long>(neon), static_cast<unsigned long long>(wide), static_cast<unsigned long long>(NowUs() - begin),
				          static_cast<unsigned long long>(plain));
				Gxm::Free(memory, kinds[k]);
			}
		}
		//Scenes: 80 scenes alternating between two targets of one size (one render target object)
		struct SCENE_CASE
		{
			uint32_t spf;
			bool depth, load;
			uint8_t heap; //target memory: 0 LPDDR, 2 CDRAM
			uint32_t height; //448: 512x448, RE4's frame
			bool clear; //ClearDepth first in each scene (depth stored, not loaded)
		};
		const SCENE_CASE sceneCases[] = {{8, true, false, 2, 448, false}, {8, true, true, 2, 448, false}, {8, true, true, 2, 448, true}, {8, true, true, 0, 448, false}, {8, false, false, 2, 448, false}};
		uint32_t caseIndex = 0;
		for(const auto& sc : sceneCases)
		{
			uint32_t spf = sc.spf;
			gpu.m_scenesPerFrame = spf;
			gpu.m_targetHeap = sc.heap;
			uint32_t height = sc.height;
			uint32_t width = (height == 448) ? 512 : 256 + 8 * caseIndex; //a size of its own: a render target object made with this setting
			caseIndex++;
			Texture colorA = gpu.CreateTexture(width, height, TextureFormat::Rgba8, nullptr), colorB = gpu.CreateTexture(width, height, TextureFormat::Rgba8, nullptr);
			Target a = gpu.CreateTarget(colorA, sc.depth), b = gpu.CreateTarget(colorB, sc.depth);
			gpu.Finish();
			uint64_t begin = NowUs();
			for(uint32_t n = 0; n < 40; n++)
			{
				for(Target t : {a, b})
				{
					gpu.BindTarget(t, sc.load);
					if(sc.clear) gpu.ClearDepth(0);
					View(width, height);
					std::vector<BATCH_VERTEX> v;
					Quad(v, 0, 0, static_cast<float>(width), static_cast<float>(height), Rgba(n, 0, 0, 0x80));
					draw(DRAW_STATE(), v);
				}
			}
			gpu.BindTarget(0, false);
			uint64_t submitted = NowUs();
			gpu.Finish();
			test.Note("info 80 scenes %ux%u (one render target object), scenesPerFrame %u, depth target %d, bound with loadDepth %d, ClearDepth first %d, %s: CPU %llu us, GPU done %llu us later\n", width, height, spf,
			          sc.depth ? 1 : 0, sc.load ? 1 : 0, sc.clear ? 1 : 0, sc.heap ? "CDRAM" : "LPDDR",
			          static_cast<unsigned long long>(submitted - begin), static_cast<unsigned long long>(NowUs() - submitted));
			gpu.DestroyTarget(a);
			gpu.DestroyTarget(b);
			gpu.DestroyTexture(colorA);
			gpu.DestroyTexture(colorB);
		}
		//RE4's feedback copies: 16 strips of a 512x448 target with depth, each drawn, copied to a texture and sampled
		//back; the copy as CopyTargetToTexture (whole-texture scene, sub-surface scene) or as the renderer's
		//BindTarget + quad into a feedback target
		{
			Texture mainColor = gpu.CreateTexture(512, 448, TextureFormat::Rgba8, nullptr), feedback = gpu.CreateTexture(512, 448, TextureFormat::Rgba8, nullptr);
			Target main = gpu.CreateTarget(mainColor, true), feedbackTarget = gpu.CreateTarget(feedback, false);
			//Mode 3 (test plan C4b): the 16 strips drawn, one copy of their combined area, then the 16 samples
			//(what batching the copies would do when no strip reads another strip's output)
			const char* names[] = {"CopyTargetToTexture, whole-texture scene", "CopyTargetToTexture, sub-surface scene", "BindTarget + quad (renderer)",
			                       "batched: 16 strips, one copy, 16 samples"};
			for(int mode = 0; mode < 4; mode++)
			{
				gpu.m_copySubSurface = (mode == 1);
				gpu.BindTarget(main, true);
				View(512, 448);
				gpu.ClearColor(0);
				gpu.ClearDepth(0);
				gpu.Finish();
				uint64_t begin = NowUs();
				for(int frame = 0; frame < 4; frame++)
				{
					if(mode == 3)
					{
						for(uint32_t strip = 0; strip < 16; strip++)
						{
							std::vector<BATCH_VERTEX> v;
							Quad(v, 0, static_cast<float>(strip * 28), 512, static_cast<float>(strip * 28 + 28), Rgba(strip * 8, 0x40, 0, 0x80));
							draw(DRAW_STATE(), v);
						}
						gpu.CopyTargetToTexture(main, 0, 0, feedback, 0, 0, 512, 16 * 28);
						for(uint32_t strip = 0; strip < 16; strip++)
						{
							uint32_t y = strip * 28;
							DRAW_STATE sample;
							sample.textured = sample.decal = sample.textureAlpha = sample.textureAlphaDoubled = true;
							sample.texture = feedback;
							std::vector<BATCH_VERTEX> v;
							Quad(v, 0, static_cast<float>(y), 64, static_cast<float>(y + 28), 0xFFFFFFFF, 0.5f, 0, y / 448.0f, 0.125f, (y + 28) / 448.0f);
							draw(sample, v);
						}
						continue;
					}
					for(uint32_t strip = 0; strip < 16; strip++)
					{
						uint32_t y = strip * 28;
						std::vector<BATCH_VERTEX> v;
						Quad(v, 0, static_cast<float>(y), 512, static_cast<float>(y + 28), Rgba(strip * 8, 0x40, 0, 0x80));
						draw(DRAW_STATE(), v);
						if(mode < 2)
						{
							gpu.CopyTargetToTexture(main, 0, y, feedback, 0, y, 512, 28);
						}
						else
						{
							gpu.BindTarget(feedbackTarget, false);
							View(512, 448);
							DRAW_STATE copy;
							copy.textured = copy.decal = copy.textureAlpha = copy.textureAlphaDoubled = true;
							copy.texture = mainColor;
							v.clear();
							Quad(v, 0, static_cast<float>(y), 512, static_cast<float>(y + 28), 0xFFFFFFFF, 0.5f, 0, y / 448.0f, 1, (y + 28) / 448.0f);
							draw(copy, v);
							gpu.BindTarget(main, true);
							View(512, 448);
						}
						DRAW_STATE sample;
						sample.textured = sample.decal = sample.textureAlpha = sample.textureAlphaDoubled = true;
						sample.texture = feedback;
						v.clear();
						Quad(v, 0, static_cast<float>(y), 64, static_cast<float>(y + 28), 0xFFFFFFFF, 0.5f, 0, y / 448.0f, 0.125f, (y + 28) / 448.0f);
						draw(sample, v);
					}
				}
				gpu.BindTarget(0, false);
				uint64_t submitted = NowUs();
				gpu.Finish();
				uint64_t finished = NowUs();
				test.Note("info 4 frames of 16 feedback strips (512x448), %s: CPU %.2f ms a frame, GPU done %.2f ms later in all\n", names[mode],
				          (submitted - begin) / 4000.0, (finished - submitted) / 1000.0);
				//The copy is right: strip 5's color in the texture
				uint32_t stride = 0;
				auto data = static_cast<const uint8_t*>(gpu.TextureData(feedback, stride));
				std::snprintf(what, sizeof(what), "feedback strip copied, %s", names[mode]);
				test.Check(what, data ? *reinterpret_cast<const uint32_t*>(data + (5 * 28 + 3) * stride + 200 * 4) : 0, Rgba(5 * 8, 0x40, 0, 0xFF));
				//Clear the texture's strip for the next mode
				std::vector<uint32_t> zero(512 * 28, 0);
				gpu.UpdateTexture(feedback, 0, 5 * 28, 512, 28, zero.data(), 0);
				gpu.BindTarget(main, true);
			}
			gpu.m_copySubSurface = true;
			gpu.DestroyTarget(main);
			gpu.DestroyTarget(feedbackTarget);
			gpu.DestroyTexture(mainColor);
			gpu.DestroyTexture(feedback);
		}
		//Texture sampling, linear against swizzled: 100 full-target draws on 512x512 sampling a 256x256 texture
		//rotated and minified (as world geometry samples)
		{
			Texture color = gpu.CreateTexture(512, 512, TextureFormat::Rgba8, nullptr);
			Target t = gpu.CreateTarget(color, false);
			std::vector<uint32_t> texels(256 * 256);
			for(uint32_t n = 0; n < texels.size(); n++) texels[n] = n * 2654435761u;
			for(int swizzled = 0; swizzled < 2; swizzled++)
			{
				for(int scale = 1; scale <= 4; scale *= 4)
				{
					Texture texture = gpu.CreateTexture(256, 256, TextureFormat::Rgba8, texels.data());
					DRAW_STATE state;
					state.textured = true;
					state.texture = texture;
					state.sampler.wrapS = state.sampler.wrapT = Wrap::Repeat;
					state.blend.enabled = true; //every layer shaded (opaque layers are hidden-surface removed)
					state.blend.colorSrc = BlendFactor::SrcAlpha;
					state.blend.colorDst = BlendFactor::OneMinusSrcAlpha;
					if(swizzled) gpu.ForceSwizzled(texture);
					gpu.BindTarget(t, false);
					View(512, 512);
					gpu.Finish();
					uint64_t begin = NowUs();
					for(uint32_t n = 0; n < 100; n++)
					{
						//A quad whose texture coordinates are rotated 30 degrees and scaled (2: one texel a pixel; 8: minified 4x)
						float c = 0.866f * scale * 2, s = 0.5f * scale * 2;
						std::vector<BATCH_VERTEX> v;
						Quad(v, 0, 0, 512, 512, Rgba(0x80, 0x80, 0x80, 0x80));
						for(auto& vertex : v)
						{
							float u = (vertex.x + 1) / 2, w = (vertex.y + 1) / 2;
							vertex.s = u * c - w * s + n * 0.01f;
							vertex.t = u * s + w * c;
						}
						draw(state, v);
					}
					gpu.BindTarget(0, false);
					uint64_t submitted = NowUs();
					gpu.Finish();
					test.Note("info 100 draws 512x512 sampling 256x256 %s, %s: GPU %.2f ms in all\n", swizzled ? "swizzled" : "linear",
					          (scale == 1) ? "about one texel a pixel" : "minified 4x", (NowUs() - begin) / 1000.0);
					(void)submitted;
					gpu.DestroyTexture(texture);
				}
			}
			//Shader precision: the same modulate (texture * color * 2, saturated, alpha blended) in float and in half
			const char* vertexCg =
			    "void main(float2 aPosition, float2 aTex, float4 aColor, out float4 oPosition : POSITION, out float2 vTex : TEXCOORD0, out float4 vColor : TEXCOORD1)\n"
			    "{\n"
			    "	oPosition = float4(aPosition, 0.5, 1.0);\n"
			    "	vTex = aTex;\n"
			    "	vColor = aColor;\n"
			    "}\n";
			const char* fragments[] = {
			    "float4 main(float2 vTex : TEXCOORD0, float4 vColor : TEXCOORD1, uniform sampler2D uTex) : COLOR\n"
			    "{\n"
			    "	float4 t = tex2D(uTex, vTex);\n"
			    "	return float4(min(t.rgb * vColor.rgb * 2.0, 1.0), min(vColor.a * 2.0, 1.0));\n"
			    "}\n",
			    "half4 main(half2 vTex : TEXCOORD0, half4 vColor : TEXCOORD1, uniform sampler2D uTex) : COLOR\n"
			    "{\n"
			    "	half4 t = (half4)tex2D(uTex, vTex);\n"
			    "	return half4(min(t.rgb * vColor.rgb * 2.0h, 1.0h), min(vColor.a * 2.0h, 1.0h));\n"
			    "}\n"};
			Texture texture = gpu.CreateTexture(256, 256, TextureFormat::Rgba8, texels.data());
			for(int precision = 0; precision < 2; precision++)
			{
				PROGRAM_DESC desc;
				desc.name = precision ? "half" : "float";
				desc.cgVertex = vertexCg;
				desc.cgFragment = fragments[precision];
				desc.attributes[0] = {"aPosition", AttribFormat::F32, 2, 0};
				desc.attributes[1] = {"aTex", AttribFormat::F32, 2, 8};
				desc.attributes[2] = {"aColor", AttribFormat::U8N, 4, 16};
				desc.attributeCount = 3;
				desc.stride = 20;
				desc.samplers[0] = "uTex";
				desc.samplerCount = 1;
				Program program = gpu.CreateProgram(desc, error);
				if(!program)
				{
					test.Note("info %s program: %s\n", desc.name, error.c_str());
					continue;
				}
				struct V
				{
					float x, y, s, t;
					uint32_t color;
				};
				const uint32_t c = Rgba(0x80, 0x80, 0x80, 0x40);
				V quad[6] = {{-1, -1, 0, 0, c}, {1, -1, 1.7f, 1, c}, {-1, 1, -1, 1.7f, c}, {1, -1, 1.7f, 1, c}, {1, 1, 0.7f, 2.7f, c}, {-1, 1, -1, 1.7f, c}};
				PIPELINE pipeline;
				pipeline.blend.enabled = true;
				pipeline.blend.colorSrc = BlendFactor::SrcAlpha;
				pipeline.blend.colorDst = BlendFactor::OneMinusSrcAlpha;
				pipeline.textures[0] = texture;
				pipeline.samplers[0].wrapS = pipeline.samplers[0].wrapT = Wrap::Repeat;
				gpu.BindTarget(t, false);
				View(512, 512);
				gpu.Finish();
				uint64_t begin = NowUs();
				for(uint32_t n = 0; n < 100; n++)
				{
					VERTICES pv;
					pv.cpu = quad;
					pv.count = 6;
					gpu.Draw(program, pipeline, Primitive::Triangles, pv);
				}
				gpu.BindTarget(0, false);
				gpu.Finish();
				test.Note("info 100 blended draws 512x512, modulate shader in %s: GPU %.2f ms in all\n", desc.name, (NowUs() - begin) / 1000.0);
				gpu.DestroyProgram(program);
			}
			gpu.DestroyTexture(texture);
			gpu.DestroyTarget(t);
			gpu.DestroyTexture(color);
		}
		//Discard and hidden-surface removal: 100 opaque full-target layers with depth test (GEQUAL, write), each in
		//front of the last or each behind it, without discard and with a discard never taken (alpha test always passing)
		{
			Texture color = gpu.CreateTexture(512, 512, TextureFormat::Rgba8, nullptr);
			Target t = gpu.CreateTarget(color, true);
			for(int withDiscard = 0; withDiscard < 2; withDiscard++)
			{
				for(int frontToBack = 0; frontToBack < 2; frontToBack++)
				{
					DRAW_STATE state;
					state.depth.test = true;
					state.depth.func = Compare::GreaterEqual;
					state.depth.write = true;
					if(withDiscard)
					{
						state.alphaTest.enabled = true;
						state.alphaTest.func = Compare::GreaterEqual;
						state.alphaTest.reference = 0; //always passes: the discard is never taken
					}
					gpu.BindTarget(t, true);
					View(512, 512);
					gpu.ClearDepth(0);
					gpu.Finish();
					uint64_t begin = NowUs();
					for(uint32_t n = 0; n < 100; n++)
					{
						float z = frontToBack ? (1.0f - n * 0.009f) : (0.05f + n * 0.009f); //GEQUAL: larger is nearer
						std::vector<BATCH_VERTEX> v;
						Quad(v, 0, 0, 512, 512, Rgba(n, 0x40, 0x80, 0x80), z);
						draw(state, v);
					}
					gpu.BindTarget(0, false);
					gpu.Finish();
					test.Note("info 100 opaque layers 512x512, depth test, %s, %s: GPU %.2f ms in all\n", withDiscard ? "discard (never taken)" : "no discard",
					          frontToBack ? "nearest first" : "farthest first", (NowUs() - begin) / 1000.0);
				}
			}
			gpu.DestroyTarget(t);
			gpu.DestroyTexture(color);
		}
		test.Note("info render target refused: %08X with %u scenes a frame\n", gpu.m_firstRenderTargetError, gpu.m_refusedScenesPerFrame);
		gpu.m_scenesPerFrame = 8;
		gpu.m_targetHeap = 2;
		gpu.DestroyBuffer(prewritten);
		gpu.DestroyTarget(big);
		gpu.DestroyTexture(bigColor);
		gpu.DestroyTexture(texture);
	}
	test.CheckTrue("no GXM errors", gpu.m_errors == 0, gpu.Diagnostics().c_str());
	test.Note("info FreeGpuMemory %llu KB\n", static_cast<unsigned long long>(gpu.FreeGpuMemory() / 1024));
	gpu.DestroyTarget(target);
	gpu.DestroyTexture(colorTexture);
	gpu.Finish();
	gpu.Shutdown();
	test.Note("api: %u passed, %u failed\n", test.passed, test.failed);
	return test.report;
}
