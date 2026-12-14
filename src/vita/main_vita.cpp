// VitaPS2 - PlayStation 2 emulator frontend for the PlayStation Vita.
//
// Games (.iso/.cso/.chd/.isz/.cue/.mds/.bin) and homebrew (.elf) are read from
// ux0:data/VitaPS2/games. Configuration, memory cards and logs live in
// ux0:data/VitaPS2.
//
// In game:  SELECT + START  -> pause menu (renderer, speed hacks, display, quit)
//           SELECT + L      -> toggle the performance overlay
//
// Settings are remembered per game in ux0:data/VitaPS2/settings.
//
// Everything is drawn with vitaGL. The GPU GS renderer draws PS2 frames into
// GPU render targets on this (the main) thread; menus and overlays use the
// small Gfx layer on the same context. vitaGL compiles shaders at runtime and
// needs libshacccg.suprx (ur0:data/libshacccg.suprx or ur0:data/external/).

#include "ee/Dmac_Channel.h"
#include "ee/DMAC.h"
#include "ee/COP_VU.h"
#include <algorithm>
#include <malloc.h>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <sstream>
#include <map>
#include <chrono>
#include <exception>
#include <future>
#include <memory>
#include <string>
#include <vector>

#include <psp2/kernel/modulemgr.h>
#include <psp2/ctrl.h>
#include <psp2/io/fcntl.h>
#include <psp2/io/stat.h>
#include <psp2/kernel/processmgr.h>
#include <psp2/kernel/threadmgr.h>
#include <psp2/kernel/sysmem.h>
#include <psp2/power.h>
#include <psp2/kernel/dmac.h>
#include <arm_neon.h>
#include <functional>
#include <thread>
#include <vitaGL.h>

#include "AutoCycleRate.h"
#include "AutoTuner.h"
#ifndef VITAPS2_BUILD
#define VITAPS2_BUILD "dev"
#endif
#include "CpuScreen.h"
#include "Cores.h"
#include "GameScan.h"
#include "Re4Skin.h"
#include "GsProfile.h"
#include "gs/GsTransferWrite.h"
#include "MailBox.h"
#include "TargetPixels.h"
#include "ee/Vif1.h"
#include "xxhash.h"
#include "EmuSession.h"
#include "ee/EeExecutor.h"
#include "ee/EeBasicBlock.h"
#include "EmuProfile.h"
#include "iop/Iop_SubSystem.h"
#include "MpegHle.h"
#include "ParallelIop.h"
#include "MpegShadow.h"
#include "Ps2Const.h"
#include "ee/Ee_SubSystem.h"
#include "Jitter.h"
#include "Jitter_CodeGen_AArch32.h"
#include "Log.h"
#include "GameProfiles.h"
#include "JitCacheSetup.h"
#include "GxmCore.h"
#include "GpuGxm.h"
#include "GpuGlDevice.h"
#include "ee/PS2OS.h"
#include "iop/IopBios.h"
#include "iop/Iop_Cdvdfsv.h"
#include "Theme.h"
#include "GSH_Hardware.h"
#include "Gfx.h"
#include "GsBenchmark.h"
#include "GsHardwareBenchmark.h"
#include "JitMemory.h"
#include "PH_Vita.h"
#include "ee/Tier2.h"
#include "ee/VuBasicBlock.h"
#include "ee/VUShared.h"
#include "ee/Vpu.h"
#include "Re4Vu1Hle.h"
#include "PS2VM.h"
#include "ee/IPU.h"
#include "SH_Vita.h"
#include "ThreadProfiler.h"
#include "Vu1Stats.h"
#include "vurec/VuRecVerify.h"
#include "eerec/EeRecRun.h"
#include "vurec/VuRecOpt.h"
#include "vurec/VuRecProgram.h"
#include "vurec/VuRecArm.h"
#include "ee/Vpu.h"

// Memory layout: the newlib heap holds the emulated PS2 (EE/IOP RAM, VU, GS
// RAM, recompiler tables). The JIT code pool is a separate VM block allocated
// before vitaGL creates its pools (render targets and textures in CDRAM plus a
// RAM pool). Requires ATTRIBUTE2=12 in param.sfo.
extern "C"
{
	// Leaves room for the JIT pool (VM block) inside the app's memory budget.
	int _newlib_heap_size_user = 240 * 1024 * 1024;
	unsigned int sceUserMainThreadStackSize = 1 * 1024 * 1024;
}

// Autostart `mem_bench=1`: load latency (a pointer chase over random 64-byte lines, one dependent
// load a step) over 256 KB to 32 MB of the heap (where EE RAM lives), a USER_RW memblock and
// PHYCONT memblocks (physically contiguous: may be mapped with larger pages, fewer TLB misses).
// Also a chase whose lines stay inside 64 KB, 1 MB pages taken in random order (TLB reach).
// Writes ux0:data/VitaPS2/membench.txt.
static void RunMemBench()
{
	FILE* out = std::fopen(VITAPS2_DATA_DIR "/membench.txt", "w");
	if(!out) return;
	auto chase = [](uint8_t* base, size_t size, size_t group) -> double {
		//Lines visited in random order; with a group size, all lines of one group (random order inside)
		//before the next group (groups in random order)
		const size_t line = 64, lines = size / line;
		std::vector<uint32_t> order(lines);
		for(size_t i = 0; i < lines; i++) order[i] = static_cast<uint32_t>(i);
		uint32_t seed = 12345;
		auto rnd = [&seed]() {
			seed = seed * 1664525u + 1013904223u;
			return seed >> 8;
		};
		size_t perGroup = group ? group / line : lines;
		size_t groups = lines / perGroup;
		std::vector<uint32_t> groupOrder(groups);
		for(size_t g = 0; g < groups; g++) groupOrder[g] = static_cast<uint32_t>(g);
		for(size_t g = groups; g > 1; g--) std::swap(groupOrder[g - 1], groupOrder[rnd() % g]);
		std::vector<uint32_t> seq;
		seq.reserve(lines);
		for(size_t g = 0; g < groups; g++)
		{
			size_t first = groupOrder[g] * perGroup;
			std::vector<uint32_t> inside(perGroup);
			for(size_t i = 0; i < perGroup; i++) inside[i] = static_cast<uint32_t>(first + i);
			for(size_t i = perGroup; i > 1; i--) std::swap(inside[i - 1], inside[rnd() % i]);
			seq.insert(seq.end(), inside.begin(), inside.end());
		}
		for(size_t i = 0; i < lines; i++)
		{
			uint8_t* from = base + seq[i] * line;
			uint8_t* to = base + seq[(i + 1) % lines] * line;
			*reinterpret_cast<uint8_t**>(from) = to;
		}
		const uint32_t steps = 2000000;
		uint8_t* p = base + seq[0] * line;
		for(uint32_t i = 0; i < lines && i < 200000; i++) p = *reinterpret_cast<uint8_t**>(p); //warm
		SceUInt64 start = sceKernelGetProcessTimeWide();
		for(uint32_t i = 0; i < steps; i++) p = *reinterpret_cast<uint8_t**>(p);
		SceUInt64 end = sceKernelGetProcessTimeWide();
		if(p == nullptr) std::fprintf(stderr, "!");
		return (end - start) * 1000.0 / steps;
	};
	const size_t sizes[] = {256 * 1024, 2 * 1024 * 1024, 8 * 1024 * 1024, 16 * 1024 * 1024, 32 * 1024 * 1024};
	auto report = [&](const char* kind, uint8_t* base, size_t max) {
		for(size_t size : sizes)
		{
			if(size > max) break;
			double random = chase(base, size, 0);
			double in64k = chase(base, size, 64 * 1024);
			double in1m = (size >= 1024 * 1024) ? chase(base, size, 1024 * 1024) : 0;
			std::fprintf(out, "%-14s %5u KB: random %6.1f ns, 64 KB groups %6.1f ns, 1 MB groups %6.1f ns\n", kind, static_cast<unsigned>(size / 1024), random, in64k, in1m);
			std::fflush(out);
		}
	};
	{
		std::vector<uint8_t> heap(32 * 1024 * 1024 + 64);
		uint8_t* base = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(heap.data()) + 63) & ~uintptr_t(63));
		report("heap", base, 32 * 1024 * 1024);
	}
	struct KIND
	{
		const char* name;
		SceKernelMemBlockType type;
		size_t size;
	};
	const KIND kinds[] = {
	    {"user_rw", SCE_KERNEL_MEMBLOCK_TYPE_USER_RW, 32 * 1024 * 1024},
	    {"phycont 32", SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_RW, 32 * 1024 * 1024},
	    {"phycont 16", SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_RW, 16 * 1024 * 1024},
	    {"phycont 8", SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_RW, 8 * 1024 * 1024},
	};
	for(const auto& kind : kinds)
	{
		SceUID block = sceKernelAllocMemBlock("mem_bench", kind.type, kind.size, nullptr);
		if(block < 0)
		{
			std::fprintf(out, "%-14s %u MB: allocation failed 0x%08X\n", kind.name, static_cast<unsigned>(kind.size >> 20), static_cast<unsigned>(block));
			continue;
		}
		void* base = nullptr;
		sceKernelGetMemBlockBase(block, &base);
		report(kind.name, static_cast<uint8_t*>(base), kind.size);
		sceKernelFreeMemBlock(block);
	}
	std::fclose(out);
}

void FastNewStats(uint32_t& smallFallbacks, uint32_t& largeAllocations, uint32_t& lockSleeps, uint32_t& fullestClass, uint32_t& fullestUsed); //FastNew.cpp
void FastNewBigReport(char* text, size_t size);                                                                                                   //FastNew.cpp
void FastNewSetTracking(bool track);                                                                                                             //FastNew.cpp
bool FastNewTracking();                                                                                                                          //FastNew.cpp
extern "C" void* vitaps2_jit_alloc(size_t size);
extern "C" void vitaps2_jit_free(void* ptr);
extern "C" void vitaps2_jit_begin_write();
extern "C" void vitaps2_jit_end_write(void* ptr, size_t size);
size_t VitaJit_GetCapacity();

// Autostart `icache_bench=1`: instruction fetch cost against code footprint (JIT code's case). Code
// chunks of 32 or 64 bytes (adds, then a branch to the next chunk) fill 4 KB to 1 MB of the JIT pool,
// chained in address order or in random order; ns per chunk. The branch is a direct b, or (ldr) the
// linked block exit's ldr pc, [pc, #-4] and a literal. Writes ux0:data/VitaPS2/icachebench.txt.
static void RunICacheBench()
{
	FILE* out = std::fopen(VITAPS2_DATA_DIR "/icachebench.txt", "w");
	if(!out) return;
	if(VitaJit_GetCapacity() == 0)
	{
		std::fprintf(out, "no JIT pool\n");
		std::fclose(out);
		return;
	}
	const size_t maxSize = 1024 * 1024;
	uint8_t* raw = static_cast<uint8_t*>(vitaps2_jit_alloc(maxSize + 64));
	uint32_t* code = reinterpret_cast<uint32_t*>((reinterpret_cast<uintptr_t>(raw) + 63) & ~uintptr_t(63));
	const size_t sizes[] = {4, 8, 16, 24, 32, 48, 64, 128, 256, 512, 1024};
	for(size_t chunkBytes : {32u, 64u})
	for(bool literalExit : {false, true})
	{
		for(bool randomOrder : {false, true})
		{
			for(size_t kb : sizes)
			{
				size_t chunks = kb * 1024 / chunkBytes, words = chunkBytes / 4;
				std::vector<uint32_t> order(chunks);
				for(size_t i = 0; i < chunks; i++) order[i] = static_cast<uint32_t>(i);
				uint32_t seed = 777;
				if(randomOrder)
				{
					for(size_t i = chunks; i > 2; i--)
					{
						seed = seed * 1664525u + 1013904223u;
						std::swap(order[i - 1], order[1 + (seed >> 8) % (i - 1)]); //chunk 0 stays first
					}
				}
				vitaps2_jit_begin_write();
				for(size_t i = 0; i < chunks; i++)
				{
					uint32_t* chunk = code + order[i] * words;
					for(size_t w = 0; w + 1 < words; w++) chunk[w] = 0xE2800001; //add r0, r0, #1
					uint32_t* branch = chunk + words - 1;
					if(literalExit)
					{
						branch = chunk + words - 2;
						if(i + 1 < chunks)
						{
							branch[0] = 0xE51FF004; //ldr pc, [pc, #-4]
							branch[1] = reinterpret_cast<uint32_t>(code + order[i + 1] * words);
						}
						else
						{
							branch[0] = 0xE12FFF1E; //bx lr
						}
					}
					else if(i + 1 < chunks)
					{
						uint32_t* target = code + order[i + 1] * words;
						int32_t offset = static_cast<int32_t>(target - (branch + 2));
						*branch = 0xEA000000 | (static_cast<uint32_t>(offset) & 0x00FFFFFF); //b next
					}
					else
					{
						*branch = 0xE12FFF1E; //bx lr
					}
				}
				vitaps2_jit_end_write(code, chunks * chunkBytes);
				auto fn = reinterpret_cast<uint32_t (*)(uint32_t)>(code + order[0] * words);
				uint32_t runs = std::max<uint32_t>(4, static_cast<uint32_t>(4000000 / chunks));
				uint32_t sum = fn(0) + fn(0); //warm
				SceUInt64 start = sceKernelGetProcessTimeWide();
				for(uint32_t r = 0; r < runs; r++) sum += fn(r);
				SceUInt64 end = sceKernelGetProcessTimeWide();
				std::fprintf(out, "%2u-byte chunks, %-3s %-10s %5u KB: %6.2f ns per chunk (%u)\n", static_cast<unsigned>(chunkBytes),
				             literalExit ? "ldr" : "b", randomOrder ? "random" : "sequential", static_cast<unsigned>(kb),
				             (end - start) * 1000.0 / (static_cast<double>(runs) * chunks), static_cast<unsigned>(sum & 1));
				std::fflush(out);
			}
		}
	}
	vitaps2_jit_free(raw);
	std::fclose(out);
}

// Autostart `copy_bench=1`: how fast can a movie picture (RGB32, 1.15 MB) go into
// EE RAM (the heap)? Writes ux0:data/VitaPS2/copybench.txt: MB/s and whether the
// copy is right, for memcpy, the DMA engine, NEON with prefetch and memcpy split
// across two threads.
static void RunCopyBench()
{
	const size_t size = 1120 * 0x400;
	std::vector<uint8_t> src(size + 64), dst(size + 64);
	for(size_t i = 0; i < src.size(); i++) src[i] = static_cast<uint8_t>(i * 7 + (i >> 9));
	auto neonCopy = [](uint8_t* d, const uint8_t* s, size_t n) {
		for(size_t i = 0; i < n; i += 64)
		{
			__builtin_prefetch(s + i + 512);
			uint8x16x4_t v = vld1q_u8_x4(s + i);
			vst1q_u8_x4(d + i, v);
		}
	};
	struct METHOD
	{
		const char* name;
		std::function<void(uint8_t*, const uint8_t*, size_t)> copy;
	};
	std::vector<METHOD> methods = {
	    {"memcpy", [](uint8_t* d, const uint8_t* s, size_t n) { std::memcpy(d, s, n); }},
	    {"sceDmacMemcpy", [](uint8_t* d, const uint8_t* s, size_t n) { sceDmacMemcpy(d, s, n); }},
	    {"neon_pld", neonCopy},
	    {"memcpy_2threads", [](uint8_t* d, const uint8_t* s, size_t n) {
		     size_t half = (n / 2) & ~size_t(63);
		     std::thread other([&]() { std::memcpy(d + half, s + half, n - half); });
		     std::memcpy(d, s, half);
		     other.join();
	     }},
	};
	if(FILE* out = std::fopen(VITAPS2_DATA_DIR "/copybench.txt", "w"))
	{
		for(const auto& method : methods)
		{
			const int reps = 20;
			std::memset(dst.data(), 0, dst.size());
			auto start = std::chrono::steady_clock::now();
			for(int r = 0; r < reps; r++) method.copy(dst.data(), src.data(), size);
			double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / reps;
			bool right = (std::memcmp(dst.data(), src.data(), size) == 0);
			std::fprintf(out, "%-16s %6.2f ms per picture  %7.1f MB/s  %s\n", method.name, ms, size / 1048576.0 / (ms / 1000.0), right ? "right" : "WRONG");
		}
		std::fclose(out);
	}
}

namespace
{
	constexpr const char* DATA_PATH = VITAPS2_DATA_DIR "";
	constexpr const char* GAMES_PATH = VITAPS2_DATA_DIR "/games";
	constexpr const char* SETTINGS_PATH = VITAPS2_DATA_DIR "/settings";
	constexpr const char* STATES_PATH = VITAPS2_DATA_DIR "/states";
	constexpr const char* JIT_CACHE_PATH = VITAPS2_DATA_DIR "/jitcache";
	constexpr const char* LOG_PATH = VITAPS2_DATA_DIR "/log.txt";
	constexpr const char* BENCHMARK_PATH = VITAPS2_DATA_DIR "/benchmark.txt";
	// Scripted runs (e.g. from Vita Lab): see ReadAutostart.
	constexpr const char* AUTOSTART_PATH = VITAPS2_DATA_DIR "/autostart.txt";
	constexpr const char* AUTOSTART_DONE_PATH = VITAPS2_DATA_DIR "/autostart.done";
	constexpr const char* PERF_PATH = VITAPS2_DATA_DIR "/perf.csv";
	uint64_t g_presentUs = 0; //frontend frame drawing + vglSwapBuffers (perf.csv)
	// gxm_drain_every=N (0 = off): after every Nth present the UI thread waits in glFinish
	// (sceGxmFinish: all submitted scenes done) and times it. A controlled measurement: it is an
	// upper bound on GPU work still queued behind the CPU at that point, not GPU busy time, and
	// the wait itself slows the run, so only measuring runs use it. Totals go to drain.txt.
	uint32_t g_drainEvery = 0;
	// gs_wait_split=1: the profiler thread reads the GS thread's scheduler state with each sample
	// (GsProfile::g_threadState); the GS thread is the one that runs the session loop
	bool g_gsWaitSplit = false;
	// vurec=1: VU1 blocks run as VuRec code (docs/VU_RECOMPILER.md); 2: VuRec code and the JIT both
	// run each block and are compared (vurec_verify.txt, vurec_summary.txt); 0: the JIT alone
	int g_eerecMode = 0; //EeRec (docs/EE_RECOMPILER.md): 1 run, 2 verify against the IR interpreter (off)
	bool g_vuaotBackground = true; //vuaot: programs made on a thread of their own (core g_vuaotCore, low priority)
	uint32_t g_vuaotCore = 3; //(the mixer's core: it sleeps between buffers; 2 when core 3 is not available)
	int g_vuaotMode = 0; //VU1 programs compiled whole (docs/VU_AOT_PLAN.md): 1 run as ARM, 2 verify against the JIT (vuaot.txt; off)
	int g_vurecMode = 1; //on since 29 Nov: SH2 1.83 to 2.05 fps (VU1 programs 353 to 301 ms a game frame), RE4 unchanged
	SceUID g_gsThreadId = -1;
	uint64_t g_gsStateCounts[8] = {}; //samples by the lowest set bit of the raw status (check of the mapping)
	int ReadGsThreadState()
	{
		SceKernelThreadInfo info = {};
		info.size = sizeof(info);
		if(sceKernelGetThreadInfo(g_gsThreadId, &info) < 0) return 0;
		unsigned int status = static_cast<unsigned int>(info.status);
		unsigned int bit = 0;
		while((bit < 7) && !((status >> bit) & 1)) bit++;
		g_gsStateCounts[bit]++;
		if(status & 1) return 0; //RUNNING
		if(status & 2) return 1; //READY
		return 2;                //STANDBY, WAITING, SUSPEND...: not runnable
	}
	uint64_t g_drainUs = 0, g_drainMaxUs = 0, g_drains = 0, g_drainPresents = 0;
	constexpr const char* DRAIN_PATH = VITAPS2_DATA_DIR "/drain.txt";

	// autostart.txt boots a game directly, for scripted tests:
	//   game=ux0:data/VitaPS2/games/game.iso
	//   seconds=60              (optional: quit the app after this long)
	//   ee_cycle_rate=100 ...   (optional: any per-game setting, not saved)
	// The file is renamed to autostart.done when read, so a crash doesn't
	// loop. While it runs, perf.csv gets one line of measurements per second.
	struct AUTOSTART
	{
		std::string game;
		uint32_t seconds = 0;
		std::vector<std::pair<std::string, std::string>> settings;
	};
	constexpr const char* BUILTIN_TEST = "app0:gs_test.elf";
	constexpr const char* BUILTIN_TEST_NAME = "[Built-in] GS self test";
	constexpr size_t JIT_POOL_MIN = 8 * 1024 * 1024;
	constexpr size_t JIT_POOL_MAX = 48 * 1024 * 1024;
	// System RAM kept out of vitaGL's pools (thread stacks, audio, the shader
	// compiler's own allocations).
	constexpr int GL_RAM_LEFT_FREE = 24 * 1024 * 1024;

	constexpr uint32_t SCREEN_WIDTH = 960, SCREEN_HEIGHT = 544;
	constexpr uint32_t COLOR_WHITE = Gfx::Rgba(255, 255, 255, 255);
	constexpr uint32_t COLOR_GREY = Gfx::Rgba(150, 150, 160, 255);
	constexpr uint32_t COLOR_ACCENT = Gfx::Rgba(90, 160, 255, 255);
	constexpr uint32_t COLOR_WARN = Gfx::Rgba(255, 110, 110, 255);
	constexpr uint32_t COLOR_BG = Gfx::Rgba(16, 18, 28, 255);
	constexpr uint32_t COLOR_SELECTION = Gfx::Rgba(40, 60, 110, 255);

	void BeginFrame()
	{
		// Every screen (browser, menus, game) draws through here: keep the
		// Vita awake while the app is in front: DEFAULT counts as user activity
		// (no screen dimming or screen off, no suspend). DISABLE_AUTO_SUSPEND alone
		// still lets the screen turn off.
		sceKernelPowerTick(SCE_KERNEL_POWER_TICK_DEFAULT);
		Gfx::BeginFrame(SCREEN_WIDTH, SCREEN_HEIGHT, COLOR_BG);
	}

	void EndFrame()
	{
		Gfx::Flush();
		CGSH_Hardware::g_bufferSwaps++; //world_scratch: scratch memory taken before this swap is not used after it
		if(GpuGl::g_active)
			vglSwapBuffers(GL_FALSE);
		else
			Gpu::Device().Present(false);
	}

	bool HasShaderCompiler()
	{
		SceIoStat stat;
		return (sceIoGetstat("ur0:data/libshacccg.suprx", &stat) >= 0) ||
		       (sceIoGetstat("ur0:data/external/libshacccg.suprx", &stat) >= 0);
	}

	struct INPUT
	{
		uint32_t held = 0;
		uint32_t pressed = 0;
	};

	INPUT ReadInput(uint32_t& previous)
	{
		SceCtrlData pad = {};
		sceCtrlPeekBufferPositive(0, &pad, 1);
		INPUT input;
		input.held = pad.buttons;
		input.pressed = pad.buttons & ~previous;
		previous = pad.buttons;
		return input;
	}

	void ShowMessage(const std::string& title, const std::string& body)
	{
		uint32_t previous = ~0u;
		while(true)
		{
			auto input = ReadInput(previous);
			if(input.pressed & (SCE_CTRL_CROSS | SCE_CTRL_CIRCLE)) break;
			BeginFrame();
			Gfx::Text(40, 70, COLOR_ACCENT, 1.3f, title.c_str());
			Gfx::Text(40, 130, COLOR_WHITE, 0.85f, body.c_str());
			Gfx::Text(40, 510, COLOR_GREY, 0.8f, "Press X to continue");
			EndFrame();
		}
	}

	struct GAME_SETTINGS
	{
		uint32_t eeCycleRate = 100; //0: auto
		uint32_t eeSlice = 0;       //EE cycles per time slice, 0: the core's default
		uint32_t iopRate = 100;     //IOP clock, percent of real speed
		uint32_t mpegCore = 2;      //core of the movie decoder
		bool threadLockHle = false; //game's critical sections without kernel calls (needs mpeg_hle)
		bool adxIdle = true;        //CRI ADX polling for a file ends the EE's time slice (needs mpeg_hle)
		bool interlaced = false;
		uint32_t frameSkip = 0;
		bool showStats = true;
		bool stretch = false; //fill the 16:9 screen instead of 4:3
		bool softwareRenderer = false;
		bool threadedVu1 = true; //VU1 microprograms on the third core
		bool safeJit = false;    //no NEON/VFP register allocation in the JIT
		bool indirectJit = true; //indirect jumps (function returns) resolved in compiled code
		bool jitRegions = false; //tier 2 regions: blocks of a function compiled as one
		bool cheapExits = true; //block exits skip tests the block's code makes needless
		bool pinnedFields = true; //cycle quota and page table pointer in registers across linked blocks
		bool fastRam = true; //EE and IOP loads and stores in RAM without the page lookup
		bool iopStayInSlice = true; //IOP kernel calls handled without leaving the time slice
		bool iopThread = false; //the IOP on its own thread, beside the EE (ParallelIop.h)
		uint32_t iopCore = 1;   //its core
		uint32_t splitCore = 3; //vu_split: the VU1 program thread's core (3: core 3 when available, Cores.h)
		uint32_t iopPriority = 100; //above the UI/GPU thread (default priority) on its core
		uint32_t spuCore = 3;       //core of the SPU2 mixer: core 3 when available, else 2 (6 Dec, RE4: 5.17/5.22 game fps against 4.95/4.98 on core 2; core 1 3.7)
		uint32_t spuPriority = 64;  //its priority: the highest a user thread may have (13 Dec, RE4: 64 against 160 1,968 -> 2,079 game frames in 8 ABBA runs; on core 3 the system kept the mixer off the core inside a block and SPU reads waited, 113-124 -> 30 ms/s; the mixer is ~8% of its core)
		uint32_t copierCore = 3;      //vif_copier: the VIF1 copier thread's core (core 3 when available, Cores.h)
		uint32_t relayCore = 3;       //relay_thread: the VU1 relay thread's core (core 3 when available, else 2 beside the VU1 worker; 13 Dec, RE4 on a quiet Vita: 633/640 game frames per 120 s against 592/596 on core 2, +7%)
		uint32_t relayPriority = 165; //its priority
		uint32_t copierPriority = 165; //below the SPU2 mixer
		uint32_t chainCore = 3;       //vif1_chain_thread: the VIF1 chain thread's core (core 3 when available, Cores.h)
		uint32_t chainPriority = 160; //its priority (above the copier: the EE may wait for it)
		uint32_t mpegCopyCore = 2;  //core of the movie copy thread (movie_async_copy; 3: core 3 when available, Cores.h)
		uint32_t mpegCopyPriority = 191; //its priority (the lowest)
		bool eeStayInSlice = true; //EE kernel calls handled without leaving the time slice
		bool threadedSpu = true; //SPU2 audio mixing on the second core
		bool jitCache = true;    //keep compiled code between runs (ux0:data/VitaPS2/jitcache)
		bool movieHle = false;   //native movie decoding (libmpeg 2.2 games, docs/HLE_MPEG.md)
	};

	std::string SettingsPathFor(const std::string& gamePath)
	{
		auto slash = gamePath.find_last_of('/');
		return std::string(SETTINGS_PATH) + "/" + gamePath.substr(slash + 1) + ".ini";
	}

	// One save state per game.
	std::string StatePath(const std::string& gamePath)
	{
		auto slash = gamePath.find_last_of('/');
		return std::string(STATES_PATH) + "/" + gamePath.substr(slash + 1) + ".state";
	}

	// Clock guard: an overclocking plugin (PSVshell, LOLIcon) may run the CPU above 444 MHz. While
	// it does, a thread checks every 2 s: at clock_guard_c degrees (battery temperature, the only
	// sensor apps can read) or more, or below 20% battery and not charging, it sets 444 MHz. If the
	// clock stays above 444 (a plugin profile forcing it), the app exits, which hands the clocks
	// back to the system. Reasons go to ux0:data/VitaPS2/clock_guard.txt. 0 turns it off.
	int g_clockGuardC = 42;

	void ClockGuardNote(const char* text)
	{
		std::printf("clock guard: %s", text);
		if(std::FILE* file = std::fopen("ux0:data/VitaPS2/clock_guard.txt", "a"))
		{
			std::fputs(text, file);
			std::fclose(file);
		}
	}

	int ClockGuardThread(SceSize, void*)
	{
		while(true)
		{
			sceKernelDelayThread(2 * 1000 * 1000);
			int limit = g_clockGuardC;
			int mhz = scePowerGetArmClockFrequency();
			if((limit <= 0) || (mhz <= 444)) continue;
			int temp = scePowerGetBatteryTemp() / 100;
			int pct = scePowerGetBatteryLifePercent();
			bool charging = scePowerIsBatteryCharging() != 0;
			bool hot = temp >= limit, low = !charging && (pct >= 0) && (pct < 20);
			if(!hot && !low) continue;
			char line[160];
			std::snprintf(line, sizeof(line), "CPU %d MHz, battery %d C %d%% %s: %s, setting 444 MHz\n", mhz, temp, pct,
			              charging ? "charging" : "not charging", hot ? "too hot" : "battery low");
			ClockGuardNote(line);
			scePowerSetArmClockFrequency(444);
			sceKernelDelayThread(500 * 1000);
			if(scePowerGetArmClockFrequency() > 444)
			{
				std::snprintf(line, sizeof(line), "CPU still %d MHz after setting 444: exiting\n", scePowerGetArmClockFrequency());
				ClockGuardNote(line);
				sceKernelExitProcess(0);
			}
		}
		return 0;
	}

	// cpu_mhz=500 (off by default): asks for 500 MHz, which an overclocking plugin (PSVshell 1.1)
	// grants by writing two ScePower data words at fixed offsets. First a read-only probe module
	// (src/vita/clockprobe) checks that those words are inside ScePower's data and that the
	// first holds the clock the system reports; otherwise the app stays at 444. The clock guard
	// (above) watches temperature and battery after that. Log: ux0:data/VitaPS2/cpu500.txt.
	// pmu_probe=SECONDS (measuring, vita-test-plan A4): the emulation thread's own ARM performance
	// counters, once a second with each perf.csv row into ux0:data/VitaPS2/pmu.txt, for that many
	// seconds. The Vita keeps the counters per thread and retail firmware has no ScePerf for user
	// programs, so a kernel module (src/vita/pmuprobe) offers a system call that programs and reads
	// the caller's counters; vitaps2_pmubridge.suprx hands the app its address. The emulation thread
	// starts them and reads them each frame. Counters: cycles; Cortex-A9 events 0x60
	// instruction-side stall cycles, 0x61 data-side stall cycles, 0x62 main TLB miss stall cycles,
	// 0x68 instructions renamed, 0x03 L1 data refills, 0x01 L1 instruction refills.
	uint32_t g_pmuProbeSeconds = 0;
	// pmu_events=1: the six event counters count instead 0x10 mispredicted branches, 0x12 predictable
	// branches, 0x66 cycles the issue stage dispatches nothing, 0x67 cycles it is empty, 0x68
	// instructions renamed, 0x72 load/store instructions
	uint32_t g_pmuEventSet = 0;
	// pmu_sections=1: the same counters also charged to the emulation thread's profiler sections
	// (EmuProfile::g_pmuBySection), written to ux0:data/VitaPS2/pmu_sections.txt every 10 seconds
	bool g_pmuSectionsWanted = false;
	uint32_t (*g_pmuCall)(uint32_t, void*) = nullptr; //emulation thread only
	uint64_t g_pmuDeadlineUs = 0;
	std::atomic<uint64_t> g_pmuTotals[7] = {};

	void StartPmuProbe() //on the emulation thread
	{
		static bool done = false;
		if(done || !g_pmuProbeSeconds) return;
		done = true;
		std::FILE* file = std::fopen("ux0:data/VitaPS2/pmu.txt", "w");
		if(!file) return;
		char titleId[16] = "VTPS20000";
		sceAppMgrAppParamGetString(0, 12 /* title ID */, titleId, sizeof(titleId));
		char dir[48];
		std::snprintf(dir, sizeof(dir), "ux0:app/%s", titleId);
		char path[80];
		SceIoStat stat;
		std::snprintf(path, sizeof(path), "%s/vitaps2_pmuprobe.skprx", dir);
		if(sceIoGetstat(path, &stat) < 0) std::snprintf(dir, sizeof(dir), "ux0:data/VitaPS2"); //an eboot pushed alone
		std::snprintf(path, sizeof(path), "%s/vitaps2_pmuprobe.skprx", dir);
		int kernel = taiLoadStartKernelModule(path, 0, nullptr, 0);
		uint32_t (*call)(uint32_t, void*) = nullptr;
		void* destination = &call;
		std::snprintf(path, sizeof(path), "%s/vitaps2_pmubridge.suprx", dir);
		int status = 0;
		int bridge = sceKernelLoadStartModule(path, sizeof(destination), &destination, 0, nullptr, &status);
		std::fprintf(file, "pmu module %08X, bridge %08X, call %s\n", static_cast<unsigned int>(kernel), static_cast<unsigned int>(bridge), call ? "found" : "missing");
		if(call)
		{
			uint32_t pmcr = call(0, nullptr);
			if(g_pmuEventSet == 1)
			{
				static const uint32_t events[6] = {0x10, 0x12, 0x66, 0x67, 0x68, 0x72};
				for(uint32_t i = 0; i < 6; i++) call(0x1000 | (i << 8) | events[i], nullptr);
			}
			std::fprintf(file, "pmcr was %08X, counters %u, cycle counter now %u\n", static_cast<unsigned int>(pmcr), static_cast<unsigned int>((pmcr >> 11) & 31),
			             static_cast<unsigned int>(call(1, nullptr)));
			if(g_pmuSectionsWanted)
			{
				static uint32_t (*s_call)(uint32_t, void*) = nullptr;
				s_call = call;
				EmuProfile::g_pmuRead = [](uint32* counters) { s_call(12, counters); };
				//the reading's own cost: the smallest of 64 back-to-back pairs, per counter
				for(auto& cost : EmuProfile::g_pmuReadCost) cost = ~0U;
				for(int pair = 0; pair < 64; pair++)
				{
					uint32 a[7], b[7];
					EmuProfile::g_pmuRead(a);
					EmuProfile::g_pmuRead(b);
					for(int i = 0; i < 7; i++) EmuProfile::g_pmuReadCost[i] = std::min(EmuProfile::g_pmuReadCost[i], b[i] - a[i]);
				}
				std::fprintf(file, "reading cost:");
				for(int i = 0; i < 7; i++) std::fprintf(file, " %u", static_cast<unsigned int>(EmuProfile::g_pmuReadCost[i]));
				std::fprintf(file, "\n");
				EmuProfile::g_pmuSections = true;
			}
			g_pmuDeadlineUs = sceKernelGetProcessTimeWide() + static_cast<uint64_t>(g_pmuProbeSeconds) * 1000000;
			g_pmuCall = call;
		}
		std::fprintf(file, (g_pmuEventSet == 1) ? "second cycles mispredicts branches no_dispatch issue_empty instructions loadstores\n" :
		                                         "second cycles i_stall d_stall tlb_stall instructions l1d_refill l1i_refill\n");
		std::fclose(file);
	}

	void ReadPmu() //each frame, on the emulation thread
	{
		static uint32_t last[7] = {};
		static bool started = false;
		if(!g_pmuCall) return;
		if(sceKernelGetProcessTimeWide() > g_pmuDeadlineUs)
		{
			EmuProfile::g_pmuSections = false;
			g_pmuCall(8, nullptr);
			g_pmuCall = nullptr;
			return;
		}
		uint32_t now[7];
		for(uint32_t i = 0; i < 7; i++) now[i] = g_pmuCall(i + 1, nullptr);
		uint32_t delta[7];
		for(int i = 0; i < 7; i++) delta[i] = now[i] - last[i];
		//a frame whose stall counts exceed its cycles saw the counters reset (seen on loads): skipped
		bool sane = (delta[1] <= delta[0]) && (delta[2] <= delta[0]) && (delta[3] <= delta[0]) && (delta[4] <= 2 * delta[0]);
		if(started && sane)
			for(int i = 0; i < 7; i++) g_pmuTotals[i].fetch_add(delta[i], std::memory_order_relaxed);
		started = true;
		for(int i = 0; i < 7; i++) last[i] = now[i];
	}

	void SamplePmu() //once a second, with the perf.csv row
	{
		static uint64_t last[7] = {};
		static uint32_t second = 0;
		if(!g_pmuProbeSeconds || (second >= g_pmuProbeSeconds)) return;
		uint64_t now[7];
		for(int i = 0; i < 7; i++) now[i] = g_pmuTotals[i].load(std::memory_order_relaxed);
		if(std::FILE* file = std::fopen("ux0:data/VitaPS2/pmu.txt", "a"))
		{
			std::fprintf(file, "%u", ++second);
			for(int i = 0; i < 7; i++) std::fprintf(file, " %llu", static_cast<unsigned long long>(now[i] - last[i]));
			std::fprintf(file, "\n");
			std::fclose(file);
		}
		for(int i = 0; i < 7; i++) last[i] = now[i];
		if(g_pmuSectionsWanted && (second % 10 == 0))
			if(std::FILE* file = std::fopen("ux0:data/VitaPS2/pmu_sections.txt", "w"))
			{
				std::fprintf(file, "after %u s, %llu section changes, one in %u measured\n", second, static_cast<unsigned long long>(EmuProfile::g_pmuSectionSwitches),
				             static_cast<unsigned int>(EmuProfile::g_pmuSectionEvery));
				std::fprintf(file, (g_pmuEventSet == 1) ? "section intervals cycles mispredicts branches no_dispatch issue_empty instructions loadstores\n" :
				                                         "section intervals cycles i_stall d_stall tlb_stall instructions l1d_refill l1i_refill\n");
				for(unsigned int section = 0; section < EmuProfile::SECTION_COUNT; section++)
				{
					const auto& row = EmuProfile::g_pmuBySection[section];
					if(row[0] == 0) continue;
					std::fprintf(file, "%s %llu", EmuProfile::GetSectionName(section), static_cast<unsigned long long>(EmuProfile::g_pmuSectionIntervals[section]));
					for(unsigned int k = 0; k <= EmuProfile::PMU_SECTION_EVENTS; k++) std::fprintf(file, " %llu", static_cast<unsigned long long>(row[k]));
					std::fprintf(file, "\n");
				}
				std::fclose(file);
			}
	}

	int g_cpuMhz = 0;

	void ApplyCpuClock()
	{
		static bool done = false;
		if(done || ((g_cpuMhz != 500) && (g_cpuMhz != 1))) return; //1: the probe only
		done = true;
		std::FILE* log = std::fopen("ux0:data/VitaPS2/cpu500.txt", "w");
		auto note = [&](const char* text) {
			std::printf("cpu500: %s", text);
			if(log) std::fputs(text, log);
		};
		char line[200];
		int temp = scePowerGetBatteryTemp() / 100, pct = scePowerGetBatteryLifePercent();
		bool charging = scePowerIsBatteryCharging() != 0;
		int before = scePowerGetArmClockFrequency();
		std::snprintf(line, sizeof(line), "before: CPU %d MHz, battery %d C %d%% %s\n", before, temp, pct, charging ? "charging" : "not charging");
		note(line);
		if((g_clockGuardC > 0) && (temp >= g_clockGuardC - 3))
			note("battery too warm to start at 500 MHz: staying\n");
		else if(!charging && (pct < 30))
			note("battery under 30% and not charging: staying\n");
		else if(before != 444)
			note("CPU not at 444 MHz: staying\n");
		else
		{
			sceIoRemove("ux0:data/VitaPS2/clockprobe.txt");
			char titleId[16] = "VTPS20000";
			sceAppMgrAppParamGetString(0, 12 /* title ID */, titleId, sizeof(titleId));
			char path[64];
			std::snprintf(path, sizeof(path), "ux0:app/%s/vitaps2_clockprobe.skprx", titleId);
			SceIoStat probeStat;
			if(sceIoGetstat(path, &probeStat) < 0) std::snprintf(path, sizeof(path), "ux0:data/VitaPS2/vitaps2_clockprobe.skprx"); //an eboot pushed alone
			int loaded = taiLoadStartKernelModule(path, 0, nullptr, 0);
			char probe[128] = {};
			if(std::FILE* file = std::fopen("ux0:data/VitaPS2/clockprobe.txt", "r"))
			{
				if(!std::fgets(probe, sizeof(probe), file)) probe[0] = '\0';
				std::fclose(file);
			}
			unsigned int word = 0, divider = 0;
			bool ok = std::sscanf(probe, "ok %u %u", &word, &divider) == 2;
			std::snprintf(line, sizeof(line), "probe module %08X: %s%s", static_cast<unsigned int>(loaded), probe[0] ? probe : "no result",
			              probe[0] ? "" : "\n");
			note(line);
			if(!ok || (word != static_cast<unsigned int>(before)))
				note("ScePower's clock word is not the current clock: unknown layout, staying at 444\n");
			else if(g_cpuMhz == 1)
				note("layout as expected; probe only (cpu_mhz=1), staying at 444\n");
			else
			{
				int result = scePowerSetArmClockFrequency(500);
				sceKernelDelayThread(200 * 1000);
				int after = scePowerGetArmClockFrequency();
				std::snprintf(line, sizeof(line), "asked for 500: result %08X, CPU now %d MHz\n", static_cast<unsigned int>(result), after);
				note(line);
				if(after != 500)
				{
					scePowerSetArmClockFrequency(444);
					std::snprintf(line, sizeof(line), "not 500: back to 444 (now %d MHz)\n", scePowerGetArmClockFrequency());
					note(line);
				}
			}
		}
		if(log) std::fclose(log);
	}

	void ApplySetting(GAME_SETTINGS& settings, const std::string& key, const std::string& text)
	{
		uint32_t value = static_cast<uint32_t>(std::strtoul(text.c_str(), nullptr, 0));
		if(key == "ee_cycle_rate") settings.eeCycleRate = value;
		else if(key == "ee_slice") settings.eeSlice = value;
		else if(key == "iop_rate") settings.iopRate = value;
		else if(key == "mpeg_core") settings.mpegCore = value;
		else if(key == "thread_lock_hle") settings.threadLockHle = value != 0;
		else if(key == "adx_idle") settings.adxIdle = value != 0;
		else if(key == "interlaced") settings.interlaced = value != 0;
		else if(key == "frame_skip") settings.frameSkip = value;
		else if(key == "show_stats") settings.showStats = value != 0;
		else if(key == "stretch") settings.stretch = value != 0;
		else if(key == "software_renderer") settings.softwareRenderer = value != 0;
		else if(key == "threaded_vu1") settings.threadedVu1 = value != 0;
		else if(key == "safe_jit") settings.safeJit = value != 0;
		else if(key == "indirect_jit") settings.indirectJit = value != 0;
		else if(key == "jit_regions") settings.jitRegions = value != 0;
		else if(key == "cheap_exits") settings.cheapExits = value != 0;
		else if(key == "pinned_fields") settings.pinnedFields = value != 0;
		else if(key == "fast_ram") settings.fastRam = value != 0;
		else if(key == "spu_irq_adaptive") Iop::CSubSystem::g_spuIrqAdaptive = value != 0; //ignored SPU2 interrupt raises back off
		else if(key == "spu_irq_adaptive_max") Iop::CSubSystem::g_spuIrqAdaptiveMax = std::max(100, static_cast<int>(value));
		else if(key == "vif_publish_batch") CVpu::g_publishBatch = std::max<uint32>(1, static_cast<uint32>(value)); //VIF1 ring records published to the worker in batches (1: each)
		else if(key == "spu_irq_edge") Iop::CSubSystem::g_spuIrqEdge = value != 0;
		else if(key == "native_int") CPS2OS::g_nativeIntDispatch = value != 0; //EE interrupt dispatch in C++ instead of BIOS code
		else if(key == "syscall_trace") CPS2OS::g_syscallTrace = static_cast<uint32>(value); //the first N EE kernel calls in log.txt (CPS2OS::g_syscallTrace)
		else if(key == "sema_group_idle") Ee::CIdleEvaluator::g_semaphoreGroups = value != 0; //idle loops of up to 4 semaphores in turn too (on)
		else if(key == "idle_across_irq") Ee::CIdleEvaluator::g_acrossInterrupts = value != 0; //rotation idle counts kept across interrupts that wake no thread (on)
		else if(key == "yield_idle") Ee::CIdleEvaluator::g_yieldLoops = value != 0; //idle detection of yield loops (RotateThreadReadyQueue; on)
		else if(key == "syscall_cycles") Ee::CSubSystem::g_syscallCycles = static_cast<int>(value); //EE cycles charged per real PS2 kernel call (200; 0 = none, as before)
		else if(key == "iop_hle_cycles") Iop::CSubSystem::g_hleCallCycles = static_cast<int>(value); //IOP cycles charged per call into the emulated IOP BIOS or modules (0 = none)
		else if(key == "pollsema_idle") Ee::CIdleEvaluator::g_pollSemaLoops = value != 0; //idle detection of PollSema loops (on)
		else if(key == "split_cold") Jitter::CCodeGen_AArch32::SetSplitCold(value != 0); //hot/cold split: code after a block's last chained exit (out-of-cycles path, epilog, slow paths) goes to the top of the JIT pool (ARM code only)
		else if(key == "thumb") Jitter::CCodeGen_AArch32::SetThumb(value != 0); //JIT code in Thumb-2 (CCodeGen_AArch32::SetThumb)
		else if(key == "branch_flag_exits") CBasicBlock::EnableBranchFlagExits(value != 0); //blocks ending in a conditional branch exit on a 0/1 flag (CBasicBlock::EnableBranchFlagExits)
		else if(key == "vu_split") CVpu::g_splitPrograms = value != 0; //VU1 programs on their own thread, VIF1 going on meanwhile (CVpu::g_splitPrograms)
		else if(key == "vu_split_core") settings.splitCore = value;
		else if(key == "vu_split_yield") CVpu::g_splitYield = value != 0;
		else if(key == "spu_irq_ticks") Iop::CSubSystem::g_spuIrqCheckDelay = std::max(100, static_cast<int>(value)); //1000 by default
		else if(key == "iop_stay_in_slice") settings.iopStayInSlice = value != 0;
		else if(key == "iop_thread") settings.iopThread = value != 0;
		else if(key == "iop_core") settings.iopCore = value;
		else if(key == "iop_priority") settings.iopPriority = value;
		else if(key == "pmu_sections") g_pmuSectionsWanted = value != 0; //pmu_probe's counters by profiler section too
		else if(key == "pmu_events") g_pmuEventSet = value; //which counters pmu_probe reads (0 stalls, 1 branches and issue)
		else if(key == "pmu_probe") g_pmuProbeSeconds = value; //seconds of the emulation thread's performance counters into pmu.txt (measuring, StartPmuProbe)
		else if(key == "cpu_mhz") g_cpuMhz = static_cast<int>(value); //500: ask for 500 MHz (needs PSVshell; checked first, ApplyCpuClock), 0 leaves 444
		else if(key == "clock_guard_c") g_clockGuardC = static_cast<int>(value); //above 444 MHz: back to 444 (or exit) at this battery temperature or low battery (42; 0 off)
		else if(key == "spu_core") settings.spuCore = value;
		else if(key == "spu_priority") settings.spuPriority = value;
		else if(key == "vif_copier_core") settings.copierCore = value;
		else if(key == "relay_thread") CVpu::g_relayThread = value != 0; //VU1 output to the GIF on a relay thread (relay_core, 3) while EE code runs (on)
		else if(key == "audio_push_waits") CAudioStretcher::g_pushWaits = value != 0; //the SPU2 mixer's audio hand-off waits for the stretcher as before (comparison; off)
		else if(key == "relay_core") settings.relayCore = value;
		else if(key == "relay_priority") settings.relayPriority = value;
		else if(key == "relay_budget") CVpu::g_relayBudget = std::max<uint32_t>(2, value); //kicks a relay turn holds the GS front end for (8)
		else if(key == "kick_batch") CVpu::g_kickBatch = value != 0; //threaded VU1: the kicks of a slice of VU code queued under one lock (on)
		else if(key == "relay_backlog_flush") CVpu::g_relayBacklogFlush = static_cast<uint32_t>(value); //kicks queued at which the emulation thread relays them itself (512; 0 off)
		else if(key == "relay_spin_us") CVpu::g_relaySpinUs = std::max<uint32_t>(20, value); //the relay thread's sleep between turns (100 us)
		else if(key == "vif_copier_priority") settings.copierPriority = value;
		else if(key == "vif1_chain_core") settings.chainCore = value;
		else if(key == "vif1_chain_priority") settings.chainPriority = value;
		else if(key == "mpeg_copy_core") settings.mpegCopyCore = value;
		else if(key == "mpeg_copy_priority") settings.mpegCopyPriority = value;
		else if(key == "iop_batch") CPS2VM::g_iopBatchSlices = std::max(1, static_cast<int>(value));
		else if(key == "iop_lag") CPS2VM::g_iopMaxLagSlices = std::max(2, static_cast<int>(value));
		else if(key == "iop_lag_resume") CPS2VM::g_iopLagResumeSlices = std::max(0, static_cast<int>(value)); //lag waits end at this many slices behind, the IOP thread running (8; 0: wait for all)
		else if(key == "iop_inline_drain") CPS2VM::g_iopInlineDrain = value != 0;
		else if(key == "tier2") Tier2::g_settings.mode = (value == 2) ? Tier2::MODE_INTERPRET : (value != 0) ? Tier2::MODE_NATIVE : Tier2::MODE_OFF;
		else if(key == "tier2_eager") Tier2::g_settings.eager = value != 0;
		else if(key == "ee_hot_layout") CEmuSession::g_hotLayoutSeconds = static_cast<uint32_t>(value); //hot EE blocks' code laid out contiguously in execution order every N seconds (0 off; CEeExecutor::RequestHotLayout)
		else if(key == "ee_hot_layout_kb") CEeExecutor::g_hotLayoutMaxBytes = static_cast<uint32_t>(value) * 1024; //how much code a hot layout moves
		else if(key == "tier2_hot") CEmuSession::g_tier2HotSamples = std::max(1, static_cast<int>(value));
		else if(key == "tier2_blocks") Tier2::g_settings.maxBlocks = std::max(1, static_cast<int>(value));
		else if(key == "tier2_regs") Tier2::g_settings.maxRegisters = static_cast<uint32>(std::max(0, static_cast<int>(value)));
		else if(key == "tier2_lo") Tier2::g_settings.nativeLow = static_cast<uint32>(value);
		else if(key == "tier2_hi") Tier2::g_settings.nativeHigh = static_cast<uint32>(value);
		else if(key == "tier2_dump") Tier2::g_settings.dumpPath = (value != 0) ? VITAPS2_DATA_DIR "/tier2ir.txt" : nullptr;
		else if(key == "tier2_max") Tier2::g_settings.maxRegions = static_cast<uint32>(value);
		else if(key == "tier2_verify")
		{
			Tier2::g_settings.verify = value != 0;
			Tier2::g_settings.verifyPath = "ux0:data/VitaPS2/tier2verify.txt";
		}
		else if(key == "tier2_exits") Tier2::g_settings.exits = static_cast<uint32>(value);
		else if(key == "tier2_depth") Tier2::g_settings.maxCallDepth = std::max(0, static_cast<int>(value));
		else if(key == "iop_spin_us") CPS2VM::g_iopSpinUs = std::max(0, static_cast<int>(value));
		else if(key == "ee_stay_in_slice") settings.eeStayInSlice = value != 0;
		else if(key == "threaded_spu") settings.threadedSpu = value != 0;
		else if(key == "jit_cache") settings.jitCache = value != 0;
		else if(key == "mpeg_hle") settings.movieHle = value != 0;
		else if(key == "movie_zero_copy") CMpegHle::g_zeroCopy = value != 0;
		else if(key == "movie_async_copy") CMpegHle::g_asyncCopy = value != 0;
		else if(key == "picture_textures") CGSH_Hardware::g_pictureTextures = value != 0;
		else if(key == "content_textures") CGSH_Hardware::g_contentTextures = value != 0;
		else if(key == "gpu_relayout") CGSH_Hardware::g_gpuRelayout = value != 0;
		else if(key == "feedback_draw") CGSH_Hardware::g_feedbackDraw = value != 0;
		else if(key == "feedback_reuse") CGSH_Hardware::g_feedbackReuse = value != 0; //a feedback copy used again while the sampled rectangle is not drawn (on)
		else if(key == "gpu_alpha_clut") CGSH_Hardware::g_gpuAlphaClut = value != 0;
		else if(key == "target_pixel_blocks") CGSH_Hardware::g_targetPixelBlocks = value != 0; //target uploads and read-backs by GS block
		else if(key == "depth_force_load") CGSH_Hardware::g_depthForceLoad = value != 0;
		else if(key == "vu1_spin_us") CVpu::g_workerSpinUs = value; //threaded VU1: poll this long before sleeping
		else if(key == "vu_stall_check") CVuBasicBlock::g_combinedStallCheck = (value != 0); //one test of pending FMAC writes per block
		else if(key == "vu_loop_variant") CVuBasicBlock::g_loopVariant = (value != 0); //self-looping blocks: loop copy without runtime stall checks
		else if(key == "vu_vector_opmul") VUShared::g_vectorOuterProduct = (value != 0); //OPMULA/OPMSUB without scalar lane reads
		else if(key == "vu_flag_tracking") VUShared::g_flagTracking = (value != 0); //flag reads after flags of the same block: one load
		else if(key == "gpu_world") CGSH_Hardware::g_gpuWorld = value != 0;
		else if(key == "gs_shaders") CGSH_Hardware::g_shaderBatches = value != 0; //batches through one GLSL program (on; 0: vitaGL's fixed-function path)
		else if(key == "gpu_world_slots") CGSH_Hardware::g_gpuWorldSlots = value; //batches per world draw (1 on the Vita: GSH_Hardware.h)
		else if(key == "gpu_world_soa") CGSH_Hardware::g_gpuWorldSoa = value != 0; //world vertices one array per attribute (on)
		else if(key == "gpu_world_guard") CGSH_Hardware::g_gpuWorldGuard = value; //hundredths of a screen beyond the edge (200; 0: off)
		else if(key == "gs_ceiling") CGSH_Primitives::g_gsCeiling = value != 0; //G1 ceiling run: no draws or GPU transfers (pictures wrong)
		else if(key == "target_pool") CGSH_Hardware::g_targetPool = value != 0; //W1: reuse released render targets' GL objects (on)
		else if(key == "partial_relayout") CGSH_Hardware::g_partialRelayout = value != 0; //W1 (on)
		else if(key == "sprite_new_target") CGSH_Hardware::g_spriteCreatesTarget = value != 0; //W1 (on)
		else if(key == "strip_cover") CGSH_Hardware::g_stripCover = value != 0; //W1 (on)
		else if(key == "gpu_world_retained") Re4Vu1Hle::g_hashBatches = CGSH_Hardware::g_gpuWorldRetained = value != 0; //W2: world geometry kept on the GPU
		else if(key == "gpu_world_cache_mb") CGSH_Hardware::g_retainedBudgetMb = value; //W2 (24)
		else if(key == "gpu_world_runs") CGSH_Hardware::g_retainedRunsOn = value != 0; //W2 (on)
		else if(key == "gpu_world_merge") CGSH_Hardware::g_retainedMerge = value != 0; //consecutive retained batches with the same uniforms as one draw (on)
		else if(key == "direct_ring_ref") CVpu::g_directRingRef = value != 0; //threaded VU1: DIRECT packets stay in the VIF1 ring, the GS keeps its image data there (on)
		else if(key == "kick_preparse") CGIF::g_kickPreparse = value != 0; //threaded VU1: XGKICK packets parsed into GS writes on the worker, the relay appends them
		else if(key == "spu_steal_writes") CPS2VM::g_spuStealWrites = value != 0; //threaded SPU: a register read applies the queued writes itself instead of waiting for the mixer thread
		else if(key == "spu_reader_helps") CPS2VM::g_spuReaderHelps = value != 0; //threaded SPU: a register read does the queued writes and audio blocks itself when the mixer thread is not in one (on; 0 = wait for the mixer thread)
		else if(key == "vu1_idle_wait") Ee::CSubSystem::g_idleVu1Wait = value != 0; //threaded VU1: the EE idle waits for the worker instead of running emulated time on (off)
		else if(key == "import_call_cache") CIopBios::g_importCallCache = value != 0; //IOP module calls found by stub address, not by scan and name lookup (exact)
		else if(key == "dispatch_stubs") CBasicBlock::g_dispatchStubs = value != 0; //jr/jalr exits each get their own dispatch stub, so the branch predictor keeps their targets apart (off)
		else if(key == "direct_exits") CBasicBlock::g_directExits = value != 0; //linked JIT block exits as a direct b instead of ldr pc and a literal (exact; on)
		else if(key == "vu1_vblank_sync") Ee::CSubSystem::g_vblankVu1Sync = value != 0; //threaded VU1: wait for the worker at each vblank (off since 28 Nov: +9% RE4)
		else if(key == "gif_fast_packed") CGIF::g_fastPacked = value != 0; //GIF PACKED data by the loop with its state in registers (on)
		else if(key == "bulk_unpack") CVif::g_bulkUnpack = value != 0; //V4-32/V4-16 unpacks in runs from the source (on)
		else if(key == "bulk_unpack_neon") CVif::g_bulkUnpackNeon = value != 0;
		else if(key == "bulk_unpack_more") CVif::g_bulkUnpackMore = value != 0; //V3-32 and V4-8 unpacks in runs from the source too (on)
		else if(key == "gs_merged_submit") CGSHandler::g_mergedSubmit = value != 0; //RE4 world batch and the register writes before it as one GS call (on)
		else if(key == "gs_fast_registers") CGSH_Primitives::g_fastRegisters = value != 0; //GS thread: per-vertex registers by a direct loop (on)
		else if(key == "fine_timers") CGSH_Hardware::g_fineTimers = value != 0; //per primitive/batch timers in perf.csv (off: they cost a clock read each)
		else if(key == "gpu_world_debug") CGSH_Hardware::g_gpuWorldDebug = value; //4: no culling, 64: the other faces (diagnostics)
		else if(key == "gs_vertex_ring") CGSH_Hardware::g_vertexRing = value != 0; //with gs_shaders: vertices in GPU buffers (on)
		else if(key == "gs_vertex_ring_kb") CGSH_Hardware::g_vertexRingKb = static_cast<uint32>(value); //size of each of the four ring buffers (1024)
		else if(key == "re4_skip_dof") CGSH_Hardware::g_re4SkipDof = value; //RE4: draws left out after the depth blur starts (176)
		else if(key == "vu_no_clamp") { if(value) CVuBasicBlock::g_extraCompileHints |= VUShared::COMPILEHINT_NO_CLAMPING; else CVuBasicBlock::g_extraCompileHints &= ~VUShared::COMPILEHINT_NO_CLAMPING; }
		else if(key == "vu1_wait_on_stall") CVpu::g_waitOnVifStall = value != 0;
		else if(key == "vu1_async") CVpu::g_asyncVif1 = value != 0;                //VIF1 work on the VU1 thread (needs threaded_vu1)
		else if(key == "texture_page_hash_cache") CTextureCache::g_pageHashCache = value != 0; //texture hashes from per-page hashes kept until the page is written (on since 28 Nov: SH2 texHash 40 to 26 ms)
		else if(key == "vurec_sched") VuRec::g_scheduleMaxLive = static_cast<uint32_t>(value); //VuRec scheduler: vector pressure limit (10; 0 off)
		else if(key == "vurec_sched_gpr") VuRec::g_scheduleMaxLiveScalars = static_cast<uint32_t>(value); //VuRec scheduler: core register pressure limit (6; 0 off)
		else if(key == "vurec_pin") VuRec::g_pinPointer = value != 0; //VuRec: the VU memory pointer kept in r10 (on)
		else if(key == "vurec_spill_next") VuRec::g_spillNextUse = value != 0; //VuRec: full registers spill the value with the farthest next use (on)
		else if(key == "vurec_phi_hints") VuRec::g_phiHints = value != 0; //VuRec: phis and their arguments in one register where possible (on)
		else if(key == "vurec_promote_straight") VuRec::g_vu1PromoteStraight = value != 0; //VuRec: fields as SSA values in VU1 blocks without a loop too
		else if(key == "vurec_chain") VuRec::g_chaining = value != 0; //VuRec run mode: blocks chained (on)
		else if(key == "vurec_regions") VuRec::g_regions = value != 0; //VuRec: loops of blocks as one function (on)
		else if(key == "vurec_split_vstore") VuRec::g_splitConstVectorStores = value != 0; //VuRec: constant vector stores of word-read fields split (on)
		else if(key == "vurec_phi_const") VuRec::g_phiConstFold = value != 0; //VuRec: phis of equal constants folded (on)
		else if(key == "vurec_finite_more") VuRec::g_finiteMore = value != 0; //VuRec: more clamps of finite values dropped (on)
		else if(key == "vurec_clamp_lane") VuRec::g_clampBeforeLane = value != 0; //VuRec: one clamp per broadcast vector (on)
		else if(key == "vurec_mac_liveness") VuRec::g_macLiveness = value != 0; //VuRec: MAC flag updates nothing reads skipped (on)
		else if(key == "vuaot_known_masks") VuRec::g_programKnownMasks = value != 0; //vuaot: stall checks folded where the pending write masks are known (on)
		else if(key == "vuaot_mac_sink") VuRec::g_programMacSink = value != 0; //vuaot: MAC queue work a member leaves only at exits whose next code may read it (on)
		else if(key == "vuaot_sink_jumps") VuRec::g_programSinkJumps = value != 0; //vuaot: stores before a quota check block sunk onto its exit (off)
		else if(key == "vuaot_flag_scan") VuRec::g_programFlagScan = value != 0; //vuaot: flag ring scans folded across blocks (off)
		else if(key == "vurec_sticky_segments") VuRec::g_stickySegments = value != 0; //VuRec: sticky flags in groups ending at status readers (on)
		else if(key == "vurec_sticky_dead") VuRec::g_stickyDead = value != 0; //VuRec: no sticky flags while no status reader is loaded (off)
		else if(key == "vurec_lockstep") VuRec::g_lockstep = value != 0; //VuRec verify (vurec=2): its own flag state carried, observables compared
		else if(key == "vurec_time") VuRec::g_timeRuns = value != 0; //VuRec run mode: time in its code (vurec_summary.txt; off: costs a clock read per call)
		else if(key == "vurec_train") VuRec::g_trainExecutions = static_cast<uint32_t>(value); //VuRec run mode: executions profiled before chaining (100000)
		else if(key == "vurec_split_sticky") VuRec::g_splitSticky = value != 0; //VuRec: sticky flags as two OR chains (off)
		else if(key == "vurec_promote") VuRec::g_promoteFields = value != 0; //VuRec: fields as SSA values in loops (on)
		else if(key == "eerec") g_eerecMode = static_cast<int>(value); //EE recompiler: 1 run, 2 verify (off)
		else if(key == "eerec_singles") EeRec::g_singles = value != 0;   //EeRec: single blocks too (on)
		else if(key == "eerec_members") EeRec::g_maxMembers = static_cast<uint32_t>(value); //EeRec: blocks per trace (8)
		else if(key == "eerec_promote") EeRec::g_promote = value != 0; //EeRec traces: registers stored at the exits only (off)
		else if(key == "eerec_dispatch") EeRec::g_inlineDispatch = value != 0; //EeRec traces: exits look the next block up inline (on)
		else if(key == "eerec_quota_r9") EeRec::g_quotaR9 = value != 0; //EeRec traces: the cycle quota in r9 (on)
		else if(key == "eerec_regions") EeRec::g_regions = value != 0;   //EeRec: the JIT's multi-block regions (on); off: single blocks
		else if(key == "vuaot_background") g_vuaotBackground = value != 0; //vuaot: programs made on their own thread (on)
		else if(key == "vuaot_core") g_vuaotCore = static_cast<uint32_t>(value); //vuaot: that thread's core (3)
		else if(key == "vuaot_rebuilds") VuRec::g_programRebuilds = static_cast<uint32_t>(value); //vuaot: a program made again for learnt JR targets at most this often per boot (unlimited)
		else if(key == "vuaot") g_vuaotMode = static_cast<int>(value); //VU1 programs compiled whole: 1 run, 2 verify against the JIT (off; after re4_skin, which keeps its programs)
		else if(key == "vurec") g_vurecMode = static_cast<int>(value); //VU1 recompiler: 1 run, 2 verify against the JIT (off)
		else if(key == "vu_short_minmax") VUShared::g_shortComparable = value != 0; //MINI/MAX compare keys with one constant (same results; on since 28 Nov: SH2 VU1 366 to 351 ms)
		else if(key == "vu1_async_while_running") CVpu::g_asyncWhileRunning = value != 0; //the worker takes queued VIF1 data between a long program's slices (on)
		else if(key == "path3_past_stall") CVpu::g_path3PastStall = value != 0; //GIF DMA data queued behind a stalled VIF1 packet goes to the GIF (on)
		else if(key == "poll_loop_idle") CEeBasicBlock::g_pollLoopIdle = value != 0; //polling loops over several blocks (a timeout counter allowed) are idle (off: RE4 on the Vita 0.5 vs 3.9 game fps)
		else if(key == "image_sources") CGSHandler::g_imageSources = value != 0; //whole 16 bit image transfers kept as their textures' source (on)
		else if(key == "image_source_kb") CTextureCache::g_source16Bytes = static_cast<size_t>(value) << 10; //most KB of 16 bit image sources kept (1024)
		else if(key == "texture_tile_reset") CTextureCache::g_tileReset = value != 0; //a texture wider than its buffer drops only the tiles in written pages (on)
		else if(key == "poll_loop_flag") CEeBasicBlock::g_pollLoopFlag = value != 0; //polling loops over several blocks with no counter (a flag wait) are idle (on)
		else if(key == "idle_stretch") CPS2VM::g_idleStretch = std::max(1, static_cast<int>(value)); //slices while the EE and IOP are idle are up to N slices long, ending by the next event (8; 1: off)
		else if(key == "disk_ready_us") Iop::CCdvdfsv::g_diskReadyUs = static_cast<uint32>(value); //microseconds before sceCdDiskReady(0) replies (1000; Play!: 16666)
		else if(key == "idle_loop_skip") Ee::CSubSystem::g_idleLoopSkip = value != 0; //slices in the kernel's idle loop with nothing ready run no code (on)
		else if(key == "slice_start_interrupts") Ee::CSubSystem::g_sliceStartInterrupts = value != 0; //an interrupt raised between slices is taken after the first block (on)
		else if(key == "poll_loop_calls") CEeBasicBlock::g_pollLoopCalls = value != 0; //polling loops may call functions that only return a constant (on)
		else if(key == "vu1_async_path3_sync") CVpu::g_asyncPath3Sync = value != 0; //PATH3 waits for queued VIF1 work (on)
		else if(key == "vu1_async_path3_queue") CVpu::g_asyncPath3Queue = value != 0; //PATH3 data queued after VIF1 work instead of waiting for it (on)
		else if(key == "re4_vu1_hle") Re4Vu1Hle::Enable(value != 0); //RE4: world vertex program without VU1
		else if(key == "gs_frames_ahead") CGSHandler::g_framesAhead = value; //vblanks the emulation thread may lead the GS thread (2-4)
		else if(key == "re4_skin") CVpu::g_nativeProgram = (value != 0) ? std::function<bool(CVpu&, uint32)>(Re4Skin::Run) : nullptr; //RE4: skinning programs natively
		else if(key == "group_submit") Re4Vu1Hle::g_groupSubmit = value != 0; //consecutive world/skin batches as one GS call (on)
		else if(key == "fast_scope") EmuProfile::g_fastScope = value != 0; //profiler scopes find their thread by the thread register (on)
		else if(key == "gxm_drain_every") g_drainEvery = static_cast<uint32_t>(value); //timed sceGxmFinish after every Nth present (measuring only, 0)
		else if(key == "feed_compare") GsTransferWrite::g_compare = value != 0; //transfer writes compare old bytes (skips unchanged transfers; off since 28 Nov: SH2 feedWrite 110 to 41 ms)
		else if(key == "gs_wait_split") g_gsWaitSplit = value != 0; //GS sections split into running/ready/blocked samples (measuring, off)
		else if(key == "clip_reject") CGSH_Hardware::g_clipReject = value != 0; //world triangles wholly outside one clip plane skip the CPU clipper (exact; on)
		else if(key == "world_share_slots") CGSH_Hardware::g_worldShareSlots = value != 0; //world batches with the same constants share a draw (exact; on)
		else if(key == "strip_merge") CGSH_Hardware::g_stripMerge = value != 0; //a sprite redrawn for the next scissor column joins the previous draw (exact; on)
		else if(key == "world_uniforms_used") CGSH_Hardware::g_worldUniformsUsed = value != 0; //world draws upload only the uniform slots in use (exact; on)
		else if(key == "target_list") CGSH_Hardware::g_targetListFile = value ? std::fopen("ux0:data/VitaPS2/targets.txt", "w") : nullptr; //live render targets every 120 frames (diagnostics)
		else if(key == "target_pool_lru")CGSH_Hardware::g_targetPoolLru = value != 0; //full target pool drops its oldest entry; stale entries freed (on)
		else if(key == "target_pool_max_age") CGSH_Hardware::g_targetPoolMaxAge = static_cast<uint32_t>(value); //frames a pooled target may wait (300)
		else if(key == "target_pool_min_age") CGSH_Hardware::g_targetPoolMinAge = static_cast<uint32_t>(value); //frames before a pooled target is reused (1)
		else if(key == "strip_merge_opaque") CGSH_Hardware::g_stripMergeOpaque = value != 0; //opaque sprites continuing a strip cover merge too (exact; on)
		else if(key == "gpu_upload") CGSH_Hardware::g_gpuUpload = value != 0; //target rows uploaded by drawing a scratch texture (exact; on)
		else if(key == "target_pixels_neon") TargetPixels::g_neonColumns = value != 0; //32-bit target pixels moved by NEON per block column (exact; on)
		else if(key == "target_pixels_prefetch") TargetPixels::g_prefetchBlocks = static_cast<uint32_t>(value); //blocks ahead to prefetch (2)
		else if(key == "texture_index") CTextureCache::g_indexedLookup = value != 0; //texture cache lookups by key hash (exact; on)
		else if(key == "stale_relayout") CGSH_Hardware::g_staleRelayout = value != 0; //targets with stale rows copied into a new layout on the GPU, stale rows carried (on since 28 Nov: GS download 33 to 9 ms a game frame in RE4)
		else if(key == "gxm_readback_cached") Gpu::g_gxmReadBackCached = value != 0; //GXM: targets read back move to cached LPDDR (off)
		else if(key == "dirty_holes") CGSH_Hardware::g_dirtyHoles = value != 0; //rows read back from the middle of a dirty target become a hole (BLOCK_COHERENCY.md)
		else if(key == "block_coherency") CGSH_Hardware::g_blockCoherency = value != 0; //per-block stale/clean target tracking (docs/BLOCK_COHERENCY.md; off)
		else if(key == "resize_on_gpu") CGSH_Hardware::g_resizeOnGpu = value != 0; //target shrinks and trims copy rows by drawing (exact; on)
		else if(key == "fast_skin_loop") CGSH_Hardware::g_fastSkinLoop = value != 0; //skinning batch vertices by a loop of their own (exact; on)
		else if(key == "feed_prefetch") GsTransferWrite::g_prefetch = value != 0; //transfer writes prefetch the next blocks' source rows (on)
		else if(key == "feed_neon") GsTransferWrite::g_columns = value != 0; //PSMCT32 transfer blocks written by columns with NEON (exact; on)
		else if(key == "spu_adma_full_fast") Iop::CSubSystem::g_fastSpuAdmaFull = value != 0; //ADMA into a full input buffer answered without pausing the mixer (on)
		else if(key == "texture_lazy_texels") CTextureCache::g_lazyTexels = value != 0; //texture cache entries allocate their texels on first decode (on since 28 Nov: SH2 +4-12%)
		else if(key == "texture_lazy_budget") CTextureCache::g_lazyBudget = value != 0; //lazy texels count against the 48 MB budget when allocated
		else if(key == "gpu_texture_budget_mb") CGSH_Hardware::g_glTextureBudgetMb = value; //MB of GPU textures from GS memory, least recently used go past it (0: no limit)
		else if(key == "alloc_track") FastNewSetTracking(value != 0); //blocks over 256 bytes noted by caller, bigalloc.txt every 5 s (diagnostics; costs a lock per allocation)
		else if(key == "feed_prefetch_dest") GsTransferWrite::g_prefetchDest = value != 0; //transfer writes prefetch the GS memory block 2 ahead for writing (off until measured)
		else if(key == "direct_prefetch") CVpu::g_directPrefetch = value != 0; //the worker's DIRECT copies prefetch their source (off until measured)
		else if(key == "vif_stat_nowait") CVpu::g_vifStatNoWait = value != 0; //measurement only: VIF status reads do not wait for the VU1 worker (not exact)
		else if(key == "vif_ref_hold") CVpu::g_refHold = value != 0; //off only to measure: zero copy's DMA end does not wait for the worker
		else if(key == "vif_zero_copy") CVpu::g_vifZeroCopy = value != 0; //VIF1 DMA data from EE RAM read in place by the VU1 thread (off)
		else if(key == "vif_copier") CVpu::g_vifCopier = value != 0; //VIF1 DMA data from EE RAM copied into the ring by a thread on core 3 (on)
		else if(key == "vif1_chain_thread") CDMAC::g_chainThread = value != 0; //VIF1 source chains walked on a thread of their own (asynchronous VIF1)
		else if(key == "vif1_chain_budget") CDMAC::g_chainBudget = static_cast<int32>(value); //EE cycles the EE runs on before it waits for a walk (6,000,000)
		else if(key == "vif_copier_min") CVpu::g_copierMin = value; //smaller transfers copied by the EE thread at once (64)
		else if(key == "vif_copier_spin_us") CVpu::g_copierSpinUs = value; //the copier spins this long for new jobs before it sleeps (2000)
		else if(key == "vif_dbf_predict") CVif::g_vifDbfPredict = static_cast<int>(value); //VIF1_STAT from the queued commands (1), or checked against the waited value (2) (0)
		else if(key == "vif_source_prefetch") CVpu::g_vifSourcePrefetch = value != 0; //the EE thread prefetches VIF1 source data ahead of its copy (off until measured)
		else if(key == "ring_prefetch") CVpu::g_ringPrefetch = value != 0; //the EE thread prefetches the VIF1 ring lines after each record (off until measured)
		else if(key == "unpack_prefetch") CVif::g_unpackPrefetch = value != 0; //bulk unpacks and the next ring record prefetched (on)
		else if(key == "direct_pool") CVpu::g_directPool = value != 0; //DIRECT packets in reused shared buffers (exact; on)
		else if(key == "dma_chain_prefetch") Dmac::CChannel::g_chainPrefetch = value != 0; //DMA source chains prefetch the next tag and its data (off until measured)
		else if(key == "vu0_macro_flags") CCOP_VU::g_macroFlagRuns = value != 0; //VU0 macro FMAC runs skip the MAC update but the last (exact; on)
		else if(key == "vu0_vector_moves") CCOP_VU::g_vectorMoves = value != 0; //QMFC2/QMTC2 as one 128-bit move: VF registers stay in NEON registers (CCOP_VU::g_vectorMoves)
		else if(key == "readback_neon_check") CGSH_Hardware::g_readbackNeonCheck = value != 0; //each direct read-back also read by glReadPixels, differences counted (perf.csv rb_neon_differ)
		else if(key == "readback_neon") CGSH_Hardware::g_readbackNeon = value != 0; //read-backs copy the target's texture memory with NEON block loads (exact; on)
		else if(key == "pump_keep_batch") CGSH_Hardware::g_pumpKeepBatch = value != 0; //the GS batch stays open across pumps, flushed at flips (exact on the PC; off until measured)
		else if(key == "clut_load_keep_batch") CGSH_Hardware::g_clutLoadKeepBatch = value != 0; //CLUT loads end the batch only when a target holds CLUT memory or the CLUT changes (exact; on)
		else if(key == "vif_merge") CVpu::g_asyncMerge = value != 0; //DMA tag records joined with their data records in the VIF1 ring (exact; on)
		else if(key == "vif_ring_kb") CVpu::g_asyncRingSize = static_cast<uint32>(value) * 1024; //VIF1 ring size in KB (power of 2, >= 128; 8192)
		else if(key == "image_no_copy") CGSHandler::g_imageNoCopy = value != 0; //DIRECT image data to the GS thread without a copy (exact; on)
		else if(key == "texture_page_hash") CTextureCache::g_exactPageHash = value != 0; //hash only the pages a texture reads (exact; on)
		else if(key == "alpha_clut_reuse") CGSH_Hardware::g_alphaClutReuse = value != 0; //alpha CLUT results reused while no target alpha changed (exact; on)
		else if(key == "solid_readback") CGSH_Hardware::g_solidReadback = value != 0; //read-backs of solid-filled targets write the colour (exact; on)
		else if(key == "strip_merge_marks") CGSH_Hardware::g_stripMergeMarks = value != 0; //merged sprite columns mark their pixels dirty (on)
		else if(key == "solid_upload") CGSH_Hardware::g_solidUpload = value != 0; //uploads of solid GS memory drawn from one pixel (exact; on)
		else if(key == "batch_pool") Re4Vu1::g_batchPool = value != 0; //world batches reused from a pool (exact; on)
		else if(key == "clut_hash_on_load") CGSH_Hardware::g_clutHashOnLoad = value != 0; //the CLUT hashed only when TEX0 loads it (exact; on)
		else if(key == "skin_prefetch") CGSH_Hardware::g_skinPrefetch = value != 0; //skinning loop prefetches 8 vertices ahead (exact; on)
		else if(key == "end_on_worker") Re4Vu1::g_endOnWorker = value != 0; //world batch ends projected where the batch is built (exact; on)
		else if(key == "world_scratch") CGSH_Hardware::g_worldScratch = value != 0; //world slot vertices written into vitaGL stream buffer memory (off: crashed the Vita)
		else if(key == "readback_finish") CGSH_Hardware::g_readbackFinish = value != 0; //the GPU finished before every target read-back (diagnostics; off: 13 to 55 ms of read-backs per game frame)
		else if(key == "solid_readback_check") CGSH_Hardware::g_solidReadbackCheck = value != 0; //solid read-backs also read the GPU and count differences (diagnostics)
		else if(key == "mailbox_batch") CMailBox::g_batched = value != 0; //mailboxes received in batches, senders wake only a waiting receiver (exact; on)
		else if(key == "gpu_skin") Re4Skin::g_gpuSkin = value != 0; //RE4: one-matrix skinning batches drawn by the GPU world path (off)
		else if(key == "vu1_stats") EmuProfile::g_vu1Programs.enabled = value != 0; //vu1prog.txt every 10 s
		else if(key == "spu_fast_reads") Iop::CSubSystem::g_fastSpuLevelReads = value != 0;
	}

	// What the first-boot tuner found for a game (CAutoTuner).
	std::string AutoTunePathFor(const std::string& gamePath)
	{
		auto slash = gamePath.find_last_of('/');
		return std::string(SETTINGS_PATH) + "/" + gamePath.substr(slash + 1) + ".auto.ini";
	}

	bool ApplySettingsFile(GAME_SETTINGS& settings, const std::string& path)
	{
		std::ifstream file(path);
		if(!file) return false;
		std::string line;
		while(std::getline(file, line))
		{
			auto eq = line.find('=');
			if(eq == std::string::npos) continue;
			ApplySetting(settings, line.substr(0, eq), line.substr(eq + 1));
		}
		return true;
	}

	// Defaults, then the bundled per-game profile, then what the first-boot
	// tuner found, then the player's choices.
	GAME_SETTINGS LoadSettings(const std::string& gamePath, const CGameProfiles::PROFILE* profile, bool& tuned, bool& playerFile)
	{
		GAME_SETTINGS settings;
		if(profile)
		{
			for(const auto& [key, value] : *profile) ApplySetting(settings, key, value);
		}
		bool threadedVu1 = settings.threadedVu1;
		tuned = ApplySettingsFile(settings, AutoTunePathFor(gamePath));
		settings.threadedVu1 = threadedVu1; //older tuning files chose it; it is on for every game now (the player's own setting still applies)
		playerFile = ApplySettingsFile(settings, SettingsPathFor(gamePath));
		return settings;
	}

	void SaveAutoTune(const std::string& gamePath, const CAutoTuner& tuner)
	{
		std::ofstream file(AutoTunePathFor(gamePath));
		file << "# first-boot tuning: " << tuner.GetFinalFps() << " emulated fps\n"
		     << "threaded_vu1=" << (tuner.GetChoice().threadedVu1 ? 1 : 0) << "\n"
		     << "frame_skip=" << tuner.GetChoice().frameSkip << "\n";
	}

	void SaveSettings(const std::string& gamePath, const GAME_SETTINGS& settings)
	{
		std::ofstream file(SettingsPathFor(gamePath));
		file << "ee_cycle_rate=" << settings.eeCycleRate << "\n"
		     << "interlaced=" << (settings.interlaced ? 1 : 0) << "\n"
		     << "frame_skip=" << settings.frameSkip << "\n"
		     << "show_stats=" << (settings.showStats ? 1 : 0) << "\n"
		     << "stretch=" << (settings.stretch ? 1 : 0) << "\n"
		     << "software_renderer=" << (settings.softwareRenderer ? 1 : 0) << "\n"
		     << "threaded_vu1=" << (settings.threadedVu1 ? 1 : 0) << "\n"
		     << "safe_jit=" << (settings.safeJit ? 1 : 0) << "\n"
		     << "threaded_spu=" << (settings.threadedSpu ? 1 : 0) << "\n";
	}

	// eeCycleRate 0 (Auto) runs at the rate the auto controller picked.
	CEmuSession::SPEED_HACKS ToSpeedHacks(const GAME_SETTINGS& settings, const CAutoCycleRate& autoRate)
	{
		CEmuSession::SPEED_HACKS hacks;
		hacks.eeCycleRatePercent = (settings.eeCycleRate == 0) ? autoRate.GetRate() : settings.eeCycleRate;
		hacks.interlacedRendering = settings.interlaced;
		hacks.frameSkip = settings.frameSkip;
		hacks.threadedVu1 = settings.threadedVu1;
		hacks.threadedSpu = settings.threadedSpu;
		return hacks;
	}

	// The emulated display: a region of a GL texture.
	struct SCREEN
	{
		GLuint texture = 0;
		uint32_t textureWidth = 0, textureHeight = 0;
		uint32_t x = 0, y = 0, width = 0, height = 0;
	};

	void DrawScreen(const SCREEN& screen, bool stretch)
	{
		if(!screen.texture || (screen.width == 0) || (screen.height == 0)) return;
		float dstH = static_cast<float>(SCREEN_HEIGHT);
		float dstW = stretch ? static_cast<float>(SCREEN_WIDTH) : dstH * 4.0f / 3.0f;
		Gfx::Image(screen.texture, screen.textureWidth, screen.textureHeight, static_cast<float>(screen.x),
		           static_cast<float>(screen.y), static_cast<float>(screen.width), static_cast<float>(screen.height),
		           (SCREEN_WIDTH - dstW) / 2.0f, 0, dstW, dstH, true);
	}

	// Returns true if the player chose to quit to the game list.
	bool RunPauseMenu(CEmuSession& session, GAME_SETTINGS& settings, const SCREEN& screen, const CAutoCycleRate& autoRate)
	{
		static const uint32_t eeRates[] = {0, 50, 60, 75, 90, 100, 130};
		constexpr int eeRateCount = sizeof(eeRates) / sizeof(eeRates[0]);
		enum ITEM
		{
			ITEM_RESUME,
			ITEM_EE_RATE,
			ITEM_INTERLACED,
			ITEM_FRAMESKIP,
			ITEM_STRETCH,
			ITEM_STATS,
			ITEM_RENDERER,
			ITEM_VU1_THREAD,
			ITEM_SPU_THREAD,
			ITEM_SAFE_JIT,
			ITEM_QUIT,
			ITEM_COUNT
		};
		session.Pause();
		int selected = 0;
		uint32_t previous = ~0u;
		bool quit = false;
		while(true)
		{
			auto input = ReadInput(previous);
			if(input.pressed & SCE_CTRL_DOWN) selected = (selected + 1) % ITEM_COUNT;
			if(input.pressed & SCE_CTRL_UP) selected = (selected + ITEM_COUNT - 1) % ITEM_COUNT;
			int delta = (input.pressed & SCE_CTRL_RIGHT) ? 1 : (input.pressed & SCE_CTRL_LEFT) ? -1 : 0;
			if(input.pressed & SCE_CTRL_CROSS) delta = 1;
			if(input.pressed & SCE_CTRL_CIRCLE) break;
			if(delta != 0)
			{
				switch(selected)
				{
				case ITEM_RESUME:
					if(input.pressed & SCE_CTRL_CROSS) goto done;
					break;
				case ITEM_EE_RATE:
				{
					int index = 0;
					for(int i = 0; i < eeRateCount; i++)
						if(eeRates[i] == settings.eeCycleRate) index = i;
					index = std::clamp(index + delta, 0, eeRateCount - 1);
					settings.eeCycleRate = eeRates[index];
				}
				break;
				case ITEM_INTERLACED: settings.interlaced = !settings.interlaced; break;
				case ITEM_FRAMESKIP: settings.frameSkip = static_cast<uint32_t>(std::clamp<int>(static_cast<int>(settings.frameSkip) + delta, 0, 3)); break;
				case ITEM_STRETCH: settings.stretch = !settings.stretch; break;
				case ITEM_STATS: settings.showStats = !settings.showStats; break;
				case ITEM_RENDERER: settings.softwareRenderer = !settings.softwareRenderer; break;
				case ITEM_VU1_THREAD: settings.threadedVu1 = !settings.threadedVu1; break;
				case ITEM_SPU_THREAD: settings.threadedSpu = !settings.threadedSpu; break;
				case ITEM_SAFE_JIT: settings.safeJit = !settings.safeJit; break;
				case ITEM_QUIT:
					if(input.pressed & SCE_CTRL_CROSS)
					{
						quit = true;
						goto done;
					}
					break;
				}
			}

			{
				char lines[ITEM_COUNT][96];
				std::snprintf(lines[ITEM_RESUME], 96, "Resume");
				if(settings.eeCycleRate == 0)
					std::snprintf(lines[ITEM_EE_RATE], 96, "EE cycle rate: Auto, now %u%%  (lowered while the EE is the bottleneck)", autoRate.GetRate());
				else
					std::snprintf(lines[ITEM_EE_RATE], 96, "EE cycle rate: %u%%  (lower = faster, may slow game logic)", settings.eeCycleRate);
				std::snprintf(lines[ITEM_INTERLACED], 96, "Interlaced rendering: %s  (software renderer)", settings.interlaced ? "On" : "Off");
				std::snprintf(lines[ITEM_FRAMESKIP], 96, "Frame skip: %u", settings.frameSkip);
				std::snprintf(lines[ITEM_STRETCH], 96, "Aspect: %s", settings.stretch ? "Stretch 16:9" : "4:3");
				std::snprintf(lines[ITEM_STATS], 96, "Performance overlay: %s", settings.showStats ? "On" : "Off");
				std::snprintf(lines[ITEM_RENDERER], 96, "Renderer: %s  (applies when the game restarts)", settings.softwareRenderer ? "Software" : "GPU");
				std::snprintf(lines[ITEM_VU1_THREAD], 96, "VU1 on its own core: %s  (faster 3D; turn off if a game glitches)", settings.threadedVu1 ? "On" : "Off");
				std::snprintf(lines[ITEM_SPU_THREAD], 96, "Audio on its own core: %s  (faster; turn off if sound glitches)", settings.threadedSpu ? "On" : "Off");
				std::snprintf(lines[ITEM_SAFE_JIT], 96, "Safe JIT: %s  (slower; try if a game hangs - applies on restart)", settings.safeJit ? "On" : "Off");
				std::snprintf(lines[ITEM_QUIT], 96, "Quit to game list");

				BeginFrame();
				DrawScreen(screen, settings.stretch);
				Gfx::Rect(90, 60, 780, 440, Gfx::Rgba(10, 12, 24, 220));
				Gfx::Text(120, 100, COLOR_ACCENT, 1.1f, "Paused");
				for(int i = 0; i < ITEM_COUNT; i++)
				{
					int y = 135 + i * 27;
					if(i == selected) Gfx::Rect(110, y - 21, 740, 27, COLOR_SELECTION);
					Gfx::Text(125, y, (i == selected) ? COLOR_WHITE : COLOR_GREY, 0.8f, lines[i]);
				}
				Gfx::Text(120, 480, COLOR_GREY, 0.7f, "LEFT/RIGHT: change   X: select   O: resume");
				EndFrame();
			}
		}
	done:
		session.SetSpeedHacks(ToSpeedHacks(settings, autoRate));
		if(!quit) session.Resume();
		return quit;
	}

	std::vector<std::string> ScanGames()
	{
		// The games folder and one level of subfolders; a .bin with a .cue is listed once (the .cue)
		auto games = GameScan::Scan(GAMES_PATH, [](const std::string& path) {
			return CEmuSession::IsBootableExecutable(path) || CEmuSession::IsBootableDiscImage(path);
		});
		games.insert(games.begin(), BUILTIN_TEST_NAME);
		return games;
	}

	// Runs the GS benchmark (software renderer, then GPU renderer) on the
	// device and shows/saves the results.
	void RunBenchmarkScreen()
	{
		std::vector<std::string> lines;
		auto draw = [&](const char* status) {
			BeginFrame();
			Gfx::Text(30, 45, COLOR_ACCENT, 1.2f, "GS benchmark (Mpix/s)  build " VITAPS2_BUILD);
			for(size_t i = 0; i < lines.size(); i++)
			{
				Gfx::Text(30, 80 + static_cast<int>(i) * 20, COLOR_WHITE, 0.7f, lines[i].c_str());
			}
			Gfx::Text(30, 525, COLOR_GREY, 0.8f, status);
			EndFrame();
		};

		FILE* file = std::fopen(BENCHMARK_PATH, "w");
		if(file) std::fprintf(file, "build %s\n", VITAPS2_BUILD);
		auto addHeader = [&](const char* header) {
			lines.push_back(header);
			if(file) std::fprintf(file, "%s\n", header);
			draw("Running... (about 20 seconds)");
		};
		auto addResult = [&](const GS_BENCHMARK_RESULT& result) {
			char line[128];
			std::snprintf(line, sizeof(line), "%-46s %7.1f  (%5.1f frames/s)", result.name.c_str(), result.mpixelsPerSecond, result.framesPerSecond);
			lines.push_back(line);
			if(file) std::fprintf(file, "%s\n", line);
			std::printf("benchmark: %s\n", line);
			draw("Running... (about 20 seconds)");
		};
		for(uint32_t threads : {1u, 3u})
		{
			char header[64];
			std::snprintf(header, sizeof(header), "-- software renderer, %u thread(s) --", threads);
			addHeader(header);
			RunGsBenchmark(1.0, threads, addResult);
		}
		addHeader("-- GPU renderer (what games use by default) --");
		RunGsHardwareBenchmark(1.0, addResult);
		if(file) std::fclose(file);

		uint32_t previous = ~0u;
		while(true)
		{
			auto input = ReadInput(previous);
			if(input.pressed & (SCE_CTRL_CROSS | SCE_CTRL_CIRCLE)) break;
			draw("Saved to ux0:data/VitaPS2/benchmark.txt - press X to go back");
		}
	}

	// Returns the full path of the selected game, or an empty string to quit.
	std::string RunBrowser()
	{
		auto games = ScanGames();
		int selected = 0;
		int scroll = 0;
		const int visible = 12;
		uint32_t previous = ~0u;

		while(true)
		{
			auto input = ReadInput(previous);
			int count = static_cast<int>(games.size());
			if(count > 0)
			{
				if(input.pressed & SCE_CTRL_DOWN) selected = (selected + 1) % count;
				if(input.pressed & SCE_CTRL_UP) selected = (selected + count - 1) % count;
				if(input.pressed & SCE_CTRL_RIGHT) selected = std::min(selected + visible, count - 1);
				if(input.pressed & SCE_CTRL_LEFT) selected = std::max(selected - visible, 0);
				if(input.pressed & SCE_CTRL_CROSS)
				{
					if(games[selected] == BUILTIN_TEST_NAME) return BUILTIN_TEST;
					return std::string(GAMES_PATH) + "/" + games[selected];
				}
			}
			if(input.pressed & SCE_CTRL_TRIANGLE)
			{
				games = ScanGames();
				selected = 0;
			}
			if(input.pressed & SCE_CTRL_START) return std::string();
			if(input.pressed & SCE_CTRL_SELECT)
			{
				RunBenchmarkScreen();
				previous = ~0u;
			}

			if(selected < scroll) scroll = selected;
			if(selected >= scroll + visible) scroll = selected - visible + 1;

			float seconds = static_cast<float>(sceKernelGetProcessTimeWide() % 100000000000ULL) / 1000000.0f;
			BeginFrame();
			Theme::Browser(games, selected, scroll, visible, seconds, "PlayStation 2 emulator  build " VITAPS2_BUILD, GAMES_PATH);
			EndFrame();
		}
	}

	// G3 (docs/PATH_TO_30FPS.md): every VIF1 transfer of two whole game frames, to see whether
	// geometry comes from the same EE addresses each frame. Autostart vif1_log=S arms it at
	// second S; it starts at the next game frame and writes vif1log.txt:
	// "frame address qwc tag hash" per transfer (hash: XXH3 of the transfer's data).
	namespace Vif1Log
	{
		struct ENTRY
		{
			uint32 frame, address, qwc;
			bool tag;
			uint64 hash;
		};
		uint32_t g_afterSeconds = 0;
		std::atomic<int> g_state{0}; //0 off, 1 waiting for a new frame, 2 recording, 3 done, 4 written
		uint32 g_startFrame = 0;
		std::vector<ENTRY> g_entries;

		void Hook(uint32 address, uint32 qwc, bool tag, const uint8* data)
		{
			uint32 frame = CGSH_Hardware::g_gameFrames;
			int state = g_state.load();
			if(state == 1)
			{
				if(frame == g_startFrame) return;
				g_startFrame = frame;
				g_state = state = 2;
			}
			if(state != 2) return;
			uint32 index = frame - g_startFrame;
			if((index >= 2) || (g_entries.size() >= 100000))
			{
				g_state = 3;
				return;
			}
			g_entries.push_back({index, address, qwc, tag, XXH3_64bits(data, static_cast<size_t>(qwc) * 16)});
		}

		void Poll(uint64 seconds)
		{
			if((g_afterSeconds != 0) && (g_state.load() == 0) && (seconds >= g_afterSeconds))
			{
				g_entries.reserve(100000);
				g_startFrame = CGSH_Hardware::g_gameFrames;
				g_state = 1;
				CVif1::g_dmaLog = &Hook;
			}
			if(g_state.load() == 3)
			{
				CVif1::g_dmaLog = nullptr;
				if(FILE* file = std::fopen(VITAPS2_DATA_DIR "/vif1log.txt", "w"))
				{
					for(const auto& e : g_entries)
						std::fprintf(file, "%u %08X %u %d %016llX\n", e.frame, e.address, e.qwc, e.tag ? 1 : 0, static_cast<unsigned long long>(e.hash));
					std::fclose(file);
				}
				g_state = 4;
			}
		}
	}

	CGSH_Hardware* GetHardwareGs(CEmuSession* session)
	{
		return session ? static_cast<CGSH_Hardware*>(session->GetVm()->GetGSHandler()) : nullptr;
	}

	const CGameProfiles& GetGameProfiles()
	{
		static CGameProfiles profiles;
		static bool loaded = false;
		if(!loaded)
		{
			loaded = true;
			if(profiles.Load("app0:game_profiles.ini"))
				std::printf("game profiles: %u\n", static_cast<unsigned int>(profiles.GetCount()));
		}
		return profiles;
	}

	void RunGame(const std::string& gamePath, const AUTOSTART* autostart = nullptr)
	{
		// A lone .bin of raw CD sectors boots through a cue sheet written for it
		const std::string path = GameScan::PrepareDiscPath(gamePath, std::string(DATA_PATH) + "/cue");
		const std::string discSerial = CEmuSession::GetDiscSerial(path);
		const auto* profile = discSerial.empty() ? nullptr : GetGameProfiles().Find(discSerial);
		std::string gameName;
		if(profile)
		{
			auto name = profile->find("name");
			if(name != profile->end()) gameName = name->second;
		}
		std::printf("booting %s serial '%s' profile %s\n", path.c_str(), discSerial.c_str(),
		            profile ? (gameName.empty() ? "yes" : gameName.c_str()) : "none");
		bool tuned = false, playerFile = false;
		GAME_SETTINGS settings = LoadSettings(path, profile, tuned, playerFile);
		ApplyCpuClock(); //cpu_mhz from the game's settings (autostart's are applied below, then again)
		// First boot of a game the player has not configured: try the speed
		// settings that help some games and hurt others (scripted runs only with
		// auto_tune=1, so experiments keep their settings).
		bool autoTune = !tuned && !playerFile;
		std::FILE* perfFile = nullptr;
		if(autostart)
		{
			for(const auto& [key, value] : autostart->settings) ApplySetting(settings, key, value);
			ApplyCpuClock();
			bool tuneRequested = std::any_of(autostart->settings.begin(), autostart->settings.end(),
			                                 [](const auto& setting) { return (setting.first == "auto_tune") && (setting.second == "1"); });
			autoTune = autoTune && tuneRequested;
			perfFile = std::fopen(PERF_PATH, "w");
			if(FILE* selfTest = std::fopen(VITAPS2_DATA_DIR "/selftest.txt", "w"))
			{
				//Code paths only this build runs (NEON): checked here against the plain ones
				{
					//The test checks the "changed" result too: with the comparing writes, whatever
					//feed_compare the game profile set
					bool savedCompare = GsTransferWrite::g_compare;
					GsTransferWrite::g_compare = true;
					std::fprintf(selfTest, "psmt4 blocks: %u of 2000 differ\n", GsTransferWrite::SelfTestPsmt4Blocks(2000));
					GsTransferWrite::g_compare = savedCompare;
				}
				std::fprintf(selfTest, "target pixels: %u of 100 differ\n", TargetPixels::SelfTest(100));
				{
					//Host to local transfer writes into a 4 MB GS memory: compare-and-store against store
					//only (feed_compare), and a plain memcpy of the same bytes, in ns per byte
					std::vector<uint8> ram(0x400000 + 0x100, 0), source(128 * 64 * 4);
					for(size_t i = 0; i < source.size(); i++) source[i] = static_cast<uint8>(i * 7 + 3);
					auto clock = []() -> uint64 { return sceKernelGetProcessTimeWide(); };
					const uint32 transfers = 400;
					for(int pass = 0; pass < 2; pass++)
					{
						double ct32[2], t4[2];
						for(int compare = 1; compare >= 0; compare--)
						{
							ct32[compare] = GsTransferWrite::TimeTransfers<CGsPixelFormats::STORAGEPSMCT32>(ram.data(), source.data(), 128, 64, transfers, compare != 0, clock) * 1000.0 / (transfers * 128.0 * 64 * 4);
							t4[compare] = GsTransferWrite::TimeTransfers<CGsPixelFormats::STORAGEPSMT4>(ram.data(), source.data(), 128, 64, transfers, compare != 0, clock) * 1000.0 / (transfers * 128.0 * 64 / 2);
						}
						uint64 copyStart = sceKernelGetProcessTimeWide();
						for(uint32 n = 0; n < transfers; n++) std::memcpy(ram.data() + (n * 0x8000) % (0x400000 - 0x40000), source.data(), 0x8000);
						double copy = (sceKernelGetProcessTimeWide() - copyStart) * 1000.0 / (transfers * 32768.0);
						std::fprintf(selfTest, "transfer writes ns/byte (pass %d): ct32 compare %.2f store %.2f, psmt4 compare %.2f store %.2f, memcpy %.2f\n", pass, ct32[1], ct32[0], t4[1], t4[0], copy);
					}
					{
						//Render target pixels <-> GS memory (uploads read, read-backs write), 512x448 PSMCT32,
						//in ns per pixel; and a 512x448 RGBA copy for scale
						std::vector<uint32> pixels(512 * 448), copy(512 * 448);
						for(size_t i = 0; i < pixels.size(); i++) pixels[i] = static_cast<uint32>(i * 2654435761u);
						uint32 savedPrefetch = TargetPixels::g_prefetchBlocks;
						const uint32 prefetchValues[4] = {0, 1, 2, 4};
						for(int pass = 0; pass < 4; pass++)
						{
							TargetPixels::g_prefetchBlocks = prefetchValues[pass];
							uint64 t0 = sceKernelGetProcessTimeWide();
							for(int n = 0; n < 8; n++) TargetPixels::Write(ram.data(), CGSHandler::PSMCT32, 0x100000 + (n % 4) * 0x80000, 8, 0, 0, 512, 448, pixels.data());
							uint64 t1 = sceKernelGetProcessTimeWide();
							for(int n = 0; n < 8; n++) TargetPixels::Read(ram.data(), CGSHandler::PSMCT32, 0x100000 + (n % 4) * 0x80000, 8, 0, 0, 512, 448, pixels.data());
							uint64 t2 = sceKernelGetProcessTimeWide();
							for(int n = 0; n < 8; n++) std::memcpy(copy.data(), pixels.data(), 512 * 448 * 4);
							uint64 t3 = sceKernelGetProcessTimeWide();
							double px = 8.0 * 512 * 448;
							std::fprintf(selfTest, "target pixels ns/pixel (prefetch %u blocks): write (read-back) %.2f, read (upload) %.2f, memcpy %.2f\n", prefetchValues[pass], (t1 - t0) * 1000.0 / px,
							             (t2 - t1) * 1000.0 / px, (t3 - t2) * 1000.0 / px);
						}
						TargetPixels::g_prefetchBlocks = savedPrefetch;
						std::fprintf(selfTest, "target pixels NEON column layout: ct32 %d ct24 %d (on %d)\n", TargetPixels::GetBlockLayout(CGSHandler::PSMCT32).columns32 ? 1 : 0,
						             TargetPixels::GetBlockLayout(CGSHandler::PSMCT24).columns32 ? 1 : 0, TargetPixels::g_neonColumns ? 1 : 0);
					}
				}
				{
					//Profiler scope cost: thread_local (emulated on the Vita) against the thread register
					uintptr_t savedKey = EmuProfile::g_eeThreadKey;
					bool savedFast = EmuProfile::g_fastScope;
					EmuProfile::g_eeThreadKey = EmuProfile::CurrentThreadKey();
					double us[2] = {};
					for(int fast = 0; fast < 2; fast++)
					{
						EmuProfile::g_fastScope = (fast != 0);
						uint64_t start = sceKernelGetProcessTimeWide();
						for(int i = 0; i < 200000; i++)
						{
							EmuProfile::CScope scope(EmuProfile::SECTION_VIF_QUEUE);
							__asm__ volatile("" ::: "memory");
						}
						us[fast] = static_cast<double>(sceKernelGetProcessTimeWide() - start);
					}
					uintptr_t otherKey = 0;
					std::thread([&otherKey]() { otherKey = EmuProfile::CurrentThreadKey(); }).join();
					std::fprintf(selfTest, "profiler scope: thread_local %.0f ns, thread register %.0f ns; keys main %08X other %08X\n", us[0] * 1000.0 / 200000,
					             us[1] * 1000.0 / 200000, static_cast<unsigned>(EmuProfile::g_eeThreadKey), static_cast<unsigned>(otherKey));
					EmuProfile::g_eeThreadKey = savedKey;
					EmuProfile::g_fastScope = savedFast;
				}
				std::fclose(selfTest);
			}
			if(perfFile)
			{
				std::fprintf(perfFile, "t,vm_fps,out_fps,ee_idle,ee_rate");
				for(unsigned int i = 0; i < EmuProfile::SECTION_COUNT; i++) std::fprintf(perfFile, ",ps2_%s", EmuProfile::GetSectionName(i));
				std::fprintf(perfFile, ",spu_full_waits,spu_read_waits,ipu_idec,ipu_bdec,ipu_out_kb,ipu_stalls,audio_underruns,audio_tempo");
				std::fprintf(perfFile, ",jit_blocks,jit_writes,jit_write_ms,jit_alloc_ms,jit_free_ranges,jit_translate_ms,jit_finish_ms,jit_install_ms,jit_guest_instr,jit_code_kb,jit_opt_ms,jit_alloc_regs_ms,jit_codegen_ms,jit_statements");
				std::fprintf(perfFile, ",gpu_pump_ms,gpu_gl_ms,gpu_tex_ms,gpu_xfer_ms,gpu_disp_ms,present_ms,gpu_draws,gpu_tex_up,gpu_rt_up,gpu_rt_dl,up_gl_ms,up_kpix,dl_gl_ms,dl_kpix,f_targets_new,f_xfer_in,f_xfer_out,f_xfer_local,rt_deferred,rt_skip_rows,xfer_same,idle_intc_gs_t1_ipu_dstat_chcr_vifgif,idle_chcr_d0_x_d1_x_d2_x_d3_d4_d5_d6_d8_d9,vif1_kqw,vif1_empty,vif_vu_waits,vif_vu_giveups,unpack_k_s32_s16_s8_x_v2_32_16_8_x_v3_32_16_8_x_v4_32_16_8_5,unpack_k_masked,unpack_k_mode,unpack_k_cycle,threads,heap_used_mb,heap_free_mb,jit_pool_kb,jit_flushes,mpeg_pictures,tex_decode_ms,tex_gl_ms,mpeg_wait_ms,mpeg_decode_ms,mpeg_starved,disc_ms,disc_reads,vu_sync_ms,spu_wait_ms,mailbox_wait_ms,limiter_ms,dispatch_ee,dispatch_iop,gpu_pic_up,iop_cross_ee,iop_cross_iop");
				//The IOP thread's sections (iop_thread)
				for(unsigned int i = 0; i < EmuProfile::SECTION_COUNT; i++) std::fprintf(perfFile, ",iopt_%s", EmuProfile::GetSectionName(i));
				std::fprintf(perfFile, ",iop_inline_drains,iopt_busy_ms,iopt_sleep_ms,iopt_wake_latency_ms,iopt_wake_requests,iopt_wakes,iop_lag_ms,iop_lag_waits,iop_drain_ms,iop_drain_waits,iopt_spin_ms,tier2_regions,tier2_failed,tier2_instr,tier2_code_kb,tier2_ms,tier2_inlined,gpu_parts,game_fps,battery_pct,charging,battery_temp_c,arm_mhz,core3,gs_feed_ms,gs_feed_calls,gs_feed_kb,gs_regs_ms,gs_reg_calls,gs_reg_writes,gs_mail_calls,world_ms,targets_pooled,gs_send_ms,gs_send_calls,vif1_readback_ms,vif1_readbacks,vif1_readback_kb,gs_wait_ms,gs_wait_calls,world_hits,world_misses,world_cache_mb,gl_free_mb,gl_free_min_mb,gl_target_allocs,targets_live,targets_pool,world_runs,world_seg,world_slot_ms,reg_split,apply_calls,draw_calls,apply_split,prim_calls,gs_sections,gs_ready_sections,gs_blocked_sections,vu1_sections,gs_wb_peak,gs_wb_overflows,rb_neon,rb_gl,rb_neon_differ,tex_up_new,tex_up_gen,hot_layouts,hot_blocks,hot_kb");
				std::fprintf(perfFile, "\n");
			}
		}
		const uint64_t runStart = sceKernelGetProcessTimeWide();
		constexpr const char* GS_DIAG_PATH = VITAPS2_DATA_DIR "/gsdiag.txt";
		int gsDiagFlips = 0;
		uint32_t gsDiagAfterSeconds = 0;
		struct PadScriptEntry { uint64_t start, end; uint32_t buttons; };
		std::vector<PadScriptEntry> padScript; //autostart: times (us), buttons held for the game
		bool padScriptFrames = false; //autostart pad_frames: padScript times are VM frames, not microseconds
		uint32_t dumpTargetsAtSeconds = 0; //autostart: every render target to ux0:data/VitaPS2/frames/ at this second
		uint32_t saveStateAtSeconds = 0; //autostart: save a state at this second, to retest a scene quickly
		uint32_t eeHotAfterSeconds = 0; //autostart: EE hotspots (eehot.txt) sampled from this second on
		uint32_t frameDumpEverySeconds = 0; //autostart: displayed picture to ux0:data/VitaPS2/frames/ every N seconds
		uint64_t nextFrameDump = 0;
		uint32_t perfSpuFull = 0, perfSpuRead = 0;
		CIPU::STATS perfIpu;
		VITAJIT_STATS perfJit = VitaJit_GetStats();
		uint64_t perfJitPhases[5] = {EmuProfile::g_jit.translateUs.load(), EmuProfile::g_jit.finishUs.load(), EmuProfile::g_jit.installUs.load(), EmuProfile::g_jit.guestInstructions.load(), EmuProfile::g_jit.codeBytes.load()};
		uint32_t perfIdle[EmuProfile::IDLE_SOURCE_COUNT] = {};
		uint32_t perfIdleChcr[12] = {};
		uint64_t perfVif[4] = {};
		uint32_t perfUnpack[16] = {}, perfUnpackFlags[3] = {};
		bool eeHotMovie = false;
		uint32_t eeHotSeconds = 0;
		CMpegShadow mpegShadow; //movie HLE shadow mode (autostart key mpeg_shadow=1)
		CMpegHle mpegHle;       //movie HLE replace mode (autostart key mpeg_hle=1)
		std::future<bool> stateOperation; //save or load state in progress
		bool stateIsLoad = false;
		bool pendingStateLoad = false; //autostart load_state=1
		unsigned int stateRetries = 0;  //saves refused during an IPU command
		std::string stateMessage;
		uint64_t stateMessageUntil = 0;
		uint64_t perfCodeGen[4] = {Jitter::g_compileStats.optimizeUs.load(), Jitter::g_compileStats.allocateUs.load(), Jitter::g_compileStats.generateUs.load(), Jitter::g_compileStats.statements.load()};
		CGSH_Hardware::GPU_TIMES perfGpu = CGSH_Hardware::GetTimes();
		uint64_t perfPresentUs = g_presentUs;
		// Before anything is compiled for this game.
		CEmuSession::SetIndirectDispatch(settings.indirectJit);
		CEmuSession::SetPinnedFields(settings.pinnedFields);
		CEmuSession::SetFastRam(settings.fastRam);
		Iop::CSubSystem::g_stayInSlice = settings.iopStayInSlice;
		CPS2VM::g_parallelIop = settings.iopThread;
		{
			// Above the GPU thread on core 1 (it is on the EE's critical path: the EE
			// waits for it at vblanks and SIF crossings), below the SPU2 mixer on core 2.
			uint32_t iopCoreMask = VitaCores::Mask(settings.iopCore);
			int iopPriority = static_cast<int>(settings.iopPriority);
			CPS2VM::g_iopThreadInit = [iopCoreMask, iopPriority]() {
				sceKernelChangeThreadCpuAffinityMask(sceKernelGetThreadId(), iopCoreMask);
				sceKernelChangeThreadPriority(sceKernelGetThreadId(), iopPriority);
				ThreadProfiler::RegisterCurrentThread("PS2 IOP");
			};
		}
		Ee::CSubSystem::g_stayInSlice = settings.eeStayInSlice;
		CEmuSession::SetRegions(settings.jitRegions);
		CEmuSession::SetCheapExits(settings.cheapExits);
		CEmuSession::SetSafeJit(settings.safeJit);
		std::printf("safe jit: %s\n", settings.safeJit ? "on" : "off");
		CAutoCycleRate autoRate;
		CAutoTuner::CHOICE tuneStart;
		tuneStart.threadedVu1 = settings.threadedVu1;
		tuneStart.frameSkip = settings.frameSkip;
		CAutoTuner tuner(tuneStart);
		if(!autoTune) tuner.Cancel();
		std::printf("first-boot tuning: %s\n", autoTune ? "on" : (tuned ? "done before" : "off (player settings)"));
		// PAL discs (SCES/SLES/SCED...) run at 50 fps.
		const float targetFps = ((discSerial.size() > 2) && (discSerial[2] == 'E' || discSerial[2] == 'e')) ? 50.0f : 60.0f;
		const bool gpu = !settings.softwareRenderer;

		CPH_Vita* pad = nullptr;
		CEmuSession* sessionPtr = nullptr;
		CEmuSession::CONFIG config;
		config.dataPath = DATA_PATH;
		config.resourcesPath = "app0:";
		config.limitFrameRate = true;
		config.padFactory = CPH_Vita::GetFactoryFunction(&pad);
		// Third core: VU1 (the audio thread there is light)
		// Cores: 0 = EE/IOP (the bottleneck, alone), 1 = UI/GPU, 2 = VU1 +
		// SPU2 audio mixing + audio output.
		config.emuThreadInit = []() {
			sceKernelChangeThreadCpuAffinityMask(sceKernelGetThreadId(), 0x10000 /* SCE_KERNEL_CPU_MASK_USER_0 */);
			StartPmuProbe();
		};
		config.frameHook = [](uint64_t, uint64_t) { ReadPmu(); };
		config.vu1ThreadInit = []() { sceKernelChangeThreadCpuAffinityMask(sceKernelGetThreadId(), 0x40000 /* SCE_KERNEL_CPU_MASK_USER_2 */); };
		// vu_split: the VU1 programs on their own thread (core 3), VIF1 stays on the worker
		CVpu::g_programThreadInit = [splitCoreMask = VitaCores::Mask(settings.splitCore)]() {
			ThreadProfiler::RegisterCurrentThread("VU1 programs");
			sceKernelChangeThreadCpuAffinityMask(sceKernelGetThreadId(), splitCoreMask);
		};
		// SPU2 mixing used to share core 1 with the UI/GPU thread: at equal
		// priority a woken mixer waited until that thread blocked, and the
		// register reads and audio DMA that wait for the mixer took ~7ms each
		// (a quarter of the emulation thread during movies). A higher priority
		// fixed that but took the core from the GS (GS waits went 0 -> 14%).
		// On core 2 the movie decoder has the same problem: at equal priority a woken
		// mixer waited for a whole picture, and the emulation thread for the mixer
		// (335 ms per second in Resident Evil 4's intro). Mixing is short, and nothing
		// here is as urgent: it goes first. (Threads start at 191, the lowest.)
		CVpu::g_relayThreadInit = [relayCoreMask = VitaCores::Mask(settings.relayCore), relayPriority = static_cast<int>(settings.relayPriority)]() {
			ThreadProfiler::RegisterCurrentThread("VU1 relay");
			sceKernelChangeThreadCpuAffinityMask(sceKernelGetThreadId(), relayCoreMask);
			sceKernelChangeThreadPriority(sceKernelGetThreadId(), relayPriority);
		};
		CDMAC::g_chainThreadInit = [chainCoreMask = VitaCores::Mask(settings.chainCore), chainPriority = static_cast<int>(settings.chainPriority)]() {
			ThreadProfiler::RegisterCurrentThread("VIF1 chain");
			sceKernelChangeThreadCpuAffinityMask(sceKernelGetThreadId(), chainCoreMask);
			sceKernelChangeThreadPriority(sceKernelGetThreadId(), chainPriority);
		};
		CVpu::g_copierThreadInit = [copierCoreMask = VitaCores::Mask(settings.copierCore), copierPriority = static_cast<int>(settings.copierPriority)]() {
			ThreadProfiler::RegisterCurrentThread("VIF1 copier");
			sceKernelChangeThreadCpuAffinityMask(sceKernelGetThreadId(), copierCoreMask);
			sceKernelChangeThreadPriority(sceKernelGetThreadId(), copierPriority);
		};
		uint32_t spuCoreMask = VitaCores::Mask(settings.spuCore);
		int spuPriority = static_cast<int>(settings.spuPriority);
		config.spuThreadInit = [spuCoreMask, spuPriority]() {
			sceKernelChangeThreadCpuAffinityMask(sceKernelGetThreadId(), spuCoreMask);
			sceKernelChangeThreadPriority(sceKernelGetThreadId(), spuPriority);
		};
		// The profiler samples every 1 ms and does almost nothing: above the decoder
		// and the mixer, or it only samples while they sleep (a decoder at equal
		// priority kept it off core 2 for a whole picture).
		config.profilerThreadInit = []() {
			sceKernelChangeThreadCpuAffinityMask(sceKernelGetThreadId(), VitaCores::Mask(3)); //core 3 when available, else 2
			sceKernelChangeThreadPriority(sceKernelGetThreadId(), 150);
		};
		config.soundFactory = &CSH_Vita::HandlerFactory;
		config.interlacedRendering = settings.interlaced;
		config.frameSkip = settings.frameSkip;
		if(gpu)
		{
			// The GS runs on this thread (it owns the GL context): cores are
			// the EE/IOP/VU thread, this thread and audio.
			config.gsThreaded = false;
			config.gsFactory = CGSH_Hardware::GetFactoryFunction(CGSH_Hardware::OPTIONS());
			config.gsPump = [&sessionPtr]() {
				if(auto gs = GetHardwareGs(sessionPtr)) gs->Pump(2);
			};
			config.gsShutdown = [&sessionPtr]() {
				if(auto gs = GetHardwareGs(sessionPtr)) gs->ReleaseGpu();
			};
		}
		else
		{
			// Vita: 3 cores for apps. EE/IOP/VU (Play! VM thread), GS thread,
			// one extra rasterizer worker.
			config.gsThreaded = true;
			config.rasterizerThreads = 2;
		}

		std::unique_ptr<CEmuSession> session;
		try
		{
			session = std::make_unique<CEmuSession>(config);
			sessionPtr = session.get();
			session->SetSpeedHacks(ToSpeedHacks(settings, autoRate));
			// Code compiled in earlier runs of this game (after SetSafeJit: the
			// code generator's modes are part of the cache's fingerprint).
			if(settings.jitCache)
			{
				auto slash = path.find_last_of('/');
				std::string cachePath = std::string(JIT_CACHE_PATH) + "/" + path.substr(slash + 1) + ".jit";
				bool opened = JitCacheSetup::Open(cachePath, "app0:eboot.bin");
				std::printf("jit cache %s: %s\n", cachePath.c_str(), opened ? JitCacheSetup::Describe().c_str() : "not available");
			}
			if(g_eerecMode) EeRec::StartRun((g_eerecMode == 2) ? EeRec::RUN_MODE::VERIFY : EeRec::RUN_MODE::RUN, VITAPS2_DATA_DIR "/");
			if(g_vurecMode)
				VuRec::StartVerify(session->GetVm()->m_ee->m_vpu1->GetContext(), PS2::VUMEM1SIZE, VITAPS2_DATA_DIR "/vurec_verify.txt", true,
				                   (g_vurecMode == 2) ? VuRec::MODE::VERIFY_ARM : (g_vurecMode == 3) ? VuRec::MODE::BENCH_ARM : VuRec::MODE::RUN_ARM);
			if(g_vuaotMode)
			{
				VuRec::g_programMode = (g_vuaotMode == 2) ? VuRec::PROGRAM_MODE::VERIFY : VuRec::PROGRAM_MODE::RUN;
				VuRec::g_programProgress = VITAPS2_DATA_DIR "/vuaot_progress.txt";
				VuRec::g_programReport = VITAPS2_DATA_DIR "/vuaot.txt";
				VuRec::g_programBackground = g_vuaotBackground;
				uint32_t vuaotMask = VitaCores::Mask(g_vuaotCore);
				VuRec::g_programWorkerStart = [vuaotMask]() {
					sceKernelChangeThreadCpuAffinityMask(sceKernelGetThreadId(), vuaotMask);
					//(not the lowest: on a busy core a starved compiler holding the JIT's write lock or
					//the allocator's stops the emulation)
					sceKernelChangeThreadPriority(sceKernelGetThreadId(), 180);
				};
				VuRec::g_programProgressExtra = []() {
					uint32_t small = 0, large = 0, sleeps = 0, fullestClass = 0, fullestUsed = 0;
					FastNewStats(small, large, sleeps, fullestClass, fullestUsed);
					char text[128];
					std::snprintf(text, sizeof(text), " [alloc: %u small from malloc, %u large, %u lock sleeps, class %u at %u KB]", small, large, sleeps,
					              (fullestClass + 1) * 8, fullestUsed / 1024);
					return std::string(text);
				};
				std::remove(VuRec::g_programProgress.c_str());
				auto previous = CVpu::g_nativeProgram;
				CVpu::g_nativeProgram = [previous](CVpu& vpu, uint32 address) { return (previous && previous(vpu, address)) || VuRec::RunProgram(vpu, address); };
			}
			session->Boot(path);
			if(settings.eeSlice != 0) session->GetVm()->SetEeTickStep(static_cast<int>(settings.eeSlice));
			if(settings.iopRate != 100) session->GetVm()->SetIopRatePercent(static_cast<int>(settings.iopRate));
			if(settings.movieHle)
			{
				if(settings.threadLockHle) mpegHle.EnableThreadLockHle();
				mpegHle.SetAdxPollIdle(settings.adxIdle);
				// Native movie decoding (libmpeg 2.2 sceMpegGetPicture), decoder on
				// core 2 (VU1 has little to do while the EE does not decode).
				uint32_t mpegCoreMask = VitaCores::Mask(settings.mpegCore);
				mpegHle.Enable(session->GetVm()->m_ee->m_ram, VITAPS2_DATA_DIR "/mpeghle.txt", [mpegCoreMask]() {
					sceKernelChangeThreadCpuAffinityMask(sceKernelGetThreadId(), mpegCoreMask);
					ThreadProfiler::RegisterCurrentThread("MPEG decoder");
				}, [copyCoreMask = VitaCores::Mask(settings.mpegCopyCore), copyPriority = static_cast<int>(settings.mpegCopyPriority)]() {
					sceKernelChangeThreadCpuAffinityMask(sceKernelGetThreadId(), copyCoreMask);
					sceKernelChangeThreadPriority(sceKernelGetThreadId(), copyPriority);
					ThreadProfiler::RegisterCurrentThread("MPEG copy");
				});
			}
			// Scripted runs: gs_diag=N logs N flips (buffers, targets) to gsdiag.txt.
			if(gpu && autostart)
			{
				for(const auto& [key, value] : autostart->settings)
				{
					if((key == "load_state") && (value == "1"))
					{
						// Loaded once the machine has run a little (a load right at boot,
						// before the GS and the game are up, crashed).
						pendingStateLoad = true;
						continue;
					}
					if(key == "mpeg_shadow")
					{
						// Silent Hill 2 (SLUS-20228): sceMpeg context at 0x1213080 (docs/HLE_MPEG.md).
						if(value == "1") mpegShadow.Enable(session->GetVm()->m_ee->m_ram, 0x1213080, VITAPS2_DATA_DIR "/mpegshadow.txt");
						continue;
					}
					if(key == "gs_debug")
					{
						if(auto gs = GetHardwareGs(session.get())) gs->SetDebugFlags(static_cast<uint32_t>(std::atoi(value.c_str())));
						continue;
					}
					if(key == "dump_targets_at")
					{
						dumpTargetsAtSeconds = static_cast<uint32_t>(std::atoi(value.c_str()));
						continue;
					}
					if(key == "save_state_at")
					{
						saveStateAtSeconds = static_cast<uint32_t>(std::atoi(value.c_str()));
						continue;
					}
					if((key == "pad_script") || (key == "pad_frames"))
					{
						// seconds:button[:ms],...: held 400 ms (or ms) for the game. Buttons:
						// (pad_frames: frame:button[:frames], VM frames, held 6 frames, as the host's --press)
						bool frames = (key == "pad_frames");
						if(frames) padScriptFrames = true;
						// start select cross circle square triangle up down left right l1 r1 l2 r2,
						// lup ldown lleft lright (left stick pushed fully), several joined with '+'.
						size_t position = 0;
						while(position < value.size())
						{
							size_t comma = value.find(',', position);
							if(comma == std::string::npos) comma = value.size();
							std::string entry = value.substr(position, comma - position);
							position = comma + 1;
							size_t colon = entry.find(':');
							if(colon == std::string::npos) continue;
							std::string name = entry.substr(colon + 1);
							uint64_t holdUs = frames ? 6 : 400000;
							size_t colon2 = name.find(':');
							if(colon2 != std::string::npos)
							{
								holdUs = static_cast<uint64_t>(std::atoi(name.c_str() + colon2 + 1)) * (frames ? 1 : 1000ULL);
								name.resize(colon2);
							}
							uint32_t mask = 0;
							static const std::pair<const char*, uint32_t> names[] = {{"start", SCE_CTRL_START}, {"select", SCE_CTRL_SELECT}, {"cross", SCE_CTRL_CROSS}, {"circle", SCE_CTRL_CIRCLE},
							    {"square", SCE_CTRL_SQUARE}, {"triangle", SCE_CTRL_TRIANGLE}, {"up", SCE_CTRL_UP}, {"down", SCE_CTRL_DOWN}, {"left", SCE_CTRL_LEFT}, {"right", SCE_CTRL_RIGHT}, {"l1", SCE_CTRL_L1}, {"r1", SCE_CTRL_R1},
							    {"l2", SCE_CTRL_L2}, {"r2", SCE_CTRL_R2}, {"lup", CPH_Vita::INJECT_LSTICK_UP}, {"ldown", CPH_Vita::INJECT_LSTICK_DOWN},
							    {"lleft", CPH_Vita::INJECT_LSTICK_LEFT}, {"lright", CPH_Vita::INJECT_LSTICK_RIGHT}};
							size_t part = 0;
							while(part <= name.size())
							{
								size_t plus = name.find('+', part);
								if(plus == std::string::npos) plus = name.size();
								std::string one = name.substr(part, plus - part);
								part = plus + 1;
								for(const auto& button : names)
								{
									if(one == button.first) mask |= button.second;
								}
							}
							if(mask != 0)
							{
								uint64_t startUs = frames ? static_cast<uint64_t>(std::atoi(entry.c_str())) : static_cast<uint64_t>(std::atof(entry.c_str()) * 1000000.0);
								padScript.push_back({startUs, startUs + holdUs, mask});
							}
						}
						continue;
					}
					if(key == "ee_hot_after")
					{
						eeHotAfterSeconds = static_cast<uint32_t>(std::atoi(value.c_str()));
						continue;
					}
					if(key == "vif1_log")
					{
						Vif1Log::g_afterSeconds = static_cast<uint32_t>(std::atoi(value.c_str()));
						continue;
					}
					if(key == "mem_bench")
					{
						RunMemBench();
						continue;
					}
					if(key == "icache_bench")
					{
						RunICacheBench();
						continue;
					}
					if(key == "copy_bench")
					{
						RunCopyBench();
						continue;
					}
					if(key == "frame_dump_every")
					{
						frameDumpEverySeconds = static_cast<uint32_t>(std::atoi(value.c_str()));
						continue;
					}
					if(key == "mpeg_dump_mb")
					{
						mpegHle.SetInputDump(VITAPS2_DATA_DIR "/mpegstream.bin", static_cast<size_t>(std::atoi(value.c_str())) * 1024 * 1024);
						continue;
					}
					if(key == "jit_limit_kb")
					{
						VitaJit_SetSoftLimit(static_cast<size_t>(std::atoi(value.c_str())) * 1024);
						continue;
					}
					if(key == "gs_diag_after")
					{
						// Seconds to wait before gs_diag starts logging (a scene late in a run).
						gsDiagAfterSeconds = static_cast<uint32_t>(std::atoi(value.c_str()));
						continue;
					}
					if(key != "gs_diag") continue;
					gsDiagFlips = std::atoi(value.c_str());
				}
				if(gsDiagFlips && (gsDiagAfterSeconds == 0))
				{
					if(auto gs = GetHardwareGs(session.get())) gs->SetDiagnosticsFile(GS_DIAG_PATH, gsDiagFlips);
					gsDiagFlips = 0;
				}
			}
		}
		catch(const std::exception& e)
		{
			session.reset();
			ShowMessage("Failed to boot", e.what());
			return;
		}

		SCREEN screen;
		std::vector<uint32_t> pixels;
		uint64_t serial = 0;
		uint32_t previousButtons = ~0u;

		uint64_t statsTime = sceKernelGetProcessTimeWide();
		uint64_t lastPresent = 0;
		bool newContent = true;
		uint64_t statsVmFrames = 0, statsPresented = 0, presented = 0;
		float vmFps = 0, presentFps = 0;
		std::vector<ThreadProfiler::SAMPLE> threadUsage;
		ThreadProfiler::Sample();

		// Hang diagnostics: when the game stops presenting, sample where the
		// EE runs and log the hottest addresses plus IOP/interrupt state.
		uint64_t lastOutput = sceKernelGetProcessTimeWide();
		std::map<uint32_t, uint32_t> stallPcs;
		std::string stallSummary;
		std::string stallDetail; // code around the hot loop and EE registers
		// Display sources per second (GPU renderer): explains black/flashing frames.
		CGSH_Hardware::DISPLAY_STATS displayTotals, displayLastSecond;
		std::string profileLine; // emulation thread time per subsystem

		while(true)
		{
			if(pad && !padScript.empty())
			{
				uint64_t elapsed = padScriptFrames ? static_cast<uint64_t>(session->GetVmFrameCount()) : (sceKernelGetProcessTimeWide() - runStart);
				uint32_t injected = 0;
				for(const auto& entry : padScript)
				{
					if((elapsed >= entry.start) && (elapsed < entry.end)) injected |= entry.buttons;
				}
				pad->SetInjectedButtons(injected);
			}
			uint32_t buttons = pad ? pad->Poll() : 0;
			uint32_t pressed = buttons & ~previousButtons;
			previousButtons = buttons;
			if(dumpTargetsAtSeconds && (sceKernelGetProcessTimeWide() - runStart >= dumpTargetsAtSeconds * 1000000ULL))
			{
				dumpTargetsAtSeconds = 0;
				sceIoMkdir(VITAPS2_DATA_DIR "/frames", 0777);
				if(auto gs = GetHardwareGs(session.get())) gs->RequestTargetDump(VITAPS2_DATA_DIR "/frames");
			}
			if(frameDumpEverySeconds && (sceKernelGetProcessTimeWide() - runStart >= nextFrameDump))
			{
				uint64_t seconds = (sceKernelGetProcessTimeWide() - runStart) / 1000000ULL;
				nextFrameDump = (seconds + frameDumpEverySeconds) * 1000000ULL;
				sceIoMkdir(VITAPS2_DATA_DIR "/frames", 0777);
				char path[96];
				std::snprintf(path, sizeof(path), VITAPS2_DATA_DIR "/frames/f_%04u.ppm", static_cast<unsigned int>(seconds));
				if(auto gs = GetHardwareGs(session.get())) gs->RequestFrameDump(path);
			}
			if(gsDiagFlips && (sceKernelGetProcessTimeWide() - runStart >= gsDiagAfterSeconds * 1000000ULL))
			{
				if(auto gs = GetHardwareGs(session.get())) gs->SetDiagnosticsFile(GS_DIAG_PATH, gsDiagFlips);
				gsDiagFlips = 0;
			}
			if(autostart && autostart->seconds && (sceKernelGetProcessTimeWide() - runStart >= autostart->seconds * 1000000ULL))
			{
				std::printf("autostart: %u seconds done\n", autostart->seconds);
				// The EE's registers at the end (test programs leave a checksum
				// there: tools/vita_jit_fuzz.sh compares it with a PC run).
				if(FILE* gprs = std::fopen(VITAPS2_DATA_DIR "/eegprs.txt", "w"))
				{
					const auto& state = session->GetVm()->m_ee->m_EE.m_State;
					std::fprintf(gprs, "EE s6 %08X s7 %08X\npc %08X\n", state.nGPR[22].nV0, state.nGPR[23].nV0, state.nPC);
					for(unsigned int i = 0; i < 32; i++) std::fprintf(gprs, "r%u %08X %08X %08X %08X\n", i, state.nGPR[i].nV3, state.nGPR[i].nV2, state.nGPR[i].nV1, state.nGPR[i].nV0);
					std::fclose(gprs);
				}
				break;
			}
			if((buttons & SCE_CTRL_SELECT) && (pressed & SCE_CTRL_START))
			{
				uint32_t previousRate = settings.eeCycleRate;
				bool previousVu1 = settings.threadedVu1;
				uint32_t previousSkip = settings.frameSkip;
				bool quit = RunPauseMenu(*session, settings, screen, autoRate);
				// The player's choice wins over first-boot tuning.
				if(!tuner.IsDone() && ((settings.threadedVu1 != previousVu1) || (settings.frameSkip != previousSkip)))
				{
					tuner.Cancel();
					std::printf("first-boot tuning: stopped (player settings)\n");
				}
				if((settings.eeCycleRate == 0) && (previousRate != 0))
				{
					autoRate.Reset();
					session->SetSpeedHacks(ToSpeedHacks(settings, autoRate));
				}
				SaveSettings(path, settings);
				if(quit) break;
				previousButtons = ~0u;
				newContent = true;
				continue;
			}
			if((buttons & SCE_CTRL_SELECT) && (pressed & SCE_CTRL_L1))
			{
				settings.showStats = !settings.showStats;
				SaveSettings(path, settings);
				newContent = true;
			}
			// Save states: SELECT + R saves, SELECT + TRIANGLE loads (one per game).
			if((buttons & SCE_CTRL_SELECT) && (pressed & (SCE_CTRL_R1 | SCE_CTRL_TRIANGLE)) && !stateOperation.valid())
			{
				stateIsLoad = (pressed & SCE_CTRL_TRIANGLE) != 0;
				stateOperation = stateIsLoad ? session->GetVm()->LoadState(StatePath(path)) : session->GetVm()->SaveState(StatePath(path));
			}
			if(saveStateAtSeconds && !stateOperation.valid() && (sceKernelGetProcessTimeWide() - runStart >= saveStateAtSeconds * 1000000ULL))
			{
				saveStateAtSeconds = 0;
				stateIsLoad = false;
				stateOperation = session->GetVm()->SaveState(StatePath(path));
			}
			if(pendingStateLoad && !stateOperation.valid() && (session->GetVmFrameCount() >= 120))
			{
				pendingStateLoad = false;
				stateIsLoad = true;
				stateOperation = session->GetVm()->LoadState(StatePath(path));
			}
			// The VM saves and loads on its own thread; this thread keeps pumping
			// the GS meanwhile (state operations need it).
			if(stateOperation.valid() && (stateOperation.wait_for(std::chrono::seconds(0)) == std::future_status::ready))
			{
				bool ok = stateOperation.get();
				if(!ok && !stateIsLoad && (stateRetries < 120))
				{
					// Refused while the IPU runs a command (movies): try again.
					stateRetries++;
					stateOperation = session->GetVm()->SaveState(StatePath(path));
					continue;
				}
				stateRetries = 0;
				if(ok && stateIsLoad && gpu) GetHardwareGs(session.get())->DiscardGpuCopies();
				stateMessage = std::string(stateIsLoad ? "State loaded" : "State saved") + (ok ? "" : " - FAILED");
				stateMessageUntil = sceKernelGetProcessTimeWide() + 2000000;
				std::printf("%s: %s\n", stateMessage.c_str(), StatePath(path).c_str());
				newContent = true;
			}

			// Cutscenes and movies run without input: keep the Vita from
			// dimming and suspending while a game runs.
			sceKernelPowerTick(SCE_KERNEL_POWER_TICK_DEFAULT);

			if(gpu)
			{
				// Run the GS until the game presents a frame, but keep the UI
				// responsive when it does not.
				auto gs = GetHardwareGs(session.get());
				uint64_t start = sceKernelGetProcessTimeWide();
				bool flipped = false;
				while(!flipped && (sceKernelGetProcessTimeWide() - start < 16000))
				{
					flipped = gs->Pump(4, CGSH_Hardware::g_pumpKeepBatch); //nothing else draws in this loop
				}
				if(CGSH_Hardware::g_pumpKeepBatch) gs->FinishPumps(); //the UI draws next
				mpegShadow.Poll();
				if(flipped)
				{
					presented++;
					newContent = true;
					lastOutput = sceKernelGetProcessTimeWide();
				}
				auto display = gs->GetDisplayTexture();
				screen.texture = display.texture;
				screen.textureWidth = display.textureWidth;
				screen.textureHeight = display.textureHeight;
				screen.x = display.x;
				screen.y = display.y;
				screen.width = display.width;
				screen.height = display.height;
			}
			else
			{
				uint32_t width = 0, height = 0;
				if(session->GetFrames().Fetch(serial, pixels, width, height))
				{
					presented++;
					newContent = true;
					lastOutput = sceKernelGetProcessTimeWide();
					Gfx::UploadFrame(pixels.data(), width, height);
					screen.texture = Gfx::FrameTexture();
					screen.textureWidth = screen.textureHeight = Gfx::FRAME_TEXTURE_SIZE;
					screen.x = screen.y = 0;
					screen.width = std::min(width, Gfx::FRAME_TEXTURE_SIZE);
					screen.height = std::min(height, Gfx::FRAME_TEXTURE_SIZE);
				}
			}

			uint64_t now = sceKernelGetProcessTimeWide();
			const uint64_t stalledFor = now - lastOutput;
			if(stalledFor > 3000000)
			{
				if(stallPcs.size() < 256) stallPcs[session->GetDebugState().eePc]++;
			}
			else if(!stallPcs.empty() || !stallSummary.empty())
			{
				std::printf("stall over\n");
				stallPcs.clear();
				stallSummary.clear();
				stallDetail.clear();
			}
			if(now - statsTime >= 1000000)
			{
				float seconds = static_cast<float>(now - statsTime) / 1000000.0f;
				uint64_t vmFrames = session->GetVmFrameCount();
				vmFps = static_cast<float>(vmFrames - statsVmFrames) / seconds;
				presentFps = static_cast<float>(presented - statsPresented) / seconds;
				statsVmFrames = vmFrames;
				statsPresented = presented;
				statsTime = now;
				threadUsage = ThreadProfiler::Sample();
				// Emulation thread time not spent running the EE: compiling, waiting
				// for the GS or the SPU thread. A slower EE does not help there.
				float stallShare = 0.0f;
				{
					auto profile = session->TakeProfile();
					stallShare = profile.share[EmuProfile::SECTION_JIT] + profile.share[EmuProfile::SECTION_GS_WAIT] +
					             profile.share[EmuProfile::SECTION_SPU_SYNC] + profile.share[EmuProfile::SECTION_SPU_READ];
					if(perfFile)
					{
						uint32_t eeRateNow = (settings.eeCycleRate == 0) ? autoRate.GetRate() : settings.eeCycleRate;
						std::fprintf(perfFile, "%.1f,%.2f,%.2f,%.3f,%u", (now - runStart) / 1000000.0, vmFps, presentFps,
						             session->GetEeIdleRatio(), eeRateNow);
						for(unsigned int i = 0; i < EmuProfile::SECTION_COUNT; i++) std::fprintf(perfFile, ",%.3f", profile.share[i]);
						uint32_t full = session->GetVm()->GetSpuFullSyncCount(), read = session->GetVm()->GetSpuReadAccessCount();
						const auto& ipu = CIPU::GetStats();
						std::fprintf(perfFile, ",%u,%u,%u,%u,%u,%u,%u,%.2f,", full - perfSpuFull, read - perfSpuRead,
						             ipu.commands[1] - perfIpu.commands[1], ipu.commands[2] - perfIpu.commands[2],
						             static_cast<unsigned int>((ipu.outBytes - perfIpu.outBytes) / 1024), ipu.outStalls - perfIpu.outStalls,
						             CSH_Vita::GetUnderruns(), CSH_Vita::GetTempo());
						auto jit = VitaJit_GetStats();
						std::fprintf(perfFile, "%u,%u,%.1f,%.1f,%u,", jit.allocs - perfJit.allocs, jit.writes - perfJit.writes,
						             (jit.writeUs - perfJit.writeUs) / 1000.0, (jit.allocUs - perfJit.allocUs) / 1000.0, jit.freeRanges);
						const auto& jitPhases = EmuProfile::g_jit;
						uint64_t jitNow[5] = {jitPhases.translateUs.load(), jitPhases.finishUs.load(), jitPhases.installUs.load(), jitPhases.guestInstructions.load(), jitPhases.codeBytes.load()};
						std::fprintf(perfFile, "%.1f,%.1f,%.1f,%u,%u,", (jitNow[0] - perfJitPhases[0]) / 1000.0, (jitNow[1] - perfJitPhases[1]) / 1000.0, (jitNow[2] - perfJitPhases[2]) / 1000.0,
						             static_cast<unsigned int>(jitNow[3] - perfJitPhases[3]), static_cast<unsigned int>((jitNow[4] - perfJitPhases[4]) / 1024));
						std::copy(std::begin(jitNow), std::end(jitNow), std::begin(perfJitPhases));
						const auto& codeGenStats = Jitter::g_compileStats;
						uint64_t codeGenNow[4] = {codeGenStats.optimizeUs.load(), codeGenStats.allocateUs.load(), codeGenStats.generateUs.load(), codeGenStats.statements.load()};
						std::fprintf(perfFile, "%.1f,%.1f,%.1f,%u,", (codeGenNow[0] - perfCodeGen[0]) / 1000.0, (codeGenNow[1] - perfCodeGen[1]) / 1000.0, (codeGenNow[2] - perfCodeGen[2]) / 1000.0, static_cast<unsigned int>(codeGenNow[3] - perfCodeGen[3]));
						std::copy(std::begin(codeGenNow), std::end(codeGenNow), std::begin(perfCodeGen));
						perfJit = jit;
						if(gpu)
						{
							const auto& times = CGSH_Hardware::GetTimes();
							auto frame = GetHardwareGs(session.get())->GetLastFrameStats();
							std::fprintf(perfFile, "%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%u,%u,%u,%u,", (times.pumpUs - perfGpu.pumpUs) / 1000.0,
							             (times.stageUs[0] - perfGpu.stageUs[0]) / 1000.0, (times.stageUs[1] - perfGpu.stageUs[1]) / 1000.0,
							             (times.stageUs[2] - perfGpu.stageUs[2]) / 1000.0, (times.stageUs[3] - perfGpu.stageUs[3]) / 1000.0,
							             (g_presentUs - perfPresentUs) / 1000.0, frame.drawCalls, frame.textureUploads, frame.targetUploads, frame.targetDownloads);
							std::fprintf(perfFile, "%.1f,%u,%.1f,%u,", (times.uploadGlUs - perfGpu.uploadGlUs) / 1000.0, static_cast<unsigned int>((times.uploadPixels - perfGpu.uploadPixels) / 1000),
							             (times.downloadGlUs - perfGpu.downloadGlUs) / 1000.0, static_cast<unsigned int>((times.downloadPixels - perfGpu.downloadPixels) / 1000));
							std::fprintf(perfFile, "%u,%u,%u,%u,%u,%u,%u,", frame.targetsCreated, frame.transfersIn, frame.transfersOut, frame.transfersLocal,
							             frame.deferredUploads, frame.skippedUploadRows, frame.unchangedTransfers);
							perfGpu = times;
							perfPresentUs = g_presentUs;
						}
						else
						{
							std::fprintf(perfFile, ",,,,,,,,,,,,,,,,,,");
						}
						perfSpuFull = full;
						perfSpuRead = read;
						Vif1Log::Poll((now - runStart) / 1000000ULL);
						// EE hotspots of MPEG playback: from the first second with
						// BDEC activity on, written every 10 seconds.
						if(!eeHotMovie && (eeHotAfterSeconds != 0) && (now - runStart >= eeHotAfterSeconds * 1000000ULL))
						{
							eeHotMovie = true;
							session->ResetEeHotspots();
							CPS2OS::g_syscallTiming = true; //kernel call time by number, in syscalls.txt
							CIopBios::g_callCounting = true; //IOP HLE calls, in iopcalls.txt
							Iop::CSpu2::g_countAccesses = true; //SPU2 register accesses, in iopcalls.txt
						}
						if(!eeHotMovie && (ipu.commands[2] != perfIpu.commands[2]))
						{
							eeHotMovie = true;
							session->ResetEeHotspots();
						}
						//Tier 2 report (regions, instructions left to the JIT), every 10 seconds
						static uint32_t tier2Seconds = 0;
						if((Tier2::g_settings.mode != Tier2::MODE_OFF) && ((++tier2Seconds % 10) == 0))
						{
							if(FILE* stops = std::fopen(VITAPS2_DATA_DIR "/tier2.txt", "w"))
							{
								Tier2::WriteStops(stops);
								std::fclose(stops);
							}
						}
						static uint32_t vu1StatsSeconds = 0;
						if(EmuProfile::g_vu1Programs.enabled && ((++vu1StatsSeconds % 10) == 0))
						{
							if(FILE* file = std::fopen(VITAPS2_DATA_DIR "/vu1prog.txt", "w"))
							{
								WriteVu1ProgramStats(file);
								std::fclose(file);
							}
						}
						if(eeHotMovie && ((++eeHotSeconds % 10) == 0))
						{
							if(FILE* hot = std::fopen(VITAPS2_DATA_DIR "/eehot.txt", "w"))
							{
								session->WriteEeHotspots(hot, 4000); //G2: enough blocks to sum by function (runs/re4/eefuncs.py)
								std::fclose(hot);
							}
							if(FILE* hot = std::fopen(VITAPS2_DATA_DIR "/iophot.txt", "w"))
							{
								session->WriteIopHotspots(hot, 80);
								std::fclose(hot);
							}
							if(FILE* calls = std::fopen(VITAPS2_DATA_DIR "/syscalls.txt", "w"))
							{
								for(unsigned int i = 0; i < 128; i++)
								{
									if(CPS2OS::g_syscallCounts[i] != 0) std::fprintf(calls, "%u %u\n", i, CPS2OS::g_syscallCounts[i]);
								}
								//Timed calls (from ee_hot_after on): number, calls, total microseconds
								for(unsigned int i = 0; i < CPS2OS::SYSCALL_TIMING_SLOTS; i++)
								{
									if(CPS2OS::g_syscallTimedCalls[i] != 0)
										std::fprintf(calls, "time %u %u %llu\n", i, CPS2OS::g_syscallTimedCalls[i], static_cast<unsigned long long>(CPS2OS::g_syscallTimeUs[i]));
								}
								std::fprintf(calls, "code invalidations %u pages %u us %llu\n", CEeExecutor::g_codeInvalidations, CEeExecutor::g_codeInvalidatedPages, static_cast<unsigned long long>(CEeExecutor::g_codeInvalidateUs));
								std::fclose(calls);
							}
							if(FILE* calls = std::fopen(VITAPS2_DATA_DIR "/iopcalls.txt", "w"))
							{
								for(const auto& entry : CIopBios::g_callCounts) std::fprintf(calls, "%s %u\n", entry.first.c_str(), entry.second);
								//Their parts: the IOPcounters, IOPbios and IOPdma profiler sections
								std::fprintf(calls, "ticks calls %u\n", Iop::CSubSystem::g_tickCalls);
								const auto& irq = Iop::CSpuBase::g_irqStats;
								std::fprintf(calls, "spu_irq set_input %u set_watcher %u watcher_hits %u cleared_read %u cleared_ctrl %u\n",
								             irq[0].load(), irq[1].load(), irq[2].load(), irq[3].load(), irq[4].load());
								const auto& ad = Iop::CSubSystem::g_spuIrqAdaptStats;
								std::fprintf(calls, "spu_irq reraises %u ignored %u at_longer_gap %u\n", ad[0], ad[1], ad[2]);
								for(unsigned int i = 0; i < 0x400; i++)
								{
									uint32 reads = Iop::CSpu2::g_reads[i].load(), writes = Iop::CSpu2::g_writes[i].load();
									if(reads + writes >= 1000) std::fprintf(calls, "spu2 %08X reads %u writes %u\n", 0x1F900000 + i * 2, reads, writes);
								}
								std::fclose(calls);
							}
						}
						// The code behind the hotspots, for disassembly on a PC.
						if(eeHotMovie && (eeHotSeconds == 30) && autostart && (autostart->settings.size() != 0))
						{
							for(const auto& [key, value] : autostart->settings)
							{
								if((key != "dump_ee_ram") || (value != "1")) continue;
								if(FILE* dump = std::fopen(VITAPS2_DATA_DIR "/eeram.bin", "wb"))
								{
									std::fwrite(session->GetVm()->m_ee->m_ram, 1, PS2::EE_RAM_SIZE, dump);
									std::fclose(dump);
								}
								if(FILE* dump = std::fopen(VITAPS2_DATA_DIR "/iopram.bin", "wb"))
								{
									std::fwrite(session->GetVm()->m_iop->m_ram, 1, PS2::IOP_RAM_SIZE, dump);
									std::fclose(dump);
								}
								// The MPEG input path at the same moment: DMA4 (to IPU),
								// DMA3 (from IPU) and the IPU registers.
								if(FILE* regs = std::fopen(VITAPS2_DATA_DIR "/eeregs.txt", "w"))
								{
									auto& ee = *session->GetVm()->m_ee;
									static const uint32_t dmacRegs[] = {0x1000B000, 0x1000B010, 0x1000B020, 0x1000B030, 0x1000B400, 0x1000B410, 0x1000B420, 0x1000B430, 0x1000E010};
									static const char* dmacNames[] = {"D3_CHCR", "D3_MADR", "D3_QWC", "D3_TADR", "D4_CHCR", "D4_MADR", "D4_QWC", "D4_TADR", "D_STAT"};
									for(unsigned int i = 0; i < 9; i++) std::fprintf(regs, "%s %08X\n", dmacNames[i], ee.m_dmac.GetRegister(dmacRegs[i]));
									static const uint32_t ipuRegs[] = {0x10002000, 0x10002004, 0x10002010, 0x10002020, 0x10002030};
									static const char* ipuNames[] = {"IPU_CMD", "IPU_CMD_HI", "IPU_CTRL", "IPU_BP", "IPU_TOP"};
									for(unsigned int i = 0; i < 5; i++) std::fprintf(regs, "%s %08X\n", ipuNames[i], ee.m_ipu.GetRegister(ipuRegs[i]));
									std::fprintf(regs, "EE_PC %08X\n", ee.m_EE.m_State.nPC);
									std::fclose(regs);
								}
							}
						}
						perfIpu = ipu;
						for(unsigned int i = 0; i < EmuProfile::IDLE_SOURCE_COUNT; i++)
						{
							uint32_t count = EmuProfile::g_idleTriggers[i].load();
							std::fprintf(perfFile, "%u%s", count - perfIdle[i], (i + 1 < EmuProfile::IDLE_SOURCE_COUNT) ? ";" : ",");
							perfIdle[i] = count;
						}
						for(unsigned int i = 0; i < 12; i++)
						{
							uint32_t count = EmuProfile::g_idleChcr[i].load();
							std::fprintf(perfFile, "%u%s", count - perfIdleChcr[i], (i + 1 < 12) ? ";" : ",");
							perfIdleChcr[i] = count;
						}
						{
							const auto& vif = EmuProfile::g_vif;
							uint64_t vifNow[4] = {vif.vif1Qw.load(), vif.vif1Empty.load(), vif.vewStalls.load(), vif.vewGiveUps.load()};
							std::fprintf(perfFile, "%.1f,%u,%u,%u,", (vifNow[0] - perfVif[0]) / 1000.0, static_cast<unsigned int>(vifNow[1] - perfVif[1]),
							             static_cast<unsigned int>(vifNow[2] - perfVif[2]), static_cast<unsigned int>(vifNow[3] - perfVif[3]));
							std::copy(std::begin(vifNow), std::end(vifNow), std::begin(perfVif));
							for(unsigned int i = 0; i < 16; i++)
							{
								uint32_t count = EmuProfile::g_unpackValues[i].load();
								std::fprintf(perfFile, "%.1f%s", (count - perfUnpack[i]) / 1000.0, (i + 1 < 16) ? ";" : ",");
								perfUnpack[i] = count;
							}
							uint32_t flags[3] = {EmuProfile::g_unpackMasked.load(), EmuProfile::g_unpackMode.load(), EmuProfile::g_unpackCycle.load()};
							std::fprintf(perfFile, "%.1f,%.1f,%.1f,", (flags[0] - perfUnpackFlags[0]) / 1000.0, (flags[1] - perfUnpackFlags[1]) / 1000.0,
							             (flags[2] - perfUnpackFlags[2]) / 1000.0);
							std::copy(std::begin(flags), std::end(flags), std::begin(perfUnpackFlags));
						}
						for(const auto& usage : threadUsage) std::fprintf(perfFile, "%s=%.1f;", usage.name.c_str(), usage.cpuPercent);
						// Heap in use and free (newlib heap of _newlib_heap_size_user).
						struct mallinfo heap = mallinfo();
						std::fprintf(perfFile, ",%.1f,%.1f,%u,%u,%u", heap.uordblks / 1048576.0, heap.fordblks / 1048576.0,
						             static_cast<unsigned int>(VitaJit_GetUsedBytes() / 1024), VitaJit_GetFlushCount(), mpegHle.GetStats().pictures);
						{
							static uint64_t lastDecodeUs = 0, lastGlUs = 0;
							const auto& gpuTimes = CGSH_Hardware::GetTimes();
							std::fprintf(perfFile, ",%.1f,%.1f", (gpuTimes.texDecodeUs - lastDecodeUs) / 1000.0, (gpuTimes.texGlUs - lastGlUs) / 1000.0);
							lastDecodeUs = gpuTimes.texDecodeUs;
							lastGlUs = gpuTimes.texGlUs;
							auto mpegStats = mpegHle.GetStats();
							static double lastWaitMs = 0, lastDecodeMs = 0;
							std::fprintf(perfFile, ",%.1f,%.1f,%u", mpegStats.waitMs - lastWaitMs, mpegStats.decodeMs - lastDecodeMs, mpegStats.starved);
							static uint64_t lastDisc = 0, lastReads = 0, lastVuSync = 0;
							uint64_t discNow = EmuProfile::g_discReadUs, readsNow = EmuProfile::g_discReads, vuNow = EmuProfile::g_vuSyncUs;
							std::fprintf(perfFile, ",%.1f,%u,%.1f", (discNow - lastDisc) / 1000.0, static_cast<unsigned int>(readsNow - lastReads), (vuNow - lastVuSync) / 1000.0);
							lastDisc = discNow;
							lastReads = readsNow;
							lastVuSync = vuNow;
							if(g_eerecMode) EeRec::WriteRunSummary();
							if(FILE* syncFile = std::fopen(VITAPS2_DATA_DIR "/vu1sync.txt", "w"))
							{
								for(int d = 0; d < 2; d++)
									for(int r = 0; r < 256; r++)
										if(CVpu::g_quietByRegister[d][r]) std::fprintf(syncFile, "VIF %s 0x%X0 waited for the worker: %llu\n", d ? "write" : "read", r, static_cast<unsigned long long>(CVpu::g_quietByRegister[d][r].load()));
								std::fprintf(syncFile, "DIRECT ring refs %llu kicks, %.1f MB, %llu table full; ring waits on holds %llu, to overflow %llu (in a relay %llu, GS %llu), detached %llu\n",
								             (unsigned long long)CVpu::g_ringRefKicks, CVpu::g_ringRefBytes / 1048576.0, (unsigned long long)CVpu::g_ringRefFull, (unsigned long long)CVpu::g_ringRefWaits, (unsigned long long)CVpu::g_ringRefOverflows, (unsigned long long)CVpu::g_ringRefOverflowsInRelay, (unsigned long long)CVpu::g_ringRefOverflowsGs, (unsigned long long)CVpu::g_ringRefDetached);
								std::fprintf(syncFile, "idle VU1 waits %llu of %llu idle checks, %llu ms\n", (unsigned long long)CVpu::g_idleWaits, (unsigned long long)CVpu::g_idleChecks, (unsigned long long)(CVpu::g_idleWaitUs / 1000));
								std::fprintf(syncFile, "GIF DMA records past a stalled VIF1 %llu\n", static_cast<unsigned long long>(CVpu::g_asyncStats.path3PastStall.load()));
								std::fprintf(syncFile, "PATH3 idle waits (delivered / VIF1 stalled / all with the EE) %llu/%llu/%llu, %llu/%llu/%llu ms\n", (unsigned long long)CVpu::g_path3WaitExits[0], (unsigned long long)CVpu::g_path3WaitExits[1],
								             (unsigned long long)CVpu::g_path3WaitExits[2], (unsigned long long)(CVpu::g_path3WaitExitUs[0] / 1000), (unsigned long long)(CVpu::g_path3WaitExitUs[1] / 1000), (unsigned long long)(CVpu::g_path3WaitExitUs[2] / 1000));
								std::fprintf(syncFile, "quiet waits %llu (%llu ms)\n", static_cast<unsigned long long>(CVpu::g_asyncStats.quietWaits.load()), static_cast<unsigned long long>(CVpu::g_asyncStats.quietWaitUs.load() / 1000));
								std::fprintf(syncFile, "DBF scan: predicted %llu, verified %llu, mismatches %llu (last %08X vs %08X), unsafe %llu, resyncs %llu, lost %llu; DMA end holds %llu, end waits %llu, hold waits %llu, stall releases %llu, zero copy %llu bytes\n",
								             (unsigned long long)CVif::g_dbfPredicted, (unsigned long long)CVif::g_dbfVerified, (unsigned long long)CVif::g_dbfMismatches, CVif::g_dbfLastMismatch[0], CVif::g_dbfLastMismatch[1],
								             (unsigned long long)CVif::g_dbfUnsafe, (unsigned long long)CVif::g_scanResyncs, (unsigned long long)CVif::g_scanLost,
								             (unsigned long long)Dmac::CChannel::g_endHolds, (unsigned long long)Dmac::CChannel::g_endWaits, (unsigned long long)CVpu::g_refHoldWaits, (unsigned long long)CVpu::g_refStallReleases, (unsigned long long)CVpu::g_zeroCopyBytes.load());
								std::fprintf(syncFile, "VIF1 chain thread: %llu chains, %.0f ms walking; EE waits %llu (%.0f ms), budget joins %llu; waits by VIF1 %llu, VIF1 DMA %llu, GIF %llu, GS %llu, DMAC %llu, VU1 %llu, IO %llu, other %llu\n", (unsigned long long)CDMAC::g_chainsOffloaded.load(), CDMAC::g_chainWalkUs.load() / 1000.0, (unsigned long long)CDMAC::g_chainJoinWaits.load(), CDMAC::g_chainJoinWaitUs.load() / 1000.0, (unsigned long long)CDMAC::g_chainForced.load(), (unsigned long long)CDMAC::g_chainWaitReasons[1].load(), (unsigned long long)CDMAC::g_chainWaitReasons[2].load(), (unsigned long long)CDMAC::g_chainWaitReasons[3].load(), (unsigned long long)CDMAC::g_chainWaitReasons[4].load(), (unsigned long long)CDMAC::g_chainWaitReasons[5].load(), (unsigned long long)CDMAC::g_chainWaitReasons[6].load(), (unsigned long long)CDMAC::g_chainWaitReasons[7].load(), (unsigned long long)CDMAC::g_chainWaitReasons[0].load());
								std::fprintf(syncFile, "VIF1 copier: %llu jobs (%.1f MB): copier %llu, worker %llu, EE at DMA end %llu, queue full %llu; end waits %llu\n",
								             (unsigned long long)CVpu::g_copierStats[0].load(), CVpu::g_copierStats[1].load() / 1048576.0, (unsigned long long)CVpu::g_copierStats[2].load(),
								             (unsigned long long)CVpu::g_copierStats[3].load(), (unsigned long long)CVpu::g_copierStats[4].load(), (unsigned long long)CVpu::g_copierStats[5].load(),
								             (unsigned long long)CVpu::g_copierEndWaits.load());
								static const char* sites[5] = {"other", "path3_gif_dma", "vif1_program_end", "cmsar1", "micromem_write"};
								for(int s = 0; s < 5; s++)
									std::fprintf(syncFile, "%s %llu ms %llu waits\n", sites[s], static_cast<unsigned long long>(CVpu::g_syncSiteUs[s].load() / 1000), static_cast<unsigned long long>(CVpu::g_syncSiteCount[s].load()));
								std::fprintf(syncFile, "SPU reads that waited: mixer in a block %llu, writes queued %llu, blocks over the lag %llu; writes applied by the reader %llu, audio blocks mixed by the reader %llu""\n", (unsigned long long)CPS2VM::g_spuReadWaitReasons[0], (unsigned long long)CPS2VM::g_spuReadWaitReasons[1], (unsigned long long)CPS2VM::g_spuReadWaitReasons[2], (unsigned long long)CPS2VM::g_spuWritesStolen, (unsigned long long)CPS2VM::g_spuBlocksHelped);
								std::fprintf(syncFile, "dispatch stubs: %llu""\n", (unsigned long long)CBasicBlock::g_dispatchStubCount);
								std::fprintf(syncFile, "relay thread: %llu turns, %llu kicks, %llu lock misses, %llu sleeps; backlog flushes by the emulation thread %llu; kick batches %llu\n", (unsigned long long)CVpu::g_relayStats[0].load(), (unsigned long long)CVpu::g_relayStats[1].load(),
								             (unsigned long long)CVpu::g_relayStats[2].load(), (unsigned long long)CVpu::g_relayStats[3].load(), (unsigned long long)CVpu::g_relayBacklogFlushes.load(), (unsigned long long)CVpu::g_kickBatches.load());
								std::fprintf(syncFile, "path3_queued %llu passes %llu signal_holds %llu inflight_ms %llu backlog_max %llu idle_wait_ms %llu\n", static_cast<unsigned long long>(CVpu::g_asyncStats.path3Queued.load()),
								             static_cast<unsigned long long>(CVpu::g_asyncStats.path3Passes.load()), static_cast<unsigned long long>(CVpu::g_asyncStats.signalHolds.load()),
								             static_cast<unsigned long long>(CVpu::g_asyncStats.path3InFlightUs.load() / 1000), static_cast<unsigned long long>(CVpu::g_asyncStats.kickBacklogMax.load()), static_cast<unsigned long long>(CVpu::g_asyncStats.path3IdleWaitUs.load() / 1000));
								{
									static char kicks[1024];
									session->GetVm()->m_ee->m_vpu1->DescribeKicks(kicks, sizeof(kicks));
									std::fprintf(syncFile, "%s\n", kicks);
								}
								std::fclose(syncFile);
							}
							static uint64_t lastSpu = 0, lastMail = 0, lastLimiter = 0;
							uint64_t spuNow = EmuProfile::g_spuWaitUs, mailNow = EmuProfile::g_mailboxWaitUs, limiterNow = EmuProfile::g_limiterUs;
							std::fprintf(perfFile, ",%.1f,%.1f,%.1f", (spuNow - lastSpu) / 1000.0, (mailNow - lastMail) / 1000.0, (limiterNow - lastLimiter) / 1000.0);
							lastSpu = spuNow;
							lastMail = mailNow;
							lastLimiter = limiterNow;
							lastWaitMs = mpegStats.waitMs;
							lastDecodeMs = mpegStats.decodeMs;
						}
						{
							// Returns to the executor loop (indirect jumps, unlinked blocks), EE and IOP
							static uint64_t lastDispatches[2] = {};
							std::fprintf(perfFile, ",%llu,%llu", static_cast<unsigned long long>(EmuProfile::g_dispatches[0] - lastDispatches[0]),
							             static_cast<unsigned long long>(EmuProfile::g_dispatches[1] - lastDispatches[1]));
							lastDispatches[0] = EmuProfile::g_dispatches[0];
							lastDispatches[1] = EmuProfile::g_dispatches[1];
						}
						{
							static uint32 lastPictureUploads = 0;
							std::fprintf(perfFile, ",%u", CGSH_Hardware::g_pictureUploadCount - lastPictureUploads);
							lastPictureUploads = CGSH_Hardware::g_pictureUploadCount;
							//SIF crossings with the IOP on its own thread (iop_thread)
							static uint32 lastEeCrossings = 0, lastIopCrossings = 0;
							uint32 eeCrossings = ParallelIop::g_state.eeCrossings.load(), iopCrossings = ParallelIop::g_state.iopCrossings.load();
							std::fprintf(perfFile, ",%u,%u", eeCrossings - lastEeCrossings, iopCrossings - lastIopCrossings);
							lastEeCrossings = eeCrossings;
							lastIopCrossings = iopCrossings;
							auto iopProfile = session->TakeProfile(true);
							for(unsigned int i = 0; i < EmuProfile::SECTION_COUNT; i++) std::fprintf(perfFile, ",%.3f", iopProfile.share[i]);
							static uint32 lastInlineDrains = 0;
							uint32 inlineDrains = CPS2VM::g_iopInlineDrains.load();
							std::fprintf(perfFile, ",%u", inlineDrains - lastInlineDrains);
							lastInlineDrains = inlineDrains;
							//IOP thread timings (ms and counts per interval)
							auto& ps = ParallelIop::g_state;
							uint64_t timings[10] = {ps.busyUs.load(), ps.sleepUs.load(), ps.wakeLatencyUs.load(), ps.wakeRequests.load(), ps.workerWakes.load(),
							                        ps.lagUs.load(), ps.lagWaits.load(), ps.drainUs.load(), ps.drainWaits.load(), ps.spinUs.load()};
							static uint64_t lastTimings[10] = {};
							for(unsigned int i = 0; i < 10; i++)
							{
								uint64_t delta = timings[i] - lastTimings[i];
								bool microseconds = (i == 0) || (i == 1) || (i == 2) || (i == 5) || (i == 7) || (i == 9);
								if(microseconds) std::fprintf(perfFile, ",%.1f", delta / 1000.0);
								else std::fprintf(perfFile, ",%llu", static_cast<unsigned long long>(delta));
								lastTimings[i] = timings[i];
							}
							//Tier 2 (totals)
							const auto& t2 = Tier2::g_stats;
							std::fprintf(perfFile, ",%u,%u,%llu,%llu,%llu,%u", t2.regions, t2.failed, static_cast<unsigned long long>(t2.guestInstructions),
							             static_cast<unsigned long long>(t2.codeBytes / 1024), static_cast<unsigned long long>(t2.compileUs / 1000), t2.inlinedCalls);
							//GPU thread time by part (ms, CGSH_Hardware::GPU_PART), separated by ';'
							static uint64_t lastParts[CGSH_Hardware::GPU_PART_COUNT] = {};
							const auto& gpuParts = CGSH_Hardware::GetTimes().partUs;
							for(unsigned int i = 0; i < CGSH_Hardware::GPU_PART_COUNT; i++)
							{
								std::fprintf(perfFile, "%c%.1f", (i == 0) ? ',' : ';', (gpuParts[i] - lastParts[i]) / 1000.0);
								lastParts[i] = gpuParts[i];
							}
							std::fprintf(perfFile, ";%u;%u", CGSH_Hardware::g_depthForceLoadTargets, CGSH_Hardware::g_depthForceLoadFailures); //depth force load: targets, failures
							static uint64 lastWorldUs = 0;
							std::fprintf(perfFile, ";%.1f", (CGSH_Primitives::g_worldUs - lastWorldUs) / 1000.0); //world batches (ms)
							lastWorldUs = CGSH_Primitives::g_worldUs;
							static uint32 lastGameFrames = 0;
							std::fprintf(perfFile, ",%u", CGSH_Hardware::g_gameFrames - lastGameFrames); //game_fps
							lastGameFrames = CGSH_Hardware::g_gameFrames;
							//Power state: the last row written before a Vita drops off the network shows
							//whether the battery ran out or ran hot (the 2026-11-15 hang, docs/RE4.md)
							std::fprintf(perfFile, ",%d,%d,%d,%d,%d", scePowerGetBatteryLifePercent(), scePowerIsBatteryCharging() ? 1 : 0,
							    scePowerGetBatteryTemp() / 100, scePowerGetArmClockFrequency(), VitaCores::g_core3 ? 1 : 0);
							//G0 (docs/PATH_TO_30FPS.md): the GPU thread's entry points, inclusive (draws inside count)
							{
								static uint64 last[8] = {};
								uint64 now[8] = {CGSHandler::g_feedUs, CGSHandler::g_feedCalls, CGSHandler::g_feedBytes, CGSHandler::g_submitUs,
								                 CGSHandler::g_submitCalls, CGSHandler::g_registerWrites, CGSH_Hardware::g_mailCalls, CGSH_Primitives::g_worldUs};
								std::fprintf(perfFile, ",%.1f,%llu,%llu,%.1f,%llu,%llu,%llu,%.1f", (now[0] - last[0]) / 1000.0, (unsigned long long)(now[1] - last[1]),
								             (unsigned long long)((now[2] - last[2]) / 1024), (now[3] - last[3]) / 1000.0, (unsigned long long)(now[4] - last[4]),
								             (unsigned long long)(now[5] - last[5]), (unsigned long long)(now[6] - last[6]), (now[7] - last[7]) / 1000.0);
								for(int i = 0; i < 8; i++) last[i] = now[i];
								static uint64 lastPooled = 0;
								std::fprintf(perfFile, ",%llu", (unsigned long long)(CGSH_Hardware::g_targetsPooledTotal - lastPooled));
								lastPooled = CGSH_Hardware::g_targetsPooledTotal;
								static uint64 lastSendUs = 0, lastSends = 0;
								std::fprintf(perfFile, ",%.1f,%llu", (CGSHandler::g_sendUs - lastSendUs) / 1000.0, (unsigned long long)(CGSHandler::g_sendCalls - lastSends));
								lastSendUs = CGSHandler::g_sendUs;
								lastSends = CGSHandler::g_sendCalls;
								static uint64 lastRbUs = 0, lastRbs = 0, lastRbBytes = 0;
								std::fprintf(perfFile, ",%.1f,%llu,%llu", (CGSHandler::g_readbackUs - lastRbUs) / 1000.0, (unsigned long long)(CGSHandler::g_readbacks - lastRbs), (unsigned long long)((CGSHandler::g_readbackBytes - lastRbBytes) / 1024));
								lastRbUs = CGSHandler::g_readbackUs;
								lastRbs = CGSHandler::g_readbacks;
								lastRbBytes = CGSHandler::g_readbackBytes;
								static uint64 lastWaitUs = 0, lastWaits = 0;
								std::fprintf(perfFile, ",%.1f,%llu", (CGSHandler::g_waitUs - lastWaitUs) / 1000.0, (unsigned long long)(CGSHandler::g_waitCalls - lastWaits));
								lastWaitUs = CGSHandler::g_waitUs;
								lastWaits = CGSHandler::g_waitCalls;
								static uint64 lastHits = 0, lastMisses = 0;
								std::fprintf(perfFile, ",%llu,%llu,%.1f", (unsigned long long)(CGSH_Hardware::g_retainedHits - lastHits), (unsigned long long)(CGSH_Hardware::g_retainedMisses - lastMisses), CGSH_Hardware::g_retainedMegabytes);
								{
									//vitaGL's free memory now and its lowest before a render target allocation (since the last row)
									static uint64 lastAllocs = 0;
									auto hw = GetHardwareGs(session.get());
									uint64 freeMin = (CGSH_Hardware::g_glFreeMin == UINT64_MAX) ? CGSH_Hardware::GlFreeBytes() : CGSH_Hardware::g_glFreeMin;
									std::fprintf(perfFile, ",%.1f,%.1f,%llu,%u,%u", CGSH_Hardware::GlFreeBytes() / 1048576.0, freeMin / 1048576.0,
									             (unsigned long long)(CGSH_Hardware::g_targetAllocs - lastAllocs), hw ? static_cast<unsigned>(hw->GetTargetCount()) : 0u,
									             hw ? static_cast<unsigned>(hw->GetTargetPoolSize()) : 0u);
									lastAllocs = CGSH_Hardware::g_targetAllocs;
									CGSH_Hardware::g_glFreeMin = UINT64_MAX;
								}
								lastHits = CGSH_Hardware::g_retainedHits;
								lastMisses = CGSH_Hardware::g_retainedMisses;
								static uint64 lastRuns = 0;
								std::fprintf(perfFile, ",%llu", (unsigned long long)(CGSH_Hardware::g_retainedRuns - lastRuns));
								lastRuns = CGSH_Hardware::g_retainedRuns;
								static uint64 lastSeg[6] = {};
								for(int i = 0; i < 6; i++) { std::fprintf(perfFile, "%c%.1f", (i == 0) ? ',' : ';', (CGSH_Hardware::g_retainedSegmentUs[i] - lastSeg[i]) / 1000.0); lastSeg[i] = CGSH_Hardware::g_retainedSegmentUs[i]; }
								static uint64 lastSlot = 0;
								std::fprintf(perfFile, ",%.1f", (CGSH_Hardware::g_worldSlotUs - lastSlot) / 1000.0);
								lastSlot = CGSH_Hardware::g_worldSlotUs;
								static uint64 lastReg[4] = {};
								for(int i = 0; i < 4; i++) { std::fprintf(perfFile, "%c%.1f", (i == 0) ? ',' : ';', (CGSH_Hardware::g_regSplitUs[i] - lastReg[i]) / 1000.0); lastReg[i] = CGSH_Hardware::g_regSplitUs[i]; }
								static uint64 lastApply = 0;
								std::fprintf(perfFile, ",%llu,0", (unsigned long long)(CGSH_Hardware::g_applyStateCalls - lastApply)); //draw_calls: see gpu_draws
								lastApply = CGSH_Hardware::g_applyStateCalls;
								static uint64 lastSplit[3] = {};
								for(int i = 0; i < 3; i++) { std::fprintf(perfFile, "%c%.1f", (i == 0) ? ',' : ';', (CGSH_Hardware::g_applySplitUs[i] - lastSplit[i]) / 1000.0); lastSplit[i] = CGSH_Hardware::g_applySplitUs[i]; }
								static uint64 lastPrims = 0;
								std::fprintf(perfFile, ",%llu", (unsigned long long)(CGSH_Hardware::g_primitiveCalls - lastPrims));
								lastPrims = CGSH_Hardware::g_primitiveCalls;
								static uint64 lastGs[GsProfile::SECTION_COUNT] = {};
								for(unsigned int i = 0; i < GsProfile::SECTION_COUNT; i++) { uint64 n = GsProfile::g_samples[i].load(); std::fprintf(perfFile, "%c%llu", (i == 0) ? ',' : ';', (unsigned long long)(n - lastGs[i])); lastGs[i] = n; }
								static uint64 lastGsReady[GsProfile::SECTION_COUNT] = {}, lastGsBlocked[GsProfile::SECTION_COUNT] = {};
								for(unsigned int i = 0; i < GsProfile::SECTION_COUNT; i++) { uint64 n = GsProfile::g_readySamples[i].load(); std::fprintf(perfFile, "%c%llu", (i == 0) ? ',' : ';', (unsigned long long)(n - lastGsReady[i])); lastGsReady[i] = n; }
								for(unsigned int i = 0; i < GsProfile::SECTION_COUNT; i++) { uint64 n = GsProfile::g_blockedSamples[i].load(); std::fprintf(perfFile, "%c%llu", (i == 0) ? ',' : ';', (unsigned long long)(n - lastGsBlocked[i])); lastGsBlocked[i] = n; }
								// The VU1 worker's sections (EmuProfile order), shares
								auto vu1Profile = session->TakeProfile(2);
								for(unsigned int i = 0; i < EmuProfile::SECTION_COUNT; i++) std::fprintf(perfFile, "%c%.3f", (i == 0) ? ',' : ';', vu1Profile.share[i]);
								std::fprintf(perfFile, ",%u,%llu", CGSHandler::g_writeBufferPeak, (unsigned long long)CGSHandler::g_writeBufferOverflows);
								std::fprintf(perfFile, ",%llu,%llu,%llu", (unsigned long long)CGSH_Hardware::g_readbacksNeon, (unsigned long long)CGSH_Hardware::g_readbacksGl, (unsigned long long)CGSH_Hardware::g_readbackNeonDiffers);
								if(!GpuGl::g_active)
								{
									//GXM: its error count, heap and scenes (gxm_diag.txt, overwritten each row)
									if(FILE* diag = std::fopen(VITAPS2_DATA_DIR "/gxm_diag.txt", "w"))
									{
										std::fputs(Gpu::GxmDiagnostics(Gpu::Device()).c_str(), diag);
										for(int d = 0; d < 2; d++)
										{
											std::fprintf(diag, "%s pixels by cause:", d ? "uploaded" : "read back");
											for(int cause = 0; cause < 16; cause++)
												if(CGSH_Hardware::g_roundTripPixels[d][cause])
													std::fprintf(diag, " %d:%llu", cause, (unsigned long long)CGSH_Hardware::g_roundTripPixels[d][cause]);
											std::fprintf(diag, "\n");
										}
										std::fprintf(diag, "feedback copies %llu, reuses %llu\n", (unsigned long long)CGSH_Hardware::g_feedbackCopies,
										             (unsigned long long)CGSH_Hardware::g_feedbackReuses);
										std::fprintf(diag, "dirty holes: %llu made, %llu flattened\n", (unsigned long long)CGSH_Hardware::g_holesMade, (unsigned long long)CGSH_Hardware::g_holeFlattens);
										std::fprintf(diag, "block coherency: %llu transfers, %llu blocks read in %llu reads, %llu stale runs in %llu uploads, %llu flattened\n",
										             (unsigned long long)CGSH_Hardware::g_blockTransfers, (unsigned long long)CGSH_Hardware::g_blockReadBacks,
										             (unsigned long long)CGSH_Hardware::g_blockReadCalls, (unsigned long long)CGSH_Hardware::g_blockResolves,
										             (unsigned long long)CGSH_Hardware::g_blockResolveCalls, (unsigned long long)CGSH_Hardware::g_blockFlattens);
										std::fclose(diag);
									}
								}
								static uint64 lastTexNew = 0, lastTexGen = 0;
								std::fprintf(perfFile, ",%llu,%llu", (unsigned long long)(CGSH_Hardware::g_texUploadNew - lastTexNew), (unsigned long long)(CGSH_Hardware::g_texUploadGen - lastTexGen));
								lastTexNew = CGSH_Hardware::g_texUploadNew;
								lastTexGen = CGSH_Hardware::g_texUploadGen;
								std::fprintf(perfFile, ",%u,%u,%u", CEeExecutor::g_hotLayouts, CEeExecutor::g_hotLayoutBlocks, CEeExecutor::g_hotLayoutBytes / 1024);
								CGSHandler::g_writeBufferPeak = 0;
							}
						}
						std::fprintf(perfFile, "\n");
						std::fflush(perfFile);
						SamplePmu();
						// Every 5 s: live big blocks by caller, with the heap's use (bigalloc.txt)
						static uint32_t bigTicks = 0;
						if(FastNewTracking() && ((bigTicks++ % 5) == 0))
						{
							static char bigText[2048];
							FastNewBigReport(bigText, sizeof(bigText));
							if(FILE* bigFile = std::fopen(VITAPS2_DATA_DIR "/bigalloc.txt", (bigTicks == 1) ? "w" : "a"))
							{
								struct mallinfo heap = mallinfo();
								std::fprintf(bigFile, "heap %.1f MB gltex peak %u MB (%u evicted) texels peak %u MB %s\n", heap.uordblks / 1048576.0,
								             static_cast<unsigned int>(CGSH_Hardware::g_glTextureBytesPeak >> 20), static_cast<unsigned int>(CGSH_Hardware::g_glTextureBudgetEvictions),
								             static_cast<unsigned int>(CTextureCache::g_texelBytesPeak >> 20), bigText);
								std::fclose(bigFile);
							}
						}
					}
					// Largest first.
					unsigned int order[EmuProfile::SECTION_COUNT];
					for(unsigned int i = 0; i < EmuProfile::SECTION_COUNT; i++) order[i] = i;
					std::sort(order, order + EmuProfile::SECTION_COUNT,
					          [&](unsigned int a, unsigned int b) { return profile.share[a] > profile.share[b]; });
					char text[160];
					int length = std::snprintf(text, sizeof(text), "PS2 thread:");
					for(unsigned int i = 0; i < EmuProfile::SECTION_COUNT && length < 140; i++)
					{
						float share = profile.share[order[i]];
						if(share < 0.01f) break;
						length += std::snprintf(text + length, sizeof(text) - length, " %s %.0f%%", EmuProfile::GetSectionName(order[i]), share * 100.0f);
					}
					profileLine = text;
					std::printf("%s\n", text);
				}
				if(gpu)
				{
					auto totals = GetHardwareGs(session.get())->GetDisplayStats();
					displayLastSecond = totals;
					displayLastSecond.fromTarget -= displayTotals.fromTarget;
					displayLastSecond.fromMemory -= displayTotals.fromMemory;
					displayLastSecond.skipped -= displayTotals.skipped;
					displayLastSecond.disabled -= displayTotals.disabled;
					displayTotals = totals;
					std::printf("display: target %u memory %u skipped %u off %u  buf %05X w %u psm %X y %u\n", displayLastSecond.fromTarget,
					            displayLastSecond.fromMemory, displayLastSecond.skipped, displayLastSecond.disabled, displayLastSecond.bufPtr,
					            displayLastSecond.bufWidth, displayLastSecond.psm, displayLastSecond.offsetY);
				}
				for(const auto& usage : threadUsage)
				{
					std::printf("cpu %-18s %5.1f%%\n", usage.name.c_str(), usage.cpuPercent);
				}
				float eeIdle = session->GetEeIdleRatio();
				std::printf("fps vm %.1f out %.1f ee-idle %.0f%%\n", vmFps, presentFps, eeIdle * 100.0f);
				if((settings.eeCycleRate == 0) && autoRate.Update(eeIdle, vmFps, targetFps, stallShare))
				{
					std::printf("auto ee cycle rate: %u%%\n", autoRate.GetRate());
					session->SetSpeedHacks(ToSpeedHacks(settings, autoRate));
				}
				if(!tuner.IsDone())
				{
					if(tuner.Update(vmFps, targetFps, stallShare))
					{
						settings.threadedVu1 = tuner.GetChoice().threadedVu1;
						settings.frameSkip = tuner.GetChoice().frameSkip;
						std::printf("first-boot tuning: trying threaded_vu1=%d frame_skip=%u\n", settings.threadedVu1 ? 1 : 0, settings.frameSkip);
						session->SetSpeedHacks(ToSpeedHacks(settings, autoRate));
					}
					if(tuner.IsDone())
					{
						SaveAutoTune(path, tuner);
						// A settings file saved before tuning finished holds the old values.
						if(std::ifstream(SettingsPathFor(path))) SaveSettings(path, settings);
						std::printf("first-boot tuning: done, threaded_vu1=%d frame_skip=%u (%.1f fps)\n", settings.threadedVu1 ? 1 : 0,
						            settings.frameSkip, tuner.GetFinalFps());
					}
				}
				if(!stallPcs.empty())
				{
					std::vector<std::pair<uint32_t, uint32_t>> hottest(stallPcs.begin(), stallPcs.end());
					std::sort(hottest.begin(), hottest.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
					auto debug = session->GetDebugState();
					char text[320];
					int length = std::snprintf(text, sizeof(text), "no output %us: EE pc %08X ra %08X  IOP pc %08X ra %08X thr %d  INTC %X/%X  DMAC %08X  VU1 %04X pc %04X %ums  EE hot:",
					                           static_cast<unsigned int>(stalledFor / 1000000), debug.eePc, debug.eeRa, debug.iopPc,
					                           debug.iopRa, debug.iopThread, debug.intcStat, debug.intcMask, debug.dmacStat,
					                           debug.vu1Start, debug.vu1Pc, debug.vu1RunMs);
					for(size_t i = 0; i < std::min<size_t>(hottest.size(), 4) && length < 290; i++)
					{
						length += std::snprintf(text + length, sizeof(text) - length, " %08X(%u)", hottest[i].first, hottest[i].second);
					}
					stallSummary = text;
					std::printf("%s\n", text);
					// Code of the loop the EE spins in (hot addresses near the
					// hottest one) and the EE registers, to see what it waits for.
					uint32_t hot = hottest[0].first, lo = hot, hi = hot;
					for(size_t i = 1; i < std::min<size_t>(hottest.size(), 6); i++)
					{
						uint32_t pc = hottest[i].first;
						if((pc + 0x100 > hot) && (pc < hot + 0x100))
						{
							lo = std::min(lo, pc);
							hi = std::max(hi, pc);
						}
					}
					lo = (lo - 0x10) & ~0x1Fu;
					hi = std::min(hi + 0x14, lo + 24 * 4 - 4);
					std::string detail;
					char line[128];
					for(uint32_t address = lo; address <= hi; address += 32)
					{
						int n = std::snprintf(line, sizeof(line), "%08X:", address);
						for(uint32_t a = address; (a < address + 32) && (a <= hi); a += 4)
							n += std::snprintf(line + n, sizeof(line) - n, " %08X", session->ReadEeWord(a));
						detail += line;
						detail += "\n";
					}
					static const char* names[4] = {"r0-7  ", "r8-15 ", "r16-23", "r24-31"};
					for(int row = 0; row < 4; row++)
					{
						int n = std::snprintf(line, sizeof(line), "%s:", names[row]);
						for(int r = row * 8; r < row * 8 + 8; r++)
							n += std::snprintf(line + n, sizeof(line) - n, " %08X", debug.eeGpr[r]);
						detail += line;
						detail += "\n";
					}
					std::snprintf(line, sizeof(line), "IPU ctrl %08X bp %08X  D4(to IPU) %X madr %08X qwc %X  D3(from) %X qwc %X", debug.ipuCtrl,
					              debug.ipuBp, debug.d4Chcr, debug.d4Madr, debug.d4Qwc, debug.d3Chcr, debug.d3Qwc);
					detail += line;
					detail += "\n";
					for(const auto& warning : CLog::GetInstance().GetRecentWarnings())
					{
						detail += warning.substr(0, 100);
						detail += "\n";
					}
					stallDetail = detail;
					std::printf("%s", detail.c_str());
					stallPcs.clear();
				}
				newContent |= settings.showStats;
			}

			// Redrawing an unchanged screen costs GPU time the GS needs.
			if(!newContent && (now >= stateMessageUntil) && (now - lastPresent < 100000))
			{
				if(!gpu) sceKernelDelayThread(2000); //the GPU path waits in Pump()
				continue;
			}
			newContent = false;
			lastPresent = now;

			if(g_gsWaitSplit && !GsProfile::g_threadState)
			{
				g_gsThreadId = sceKernelGetThreadId();
				GsProfile::g_threadState = ReadGsThreadState;
			}
			const uint64_t presentStart = sceKernelGetProcessTimeWide();
			BeginFrame();
			DrawScreen(screen, settings.stretch);
			if(now < stateMessageUntil)
			{
				Gfx::Rect(0, SCREEN_HEIGHT - 40, 360, 40, Gfx::Rgba(0, 0, 0, 180));
				Gfx::Text(12, SCREEN_HEIGHT - 14, COLOR_WHITE, 0.8f, stateMessage.c_str());
			}
			if(settings.showStats)
			{
				int lines = 7 + static_cast<int>(threadUsage.size());
				Gfx::Rect(0, 0, 640, 10 + lines * 20, Gfx::Rgba(0, 0, 0, 160));
				std::string ipuLine;
				Gfx::Textf(8, 20, COLOR_WHITE, 0.7f, "VM %.1f fps  out %.1f fps  %ux%u  " VITAPS2_BUILD, vmFps, presentFps, screen.width, screen.height);
				uint32_t eeRate = (settings.eeCycleRate == 0) ? autoRate.GetRate() : settings.eeCycleRate;
				Gfx::Textf(8, 40, COLOR_GREY, 0.7f, "EE idle %.0f%%  rate %u%%%s  JIT %u/%u KB  %s", session->GetEeIdleRatio() * 100.0f,
				           eeRate, (settings.eeCycleRate == 0) ? " auto" : "",
				           static_cast<unsigned int>(VitaJit_GetUsedBytes() / 1024),
				           static_cast<unsigned int>(VitaJit_GetCapacity() / 1024),
				           discSerial.empty() ? "" : discSerial.c_str());
				if(gpu)
				{
					auto stats = GetHardwareGs(session.get())->GetLastFrameStats();
					Gfx::Textf(8, 60, COLOR_GREY, 0.7f, "GPU draws %u  tex %u  rt dl %u up %u  ~blend %u", stats.drawCalls,
					           stats.textureUploads, stats.targetDownloads, stats.targetUploads, stats.approximateBlends);
				}
				else
				{
					Gfx::Text(8, 60, COLOR_GREY, 0.7f, "Software renderer");
				}
				{
					//SPU thread waits per second (full syncs / register reads waiting on the mixer)
					static uint64_t spuRateTime = 0;
					static uint32_t spuLastFull = 0, spuLastRead = 0, spuFullRate = 0, spuReadRate = 0;
					uint64_t now = sceKernelGetProcessTimeWide();
					uint32_t fullSyncs = session->GetVm()->GetSpuFullSyncCount();
					uint32_t readWaits = session->GetVm()->GetSpuReadAccessCount();
					if(now - spuRateTime >= 1000000)
					{
						spuFullRate = fullSyncs - spuLastFull;
						spuReadRate = readWaits - spuLastRead;
						spuLastFull = fullSyncs;
						spuLastRead = readWaits;
						spuRateTime = now;
					}
					Gfx::Textf(8, 80, COLOR_GREY, 0.7f, "Audio tempo %.0f%%  underruns %u  spu waits/s %u+%u", CSH_Vita::GetTempo() * 100.0f,
					           CSH_Vita::GetUnderruns(), spuFullRate, spuReadRate);
				}
				{
					//IPU (movie decoder) activity per second: commands, output, DMA3 stalls
					static uint64_t ipuRateTime = 0;
					static CIPU::STATS ipuLast, ipuRate;
					const auto& ipuNow = CIPU::GetStats();
					uint64_t now = sceKernelGetProcessTimeWide();
					if(now - ipuRateTime >= 1000000)
					{
						for(int c = 0; c < 16; c++) ipuRate.commands[c] = ipuNow.commands[c] - ipuLast.commands[c];
						ipuRate.outBytes = ipuNow.outBytes - ipuLast.outBytes;
						ipuRate.outStalls = ipuNow.outStalls - ipuLast.outStalls;
						ipuLast = ipuNow;
						ipuRateTime = now;
					}
					if(ipuRate.outBytes || ipuRate.commands[1] || ipuRate.commands[2] || ipuRate.commands[3])
					{
						char text[160];
						std::snprintf(text, sizeof(text), "IPU/s: idec %u bdec %u vdec %u fdec %u csc %u  out %u KB  stalls %u",
						              ipuRate.commands[1], ipuRate.commands[2], ipuRate.commands[3], ipuRate.commands[4],
						              ipuRate.commands[7], static_cast<unsigned int>(ipuRate.outBytes / 1024), ipuRate.outStalls);
						ipuLine = text;
					}
				}
				if(gpu)
				{
					const auto& d = displayLastSecond;
					Gfx::Textf(8, 100, COLOR_GREY, 0.7f, "Display/s: gpu %u  mem %u  skip %u  off %u  buf %05X w%u psm%X y%u", d.fromTarget,
					           d.fromMemory, d.skipped, d.disabled, d.bufPtr, d.bufWidth, d.psm, d.offsetY);
				}
				if(!stallSummary.empty())
				{
					// Long line: wrap it under the overlay.
					std::string wrapped = stallSummary;
					for(size_t at = 90; at < wrapped.size(); at += 91) wrapped.insert(at, "\n");
					Gfx::Text(8, 290, COLOR_WARN, 0.6f, wrapped.c_str());
					Gfx::Text(8, 345, COLOR_WARN, 0.6f, stallDetail.c_str());
				}
				Gfx::Text(8, 120, COLOR_ACCENT, 0.7f, profileLine.c_str());
				Gfx::Text(8, 140, COLOR_ACCENT, 0.7f, "CPU per thread (100% = one core):");
				int line = 0;
				for(const auto& usage : threadUsage)
				{
					uint32_t color = (usage.cpuPercent > 90.0f) ? COLOR_WARN : COLOR_GREY;
					Gfx::Textf(16, 160 + line * 20, color, 0.7f, "%-18s %5.1f%%", usage.name.c_str(), usage.cpuPercent);
					line++;
				}
				if(!ipuLine.empty())
				{
					Gfx::Text(8, 160 + line * 20, COLOR_ACCENT, 0.7f, ipuLine.c_str());
				}
			}
			EndFrame();
			g_presentUs += sceKernelGetProcessTimeWide() - presentStart;
			if(g_drainEvery != 0 && (++g_drainPresents % g_drainEvery) == 0)
			{
				uint64_t drainStart = sceKernelGetProcessTimeWide();
				if(GpuGl::g_active) glFinish();
				else Gpu::Device().Finish();
				uint64_t drainUs = sceKernelGetProcessTimeWide() - drainStart;
				g_drainUs += drainUs;
				g_drainMaxUs = std::max(g_drainMaxUs, drainUs);
				g_drains++;
			}
		}
		GsProfile::g_threadState = nullptr;
		if(g_gsWaitSplit)
		{
			if(FILE* stateFile = std::fopen(VITAPS2_DATA_DIR "/gs_states.txt", "w"))
			{
				std::fprintf(stateFile, "GS thread samples by status bit:");
				for(int i = 0; i < 8; i++) std::fprintf(stateFile, " %d:%llu", i, static_cast<unsigned long long>(g_gsStateCounts[i]));
				std::fprintf(stateFile, "\n");
				const char* kinds[4] = {"batch program", "fixed function", "world slot", "retained world"};
				for(int k = 0; k < 4; k++)
					std::fprintf(stateFile, "GL draws, %s: %llu, vertices or indices %llu\n", kinds[k], static_cast<unsigned long long>(CGSH_Hardware::g_drawsByKind[k]),
					             static_cast<unsigned long long>(CGSH_Hardware::g_drawElementsByKind[k]));
				const char* worldKinds[4] = {"retained", "slot", "skinning slot", "other"};
				for(int k = 0; k < 4; k++)
					std::fprintf(stateFile, "world batches, %s: %llu, vertices %llu\n", worldKinds[k], static_cast<unsigned long long>(CGSH_Hardware::g_worldBatchesByKind[k]),
					             static_cast<unsigned long long>(CGSH_Hardware::g_worldVerticesByKind[k]));
				std::fprintf(stateFile, "world batches that joined the open slot: %llu\n", static_cast<unsigned long long>(CGSH_Hardware::g_worldSlotShares));
				std::fprintf(stateFile, "sprites that joined the previous column's draw: %llu\n", static_cast<unsigned long long>(CGSH_Hardware::g_stripMerges));
				std::fprintf(stateFile, "alpha CLUT passes: %llu, results reused: %llu\n", static_cast<unsigned long long>(CGSH_Hardware::g_alphaClutPassesTotal),
				             static_cast<unsigned long long>(CGSH_Hardware::g_alphaClutReuses));
				std::fprintf(stateFile, "solid read-backs: %llu (%llu pixels), colours learned %llu, pixels differing from the GPU %llu\n", static_cast<unsigned long long>(CGSH_Hardware::g_solidReadbacks),
				             static_cast<unsigned long long>(CGSH_Hardware::g_solidReadbackPixels), static_cast<unsigned long long>(CGSH_Hardware::g_solidLearned),
				             static_cast<unsigned long long>(CGSH_Hardware::g_solidReadbackMismatches));
				std::fprintf(stateFile, "solid colours not learned (read-back not one colour): %llu; first difference at %u,%u: GPU %08X, written %08X\n", static_cast<unsigned long long>(CGSH_Hardware::g_solidLearnFailures),
				             CGSH_Hardware::g_solidFirstMismatch[0], CGSH_Hardware::g_solidFirstMismatch[1], CGSH_Hardware::g_solidFirstMismatch[2], CGSH_Hardware::g_solidFirstMismatch[3]);
				std::fprintf(stateFile, "world scratch chunks: %llu, draws from them: %llu\n", static_cast<unsigned long long>(CGSH_Hardware::g_worldScratchChunks), static_cast<unsigned long long>(CGSH_Hardware::g_worldScratchDraws));
				std::fprintf(stateFile, "solid uploads: %llu (%llu pixels), pixels differing from memory %llu\n", static_cast<unsigned long long>(CGSH_Hardware::g_solidUploads),
				             static_cast<unsigned long long>(CGSH_Hardware::g_solidUploadPixels), static_cast<unsigned long long>(CGSH_Hardware::g_solidUploadMismatches));
				std::fprintf(stateFile, "triangles to the CPU clipper: %llu, rejected before clipping: %llu\n", static_cast<unsigned long long>(CGSH_Hardware::g_worldClipCalls),
				             static_cast<unsigned long long>(CGSH_Hardware::g_worldClipRejected));
				std::fprintf(stateFile, "game frames: %u\n", CGSH_Hardware::g_gameFrames);
				std::fclose(stateFile);
			}
		}
		if(g_drains != 0)
		{
			if(FILE* drainFile = std::fopen(DRAIN_PATH, "w"))
			{
				std::fprintf(drainFile, "every %u presents: %llu waits, mean %.2f ms, max %.2f ms, over %llu presents\n", g_drainEvery,
				             static_cast<unsigned long long>(g_drains), g_drainUs / 1000.0 / g_drains, g_drainMaxUs / 1000.0,
				             static_cast<unsigned long long>(g_drainPresents));
				std::fclose(drainFile);
			}
		}

		if(session) session->Pause(); //the emulation thread's vblank hook reads EE RAM through the movie HLE: stop it first
		mpegHle.Disable();
		if(settings.jitCache)
		{
			std::printf("%s\n", JitCacheSetup::Describe().c_str());
			JitCacheSetup::Close();
		}
		mpegShadow.Disable();
		session.reset();
		sessionPtr = nullptr;
		if(perfFile) std::fclose(perfFile);
	}

	bool ReadAutostart(AUTOSTART& autostart)
	{
		std::ifstream file(AUTOSTART_PATH);
		if(!file) return false;
		std::string line;
		while(std::getline(file, line))
		{
			while(!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
			auto eq = line.find('=');
			if(eq == std::string::npos) continue;
			std::string key = line.substr(0, eq), value = line.substr(eq + 1);
			if(key == "game") autostart.game = value;
			else if(key == "seconds") autostart.seconds = static_cast<uint32_t>(std::strtoul(value.c_str(), nullptr, 10));
			else autostart.settings.emplace_back(key, value);
		}
		file.close();
		sceIoRemove(AUTOSTART_DONE_PATH);
		sceIoRename(AUTOSTART_PATH, AUTOSTART_DONE_PATH);
		return !autostart.game.empty();
	}
}

//The GXM self test's draws through vitaGL (2000 batches of 64 vertices into a 512x512 FBO, uniforms per draw)
static std::string GlDrawCostTest()
{
	std::string report;
	char line[256];
	const char* vs = "attribute vec2 aPosition;\nattribute vec4 aColor;\nuniform vec4 uScale;\nvarying vec4 vColor;\nvoid main()\n{\n	gl_Position = vec4(aPosition * uScale.xy + uScale.zw, 0.5, 1.0);\n	vColor = aColor;\n}\n";
	const char* fs = "varying vec4 vColor;\nvoid main()\n{\n	gl_FragColor = vColor;\n}\n";
	auto compile = [](GLenum type, const char* source) {
		GLuint shader = glCreateShader(type);
		glShaderSource(shader, 1, &source, nullptr);
		glCompileShader(shader);
		return shader;
	};
	GLuint program = glCreateProgram();
	glAttachShader(program, compile(GL_VERTEX_SHADER, vs));
	glAttachShader(program, compile(GL_FRAGMENT_SHADER, fs));
	glBindAttribLocation(program, 0, "aPosition");
	glBindAttribLocation(program, 1, "aColor");
	glLinkProgram(program);
	GLint scale = glGetUniformLocation(program, "uScale");
	GLuint texture = 0, framebuffer = 0;
	glGenTextures(1, &texture);
	glBindTexture(GL_TEXTURE_2D, texture);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 512, 512, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
	glGenFramebuffers(1, &framebuffer);
	glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texture, 0);
	glViewport(0, 0, 512, 512);
	glDisable(GL_DEPTH_TEST);
	glDisable(GL_BLEND);
	glUseProgram(program);
	struct VERTEX
	{
		float x, y;
		uint32_t color;
	};
	const uint32_t batches = 2000, perBatch = 64;
	std::vector<VERTEX> vertices(batches * perBatch);
	for(uint32_t b = 0; b < batches; b++)
		for(uint32_t n = 0; n < perBatch; n++)
			vertices[b * perBatch + n] = {static_cast<float>((b * 7 + n * 13) % 512), static_cast<float>((b * 11 + n * 5) % 512), 0xFF000000u | (b * 2654435761u)};
	glEnableVertexAttribArray(0);
	glEnableVertexAttribArray(1);
	glFinish();
	uint64_t begin = sceKernelGetProcessTimeWide();
	for(uint32_t b = 0; b < batches; b++)
	{
		glUniform4f(scale, 2.0f / 512.0f, -2.0f / 512.0f, -1.0f, 1.0f);
		glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(VERTEX), &vertices[b * perBatch].x);
		glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(VERTEX), &vertices[b * perBatch].color);
		glDrawArrays(GL_TRIANGLES, 0, 63);
	}
	uint64_t submitted = sceKernelGetProcessTimeWide();
	glFinish();
	uint64_t finished = sceKernelGetProcessTimeWide();
	std::snprintf(line, sizeof(line), "vitaGL draws: %u batches of %u vertices: CPU %.2f us a draw (%llu us), GPU done %llu us later\n", batches, perBatch,
	              static_cast<double>(submitted - begin) / batches, static_cast<unsigned long long>(submitted - begin),
	              static_cast<unsigned long long>(finished - submitted));
	report += line;
	glBindFramebuffer(GL_FRAMEBUFFER, 0);
	glDeleteFramebuffers(1, &framebuffer);
	glDeleteTextures(1, &texture);
	glDeleteProgram(program);
	return report;
}

int main()
{
	sceIoMkdir(DATA_PATH, 0777);
	// Polling loops with a timeout counter are not idle by default (poll_loop_idle=1 turns it on): the
	// skipped slice time likely runs the counter out sooner in real time than the device it waits for answers
	// (Resident Evil 4: 0.5 against 3.9 game fps from the same state, 2026-12-12).
	CEeBasicBlock::g_pollLoopIdle = false;
	// Everything printed (ours and Play!'s) goes to a log file for bug reports.
	if(std::freopen(LOG_PATH, "w", stdout)) setvbuf(stdout, nullptr, _IOLBF, 0);
	if(std::freopen(LOG_PATH, "a", stderr)) setvbuf(stderr, nullptr, _IONBF, 0);
	std::printf("VitaPS2 %s starting\n", VITAPS2_BUILD);
	// Aborts (uncaught exceptions) leave no crash dump: record why.
	std::set_terminate([]() {
		if(FILE* file = std::fopen(VITAPS2_DATA_DIR "/crash.txt", "w"))
		{
			const char* what = "no exception";
			if(auto exception = std::current_exception())
			{
				try
				{
					std::rethrow_exception(exception);
				}
				catch(const std::exception& e)
				{
					what = e.what();
				}
				catch(...)
				{
					what = "unknown exception type";
				}
			}
			std::fprintf(file, "VitaPS2 %s terminate: %s\n", VITAPS2_BUILD, what);
			std::fclose(file);
		}
		std::abort();
	});
	ThreadProfiler::RegisterCurrentThread("UI/GPU");
	// Core 3 (with a plugin such as CapUnlocker) for the light threads: audio, profiler, movie copy
	VitaCores::Detect();
	// Core 1: keep core 0 free for the EE/IOP thread (the bottleneck).
	sceKernelChangeThreadCpuAffinityMask(sceKernelGetThreadId(), 0x20000 /* SCE_KERNEL_CPU_MASK_USER_1 */);

	// Maximum clocks. Only raise them: an overclocking plugin (PSVshell,
	// LOLIcon) may already run the CPU at 500 MHz, which must be kept.
	// Each step is logged before it runs (stderr: unbuffered): the first run under a PSVshell 500 MHz
	// profile (7 Dec 2026) hung after "core 3" and before the clocks line, somewhere in here
	std::fprintf(stderr, "clocks before: cpu %d MHz, bus %d, gpu %d, xbar %d\n", scePowerGetArmClockFrequency(), scePowerGetBusClockFrequency(),
	             scePowerGetGpuClockFrequency(), scePowerGetGpuXbarClockFrequency());
	if(scePowerGetArmClockFrequency() < 444)
	{
		std::fprintf(stderr, "clocks: setting cpu 444\n");
		scePowerSetArmClockFrequency(444);
	}
	if(scePowerGetBusClockFrequency() < 222)
	{
		std::fprintf(stderr, "clocks: setting bus 222\n");
		scePowerSetBusClockFrequency(222);
	}
	if(scePowerGetGpuClockFrequency() < 222)
	{
		std::fprintf(stderr, "clocks: setting gpu 222\n");
		scePowerSetGpuClockFrequency(222);
	}
	if(scePowerGetGpuXbarClockFrequency() < 166)
	{
		std::fprintf(stderr, "clocks: setting xbar 166\n");
		scePowerSetGpuXbarClockFrequency(166);
	}
	std::printf("clocks: cpu %d MHz, bus %d, gpu %d, xbar %d\n", scePowerGetArmClockFrequency(), scePowerGetBusClockFrequency(),
	            scePowerGetGpuClockFrequency(), scePowerGetGpuXbarClockFrequency());
	if(SceUID guard = sceKernelCreateThread("clock_guard", ClockGuardThread, 0x10000100, 0x2000, 0, 0, nullptr); guard >= 0) sceKernelStartThread(guard, 0, nullptr);

	sceCtrlSetSamplingMode(SCE_CTRL_MODE_ANALOG_WIDE);

	sceIoMkdir(GAMES_PATH, 0777);
	sceIoMkdir(SETTINGS_PATH, 0777);
	sceIoMkdir(STATES_PATH, 0777);
	sceIoMkdir(JIT_CACHE_PATH, 0777);

	// Before vitaGL, which takes most of the remaining memory for its pools.
	CEeExecutor::g_hotLayoutArenaBegin = &VitaJit_BeginArena;
	CEeExecutor::g_hotLayoutArenaEnd = &VitaJit_EndArena;
	if(!VitaJit_Init(JIT_POOL_MIN, JIT_POOL_MAX))
	{
		std::string details = VitaJit_GetDiagnostics() +
		                      "\nIf the error is 0x80020??? check that \"Unsafe Homebrew\" is enabled\n"
		                      "in HENkaku Settings. Please report this screen with log.txt.";
		CpuScreen_ShowMessage("Cannot allocate JIT memory", details);
		sceKernelExitProcess(0);
		return 0;
	}

	if(!HasShaderCompiler())
	{
		CpuScreen_ShowMessage("Missing libshacccg.suprx",
		                      "VitaPS2 draws with vitaGL, which needs the runtime shader compiler.\n"
		                      "Extract it with ShaRKBR33D (or SharkF00D) so that this file exists:\n"
		                      "  ur0:data/libshacccg.suprx\n\n"
		                      "Many Vita ports need it; you only have to do this once.");
		sceKernelExitProcess(0);
		return 0;
	}

	SceKernelFreeMemorySizeInfo memInfo = {};
	memInfo.size = sizeof(memInfo);
	sceKernelGetFreeMemorySize(&memInfo);
	std::printf("free memory before vitaGL: user %u KB, cdram %u KB, phycont %u KB\n", memInfo.size_user / 1024,
	            memInfo.size_cdram / 1024, memInfo.size_phycont / 1024);
	//Native GXM self test (docs/GXM_RENDERER.md stage 0): ux0:data/VitaPS2/gxm_selftest.txt present. Runs
	//before vitaGL owns GXM, writes gxm_selftest_result.txt; the same draws through vitaGL follow below
	bool gxmSelfTest = false;
	{
		SceIoStat stat;
		if(sceIoGetstat(VITAPS2_DATA_DIR "/gxm_selftest.txt", &stat) >= 0)
		{
			//The file says which: "gl" the vitaGL draws (GXM can only be initialised once per process), "api" every
			//Gpu::CDevice call through GpuGxm (stage 2), else the stage 0 GXM core test
			char kind[8] = {};
			if(FILE* file = std::fopen(VITAPS2_DATA_DIR "/gxm_selftest.txt", "r"))
			{
				std::fread(kind, 1, sizeof(kind) - 1, file);
				std::fclose(file);
			}
			gxmSelfTest = true;
			if(std::strncmp(kind, "gl", 2) != 0)
			{
				if(std::strncmp(kind, "api", 3) == 0) Gpu::SetGxmShaderCacheDir(VITAPS2_DATA_DIR "/gxp");
				std::string report = (std::strncmp(kind, "api", 3) == 0) ? Gpu::GxmApiSelfTest() : Gxm::SelfTest();
				if(FILE* file = std::fopen(VITAPS2_DATA_DIR "/gxm_selftest_result.txt", "w"))
				{
					std::fputs(report.c_str(), file);
					std::fclose(file);
				}
				sceIoRemove(VITAPS2_DATA_DIR "/gxm_selftest.txt");
				sceKernelExitProcess(0);
			}
		}
	}
	//GPU back end (docs/GXM_RENDERER.md): native GXM when ux0:data/VitaPS2/gpu_gxm.txt is present, else vitaGL.
	//GXM and vitaGL cannot share the process: with GXM no GL call may run (GpuGl::g_active)
	static std::unique_ptr<Gpu::CDevice> gxmDevice;
	{
		SceIoStat stat;
		if(sceIoGetstat(VITAPS2_DATA_DIR "/gpu_gxm.txt", &stat) >= 0)
		{
			sceIoMkdir(VITAPS2_DATA_DIR "/gxp", 0777);
			Gpu::SetGxmShaderCacheDir(VITAPS2_DATA_DIR "/gxp");
			gxmDevice = Gpu::CreateGxm();
			std::string error;
			if(gxmDevice->Init(SCREEN_WIDTH, SCREEN_HEIGHT, error))
			{
				Gpu::SetDevice(gxmDevice.get());
				GpuGl::g_active = false;
				std::printf("gpu: native GXM\n");
			}
			else
			{
				std::printf("gpu: GXM failed (%s), vitaGL\n", error.c_str());
				gxmDevice->Shutdown();
				gxmDevice.reset();
			}
		}
	}
	if(GpuGl::g_active)
	{
		// Compiled fixed-function shaders are cached so they are only built once.
		sceIoMkdir(VITAPS2_DATA_DIR "/shaders", 0777);
		vglSetShaderCachePath(VITAPS2_DATA_DIR "/shaders/");
		CGSH_Hardware::g_glObjectDumpPath = VITAPS2_DATA_DIR "/globjects.txt";
		vglInitExtended(0x80000, SCREEN_WIDTH, SCREEN_HEIGHT, GL_RAM_LEFT_FREE, SCE_GXM_MULTISAMPLE_NONE);
		vglWaitVblankStart(GL_TRUE);
	}
	if(!Gfx::Init())
	{
		CpuScreen_ShowMessage("Graphics initialization failed", "vitaGL could not create the UI textures.\nPlease report this with log.txt.");
		sceKernelExitProcess(0);
		return 0;
	}
	Theme::Init();
	if(gxmSelfTest)
	{
		std::string report = GlDrawCostTest();
		if(FILE* file = std::fopen(VITAPS2_DATA_DIR "/gxm_selftest_result.txt", "a"))
		{
			std::fputs(report.c_str(), file);
			std::fclose(file);
		}
		sceIoRemove(VITAPS2_DATA_DIR "/gxm_selftest.txt");
		sceKernelExitProcess(0);
	}
	//Read-back self test (glReadPixels against the texture's memory): ux0:data/VitaPS2/readback_test.txt present
	{
		SceIoStat stat;
		if(GpuGl::g_active && (sceIoGetstat(VITAPS2_DATA_DIR "/readback_test.txt", &stat) >= 0))
		{
			sceIoRemove(VITAPS2_DATA_DIR "/readback_test_result.txt");
			CGSH_Hardware::RunReadbackSelfTest(VITAPS2_DATA_DIR "/readback_test_result.txt");
		}
	}
	//Shader self test (vitaGL's GLSL translation): ux0:data/VitaPS2/shader_test.txt present
	{
		SceIoStat stat;
		if(GpuGl::g_active && (sceIoGetstat(VITAPS2_DATA_DIR "/shader_test.txt", &stat) >= 0))
		{
			sceIoRemove(VITAPS2_DATA_DIR "/shader_test_result.txt");
			CGSH_Hardware::RunShaderSelfTest(VITAPS2_DATA_DIR "/shader_test_result.txt");
		}
	}

	try
	{
		CEmuSession::SetDataPaths(DATA_PATH, "app0:");
	}
	catch(const std::exception& e)
	{
		ShowMessage("Initialization failed", e.what());
	}

	{
		AUTOSTART autostart;
		if(ReadAutostart(autostart))
		{
			std::printf("autostart: %s for %u s\n", autostart.game.c_str(), autostart.seconds);
			RunGame(autostart.game, &autostart);
			if(autostart.seconds)
			{
				Gfx::Shutdown();
				sceKernelExitProcess(0);
				return 0;
			}
		}
	}

	while(true)
	{
		auto path = RunBrowser();
		if(path.empty()) break;
		RunGame(path);
	}

	Gfx::Shutdown();
	sceKernelExitProcess(0);
	return 0;
}
