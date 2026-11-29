#pragma once
#include <cstdint>
#include <string>

class CMIPS;

namespace VuRec
{
	enum class MODE
	{
		VERIFY_INTERP, //PC: the IR interpreter against the existing JIT
		VERIFY_ARM,    //Vita: VuRec's ARM code against the existing JIT
		RUN_ARM,       //Vita: VuRec's ARM code runs the blocks it handles
		BENCH_ARM,     //Vita: as RUN_ARM; the hottest blocks benched once (vurec_bench.txt)
	};

	//Every VU1 block execution of the given context goes through VuRec (docs/VU_RECOMPILER.md).
	//When verifying, VuRec and the existing JIT run from the same state; the state, VU1 memory
	//and the kicks are compared and the JIT's results are kept. Mismatches go to the log file
	//(the first ones in full); vurec_summary.txt (next to it) is rewritten now and then on the Vita.
	//optimize: VuRecOpt before interpreting (always for the ARM code)
	void StartVerify(CMIPS& vu1Context, uint32_t vuMemSize, const std::string& logPath, bool optimize, MODE mode = MODE::VERIFY_INTERP);
	std::string VerifySummary();
	//The scheduler's vector pressure limit (VuRecSched); 0: blocks not scheduled
	extern uint32_t g_scheduleMaxLive;
	//Verify: pipeTime moved just before its wraps at the 1M and 2M-th executions (tests the entry guard)
	extern bool g_wrapTest;
	//Run mode: blocks jump straight to the next block's code (setting vurec_chain)
	extern bool g_chaining;
	//Loops of blocks compiled as one function (VuRecRegion; setting vurec_regions)
	extern bool g_regions;
	//Run mode: time spent in VuRec's code measured (setting vurec_time; costs a clock read per call)
	extern bool g_timeRuns;
	//Run mode: block executions before chaining and regions (the successor profile is taken meanwhile)
	extern uint32_t g_trainExecutions;
	//vurec_hot.txt (the hottest blocks' IR) and vurec_hot_XXXX.bin (their ARM code)
	void WriteHotBlocks();
}
