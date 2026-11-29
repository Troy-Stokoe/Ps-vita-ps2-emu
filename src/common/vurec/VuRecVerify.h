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
	};

	//Every VU1 block execution of the given context goes through VuRec (docs/VU_RECOMPILER.md).
	//When verifying, VuRec and the existing JIT run from the same state; the state, VU1 memory
	//and the kicks are compared and the JIT's results are kept. Mismatches go to the log file
	//(the first ones in full); vurec_summary.txt (next to it) is rewritten now and then on the Vita.
	//optimize: VuRecOpt before interpreting (always for the ARM code)
	void StartVerify(CMIPS& vu1Context, uint32_t vuMemSize, const std::string& logPath, bool optimize, MODE mode = MODE::VERIFY_INTERP);
	std::string VerifySummary();
	//vurec_hot.txt (the hottest blocks' IR) and vurec_hot_XXXX.bin (their ARM code)
	void WriteHotBlocks();
}
