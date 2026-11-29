#pragma once
#include <cstdint>
#include <string>

class CMIPS;

namespace VuRec
{
	//Verification (docs/VU_RECOMPILER.md): every block of the given VU1 context that VuRec converts
	//runs through the IR interpreter and through the existing JIT from the same state; the state,
	//VU1 memory and the kicks are compared. The JIT's results are kept. Mismatches are written to
	//the log file (the first ones in full).
	//optimize: the function is optimized (VuRecOpt) before it is interpreted
	void StartVerify(CMIPS& vu1Context, uint32_t vuMemSize, const std::string& logPath, bool optimize);
	std::string VerifySummary();
}
