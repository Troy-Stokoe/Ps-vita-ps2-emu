#pragma once
#include <string>

// EeRec verification (docs/EE_RECOMPILER.md): every EE block execution goes through a hook
// (EE blocks unlinked, no indirect dispatch). Each block VuRec's converter takes runs first in the
// IR interpreter on the real context with its guest stores kept aside, the state is put back, then
// the existing JIT runs the block; every MIPSSTATE word and every stored byte is compared. The
// JIT's results are kept. Executions that would reach a memory handler, and blocks with helper
// calls (side effects), are counted and not compared.
namespace EeRec
{
	//optimize: VuRecOpt before interpreting
	void StartVerify(const std::string& logPath, bool optimize);
	std::string VerifySummary();
}
