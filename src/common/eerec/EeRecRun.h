#pragma once
#include <cstdint>
#include <string>

// EeRec on the device (docs/EE_RECOMPILER.md). Hot EE block starts (the profiler's samples, as for
// tier 2) get a block of EeRec code: the JIT's region there (CEeRegionBlock::Find: blocks of one
// function with branches between them; else the single block) captured as Jitter IR, converted,
// optimized and compiled by VuRec's ARM back end. The block replaces the JIT's block at that start;
// a stub in the JIT's chained frame conventions calls the code, so JIT blocks link to it and it
// leaves through the indirect dispatch like theirs.
//
// Verify mode: blocks are entered from the executor only; each execution runs the IR interpreter
// first (stores kept aside), then the ARM code from the same state; MIPSSTATE and stored bytes are
// compared (eerec_verify.txt). Executions reaching a memory handler are not compared.
class CMIPS;

namespace EeRec
{
	enum class RUN_MODE
	{
		RUN,
		VERIFY,
	};
	//directory: where eerec_summary.txt (and eerec_verify.txt) go, with the trailing slash
	void StartRun(RUN_MODE, const std::string& directory);
	std::string RunSummary();
	void WriteRunSummary();
	//PC tools (eerec_dump --trace): the trace EeRec builds at an address, its IR sizes and ARM code size
	std::string DebugTrace(CMIPS&, uint32_t address, bool dumpIr);
	//Regions: the JIT's multi-block regions (on); off: single blocks only
	extern bool g_regions;
	//Single blocks (no region there) compiled too (on)
	extern bool g_singles;
	//Blocks a trace may hold (8; 24 ran the Vita out of heap while compiling)
	extern uint32_t g_maxMembers;
	//Traces: guest registers as values stored only at the exits (off: loads forwarded, stores where they are)
	extern bool g_promote;
	//Trace exits look the next block up themselves (the indirect table, inline) before the shared thunk (on)
	extern bool g_inlineDispatch;
	//Trace code keeps the cycle quota in r9 like the JIT (on)
	extern bool g_quotaR9;
}
