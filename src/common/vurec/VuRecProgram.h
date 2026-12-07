#pragma once
// VuRec program mode (docs/VU_AOT_PLAN.md): a VU1 program, all the code reachable from its
// entry up to its E bits, compiled as one function when it starts (MSCAL/MSCNT), cached by
// entry address and checked against the micro code it was made from.
#include <cstdint>
#include <functional>
#include <string>

class CVpu;

namespace VuRec
{
	enum class PROGRAM_MODE
	{
		OFF,
		RUN,    //the program's code runs (ARM on the Vita, the IR interpreter on the PC)
		VERIFY, //the program's code runs on a copy, then the JIT for real; compared
	};
	extern PROGRAM_MODE g_programMode;
	//The program as ARM code (Vita) or through the IR interpreter (PC)
	extern bool g_programArm;
	//Sticky flag work left out while no status reader is in micro memory (as VuRec's g_stickyDead)
	extern bool g_programStickyDead;
	//Fields promoted across the program's calls (XGKICK) and in programs without loops
	extern bool g_programPromote;
	//The most used fields only, at most these many (registers: more go through the stack at joins)
	extern uint32_t g_programPromoteI32;
	extern uint32_t g_programPromoteV128;
	//No "quota used up" exits inside a program (it runs to its end; the quota still counted)
	extern bool g_programNoQuota;
	//The pending FMAC write masks (pipeFmacWrite lanes) followed through the program as sets of
	//constants: stall checks whose answer is the same on every way in fold, with the branch
	extern bool g_programKnownMasks;
	//MAC results a member leaves queued for the code after it: the queue work moves to the exits
	//whose next code may read them (none at the others)
	extern bool g_programMacSink;
	//Flag ring slot times followed across blocks and members (time minus pipeTime by distance
	//below the index): the 8-slot scans of a flag read fold where the answer is known (FoldFlagScans)
	extern bool g_programFlagScan;
	//Stores before a quota check block moved onto its exit (SinkStores through jumps)
	extern bool g_programSinkJumps;
	//Programs made on a thread of their own (the JIT runs them until they are ready; a relearnt
	//one runs as it was)
	extern bool g_programBackground;
	//Programs made again for learnt JR targets at most this many times each per boot (the cache keeps the latest)
	extern uint32_t g_programRebuilds;
	//Called first on that thread (the Vita: its core and priority)
	extern std::function<void()> g_programWorkerStart;
	extern std::function<std::string()> g_programProgressExtra; //appended to each progress line (Vita: allocator counters)
	//The report written to this file every few seconds, by the VU thread (empty: not)
	extern std::string g_programReport;
	//Compile phases logged to this file as they end (empty: not)
	extern std::string g_programProgress;

	//CVpu::g_nativeProgram: runs the program starting at 'address' (true: it ended), or leaves it
	//to the JIT (false: nothing done, or stopped at a block boundary with the JIT's state, nPC set)
	bool RunProgram(CVpu&, uint32_t address);

	std::string ProgramSummary();
	//The summary (and the first mismatches, verify) to 'path'
	void WriteProgramReport(const std::string& path);
}
