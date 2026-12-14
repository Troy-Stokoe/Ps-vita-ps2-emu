#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include "VuRecIr.h"

namespace VuRec
{
	struct OPT_STATS
	{
		uint64_t loadsForwarded = 0;
		uint64_t lanesExtracted = 0;
		uint64_t lanesInserted = 0;
		uint64_t storesRemoved = 0;
		uint64_t storesSunk = 0; //moved onto exit paths (SinkStores)
		uint64_t folded = 0;
		uint64_t branchesFolded = 0;
		uint64_t removed = 0;
		uint64_t cse = 0;
		uint64_t guards = 0; //functions with an entry guard (ordered pipeTime compares folded)
		uint64_t stickySplit = 0; //MdAccumSz turned into S/Z OR chains
		uint64_t promoted = 0;          //field loads and stores turned into SSA values (loops)
		uint64_t promotedFunctions = 0;
	};

	//Field forwarding, folding (constants, x + c chains, compares of the same base + offsets),
	//dead stores, dead code. Results are unchanged (checked by the verification harness).
	void Optimize(CFunction&, OPT_STATS&);
	//Called after each pass of Optimize and CompileArm with its name (timing; null: not)
	extern thread_local void (*g_passMark)(const char*);
	inline void PassMark(const char* name)
	{
		if(g_passMark) g_passMark(name);
	}
	extern bool g_promoteFields; //fields as SSA values in functions with a loop (on)
	//EeRec traces: fields promoted in functions without a loop too (stores sunk to the exits)
	extern thread_local bool g_promoteStraight;
	//Constant vector stores to fields read word by word split into word stores before promotion (vurec_split_vstore, on)
	extern bool g_splitConstVectorStores;
	//Phis of equal constants (from different blocks) folded to the constant (vurec_phi_const, on)
	extern bool g_phiConstFold;
	//Clamps of values proven finite through phis, constants, MINI/MAX and VF0 dropped (vurec_finite_more, on)
	extern bool g_finiteMore;
	//clamp(broadcast lane of x) made broadcast(clamp(x)): one clamp per vector (vurec_clamp_lane, on)
	extern bool g_clampBeforeLane;
	//EeRec: no promotion at all (loops included)
	extern thread_local bool g_noPromote;
	//Promotion in functions with calls too (VU program mode): the fields written are stored before
	//each call and all promoted fields loaded again after it
	extern thread_local bool g_promoteAcrossCalls;
	//Calls that neither read nor write the context's state fields (VU1 program mode: XGKICK, TOP/ITOP
	//reads): fields stay known across them and stores before them are not kept for them
	extern thread_local bool (*g_contextFreeCall)(const CFunction&, const CInst&);
	//At most this many I32 / V128 fields promoted, the most used (0, 0: no limit)
	extern thread_local uint32_t g_promoteMaxI32;
	extern thread_local uint32_t g_promoteMaxV128;
	//SinkStores also takes stores from the blocks before the exit branch's block, back through
	//single-way jumps into blocks with no other way in (VU program mode: the quota check is its own block)
	extern thread_local bool g_sinkThroughJumps;
	extern bool g_splitSticky;   //sticky accumulation as two OR chains (off: more registers alive, slower on the Vita)
	//Each use after its definition (dominated by it; phi arguments: at their predecessor's end):
	//"" when so, else what is not
	std::string CheckSsa(const CFunction&);
	size_t CountInstructions(const CFunction&);
}
