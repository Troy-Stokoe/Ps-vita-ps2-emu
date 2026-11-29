#pragma once
#include <cstddef>
#include <cstdint>
#include "VuRecIr.h"

namespace VuRec
{
	struct OPT_STATS
	{
		uint64_t loadsForwarded = 0;
		uint64_t lanesExtracted = 0;
		uint64_t lanesInserted = 0;
		uint64_t storesRemoved = 0;
		uint64_t folded = 0;
		uint64_t branchesFolded = 0;
		uint64_t removed = 0;
		uint64_t cse = 0;
		uint64_t guards = 0; //functions with an entry guard (ordered pipeTime compares folded)
		uint64_t stickySplit = 0; //MdAccumSz turned into S/Z OR chains
	};

	//Field forwarding, folding (constants, x + c chains, compares of the same base + offsets),
	//dead stores, dead code. Results are unchanged (checked by the verification harness).
	void Optimize(CFunction&, OPT_STATS&);
	size_t CountInstructions(const CFunction&);
}
