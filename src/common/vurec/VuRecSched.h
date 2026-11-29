#pragma once
#include <cstdint>
#include "VuRecIr.h"

namespace VuRec
{
	struct SCHED_STATS
	{
		uint64_t blocks = 0;
		uint64_t moved = 0;          //instructions not at their old place
		uint64_t cyclesBefore = 0;   //modelled Cortex-A9 cycles, old order
		uint64_t cyclesAfter = 0;    //and new order
	};

	//Reorders each block's instructions for the Cortex-A9 (in-order NEON: interleaves independent
	//chains so latencies overlap), keeping every data, memory and call dependency: results are
	//unchanged (checked by the verification harness).
	//maxLiveVectors: vector values the order may keep alive at once before it prefers
	//instructions that end some (register pressure)
	void Schedule(CFunction&, SCHED_STATS&, uint32_t maxLiveVectors = 10);
}
