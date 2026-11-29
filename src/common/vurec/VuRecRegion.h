#pragma once
// VuRec regions: several VU blocks compiled as one function (docs/VU_RECOMPILER.md).
#include <cstdint>
#include <vector>
#include "VuRecIr.h"

namespace VuRec
{
	//Where an optimized block can continue: the nPC its continuing exits (EXITDYN) store, when
	//that is a constant or a select of constants. complete: every exit was understood
	std::vector<uint32_t> StaticSuccessors(const CFunction& optimized, bool& complete);

	//One function running the members' captured code (members[0] first): an exit that
	//continues (EXITDYN) to a member's start goes on there, else it leaves as before
	CFunction StitchRegion(const std::vector<const CFunction*>& members);
}
