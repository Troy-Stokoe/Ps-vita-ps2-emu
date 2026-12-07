#pragma once
// VuRec regions: several VU blocks compiled as one function (docs/VU_RECOMPILER.md).
#include <cstdint>
#include <vector>
#include "VuRecIr.h"

namespace VuRec
{
	//Where an optimized block can continue: the nPC its continuing exits (EXITDYN) store, when
	//that is a constant or a select of constants. complete: every exit was understood
	//pcMask: VU micro memory addresses (0x3FFF) or EE ones (EeRec: 0xFFFFFFFF)
	std::vector<uint32_t> StaticSuccessors(const CFunction& optimized, bool& complete, uint32_t pcMask = 0x3FFF);

	//One function running the members' captured code (members[0] first): an exit that
	//continues (EXITDYN) to a member's start goes on there, else it leaves as before. An exit
	//whose nPC is known (a constant or a select of them) is compared with those members only;
	//one not known with the members starting at dynamicTargets (all members: null)
	CFunction StitchRegion(const std::vector<const CFunction*>& members, uint32_t pcMask = 0x3FFF,
	                       const std::vector<uint32_t>* dynamicTargets = nullptr);
}
