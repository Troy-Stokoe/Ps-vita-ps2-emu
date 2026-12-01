#pragma once
#include <string>
#include "VuRecIr.h"

class CVuBasicBlock;
class CMipsJitter;

namespace VuRec
{
	//The block's code as Play's VU front end makes it (CVuBasicBlock::CaptureIr, with the AArch32
	//code generator's capabilities: the Vita's semantics), converted into VuRec IR. False (and an
	//error) for anything not converted yet: the block stays with the existing JIT.
	bool CaptureBlock(CVuBasicBlock&, CFunction&, std::string& error);
	//The statements a capture-only jitter kept (any front end: VU, EE), converted
	bool ConvertCaptured(CMipsJitter&, uint32_t begin, uint32_t end, CFunction&, std::string& error);
}
