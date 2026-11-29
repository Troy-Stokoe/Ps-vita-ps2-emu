#pragma once
// VuRec AArch32/NEON back end (docs/VU_RECOMPILER.md).
#include <cstdint>
#include <string>
#include <vector>
#include "VuRecIr.h"

namespace VuRec
{
	struct ARM_INFO
	{
		uint32_t gprSpilled = 0; //values kept on the stack
		uint32_t qSpilled = 0;
		uint32_t frameBytes = 0;
		uint32_t instructions = 0; //ARM instructions emitted (literal pool excluded)
		uint32_t prologue = 0;     //of which the prologue
		std::vector<uint32_t> blockInstructions; //per IR block (its exit's epilogue included)
		std::vector<uint16_t> valueInstructions; //per IR instruction (value id)
	};

	//Code for 'void code(CMIPS* context)' (AAPCS) doing what the function does. The floating
	//point operations are the instructions Play's AArch32 JIT uses for them (same results,
	//FTZ included); the rest is exact integer code. false (and why) when the function has
	//something not handled: the block then stays with the existing JIT.
	bool CompileArm(const CFunction&, std::vector<uint8_t>& code, std::string& error, ARM_INFO* info = nullptr);
}
