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
		uint32_t rematerialized = 0; //spilled values loaded again from their field instead
		uint32_t frameBytes = 0;
		uint32_t instructions = 0; //ARM instructions emitted (literal pool excluded)
		uint32_t prologue = 0;     //of which the prologue
		std::vector<uint32_t> blockInstructions; //per IR block (its exit's epilogue included)
		std::vector<uint16_t> valueInstructions; //per IR instruction (value id)
		uint32_t chainEntry = 0;                 //chained: byte offset of the entry other blocks jump to
	};

	//Chaining (like Play's linked blocks): a block leaving through an exit that continues
	//(EXITDYN: quota left, no exception, nPC set) jumps straight to the next block's code when
	//the table has it: table[(nPC >> 3) & (CHAIN_SLOTS - 1)] = that code's chain entry, 0 if none.
	//Chained functions share one frame (CHAIN_FRAME bytes), made by the first one.
	constexpr uint32_t CHAIN_SLOTS = 2048; //VU1 micro memory: 16 KB of 8-byte pairs
	constexpr uint32_t CHAIN_FRAME = 4096;

	//Code for 'int code(CMIPS* context)' (AAPCS) doing what the function does; it returns 1, or 0
	//when it bailed out before changing anything (Op::Bail: the caller runs the block another
	//way; in a chain, a later block bailing returns 1 with nPC at that block). The floating
	//point operations are the instructions Play's AArch32 JIT uses for them (same results,
	//FTZ included); the rest is exact integer code. false (and why) when the function has
	//something not handled: the block then stays with the existing JIT.
	//chainTable: the chaining table (nullptr: no chaining)
	bool CompileArm(const CFunction&, std::vector<uint8_t>& code, std::string& error, ARM_INFO* info = nullptr,
	                const uint32_t* chainTable = nullptr);
}
