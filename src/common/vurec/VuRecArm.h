#pragma once
// VuRec AArch32/NEON back end (docs/VU_RECOMPILER.md).
#include <cstdint>
#include <string>
#include <vector>
#include "VuRecIr.h"

namespace VuRec
{
	//VU memory pointer kept in r10 in functions that use it 4 times or more (vurec_pin; host VUREC_PIN=0 off)
	extern bool g_pinPointer;
	//Full registers: the value with the farthest next use per use goes to memory (vurec_spill_next; host VUREC_SPILL_NEXT=0 off; off: the interval that ends last)
	extern bool g_spillNextUse;
	//Phis and their arguments given the same register where possible (vurec_phi_hints; host VUREC_PHI_HINTS=0 off)
	extern bool g_phiHints;

	//A pointer in the code (EeRec's persistent cache stores code relocated against the executable)
	struct ARM_RELOC
	{
		enum KIND : uint8_t
		{
			MOVW_MOVT, //a movw/movt pair loading 'target'
			THUNK,     //a code word holding the JIT's chained thunk of 'target'
		};
		uint32_t offset = 0;
		KIND kind = MOVW_MOVT;
		uintptr_t target = 0;
	};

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
		int32_t linkSlots[2] = {-1, -1};         //JIT chain: byte offset of each link slot's word (-1: none)
		uint32_t linkSlotDefaults[2] = {};       //their unlinked values (the chained thunks)
		std::vector<ARM_RELOC> relocs;           //every pointer in the code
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
	//EeRec: code for the EE JIT's chained frame (Play's AArch32 conventions: r11 the context, r9 the cycle
	//quota, r10 the fast RAM base, d12-d15 its clamp masks). It starts with the JIT's prolog (entered
	//from C++), then the link entry (info->chainEntry) linked blocks jump to; continuing exits (EXITDYN)
	//jump to the chained thunk of their target (the indirect dispatch), returns leave through the
	//chained epilog. No callee-saved registers are saved past the prolog: the chain's frame holds them
	struct ARM_OPTIONS
	{
		bool jitChain = false;
		//Exits to these (Play's NextBlockTrampoline, BranchBlockTrampoline) become link slots: a jump
		//through a code word holding the target's chained thunk (info->linkSlots), patched when linked
		uintptr_t linkTargets[2] = {};
		//With them: the nPC each slot leaves to (0: any); other continuing exits go to this target's
		//chained thunk instead (the indirect dispatch: right for any nPC). 0: the exit's own target
		uint32_t linkPcs[2] = {};
		uintptr_t dispatch = 0;
		//Exits to 'dispatch' look the next block up in the context's indirect table themselves (the
		//thunk's lookup, inline: each exit's jump predicted on its own; a constant nPC's entry found at
		//compile time), the thunk only when it misses. dispatchMask: the executor's address mask
		bool inlineDispatch = false;
		//The cycle quota kept in r9 (the JIT's pinned register) instead of the context: its loads and stores
		//are moves, the exception poison sets r9's top bits, returns store it; r9 not allocated
		bool quotaInR9 = false;
		uint32_t dispatchMask = 0;
	};
	bool CompileArm(const CFunction&, std::vector<uint8_t>& code, std::string& error, ARM_INFO* info = nullptr,
	                const uint32_t* chainTable = nullptr, const ARM_OPTIONS* options = nullptr);
}
