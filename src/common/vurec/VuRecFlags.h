#pragma once
// VuRec flag liveness across blocks (docs/VU_RECOMPILER.md, "observable exactness").
#include <cstdint>
#include <vector>

class CMIPS;

namespace VuRec
{
	//A part of micro memory an answer depends on, and its contents then (hash)
	struct CODE_RANGE
	{
		uint32_t begin = 0, end = 0; //bytes [begin, end)
		uint64_t hash = 0;
	};

	//Whether the MAC flags a VU block leaves can be read by any instruction after it: following
	//the micro code from the block's end (both ways at conditional branches), a path is safe when
	//a new MAC result lands (4 pairs after its instruction) before any reader (FMEQ/FMAND/FMOR,
	//FSEQ/FSAND/FSOR: the status's Z and S come from the MAC flags). JR/JALR, an E bit (the
	//program's end: the state stays for the next one) or a long path: may be read.
	//ranges: the micro code the answer depends on
	bool MacFlagsReadAfter(CMIPS& vu, uint32_t blockEnd, std::vector<CODE_RANGE>& ranges);
	//The same from code at an address: MAC results a program has not read yet when it goes there
	//can be seen by that code
	bool MacFlagsReadFrom(CMIPS& vu, uint32_t address, std::vector<CODE_RANGE>& ranges);

	//Any status reader (FSEQ/FSAND/FSOR) in micro memory: the sticky flags can be seen
	bool AnyStatusReader(CMIPS& vu, uint32_t memorySize);

	//The ranges still hold what they held (64-bit FNV-1a of the words)
	bool RangesUnchanged(CMIPS& vu, const std::vector<CODE_RANGE>& ranges);
	uint64_t HashRange(CMIPS& vu, uint32_t begin, uint32_t end);
}
