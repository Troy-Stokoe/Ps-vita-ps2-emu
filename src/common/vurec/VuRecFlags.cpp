// VuRec flag liveness across blocks (docs/VU_RECOMPILER.md).
#include "VuRecFlags.h"
#include "MIPS.h"
#include "MemoryMap.h"
#include <cstring>
#include "ee/MA_VU.h"
#include "ee/VUShared.h"

using namespace VuRec;

namespace
{
	constexpr uint32_t MICRO_MASK = 0x3FFF;
	constexpr int LATENCY_PAIRS = 4; //VUShared::LATENCY_MAC: a result is visible 4 pairs later (or more with stalls)
	constexpr int MAX_PAIRS = 96;    //per path
	constexpr int MAX_DEPTH = 6;     //branches followed

	uint32_t LowerOp(uint32_t lower)
	{
		return (lower >> 25) & 0x7F;
	}

	bool ReadsMac(uint32_t lower)
	{
		switch(LowerOp(lower))
		{
		case 0x18: //FMEQ
		case 0x1A: //FMAND
		case 0x1B: //FMOR
		case 0x14: //FSEQ
		case 0x16: //FSAND
		case 0x17: //FSOR
			return true;
		default:
			return false;
		}
	}

	struct SCAN
	{
		CMIPS& vu;
		std::vector<CODE_RANGE>& ranges;
		int pairs = 0;

		void Note(uint32_t address)
		{
			//Ranges grow by whole pairs; consecutive ones merge
			uint32_t a = address & MICRO_MASK;
			if(!ranges.empty() && (ranges.back().end == a))
			{
				ranges.back().end = a + 8;
				return;
			}
			ranges.push_back({a, a + 8, 0});
		}

		//true: a reader may see the flags on this path. countdown: pairs left before the
		//newer result lands (-1: none written yet)
		bool Path(uint32_t address, int countdown, int depth)
		{
			if(depth > MAX_DEPTH) return true;
			auto arch = static_cast<CMA_VU*>(vu.m_pArch);
			while(true)
			{
				if(++pairs > MAX_PAIRS) return true;
				address &= MICRO_MASK;
				Note(address);
				uint32_t lower = vu.m_pMemoryMap->GetInstruction(address);
				uint32_t upper = vu.m_pMemoryMap->GetInstruction(address + 4);
				bool loi = (upper & 0x80000000) != 0;
				bool ebit = (upper & 0x40000000) != 0;
				if(!loi && ReadsMac(lower) && (countdown != 0)) return true;
				if(countdown > 0) countdown--;
				if(countdown == 0) return false; //the newer result is what any later reader sees
				auto upperOps = arch->GetAffectedOperands(&vu, address + 4, upper);
				if(upperOps.writeMACflags && (countdown < 0)) countdown = LATENCY_PAIRS;
				if(ebit) return true; //the program ends after the next pair: the state stays
				if(!loi)
				{
					auto branch = arch->IsInstructionBranch(&vu, address, lower);
					if(branch != MIPS_BRANCH_NONE)
					{
						uint32_t op = LowerOp(lower);
						if((op == 0x24) || (op == 0x25)) return true; //JR/JALR: anywhere
						uint32_t target = arch->GetInstructionEffectiveAddress(&vu, address, lower);
						//The delay slot first
						uint32_t slot = (address + 8) & MICRO_MASK;
						if(++pairs > MAX_PAIRS) return true;
						Note(slot);
						uint32_t slotLower = vu.m_pMemoryMap->GetInstruction(slot);
						uint32_t slotUpper = vu.m_pMemoryMap->GetInstruction(slot + 4);
						if(!(slotUpper & 0x80000000) && ReadsMac(slotLower) && (countdown != 0)) return true;
						if(countdown > 0) countdown--;
						if(countdown == 0) return false;
						if(arch->GetAffectedOperands(&vu, slot + 4, slotUpper).writeMACflags && (countdown < 0)) countdown = LATENCY_PAIRS;
						if(slotUpper & 0x40000000) return true;
						if(target == MIPS_INVALID_PC) return true;
						bool conditional = (op >= 0x28) && (op <= 0x2F);
						if(Path(target, countdown, depth + 1)) return true;
						if(!conditional) return false;
						address = slot + 8; //not taken
						continue;
					}
				}
				address += 8;
			}
		}
	};
}

uint64_t VuRec::HashRange(CMIPS& vu, uint32_t begin, uint32_t end)
{
	//A word at a time (FNV-1a over words): programs check their code ranges at every start after
	//code changes, and Silent Hill 2 changes code all the time; a byte at a time through
	//GetInstruction cost up to 0.8 ms a start on the Vita for a 16 KB range
	uint64_t h = 1469598103934665603ULL;
	const auto* map = vu.m_pMemoryMap->GetInstructionMap(0);
	if(map && (map->nType == CMemoryMap::MEMORYMAP_TYPE_MEMORY) && (map->nStart == 0) && (map->nEnd >= MICRO_MASK))
	{
		const auto* code = static_cast<const uint8*>(map->pPointer);
		for(uint32_t a = begin; a < end; a += 4)
		{
			uint32_t w;
			std::memcpy(&w, code + (a & MICRO_MASK & ~3U), 4);
			h = (h ^ w) * 1099511628211ULL;
		}
		return h;
	}
	for(uint32_t a = begin; a < end; a += 4)
		h = (h ^ vu.m_pMemoryMap->GetInstruction(a & MICRO_MASK)) * 1099511628211ULL;
	return h;
}

bool VuRec::RangesUnchanged(CMIPS& vu, const std::vector<CODE_RANGE>& ranges)
{
	for(const auto& r : ranges)
		if(HashRange(vu, r.begin, r.end) != r.hash) return false;
	return true;
}

bool VuRec::MacFlagsReadAfter(CMIPS& vu, uint32_t blockEnd, std::vector<CODE_RANGE>& ranges)
{
	//The block's last pair's upper word is blockEnd: what follows depends on how it ends
	auto arch = static_cast<CMA_VU*>(vu.m_pArch);
	uint32_t lastPair = (blockEnd - 4) & MICRO_MASK;
	uint32_t previousPair = (blockEnd - 0xC) & MICRO_MASK;
	SCAN scan{vu, ranges};
	scan.Note(previousPair);
	scan.Note(lastPair);
	bool result = true;
	uint32_t lastUpper = vu.m_pMemoryMap->GetInstruction(lastPair + 4);
	uint32_t previousUpper = vu.m_pMemoryMap->GetInstruction(previousPair + 4);
	uint32_t previousLower = vu.m_pMemoryMap->GetInstruction(previousPair);
	if((lastUpper | previousUpper) & 0x40000000)
		result = true; //E bit: the program ends here
	else if(!(previousUpper & 0x80000000) && (arch->IsInstructionBranch(&vu, previousPair, previousLower) != MIPS_BRANCH_NONE))
	{
		uint32_t op = LowerOp(previousLower);
		uint32_t target = arch->GetInstructionEffectiveAddress(&vu, previousPair, previousLower);
		if((op == 0x24) || (op == 0x25) || (target == MIPS_INVALID_PC))
			result = true;
		else
		{
			bool conditional = (op >= 0x28) && (op <= 0x2F);
			result = scan.Path(target, -1, 0) || (conditional && scan.Path(blockEnd + 4, -1, 0));
		}
	}
	else
		result = scan.Path(blockEnd + 4, -1, 0);
	for(auto& r : ranges) r.hash = HashRange(vu, r.begin, r.end);
	return result;
}

bool VuRec::AnyStatusReader(CMIPS& vu, uint32_t memorySize)
{
	//(straight from micro memory when it is plain memory: this runs after every code change)
	const auto* map = vu.m_pMemoryMap->GetInstructionMap(0);
	if(map && (map->nType == CMemoryMap::MEMORYMAP_TYPE_MEMORY) && (map->nStart == 0) && (map->nEnd >= memorySize - 1))
	{
		const auto* code = static_cast<const uint8*>(map->pPointer);
		for(uint32_t a = 0; a < memorySize; a += 8)
		{
			uint32_t pair[2];
			std::memcpy(pair, code + a, 8);
			if(pair[1] & 0x80000000) continue;
			uint32_t op = LowerOp(pair[0]);
			if((op == 0x14) || (op == 0x16) || (op == 0x17)) return true;
		}
		return false;
	}
	for(uint32_t a = 0; a < memorySize; a += 8)
	{
		uint32_t upper = vu.m_pMemoryMap->GetInstruction(a + 4);
		if(upper & 0x80000000) continue; //LOI: the lower word is a value
		uint32_t op = LowerOp(vu.m_pMemoryMap->GetInstruction(a));
		if((op == 0x14) || (op == 0x16) || (op == 0x17)) return true;
	}
	return false;
}

bool VuRec::MacFlagsReadFrom(CMIPS& vu, uint32_t address, std::vector<CODE_RANGE>& ranges)
{
	std::vector<CODE_RANGE> own;
	SCAN scan{vu, own};
	bool result = scan.Path(address, -1, 0);
	for(auto& r : own)
	{
		r.hash = HashRange(vu, r.begin, r.end);
		ranges.push_back(r);
	}
	return result;
}
