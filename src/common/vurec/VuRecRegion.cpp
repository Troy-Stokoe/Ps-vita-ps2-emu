// VuRec regions (docs/VU_RECOMPILER.md).
//
// A VU program's hot loop usually spans a few blocks (SH2: a 40-pair body and a 3-pair tail
// branching back). Run block by block, each boundary stores the whole VU state, loads it again,
// re-checks the FMAC pipeline and scans the flag rings. Stitched into one function, the
// optimizer sees across: fields become SSA values (phis around the loop), the pipeline state
// is known from the previous iteration, stores happen at the exits only.
#include "VuRecRegion.h"
#include <algorithm>
#include <cstddef>
#include "MIPS.h"

using namespace VuRec;

namespace
{
	//Constants an I32 value can be: a constant, a select of them
	bool Constants(const CFunction& f, ValueId v, std::vector<uint32_t>& out, int depth = 0)
	{
		const auto& i = f.insts[v];
		if((i.op == Op::Const) && (i.type == Type::I32))
		{
			out.push_back(i.cst[0]);
			return true;
		}
		if((i.op == Op::Select) && (depth < 4)) return Constants(f, i.b, out, depth + 1) && Constants(f, i.c, out, depth + 1);
		return false;
	}
}

std::vector<uint32_t> VuRec::StaticSuccessors(const CFunction& f, bool& complete, uint32_t pcMask)
{
	complete = true;
	std::vector<uint32_t> result;
	constexpr uint32_t nPC = offsetof(MIPSSTATE, nPC);
	for(const auto& block : f.blocks)
	{
		if(block.insts.empty() || (f.insts[block.insts.back()].op != Op::ExitDyn)) continue;
		//The last nPC store in the exit's block
		ValueId stored = 0;
		for(ValueId id : block.insts)
		{
			const auto& i = f.insts[id];
			if((i.op == Op::StoreField) && (i.offset == nPC) && (i.type == Type::I32)) stored = i.a;
		}
		std::vector<uint32_t> targets;
		if(!stored || !Constants(f, stored, targets))
		{
			complete = false;
			continue;
		}
		for(uint32_t t : targets)
			if(std::find(result.begin(), result.end(), t & pcMask) == result.end()) result.push_back(t & pcMask);
	}
	return result;
}

CFunction VuRec::StitchRegion(const std::vector<const CFunction*>& members, uint32_t pcMask, const std::vector<uint32_t>* dynamicTargets)
{
	CFunction r;
	std::vector<ValueId> valueBase;
	std::vector<uint32_t> blockBase;
	for(const auto* m : members)
	{
		valueBase.push_back(static_cast<ValueId>(r.insts.size() - 1));
		blockBase.push_back(static_cast<uint32_t>(r.blocks.size()));
		ValueId vb = valueBase.back();
		uint32_t bb = blockBase.back();
		auto map = [&](ValueId v) { return v ? v + vb : 0; };
		for(size_t n = 1; n < m->insts.size(); n++)
		{
			CInst i = m->insts[n];
			i.a = map(i.a);
			i.b = map(i.b);
			i.c = map(i.c);
			for(auto& arg : i.args) arg = map(arg);
			for(auto& p : i.phiPreds) p += bb;
			if((i.op == Op::Jmp) || (i.op == Op::CondJmp))
			{
				i.target += bb;
				i.next += bb;
			}
			r.insts.push_back(i);
		}
		for(const auto& block : m->blocks)
		{
			CBlock copy;
			for(ValueId id : block.insts) copy.insts.push_back(map(id));
			r.blocks.push_back(copy);
		}
	}
	r.begin = members[0]->begin;
	r.end = members[0]->end;
	//Continuing exits: on to a member when nPC is its start
	constexpr uint32_t nPC = offsetof(MIPSSTATE, nPC);
	size_t originalBlocks = r.blocks.size();
	for(size_t b = 0; b < originalBlocks; b++)
	{
		if(r.blocks[b].insts.empty()) continue;
		ValueId exitId = r.blocks[b].insts.back();
		if(r.insts[exitId].op != Op::ExitDyn) continue;
		//The members it can go on to
		ValueId stored = 0;
		for(ValueId id : r.blocks[b].insts)
		{
			const auto& i = r.insts[id];
			if((i.op == Op::StoreField) && (i.offset == nPC) && (i.type == Type::I32)) stored = i.a;
		}
		std::vector<uint32_t> known;
		bool isKnown = stored && Constants(r, stored, known);
		std::vector<size_t> candidates;
		for(size_t t = 0; t < members.size(); t++)
		{
			uint32_t start = members[t]->begin & pcMask;
			auto has = [&](const std::vector<uint32_t>& list) {
				for(uint32_t v : list)
					if((v & pcMask) == start) return true;
				return false;
			};
			if(isKnown ? has(known) : (!dynamicTargets || has(*dynamicTargets))) candidates.push_back(t);
		}
		//(the first member of a start only: later ones cannot be reached)
		for(size_t n = 0; n < candidates.size(); n++)
			for(size_t m = n + 1; m < candidates.size();)
				if((members[candidates[m]]->begin & pcMask) == (members[candidates[n]]->begin & pcMask))
					candidates.erase(candidates.begin() + m);
				else
					m++;
		CInst load;
		load.op = Op::LoadField;
		load.type = Type::I32;
		load.offset = nPC;
		ValueId pc = r.Add(load);
		CInst mask;
		mask.op = Op::Const;
		mask.type = Type::I32;
		mask.cst[0] = pcMask;
		ValueId maskId = r.Add(mask);
		CInst masked;
		masked.op = Op::And;
		masked.type = Type::I32;
		masked.a = pc;
		masked.b = maskId;
		ValueId address = r.Add(masked);
		r.blocks[b].insts.pop_back();
		r.blocks[b].insts.push_back(pc);
		r.blocks[b].insts.push_back(maskId);
		r.blocks[b].insts.push_back(address);
		uint32_t current = static_cast<uint32_t>(b);
		for(size_t t : candidates)
		{
			CInst start;
			start.op = Op::Const;
			start.type = Type::I32;
			start.cst[0] = members[t]->begin & pcMask;
			ValueId startId = r.Add(start);
			uint32_t next = static_cast<uint32_t>(r.blocks.size());
			r.blocks.emplace_back();
			CInst jump;
			jump.op = Op::CondJmp;
			jump.cond = Cond::EQ;
			jump.a = address;
			jump.b = startId;
			jump.target = blockBase[t];
			jump.next = next;
			ValueId jumpId = r.Add(jump);
			r.blocks[current].insts.push_back(startId);
			r.blocks[current].insts.push_back(jumpId);
			current = next;
		}
		r.blocks[current].insts.push_back(exitId); //none of them: leave as before
	}
	return r;
}
