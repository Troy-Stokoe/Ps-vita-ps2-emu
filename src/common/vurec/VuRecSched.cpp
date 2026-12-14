// VuRec instruction scheduling for the Cortex-A9 (docs/VU_RECOMPILER.md).
//
// The A9's NEON unit issues in order: an operation waiting for a result (a float multiply's
// takes about 5 cycles) holds everything behind it. Play's VU front end emits each VU
// instruction's chain in program order (clamp, multiply, add, blend, flags), so the code mostly
// waits. Within each block, a list scheduler picks among the instructions whose inputs are done
// the one that can start first (then the longest path to the block's end), in a simple model of
// the A9: one NEON issue slot (Q float operations 2 cycles), one core slot, NEON to core results
// late. Every dependency is kept: SSA values, memory (context byte ranges, VU memory in order),
// calls as barriers, the terminator last.
#include "VuRecSched.h"
#include "VuRecVerify.h"
#include <algorithm>
#include <cstddef>
#include <vector>
#include "MIPS.h"

using namespace VuRec;

namespace
{
	enum class Unit : uint8_t
	{
		None, //no code (constants, references made where used)
		Core,
		Neon,
	};

	struct COST
	{
		Unit unit;
		uint8_t issue;
		uint8_t latency;
	};

	COST CostOf(const CInst& i)
	{
		bool vector = i.type == Type::V128;
		switch(i.op)
		{
		case Op::Nop:
		case Op::FieldRef:
		case Op::CtxRef:
			return {Unit::None, 0, 0};
		case Op::Const:
			return vector ? COST{Unit::Neon, 1, 2} : COST{Unit::None, 0, 0};
		case Op::LoadField:
		case Op::LoadRef:
			return vector ? COST{Unit::Neon, 2, 4} : COST{Unit::Core, 1, 3};
		case Op::LoadPtrField:
			return {Unit::Core, 1, 3};
		case Op::LoadRefMasked:
			return {Unit::Neon, 3, 5};
		case Op::StoreField:
		case Op::StoreRef:
			return vector ? COST{Unit::Neon, 2, 1} : COST{Unit::Core, 1, 1};
		case Op::StoreRefMasked:
			return {Unit::Neon, 4, 1};
		case Op::Cmp:
		case Op::Select:
			return {Unit::Core, 2, 2};
		case Op::Add:
		case Op::Sub:
		case Op::And:
		case Op::Or:
		case Op::Xor:
		case Op::Not:
		case Op::Shl:
		case Op::Srl:
		case Op::Sra:
		case Op::AddRef:
			return {Unit::Core, 1, 1};
		case Op::MdAddS:
		case Op::MdSubS:
		case Op::MdMulS:
		case Op::MdMinS:
		case Op::MdMaxS:
		case Op::MdToInt32TruncS:
		case Op::MdToSingleI32:
			return {Unit::Neon, 2, 5};
		case Op::MdDivS:
			return {Unit::Neon, 40, 44};
		case Op::MdClampS:
			return {Unit::Neon, 2, 4};
		case Op::MdAbsS:
		case Op::MdNegS:
			return {Unit::Neon, 2, 3};
		case Op::MdAccumSz:
			return {Unit::Neon, 4, 6};
		case Op::MdMakeSz:
		case Op::MdMakeSzAcc:
		case Op::MdMakeClip:
		case Op::MdMakeSzSplit:
			return {Unit::Neon, 10, 22}; //packed in NEON, then moved to a core register
		case Op::MdExtract:
			return {Unit::Neon, 1, 16};
		case Op::MdExpandW:
		case Op::MdInsert:
			return {Unit::Neon, 1, 4};
		case Op::MdExpandLane:
			return {Unit::Neon, 1, 2};
		case Op::FpDiv:
		case Op::FpSqrt:
		case Op::FpRsqrt:
		case Op::FpRcp:
			return {Unit::Neon, 16, 24};
		case Op::FpAdd:
		case Op::FpSub:
		case Op::FpMul:
		case Op::FpAbs:
		case Op::FpNeg:
		case Op::FpMin:
		case Op::FpMax:
		case Op::FpCmp:
		case Op::FpClampS:
		case Op::FpToInt32Trunc:
		case Op::FpFromInt32:
			return {Unit::Neon, 4, 12};
		case Op::Call:
			return {Unit::Core, 30, 30};
		case Op::GuestLoad:
			return vector ? COST{Unit::Neon, 6, 6} : COST{Unit::Core, 4, 5};
		case Op::GuestStore:
			return {Unit::Core, 4, 1};
		default:
			return vector ? COST{Unit::Neon, 1, 3} : COST{Unit::Core, 1, 1}; //NEON integer and the rest
		}
	}

	//What an instruction does to memory
	struct MEMORY
	{
		enum Kind : uint8_t
		{
			None,
			Context,    //bytes [lo, hi) of the context
			ContextAny, //somewhere in the context
			VuMemory,   //through a pointer loaded from the context (never the context)
			Barrier,    //a call: anything
		} kind = None;
		bool write = false;
		uint32_t lo = 0, hi = 0;
	};

	bool IsRingIndexField(uint32_t offset)
	{
		return (offset == offsetof(MIPSSTATE, pipeMac.index)) || (offset == offsetof(MIPSSTATE, pipeSticky.index)) ||
		       (offset == offsetof(MIPSSTATE, pipeClip.index));
	}

	bool MaxValue(const CFunction& f, ValueId id, uint32_t& max, int depth = 0)
	{
		const auto& i = f.insts[id];
		if((i.op == Op::Const) && (i.type == Type::I32))
		{
			max = i.cst[0];
			return true;
		}
		if(depth > 8) return false;
		if(i.op == Op::And)
		{
			uint32_t ma = 0, mb = 0;
			bool ka = MaxValue(f, i.a, ma, depth + 1), kb = MaxValue(f, i.b, mb, depth + 1);
			if(!ka && !kb) return false;
			max = (ka && kb) ? std::min(ma, mb) : (ka ? ma : mb);
			return true;
		}
		if((i.op == Op::LoadField) && (i.type == Type::I32) && IsRingIndexField(i.offset))
		{
			max = FLAG_PIPELINE_SLOTS - 1;
			return true;
		}
		return false;
	}

	bool PointsToVuMemory(const CFunction& f, ValueId ref)
	{
		const auto& i = f.insts[ref];
		if(i.op == Op::LoadPtrField) return true;
		if(i.op == Op::AddRef) return PointsToVuMemory(f, i.a);
		return false;
	}

	MEMORY MemoryOf(const CFunction& f, const CInst& i)
	{
		MEMORY m;
		uint32_t size = (i.type == Type::V128) ? 16 : 4;
		switch(i.op)
		{
		case Op::LoadField:
		case Op::StoreField:
			m.kind = MEMORY::Context;
			m.write = i.op == Op::StoreField;
			m.lo = i.offset;
			m.hi = i.offset + size;
			return m;
		case Op::LoadPtrField:
			m.kind = MEMORY::Context;
			m.lo = i.offset;
			m.hi = i.offset + sizeof(void*);
			return m;
		case Op::LoadRef:
		case Op::StoreRef:
		case Op::LoadRefMasked:
		case Op::StoreRefMasked:
		{
			m.write = (i.op == Op::StoreRef) || (i.op == Op::StoreRefMasked);
			const auto& base = f.insts[i.a];
			if(base.op == Op::FieldRef)
			{
				uint32_t scale = ((i.op == Op::LoadRef) || (i.op == Op::StoreRef)) ? i.scale : 1;
				uint32_t maxIndex = 0;
				if(i.b && (!MaxValue(f, i.b, maxIndex) || (maxIndex > 0x10000)))
				{
					m.kind = MEMORY::ContextAny;
					return m;
				}
				m.kind = MEMORY::Context;
				m.lo = base.offset;
				m.hi = base.offset + maxIndex * scale + size;
				return m;
			}
			m.kind = PointsToVuMemory(f, i.a) ? MEMORY::VuMemory : MEMORY::Barrier;
			return m;
		}
		case Op::Call:
		case Op::GuestLoad:
		case Op::GuestStore:
			//Guest memory: kept in order with every other memory operation (EeRec, for now)
			m.kind = MEMORY::Barrier;
			m.write = true;
			return m;
		default:
			return m;
		}
	}

	bool Conflict(const MEMORY& a, const MEMORY& b)
	{
		if((a.kind == MEMORY::None) || (b.kind == MEMORY::None)) return false;
		if(!a.write && !b.write) return false;
		if((a.kind == MEMORY::Barrier) || (b.kind == MEMORY::Barrier)) return true;
		bool aContext = (a.kind == MEMORY::Context) || (a.kind == MEMORY::ContextAny);
		bool bContext = (b.kind == MEMORY::Context) || (b.kind == MEMORY::ContextAny);
		if(aContext != bContext) return false; //the context and VU memory never overlap
		if(!aContext) return true;            //VU memory: in order
		if((a.kind == MEMORY::ContextAny) || (b.kind == MEMORY::ContextAny)) return true;
		return (a.lo < b.hi) && (b.lo < a.hi);
	}

	struct NODE
	{
		ValueId id;
		COST cost;
		MEMORY memory;
		std::vector<uint32_t> succs;
		std::vector<std::pair<uint32_t, uint32_t>> preds; //(node, latency)
		uint32_t unscheduledPreds = 0;
		uint32_t height = 0;
		int64_t finish = 0;
		bool vectorDef = false;
		bool scalarDef = false; //a core register value (not a constant or a context address: those are made where used)
		bool scheduled = false;
	};

	//Cycles of an order in the model (both units in order, results after their latency)
	uint64_t Simulate(const std::vector<NODE>& nodes, const std::vector<uint32_t>& order)
	{
		std::vector<int64_t> finish(nodes.size(), 0);
		int64_t unitFree[3] = {0, 0, 0};
		int64_t end = 0;
		for(uint32_t n : order)
		{
			const auto& node = nodes[n];
			int64_t start = 0;
			for(const auto& [p, latency] : node.preds) start = std::max(start, finish[p] - static_cast<int64_t>(nodes[p].cost.latency) + latency);
			auto unit = static_cast<int>(node.cost.unit);
			if(node.cost.unit != Unit::None)
			{
				start = std::max(start, unitFree[unit]);
				unitFree[unit] = start + node.cost.issue;
			}
			finish[n] = start + node.cost.latency;
			end = std::max(end, finish[n]);
		}
		return static_cast<uint64_t>(end);
	}

	//usedOutside: values used in another block than theirs (or by a phi); nodeOf: all -1, given back so
	void ScheduleBlock(CFunction& f, CBlock& block, SCHED_STATS& stats, uint32_t maxLive, const std::vector<uint8_t>& usedOutside,
	                   std::vector<int32_t>& nodeOf)
	{
		if(block.insts.size() < 3) return;
		//The terminator stays last
		ValueId terminator = block.insts.back();
		size_t count = block.insts.size() - 1;
		std::vector<NODE> nodes(count);
		struct RESET
		{
			std::vector<int32_t>& nodeOf;
			const CBlock& block;
			~RESET()
			{
				for(ValueId id : block.insts) nodeOf[id] = -1;
			}
		} reset{nodeOf, block};
		for(size_t n = 0; n < count; n++)
		{
			auto& node = nodes[n];
			node.id = block.insts[n];
			const auto& i = f.insts[node.id];
			node.cost = CostOf(i);
			node.memory = MemoryOf(f, i);
			node.vectorDef = (i.type == Type::V128) && (i.op != Op::StoreField) && (i.op != Op::StoreRef) && (i.op != Op::StoreRefMasked);
			node.scalarDef = ((i.type == Type::I32) || (i.type == Type::Ref)) && (i.op != Op::StoreField) && (i.op != Op::StoreRef) && (i.op != Op::StoreRefMasked) &&
			                 (i.op != Op::Const) && (i.op != Op::FieldRef) && (i.op != Op::CtxRef) && (i.op != Op::Nop);
			nodeOf[node.id] = static_cast<int32_t>(n);
		}
		auto addEdge = [&](uint32_t from, uint32_t to, uint32_t latency) {
			for(auto& [p, l] : nodes[to].preds)
			{
				if(p == from)
				{
					l = std::max(l, latency);
					return;
				}
			}
			nodes[to].preds.push_back({from, latency});
			nodes[from].succs.push_back(to);
		};
		std::vector<uint32_t> memoryNodes;
		for(size_t n = 0; n < count; n++)
		{
			const auto& i = f.insts[nodes[n].id];
			auto operand = [&](ValueId v) {
				if(!v) return;
				int32_t p = nodeOf[v];
				if(p >= 0) addEdge(static_cast<uint32_t>(p), static_cast<uint32_t>(n), nodes[p].cost.latency);
			};
			operand(i.a);
			operand(i.b);
			operand(i.c);
			for(ValueId arg : i.args) operand(arg);
			if(nodes[n].memory.kind != MEMORY::None)
			{
				for(uint32_t m : memoryNodes)
				{
					if(Conflict(nodes[m].memory, nodes[n].memory))
					{
						//A load after a store waits for it; a store after a load or a store only follows
						bool raw = nodes[m].memory.write && !nodes[n].memory.write;
						addEdge(m, static_cast<uint32_t>(n), raw ? 2 : 1);
					}
				}
				memoryNodes.push_back(static_cast<uint32_t>(n));
			}
		}
		//The terminator's operands are used at the end: no node depends on it here
		//Heights: the longest latency path to the block's end
		for(size_t n = count; n-- > 0;)
		{
			uint32_t h = nodes[n].cost.latency;
			for(uint32_t s : nodes[n].succs)
			{
				uint32_t edge = 0;
				for(const auto& [p, l] : nodes[s].preds)
					if(p == n) edge = l;
				h = std::max(h, edge + nodes[s].height);
			}
			nodes[n].height = h;
		}
		//Remaining uses of each vector value (for the register pressure guard)
		std::vector<uint32_t> usesLeft(count, 0);
		for(size_t n = 0; n < count; n++)
			for(const auto& [p, l] : nodes[n].preds)
				if((nodes[p].vectorDef || nodes[p].scalarDef) && (f.insts[nodes[n].id].op != Op::Nop)) usesLeft[p]++;
		//Uses outside the block (and by the terminator) keep a value alive to the end
		std::vector<uint8_t> usedLater(count, 0);
		{
			const auto& t = f.insts[terminator];
			for(ValueId v : {t.a, t.b, t.c})
				if(v && (nodeOf[v] >= 0)) usedLater[nodeOf[v]] = 1;
			for(size_t n = 0; n < count; n++)
				if(usedOutside[nodes[n].id]) usedLater[n] = 1;
		}

		std::vector<uint32_t> original(count);
		for(size_t n = 0; n < count; n++)
		{
			original[n] = static_cast<uint32_t>(n);
			nodes[n].unscheduledPreds = static_cast<uint32_t>(nodes[n].preds.size());
		}
		std::vector<uint32_t> ready;
		for(size_t n = 0; n < count; n++)
			if(!nodes[n].unscheduledPreds) ready.push_back(static_cast<uint32_t>(n));
		std::vector<uint32_t> order;
		order.reserve(count);
		int64_t unitFree[3] = {0, 0, 0};
		int32_t liveVectors = 0;
		int32_t liveScalars = 0;
		while(!ready.empty())
		{
			//Start time of each ready node; the earliest (then the highest, then the first) wins.
			//Over the pressure limit, nodes adding a live vector go last
			int best = -1;
			int64_t bestStart = 0;
			bool bestAdds = false;
			for(size_t r = 0; r < ready.size(); r++)
			{
				const auto& node = nodes[ready[r]];
				int64_t start = 0;
				for(const auto& [p, latency] : node.preds) start = std::max(start, nodes[p].finish - static_cast<int64_t>(nodes[p].cost.latency) + latency);
				if(node.cost.unit != Unit::None) start = std::max(start, unitFree[static_cast<int>(node.cost.unit)]);
				int delta = node.vectorDef ? 1 : 0;
				for(const auto& [p, l] : node.preds)
					if(nodes[p].vectorDef && (usesLeft[p] == 1) && !usedLater[p]) delta--;
				int scalarDelta = node.scalarDef ? 1 : 0;
				for(const auto& [p, l] : node.preds)
					if(nodes[p].scalarDef && (usesLeft[p] == 1) && !usedLater[p]) scalarDelta--;
				bool adds = ((liveVectors >= static_cast<int32_t>(maxLive)) && (delta > 0)) ||
				            (g_scheduleMaxLiveScalars && (liveScalars >= static_cast<int32_t>(g_scheduleMaxLiveScalars)) && (scalarDelta > 0));
				bool better = false;
				if(best < 0) better = true;
				else if(adds != bestAdds) better = !adds;
				else if(start != bestStart) better = start < bestStart;
				else if(node.height != nodes[ready[best]].height) better = node.height > nodes[ready[best]].height;
				else better = ready[r] < ready[best];
				if(better)
				{
					best = static_cast<int>(r);
					bestStart = start;
					bestAdds = adds;
				}
			}
			uint32_t n = ready[best];
			ready.erase(ready.begin() + best);
			auto& node = nodes[n];
			if(node.cost.unit != Unit::None) unitFree[static_cast<int>(node.cost.unit)] = bestStart + node.cost.issue;
			node.finish = bestStart + node.cost.latency;
			node.scheduled = true;
			order.push_back(n);
			if(node.vectorDef) liveVectors++;
			if(node.scalarDef) liveScalars++;
			for(const auto& [p, l] : node.preds)
			{
				if(usesLeft[p] && (--usesLeft[p] == 0) && !usedLater[p])
				{
					if(nodes[p].vectorDef) liveVectors--;
					if(nodes[p].scalarDef) liveScalars--;
				}
			}
			for(uint32_t s : node.succs)
				if(--nodes[s].unscheduledPreds == 0) ready.push_back(s);
		}
		if(order.size() != count) return; //a cycle: cannot happen; keep the old order

		uint64_t before = Simulate(nodes, original), after = Simulate(nodes, order);
		stats.blocks++;
		if(after >= before)
		{
			stats.cyclesBefore += before;
			stats.cyclesAfter += before;
			return;
		}
		stats.cyclesBefore += before;
		stats.cyclesAfter += after;
		for(size_t n = 0; n < count; n++)
		{
			if(order[n] != n) stats.moved++;
			block.insts[n] = nodes[order[n]].id;
		}
		block.insts[count] = terminator;
	}
}

void VuRec::Schedule(CFunction& f, SCHED_STATS& stats, uint32_t maxLiveVectors)
{
	//Values used outside their block (once for the function: per block it was quadratic in big ones)
	std::vector<uint32_t> defBlock(f.insts.size(), ~0U);
	for(uint32_t b = 0; b < f.blocks.size(); b++)
		for(ValueId id : f.blocks[b].insts) defBlock[id] = b;
	std::vector<uint8_t> usedOutside(f.insts.size(), 0);
	for(uint32_t b = 0; b < f.blocks.size(); b++)
		for(ValueId id : f.blocks[b].insts)
		{
			const auto& i = f.insts[id];
			auto use = [&](ValueId v) {
				if(v && ((i.op == Op::Phi) || (defBlock[v] != b))) usedOutside[v] = 1;
			};
			use(i.a);
			use(i.b);
			use(i.c);
			for(ValueId v : i.args) use(v);
		}
	std::vector<int32_t> nodeOf(f.insts.size(), -1);
	for(auto& block : f.blocks)
	{
		//Phis stay first: the rest is scheduled
		size_t phis = 0;
		while((phis < block.insts.size()) && (f.insts[block.insts[phis]].op == Op::Phi)) phis++;
		if(!phis)
		{
			ScheduleBlock(f, block, stats, maxLiveVectors, usedOutside, nodeOf);
			continue;
		}
		CBlock rest;
		rest.insts.assign(block.insts.begin() + phis, block.insts.end());
		ScheduleBlock(f, rest, stats, maxLiveVectors, usedOutside, nodeOf);
		block.insts.resize(phis);
		block.insts.insert(block.insts.end(), rest.insts.begin(), rest.insts.end());
	}
}
