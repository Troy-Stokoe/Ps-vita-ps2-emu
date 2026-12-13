// VuRec program mode (docs/VU_AOT_PLAN.md).
//
// When a VU1 program starts, every block reachable from its entry (Play's partition: to a branch
// and its delay slot, or an E bit and the pair after it) is captured and the blocks are stitched
// into one function (VuRecRegion): continuing exits go straight on to the next member, fields
// are SSA values across the whole program and stored at its end. Programs whose successors are
// not all known (JR/JALR), or that have D/T bits, stay with the JIT.
//
// Each block keeps VuRec's block contract (the JIT's state at every block boundary), so a
// program that stops early (cycle quota) leaves the JIT's state and the JIT goes on from nPC.
#include "VuRecProgram.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <tuple>
#include <cinttypes>
#include <set>
#include <memory>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <pthread.h>
#include <sstream>
#include <unordered_map>
#include <vector>
#include "MIPS.h"
#include "MipsExecutor.h"
#include "MemoryFunction.h"
#include "MemoryUtils.h"
#include "ee/Vpu.h"
#include "ee/VUShared.h"
#include "ee/VuBasicBlock.h"
#include "VuRecCapture.h"
#include "VuRecInterp.h"
#include "VuRecOpt.h"
#include "VuRecArm.h"
#include "VuRecSched.h"
#include "VuRecRegion.h"
#include "VuRecFlags.h"
#include "VuRecVerify.h"
#include "JitCache.h"

using namespace VuRec;

VuRec::PROGRAM_MODE VuRec::g_programMode = VuRec::PROGRAM_MODE::OFF;
#if defined(__arm__) && !defined(__aarch64__)
bool VuRec::g_programArm = true;
#else
bool VuRec::g_programArm = false;
#endif
bool VuRec::g_programStickyDead = true;
bool VuRec::g_programPromote = false;
uint32_t VuRec::g_programPromoteI32 = 6;
uint32_t VuRec::g_programPromoteV128 = 6;
bool VuRec::g_programNoQuota = true;
bool VuRec::g_programKnownMasks = true;
bool VuRec::g_programMacSink = true;
bool VuRec::g_programFlagScan = false;
bool VuRec::g_programSinkJumps = false;
bool VuRec::g_programBackground = false;
uint32_t VuRec::g_programRebuilds = ~0U;
std::function<void()> VuRec::g_programWorkerStart;
std::function<std::string()> VuRec::g_programProgressExtra;
std::string VuRec::g_programReport;

namespace
{
	constexpr size_t MAX_MEMBERS = 512;
	constexpr int32_t PROGRAM_QUOTA = 0x40000000;

	struct MEMBER
	{
		uint32_t begin = 0, end = 0; //VU addresses (end: the last pair's upper word)
		uint32_t pairs = 0;
		uint32_t firstBlock = 0; //its entry block in the stitched function
		CFunction raw;
	};

	struct PROGRAM
	{
		uint32_t entry = 0;
		bool ok = false;
		std::string reason; //why not (ok false)
		uint32_t generation = 0;
		std::vector<CODE_RANGE> ranges; //the micro code it was made from
		std::vector<MEMBER> members;
		bool stickySkipped = false;
		uint32_t dynamicExits = 0; //members leaving through JR/JALR
		std::map<uint64_t, uint64_t> stopPcs; //(nPC << 8 | exception) where runs stopped early
		std::vector<uint32_t> roots; //members' starts besides the entry: JR targets runs stopped at
		bool rebuild = false;        //a root learnt: made again at the next start
		uint32_t rebuilds = 0;       //made again for learnt roots this boot (g_programRebuilds)
		std::unordered_map<ValueId, std::string> storeReasons; //PC: why each field store is kept (StoreReasons)
		bool storeReasonsDone = false;
		std::vector<uint32_t> blockMember; //debugging: the member (its address) of each stitched block, ~0: dispatch
		std::vector<uint32_t> memberEntry;  //debugging: each block that is a member's first
		CFunction ir;
		size_t irInstructions = 0;
		std::vector<uint8_t> arm;
		ARM_INFO armInfo;
		bool armOk = false;
		std::string armError;
		std::unique_ptr<CMemoryFunction> code;
		uint64_t runs = 0, ended = 0, stopped = 0, bailed = 0;
		uint64_t pairsRun = 0, armDynamic = 0; //PC: VU pairs and ARM instructions the runs would have run
		uint64_t mismatches = 0;
		double compileMs = 0;
		//Made by the worker (background): merged into g_state when installed
		double phaseMs[5] = {};
		OPT_STATS optStats;
		SCHED_STATS schedStats;
		bool finished = false; //stitched, optimized, ARM made (or failed there)
		uint64_t cacheHash = 0; //persistent cache: the code at the entry when the build began (VU thread)
		int cacheResult = 0;    //what the worker did with it: 1 stored, 2 a pointer it cannot relocate
	};

	struct STATE
	{
		std::unordered_map<uint32_t, std::unique_ptr<PROGRAM>> programs;
		std::map<std::string, uint64_t> refusedRuns; //by reason, runs of programs not made
		uint64_t runs = 0, ended = 0, stopped = 0, bailed = 0, refused = 0, compiles = 0, recompiles = 0, relearns = 0, memberHits = 0, memberMisses = 0;
		uint64_t pendingRuns = 0, discarded = 0; //background: starts while the program was being made; made for code since changed
		uint64_t verified = 0, mismatches = 0, jitNotEnded = 0;
		uint64_t cacheHits = 0, cacheStored = 0, cacheUncacheable = 0, cacheStale = 0; //persistent cache
		uint64_t pairsRun = 0, armDynamic = 0;
		double compileMs = 0;
		std::map<std::string, uint64_t> storeWhy; //PC: ARM instructions of field stores, by what keeps them (and by field)
		std::map<std::string, uint64_t> fieldDynamic; //PC: ARM instructions of field loads and stores, by field
		std::map<std::string, uint64_t> opDynamic; //PC: ARM instructions run, by IR op (block exits: "exit+dispatch")
		uint64_t spills = 0;
		double phaseMs[5] = {}; //members (capture, successors), stitch, optimize, schedule, ARM
		bool statusReaderUnknown = true;
		uint32_t statusGeneration = ~0U;
		bool statusReaderPresent = true;
		std::string log; //first mismatches (verify)
		int logged = 0;
		OPT_STATS optStats;
		SCHED_STATS schedStats;
	};
	STATE g_state;

	bool HasDtBits(CMIPS& context, uint32_t begin, uint32_t end)
	{
		for(uint32_t address = begin; address <= end; address += 8)
		{
			uint32_t upper = context.m_pMemoryMap->GetInstruction(address + 4);
			if(upper & (VUShared::VU_UPPEROP_BIT_D | VUShared::VU_UPPEROP_BIT_T)) return true;
		}
		return false;
	}

	bool StatusReaderPresent(CMIPS& context)
	{
		uint32_t generation = context.m_executor->m_codeGeneration;
		if(g_state.statusGeneration != generation)
		{
			g_state.statusReaderPresent = AnyStatusReader(context, 0x4000);
			g_state.statusGeneration = generation;
		}
		return g_state.statusReaderPresent;
	}

	//VU1's port calls (XGKICK: MemoryUtils_SetWordProxy to VU_ADDR_XGKICK; XTOP/XITOP: reads of
	//VU_ADDR_TOP/ITOP) reach the VPU and VIF only: they neither read nor write the VU's state fields
	bool ContextFreeCall(const CFunction& f, const CInst& call)
	{
		uint64_t target = static_cast<uint64_t>(call.cst[0]) | (static_cast<uint64_t>(call.cst[1]) << 32);
		auto constantArg = [&](size_t n, uint32_t& value) {
			if(n >= call.args.size()) return false;
			const auto& a = f.insts[call.args[n]];
			if((a.op != Op::Const) || (a.type != Type::I32)) return false;
			value = a.cst[0];
			return true;
		};
		uint32_t port = 0;
		if(target == reinterpret_cast<uintptr_t>(&MemoryUtils_SetWordProxy))
			return (call.args.size() == 3) && constantArg(2, port) && (port == CVpu::VU_ADDR_XGKICK);
		if(target == reinterpret_cast<uintptr_t>(&MemoryUtils_GetWordProxy))
			return (call.args.size() == 2) && constantArg(1, port) && ((port == CVpu::VU_ADDR_TOP) || (port == CVpu::VU_ADDR_ITOP));
		return false;
	}

	//MAC results a member leaves for the code after it (VuBasicBlock's flag hints keep a block's
	//last ones queued when MacFlagsReadAfter finds a reader on some way on): the queue stores
	//(pipeMac's rings and index) after which nothing in the member reads pipeMac move, with the
	//work only they use, to the exits whose next code may read them (MacFlagsReadFrom; returns,
	//unknown JR targets: may). An exit where a newer result lands first does none of that work.
	//Members with a loop, or stores not on every way to an exit after them: left as they are.
	//ranges: the micro code the answers depend on. Stores moved (0: none)
	std::atomic<uint64_t> g_macSinkStores{0}, g_macSinkDeadExits{0}, g_macSinkLiveExits{0};

	size_t SinkTailMacWork(CMIPS& context, CFunction& f, const std::map<uint32_t, std::vector<std::pair<uint32_t, size_t>>>& exitTargets,
	                       const std::vector<uint32_t>& unknownExits, std::vector<CODE_RANGE>& ranges)
	{
		const uint32_t lo = offsetof(MIPSSTATE, pipeMac), hi = lo + sizeof(MIPSSTATE::pipeMac);
		const size_t nb = f.blocks.size();
		auto successors = [&](uint32_t b) {
			std::vector<uint32_t> s;
			const auto& t = f.insts[f.blocks[b].insts.back()];
			if(t.op == Op::Jmp) s.push_back(t.target);
			else if(t.op == Op::CondJmp)
			{
				s.push_back(t.target);
				s.push_back(t.next);
			}
			return s;
		};
		//Order (reverse post order from the entry); a loop: none
		std::vector<uint32_t> order;
		{
			std::vector<uint8_t> color(nb, 0);
			std::vector<std::pair<uint32_t, size_t>> stack = {{0, 0}};
			color[0] = 1;
			while(!stack.empty())
			{
				auto& [b, n] = stack.back();
				auto s = successors(b);
				if(n < s.size())
				{
					uint32_t next = s[n++];
					if(color[next] == 1) return 0;
					if(color[next] == 0)
					{
						color[next] = 1;
						stack.push_back({next, 0});
					}
					continue;
				}
				color[b] = 2;
				order.push_back(b);
				stack.pop_back();
			}
			std::reverse(order.begin(), order.end());
		}
		std::vector<size_t> rank(nb, SIZE_MAX);
		for(size_t n = 0; n < order.size(); n++) rank[order[n]] = n;
		//What each instruction does to pipeMac
		enum KIND : uint8_t { NONE, READ, STORE, BARRIER };
		auto refBase = [&](ValueId v) -> int { //0: not the context, 1: pipeMac, 2: another field, 3: the context somewhere
			const auto& d = f.insts[v];
			if(d.op == Op::FieldRef) return ((d.offset >= lo) && (d.offset < hi)) ? 1 : 2;
			if((d.op == Op::LoadPtrField) || (d.op == Op::Const)) return 0;
			return 3;
		};
		auto kindOf = [&](const CInst& i) {
			auto overlaps = [&](uint32_t size) { return (i.offset < hi) && (lo < i.offset + size); };
			uint32_t size = (i.type == Type::V128) ? 16 : 4;
			switch(i.op)
			{
			case Op::LoadField:
				return overlaps(size) ? READ : NONE;
			case Op::StoreField:
				if(!overlaps(size)) return NONE;
				return ((i.offset >= lo) && (i.offset + size <= hi)) ? STORE : BARRIER;
			case Op::LoadRef:
			case Op::LoadRefMasked:
			{
				int base = refBase(i.a);
				return (base == 1) ? READ : (base == 3) ? BARRIER : NONE;
			}
			case Op::StoreRef:
			case Op::StoreRefMasked:
			{
				int base = refBase(i.a);
				return (base == 1) ? STORE : (base == 3) ? BARRIER : NONE;
			}
			case Op::Call:
				return ContextFreeCall(f, i) ? NONE : BARRIER;
			default:
				return NONE;
			}
		};
		//Reads after each block's start (along any way)
		std::vector<uint8_t> readFrom(nb, 0), storeFrom(nb, 0);
		std::vector<std::vector<KIND>> kinds(nb);
		for(uint32_t b : order)
			for(ValueId id : f.blocks[b].insts) kinds[b].push_back(kindOf(f.insts[id]));
		//Stores to move: no read or barrier after them. Loads of pipeMac (the index) may move too
		//when no store that stays comes after them
		std::vector<uint8_t> isTail(f.insts.size(), 0);
		size_t tails = 0;
		for(auto it = order.rbegin(); it != order.rend(); ++it)
		{
			uint32_t b = *it;
			bool read = false;
			for(uint32_t s : successors(b)) read |= readFrom[s] != 0;
			const auto& insts = f.blocks[b].insts;
			for(size_t n = insts.size(); n-- > 0;)
			{
				KIND k = kinds[b][n];
				if((k == READ) || (k == BARRIER)) read = true;
				else if((k == STORE) && !read)
				{
					isTail[insts[n]] = 1;
					tails++;
				}
			}
			readFrom[b] = read;
		}
		if(!tails) return 0;
		for(auto it = order.rbegin(); it != order.rend(); ++it)
		{
			uint32_t b = *it;
			bool store = false;
			for(uint32_t s : successors(b)) store |= storeFrom[s] != 0;
			const auto& insts = f.blocks[b].insts;
			for(size_t n = insts.size(); n-- > 0;)
				if((kinds[b][n] == STORE) && !isTail[insts[n]]) store = true;
			storeFrom[b] = store;
		}
		//Users of each value
		std::vector<std::vector<ValueId>> users(f.insts.size());
		std::vector<uint32_t> blockOf(f.insts.size(), UINT32_MAX);
		std::vector<uint32_t> position(f.insts.size(), 0);
		for(uint32_t b : order)
			for(size_t n = 0; n < f.blocks[b].insts.size(); n++)
			{
				ValueId id = f.blocks[b].insts[n];
				blockOf[id] = b;
				position[id] = static_cast<uint32_t>(n);
				const auto& i = f.insts[id];
				for(ValueId v : {i.a, i.b, i.c})
					if(v) users[v].push_back(id);
				for(ValueId v : i.args) users[v].push_back(id);
			}
		//The work only the moved stores use: pure values, and pipeMac loads no staying store follows
		auto pure = [&](const CInst& i) {
			switch(i.op)
			{
			case Op::Nop: case Op::Phi: case Op::CtxRef: case Op::LoadField: case Op::StoreField: case Op::LoadPtrField:
			case Op::LoadRef: case Op::LoadRefMasked: case Op::StoreRef: case Op::StoreRefMasked:
			case Op::GuestLoad: case Op::GuestStore: case Op::Call:
			case Op::Jmp: case Op::CondJmp: case Op::ExitDyn: case Op::Return: case Op::Bail:
				return false;
			default:
				return true;
			}
		};
		std::vector<uint8_t> moved(isTail);
		for(auto it = order.rbegin(); it != order.rend(); ++it)
		{
			uint32_t b = *it;
			bool laterStore = false;
			for(uint32_t s : successors(b)) laterStore |= storeFrom[s] != 0;
			const auto& insts = f.blocks[b].insts;
			for(size_t n = insts.size(); n-- > 0;)
			{
				ValueId id = insts[n];
				const auto& i = f.insts[id];
				if((kinds[b][n] == STORE) && !isTail[id]) laterStore = true;
				if(moved[id] || users[id].empty()) continue;
				bool movable = pure(i) || ((kinds[b][n] == READ) && (i.op == Op::LoadField) && !laterStore);
				if(!movable) continue;
				if(std::all_of(users[id].begin(), users[id].end(), [&](ValueId u) { return moved[u] != 0; })) moved[id] = 1;
			}
		}
		//Exits: whether the code after them may read the results
		std::vector<uint32_t> exits;
		std::vector<uint8_t> live(nb, 0);
		size_t dead = 0;
		for(uint32_t b : order)
		{
			const auto& t = f.insts[f.blocks[b].insts.back()];
			if((t.op == Op::Jmp) || (t.op == Op::CondJmp)) continue;
			exits.push_back(b);
			if(t.op == Op::Bail) return 0;
			bool isLive = true;
			if((t.op == Op::ExitDyn) && (std::find(unknownExits.begin(), unknownExits.end(), b) == unknownExits.end()))
			{
				auto found = exitTargets.find(b);
				if((found != exitTargets.end()) && !found->second.empty())
				{
					isLive = false;
					for(const auto& target : found->second) isLive |= MacFlagsReadFrom(context, target.first, ranges);
				}
			}
			live[b] = isLive;
			if(!isLive) dead++;
		}
		if(!dead) return 0;
		//Each moved instruction: on every way to each exit it reaches (its block dominates it)
		std::vector<std::vector<uint8_t>> reach(nb);
		for(auto it = order.rbegin(); it != order.rend(); ++it)
		{
			uint32_t b = *it;
			reach[b].assign(nb, 0);
			reach[b][b] = 1;
			for(uint32_t s : successors(b))
				for(size_t x = 0; x < nb; x++) reach[b][x] |= reach[s][x];
		}
		std::vector<uint8_t> movedIn(nb, 0);
		for(uint32_t b : order)
			for(ValueId id : f.blocks[b].insts) movedIn[b] |= moved[id];
		for(uint32_t b : order)
		{
			if(!movedIn[b]) continue;
			//Reached from the entry without b
			std::vector<uint8_t> around(nb, 0);
			if(b != 0)
			{
				around[0] = 1;
				for(uint32_t x : order)
					if(around[x] && (x != b))
						for(uint32_t s : successors(x))
							if(s != b) around[s] = 1;
			}
			for(uint32_t e : exits)
				if(reach[b][e] && around[e]) return 0;
		}
		//Copies before each live exit's terminator, in order; the originals go
		std::vector<ValueId> list;
		for(uint32_t b : order)
			for(ValueId id : f.blocks[b].insts)
				if(moved[id]) list.push_back(id);
		size_t storesMoved = 0;
		for(ValueId id : list) storesMoved += isTail[id];
		for(uint32_t e : exits)
		{
			if(!live[e]) continue;
			std::map<ValueId, ValueId> remap;
			std::vector<ValueId> copies;
			for(ValueId id : list)
			{
				if(!reach[blockOf[id]][e]) continue;
				CInst copy = f.insts[id];
				for(ValueId* v : {&copy.a, &copy.b, &copy.c})
				{
					auto found = remap.find(*v);
					if(*v && (found != remap.end())) *v = found->second;
				}
				for(auto& v : copy.args)
				{
					auto found = remap.find(v);
					if(found != remap.end()) v = found->second;
				}
				ValueId added = f.Add(copy);
				remap[id] = added;
				copies.push_back(added);
			}
			auto& insts = f.blocks[e].insts;
			insts.insert(insts.end() - 1, copies.begin(), copies.end());
		}
		for(uint32_t b : order)
		{
			if(!movedIn[b]) continue;
			auto& insts = f.blocks[b].insts;
			insts.erase(std::remove_if(insts.begin(), insts.end(), [&](ValueId id) { return (id < moved.size()) && moved[id]; }), insts.end());
		}
		g_macSinkStores += storesMoved;
		g_macSinkDeadExits += dead;
		g_macSinkLiveExits += exits.size() - dead;
		return storesMoved;
	}

	//Fields whose value is known at the function's entry (KNOWN_FIELD: offset, value): a forward
	//data flow over the blocks, evaluating I32 values in order (constants, known loads and simple
	//arithmetic of them) so a store of a computed value (a return address: VI << 3) is known too.
	//rewrite: known I32 loads become constants. exits: the known fields at the end of each block
	//leaving through an exit (EXITDYN, RETURN), by block
	struct KNOWN_FIELD
	{
		uint32_t offset;
		uint32_t value;
		bool operator==(const KNOWN_FIELD& o) const { return (offset == o.offset) && (value == o.value); }
		bool operator<(const KNOWN_FIELD& o) const { return (offset != o.offset) ? (offset < o.offset) : (value < o.value); }
	};
	using KNOWN_SET = std::vector<KNOWN_FIELD>; //sorted by offset

	std::atomic<uint64_t> g_knownBranchesFolded{0}; //(branches PropagateKnownFields made jumps, in all)
	std::atomic<uint64_t> g_knownStoresRemoved{0}; //(stores of what a field held, removed)

	bool CompareConst(Cond cond, uint32_t a, uint32_t b)
	{
		switch(cond)
		{
		case Cond::EQ: return a == b;
		case Cond::NE: return a != b;
		case Cond::BL: return a < b;
		case Cond::BE: return a <= b;
		case Cond::AB: return a > b;
		case Cond::AE: return a >= b;
		case Cond::LT: return static_cast<int32_t>(a) < static_cast<int32_t>(b);
		case Cond::LE: return static_cast<int32_t>(a) <= static_cast<int32_t>(b);
		case Cond::GT: return static_cast<int32_t>(a) > static_cast<int32_t>(b);
		case Cond::GE: return static_cast<int32_t>(a) >= static_cast<int32_t>(b);
		default: return false;
		}
	}

	void PropagateKnownFields(CFunction& f, const KNOWN_SET& entryFields, const std::vector<uint32_t>& tracked, bool rewrite = true,
	                          std::map<uint32_t, KNOWN_SET>* exits = nullptr, bool useSets = false)
	{
		//Each tracked field: a set of at most MAX_VALUES constants it can be (one: known), or anything.
		//A load of a field compared (==, !=) with a constant narrows the field on each way of the branch
		constexpr size_t MAX_VALUES = 4;
		//useSets: values (not only fields) as sets of constants, of at most MAX_SET; a branch whose
		//answer is the same for all of them becomes a jump
		constexpr size_t MAX_SET = 8;
		size_t n = tracked.size();
		struct KNOWN
		{
			bool reached = false;
			std::vector<uint8_t> known;
			std::vector<std::vector<uint32_t>> sets;
		};
		auto slotOf = [&](uint32_t offset) -> int {
			for(size_t s = 0; s < n; s++)
				if(tracked[s] == offset) return static_cast<int>(s);
			return -1;
		};
		std::vector<KNOWN> in(f.blocks.size());
		for(auto& k : in)
		{
			k.known.assign(n, 0);
			k.sets.assign(n, {});
		}
		in[0].reached = true;
		for(const auto& field : entryFields)
		{
			int s = slotOf(field.offset);
			if(s < 0) continue;
			in[0].known[s] = 1;
			in[0].sets[s] = {field.value};
		}
		auto merge = [&](uint32_t target, const KNOWN& state) {
			auto& t = in[target];
			if(!t.reached)
			{
				t = state;
				t.reached = true;
				return true;
			}
			bool changed = false;
			for(size_t s = 0; s < n; s++)
			{
				if(!t.known[s]) continue;
				if(!state.known[s])
				{
					t.known[s] = 0;
					t.sets[s].clear();
					changed = true;
					continue;
				}
				for(uint32_t v : state.sets[s])
					if(std::find(t.sets[s].begin(), t.sets[s].end(), v) == t.sets[s].end())
					{
						t.sets[s].push_back(v);
						changed = true;
					}
				std::sort(t.sets[s].begin(), t.sets[s].end());
				if(t.sets[s].size() > MAX_VALUES)
				{
					t.known[s] = 0;
					t.sets[s].clear();
				}
			}
			return changed;
		};
		struct WALK
		{
			KNOWN out;
			//the branch at the end: a field's load compared with a constant
			int slot = -1;
			uint32_t constant = 0;
			bool equalTaken = false; //the taken way is "equal"
			//the branch's answer, the same for every value its operands can be (-1: either way)
			int decided = -1;
		};
		auto walk = [&](uint32_t b, bool doRewrite) {
			WALK w;
			KNOWN& state = w.out;
			state = in[b];
			std::vector<uint32_t> stamp(n, 0); //changes of each field in this block
			std::unordered_map<ValueId, uint32_t> values; //I32 values known in this block, so far
			std::unordered_map<ValueId, std::vector<uint32_t>> multi; //I32 values that are one of a few constants
			std::unordered_map<ValueId, std::pair<int, uint32_t>> loaded; //value: (field, its stamp then)
			auto setUnknown = [&](size_t s) {
				state.known[s] = 0;
				state.sets[s].clear();
				stamp[s]++;
			};
			auto forget = [&](uint32_t lo, uint64_t hi) {
				for(size_t s = 0; s < n; s++)
					if((tracked[s] < hi) && (lo < tracked[s] + 4)) setUnknown(s);
			};
			auto eval = [&](ValueId v, uint32_t& out) {
				if(!v) return false;
				const auto& d = f.insts[v];
				if((d.op == Op::Const) && (d.type == Type::I32))
				{
					out = d.cst[0];
					return true;
				}
				auto found = values.find(v);
				if(found == values.end()) return false;
				out = found->second;
				return true;
			};
			//the constants a value can be (one: known)
			auto evalSet = [&](ValueId v, std::vector<uint32_t>& out) {
				uint32_t one = 0;
				if(eval(v, one))
				{
					out = {one};
					return true;
				}
				auto found = multi.find(v);
				if(found == multi.end()) return false;
				out = found->second;
				return true;
			};
			auto calc = [](const CInst& i, uint32_t a, uint32_t c) -> uint32_t {
				switch(i.op)
				{
				case Op::Add: return a + c;
				case Op::Sub: return a - c;
				case Op::And: return a & c;
				case Op::Or: return a | c;
				case Op::Xor: return a ^ c;
				case Op::Shl: return a << (c & 31);
				case Op::Srl: return a >> (c & 31);
				case Op::Sra: return static_cast<uint32_t>(static_cast<int32_t>(a) >> (c & 31));
				default: return CompareConst(i.cond, a, c) ? 1 : 0;
				}
			};
			//A value known from the sets of its operands: a constant (it can no longer be folded otherwise)
			auto known = [&](ValueId id, std::vector<uint32_t>& set) {
				std::sort(set.begin(), set.end());
				set.erase(std::unique(set.begin(), set.end()), set.end());
				if(set.size() > MAX_SET) return;
				if(set.size() > 1)
				{
					multi[id] = set;
					return;
				}
				values[id] = set[0];
				if(!doRewrite) return;
				CInst constant;
				constant.op = Op::Const;
				constant.type = Type::I32;
				constant.cst[0] = set[0];
				f.insts[id] = constant;
			};
			//An upper bound of an index (a constant or a few, an 'and' with a constant, a flag ring's index)
			auto maxOf = [&](ValueId v, uint32_t& max) {
				std::vector<uint32_t> set;
				if(evalSet(v, set))
				{
					max = *std::max_element(set.begin(), set.end());
					return true;
				}
				const auto& d = f.insts[v];
				uint32_t c = 0;
				if((d.op == Op::And) && (d.type == Type::I32) && (eval(d.a, c) || eval(d.b, c)))
				{
					max = c;
					return true;
				}
				if((d.op == Op::LoadField) && (d.type == Type::I32) &&
				   ((d.offset == offsetof(MIPSSTATE, pipeMac.index)) || (d.offset == offsetof(MIPSSTATE, pipeSticky.index)) ||
				    (d.offset == offsetof(MIPSSTATE, pipeClip.index))))
				{
					max = FLAG_PIPELINE_SLOTS - 1; //(every writer stores (index + 1) & 7)
					return true;
				}
				return false;
			};
			//the field a value is a fresh load of (-1: none)
			auto fieldOf = [&](ValueId v) {
				auto found = loaded.find(v);
				if((found == loaded.end()) || (stamp[found->second.first] != found->second.second)) return -1;
				return found->second.first;
			};
			for(ValueId id : f.blocks[b].insts)
			{
				auto& i = f.insts[id];
				uint32_t a = 0, c = 0, d = 0;
				switch(i.op)
				{
				case Op::LoadField:
					if(i.type == Type::I32)
					{
						int s = slotOf(i.offset);
						if(s < 0) break;
						loaded[id] = {s, stamp[s]};
						if(state.known[s] && (state.sets[s].size() == 1))
						{
							uint32_t v = state.sets[s][0];
							values[id] = v;
							if(doRewrite)
							{
								i = CInst();
								i.op = Op::Const;
								i.type = Type::I32;
								i.cst[0] = v;
							}
						}
						else if(useSets && state.known[s])
							multi[id] = state.sets[s];
					}
					break;
				case Op::Add: case Op::Sub: case Op::And: case Op::Or: case Op::Xor: case Op::Shl: case Op::Srl: case Op::Sra: case Op::Cmp:
					if((i.type == Type::I32) && eval(i.a, a) && eval(i.b, c))
					{
						uint32_t r = 0;
						switch(i.op)
						{
						case Op::Add: r = a + c; break;
						case Op::Sub: r = a - c; break;
						case Op::And: r = a & c; break;
						case Op::Or: r = a | c; break;
						case Op::Xor: r = a ^ c; break;
						case Op::Shl: r = a << (c & 31); break;
						case Op::Srl: r = a >> (c & 31); break;
						case Op::Sra: r = static_cast<uint32_t>(static_cast<int32_t>(a) >> (c & 31)); break;
						default: r = CompareConst(i.cond, a, c) ? 1 : 0; break;
						}
						values[id] = r;
					}
					else if((i.type == Type::I32) && useSets)
					{
						std::vector<uint32_t> sa, sc, r;
						if(!evalSet(i.a, sa) || !evalSet(i.b, sc) || (sa.size() * sc.size() > 16)) break;
						for(uint32_t x : sa)
							for(uint32_t y : sc) r.push_back(calc(i, x, y));
						known(id, r);
					}
					break;
				case Op::Select:
					if((i.type == Type::I32) && eval(i.a, a))
					{
						if(eval(a ? i.b : i.c, d)) values[id] = d;
					}
					else if((i.type == Type::I32) && eval(i.b, c) && eval(i.c, d) && (c == d))
						values[id] = c;
					else if((i.type == Type::I32) && useSets)
					{
						//(a condition that is one of a few values: the ways it can take)
						std::vector<uint32_t> sa, sb, sc, r;
						if(!evalSet(i.a, sa)) break;
						bool any = false, none = false;
						for(uint32_t x : sa) (x ? any : none) = true;
						if((any && !evalSet(i.b, sb)) || (none && !evalSet(i.c, sc))) break;
						r = sb;
						r.insert(r.end(), sc.begin(), sc.end());
						known(id, r);
					}
					break;
				case Op::StoreField:
				{
					//A store of what the field already holds (every lane it covers tracked, known, equal): none
					bool redundant = false;
					if(useSets && doRewrite)
					{
						const auto& value = f.insts[i.a];
						uint32_t lanes = (i.type == Type::V128) ? 4 : 1, v = 0;
						redundant = (i.type == Type::V128) ? ((value.op == Op::Const) && (value.type == Type::V128)) : eval(i.a, v);
						for(uint32_t l = 0; redundant && (l < lanes); l++)
						{
							int t = slotOf(i.offset + l * 4);
							uint32_t want = (i.type == Type::V128) ? value.cst[l] : v;
							redundant = (t >= 0) && state.known[t] && (state.sets[t].size() == 1) && (state.sets[t][0] == want);
						}
					}
					if(redundant)
					{
						f.insts[id].op = Op::Nop;
						g_knownStoresRemoved++;
						break;
					}
					int s = (i.type == Type::I32) ? slotOf(i.offset) : -1;
					if(s >= 0)
					{
						uint32_t v = 0;
						int from = fieldOf(i.a);
						std::vector<uint32_t> set;
						if(eval(i.a, v))
						{
							state.known[s] = 1;
							state.sets[s] = {v};
						}
						else if(useSets && evalSet(i.a, set))
						{
							state.known[s] = 1;
							state.sets[s] = set;
						}
						else if((from >= 0) && state.known[from])
						{
							//(a copy of another field: its set; nPC = the delayed jump)
							state.known[s] = 1;
							state.sets[s] = state.sets[from];
						}
						else
						{
							state.known[s] = 0;
							state.sets[s].clear();
						}
						stamp[s]++;
					}
					else
					{
						forget(i.offset, static_cast<uint64_t>(i.offset) + ((i.type == Type::V128) ? 16 : 4));
						//A constant vector: each tracked lane it covers
						const auto& value = f.insts[i.a];
						if(useSets && (i.type == Type::V128) && (value.op == Op::Const) && (value.type == Type::V128))
							for(size_t t = 0; t < n; t++)
								if((tracked[t] >= i.offset) && (tracked[t] < i.offset + 16) && !((tracked[t] - i.offset) & 3))
								{
									state.known[t] = 1;
									state.sets[t] = {value.cst[(tracked[t] - i.offset) / 4]};
								}
					}
					break;
				}
				case Op::StoreRef:
				case Op::StoreRefMasked:
				{
					//(through a pointer field: VU memory, not the context)
					const CInst* root = &f.insts[i.a];
					while((root->op == Op::AddRef) && root->a) root = &f.insts[root->a];
					if(root->op == Op::LoadPtrField) break;
					const auto& base = f.insts[i.a];
					uint32_t index = 0;
					uint32_t size = (i.type == Type::V128) ? 16 : 4;
					uint32_t scale = (i.op == Op::StoreRef) ? i.scale : 1;
					uint32_t maxIndex = 0;
					if((base.op == Op::FieldRef) && (!i.b || eval(i.b, index)))
						forget(base.offset + index * scale, static_cast<uint64_t>(base.offset) + index * scale + size);
					else if(useSets && (base.op == Op::FieldRef) && maxOf(i.b, maxIndex))
						forget(base.offset, static_cast<uint64_t>(base.offset) + static_cast<uint64_t>(maxIndex) * scale + size); //(a flag ring: index & 7)
					else if((base.op == Op::FieldRef) && (base.offset == offsetof(MIPSSTATE, nCOP2VI)))
						forget(base.offset, base.offset + sizeof(MIPSSTATE::nCOP2VI)); //(a VI register number)
					else if(base.op == Op::FieldRef)
						forget(base.offset, 0x100000000ULL);
					else
						forget(0, 0x100000000ULL);
					break;
				}
				case Op::Call:
					if(ContextFreeCall(f, i)) break;
					forget(0, 0x100000000ULL);
					break;
				case Op::CondJmp:
					if(useSets)
					{
						std::vector<uint32_t> sa, sb;
						if(evalSet(i.a, sa) && evalSet(i.b, sb))
						{
							bool any = false, none = false;
							for(uint32_t x : sa)
								for(uint32_t y : sb) (CompareConst(i.cond, x, y) ? any : none) = true;
							if(any != none) w.decided = any ? 1 : 0;
						}
					}
					if((i.cond == Cond::EQ) || (i.cond == Cond::NE))
					{
						int s = fieldOf(i.a);
						bool constant = eval(i.b, c);
						if((s < 0) || !constant)
						{
							s = fieldOf(i.b);
							constant = eval(i.a, c);
						}
						if((s >= 0) && constant)
						{
							w.slot = s;
							w.constant = c;
							w.equalTaken = (i.cond == Cond::EQ);
						}
					}
					break;
				default:
					break;
				}
			}
			return w;
		};
		//The state on each way of a block's end (false: the way cannot be taken)
		auto edge = [&](const WALK& w, bool taken, KNOWN& state) {
			state = w.out;
			if((w.decided >= 0) && (taken != (w.decided == 1))) return false;
			if(w.slot < 0) return true;
			auto& set = state.sets[w.slot];
			if(taken == w.equalTaken)
			{
				if(state.known[w.slot] && (std::find(set.begin(), set.end(), w.constant) == set.end())) return false;
				state.known[w.slot] = 1;
				set = {w.constant};
			}
			else if(state.known[w.slot])
			{
				set.erase(std::remove(set.begin(), set.end(), w.constant), set.end());
				if(set.empty()) return false;
			}
			return true;
		};
		for(bool changed = true; changed;)
		{
			changed = false;
			for(uint32_t b = 0; b < f.blocks.size(); b++)
			{
				if(!in[b].reached || f.blocks[b].insts.empty()) continue;
				WALK w = walk(b, false);
				const auto& last = f.insts[f.blocks[b].insts.back()];
				if(last.op == Op::Jmp) changed |= merge(last.target, w.out);
				if(last.op == Op::CondJmp)
				{
					KNOWN state;
					if(edge(w, true, state)) changed |= merge(last.target, state);
					if(edge(w, false, state)) changed |= merge(last.next, state);
				}
			}
		}
		for(uint32_t b = 0; b < f.blocks.size(); b++)
		{
			if(!in[b].reached || f.blocks[b].insts.empty()) continue;
			Op lastOp = f.insts[f.blocks[b].insts.back()].op;
			WALK w = walk(b, rewrite);
			auto& last = f.insts[f.blocks[b].insts.back()];
			if(rewrite && (w.decided >= 0) && (last.op == Op::CondJmp))
			{
				uint32_t to = (w.decided == 1) ? last.target : last.next;
				last = CInst();
				last.op = Op::Jmp;
				last.target = to;
				g_knownBranchesFolded++;
			}
			if(exits && ((lastOp == Op::ExitDyn) || (lastOp == Op::Return)))
			{
				//(the known fields; nPC: each value it can be)
				KNOWN_SET set;
				for(size_t s = 0; s < n; s++)
				{
					if(!w.out.known[s]) continue;
					if(w.out.sets[s].size() == 1)
						set.push_back({tracked[s], w.out.sets[s][0]});
					else if(tracked[s] == offsetof(MIPSSTATE, nPC))
						for(uint32_t v : w.out.sets[s])
							if(v != MIPS_INVALID_PC) set.push_back({tracked[s], v});
				}
				std::sort(set.begin(), set.end());
				(*exits)[b] = std::move(set);
			}
		}
	}
	std::atomic<uint64_t> g_flagScanCompares{0}; //(flag ring time compares FoldFlagScans decided, in all)

	//Flag ring scans across blocks (g_programFlagScan). A flag read checks the 8 slots of a ring
	//(pipeMac/pipeSticky/pipeClip): time[(index + i) & 7] <= pipeTime + relative, newest ready
	//slot wins. The queue work before it is often in another block or member (a loop body that
	//queues, then a reader after it), so the block's own tracking (CheckFlagPipeline) cannot fold
	//it. This pass follows, at every point of the stitched program, each slot's time minus
	//pipeTime as a range, indexed by distance below the ring's index (1: the newest). Values are
	//related to the fields through "tokens": SSA loads of pipeTime or an index, with how far the
	//field has moved since. A compare whose answer is the same for the whole range becomes a
	//constant (the optimizer then folds the selects and drops the loads).
	//Exact while pipeTime stays below 2^31 - 512 in a run: RunProgram checks it is below 2^30 at
	//the entry (BeginProgramContext sets 0) and a run is far shorter than 2^30 pipe cycles, so the
	//signed compares of times are compares of their differences
	void FoldFlagScans(CFunction& f)
	{
		constexpr int RINGS = 3;
		constexpr int64_t LIMIT = 256; //ranges beyond: unbounded (so the fixed point ends)
		constexpr int64_t INF = INT64_MAX / 4;
		constexpr size_t MAX_TOKENS = 16;
		const uint32_t ringBase[RINGS] = {offsetof(MIPSSTATE, pipeMac), offsetof(MIPSSTATE, pipeSticky), offsetof(MIPSSTATE, pipeClip)};
		const uint32_t TIMES = offsetof(FLAG_PIPELINE, pipeTimes), VALUES = offsetof(FLAG_PIPELINE, values);
		const uint32_t PIPE_TIME = offsetof(MIPSSTATE, pipeTime);
		struct RANGE
		{
			int64_t lo = -INF, hi = INF;
			bool operator==(const RANGE& o) const { return (lo == o.lo) && (hi == o.hi); }
		};
		using TOKENS = std::vector<std::pair<ValueId, int32_t>>; //field now = token + delta (index: & 7)
		struct STATE
		{
			bool reached = false;
			TOKENS pt, idx[RINGS];
			RANGE rel[RINGS][FLAG_PIPELINE_SLOTS]; //[d - 1]: time[(index - d) & 7] - pipeTime
		};
		//What a value is, from its instruction alone: pipeTime load + c (1), index load + c (2),
		//(index load + c) & 7 (3)
		struct SYM
		{
			int kind = 0, ring = 0;
			ValueId token = 0;
			int32_t c = 0;
		};
		std::vector<SYM> syms(f.insts.size());
		std::vector<uint8_t> symDone(f.insts.size(), 0);
		auto constOf = [&](ValueId v, uint32_t& out) {
			if(!v || (v >= f.insts.size())) return false;
			const auto& d = f.insts[v];
			if((d.op != Op::Const) || (d.type != Type::I32)) return false;
			out = d.cst[0];
			return true;
		};
		std::function<SYM(ValueId, int)> symOf = [&](ValueId v, int depth) -> SYM {
			if(!v || (v >= syms.size()) || (depth > 16)) return {};
			if(symDone[v]) return syms[v];
			SYM s;
			const auto& d = f.insts[v];
			uint32_t k = 0;
			if(d.type == Type::I32)
			{
				if(d.op == Op::LoadField)
				{
					if(d.offset == PIPE_TIME) s = {1, 0, v, 0};
					for(int r = 0; r < RINGS; r++)
						if(d.offset == ringBase[r]) s = {2, r, v, 0};
				}
				else if((d.op == Op::Add) || (d.op == Op::Sub))
				{
					bool right = constOf(d.b, k);
					if(right || ((d.op == Op::Add) && constOf(d.a, k)))
					{
						SYM o = symOf(right ? d.a : d.b, depth + 1);
						if((o.kind == 1) || (o.kind == 2))
						{
							s = o;
							s.c = static_cast<int32_t>(static_cast<uint32_t>(o.c) + ((d.op == Op::Add) ? k : 0U - k));
						}
					}
				}
				else if(d.op == Op::And)
				{
					bool right = constOf(d.b, k) && (k == FLAG_PIPELINE_SLOTS - 1);
					if(right || (constOf(d.a, k) && (k == FLAG_PIPELINE_SLOTS - 1)))
					{
						SYM o = symOf(right ? d.a : d.b, depth + 1);
						if((o.kind == 2) || (o.kind == 3))
						{
							s = o;
							s.kind = 3;
						}
					}
				}
			}
			syms[v] = s;
			symDone[v] = 1;
			return s;
		};
		auto find = [](const TOKENS& t, ValueId v, int32_t& delta) {
			for(const auto& e : t)
				if(e.first == v)
				{
					delta = e.second;
					return true;
				}
			return false;
		};
		auto addToken = [&](TOKENS& t, ValueId v) {
			t.erase(std::remove_if(t.begin(), t.end(), [&](const auto& e) { return e.first == v; }), t.end());
			if(t.size() >= MAX_TOKENS) t.erase(t.begin());
			t.push_back({v, 0});
		};
		auto widen = [&](RANGE& r) {
			if(r.lo < -LIMIT) r.lo = -INF;
			if(r.hi > LIMIT) r.hi = INF;
		};
		auto shiftRange = [&](RANGE& r, int64_t by) {
			if(r.lo != -INF) r.lo += by;
			if(r.hi != INF) r.hi += by;
			widen(r);
		};
		std::vector<STATE> in(f.blocks.size());
		in[0].reached = true;
		auto merge = [&](uint32_t target, const STATE& s) {
			auto& t = in[target];
			if(!t.reached)
			{
				t = s;
				t.reached = true;
				return true;
			}
			bool changed = false;
			auto keep = [&](TOKENS& mine, const TOKENS& other) {
				size_t before = mine.size();
				mine.erase(std::remove_if(mine.begin(), mine.end(),
				                          [&](const auto& e) {
					                          int32_t delta = 0;
					                          return !find(other, e.first, delta) || (delta != e.second);
				                          }),
				           mine.end());
				changed |= (mine.size() != before);
			};
			keep(t.pt, s.pt);
			for(int r = 0; r < RINGS; r++)
			{
				keep(t.idx[r], s.idx[r]);
				for(uint32_t d = 0; d < FLAG_PIPELINE_SLOTS; d++)
				{
					RANGE old = t.rel[r][d];
					t.rel[r][d].lo = std::min(old.lo, s.rel[r][d].lo);
					t.rel[r][d].hi = std::max(old.hi, s.rel[r][d].hi);
					widen(t.rel[r][d]);
					changed |= !(old == t.rel[r][d]);
				}
			}
			return changed;
		};
		auto walk = [&](uint32_t b, bool rewrite, uint64_t& decided) {
			STATE s = in[b];
			//time loads in this block: the range relative to pipeTime when loaded, the pipeTime moves since
			struct TIME
			{
				RANGE range;
				int64_t shift;
				uint32_t generation;
			};
			std::unordered_map<ValueId, TIME> times;
			int64_t shift = 0;       //how far pipeTime moved in this block, so far
			uint32_t generation = 0; //(a pipeTime store of an unknown value: a new one)
			auto clearPt = [&]() {
				s.pt.clear();
				for(auto& ring : s.rel)
					for(auto& r : ring) r = RANGE();
				generation++;
			};
			auto clearRing = [&](int r) {
				s.idx[r].clear();
				for(auto& x : s.rel[r]) x = RANGE();
			};
			auto clearAll = [&]() {
				clearPt();
				for(int r = 0; r < RINGS; r++) clearRing(r);
			};
			//A value as pipeTime now + rel
			auto ptRel = [&](ValueId v, int64_t& rel) {
				SYM sym = symOf(v, 0);
				int32_t delta = 0;
				if((sym.kind != 1) || !find(s.pt, sym.token, delta)) return false;
				rel = static_cast<int64_t>(sym.c) - delta;
				return true;
			};
			//A value as a slot of ring r: its distance below the index now (1..8)
			auto slotOf = [&](int r, ValueId v, uint32_t& distance) {
				SYM sym = symOf(v, 0);
				int32_t delta = 0;
				if((sym.ring != r) || !((sym.kind == 3) || ((sym.kind == 2) && (sym.c == 0))) || !find(s.idx[r], sym.token, delta)) return false;
				uint32_t j = static_cast<uint32_t>(sym.c - delta) & (FLAG_PIPELINE_SLOTS - 1);
				distance = FLAG_PIPELINE_SLOTS - j;
				return true;
			};
			//A field store not of a known kind over [lo, hi): what it may overwrite is unknown
			auto overwrite = [&](uint64_t lo, uint64_t hi) {
				if((lo < PIPE_TIME + 4) && (PIPE_TIME < hi)) clearPt();
				for(int r = 0; r < RINGS; r++)
				{
					uint64_t index = ringBase[r], ringTimes = ringBase[r] + TIMES;
					if(((lo < index + 4) && (index < hi)) || ((lo < ringTimes + 4 * FLAG_PIPELINE_SLOTS) && (ringTimes < hi))) clearRing(r);
				}
			};
			for(ValueId id : f.blocks[b].insts)
			{
				auto& i = f.insts[id];
				switch(i.op)
				{
				case Op::LoadField:
					if(i.type != Type::I32) break;
					if(i.offset == PIPE_TIME) addToken(s.pt, id);
					for(int r = 0; r < RINGS; r++)
						if(i.offset == ringBase[r]) addToken(s.idx[r], id);
					break;
				case Op::LoadRef:
				{
					if(i.type != Type::I32) break;
					const auto& base = f.insts[i.a];
					uint32_t d = 0;
					if((base.op == Op::FieldRef) && (i.scale == 4))
						for(int r = 0; r < RINGS; r++)
							if((base.offset == ringBase[r] + TIMES) && slotOf(r, i.b, d)) times[id] = {s.rel[r][d - 1], shift, generation};
					break;
				}
				case Op::Cmp:
				{
					if(i.type != Type::I32) break;
					if(!times.count(i.a) && !times.count(i.b)) break; //(not a ring time compare)
					//each operand: a time load or pipeTime + constant, relative to pipeTime now
					auto rangeOf = [&](ValueId v, RANGE& out) {
						auto found = times.find(v);
						if(found != times.end())
						{
							if(found->second.generation != generation) return false;
							out = found->second.range;
							shiftRange(out, found->second.shift - shift);
							return true;
						}
						int64_t rel = 0;
						if(!ptRel(v, rel)) return false;
						out = {rel, rel};
						return true;
					};
					RANGE ra, rb;
					if(!rangeOf(i.a, ra) || !rangeOf(i.b, rb)) break;
					//a - b
					int64_t lo = ((ra.lo == -INF) || (rb.hi == INF)) ? -INF : ra.lo - rb.hi;
					int64_t hi = ((ra.hi == INF) || (rb.lo == -INF)) ? INF : ra.hi - rb.lo;
					int answer = -1;
					auto decide = [&](bool always, bool never) { answer = always ? 1 : (never ? 0 : -1); };
					switch(i.cond)
					{
					case Cond::LE: case Cond::BE: decide(hi <= 0, lo > 0); break;
					case Cond::LT: case Cond::BL: decide(hi < 0, lo >= 0); break;
					case Cond::GE: case Cond::AE: decide(lo >= 0, hi < 0); break;
					case Cond::GT: case Cond::AB: decide(lo > 0, hi <= 0); break;
					case Cond::EQ: decide((lo == 0) && (hi == 0), (hi < 0) || (lo > 0)); break;
					case Cond::NE: decide((hi < 0) || (lo > 0), (lo == 0) && (hi == 0)); break;
					default: break;
					}
					if(answer < 0) break;
					decided++;
					if(rewrite)
					{
						i = CInst();
						i.op = Op::Const;
						i.type = Type::I32;
						i.cst[0] = static_cast<uint32_t>(answer);
					}
					break;
				}
				case Op::StoreField:
				{
					uint32_t size = (i.type == Type::V128) ? 16 : 4;
					if((i.type == Type::I32) && (i.offset == PIPE_TIME))
					{
						int64_t rel = 0;
						if(!ptRel(i.a, rel))
						{
							clearPt();
							break;
						}
						//pipeTime += rel
						for(auto& t : s.pt) t.second = static_cast<int32_t>(t.second + rel);
						for(auto& ring : s.rel)
							for(auto& r : ring) shiftRange(r, -rel);
						shift += rel;
						break;
					}
					int ring = -1;
					for(int r = 0; r < RINGS; r++)
						if((i.type == Type::I32) && (i.offset == ringBase[r])) ring = r;
					if(ring >= 0)
					{
						uint32_t d = 0;
						if(!slotOf(ring, i.a, d))
						{
							clearRing(ring);
							break;
						}
						//index += j (the slot at distance d is the new index)
						uint32_t j = (FLAG_PIPELINE_SLOTS - d) & (FLAG_PIPELINE_SLOTS - 1);
						RANGE old[FLAG_PIPELINE_SLOTS];
						std::copy(std::begin(s.rel[ring]), std::end(s.rel[ring]), old);
						for(uint32_t e = 0; e < FLAG_PIPELINE_SLOTS; e++) s.rel[ring][(e + j) % FLAG_PIPELINE_SLOTS] = old[e];
						for(auto& t : s.idx[ring]) t.second = static_cast<int32_t>((t.second + j) & (FLAG_PIPELINE_SLOTS - 1));
						break;
					}
					overwrite(i.offset, static_cast<uint64_t>(i.offset) + size);
					break;
				}
				case Op::StoreRef:
				case Op::StoreRefMasked:
				{
					const CInst* root = &f.insts[i.a];
					while((root->op == Op::AddRef) && root->a) root = &f.insts[root->a];
					if(root->op == Op::LoadPtrField) break; //(VU memory)
					const auto& base = f.insts[i.a];
					if(base.op != Op::FieldRef)
					{
						clearAll();
						break;
					}
					uint32_t scale = (i.op == Op::StoreRef) ? i.scale : 1;
					uint32_t size = (i.type == Type::V128) ? 16 : 4;
					uint32_t k = 0;
					bool handled = false;
					bool slot = (i.op == Op::StoreRef) && (i.type == Type::I32) && (scale == 4);
					for(int r = 0; r < RINGS; r++)
					{
						uint32_t d = 0;
						if(slot && (base.offset == ringBase[r] + TIMES))
						{
							handled = true;
							if(!slotOf(r, i.b, d))
							{
								clearRing(r);
								break;
							}
							int64_t rel = 0;
							s.rel[r][d - 1] = ptRel(i.c, rel) ? RANGE{rel, rel} : RANGE();
							widen(s.rel[r][d - 1]);
						}
						else if(slot && (base.offset == ringBase[r] + VALUES))
						{
							//(the values are not followed; the index stays within the ring)
							handled = true;
							if(!slotOf(r, i.b, d) && !(constOf(i.b, k) && (k < FLAG_PIPELINE_SLOTS)) && (symOf(i.b, 0).kind != 3)) clearAll();
						}
					}
					if(handled) break;
					k = 0;
					if(!i.b || constOf(i.b, k))
						overwrite(base.offset + static_cast<uint64_t>(k) * scale, base.offset + static_cast<uint64_t>(k) * scale + size);
					else if(base.offset == offsetof(MIPSSTATE, nCOP2VI))
						overwrite(base.offset, base.offset + sizeof(MIPSSTATE::nCOP2VI)); //(a VI register number)
					else
						overwrite(base.offset, 0x100000000ULL);
					break;
				}
				case Op::Call:
					if(!ContextFreeCall(f, i)) clearAll();
					break;
				default:
					break;
				}
			}
			return s;
		};
		std::vector<uint8_t> queued(f.blocks.size(), 0);
		std::vector<uint32_t> work = {0};
		queued[0] = 1;
		uint64_t ignored = 0;
		while(!work.empty())
		{
			uint32_t b = work.back();
			work.pop_back();
			queued[b] = 0;
			if(f.blocks[b].insts.empty()) continue;
			STATE out = walk(b, false, ignored);
			const auto& last = f.insts[f.blocks[b].insts.back()];
			auto push = [&](uint32_t t) {
				if(merge(t, out) && !queued[t])
				{
					queued[t] = 1;
					work.push_back(t);
				}
			};
			if(last.op == Op::Jmp) push(last.target);
			if(last.op == Op::CondJmp)
			{
				push(last.target);
				push(last.next);
			}
		}
		uint64_t decided = 0;
		for(uint32_t b = 0; b < f.blocks.size(); b++)
			if(in[b].reached && !f.blocks[b].insts.empty()) walk(b, true, decided);
		g_flagScanCompares += decided;
	}

	//A member is entered with nPC equal to its start (the program's entry: RunProgram checks; the
	//others: the stitched dispatch compares nPC with it): nPC stored as that constant first, so the
	//blocks' nPC-relative branch targets fold. The delayed jump is none at a member's entry (every
	//continuing exit leaves it so, RunProgram checks it at the program's entry)
	void KnownEntryPc(CFunction& f, uint32_t begin)
	{
		CInst constant;
		constant.op = Op::Const;
		constant.type = Type::I32;
		constant.cst[0] = begin;
		ValueId value = f.Add(constant);
		CInst store;
		store.op = Op::StoreField;
		store.type = Type::I32;
		store.offset = offsetof(MIPSSTATE, nPC);
		store.a = value;
		ValueId stored = f.Add(store);
		auto& entry = f.blocks[0].insts;
		entry.insert(entry.begin(), {value, stored});
		PropagateKnownFields(f, {{offsetof(MIPSSTATE, nDelayedJumpAddr), MIPS_INVALID_PC}},
		                     {offsetof(MIPSSTATE, nPC), offsetof(MIPSSTATE, nDelayedJumpAddr)});
	}

	//A program runs to its end: RunProgram gives it a quota (PROGRAM_QUOTA) it cannot use up, so a
	//member's "quota used up" branch (the decremented cycleQuota compared with 0) never goes: it
	//becomes a jump to the way on (the quota is still counted). Fewer exits: fewer stores at
	//exits, fewer compares
	uint32_t NoQuotaExits(CFunction& f)
	{
		constexpr uint32_t QUOTA = offsetof(MIPSSTATE, cycleQuota);
		uint32_t removed = 0;
		for(auto& block : f.blocks)
		{
			if(block.insts.empty()) continue;
			auto& last = f.insts[block.insts.back()];
			if((last.op != Op::CondJmp) || (last.cond != Cond::LE)) continue;
			const auto& zero = f.insts[last.b];
			if((zero.op != Op::Const) || (zero.cst[0] != 0)) continue;
			//(the quota loaded again after the decrement's store, or the decrement itself)
			const auto* quota = &f.insts[last.a];
			if((quota->op == Op::Sub) && quota->a) quota = &f.insts[quota->a];
			if((quota->op != Op::LoadField) || (quota->offset != QUOTA) || (quota->type != Type::I32)) continue;
			uint32_t next = last.next;
			last = CInst();
			last.op = Op::Jmp;
			last.target = next;
			removed++;
		}
		return removed;
	}

	//The stitched program: at its entry (RunProgram checks) no delayed jump and no saved integer
	//branch register (BeginProgramContext), so the index of the integer branch delay's register
	//(a context reference with a loaded index: no field promotion) is a constant wherever the
	//members before store constants
	void KnownProgramFields(CFunction& f, uint32_t entry)
	{
		std::vector<uint32_t> tracked = {offsetof(MIPSSTATE, nPC), offsetof(MIPSSTATE, nDelayedJumpAddr), offsetof(MIPSSTATE, savedNextBlockIntRegIdx)};
		//(the pending FMAC write masks: stored as constant vectors, read a lane at a time by the stall checks)
		if(g_programKnownMasks)
			for(uint32_t lane = 0; lane < sizeof(MIPSSTATE::pipeFmacWrite) / 4; lane++)
				tracked.push_back(offsetof(MIPSSTATE, pipeFmacWrite) + lane * 4);
		PropagateKnownFields(f,
		                     {{offsetof(MIPSSTATE, nPC), entry}, {offsetof(MIPSSTATE, nDelayedJumpAddr), MIPS_INVALID_PC},
		                      {offsetof(MIPSSTATE, savedNextBlockIntRegIdx), 0}},
		                     tracked, true, nullptr, g_programKnownMasks);
	}
	//A MIPSSTATE offset as the field's name (+ offset inside it)
	std::string FieldName(uint32_t offset)
	{
		struct NAMED
		{
			const char* name;
			uint32_t begin, size;
		};
#define VUREC_FIELD(f) {#f, static_cast<uint32_t>(offsetof(MIPSSTATE, f)), static_cast<uint32_t>(sizeof(MIPSSTATE::f))}
		static const NAMED names[] = {
		    VUREC_FIELD(nPC), VUREC_FIELD(nDelayedJumpAddr), VUREC_FIELD(nHasException), VUREC_FIELD(cycleQuota),
		    VUREC_FIELD(nCOP2), VUREC_FIELD(nCOP2A), VUREC_FIELD(nCOP2VF_PreUp), VUREC_FIELD(nCOP2VF_UpRes), VUREC_FIELD(nCOP2Q),
		    VUREC_FIELD(nCOP2I), VUREC_FIELD(nCOP2P), VUREC_FIELD(nCOP2R), VUREC_FIELD(nCOP2CF), VUREC_FIELD(nCOP2MF),
		    VUREC_FIELD(nCOP2SF), VUREC_FIELD(nCOP2DF), VUREC_FIELD(nCOP2T), VUREC_FIELD(nCOP2VI), VUREC_FIELD(pipeQ),
		    VUREC_FIELD(pipeP), VUREC_FIELD(pipeMac), VUREC_FIELD(pipeSticky), VUREC_FIELD(pipeClip), VUREC_FIELD(pipeFmacWrite),
		    VUREC_FIELD(pipeTime), VUREC_FIELD(savedIntReg), VUREC_FIELD(savedIntRegTemp), VUREC_FIELD(savedNextBlockIntRegIdx),
		    VUREC_FIELD(savedNextBlockIntRegVal), VUREC_FIELD(savedNextBlockIntRegValTemp), VUREC_FIELD(xgkickAddress)};
#undef VUREC_FIELD
		for(const auto& n : names)
			if((offset >= n.begin) && (offset < n.begin + n.size))
			{
				char text[64];
				if(offset == n.begin) return n.name;
				std::snprintf(text, sizeof(text), "%s+%X", n.name, offset - n.begin);
				return text;
			}
		char text[16];
		std::snprintf(text, sizeof(text), "%X", offset);
		return text;
	}
	void Fail(PROGRAM& program, const std::string& reason)
	{
		program.ok = false;
		program.reason = reason;
	}

	//The constants an I32 value can be: a constant, a select of them
	bool ConstantsOf(const CFunction& f, ValueId v, std::vector<uint32_t>& out, int depth = 0)
	{
		const auto& i = f.insts[v];
		if((i.op == Op::Const) && (i.type == Type::I32))
		{
			out.push_back(i.cst[0]);
			return true;
		}
		if((i.op == Op::Select) && (depth < 4)) return ConstantsOf(f, i.b, out, depth + 1) && ConstantsOf(f, i.c, out, depth + 1);
		return false;
	}

	//A member: the code at an address entered with some fields known (its context: the link
	//registers of the calls before, the integer branch delay's register). The same code in two
	//contexts is two members, so a subroutine's return (JR to its link register) has a known
	//target in each copy and the program's flow is mostly static (no lookups of nPC)
	//Members as optimized for a program, kept for the next build (a relearn makes the program again
	//from the same blocks): by full nPC, context and sticky mode; checked against their code
	struct MEMBER_CACHE
	{
		uint32_t begin = 0, end = 0;
		std::vector<CODE_RANGE> ranges;
		CFunction f;
		std::map<uint32_t, KNOWN_SET> exits;
	};
	constexpr size_t MAX_CACHED_MEMBERS = 4096;
	std::map<std::tuple<uint32_t, KNOWN_SET, bool>, MEMBER_CACHE> g_memberCache;

	struct CLONE
	{
		uint32_t address = 0;
		KNOWN_SET context;
		CFunction f;
		std::map<uint32_t, std::vector<std::pair<uint32_t, size_t>>> exitTargets; //exit block -> (nPC, member)
		std::vector<uint32_t> unknownExits; //exit blocks whose nPC is not known (JR through data)
	};

	//One function running the members (members[0] first, the program's entry): an exit going on
	//goes to the member its nPC selects among its targets (exitTargets; unknown: 'dynamic'), else
	//leaves as before
	CFunction StitchProgram(const std::vector<CLONE>& clones, const std::vector<std::pair<uint32_t, size_t>>& dynamic,
	                        std::vector<uint32_t>* blockMember = nullptr, std::vector<uint32_t>* memberEntry = nullptr)
	{
		CFunction r;
		std::vector<uint32_t> blockBase;
		for(const auto& clone : clones)
		{
			const auto& m = clone.f;
			ValueId vb = static_cast<ValueId>(r.insts.size() - 1);
			uint32_t bb = static_cast<uint32_t>(r.blocks.size());
			blockBase.push_back(bb);
			auto map = [&](ValueId v) { return v ? v + vb : 0; };
			for(size_t n = 1; n < m.insts.size(); n++)
			{
				CInst i = m.insts[n];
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
			for(const auto& block : m.blocks)
			{
				CBlock copy;
				for(ValueId id : block.insts) copy.insts.push_back(map(id));
				r.blocks.push_back(copy);
			}
		}
		r.begin = clones[0].f.begin;
		r.end = clones[0].f.end;
		if(blockMember)
		{
			blockMember->assign(r.blocks.size(), ~0U);
			memberEntry->clear();
			for(size_t c = 0; c < clones.size(); c++)
			{
				for(size_t b = 0; b < clones[c].f.blocks.size(); b++) (*blockMember)[blockBase[c] + b] = clones[c].address;
				memberEntry->push_back(blockBase[c]);
			}
		}
		constexpr uint32_t PC = offsetof(MIPSSTATE, nPC);
		for(size_t c = 0; c < clones.size(); c++)
		{
			const auto& clone = clones[c];
			for(uint32_t local = 0; local < clone.f.blocks.size(); local++)
			{
				uint32_t b = blockBase[c] + local;
				if(r.blocks[b].insts.empty()) continue;
				ValueId exitId = r.blocks[b].insts.back();
				if(r.insts[exitId].op != Op::ExitDyn) continue;
				const std::vector<std::pair<uint32_t, size_t>>* candidates = &dynamic;
				auto found = clone.exitTargets.find(local);
				if(found != clone.exitTargets.end()) candidates = &found->second;
				if(candidates->empty()) continue;
				CInst load;
				load.op = Op::LoadField;
				load.type = Type::I32;
				load.offset = PC;
				ValueId pc = r.Add(load);
				r.blocks[b].insts.pop_back();
				r.blocks[b].insts.push_back(pc);
				uint32_t current = b;
				for(const auto& [address, target] : *candidates)
				{
					CInst start;
					start.op = Op::Const;
					start.type = Type::I32;
					start.cst[0] = address;
					ValueId startId = r.Add(start);
					uint32_t next = static_cast<uint32_t>(r.blocks.size());
					r.blocks.emplace_back();
					CInst jump;
					jump.op = Op::CondJmp;
					jump.cond = Cond::EQ;
					jump.a = pc;
					jump.b = startId;
					jump.target = blockBase[target];
					jump.next = next;
					ValueId jumpId = r.Add(jump);
					r.blocks[current].insts.push_back(startId);
					r.blocks[current].insts.push_back(jumpId);
					current = next;
				}
				r.blocks[current].insts.push_back(exitId); //none of them: leave as before
			}
		}
		return r;
	}

	//The fields a member's context holds: the VI registers BAL/JALR write in micro memory (link
	//registers) and the integer branch delay's register
	std::vector<uint32_t> ContextFields(CMIPS& context)
	{
		//(link registers: written by BAL/JALR and read by JR/JALR; others, as loop counters, would
		//only make more copies)
		uint32_t linked = 0, jumped = 0;
		for(uint32_t pair = 0; pair < 0x4000; pair += 8)
		{
			uint32_t lower = context.m_pMemoryMap->GetInstruction(pair);
			uint32_t op = lower >> 25;
			if((op == 0x21) || (op == 0x25)) linked |= 1U << ((lower >> 16) & 0xF); //BAL, JALR: it
			if((op == 0x24) || (op == 0x25)) jumped |= 1U << ((lower >> 11) & 0xF); //JR, JALR: is
		}
		std::vector<uint32_t> fields = {offsetof(MIPSSTATE, savedNextBlockIntRegIdx)};
		for(uint32_t r = 1; r < 16; r++)
			if((linked & jumped) & (1U << r)) fields.push_back(offsetof(MIPSSTATE, nCOP2VI) + r * 4);
		return fields;
	}

	//Copies of one address (more: the copy knowing nothing); copies in all (more: new ones know nothing)
	size_t g_maxContexts = 1, g_contextBudget = 0; //(measured: copies by context gave 0.1% fewer ARM instructions for 50% more code)

	//A line per compile phase to g_programProgress (finds a phase that takes long on the Vita)
	void Progress(uint32_t entry, int phase, double ms, size_t members)
	{
		if(g_programProgress.empty()) return;
		static const char* names[] = {"members", "stitch", "optimize", "schedule", "arm"};
		if(FILE* file = std::fopen(g_programProgress.c_str(), "a"))
		{
			std::string extra = g_programProgressExtra ? g_programProgressExtra() : std::string();
			std::fprintf(file, "%04X %s %.1f ms (%u members)%s\n", entry, names[phase], ms, static_cast<unsigned int>(members), extra.c_str());
			std::fclose(file);
		}
	}

	//A block captured once per address
	struct CAPTURED
	{
		uint32_t begin = 0, end = 0;
		CFunction raw;
		std::vector<CODE_RANGE> ranges; //what it was made from (its own code, MAC flag readers)
	};

	//Members being made, kept between slices (background: the VU thread makes them a few ms at a time)
	struct BUILD_STATE
	{
		std::chrono::steady_clock::time_point start;
		double ms = 0; //time spent in slices before this one
		std::vector<uint32_t> contextFields, tracked;
		std::map<uint32_t, CAPTURED> captured;
		std::vector<CLONE> clones;
		std::map<std::pair<uint32_t, KNOWN_SET>, size_t> cloneOf;
		std::map<uint32_t, size_t> copies;
		std::vector<size_t> work;
		std::vector<uint32_t> dynamicTargets; //where JR exits are looked up
		std::vector<std::pair<uint32_t, size_t>> dynamic;
		bool dynamicMade = false;
	};

	//A program's members, made on the VU thread, for Finish
	struct BUILD_JOB
	{
		std::unique_ptr<PROGRAM> program;
		std::vector<CLONE> clones;
		std::vector<std::pair<uint32_t, size_t>> dynamic;
		std::chrono::steady_clock::time_point buildStart;
		bool ready = false; //members made (false: refused while making them, program.reason)
		bool sliced = false; //stopped for time: Build goes on from 'state' at a later start
		std::unique_ptr<BUILD_STATE> state;
	};

	//Background: the VU thread makes members at most this long per program start, and not again
	//before this long after (the JIT runs the programs meanwhile)
	double g_sliceMs = 2.0, g_sliceGapMs = 6.0;
	std::chrono::steady_clock::time_point g_lastSlice;
	std::unordered_map<uint32_t, std::unique_ptr<BUILD_JOB>> g_building; //by entry

	uint32_t g_markEntry = 0;
	std::chrono::steady_clock::time_point g_markLast;
	void PassMarkLog(const char* name)
	{
		auto now = std::chrono::steady_clock::now();
		if(FILE* file = std::fopen(g_programProgress.c_str(), "a"))
		{
			std::fprintf(file, "%04X   %s %.1f ms\n", g_markEntry, name, std::chrono::duration<double, std::milli>(now - g_markLast).count());
			std::fclose(file);
		}
		g_markLast = std::chrono::steady_clock::now();
	}

	//Timed steps of the first members made (where a slow device spends a build)
	uint32_t g_traceLeft = 64;
	std::chrono::steady_clock::time_point g_traceLast;
	void Trace(const char* what, uint32_t address)
	{
		if(!g_traceLeft || g_programProgress.empty()) return;
		g_traceLeft--;
		auto now = std::chrono::steady_clock::now();
		if(FILE* file = std::fopen(g_programProgress.c_str(), "a"))
		{
			std::fprintf(file, "  trace %04X %s %.2f ms after the last\n", address, what, std::chrono::duration<double, std::milli>(now - g_traceLast).count());
			std::fclose(file);
		}
		g_traceLast = std::chrono::steady_clock::now();
	}

	void Note(const char* what, uint32_t entry)
	{
		if(g_programProgress.empty()) return;
		if(FILE* file = std::fopen(g_programProgress.c_str(), "a"))
		{
			std::fprintf(file, "%04X %s\n", entry, what);
			std::fclose(file);
		}
	}

	void Build(PROGRAM& program, CMIPS& context, BUILD_JOB& job, double budgetMs = 0)
	{
		auto start = std::chrono::steady_clock::now();
		auto executor = context.m_executor.get();
		job.sliced = false;
		Trace("slice starts", program.entry);
		bool first = !job.state;
		if(first)
		{
			if(const char* limits = std::getenv("VUAOT_CONTEXTS")) std::sscanf(limits, "%" PRIuPTR ",%" PRIuPTR "", &g_maxContexts, &g_contextBudget);
			job.state = std::make_unique<BUILD_STATE>();
			auto& st = *job.state;
			st.start = start;
			program.generation = executor->m_codeGeneration;
			program.members.clear();
			program.ranges.clear();
			program.dynamicExits = 0;
			program.stickySkipped = g_programStickyDead && !StatusReaderPresent(context);
			st.contextFields = ContextFields(context);
			st.tracked = {offsetof(MIPSSTATE, nPC), offsetof(MIPSSTATE, nDelayedJumpAddr)};
			for(uint32_t field : st.contextFields) st.tracked.push_back(field);
			st.dynamicTargets = program.roots;
		}
		auto& st = *job.state;
		const auto buildStart = st.start;
		const auto& contextFields = st.contextFields;
		const auto& tracked = st.tracked;
		auto& captured = st.captured;
		std::string failure;
		auto capture = [&](uint32_t address) -> const CAPTURED* {
			auto found = captured.find(address);
			//(an entry a member cache hit left has no IR: captured now)
			if((found != captured.end()) && !found->second.raw.blocks.empty()) return &found->second;
			Trace("prepare", address);
			auto block = executor->PrepareBlockAt(address);
			Trace("prepared", address);
			if(!block)
			{
				failure = "no block";
				return nullptr;
			}
			auto vuBlock = static_cast<CVuBasicBlock*>(block);
			CAPTURED c;
			c.begin = block->GetBeginAddress();
			c.end = block->GetEndAddress();
			if(HasDtBits(context, c.begin, c.end))
			{
				failure = "D/T bit";
				return nullptr;
			}
			//Flag work: as VuRec's blocks (VuRecVerify.cpp, CompileEntry)
			std::vector<CODE_RANGE> macRanges;
			bool macRead = MacFlagsReadAfter(context, c.end, macRanges);
			CVuBasicBlock::g_flagsDeadOutside = g_macLiveness && !macRead;
			CVuBasicBlock::g_skipSticky = program.stickySkipped;
			CVuBasicBlock::g_stickySegments = g_stickySegments;
			std::string error;
			bool ok = CaptureBlock(*vuBlock, c.raw, error);
			Trace("captured", address);
			CVuBasicBlock::g_flagsDeadOutside = false;
			CVuBasicBlock::g_skipSticky = false;
			CVuBasicBlock::g_stickySegments = false;
			if(!ok)
			{
				failure = "capture: " + error;
				return nullptr;
			}
			if(g_programNoQuota) NoQuotaExits(c.raw);
			c.ranges = macRanges;
			CODE_RANGE own;
			own.begin = c.begin;
			own.end = c.end + 4;
			own.hash = HashRange(context, own.begin, own.end);
			c.ranges.push_back(own);
			for(const auto& range : c.ranges) program.ranges.push_back(range);
			return &(captured[address] = std::move(c));
		};
		auto& clones = st.clones;
		auto& cloneOf = st.cloneOf;
		auto& copies = st.copies;
		auto& work = st.work;
		auto cloneFor = [&](uint32_t address, KNOWN_SET known) -> size_t {
			//(only the context fields: nPC is the address, the delayed jump none)
			KNOWN_SET ctx;
			for(const auto& k : known)
				if(std::find(contextFields.begin(), contextFields.end(), k.offset) != contextFields.end()) ctx.push_back(k);
			auto key = std::make_pair(address, ctx);
			auto found = cloneOf.find(key);
			if(found != cloneOf.end()) return found->second;
			if(!ctx.empty() && ((copies[address] >= g_maxContexts) || (clones.size() >= g_contextBudget)))
			{
				ctx.clear();
				key = std::make_pair(address, ctx);
				found = cloneOf.find(key);
				if(found != cloneOf.end()) return found->second;
			}
			copies[address]++;
			CLONE clone;
			clone.address = address;
			clone.context = ctx;
			clones.push_back(std::move(clone));
			cloneOf[key] = clones.size() - 1;
			work.push_back(clones.size() - 1);
			return clones.size() - 1;
		};
		//The entry: no saved integer branch register (BeginProgramContext; RunProgram checks)
		if(first) cloneFor(program.entry & 0x3FFF, {{offsetof(MIPSSTATE, savedNextBlockIntRegIdx), 0}});
		auto& dynamicTargets = st.dynamicTargets;
		auto& dynamic = st.dynamic;
		auto& dynamicMade = st.dynamicMade;
		bool madeOne = false; //(a slice makes at least one member: the build always goes on)
		for(;;)
		{
			while(!work.empty())
			{
				if((budgetMs > 0) && madeOne)
				{
					double spent = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
					if(spent > budgetMs)
					{
						st.ms += spent;
						job.sliced = true;
						Trace("slice ends", program.entry);
						return;
					}
				}
				madeOne = true;
				size_t index = work.back();
				work.pop_back();
				if(clones.size() > MAX_MEMBERS) return Fail(program, "too many blocks");
				if(!(index & 15))
					Progress(program.entry, 0, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - buildStart).count(), index);
				uint32_t address = clones[index].address;
				KNOWN_SET ctx = clones[index].context;
				//(the address as nPC holds it: the JIT's PC is not wrapped to micro memory's size, and
				//link registers are made from it; the code is micro memory's, wrapped)
				//Made before (relearns, code changes elsewhere): the optimized member and its exits again
				auto cacheKey = std::make_tuple(address, ctx, program.stickySkipped);
				auto cached = g_memberCache.find(cacheKey);
				if((cached != g_memberCache.end()) && !RangesUnchanged(context, cached->second.ranges))
				{
					g_memberCache.erase(cached);
					cached = g_memberCache.end();
				}
				const CAPTURED* c = nullptr;
				CFunction f;
				std::map<uint32_t, KNOWN_SET> exits;
				if(cached != g_memberCache.end())
				{
					g_state.memberHits++;
					auto slot = captured.find(address & 0x3FFF);
					if(slot == captured.end())
					{
						CAPTURED entry;
						entry.begin = cached->second.begin;
						entry.end = cached->second.end;
						entry.ranges = cached->second.ranges;
						for(const auto& range : entry.ranges) program.ranges.push_back(range);
						slot = captured.emplace(address & 0x3FFF, std::move(entry)).first;
					}
					c = &slot->second;
					f = cached->second.f;
					exits = cached->second.exits;
				}
				else
				{
				c = capture(address & 0x3FFF);
				if(!c) return Fail(program, failure);
				f = c->raw;
				//nPC stored as the constant it is first (the blocks' nPC-relative branch targets fold)
				{
					CInst constant;
					constant.op = Op::Const;
					constant.type = Type::I32;
					constant.cst[0] = address;
					ValueId value = f.Add(constant);
					CInst store;
					store.op = Op::StoreField;
					store.type = Type::I32;
					store.offset = offsetof(MIPSSTATE, nPC);
					store.a = value;
					ValueId stored = f.Add(store);
					auto& entry = f.blocks[0].insts;
					entry.insert(entry.begin(), {value, stored});
				}
				KNOWN_SET entryKnown = ctx;
				entryKnown.push_back({offsetof(MIPSSTATE, nPC), address});
				entryKnown.push_back({offsetof(MIPSSTATE, nDelayedJumpAddr), MIPS_INVALID_PC});
				std::sort(entryKnown.begin(), entryKnown.end());
				PropagateKnownFields(f, entryKnown, tracked, true);
				OPT_STATS ignored;
				g_contextFreeCall = ContextFreeCall;
				Optimize(f, ignored);
				Trace("optimized", address);
				g_contextFreeCall = nullptr;
				PropagateKnownFields(f, entryKnown, tracked, false, &exits);
				if(g_memberCache.size() >= MAX_CACHED_MEMBERS) g_memberCache.clear();
				auto& entry = g_memberCache[cacheKey];
				entry.begin = c->begin;
				entry.end = c->end;
				entry.ranges = c->ranges;
				entry.f = f;
				entry.exits = exits;
				g_state.memberMisses++;
				}
				if(const char* dump = std::getenv("VUAOT_DUMP"))
					if(!std::strcmp(dump, "all") || (std::strtoul(dump, nullptr, 16) == c->begin))
						if(FILE* file = std::fopen("vuaot_dump.txt", "a"))
						{
							std::fprintf(file, "==== member %04X-%04X context", c->begin, c->end);
							for(const auto& k : ctx) std::fprintf(file, " [%u]=%X", k.offset, k.value);
							std::fprintf(file, "\n%s", Dump(f).c_str());
							std::fclose(file);
						}
				std::map<uint32_t, std::vector<std::pair<uint32_t, size_t>>> exitTargets;
				std::vector<uint32_t> unknownExits;
				for(const auto& [b, known] : exits)
				{
					if(f.insts[f.blocks[b].insts.back()].op != Op::ExitDyn) continue;
					std::vector<uint32_t> targets;
					ValueId stored = 0;
					for(ValueId id : f.blocks[b].insts)
					{
						const auto& i = f.insts[id];
						if((i.op == Op::StoreField) && (i.offset == offsetof(MIPSSTATE, nPC)) && (i.type == Type::I32)) stored = i.a;
					}
					if(!stored || !ConstantsOf(f, stored, targets))
					{
						targets.clear();
						for(const auto& k : known)
							if(k.offset == offsetof(MIPSSTATE, nPC)) targets.push_back(k.value);
					}
					if(std::any_of(targets.begin(), targets.end(), [](uint32_t t) { return (t & 7) != 0; })) targets.clear();
					if(targets.empty())
					{
						unknownExits.push_back(b);
						continue;
					}
					auto& list = exitTargets[b];
					for(uint32_t t : targets)
					{
						size_t target = cloneFor(t, known);
						list.push_back({t, target});
					}
				}
				if(!unknownExits.empty()) program.dynamicExits++;
				//JR/JALR returns not known: the return sites of the calls are looked up (copies
				//knowing nothing)
				for(uint32_t pair = c->begin; pair <= c->end; pair += 8)
				{
					uint32_t lowerOp = context.m_pMemoryMap->GetInstruction(pair) >> 25;
					if((lowerOp == 0x21) || (lowerOp == 0x25)) //BAL, JALR
						if(std::find(dynamicTargets.begin(), dynamicTargets.end(), (pair + 16) & 0x3FFF) == dynamicTargets.end())
							dynamicTargets.push_back((pair + 16) & 0x3FFF);
				}
				if(g_programMacSink)
				{
					std::vector<CODE_RANGE> sinkRanges;
					SinkTailMacWork(context, f, exitTargets, unknownExits, sinkRanges);
					for(const auto& range : sinkRanges) program.ranges.push_back(range);
				}
				auto& clone = clones[index];
				clone.f = std::move(f);
				clone.exitTargets = std::move(exitTargets);
				clone.unknownExits = std::move(unknownExits);
			}
			//Exits through unknown JRs: copies knowing nothing of the dynamic targets (made once,
			//then their own successors)
			bool anyUnknown = false;
			for(const auto& clone : clones) anyUnknown |= !clone.unknownExits.empty();
			if(!anyUnknown || dynamicMade) break;
			dynamicMade = true;
			for(uint32_t t : dynamicTargets) dynamic.push_back({t, cloneFor(t, {})});
		}
		//(dynamic targets found after the copies were made: not looked up)
		for(auto& clone : clones)
		{
			MEMBER member;
			member.begin = clone.address & 0x3FFF;
			const auto& c = captured[clone.address & 0x3FFF];
			member.end = c.end;
			member.pairs = (c.end - c.begin) / 8 + 1;
			program.members.push_back(std::move(member));
		}
		{
			double ms = st.ms + std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
			program.phaseMs[0] += ms;
			Progress(program.entry, 0, ms, clones.size());
		}
		job.clones = std::move(clones);
		job.dynamic = std::move(dynamic);
		job.buildStart = buildStart;
		job.ready = true;
		job.state.reset();
	}

	//Persistent cache (the JIT cache file, its own category): ARM programs kept across boots, so a
	//game pays each compile once. Found by the entry, the code there and the options that shape
	//the code; the record holds the ranges the program was made from (checked against VU memory
	//before use), its learnt roots, then the ARM code with its pointers relocated. key.size is
	//the number of learnt roots: the cache keeps a key's first record, so a program made again
	//with more roots goes under a new key, and loading takes the most roots.
	constexpr size_t MAX_ROOTS = 32; //learnt roots a program takes at most (NoteStop)
	constexpr uint32_t CACHE_CATEGORY = 0x56414F54; //VAOT
	constexpr uint32_t CACHE_VERSION = 1;

	CJitCache::KEY CacheKey(uint32_t entry, uint64_t hash, size_t roots)
	{
		CJitCache::KEY key;
		key.category = CACHE_CATEGORY;
		key.begin = entry;
		key.size = static_cast<uint32_t>(roots);
		key.hints = CACHE_VERSION | (g_programStickyDead << 8) | (g_programPromote << 9) | (g_programNoQuota << 10) | (g_promoteFields << 11) |
		            (g_splitSticky << 12) | ((g_scheduleMaxLive & 0xF) << 13) | ((g_programPromoteI32 & 0xF) << 17) | ((g_programPromoteV128 & 0xF) << 21) |
		            (g_macLiveness << 25) | (g_programKnownMasks << 26) | (g_programMacSink << 27) |
		            (g_programFlagScan << 28) | (g_programSinkJumps << 29);
		key.hash.nD0 = hash;
		key.hash.nD1 = 0;
		return key;
	}

	//(worker or VU thread) A made program into the cache
	void CacheStore(PROGRAM& program)
	{
		auto& cache = CJitCache::GetInstance();
		if(!g_programArm || !program.ok || !cache.IsOpen()) return;
		std::vector<uint32_t> meta;
		meta.push_back(program.stickySkipped);
		meta.push_back(program.dynamicExits);
		meta.push_back(static_cast<uint32_t>(program.ranges.size()));
		for(const auto& r : program.ranges)
		{
			meta.push_back(r.begin);
			meta.push_back(r.end);
			meta.push_back(static_cast<uint32_t>(r.hash));
			meta.push_back(static_cast<uint32_t>(r.hash >> 32));
		}
		meta.push_back(static_cast<uint32_t>(program.roots.size()));
		meta.insert(meta.end(), program.roots.begin(), program.roots.end());
		uint32_t metaBytes = static_cast<uint32_t>((meta.size() + 1) * 4);
		CJitCache::ENTRY entry;
		entry.code.resize(metaBytes);
		uint32_t words = static_cast<uint32_t>(meta.size());
		std::memcpy(entry.code.data(), &words, 4);
		std::memcpy(entry.code.data() + 4, meta.data(), meta.size() * 4);
		entry.code.insert(entry.code.end(), program.arm.begin(), program.arm.end());
		for(const auto& r : program.armInfo.relocs)
		{
			CJitCache::RELOC reloc;
			reloc.offset = metaBytes + r.offset;
			reloc.type = CJitCache::RELOC_MOVW_MOVT;
			if((r.kind != ARM_RELOC::MOVW_MOVT) || !cache.Classify(r.target, reloc.range, reloc.rangeOffset))
			{
				program.cacheResult = 2;
				return;
			}
			entry.relocs.push_back(reloc);
		}
		cache.Store(CacheKey(program.entry, program.cacheHash, program.roots.size()), std::move(entry));
		program.cacheResult = 1;
	}

	//(VU thread) The program for 'entry' from the cache, if one was made from the code there now
	std::unique_ptr<PROGRAM> CacheLoad(CMIPS& context, uint32_t entry, uint64_t hash)
	{
		auto& cache = CJitCache::GetInstance();
		if(!g_programArm || !cache.IsOpen()) return nullptr;
		CJitCache::ENTRY entry_;
		bool found = false;
		for(size_t roots = MAX_ROOTS + 1; roots-- > 0;)
			if(cache.Find(CacheKey(entry, hash, roots), entry_))
			{
				found = true;
				break;
			}
		if(!found) return nullptr;
		auto stale = [&]() -> std::unique_ptr<PROGRAM> {
			g_state.cacheStale++;
			return nullptr;
		};
		const uint8_t* data = entry_.code.data();
		size_t size = entry_.code.size();
		auto word = [&](size_t n) {
			uint32_t w = 0;
			std::memcpy(&w, data + n * 4, 4);
			return w;
		};
		if(size < 16) return stale();
		uint32_t words = word(0);
		size_t metaBytes = (static_cast<size_t>(words) + 1) * 4;
		if((words < 4) || (metaBytes > size)) return stale();
		auto program = std::make_unique<PROGRAM>();
		program->entry = entry;
		program->stickySkipped = word(1) != 0;
		program->dynamicExits = word(2);
		uint32_t count = word(3);
		size_t n = 4;
		if(n + static_cast<size_t>(count) * 4 + 1 > static_cast<size_t>(words) + 1) return stale();
		for(uint32_t r = 0; r < count; r++, n += 4)
		{
			CODE_RANGE range;
			range.begin = word(n);
			range.end = word(n + 1);
			range.hash = word(n + 2) | (static_cast<uint64_t>(word(n + 3)) << 32);
			program->ranges.push_back(range);
		}
		uint32_t roots = word(n++);
		if(n + roots != static_cast<size_t>(words) + 1) return stale();
		for(uint32_t r = 0; r < roots; r++) program->roots.push_back(word(n++));
		//Made from the code there now, with the same sticky flag choice (else: made again)
		if(!RangesUnchanged(context, program->ranges) || (program->stickySkipped != (g_programStickyDead && !StatusReaderPresent(context))))
			return stale();
		program->arm.assign(entry_.code.begin() + metaBytes, entry_.code.end());
		for(const auto& reloc : entry_.relocs)
		{
			if((reloc.offset < metaBytes) || (reloc.offset + 8 > size) || (reloc.type != CJitCache::RELOC_MOVW_MOVT)) return stale();
			uintptr_t value = cache.Resolve(reloc.range, reloc.rangeOffset);
			if(!value) return stale();
			CJitCache::ApplyReloc(program->arm.data(), reloc.type, reloc.offset - static_cast<uint32_t>(metaBytes), value);
		}
		program->ok = true;
		program->armOk = true;
		program->cacheHash = hash;
		g_state.cacheHits++;
		return program;
	}

	//The rest of a build, the part that needs no VU state (the worker's, background): one function
	//of the members, optimized, scheduled, as ARM code (bytes: made executable when installed)
	void Finish(PROGRAM& program, BUILD_JOB& job)
	{
		auto& clones = job.clones;
		auto& dynamic = job.dynamic;
		auto start = std::chrono::steady_clock::now();
		auto lap = [&](int phase) {
			auto now = std::chrono::steady_clock::now();
			double ms = std::chrono::duration<double, std::milli>(now - start).count();
			program.phaseMs[phase] += ms;
			start = now;
			Progress(program.entry, phase, ms, clones.size());
		};
		program.ir = StitchProgram(clones, dynamic, &program.blockMember, &program.memberEntry);
		KnownProgramFields(program.ir, program.entry & 0x3FFF);
		if(g_programFlagScan) FoldFlagScans(program.ir);
		lap(1);
		//Fields as SSA values across the whole program (calls: stored before, loaded again after)
		g_promoteAcrossCalls = g_programPromote;
		g_promoteStraight = g_programPromote;
		g_promoteMaxI32 = g_programPromoteI32;
		g_promoteMaxV128 = g_programPromoteV128;
		g_contextFreeCall = ContextFreeCall;
		g_sinkThroughJumps = g_programSinkJumps;
		if(!g_programProgress.empty())
		{
			g_markEntry = program.entry;
			g_markLast = std::chrono::steady_clock::now();
			g_passMark = PassMarkLog;
		}
		Optimize(program.ir, program.optStats);
		if(const char* dump = std::getenv("VUAOT_PDUMP"))
			if(std::strtoul(dump, nullptr, 16) == program.entry)
				if(FILE* file = std::fopen("vuaot_pdump.txt", "w"))
				{
					std::fprintf(file, "%s", Dump(program.ir).c_str());
					std::fclose(file);
				}
		g_contextFreeCall = nullptr;
		g_sinkThroughJumps = false;
		g_promoteAcrossCalls = false;
		g_promoteStraight = false;
		g_promoteMaxI32 = 0;
		g_promoteMaxV128 = 0;
		lap(2);
		if(g_scheduleMaxLive) Schedule(program.ir, program.schedStats, g_scheduleMaxLive);
		lap(3);
		program.irInstructions = CountInstructions(program.ir);
		std::string error;
		program.armOk = CompileArm(program.ir, program.arm, error, &program.armInfo, nullptr);
		if(!program.armOk) program.armError = error;
		g_passMark = nullptr;
		lap(4);
		program.finished = true;
		if(!program.armOk && g_programArm) return Fail(program, "arm: " + error);
		program.ok = true;
		program.reason.clear();
		program.compileMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - job.buildStart).count();
		CacheStore(program);
	}

	//Counters (structs of uint64_t only)
	template <typename T>
	void AddStats(T& to, const T& from)
	{
		static_assert(sizeof(T) % sizeof(uint64_t) == 0, "uint64_t counters only");
		auto* a = reinterpret_cast<uint64_t*>(&to);
		auto* b = reinterpret_cast<const uint64_t*>(&from);
		for(size_t n = 0; n < sizeof(T) / sizeof(uint64_t); n++) a[n] += b[n];
	}

	//Made programs given their code (VU thread: executable memory) and counted
	void Install(PROGRAM& program)
	{
		if(program.ok && g_programArm) program.code = std::make_unique<CMemoryFunction>(program.arm.data(), program.arm.size());
		for(int p = 0; p < 5; p++) g_state.phaseMs[p] += program.phaseMs[p];
		if(program.cacheResult == 1) g_state.cacheStored++;
		if(program.cacheResult == 2) g_state.cacheUncacheable++;
		program.cacheResult = 0;
		AddStats(g_state.optStats, program.optStats);
		AddStats(g_state.schedStats, program.schedStats);
		if(program.finished)
		{
			g_state.compileMs += program.compileMs;
			g_state.compiles++;
		}
	}

	//The background compiler: one thread, jobs in order
	struct WORKER
	{
		std::mutex mutex;
		std::condition_variable wake;
		std::deque<std::unique_ptr<BUILD_JOB>> queue, done;
		std::set<uint32_t> pending; //entries with a job queued or being made (VU thread only)
		//(pthread: the optimizer needs a bigger stack than std::thread's on the Vita)
		pthread_t thread;
		bool started = false;
		bool stop = false;
		~WORKER()
		{
			if(!started) return;
			{
				std::lock_guard<std::mutex> lock(mutex);
				stop = true;
			}
			wake.notify_all();
			pthread_join(thread, nullptr);
		}
		static void* Entry(void* self)
		{
			static_cast<WORKER*>(self)->Run();
			return nullptr;
		}
		void Run()
		{
			Note("worker started", 0);
			if(g_programWorkerStart) g_programWorkerStart();
			Note("worker set up", 0);
			for(;;)
			{
				std::unique_ptr<BUILD_JOB> job;
				{
					std::unique_lock<std::mutex> lock(mutex);
					wake.wait(lock, [&] { return stop || !queue.empty(); });
					if(stop) return;
					job = std::move(queue.front());
					queue.pop_front();
				}
				Note("worker job", job->program->entry);
				Finish(*job->program, *job);
				Note("worker done", job->program->entry);
				job->clones.clear();
				job->dynamic.clear();
				std::lock_guard<std::mutex> lock(mutex);
				done.push_back(std::move(job));
			}
		}
		void Push(std::unique_ptr<BUILD_JOB> job)
		{
			pending.insert(job->program->entry);
			if(!started)
			{
				pthread_attr_t attr;
				pthread_attr_init(&attr);
				pthread_attr_setstacksize(&attr, 8 * 1024 * 1024);
				started = pthread_create(&thread, &attr, Entry, this) == 0;
				pthread_attr_destroy(&attr);
				if(!started)
				{
					//No thread: made here (installed at the next start), and from now on as they are needed
					g_programBackground = false;
					Finish(*job->program, *job);
					std::lock_guard<std::mutex> lock(mutex);
					done.push_back(std::move(job));
					return;
				}
			}
			{
				std::lock_guard<std::mutex> lock(mutex);
				queue.push_back(std::move(job));
			}
			wake.notify_one();
		}
		std::deque<std::unique_ptr<BUILD_JOB>> TakeDone()
		{
			std::lock_guard<std::mutex> lock(mutex);
			std::deque<std::unique_ptr<BUILD_JOB>> out;
			out.swap(done);
			return out;
		}
	};
	WORKER g_worker;

	//A refused program: checked again only when the code changes
	void Refused(PROGRAM& program, CMIPS& context)
	{
		program.generation = context.m_executor->m_codeGeneration;
		//(a refused program runs through the JIT, which is always right: it is tried again when the
		//code at its start changes, not at every change anywhere in micro memory, which made the
		//refusal itself cost a hash of all 16 KB at nearly every start in Silent Hill 2)
		if(program.ranges.empty())
		{
			CODE_RANGE own;
			own.begin = program.entry;
			own.end = program.entry + 256;
			own.hash = HashRange(context, own.begin, own.end);
			program.ranges.push_back(own);
		}
	}

	//Programs the worker made: installed while the code they were made from is still there
	void InstallDone(CMIPS& context)
	{
		if(g_worker.pending.empty()) return;
		for(auto& job : g_worker.TakeDone())
		{
			auto& program = job->program;
			g_worker.pending.erase(program->entry);
			if(!RangesUnchanged(context, program->ranges) ||
			   (program->stickySkipped != (g_programStickyDead && !StatusReaderPresent(context))))
			{
				Note("discarded", program->entry);
				g_state.discarded++;
				continue;
			}
			Install(*program);
			Note(program->ok ? "installed" : "installed (refused)", program->entry);
			if(!program->ok) Refused(*program, context);
			program->generation = context.m_executor->m_codeGeneration;
			auto& slot = g_state.programs[program->entry];
			//(roots learnt while it was made: kept, made again later)
			if(slot)
				for(uint32_t root : slot->roots)
					if(std::find(program->roots.begin(), program->roots.end(), root) == program->roots.end())
					{
						program->roots.push_back(root);
						program->rebuild = true;
					}
			slot = std::move(program);
		}
	}

	//The program at 'address' as made for the code there now; null: being made (background)
	PROGRAM* Find(CMIPS& context, uint32_t address)
	{
		InstallDone(context);
		uint32_t generation = context.m_executor->m_codeGeneration;
		uint32_t entry = address & 0x3FFF;
		auto& slot = g_state.programs[entry];
		bool valid = false;
		if(slot)
		{
			if(slot->generation == generation) valid = true;
			else if(RangesUnchanged(context, slot->ranges) &&
			        (slot->stickySkipped == (g_programStickyDead && !StatusReaderPresent(context))))
			{
				slot->generation = generation;
				valid = true;
			}
		}
		//(JR targets learnt over a few runs: made again once for all)
		bool relearn = valid && slot->rebuild && (slot->runs >= 16) && (slot->rebuilds < g_programRebuilds);
		static bool sliceRead = false;
		if(!sliceRead)
		{
			sliceRead = true;
			double sliceMs = 0, gapMs = 0;
			if(const char* slice = std::getenv("VUAOT_SLICE"))
				if((std::sscanf(slice, "%lf,%lf", &sliceMs, &gapMs) == 2) && (sliceMs >= 0) && (sliceMs < 1000) && (gapMs >= 0) && (gapMs < 1000))
				{
					g_sliceMs = sliceMs;
					g_sliceGapMs = gapMs;
				}
			if(!g_programProgress.empty())
				if(FILE* file = std::fopen(g_programProgress.c_str(), "a"))
				{
					std::fprintf(file, "slices of %d us, %d us apart\n", static_cast<int>(g_sliceMs * 1000), static_cast<int>(g_sliceGapMs * 1000));
					std::fclose(file);
				}
		}
		auto building = g_building.find(entry);
		if(building == g_building.end())
		{
			if((valid && !relearn) || g_worker.pending.count(entry)) return valid ? slot.get() : nullptr;
			//(made on an earlier boot)
			if(!valid)
				if(auto cached = CacheLoad(context, entry, HashRange(context, entry, entry + 256)))
				{
					Install(*cached);
					cached->generation = generation;
					slot = std::move(cached);
					return slot.get();
				}
		}
		//(background: members made a slice at a time, a gap between slices)
		if(g_programBackground && (std::chrono::steady_clock::now() - g_lastSlice < std::chrono::duration<double, std::milli>(g_sliceGapMs)))
			return valid ? slot.get() : nullptr;
		if(building == g_building.end())
		{
			if(relearn) g_state.relearns++;
			else if(slot) g_state.recompiles++;
			auto job = std::make_unique<BUILD_JOB>();
			job->program = std::make_unique<PROGRAM>();
			job->program->entry = entry;
			job->program->cacheHash = HashRange(context, entry, entry + 256);
			if(slot) job->program->roots = slot->roots;
			if(slot && relearn) job->program->rebuilds = slot->rebuilds + 1;
			if(relearn) slot->rebuild = false;
			building = g_building.emplace(entry, std::move(job)).first;
		}
		Build(*building->second->program, context, *building->second, g_programBackground ? g_sliceMs : 0);
		if(g_programBackground) g_lastSlice = std::chrono::steady_clock::now();
		if(building->second->sliced) return valid ? slot.get() : nullptr;
		std::unique_ptr<BUILD_JOB> owned = std::move(building->second);
		g_building.erase(building);
		auto& job = *owned;
		if(job.ready && g_programBackground)
		{
			g_worker.Push(std::move(owned));
			return valid ? slot.get() : nullptr;
		}
		auto program = std::move(job.program);
		if(job.ready) Finish(*program, job);
		Install(*program);
		if(!program->ok) Refused(*program, context);
		slot = std::move(program);
		return slot.get();
	}

	//Why each field store of the stitched program is kept: what comes first after it on some way
	//(a load of the field, a call, an exit, a context reference), for the PC's report
	std::unordered_map<ValueId, std::string> StoreReasons(const CFunction& f)
	{
		std::unordered_map<ValueId, std::string> reasons;
		auto successors = [&](uint32_t b) {
			std::vector<uint32_t> out;
			if(f.blocks[b].insts.empty()) return out;
			const auto& last = f.insts[f.blocks[b].insts.back()];
			if(last.op == Op::Jmp) out.push_back(last.target);
			if(last.op == Op::CondJmp)
			{
				out.push_back(last.target);
				out.push_back(last.next);
			}
			return out;
		};
		//the first event touching [lo, hi) from instruction n of block b on (true: found; reason
		//empty: overwritten)
		auto scan = [&](uint32_t b, size_t n, uint32_t lo, uint32_t hi, std::string& reason) {
			const auto& insts = f.blocks[b].insts;
			for(; n < insts.size(); n++)
			{
				const auto& i = f.insts[insts[n]];
				switch(i.op)
				{
				case Op::LoadField:
				{
					uint32_t size = (i.type == Type::V128) ? 16 : 4;
					if((i.offset < hi) && (lo < i.offset + size))
					{
						reason = "load";
						return true;
					}
					break;
				}
				case Op::StoreField:
					if((i.offset <= lo) && (hi <= i.offset + ((i.type == Type::V128) ? 16 : 4))) return true;
					break;
				case Op::LoadRef: case Op::LoadRefMasked: case Op::StoreRef: case Op::StoreRefMasked:
				{
					const CInst* root = &f.insts[i.a];
					while((root->op == Op::AddRef) && root->a) root = &f.insts[root->a];
					if(root->op == Op::LoadPtrField) break;
					if((root->op == Op::FieldRef) && (root->offset > lo)) break;
					reason = (root->op == Op::FieldRef) ? ("ref " + FieldName(root->offset)) : std::string("ref ?");
					return true;
				}
				case Op::Call:
					if(ContextFreeCall(f, i)) break;
					reason = "call";
					return true;
				case Op::ExitDyn: reason = "exit"; return true;
				case Op::Return: reason = "return"; return true;
				case Op::Bail: reason = "bail"; return true;
				case Op::GuestLoad: case Op::GuestStore: reason = "guest"; return true;
				default: break;
				}
			}
			return false;
		};
		for(uint32_t b = 0; b < f.blocks.size(); b++)
			for(size_t n = 0; n < f.blocks[b].insts.size(); n++)
			{
				ValueId id = f.blocks[b].insts[n];
				const auto& i = f.insts[id];
				if(i.op != Op::StoreField) continue;
				uint32_t lo = i.offset, hi = i.offset + ((i.type == Type::V128) ? 16 : 4);
				std::string reason;
				std::set<std::string> found;
				if(scan(b, n + 1, lo, hi, reason))
				{
					if(!reason.empty()) found.insert(reason);
				}
				else
				{
					std::vector<uint32_t> work = successors(b);
					std::set<uint32_t> seen(work.begin(), work.end());
					while(!work.empty())
					{
						uint32_t s = work.back();
						work.pop_back();
						reason.clear();
						if(scan(s, 0, lo, hi, reason))
						{
							if(!reason.empty()) found.insert(reason);
							continue;
						}
						for(uint32_t t : successors(s))
							if(seen.insert(t).second) work.push_back(t);
					}
				}
				std::string text;
				for(const auto& r : found) text += (text.empty() ? "" : "+") + r;
				reasons[id] = text.empty() ? "dead?" : text;
			}
		return reasons;
	}

	//Runs the program's code on the context: 1 ran, 0 bailed (nothing written)
	int RunCode(PROGRAM& program, CMIPS& context, bool count)
	{
		if(g_programArm)
			return reinterpret_cast<int (*)(void*)>(program.code->GetCode())(&context);
		std::vector<uint64_t> counts(program.ir.blocks.size(), 0);
		uint32_t pipeBefore = context.m_State.pipeTime;
		bool ran = Interpret(program.ir, context, &counts);
		if(ran && count && program.armOk)
		{
			uint64_t dynamic = program.armInfo.prologue;
			for(size_t n = 0; n < counts.size(); n++) dynamic += counts[n] * program.armInfo.blockInstructions[n];
			//VUAOT_HOT=<entry>: the blocks that run the most ARM instructions (vuaot_hot.txt; block numbers as in VUAOT_PDUMP)
			if(const char* hot = std::getenv("VUAOT_HOT"))
				if(std::strtoul(hot, nullptr, 16) == program.entry)
				{
					static std::vector<uint64_t> total;
					static size_t shape = 0;
					static uint64_t runs = 0;
					if(shape != program.irInstructions + counts.size())
					{
						shape = program.irInstructions + counts.size();
						total.assign(counts.size(), 0);
					}
					for(size_t n = 0; n < counts.size(); n++) total[n] += counts[n] * program.armInfo.blockInstructions[n];
					if((++runs % 2000) == 0)
						if(FILE* file = std::fopen("vuaot_hot.txt", "w"))
						{
							std::vector<std::pair<uint64_t, size_t>> order;
							uint64_t all = 0;
							for(size_t n = 0; n < total.size(); n++) order.push_back({total[n], n}), all += total[n];
							std::sort(order.rbegin(), order.rend());
							for(size_t k = 0; (k < order.size()) && (k < 60) && order[k].first; k++)
							{
								size_t b = order[k].second;
								std::fprintf(file, "block %u: %.2f%% (member %04X, %u ARM)", static_cast<unsigned int>(b),
								             100.0 * order[k].first / all, program.blockMember[b], program.armInfo.blockInstructions[b]);
								//(ARM instructions by op, refs and fields named)
								std::map<std::string, uint32_t> ops;
								for(ValueId id : program.ir.blocks[b].insts)
								{
									const auto& inst = program.ir.insts[id];
									uint32_t arm = (id < program.armInfo.valueInstructions.size()) ? program.armInfo.valueInstructions[id] : 0;
									if(!arm) continue;
									std::string name = OpName(inst.op);
									if((inst.op == Op::LoadRef) || (inst.op == Op::StoreRef) || (inst.op == Op::StoreRefMasked))
									{
										const auto& ref = program.ir.insts[inst.a];
										name += (ref.op == Op::FieldRef) ? " " + FieldName(ref.offset) : " mem";
									}
									if((inst.op == Op::LoadField) || (inst.op == Op::StoreField)) name += " " + FieldName(inst.offset);
									ops[name] += arm;
								}
								std::vector<std::pair<uint32_t, std::string>> sorted;
								for(const auto& [name, arm] : ops) sorted.push_back({arm, name});
								std::sort(sorted.rbegin(), sorted.rend());
								for(size_t m = 0; (m < sorted.size()) && (m < 24); m++) std::fprintf(file, "; %s %u", sorted[m].second.c_str(), sorted[m].first);
								std::fprintf(file, "\n");
							}
							std::fclose(file);
						}
				}
			for(size_t n = 0; n < counts.size(); n++)
			{
				if(!counts[n]) continue;
				uint64_t inBlock = 0;
				for(ValueId id : program.ir.blocks[n].insts)
				{
					uint32_t arm = (id < program.armInfo.valueInstructions.size()) ? program.armInfo.valueInstructions[id] : 0;
					inBlock += arm;
					g_state.opDynamic[OpName(program.ir.insts[id].op)] += counts[n] * arm;
					{
						const auto& inst = program.ir.insts[id];
						if((inst.op == Op::LoadField) || (inst.op == Op::StoreField))
						{
							g_state.fieldDynamic[((inst.op == Op::LoadField) ? "ld " : "st ") + FieldName(inst.offset)] += counts[n] * arm;
							if(inst.op == Op::StoreField)
							{
								if(!program.storeReasonsDone)
								{
									program.storeReasons = StoreReasons(program.ir);
									program.storeReasonsDone = true;
								}
								g_state.storeWhy[program.storeReasons[id]] += counts[n] * arm;
								g_state.storeWhy[FieldName(inst.offset) + " <- " + program.storeReasons[id]] += counts[n] * arm;
							}
						}
					}
				}
				if(program.armInfo.blockInstructions[n] > inBlock)
					g_state.opDynamic["(block glue: moves, spills, epilogue)"] += counts[n] * (program.armInfo.blockInstructions[n] - inBlock);
			}
			//VU cycles (pipeTime: pairs and stalls; members' entry blocks may be gone after optimizing)
			uint64_t pairs = context.m_State.pipeTime - pipeBefore;
			program.armDynamic += dynamic;
			program.pairsRun += pairs;
			g_state.armDynamic += dynamic;
			g_state.pairsRun += pairs;
		}
		return ran ? 1 : 0;
	}

	//State observable exactness lets differ (as VuRec's lockstep verify): the MAC and sticky flag
	//pipelines and their mirrors, which VuRec's flag liveness leaves out where nothing reads them
	bool IsFlagInternal(size_t offset)
	{
		auto in = [&](size_t begin, size_t size) { return (offset >= begin) && (offset < begin + size); };
		return in(offsetof(MIPSSTATE, pipeMac), sizeof(MIPSSTATE::pipeMac)) || in(offsetof(MIPSSTATE, pipeSticky), sizeof(MIPSSTATE::pipeSticky)) ||
		       in(offsetof(MIPSSTATE, nCOP2MF), 4) || in(offsetof(MIPSSTATE, nCOP2SF), 4);
	}

	void Log(const char* format, ...) __attribute__((format(printf, 1, 2)));
	void Log(const char* format, ...)
	{
		char text[512];
		va_list args;
		va_start(args, format);
		std::vsnprintf(text, sizeof(text), format, args);
		va_end(args);
		g_state.log += text;
	}

	//A run stopped at a block boundary: a JR to code that is not a member yet (no exception) becomes a
	//member (a root) after a few runs stopped there, so jump tables and returns the static walk could
	//not see are learnt; the program is made again at its next start
	constexpr uint64_t LEARN_STOPS = 4;
	void NoteStop(PROGRAM& program, CMIPS& context)
	{
		uint32_t pc = context.m_State.nPC;
		uint32_t exception = context.m_State.nHasException & 0xFF;
		uint64_t count = ++program.stopPcs[(static_cast<uint64_t>(pc) << 8) | exception];
		if(exception || (count != LEARN_STOPS) || (program.roots.size() >= MAX_ROOTS) || (pc & 7) || (pc >= 0x10000)) return;
		//(nPC above 0x3FFF: Play's VU JIT leaves a JR's target unwrapped; the root keeps the full
		//value the JR exits compare, its member is made at pc & 0x3FFF with the full PC as constant)
		//(a member already, but not among the JR exits' targets: one now)
		if(std::find(program.roots.begin(), program.roots.end(), pc) != program.roots.end()) return;
		program.roots.push_back(pc);
		program.rebuild = true;
	}

	//Verify: the program's code on a copy of the state, then the JIT for real (its results kept)
	//Debugging a mismatch: the run again, the program (through the interpreter, member by member)
	//and the JIT (block by block), from the same start; the first member where the address or the
	//VI registers differ is logged. The context is left as it was (the JIT's end)
	void TraceMismatch(PROGRAM& program, CMIPS& context, const MIPSSTATE& before, const std::vector<uint8_t>& memoryBefore, uint8_t* memory,
	                   uint32_t memorySize)
	{
		struct STEP
		{
			uint32_t address;
			uint32_t vi[16];
		};
		MIPSSTATE end = context.m_State;
		std::vector<uint8_t> memoryEnd(memory, memory + memorySize);
		auto* kickLog = CVpu::g_kickLog;
		bool kickLogOnly = CVpu::g_kickLogOnly;
		std::vector<uint32_t> kicks;
		CVpu::g_kickLog = &kicks;
		CVpu::g_kickLogOnly = true;
		//The program
		std::vector<STEP> other;
		{
			context.m_State = before;
			std::memcpy(memory, memoryBefore.data(), memorySize);
			context.m_State.cycleQuota = PROGRAM_QUOTA;
			std::vector<BLOCK_TRACE> trace;
			g_blockTrace = &trace;
			Interpret(program.ir, context);
			g_blockTrace = nullptr;
			std::set<uint32_t> entries(program.memberEntry.begin(), program.memberEntry.end());
			uint32_t previous = ~0U, previousBlock = ~0U;
			for(const auto& e : trace)
			{
				uint32_t member = (e.block < program.blockMember.size()) ? program.blockMember[e.block] : ~0U;
				if(member == ~0U) continue;
				bool entry = entries.count(e.block) || (entries.count(e.block - 1) && (previousBlock != e.block - 1));
				if(((member != previous) || entry) && (other.empty() || (other.back().address != member)))
				{
					STEP step;
					step.address = member;
					std::memcpy(step.vi, e.vi, sizeof(step.vi));
					other.push_back(step);
				}
				previous = member;
				previousBlock = e.block;
			}
		}
		//The JIT, a block at a time
		std::vector<STEP> jit;
		{
			context.m_State = before;
			std::memcpy(memory, memoryBefore.data(), memorySize);
			for(int n = 0; n < 200000; n++)
			{
				STEP step;
				step.address = context.m_State.nPC;
				std::memcpy(step.vi, context.m_State.nCOP2VI, sizeof(step.vi));
				if(jit.empty() || (jit.back().address != step.address)) jit.push_back(step);
				context.m_executor->Execute(1);
				if(context.m_State.nHasException & ~MIPS_EXCEPTION_STATUS_QUOTADONE) break;
				context.m_State.nHasException = 0;
			}
		}
		CVpu::g_kickLog = kickLog;
		CVpu::g_kickLogOnly = kickLogOnly;
		context.m_State = end;
		std::memcpy(memory, memoryEnd.data(), memorySize);
		size_t count = std::min(other.size(), jit.size()), first = count;
		for(size_t n = 0; n < count; n++)
			if((other[n].address != jit[n].address) || std::memcmp(other[n].vi, jit[n].vi, sizeof(other[n].vi)))
			{
				first = n;
				break;
			}
		Log("  trace: program %" PRIuPTR " members, JIT %" PRIuPTR " blocks; first difference at %" PRIuPTR "\n", other.size(), jit.size(), first);
		size_t from = (first > 4) ? first - 4 : 0;
		for(size_t n = from; (n < first + 3) && (n < std::max(other.size(), jit.size())); n++)
		{
			char line[512];
			int len = std::snprintf(line, sizeof(line), "  %c%" PRIuPTR ": program %04X jit %04X", (n == first) ? '>' : ' ', n,
			                        (n < other.size()) ? other[n].address : 0xFFFF, (n < jit.size()) ? jit[n].address : 0xFFFF);
			for(int r = 1; (r < 16) && (len > 0) && (static_cast<size_t>(len) < sizeof(line)); r++)
			{
				uint32_t x = (n < other.size()) ? other[n].vi[r] : 0, y = (n < jit.size()) ? jit[n].vi[r] : 0;
				if(x != y) len += std::snprintf(line + len, sizeof(line) - len, " VI%d %X/%X", r, x, y);
			}
			Log("%s\n", line);
		}
	}

	bool Verify(CVpu& vpu, PROGRAM& program, uint32_t address)
	{
		auto& context = vpu.GetContext();
		uint8_t* memory = vpu.GetVuMemory();
		uint32_t memorySize = vpu.GetVuMemorySize();
		MIPSSTATE before = context.m_State;
		std::vector<uint8_t> memoryBefore(memory, memory + memorySize);
		std::vector<uint32_t> kicksOther, kicksJit;
		CVpu::g_kickLog = &kicksOther;
		CVpu::g_kickLogOnly = true;
		context.m_State.cycleQuota = PROGRAM_QUOTA;
		int ran = RunCode(program, context, true);
		if(ran && (context.m_State.nHasException != MIPS_EXCEPTION_VU_EBIT))
		{
			//Stopped at a block boundary (a JR out of the program, the quota): the JIT goes on from
			//there, as in run mode (its kicks logged too)
			program.stopped++;
			g_state.stopped++;
			NoteStop(program, context);
			context.m_State.nHasException &= ~MIPS_EXCEPTION_STATUS_QUOTADONE;
			for(int i = 0; (i < 100) && !context.m_State.nHasException; i++) context.m_executor->Execute(5000);
		}
		else if(ran)
		{
			program.ended++;
			g_state.ended++;
		}
		CVpu::g_kickLog = nullptr;
		CVpu::g_kickLogOnly = false;
		MIPSSTATE other = context.m_State;
		std::vector<uint8_t> memoryOther(memory, memory + memorySize);
		bool otherEnded = ran && (other.nHasException == MIPS_EXCEPTION_VU_EBIT);
		//The JIT from the same state, to the program's end
		context.m_State = before;
		std::memcpy(memory, memoryBefore.data(), memorySize);
		CVpu::g_kickLog = &kicksJit;
		bool jitEnded = false;
		for(int i = 0; i < 100; i++)
		{
			context.m_executor->Execute(5000);
			if(context.m_State.nHasException == MIPS_EXCEPTION_VU_EBIT)
			{
				jitEnded = true;
				break;
			}
			if(context.m_State.nHasException & ~MIPS_EXCEPTION_STATUS_QUOTADONE) break;
			context.m_State.nHasException = 0;
		}
		CVpu::g_kickLog = nullptr;
		if(!jitEnded)
		{
			//Not ended (or a D/T bit): the JIT goes on in the caller from nPC
			g_state.jitNotEnded++;
			context.m_State.nHasException &= ~MIPS_EXCEPTION_STATUS_QUOTADONE;
			return false;
		}
		g_state.verified++;
		std::vector<size_t> stateDiffs;
		auto a = reinterpret_cast<const uint8_t*>(&other);
		auto b = reinterpret_cast<const uint8_t*>(&context.m_State);
		for(size_t offset = 0; offset < offsetof(MIPSSTATE, tlbEntries); offset += 4)
		{
			if(std::memcmp(a + offset, b + offset, 4) == 0) continue;
			if((offset >= offsetof(MIPSSTATE, cycleQuota)) && (offset < offsetof(MIPSSTATE, cycleQuota) + sizeof(MIPSSTATE::cycleQuota))) continue;
			if(IsFlagInternal(offset)) continue;
			stateDiffs.push_back(offset);
		}
		size_t memoryDiffs = 0;
		uint32_t firstMemoryDiff = 0;
		for(uint32_t offset = 0; offset < memorySize; offset += 4)
		{
			if(std::memcmp(memoryOther.data() + offset, memory + offset, 4) == 0) continue;
			if(!memoryDiffs) firstMemoryDiff = offset;
			memoryDiffs++;
		}
		bool bad = !otherEnded || !stateDiffs.empty() || memoryDiffs || (kicksOther != kicksJit);
		if(bad)
		{
			program.mismatches++;
			g_state.mismatches++;
			if(g_state.logged++ < 40)
			{
				Log("MISMATCH program %04X (run %llu): ended %d/%d, kicks %" PRIuPTR "/%" PRIuPTR ", %" PRIuPTR " state words, %" PRIuPTR " memory words\n", program.entry,
				    static_cast<unsigned long long>(program.runs), otherEnded ? 1 : 0, 1, kicksOther.size(), kicksJit.size(), stateDiffs.size(), memoryDiffs);
				for(size_t n = 0; n < stateDiffs.size() && n < 12; n++)
				{
					uint32_t x, y, z;
					std::memcpy(&x, a + stateDiffs[n], 4);
					std::memcpy(&y, b + stateDiffs[n], 4);
					std::memcpy(&z, reinterpret_cast<const uint8_t*>(&before) + stateDiffs[n], 4);
					Log("  state+%" PRIuPTR " program %08X jit %08X (before %08X)\n", stateDiffs[n], x, y, z);
				}
				if(g_state.logged == 1) TraceMismatch(program, context, before, memoryBefore, memory, memorySize);
				if(memoryDiffs)
				{
					uint32_t x, y;
					std::memcpy(&x, memoryOther.data() + firstMemoryDiff, 4);
					std::memcpy(&y, memory + firstMemoryDiff, 4);
					Log("  memory qword %03X.%c program %08X jit %08X\n", firstMemoryDiff >> 4, "xyzw"[(firstMemoryDiff >> 2) & 3], x, y);
				}
			}
		}
		return true;
	}
}

std::string VuRec::g_programProgress;

bool VuRec::RunProgram(CVpu& vpu, uint32_t address)
{
	if(g_programMode == PROGRAM_MODE::OFF) return false;
	if(!g_programReport.empty())
	{
		//(here: the VU thread changes the state the report reads)
		static auto lastReport = std::chrono::steady_clock::now();
		auto now = std::chrono::steady_clock::now();
		if(now - lastReport > std::chrono::seconds(5))
		{
			lastReport = now;
			WriteProgramReport(g_programReport);
		}
	}
	auto& context = vpu.GetContext();
	g_state.runs++;
	if(context.m_State.nPC != (address & 0x3FFF)) return false; //(KnownEntryPc)
	if(context.m_State.nDelayedJumpAddr != MIPS_INVALID_PC) return false;
	if(context.m_State.savedNextBlockIntRegIdx != 0) return false; //(KnownProgramFields)
	if(g_programFlagScan && (context.m_State.pipeTime >= 0x40000000)) return false; //(FoldFlagScans)
	PROGRAM* program = Find(context, address);
	if(!program)
	{
		g_state.pendingRuns++;
		return false;
	}
	if(!program->ok || (g_programArm && !program->code))
	{
		g_state.refused++;
		g_state.refusedRuns[program->reason]++;
		return false;
	}
	program->runs++;
	if(g_programMode == PROGRAM_MODE::VERIFY) return Verify(vpu, *program, address);
	context.m_State.cycleQuota = PROGRAM_QUOTA;
	if(!RunCode(*program, context, !g_programArm))
	{
		program->bailed++;
		g_state.bailed++;
		return false;
	}
	if(context.m_State.nHasException == MIPS_EXCEPTION_VU_EBIT)
	{
		program->ended++;
		g_state.ended++;
		return true;
	}
	//Stopped at a block boundary with the JIT's state: the JIT goes on from nPC
	program->stopped++;
	g_state.stopped++;
	NoteStop(*program, context);
	context.m_State.nHasException &= ~MIPS_EXCEPTION_STATUS_QUOTADONE;
	return false;
}

std::string VuRec::ProgramSummary()
{
	std::ostringstream out;
	auto& s = g_state;
	out << "vuaot (" << (g_programArm ? "arm" : "interpreter") << (g_programMode == PROGRAM_MODE::VERIFY ? ", verify" : "") << "): " << s.runs
	    << " program starts, " << s.ended << " ended in program code, " << s.stopped << " stopped early, " << s.bailed << " bailed, " << s.refused
	    << " refused; " << s.compiles << " programs compiled (" << s.recompiles << " again after code changes, " << s.relearns << " with learnt JR targets; members " << s.memberHits << " reused, " << s.memberMisses << " made), "
	    << s.compileMs << " ms; " << s.pendingRuns << " starts while being made, " << s.discarded << " made for changed code\n";
	if(g_programKnownMasks) out << "  known masks: " << g_knownBranchesFolded.load() << " branches made jumps, " << g_knownStoresRemoved.load() << " stores of what a field held removed\n";
	if(g_programMacSink) out << "  MAC flag work moved to exits: " << g_macSinkStores.load() << " stores, " << g_macSinkDeadExits.load() << " exits without it, " << g_macSinkLiveExits.load() << " with it\n";
	if(g_programFlagScan) out << "  flag ring scans: " << g_flagScanCompares.load() << " slot time compares decided\n";
	out << "  persistent cache: " << s.cacheHits << " programs loaded, " << s.cacheStale << " stale, " << s.cacheStored << " stored, " << s.cacheUncacheable
	    << " not storable (a pointer it cannot relocate)\n";
	out << "  compile ms: members " << s.phaseMs[0] << ", stitch " << s.phaseMs[1] << ", optimize " << s.phaseMs[2] << ", schedule " << s.phaseMs[3]
	    << ", arm " << s.phaseMs[4] << "\n";
	if(g_programMode == PROGRAM_MODE::VERIFY)
		out << "  verify: " << s.verified << " compared, " << s.mismatches << " mismatches, " << s.jitNotEnded << " not ended in the JIT\n";
	if(s.pairsRun)
		out << "  arm (PC, from the IR blocks run): " << static_cast<double>(s.armDynamic) / static_cast<double>(s.pairsRun) << " instructions per VU cycle ("
		    << s.armDynamic << " instructions, " << s.pairsRun << " cycles)\n";
	for(const auto& [reason, count] : s.refusedRuns) out << "  refused runs, " << reason << ": " << count << "\n";
	if(s.pairsRun)
	{
		std::vector<std::pair<uint64_t, std::string>> ops;
		for(const auto& [name, count] : s.opDynamic) ops.push_back({count, name});
		std::sort(ops.rbegin(), ops.rend());
		out << "  ARM per VU cycle by IR op:";
		for(size_t n = 0; (n < ops.size()) && (n < 20); n++)
			out << " " << ops[n].second << " " << static_cast<double>(ops[n].first) / static_cast<double>(s.pairsRun) << ";";
		out << "\n";
	}
	if(s.pairsRun)
	{
		std::vector<std::pair<uint64_t, std::string>> fields;
		for(const auto& [name, count] : s.fieldDynamic) fields.push_back({count, name});
		std::sort(fields.rbegin(), fields.rend());
		{
			std::vector<std::pair<uint64_t, std::string>> why;
			for(const auto& [name, count] : s.storeWhy) why.push_back({count, name});
			std::sort(why.rbegin(), why.rend());
			out << "  field stores kept by:";
			for(size_t n = 0; (n < why.size()) && (n < 40); n++)
				out << " " << why[n].second << " " << static_cast<double>(why[n].first) / static_cast<double>(s.pairsRun) << ";";
			out << "\n";
		}
		out << "  ARM per VU cycle by field:";
		for(size_t n = 0; (n < fields.size()) && (n < 24); n++)
			out << " " << fields[n].second << " " << static_cast<double>(fields[n].first) / static_cast<double>(s.pairsRun) << ";";
		out << "\n";
	}
	std::vector<const PROGRAM*> sorted;
	//(a null slot: Find looked the entry up while its program is being made)
	for(const auto& [entry, program] : s.programs)
		if(program) sorted.push_back(program.get());
	std::sort(sorted.begin(), sorted.end(), [](const PROGRAM* x, const PROGRAM* y) { return x->runs > y->runs; });
	for(size_t n = 0; n < sorted.size() && n < 24; n++)
	{
		const auto& p = *sorted[n];
		char line[512];
		std::string status = p.ok ? (p.armError.empty() ? std::string("ok") : "ok (no ARM: " + p.armError + ")") : p.reason;
		std::snprintf(line, sizeof(line), "  %04X: %s, %llu runs (%llu ended, %llu stopped), %" PRIuPTR " blocks (%u JR), %" PRIuPTR " IR, %" PRIuPTR " ARM bytes, %.1f ms; %.1f ARM per pair, %llu mismatches\n", p.entry,
		              status.c_str(), static_cast<unsigned long long>(p.runs), static_cast<unsigned long long>(p.ended), static_cast<unsigned long long>(p.stopped), p.members.size(), p.dynamicExits, p.irInstructions, p.arm.size(), p.compileMs,
		              p.pairsRun ? static_cast<double>(p.armDynamic) / static_cast<double>(p.pairsRun) : 0.0, static_cast<unsigned long long>(p.mismatches));
		out << line;
		int shown = 0;
		for(const auto& [key, count] : p.stopPcs)
			if(shown++ < 6) out << "      stopped at " << std::hex << (key >> 8) << " exception " << (key & 0xFF) << std::dec << ": " << count << "\n";
		if(n < 3)
			for(const auto& m : p.members) out << "      member " << std::hex << m.begin << "-" << m.end << std::dec << "\n";
	}
	return out.str();
}

void VuRec::WriteProgramReport(const std::string& path)
{
	if(FILE* file = std::fopen(path.c_str(), "w"))
	{
		std::fputs(ProgramSummary().c_str(), file);
		std::fputs(g_state.log.c_str(), file);
		std::fclose(file);
	}
}
