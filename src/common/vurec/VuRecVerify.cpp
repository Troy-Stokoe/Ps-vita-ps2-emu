// VuRec verification harness and runtime (docs/VU_RECOMPILER.md).
//
// Every VU1 block execution goes through the executor's VU block hook. Depending on the mode:
//   VerifyInterp (PC)  the IR interpreter and the existing JIT run from the same state; compared
//   VerifyArm (Vita)   VuRec's ARM code and the existing JIT run from the same state; compared
//   RunArm (Vita)      VuRec's ARM code runs (blocks it does not handle stay with the JIT)
// When comparing, the JIT's results are kept.
#include "VuRecVerify.h"
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <set>
#include <sstream>
#include <unordered_map>
#include <map>
#include <vector>
#include "MIPS.h"
#include "MipsExecutor.h"
#include "MemoryFunction.h"
#include "ee/Vpu.h"
#include "ee/VuBasicBlock.h"
#include "VuRecCapture.h"
#include "VuRecInterp.h"
#include "VuRecOpt.h"
#include "VuRecArm.h"
#include "VuRecSched.h"
#include "VuRecRegion.h"
#include "VuRecFlags.h"
#include "VuRecSpec.h"

using namespace VuRec;

namespace
{
	struct ENTRY;

	//Several blocks as one function (VuRecRegion): entered at members[0]
	struct REGION
	{
		std::vector<ENTRY*> members;
		CFunction ir;
		std::vector<uint8_t> arm;
		ARM_INFO info;
		bool armOk = false;
		std::unique_ptr<CMemoryFunction> code;
	};

	struct ENTRY
	{
		bool ok = false; //captured (and optimized)
		CFunction function;
		CFunction raw;          //as captured (for regions)
		CBasicBlock* block = nullptr;
		std::unique_ptr<REGION> region;
		bool regionTried = false;
		bool stale = false;
		bool macRead = true;   //its MAC flags may be read after it (VuRecFlags)
		bool macSkipped = false, stickySkipped = false; //compiled without that flag work
		bool recheck = false;  //micro code it depends on changed: checked at its next dispatch
		bool statusReader = true; //a status reader was in micro memory when it was captured
		std::vector<CODE_RANGE> macRanges; //its microcode range was cleared since the executor last dispatched it
		std::unique_ptr<CFunction> reference; //debug (VUREC_DEBUG_PROMOTE): optimized without field promotion
		int promoteLogged = 0;
		int debugSame = -1; //debug: the last execution's promoted/reference comparison (-1: none)
		size_t original = 0, optimized = 0; //IR instructions
		std::vector<uint32_t> opCounts;    //per Op, in the optimized function
		uint64_t executions = 0;
		int64_t armNs = 0, jitNs = 0; //verify (arm): time of each, executions without kicks
		uint64_t timed = 0;
		std::string captured; //Dump() before optimizing (PC only)
		bool armOk = false;
		std::vector<uint8_t> arm;
		ARM_INFO armInfo;
		std::unique_ptr<CMemoryFunction> armFunction; //Vita: the code, executable
		uint32_t pairs = 0;
		std::map<uint32_t, uint64_t> successors; //verify: next nPC when the block continued
		uint64_t exits = 0;                       //verify: executions ending with an exception (quota, E bit)
	};

	struct VERIFY
	{
		MODE mode = MODE::VERIFY_INTERP;
		CMIPS* context = nullptr;
		uint32_t memSize = 0;
		FILE* log = nullptr;
		std::string directory; //for the summary and dumps ("" or ending with '/')
		std::unordered_map<const CBasicBlock*, std::unique_ptr<ENTRY>> entries;
		std::unordered_map<uint32_t, ENTRY*> byAddress; //the latest entry for a start address
		int64_t runNs = 0;      //run mode: time in VuRec's code (chains included), clock included
		uint64_t runCalls = 0;
		uint64_t macDeadExecutions = 0, noStatusExecutions = 0, recompiles = 0;
		MIPSSTATE shadow, realAfter; //lockstep: VuRec's state, the real one after the last block
		bool shadowValid = false;
		bool statusReaderUnknown = true; //scan micro memory again (it changed)
		bool statusReaderPresent = true;
		ENTRY* previous = nullptr;      //run modes: the block dispatched last (successor profile)
		bool previousContinued = false; //and it left with no exception
		uint64_t regionsBuilt = 0, regionExecutions = 0, regionsDropped = 0, clears = 0;
		uint64_t regionSlotLoads = 0, regionIrInsts = 0; //pending FMAC write slot loads left in regions (stall checks), IR size
		std::map<std::string, uint64_t> unsupported;
		std::map<std::string, uint64_t> armRefused;
		uint64_t armExecutions = 0, armWeighted = 0, armSpilledBlocks = 0, armBytes = 0;
		uint64_t executions = 0, verified = 0, notConverted = 0, mismatches = 0, mismatchBlocks = 0, ran = 0, bailed = 0;
		uint64_t pairs = 0; //VU pairs of the executions converted
		bool optimize = false;
		OPT_STATS optStats;
		SCHED_STATS schedStats;
		uint64_t weightedOriginal = 0, weightedOptimized = 0; //IR instructions times executions
		std::map<uint32_t, uint64_t> mismatchByBlock;
		std::vector<uint64_t> opWeighted = std::vector<uint64_t>(static_cast<size_t>(Op::Bail) + 1, 0);
		uint64_t nextSummary = 1 << 14;
		std::vector<uint8_t> memoryBefore, memoryOther;
		std::vector<uint64_t> blockCounts;
		std::set<const CBasicBlock*> benchQueue; //bench mode: blocks to bench at their next execution
		uint64_t armDynamic = 0; //PC: ARM instructions the executions would have run
		uint64_t pairsRun = 0;   //PC: VU pairs run (loop blocks: per iteration)
		int64_t armNs = 0, jitNs = 0, clockNs = 0;
		uint64_t timedAll = 0;
		std::set<std::pair<uint32_t, uint32_t>> flagReaders; //(address, lower opcode) of FM*/FS*/FC* in VU1 micro memory, any time a block was compiled
		std::vector<uint64_t> opRun = std::vector<uint64_t>(static_cast<size_t>(Op::Bail) + 1, 0); //IR run, by op
		std::vector<uint64_t> armRunByOp = std::vector<uint64_t>(static_cast<size_t>(Op::Bail) + 1, 0); //ARM run, by IR op
	};

	VERIFY g_verify;
}

uint32_t VuRec::g_scheduleMaxLive = 6; //measured best on the Vita (0, 6, 10)
uint32_t VuRec::g_scheduleMaxLiveScalars = 6; //core register values alive before the scheduler holds back nodes adding one (0: no limit)
bool VuRec::g_vu1PromoteStraight = false; //fields as SSA values in VU1 blocks without a loop too (vurec_promote_straight)
bool VuRec::g_wrapTest = false;
bool VuRec::g_chaining = true;
bool VuRec::g_regions = true;
bool VuRec::g_macLiveness = true;
bool VuRec::g_stickyDead = true; //on since 30 Nov (user): SH2 VU1 301 to 272 ms; inexact only if a later upload reads sticky bits set while no status reader was loaded
bool VuRec::g_stickySegments = true;
bool VuRec::g_lockstep = false;
bool VuRec::g_timeRuns = false;
uint32_t VuRec::g_trainExecutions = 100000;

namespace
{

	bool UsesArm()
	{
		return g_verify.mode != MODE::VERIFY_INTERP;
	}

	//Names of the MIPSSTATE fields a VU block uses, for the log
	struct FIELD
	{
		const char* name;
		size_t offset;
		size_t size;
	};

#define VR_FIELD(name, member) {name, offsetof(MIPSSTATE, member), sizeof(MIPSSTATE::member)}
	const FIELD g_fields[] = {
	    VR_FIELD("nPC", nPC),
	    VR_FIELD("nDelayedJumpAddr", nDelayedJumpAddr),
	    VR_FIELD("nHasException", nHasException),
	    VR_FIELD("cycleQuota", cycleQuota),
	    VR_FIELD("VF", nCOP2),
	    VR_FIELD("ACC", nCOP2A),
	    VR_FIELD("VF_PreUp", nCOP2VF_PreUp),
	    VR_FIELD("VF_UpRes", nCOP2VF_UpRes),
	    VR_FIELD("Q", nCOP2Q),
	    VR_FIELD("I", nCOP2I),
	    VR_FIELD("P", nCOP2P),
	    VR_FIELD("R", nCOP2R),
	    VR_FIELD("CF", nCOP2CF),
	    VR_FIELD("MF", nCOP2MF),
	    VR_FIELD("SF", nCOP2SF),
	    VR_FIELD("DF", nCOP2DF),
	    VR_FIELD("T", nCOP2T),
	    VR_FIELD("VI", nCOP2VI),
	    VR_FIELD("pipeQ", pipeQ),
	    VR_FIELD("pipeP", pipeP),
	    VR_FIELD("pipeMac", pipeMac),
	    VR_FIELD("pipeSticky", pipeSticky),
	    VR_FIELD("pipeClip", pipeClip),
	    VR_FIELD("pipeFmacWrite", pipeFmacWrite),
	    VR_FIELD("pipeTime", pipeTime),
	    VR_FIELD("savedIntReg", savedIntReg),
	    VR_FIELD("savedIntRegTemp", savedIntRegTemp),
	    VR_FIELD("savedNextBlockIntRegIdx", savedNextBlockIntRegIdx),
	    VR_FIELD("savedNextBlockIntRegVal", savedNextBlockIntRegVal),
	    VR_FIELD("savedNextBlockIntRegValTemp", savedNextBlockIntRegValTemp),
	    VR_FIELD("xgkickAddress", xgkickAddress),
	};
#undef VR_FIELD

	std::string FieldAt(size_t offset)
	{
		for(const auto& field : g_fields)
		{
			if((offset >= field.offset) && (offset < field.offset + field.size))
			{
				std::ostringstream text;
				text << field.name;
				if(offset != field.offset) text << "+" << (offset - field.offset);
				return text.str();
			}
		}
		return "state+" + std::to_string(offset);
	}

	//The flag readers in VU1 micro memory now (an immediate after an I bit read as an instruction
	//too: more, never fewer)
	//Chaining table (VuRecArm.h): the chain entry of the blocks dispatched, by address
	alignas(64) uint32_t g_chainTable[CHAIN_SLOTS];

	void ScanFlagReaders()
	{
		auto map = g_verify.context->m_pMemoryMap;
		for(uint32_t address = 0; address < 0x4000; address += 8)
		{
			uint32_t lower = map->GetInstruction(address);
			uint32_t op = lower >> 25;
			if((op >= 0x10) && (op <= 0x1C)) g_verify.flagReaders.insert({address, op});
		}
	}

	void CompileEntry(ENTRY* entry, CBasicBlock* block)
	{
		auto vuBlock = static_cast<CVuBasicBlock*>(block);
		std::string error;
		//Observable exactness (VuRecFlags): flag work nothing can see is not done
		entry->macRanges.clear();
		entry->macRead = MacFlagsReadAfter(*g_verify.context, block->GetEndAddress(), entry->macRanges);
		if(g_verify.statusReaderUnknown)
		{
			g_verify.statusReaderPresent = AnyStatusReader(*g_verify.context, 0x4000);
			g_verify.statusReaderUnknown = false;
		}
		entry->statusReader = g_verify.statusReaderPresent;
		entry->macSkipped = g_macLiveness && !entry->macRead;
		entry->stickySkipped = g_stickyDead && !entry->statusReader;
		CVuBasicBlock::g_flagsDeadOutside = entry->macSkipped;
		CVuBasicBlock::g_skipSticky = entry->stickySkipped;
		CVuBasicBlock::g_stickySegments = g_stickySegments;
		entry->ok = CaptureBlock(*vuBlock, entry->function, error);
		CVuBasicBlock::g_flagsDeadOutside = false;
		CVuBasicBlock::g_skipSticky = false;
		CVuBasicBlock::g_stickySegments = false;
		if(!entry->ok)
		{
			g_verify.unsupported[error]++;
			return;
		}
		ScanFlagReaders();
		entry->pairs = (entry->function.end - entry->function.begin) / 8 + 1;
		entry->original = CountInstructions(entry->function);
		entry->raw = entry->function;
		entry->block = block;
		g_verify.byAddress[entry->function.begin] = entry;
		if(const char* dump = std::getenv("VUREC_DUMP_BLOCK"))
			if((std::strtoul(dump, nullptr, 16) == entry->function.begin) && (!std::getenv("VUREC_DUMP_END") || (std::strtoul(std::getenv("VUREC_DUMP_END"), nullptr, 16) == entry->function.end)))
				if(FILE* file = std::fopen("vurec_dump_block.txt", "w"))
				{
					std::fputs(Dump(entry->function).c_str(), file);
					std::fclose(file);
				}
		if(g_verify.mode == MODE::VERIFY_INTERP) entry->captured = Dump(entry->function);
		if(std::getenv("VUREC_DEBUG_PROMOTE") && (g_verify.optimize || UsesArm()))
		{
			entry->reference = std::make_unique<CFunction>(entry->function);
			OPT_STATS ignored;
			g_promoteFields = false;
			Optimize(*entry->reference, ignored);
			g_promoteFields = true;
		}
		if(const char* straight = std::getenv("VUREC_PROMOTE_STRAIGHT")) g_vu1PromoteStraight = std::atoi(straight) != 0;
		g_promoteStraight = g_vu1PromoteStraight;
		if(g_verify.optimize || UsesArm()) Optimize(entry->function, g_verify.optStats);
		g_promoteStraight = false;
		if(std::getenv("VUREC_CHECK_SSA"))
		{
			auto problems = CheckSsa(entry->function);
			if(!problems.empty() && g_verify.log)
				std::fprintf(g_verify.log, "SSA %04X-%04X:\n%s", entry->function.begin, entry->function.end, problems.substr(0, 2000).c_str());
		}
		if(const char* gpr = std::getenv("VUREC_SCHED_GPR")) g_scheduleMaxLiveScalars = static_cast<uint32_t>(std::atoi(gpr));
		if(const char* pin = std::getenv("VUREC_PIN")) g_pinPointer = std::atoi(pin) != 0;
		if(const char* next = std::getenv("VUREC_SPILL_NEXT")) g_spillNextUse = std::atoi(next) != 0;
		if(const char* hints = std::getenv("VUREC_PHI_HINTS")) g_phiHints = std::atoi(hints) != 0;
		if(const char* split = std::getenv("VUREC_SPLIT_VSTORE")) g_splitConstVectorStores = std::atoi(split) != 0;
		if(const char* pc = std::getenv("VUREC_PHI_CONST")) g_phiConstFold = std::atoi(pc) != 0;
		if(const char* fm = std::getenv("VUREC_FINITE_MORE")) g_finiteMore = std::atoi(fm) != 0;
		if(const char* cl = std::getenv("VUREC_CLAMP_LANE")) g_clampBeforeLane = std::atoi(cl) != 0;
		if((g_verify.optimize || UsesArm()) && g_scheduleMaxLive) Schedule(entry->function, g_verify.schedStats, g_scheduleMaxLive);
		entry->optimized = CountInstructions(entry->function);
		entry->armOk = CompileArm(entry->function, entry->arm, error, &entry->armInfo, (g_verify.mode == MODE::RUN_ARM) && g_chaining ? g_chainTable : nullptr);
		if(!entry->armOk && (g_verify.mode == MODE::RUN_ARM) && g_chaining)
			entry->armOk = CompileArm(entry->function, entry->arm, error, &entry->armInfo, nullptr); //not chainable: on its own
		if(!entry->armOk) g_verify.armRefused[error]++;
		else
		{
			if(entry->armInfo.gprSpilled || entry->armInfo.qSpilled) g_verify.armSpilledBlocks++;
			g_verify.armBytes += entry->arm.size();
			if(UsesArm()) entry->armFunction = std::make_unique<CMemoryFunction>(entry->arm.data(), entry->arm.size());
		}
		if(const char* dump = std::getenv("VUREC_DUMP_BLOCK"))
		{
			if(entry->armOk && (std::strtoul(dump, nullptr, 16) == entry->function.begin))
				if(FILE* file = std::fopen("vurec_dump_block.bin", "wb"))
				{
					std::fwrite(entry->arm.data(), 1, entry->arm.size(), file);
					std::fclose(file);
				}
		}
		entry->opCounts.assign(static_cast<size_t>(Op::Bail) + 1, 0);
		for(const auto& b : entry->function.blocks)
			for(ValueId id : b.insts) entry->opCounts[static_cast<size_t>(entry->function.insts[id].op)]++;
	}

	ENTRY& EntryFor(CBasicBlock* block)
	{
		auto& entry = g_verify.entries[block];
		if(entry) return *entry;
		entry = std::make_unique<ENTRY>();
		CompileEntry(entry.get(), block);
		return *entry;
	}

	//Its flag assumptions no longer hold (the micro code it looked at changed): compiled again,
	//the regions using it dropped (built again later)
	void Recompile(ENTRY& entry, CBasicBlock* block)
	{
		g_verify.recompiles++;
		g_chainTable[(entry.function.begin >> 3) & (CHAIN_SLOTS - 1)] = 0;
		for(auto& [b, e] : g_verify.entries)
		{
			if(!e->region) continue;
			bool member = false;
			for(const ENTRY* m : e->region->members)
				if(m == &entry) member = true;
			if(!member) continue;
			g_chainTable[(e->function.begin >> 3) & (CHAIN_SLOTS - 1)] = 0;
			e->region.reset();
			e->regionTried = false;
		}
		entry.region.reset();
		entry.regionTried = false;
		entry.function = CFunction();
		entry.raw = CFunction();
		entry.ok = false;
		entry.armOk = false;
		entry.arm.clear();
		entry.armInfo = ARM_INFO();
		entry.armFunction.reset();
		CompileEntry(&entry, block);
	}

	void WriteSummaryFile()
	{
		if(FILE* file = std::fopen((g_verify.directory + "vurec_summary.txt").c_str(), "w"))
		{
			std::fputs(VerifySummary().c_str(), file);
			std::fclose(file);
		}
	}

	void LogMismatch(CBasicBlock* block, ENTRY& entry, const MIPSSTATE& before, const MIPSSTATE& other, const uint8_t* memoryOther,
	                 const std::vector<size_t>& stateDiffs, const std::vector<size_t>& memoryDiffs, size_t kicksOther, size_t kicksJit,
	                 uint64_t count)
	{
		const char* name = UsesArm() ? "arm" : "ir";
		auto memory = reinterpret_cast<const uint8_t*>(g_verify.context->m_vuMem);
		auto a = reinterpret_cast<const uint8_t*>(&other);
		auto b = reinterpret_cast<const uint8_t*>(&g_verify.context->m_State);
		std::fprintf(g_verify.log, "MISMATCH block %04X-%04X (execution %llu of it), debug %d\n", block->GetBeginAddress(), block->GetEndAddress(),
		             static_cast<unsigned long long>(count), entry.debugSame);
		for(size_t n = 0; n < stateDiffs.size() && n < 24; n++)
		{
			size_t offset = stateDiffs[n];
			uint32_t mine, jit, was;
			std::memcpy(&mine, a + offset, 4);
			std::memcpy(&jit, b + offset, 4);
			std::memcpy(&was, reinterpret_cast<const uint8_t*>(&before) + offset, 4);
			std::fprintf(g_verify.log, "  %-28s %s %08X jit %08X (before %08X)\n", FieldAt(offset).c_str(), name, mine, jit, was);
		}
		for(size_t n = 0; n < memoryDiffs.size() && n < 8; n++)
		{
			size_t offset = memoryDiffs[n];
			uint32_t mine, jit;
			std::memcpy(&mine, memoryOther + offset, 4);
			std::memcpy(&jit, memory + offset, 4);
			std::fprintf(g_verify.log, "  vumem+%04zX %s %08X jit %08X\n", offset, name, mine, jit);
		}
		if(kicksOther != kicksJit) std::fprintf(g_verify.log, "  kicks: %s %zu, jit %zu\n", name, kicksOther, kicksJit);
		if(count == 1)
		{
			std::fputs(Dump(entry.function).c_str(), g_verify.log);
			if(UsesArm())
			{
				//The code as words, for objdump on the PC (tools: xxd -r -p, then objdump -b binary -marm)
				std::fputs("ARM CODE\n", g_verify.log);
				for(size_t n = 0; n + 4 <= entry.arm.size(); n += 4)
				{
					uint32_t word;
					std::memcpy(&word, entry.arm.data() + n, 4);
					std::fprintf(g_verify.log, "%08X%c", word, ((n / 4) % 8 == 7) ? '\n' : ' ');
				}
				std::fputs("\nEND ARM CODE\n", g_verify.log);
			}
		}
		std::fflush(g_verify.log);
	}

	//Chaining: the code of the blocks the executor dispatched, by address (VuRecArm.h)
	//(g_chainTable: declared before EntryFor)
	struct CHAIN_RANGE
	{
		uint32_t begin = 0, end = 0;
	};
	CHAIN_RANGE g_chainRanges[CHAIN_SLOTS];

	void Register(CBasicBlock* block, const CMemoryFunction& function, const ARM_INFO& info)
	{
		if(!info.chainEntry) return;
		uint32_t slot = (block->GetBeginAddress() >> 3) & (CHAIN_SLOTS - 1);
		auto code = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(function.GetCode())) + info.chainEntry;
		if(g_chainTable[slot] == code) return;
		g_chainTable[slot] = code;
		g_chainRanges[slot] = {block->GetBeginAddress(), block->GetEndAddress()};
	}

	//Play cleared VU blocks: no chain may reach them any more
	void BlocksCleared(CMIPS& context, uint32_t start, uint32_t end, bool reset)
	{
		if(&context != g_verify.context) return;
		g_verify.clears++;
		for(uint32_t slot = 0; slot < CHAIN_SLOTS; slot++)
		{
			if(!g_chainTable[slot]) continue;
			const auto& r = g_chainRanges[slot];
			if(reset || ((r.begin < end) && (start <= r.end))) g_chainTable[slot] = 0;
		}
		//Blocks in the range: stale until the executor dispatches them again (that block, the
		//same code, is then what runs there: Play keeps blocks by content). A region runs only
		//while no member is stale; its entry's slot goes so that it is checked again
		for(auto& [b, e] : g_verify.entries)
			if((e->function.begin < end) && (start <= e->function.end)) e->stale = true;
		//Blocks whose flag assumptions read that code: checked again at their next dispatch
		g_verify.statusReaderUnknown = true;
		for(auto& [b, e] : g_verify.entries)
		{
			bool depends = e->stickySkipped;
			for(const auto& r : e->macRanges)
				if(e->macSkipped && (r.begin < end) && (start < r.end)) depends = true;
			if(!depends) continue;
			e->recheck = true;
			g_chainTable[(e->function.begin >> 3) & (CHAIN_SLOTS - 1)] = 0;
			for(auto& [b2, e2] : g_verify.entries)
				if(e2->region)
					for(const ENTRY* m : e2->region->members)
						if(m == e.get()) g_chainTable[(e2->function.begin >> 3) & (CHAIN_SLOTS - 1)] = 0;
		}
		for(auto& [b, e] : g_verify.entries)
		{
			if(!e->region) continue;
			bool hit = false;
			for(const ENTRY* m : e->region->members)
				if(m->stale) hit = true;
			if(!hit) continue;
			g_verify.regionsDropped++;
			g_chainTable[(e->function.begin >> 3) & (CHAIN_SLOTS - 1)] = 0;
		}
		//Reset: the blocks are freed (their addresses may come back as other blocks)
		if(reset)
		{
			g_verify.entries.clear();
			g_verify.byAddress.clear();
		}
	}

	//State that observable exactness lets differ: the MAC and sticky flag pipelines and their
	//mirrors (any value a program reads through them shows in VI, VF or nPC)
	bool IsFlagInternal(size_t offset)
	{
		auto in = [&](size_t begin, size_t size) { return (offset >= begin) && (offset < begin + size); };
		return in(offsetof(MIPSSTATE, pipeMac), sizeof(MIPSSTATE::pipeMac)) || in(offsetof(MIPSSTATE, pipeSticky), sizeof(MIPSSTATE::pipeSticky)) ||
		       in(offsetof(MIPSSTATE, nCOP2MF), 4) || in(offsetof(MIPSSTATE, nCOP2SF), 4);
	}

	//The ARM code: 1 when it ran, 0 when it bailed out (nothing written)
	int CallCode(const CMemoryFunction& function, CMIPS& context)
	{
		return reinterpret_cast<int (*)(void*)>(function.GetCode())(&context);
	}

	//---- Bench (vurec=3): device cost of the parts of the code ----------------------------------

	//The function with some work taken out (timing only: never run for real)
	CFunction Variant(const CFunction& source, const char* what)
	{
		CFunction f = source;
		std::vector<ValueId> replace(f.insts.size());
		for(ValueId id = 0; id < replace.size(); id++) replace[id] = id;
		std::string w = what;
		for(auto& block : f.blocks)
		{
			for(ValueId id : block.insts)
			{
				auto& i = f.insts[id];
				auto toZero = [&]() {
					i.op = Op::Const;
					i.type = Type::I32;
					i.cst[0] = i.cst[1] = i.cst[2] = i.cst[3] = 0;
					i.a = i.b = i.c = 0;
				};
				bool all = w == "all";
				if((all || (w == "noflags")) && ((i.op == Op::MdMakeSz) || (i.op == Op::MdMakeSzAcc) || (i.op == Op::MdMakeClip))) toZero();
				else if((all || (w == "noflags")) && (i.op == Op::MdAccumSz)) replace[id] = i.a;
				else if((w == "noaccum") && (i.op == Op::MdAccumSz)) replace[id] = i.a;
				else if((w == "noaccum") && (i.op == Op::MdMakeSzAcc)) toZero();
				else if((w == "nomakesz") && (i.op == Op::MdMakeSz)) toZero();
				else if((w == "noclip") && (i.op == Op::MdMakeClip)) toZero();
				else if((all || (w == "noclamp")) && (i.op == Op::MdClampS)) replace[id] = i.a;
				else if((all || (w == "novstore")) && (i.op == Op::StoreField) && (f.insts[i.a].type == Type::V128)) i.op = Op::Nop;
				else if((all || (w == "noring")) && ((i.op == Op::StoreRef) || (i.op == Op::LoadRef)) && (f.insts[i.a].op == Op::FieldRef))
				{
					if(i.op == Op::StoreRef) i.op = Op::Nop;
					else toZero();
				}
				else if((all || (w == "nodiv")) && ((i.op == Op::MdDivS) || (i.op == Op::FpDiv) || (i.op == Op::FpRsqrt) || (i.op == Op::FpSqrt) || (i.op == Op::FpRcp)))
					replace[id] = i.a;
			}
		}
		auto resolve = [&](ValueId v) {
			while(replace[v] != v) v = replace[v];
			return v;
		};
		for(auto& i : f.insts)
		{
			i.a = resolve(i.a);
			i.b = resolve(i.b);
			i.c = resolve(i.c);
			for(auto& arg : i.args) arg = resolve(arg);
		}
		for(auto& block : f.blocks)
		{
			std::vector<ValueId> kept;
			for(ValueId id : block.insts)
				if((f.insts[id].op != Op::Nop) && (resolve(id) == id)) kept.push_back(id);
			block.insts.swap(kept);
		}
		OPT_STATS stats;
		Optimize(f, stats);
		return f;
	}

	void Bench(CMIPS& context, CBasicBlock* block, ENTRY& entry)
	{
		constexpr int runs = 300;
		auto memory = reinterpret_cast<uint8_t*>(context.m_vuMem);
		MIPSSTATE snapshot = context.m_State;
		std::vector<uint8_t> memorySnapshot(memory, memory + g_verify.memSize);
		size_t stateBytes = offsetof(MIPSSTATE, tlbEntries);
		std::vector<uint32_t> kicks;
		CVpu::g_kickLog = &kicks;
		CVpu::g_kickLogOnly = true;
		auto restore = [&]() { std::memcpy(&context.m_State, &snapshot, stateBytes); };
		auto timeRuns = [&](auto&& run) {
			auto start = std::chrono::steady_clock::now();
			for(int n = 0; n < runs; n++)
			{
				restore();
				run();
				kicks.clear();
			}
			return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
		};
		int64_t restoreNs = timeRuns([]() {});
		auto perRun = [&](int64_t ns) { return (ns - restoreNs) / 1000.0 / runs; };
		double jit = perRun(timeRuns([&]() { block->Execute(); }));
		double arm = perRun(timeRuns([&]() { CallCode(*entry.armFunction, context); }));
		std::ostringstream line;
		char head[160];
		std::snprintf(head, sizeof(head), "%04X-%04X (%u pairs, executed %llu times): jit %.2f us, arm %.2f us (%.2f)", entry.function.begin,
		              entry.function.end, entry.pairs, static_cast<unsigned long long>(entry.executions), jit, arm, arm / jit);
		line << head;
		for(const char* what : {"noflags", "noaccum", "nomakesz", "noclip", "noclamp", "novstore", "noring", "nodiv", "all"})
		{
			CFunction f = Variant(entry.function, what);
			if(g_scheduleMaxLive)
			{
				SCHED_STATS stats;
				Schedule(f, stats, g_scheduleMaxLive);
			}
			std::vector<uint8_t> code;
			std::string error;
			if(!CompileArm(f, code, error))
			{
				line << "; " << what << " not compiled (" << error << ")";
				continue;
			}
			CMemoryFunction function(code.data(), code.size());
			double t = perRun(timeRuns([&]() { CallCode(function, context); }));
			char part[96];
			std::snprintf(part, sizeof(part), "; %s %.2f (-%.0f%%)", what, t, 100.0 * (arm - t) / arm);
			line << part;
		}
		line << "\n";
		CVpu::g_kickLog = nullptr;
		CVpu::g_kickLogOnly = false;
		context.m_State = snapshot;
		std::memcpy(memory, memorySnapshot.data(), g_verify.memSize);
		if(FILE* file = std::fopen((g_verify.directory + "vurec_bench.txt").c_str(), "a"))
		{
			std::fputs(line.str().c_str(), file);
			std::fclose(file);
		}
	}

	//A loop of blocks entered at this one (VuRecRegion), when its members are known
	void BuildRegion(ENTRY& entry)
	{
		entry.regionTried = true;
		if(!g_regions || !entry.ok) return;
		std::vector<ENTRY*> members = {&entry};
		bool loops = false;
		for(size_t n = 0; (n < members.size()) && (members.size() < 4); n++)
		{
			bool complete = false;
			std::vector<uint32_t> nexts = StaticSuccessors(members[n]->function, complete);
			uint64_t total = members[n]->exits;
			for(const auto& [pc, count] : members[n]->successors) total += count;
			for(const auto& [pc, count] : members[n]->successors)
				if((count * 100 >= total) && (std::find(nexts.begin(), nexts.end(), pc) == nexts.end())) nexts.push_back(pc);
			for(uint32_t next : nexts)
			{
				if(next == (entry.function.begin & 0x3FFF)) loops = true;
				auto found = g_verify.byAddress.find(next);
				if(found == g_verify.byAddress.end() || !found->second->ok) continue;
				if(std::find(members.begin(), members.end(), found->second) != members.end()) continue;
				if(members.size() < 4) members.push_back(found->second);
			}
		}
		if(!loops || (members.size() < 2)) return;
		std::vector<const CFunction*> raws;
		for(const ENTRY* m : members) raws.push_back(&m->raw);
		auto region = std::make_unique<REGION>();
		region->members = members;
		region->ir = StitchRegion(raws);
		Optimize(region->ir, g_verify.optStats);
		for(const auto& b : region->ir.blocks)
			for(ValueId id : b.insts)
			{
				const auto& i = region->ir.insts[id];
				g_verify.regionIrInsts++;
				if((i.op == Op::LoadField) && (i.offset >= offsetof(MIPSSTATE, pipeFmacWrite)) && (i.offset < offsetof(MIPSSTATE, pipeFmacWrite) + 48)) g_verify.regionSlotLoads++;
			}
		if(g_scheduleMaxLive) Schedule(region->ir, g_verify.schedStats, g_scheduleMaxLive);
		if(const char* dump = std::getenv("VUREC_DUMP_REGION"))
			if(!std::strcmp(dump, "all") || (std::strtoul(dump, nullptr, 16) == entry.function.begin))
				if(FILE* file = std::fopen(!std::strcmp(dump, "all") ? ("vurec_region_" + std::to_string(entry.function.begin) + ".txt").c_str() : "vurec_dump_region.txt", "w"))
				{
					std::fputs(Dump(region->ir).c_str(), file);
					std::fclose(file);
				}
		std::string error;
		const uint32_t* table = ((g_verify.mode == MODE::RUN_ARM) && g_chaining) ? g_chainTable : nullptr;
		region->armOk = CompileArm(region->ir, region->arm, error, &region->info, table);
		if(!region->armOk && table) region->armOk = CompileArm(region->ir, region->arm, error, &region->info, nullptr);
		if(region->armOk && UsesArm()) region->code = std::make_unique<CMemoryFunction>(region->arm.data(), region->arm.size());
		if(!region->armOk) g_verify.armRefused["region: " + error]++;
		g_verify.regionsBuilt++;
		entry.region = std::move(region);
	}

	//The JIT running what a region runs: block after block while each continues to a member
	void RunJitSequence(ENTRY& entry, CMIPS& context)
	{
		ENTRY* current = &entry;
		while(true)
		{
			current->block->Execute();
			if(context.m_State.nHasException) return;
			uint32_t next = context.m_State.nPC & 0x3FFF;
			ENTRY* found = nullptr;
			for(ENTRY* m : entry.region->members)
				if((m->function.begin & 0x3FFF) == next) found = m;
			if(!found) return;
			current = found;
		}
	}

	//VUGPU_PROBE=<hex address>: at each dispatch of the block at that address, the VU state words that
	//changed since the previous dispatch (when it came within a few blocks: the next loop iteration),
	//with how (constant delta or not), and the blocks run in between (the paths)
	struct PROBE
	{
		uint32_t address = ~0U;
		bool init = false;
		bool havePrevious = false;
		uint64_t previousExecution = 0;
		MIPSSTATE previous;
		std::vector<uint32_t> path;
		std::map<std::vector<uint32_t>, uint64_t> paths;
		struct WORD
		{
			uint64_t changed = 0, sameDelta = 0;
			uint32_t delta = 0;
		};
		std::vector<WORD> words;
		uint64_t pairs = 0, entries = 0;
	} g_probe;

	std::string ProbeFieldName(size_t offset)
	{
		std::ostringstream o;
#define PF(f, size) if((offset >= offsetof(MIPSSTATE, f)) && (offset < offsetof(MIPSSTATE, f) + (size))) { o << #f << "+" << (offset - offsetof(MIPSSTATE, f)); return o.str(); }
		PF(nPC, 16) PF(nCOP2, sizeof(uint128) * 33) PF(nCOP2A, 16) PF(nCOP2VF_PreUp, 16) PF(nCOP2VF_UpRes, 16) PF(nCOP2Q, 36) PF(nCOP2VI, 64)
		PF(pipeQ, 8) PF(pipeP, 8) PF(pipeMac, sizeof(FLAG_PIPELINE)) PF(pipeSticky, sizeof(FLAG_PIPELINE)) PF(pipeClip, sizeof(FLAG_PIPELINE))
		PF(pipeFmacWrite, 48) PF(pipeTime, 4) PF(savedIntReg, 8) PF(savedNextBlockIntRegIdx, 12) PF(xgkickAddress, 4)
#undef PF
		o << "@" << offset;
		return o.str();
	}

	void Probe(CMIPS& context, CBasicBlock* block)
	{
		if(!g_probe.init)
		{
			g_probe.init = true;
			if(const char* p = std::getenv("VUGPU_PROBE")) g_probe.address = std::strtoul(p, nullptr, 16);
			g_probe.words.resize(offsetof(MIPSSTATE, tlbEntries) / 4);
		}
		if(g_probe.address == ~0U) return;
		uint32_t begin = block->GetBeginAddress();
		if(begin != g_probe.address)
		{
			if(g_probe.havePrevious && (g_probe.path.size() < 16)) g_probe.path.push_back(begin);
			return;
		}
		bool consecutive = g_probe.havePrevious && (g_verify.executions - g_probe.previousExecution <= 16);
		if(consecutive)
		{
			g_probe.pairs++;
			g_probe.paths[g_probe.path]++;
			auto a = reinterpret_cast<const uint32_t*>(&g_probe.previous);
			auto b = reinterpret_cast<const uint32_t*>(&context.m_State);
			for(size_t n = 0; n < g_probe.words.size(); n++)
			{
				if(a[n] == b[n]) continue;
				auto& w = g_probe.words[n];
				uint32_t delta = b[n] - a[n];
				if(w.changed == 0) w.delta = delta;
				w.changed++;
				if(delta == w.delta) w.sameDelta++;
			}
		}
		else
			g_probe.entries++;
		g_probe.previous = context.m_State;
		g_probe.previousExecution = g_verify.executions;
		g_probe.havePrevious = true;
		g_probe.path.clear();
	}

	std::string ProbeSummary()
	{
		std::ostringstream out;
		if(g_probe.address == ~0U) return {};
		out << "probe " << std::hex << g_probe.address << std::dec << ": " << g_probe.entries << " entries, " << g_probe.pairs << " consecutive pairs\n";
		for(size_t n = 0; n < g_probe.words.size(); n++)
		{
			const auto& w = g_probe.words[n];
			if(!w.changed) continue;
			out << "  " << ProbeFieldName(n * 4) << ": changed " << w.changed << ", same delta " << w.sameDelta << " (delta " << std::hex << w.delta << std::dec << ")\n";
		}
		for(const auto& [path, n] : g_probe.paths)
		{
			out << "  path " << n << ":";
			for(uint32_t a : path) out << " " << std::hex << a << std::dec;
			out << "\n";
		}
		return out.str();
	}

	//VUREC_SPEC=<hex start>[,...]: specialized functions (VuRecSpec) run from those block starts and
	//checked against the JIT running the same blocks from the same state (PC self-check)
	struct SPEC_CHECK
	{
		bool init = false;
		std::set<uint32_t> starts;
		std::unique_ptr<CSpecializer> spec;
		uint64_t checks = 0, runs = 0, blocks = 0, mismatchChecks = 0, memoryMismatches = 0, specInsts = 0, rawInsts = 0;
		bool opt = false; //VUREC_SPEC_OPT: VuRec's optimizer run on each function
		std::map<const CFunction*, CFunction> optimized;
		std::map<const CFunction*, ARM_INFO> armInfo;
		uint64_t specArm = 0, rawArm = 0, armFailed = 0, armCodeBytes = 0;
		std::map<std::string, uint64_t> fields;
		std::string firstMismatch;
		bool jit = false; //VUREC_SPEC_JIT: checked against the JIT (flag-skip hints differ) in place of the raw IR
	} g_specCheck;

	bool SpecCheck(CMIPS& context, CBasicBlock* block)
	{
		auto& s = g_specCheck;
		if(!s.init)
		{
			s.init = true;
			if(const char* list = std::getenv("VUREC_SPEC"))
			{
				std::string text = list;
				size_t pos = 0;
				while(pos < text.size())
				{
					size_t comma = text.find(',', pos);
					if(comma == std::string::npos) comma = text.size();
					s.starts.insert(std::strtoul(text.substr(pos, comma - pos).c_str(), nullptr, 16) & 0x3FFF);
					pos = comma + 1;
				}
			}
			s.spec = std::make_unique<CSpecializer>([](uint32_t pc) -> const CFunction* {
				auto found = g_verify.byAddress.find(pc & 0x3FFF);
				return ((found != g_verify.byAddress.end()) && found->second->ok) ? &found->second->raw : nullptr;
			});
			s.spec->dumpNext = std::getenv("VUREC_SPEC_DUMP") != nullptr;
			s.jit = std::getenv("VUREC_SPEC_JIT") != nullptr;
			s.opt = std::getenv("VUREC_SPEC_OPT") != nullptr;
		}
		if(s.starts.empty() || !s.starts.count(block->GetBeginAddress() & 0x3FFF)) return false;
		if((context.m_State.nPC & 0x3FFF) != (block->GetBeginAddress() & 0x3FFF)) return false;
		auto memory = reinterpret_cast<uint8_t*>(context.m_vuMem);
		MIPSSTATE s0 = context.m_State;
		std::vector<uint8_t> mem0(memory, memory + g_verify.memSize);
		auto executed = [](const CFunction& f, CMIPS& ctx, uint64_t& total) {
			std::vector<uint64_t> counts(f.blocks.size(), 0);
			bool result = Interpret(f, ctx, &counts);
			for(size_t b = 0; b < counts.size(); b++) total += counts[b] * f.blocks[b].insts.size();
			return result;
		};
		uint64_t specInsts = 0, rawInsts = 0;
		uint32_t runs = s.spec->Run(context, 64, [&](SPEC_FUNCTION& fn, CMIPS& ctx) {
			if(!s.opt) return executed(fn.Ir(), ctx, specInsts);
			auto& optimized = s.optimized[&fn.Ir()];
			auto& info = s.armInfo[&fn.Ir()];
			if(optimized.blocks.empty())
			{
				optimized = fn.Ir();
				OPT_STATS stats;
				Optimize(optimized, stats);
				if(g_scheduleMaxLive)
				{
					SCHED_STATS sched;
					Schedule(optimized, sched, g_scheduleMaxLive);
				}
				std::vector<uint8_t> code;
				std::string error;
				if(!CompileArm(optimized, code, error, &info, nullptr))
				{
					s.armFailed++;
					info = ARM_INFO();
				}
				else
					s.armCodeBytes += code.size();
			}
			std::vector<uint64_t> counts(optimized.blocks.size(), 0);
			bool result = Interpret(optimized, ctx, &counts);
			for(size_t b = 0; b < counts.size(); b++)
			{
				specInsts += counts[b] * optimized.blocks[b].insts.size();
				if(b < info.blockInstructions.size()) s.specArm += counts[b] * info.blockInstructions[b];
			}
			return result;
		});
		if(!runs) return false;
		uint64_t blocks = s.spec->lastBlocks;
		MIPSSTATE s1 = context.m_State;
		std::vector<uint8_t> mem1(memory, memory + g_verify.memSize);
		context.m_State = s0;
		std::memcpy(memory, mem0.data(), mem0.size());
		bool replayed = true;
		for(uint64_t n = 0; n < blocks; n++)
		{
			auto found = g_verify.byAddress.find(context.m_State.nPC & 0x3FFF);
			if(found == g_verify.byAddress.end() || !found->second->ok || (s.jit && !found->second->block))
			{
				replayed = false;
				break;
			}
			if(s.jit)
				found->second->block->Execute();
			else
				executed(found->second->raw, context, rawInsts);
		}
		s.checks++;
		s.runs += runs;
		s.blocks += blocks;
		if(!s.jit)
		{
			s.specInsts += specInsts;
			s.rawInsts += rawInsts;
		}
		bool bad = !replayed;
		if(!replayed) s.fields["(replay: block not known)"]++;
		auto a = reinterpret_cast<const uint32_t*>(&s1);
		auto b = reinterpret_cast<const uint32_t*>(&context.m_State);
		std::ostringstream first;
		for(size_t w = 0; w < offsetof(MIPSSTATE, tlbEntries) / 4; w++)
		{
			if(a[w] == b[w]) continue;
			std::string name = ProbeFieldName(w * 4);
			s.fields[name]++;
			bool sticky = s.jit && (w * 4 >= offsetof(MIPSSTATE, pipeSticky)) && (w * 4 < offsetof(MIPSSTATE, pipeSticky) + sizeof(FLAG_PIPELINE));
			if(!sticky) bad = true;
			char line[160];
			std::snprintf(line, sizeof(line), "  %s spec %08X jit %08X (before %08X)\n", name.c_str(), a[w], b[w], reinterpret_cast<const uint32_t*>(&s0)[w]);
			first << line;
		}
		for(size_t n = 0; n < mem1.size(); n++)
			if(mem1[n] != memory[n])
			{
				s.memoryMismatches++;
				bad = true;
				char line[96];
				std::snprintf(line, sizeof(line), "  memory %04X spec %02X jit %02X\n", static_cast<unsigned>(n), mem1[n], memory[n]);
				first << line;
				break;
			}
		//The ARM the JIT path runs for the same blocks (VuRec's per-block code, regions not counted)
		if(s.opt && !s.jit && replayed)
		{
			MIPSSTATE s2 = context.m_State;
			std::vector<uint8_t> mem2(memory, memory + g_verify.memSize);
			context.m_State = s0;
			std::memcpy(memory, mem0.data(), mem0.size());
			for(uint64_t n = 0; n < blocks; n++)
			{
				auto found = g_verify.byAddress.find(context.m_State.nPC & 0x3FFF);
				if(found == g_verify.byAddress.end()) break;
				ENTRY& e = *found->second;
				std::vector<uint64_t> counts(e.function.blocks.size(), 0);
				Interpret(e.function, context, &counts);
				for(size_t b = 0; b < counts.size() && b < e.armInfo.blockInstructions.size(); b++) s.rawArm += counts[b] * e.armInfo.blockInstructions[b];
			}
			context.m_State = s2;
			std::memcpy(memory, mem2.data(), mem2.size());
		}
		if(bad)
		{
			s.mismatchChecks++;
			if(s.firstMismatch.empty())
			{
				std::ostringstream head;
				head << "first spec mismatch at " << std::hex << (s0.nPC & 0x3FFF) << std::dec << ", " << runs << " runs, " << blocks << " blocks:\n";
				s.firstMismatch = head.str() + first.str();
			}
		}
		g_verify.previous = nullptr;
		return true;
	}

	std::string SpecCheckSummary()
	{
		auto& s = g_specCheck;
		if(!s.spec || s.starts.empty()) return {};
		std::ostringstream out;
		out << s.spec->Summary();
		out << "  spec check: " << s.checks << " checks, " << s.runs << " runs, " << s.blocks << " VU blocks, " << s.mismatchChecks
		    << " with mismatches (" << s.memoryMismatches << " in memory)" << (s.jit ? " against the JIT; sticky ring differences are not counted" : " against the raw IR") << "\n";
		if(s.blocks && s.opt && !s.jit) out << "  ARM run per VU block (PC estimate): spec " << double(s.specArm) / s.blocks << ", JIT blocks " << double(s.rawArm) / s.blocks << "; spec code " << s.armCodeBytes / 1024 << " KB, " << s.armFailed << " not compiled\n";
		if(s.blocks && !s.jit) out << "  IR run per VU block: spec " << double(s.specInsts) / s.blocks << (s.opt ? " (optimized)" : "") << ", raw " << double(s.rawInsts) / s.blocks << "\n";
		for(const auto& [name, n] : s.fields) out << "    " << name << ": " << n << "\n";
		out << s.firstMismatch;
		return out.str();
	}

	bool Hook(CMIPS& context, CBasicBlock* block)
	{
		if(&context != g_verify.context) return false;
		g_verify.executions++;
		Probe(context, block);
		if(SpecCheck(context, block)) return true;
		auto& entry = EntryFor(block);
		entry.stale = false; //dispatched: current at its address
		if(entry.recheck)
		{
			entry.recheck = false;
			if(g_verify.statusReaderUnknown)
			{
				g_verify.statusReaderPresent = AnyStatusReader(*g_verify.context, 0x4000);
				g_verify.statusReaderUnknown = false;
			}
			bool holds = (!entry.macSkipped || RangesUnchanged(*g_verify.context, entry.macRanges)) && (!entry.stickySkipped || !g_verify.statusReaderPresent);
			if(!holds) Recompile(entry, block);
		}
		if(!entry.ok || (UsesArm() && !entry.armOk))
		{
			g_verify.notConverted++;
			return false;
		}
		g_verify.weightedOriginal += entry.original;
		g_verify.weightedOptimized += entry.optimized;
		g_verify.pairs += entry.pairs;
		if(entry.armOk)
		{
			g_verify.armExecutions++;
			g_verify.armWeighted += entry.armInfo.instructions;
		}
		entry.executions++;
		if(!entry.macRead) g_verify.macDeadExecutions++;
		if(!entry.statusReader) g_verify.noStatusExecutions++;
		//Run modes: the block dispatched before continued to this one (no exception in between)
		if((g_verify.mode != MODE::VERIFY_INTERP) && (g_verify.mode != MODE::VERIFY_ARM))
		{
			if(g_verify.previous && (g_verify.previous != &entry) || (g_verify.previous == &entry))
				if(g_verify.previous && g_verify.previousContinued) g_verify.previous->successors[entry.function.begin & 0x3FFF]++;
			g_verify.previous = &entry;
		}
		bool trained = g_verify.executions >= g_trainExecutions;
		if(!entry.regionTried && trained && (entry.executions >= 32)) BuildRegion(entry);
		bool useRegion = entry.region && (!UsesArm() || entry.region->armOk);
		if(useRegion)
			for(const ENTRY* m : entry.region->members)
				if(m->stale) useRegion = false;
		if(useRegion) g_verify.regionExecutions++;
		const CFunction& activeFunction = useRegion ? entry.region->ir : entry.function;
		const ARM_INFO& activeInfo = useRegion ? entry.region->info : entry.armInfo;
		CMemoryFunction* activeCode = useRegion ? entry.region->code.get() : entry.armFunction.get();

		if(g_verify.mode == MODE::BENCH_ARM)
		{
			//After a while, the hottest blocks benched once each (at their next execution)
			if((g_verify.executions == 300000) && g_verify.benchQueue.empty())
			{
				std::vector<std::pair<uint64_t, const CBasicBlock*>> hot;
				for(const auto& [b, e] : g_verify.entries)
					if(e->armOk) hot.push_back({e->executions * e->pairs, b});
				std::sort(hot.rbegin(), hot.rend());
				for(size_t n = 0; n < hot.size() && n < 10; n++) g_verify.benchQueue.insert(hot[n].second);
			}
			if(g_verify.benchQueue.erase(block)) Bench(context, block, entry);
		}
		if((g_verify.mode == MODE::RUN_ARM) || (g_verify.mode == MODE::BENCH_ARM))
		{
			//(a region waiting for a stale member: the block stays with the hook until it can run)
			if((g_verify.mode == MODE::RUN_ARM) && trained && !(entry.region && !useRegion)) Register(block, *activeCode, activeInfo);
			int ranCode = 0;
			if(g_timeRuns)
			{
				//(a clock read is a system call on the Vita: only when asked)
				auto runStart = std::chrono::steady_clock::now();
				ranCode = CallCode(*activeCode, context);
				g_verify.runNs += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - runStart).count();
				g_verify.runCalls++;
			}
			else
				ranCode = CallCode(*activeCode, context);
			if(!ranCode)
			{
				g_verify.bailed++; //the entry guard: the JIT runs this one
				return false;
			}
			g_verify.ran++;
			g_verify.previousContinued = context.m_State.nHasException == 0;
			if(g_verify.executions >= g_verify.nextSummary)
			{
				g_verify.nextSummary = g_verify.executions + (g_timeRuns ? (1 << 16) : (1 << 20)); //run mode: rarely (it is not free)
				WriteSummaryFile();
			}
			return true;
		}

		if(g_wrapTest && ((g_verify.executions == 1000000) || (g_verify.executions == 2000000)))
		{
			//pipeTime moved just before a wrap (signed, then unsigned): the guard and the code
			//after it are checked (both sides get the same state)
			context.m_State.pipeTime = (g_verify.executions == 1000000) ? (0x7FFFFFFFU - 3000) : (0xFFFFFFFFU - 3000);
		}
		for(size_t n = 0; n < entry.opCounts.size(); n++) g_verify.opWeighted[n] += entry.opCounts[n];
		auto memory = reinterpret_cast<uint8_t*>(context.m_vuMem);
		MIPSSTATE before = context.m_State;
		g_verify.memoryBefore.assign(memory, memory + g_verify.memSize);
		//Lockstep: VuRec goes on from its own state (its flag internals may differ from the JIT's);
		//what changed outside VU code since the last block comes from the real state
		size_t stateBytes = offsetof(MIPSSTATE, tlbEntries);
		if(g_lockstep && g_verify.shadowValid)
		{
			auto start = reinterpret_cast<uint8_t*>(&context.m_State);
			auto shadow = reinterpret_cast<const uint8_t*>(&g_verify.shadow);
			auto realAfter = reinterpret_cast<const uint8_t*>(&g_verify.realAfter);
			for(size_t offset = 0; offset < stateBytes; offset += 4)
				if(std::memcmp(start + offset, realAfter + offset, 4) == 0) std::memcpy(start + offset, shadow + offset, 4);
		}

		//VuRec first, its kicks only logged
		std::vector<uint32_t> kicksOther, kicksJit;
		int64_t otherNs = 0, jitNs = 0;
		bool ran = true;
		CVpu::g_kickLog = &kicksOther;
		CVpu::g_kickLogOnly = true;
		if(UsesArm())
		{
			auto start = std::chrono::steady_clock::now();
			ran = CallCode(*activeCode, context) != 0;
			otherNs = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
		}
		else
		{
			//The IR blocks run: the ARM instructions this execution would run
			auto& counts = g_verify.blockCounts;
			counts.assign(activeFunction.blocks.size(), 0);
			std::vector<uint32_t> finalPromoted;
			ran = Interpret(activeFunction, context, &counts, (entry.reference && !useRegion) ? &finalPromoted : nullptr);
			if(entry.reference && ran && !useRegion)
			{
				//Debug: the same block without field promotion, from the same state
				MIPSSTATE promotedState = context.m_State;
				std::vector<uint8_t> promotedMemory(memory, memory + g_verify.memSize);
				context.m_State = before;
				std::memcpy(memory, g_verify.memoryBefore.data(), g_verify.memSize);
				std::vector<uint32_t> finalReference;
				std::vector<uint32_t> referenceKicks;
				CVpu::g_kickLog = &referenceKicks;
				Interpret(*entry.reference, context, nullptr, &finalReference);
				CVpu::g_kickLog = &kicksOther;
				bool same = (std::memcmp(&context.m_State, &promotedState, offsetof(MIPSSTATE, tlbEntries)) == 0) &&
				            (std::memcmp(memory, promotedMemory.data(), g_verify.memSize) == 0);
				entry.debugSame = same ? 1 : 0;
				if(!same && g_verify.log && (entry.promoteLogged++ < 1))
				{
					std::fprintf(g_verify.log, "PROMOTION DIFFERS block %04X-%04X; first values differing:\n", entry.function.begin, entry.function.end);
					int shown = 0;
					const auto& rf = *entry.reference;
					for(ValueId v = 1; v < rf.insts.size() && v < entry.function.insts.size() && shown < 12; v++)
					{
						const auto& a = rf.insts[v];
						const auto& p = entry.function.insts[v];
						if((a.op != p.op) || (a.op == Op::Nop) || (a.op == Op::LoadField) || (a.op == Op::StoreField)) continue;
						if(std::memcmp(finalReference.data() + v * 4, finalPromoted.data() + v * 4, 16) == 0) continue;
						std::fprintf(g_verify.log, "  v%u %s: ref %08X promoted %08X\n", v, OpName(a.op), finalReference[v * 4], finalPromoted[v * 4]);
						shown++;
					}
					std::fputs("REFERENCE\n", g_verify.log);
					std::fputs(Dump(rf).c_str(), g_verify.log);
					std::fflush(g_verify.log);
				}
				context.m_State = promotedState;
				std::memcpy(memory, promotedMemory.data(), g_verify.memSize);
			}
			if(useRegion ? entry.region->armOk : entry.armOk)
			{
			uint64_t dynamic = activeInfo.prologue, iterations = 1;
			for(size_t n = 0; n < counts.size(); n++)
			{
				dynamic += counts[n] * activeInfo.blockInstructions[n];
				iterations = std::max<uint64_t>(iterations, counts[n]);
			}
			g_verify.armDynamic += dynamic;
			for(size_t n = 0; n < counts.size(); n++)
			{
				if(!counts[n]) continue;
				for(ValueId v : activeFunction.blocks[n].insts)
				{
					size_t op = static_cast<size_t>(activeFunction.insts[v].op);
					g_verify.opRun[op] += counts[n];
					g_verify.armRunByOp[op] += counts[n] * activeInfo.valueInstructions[v];
				}
			}
			//A loop block (Play compiles a VU loop as one block) runs its pairs once per iteration
			g_verify.pairsRun += iterations * entry.pairs;
			}
		}
		CVpu::g_kickLog = nullptr;
		CVpu::g_kickLogOnly = false;
		if(!ran)
		{
			//Bailed out (entry guard): nothing written; the JIT runs it, nothing to compare
			context.m_State = before;
			std::memcpy(memory, g_verify.memoryBefore.data(), g_verify.memSize);
			if(useRegion) RunJitSequence(entry, context);
			else block->Execute();
			g_verify.bailed++;
			return true;
		}
		MIPSSTATE other = context.m_State;
		g_verify.memoryOther.assign(memory, memory + g_verify.memSize);

		//Then the JIT from the same state, for real (its results are kept)
		context.m_State = before;
		std::memcpy(memory, g_verify.memoryBefore.data(), g_verify.memSize);
		CVpu::g_kickLog = &kicksJit;
		{
			auto start = std::chrono::steady_clock::now();
			if(useRegion) RunJitSequence(entry, context);
			else block->Execute();
			jitNs = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
		}
		//Successors (for regions of blocks): where the block continues to
		if(context.m_State.nHasException == 0) entry.successors[context.m_State.nPC & 0x3FFF]++;
		else entry.exits++;
		if(UsesArm() && kicksOther.empty())
		{
			//Timed only without kicks (the JIT's are performed, VuRec's only logged)
			entry.armNs += otherNs;
			entry.jitNs += jitNs;
			entry.timed++;
			g_verify.armNs += otherNs;
			g_verify.jitNs += jitNs;
			//The clock's own cost, measured the same way (subtracted in the summary)
			auto a0 = std::chrono::steady_clock::now();
			auto a1 = std::chrono::steady_clock::now();
			g_verify.clockNs += std::chrono::duration_cast<std::chrono::nanoseconds>(a1 - a0).count();
			g_verify.timedAll++;
		}
		CVpu::g_kickLog = nullptr;

		g_verify.verified++;
		std::vector<size_t> stateDiffs;
		auto a = reinterpret_cast<const uint8_t*>(&other);
		auto b = reinterpret_cast<const uint8_t*>(&context.m_State);
		for(size_t offset = 0; offset < offsetof(MIPSSTATE, tlbEntries); offset += 4)
		{
			if(std::memcmp(a + offset, b + offset, 4) != 0)
			{
				//Lockstep: flag internals nothing reads may differ (observable exactness)
				if(g_lockstep && IsFlagInternal(offset)) continue;
				stateDiffs.push_back(offset);
			}
		}
		std::vector<size_t> memoryDiffs;
		if(std::memcmp(g_verify.memoryOther.data(), memory, g_verify.memSize) != 0)
		{
			for(size_t offset = 0; offset < g_verify.memSize; offset += 4)
			{
				if(std::memcmp(g_verify.memoryOther.data() + offset, memory + offset, 4) != 0) memoryDiffs.push_back(offset);
			}
		}
		bool kicksDiffer = kicksOther != kicksJit;
		if(!stateDiffs.empty() || !memoryDiffs.empty() || kicksDiffer)
		{
			g_verify.mismatches++;
			auto& count = g_verify.mismatchByBlock[block->GetBeginAddress()];
			if(count == 0) g_verify.mismatchBlocks++;
			count++;
			if(g_verify.log && (count <= 2) && (g_verify.mismatchBlocks <= 50))
				LogMismatch(block, entry, before, other, g_verify.memoryOther.data(), stateDiffs, memoryDiffs, kicksOther.size(), kicksJit.size(),
				            count);
		}
		if(g_lockstep)
		{
			//VuRec's state goes on; after a difference, from the JIT's (one report, not a cascade)
			g_verify.shadow = (stateDiffs.empty() && memoryDiffs.empty() && !kicksDiffer) ? other : context.m_State;
			g_verify.realAfter = context.m_State;
			g_verify.shadowValid = true;
		}
		if(UsesArm() && (g_verify.executions >= g_verify.nextSummary))
		{
			g_verify.nextSummary = g_verify.executions + (1 << 14);
			WriteSummaryFile();
		}
		return true;
	}
}

void VuRec::StartVerify(CMIPS& vu1Context, uint32_t vuMemSize, const std::string& logPath, bool optimize, MODE mode)
{
	g_verify.mode = mode;
	g_verify.optimize = optimize;
	g_verify.context = &vu1Context;
	g_verify.memSize = vuMemSize;
	auto slash = logPath.find_last_of('/');
	g_verify.directory = (slash == std::string::npos) ? std::string() : logPath.substr(0, slash + 1);
	if(mode != MODE::RUN_ARM) g_verify.log = std::fopen(logPath.c_str(), "w");
	CMipsExecutor::g_vuBlockHook = &Hook;
	CMipsExecutor::g_vuBlocksCleared = &BlocksCleared;
}

std::string VuRec::VerifySummary()
{
	std::ostringstream out;
	static const char* modes[] = {"verify (interpreter)", "verify (arm)", "run (arm)", "bench (arm)"};
	out << ProbeSummary();
	out << SpecCheckSummary();
	out << "vurec " << modes[static_cast<int>(g_verify.mode)] << ": " << g_verify.executions << " VU1 block executions, " << g_verify.verified
	    << " verified, " << g_verify.ran << " ran, " << g_verify.notConverted << " not converted; " << g_verify.mismatches << " mismatches in "
	    << g_verify.mismatchBlocks << " blocks\n";
	for(const auto& [why, n] : g_verify.unsupported) out << "  not converted (" << n << " blocks): " << why << "\n";
	if(g_verify.executions)
		out << "  flags: " << 100.0 * g_verify.macDeadExecutions / g_verify.executions << "% of executions in blocks whose MAC flags nothing reads after, "
		    << 100.0 * g_verify.noStatusExecutions / g_verify.executions << "% with no status reader in micro memory\n";
	if(g_verify.runCalls)
		out << "  run: " << g_verify.runNs / 1000000 << " ms in VuRec code over " << g_verify.runCalls << " calls (chains), "
		    << static_cast<double>(g_verify.runNs) / g_verify.runCalls / 1000.0 << " us a call\n";
	for(const auto& [why, n] : g_verify.armRefused) out << "  arm refused (" << n << " blocks): " << why << "\n";
	uint64_t converted = g_verify.executions - g_verify.notConverted;
	{
		static const char* names[] = {"FCEQ", "FCSET", "FCAND", "FCOR", "?", "FSSET", "FSAND", "FSOR", "FMEQ", "?", "FMAND", "FMOR", "FCGET"};
		std::map<uint32_t, uint32_t> byOp;
		for(const auto& [address, op] : g_verify.flagReaders) byOp[op]++;
		out << "  flag readers seen in VU1 micro memory:";
		for(const auto& [op, n] : byOp) out << " " << names[op - 0x10] << " " << n;
		out << "\n";
	}
	if(!converted) return out.str();
	out << "  IR instructions per block execution: " << static_cast<double>(g_verify.weightedOriginal) / converted << " captured, "
	    << static_cast<double>(g_verify.weightedOptimized) / converted << " optimized; VU pairs per block execution "
	    << static_cast<double>(g_verify.pairs) / converted << "\n";
	const auto& s = g_verify.optStats;
	out << "  optimizer (blocks compiled): loads forwarded " << s.loadsForwarded << ", lanes extracted " << s.lanesExtracted << ", lanes inserted " << s.lanesInserted << ", stores removed "
	    << s.storesRemoved << ", folded " << s.folded << ", branches folded " << s.branchesFolded << ", dead " << s.removed << ", cse " << s.cse << ", guarded " << s.guards << ", sticky split " << s.stickySplit << ", promoted " << s.promoted << " in " << s.promotedFunctions << " functions; bailed "
	    << g_verify.bailed << " executions\n";
	if(g_verify.schedStats.blocks)
		out << "  scheduler: " << g_verify.schedStats.blocks << " blocks, " << g_verify.schedStats.moved << " instructions moved, modelled A9 cycles "
		    << g_verify.schedStats.cyclesBefore << " to " << g_verify.schedStats.cyclesAfter << " (each block once)\n";
	if(g_verify.armExecutions)
	{
		out << "  regions: " << g_verify.regionsBuilt << " built, " << g_verify.regionExecutions << " executions entered one; " << g_verify.regionSlotLoads << " stall slot loads, " << g_verify.regionIrInsts << " IR instructions left in them\n";
		out << "  arm: " << static_cast<double>(g_verify.armWeighted) / g_verify.armExecutions << " instructions per block execution (static; "
		    << static_cast<double>(g_verify.armWeighted) / g_verify.pairs << " per VU pair), " << g_verify.entries.size() << " blocks, "
		    << g_verify.armBytes / 1024 << " KB of code, " << g_verify.armSpilledBlocks << " blocks with spills\n";
		if(g_verify.armDynamic)
			out << "  arm run (PC, from the IR blocks run): " << static_cast<double>(g_verify.armDynamic) / g_verify.armExecutions
			    << " instructions per block execution, " << static_cast<double>(g_verify.armDynamic) / g_verify.pairsRun << " per VU pair run ("
			    << static_cast<double>(g_verify.pairsRun) / g_verify.armExecutions << " pairs per execution)\n";
	}
	{
		//How predictable the next block is: executions of blocks whose most frequent
		//successor takes 90% or more of them
		uint64_t all = 0, predictable = 0, continued = 0, exited = 0;
		for(const auto& [b, e] : g_verify.entries)
		{
			uint64_t total = e->exits, best = 0;
			for(const auto& [pc, n] : e->successors)
			{
				total += n;
				best = std::max(best, n);
			}
			all += total;
			exited += e->exits;
			continued += total - e->exits;
			if(total && (best * 10 >= total * 9)) predictable += total;
		}
		std::vector<std::pair<uint64_t, const ENTRY*>> hot;
		for(const auto& [b, e] : g_verify.entries) hot.push_back({e->executions, e.get()});
		std::sort(hot.rbegin(), hot.rend());
		for(size_t n = 0; n < hot.size() && n < 16; n++)
		{
			const auto& e = *hot[n].second;
			char line[96];
			std::snprintf(line, sizeof(line), "    %04X-%04X %8llu:", e.function.begin, e.function.end, static_cast<unsigned long long>(e.executions));
			out << line;
			for(const auto& [pc, n2] : e.successors)
			{
				std::snprintf(line, sizeof(line), " %04X %.0f%%", pc, 100.0 * n2 / std::max<uint64_t>(1, e.executions));
				out << line;
			}
			std::snprintf(line, sizeof(line), " exit %.0f%%\n", 100.0 * e.exits / std::max<uint64_t>(1, e.executions));
			out << line;
			bool complete = false;
			out << "      static:";
			if(e.ok)
			for(uint32_t s : StaticSuccessors(e.function, complete))
			{
				std::snprintf(line, sizeof(line), " %04X", s);
				out << line;
			}
			if(e.region)
				for(const ENTRY* m : e.region->members)
				{
					std::snprintf(line, sizeof(line), " [%04X-%04X]", m->function.begin, m->function.end);
					out << line;
				}
			out << (complete ? " (complete)" : " (incomplete)") << (e.region ? " region" : "") << (e.macRead ? " mac-read" : " MAC-DEAD")
			    << (e.statusReader ? " status-reader" : " NO-STATUS-READER") << "\n";
		}
		if(all)
			out << "  successors: " << 100.0 * continued / all << "% of executions continue to another block, " << 100.0 * exited / all
			    << "% exit; " << 100.0 * predictable / all << "% in blocks with a 90% successor\n";
	}
	if(g_verify.jitNs && g_verify.timedAll)
	{
		//Net of the clock's own cost (one now() to the next, measured alongside)
		double clock = static_cast<double>(g_verify.clockNs) / g_verify.timedAll;
		double armNet = g_verify.armNs - clock * g_verify.timedAll, jitNet = g_verify.jitNs - clock * g_verify.timedAll;
		char head[256];
		std::snprintf(head, sizeof(head), "  time (executions without kicks, clock cost %.2f us subtracted): arm %.0f ms, jit %.0f ms (arm/jit %.3f)\n",
		              clock / 1000.0, armNet / 1e6, jitNet / 1e6, armNet / jitNet);
		out << head;
		std::vector<std::pair<int64_t, const ENTRY*>> byTime;
		for(const auto& [block, entry] : g_verify.entries)
			if(entry->timed) byTime.push_back({entry->jitNs, entry.get()});
		std::sort(byTime.rbegin(), byTime.rend());
		for(size_t n = 0; n < byTime.size() && n < 14; n++)
		{
			const auto& e = *byTime[n].second;
			double jit = e.jitNs / 1000.0 / e.timed - clock / 1000.0, arm = e.armNs / 1000.0 / e.timed - clock / 1000.0;
			char line[256];
			std::snprintf(line, sizeof(line),
			              "    %04X-%04X: %5.1f%% of jit time; per execution jit %7.2f us, arm %7.2f us (%.2f); %u pairs, %u arm instructions, %u spilled\n",
			              e.function.begin, e.function.end, 100.0 * (e.jitNs - clock * e.timed) / jitNet, jit, arm, arm / jit, e.pairs,
			              e.armInfo.instructions, e.armInfo.gprSpilled + e.armInfo.qSpilled);
			out << line;
		}
	}
	if(g_verify.verified)
	{
		std::vector<std::pair<uint64_t, size_t>> ops;
		for(size_t n = 0; n < g_verify.opWeighted.size(); n++)
			if(g_verify.opWeighted[n]) ops.push_back({g_verify.opWeighted[n], n});
		std::sort(ops.rbegin(), ops.rend());
		out << "  IR per block execution by op (static, optimized):";
		for(const auto& [w, n] : ops) out << " " << OpName(static_cast<Op>(n)) << " " << static_cast<double>(w) / g_verify.verified;
		out << "\n";
		if(g_verify.pairsRun)
		{
			ops.clear();
			uint64_t total = 0;
			for(size_t n = 0; n < g_verify.opRun.size(); n++)
			{
				if(g_verify.opRun[n]) ops.push_back({g_verify.opRun[n], n});
				total += g_verify.opRun[n];
			}
			std::sort(ops.rbegin(), ops.rend());
			out << "  IR run per VU pair run: " << static_cast<double>(total) / g_verify.pairsRun << ":";
			for(const auto& [w, n] : ops) out << " " << OpName(static_cast<Op>(n)) << " " << static_cast<double>(w) / g_verify.pairsRun;
			out << "\n";
			ops.clear();
			for(size_t n = 0; n < g_verify.armRunByOp.size(); n++)
				if(g_verify.armRunByOp[n]) ops.push_back({g_verify.armRunByOp[n], n});
			std::sort(ops.rbegin(), ops.rend());
			out << "  ARM run per VU pair run, by IR op (spill code included):";
			for(const auto& [w, n] : ops) out << " " << OpName(static_cast<Op>(n)) << " " << static_cast<double>(w) / g_verify.pairsRun;
			out << "\n";
		}
	}
	return out.str();
}

void VuRec::WriteHotBlocks()
{
	std::vector<std::pair<uint64_t, const ENTRY*>> hot;
	for(const auto& [block, entry] : g_verify.entries)
		if(entry->ok) hot.push_back({entry->executions * entry->optimized, entry.get()});
	std::sort(hot.rbegin(), hot.rend());
	FILE* file = std::fopen((g_verify.directory + "vurec_hot.txt").c_str(), "w");
	if(!file) return;
	for(size_t n = 0; n < hot.size() && n < 6; n++)
	{
		const auto& e = *hot[n].second;
		std::fprintf(file, "==== block %04X-%04X: %llu executions, %zu IR captured, %zu optimized (%.1f%% of all IR run)\n", e.function.begin,
		             e.function.end, static_cast<unsigned long long>(e.executions), e.original, e.optimized,
		             g_verify.weightedOptimized ? 100.0 * hot[n].first / g_verify.weightedOptimized : 0.0);
		if(!e.captured.empty())
		{
			std::fputs("---- captured\n", file);
			std::fputs(e.captured.c_str(), file);
		}
		std::fputs("---- optimized\n", file);
		std::fputs(Dump(e.function).c_str(), file);
		if(e.armOk)
		{
			//The ARM code, for arm-vita-eabi-objdump -D -b binary -marm
			char name[64];
			std::snprintf(name, sizeof(name), "vurec_hot_%04X.bin", e.function.begin);
			if(FILE* bin = std::fopen((g_verify.directory + name).c_str(), "wb"))
			{
				std::fwrite(e.arm.data(), 1, e.arm.size(), bin);
				std::fclose(bin);
			}
			std::fprintf(file, "---- arm: %u instructions, frame %u, spilled %u core %u vector\n", e.armInfo.instructions, e.armInfo.frameBytes,
			             e.armInfo.gprSpilled, e.armInfo.qSpilled);
		}
	}
	std::fclose(file);
}
