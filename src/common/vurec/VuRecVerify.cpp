// VuRec verification harness and runtime (docs/VU_RECOMPILER.md).
//
// Every VU1 block execution goes through the executor's VU block hook. Depending on the mode:
//   VerifyInterp (PC)  the IR interpreter and the existing JIT run from the same state; compared
//   VerifyArm (Vita)   VuRec's ARM code and the existing JIT run from the same state; compared
//   RunArm (Vita)      VuRec's ARM code runs (blocks it does not handle stay with the JIT)
// When comparing, the JIT's results are kept.
#include "VuRecVerify.h"
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <memory>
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

using namespace VuRec;

namespace
{
	struct ENTRY
	{
		bool ok = false; //captured (and optimized)
		CFunction function;
		size_t original = 0, optimized = 0; //IR instructions
		std::vector<uint32_t> opCounts;    //per Op, in the optimized function
		uint64_t executions = 0;
		std::string captured; //Dump() before optimizing (PC only)
		bool armOk = false;
		std::vector<uint8_t> arm;
		ARM_INFO armInfo;
		std::unique_ptr<CMemoryFunction> armFunction; //Vita: the code, executable
		uint32_t pairs = 0;
	};

	struct VERIFY
	{
		MODE mode = MODE::VERIFY_INTERP;
		CMIPS* context = nullptr;
		uint32_t memSize = 0;
		FILE* log = nullptr;
		std::string directory; //for the summary and dumps ("" or ending with '/')
		std::unordered_map<const CBasicBlock*, std::unique_ptr<ENTRY>> entries;
		std::map<std::string, uint64_t> unsupported;
		std::map<std::string, uint64_t> armRefused;
		uint64_t armExecutions = 0, armWeighted = 0, armSpilledBlocks = 0, armBytes = 0;
		uint64_t executions = 0, verified = 0, notConverted = 0, mismatches = 0, mismatchBlocks = 0, ran = 0;
		uint64_t pairs = 0; //VU pairs of the executions converted
		bool optimize = false;
		OPT_STATS optStats;
		uint64_t weightedOriginal = 0, weightedOptimized = 0; //IR instructions times executions
		std::map<uint32_t, uint64_t> mismatchByBlock;
		std::vector<uint64_t> opWeighted = std::vector<uint64_t>(static_cast<size_t>(Op::Return) + 1, 0);
		uint64_t nextSummary = 1 << 20;
		std::vector<uint8_t> memoryBefore, memoryOther;
		std::vector<uint64_t> blockCounts;
		uint64_t armDynamic = 0; //PC: ARM instructions the executions would have run
		uint64_t pairsRun = 0;   //PC: VU pairs run (loop blocks: per iteration)
		std::vector<uint64_t> opRun = std::vector<uint64_t>(static_cast<size_t>(Op::Return) + 1, 0); //IR run, by op
		std::vector<uint64_t> armRunByOp = std::vector<uint64_t>(static_cast<size_t>(Op::Return) + 1, 0); //ARM run, by IR op
	};

	VERIFY g_verify;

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

	ENTRY& EntryFor(CBasicBlock* block)
	{
		auto& entry = g_verify.entries[block];
		if(entry) return *entry;
		entry = std::make_unique<ENTRY>();
		auto vuBlock = static_cast<CVuBasicBlock*>(block);
		std::string error;
		entry->ok = CaptureBlock(*vuBlock, entry->function, error);
		if(!entry->ok)
		{
			g_verify.unsupported[error]++;
			return *entry;
		}
		entry->pairs = (entry->function.end - entry->function.begin) / 8 + 1;
		entry->original = CountInstructions(entry->function);
		if(g_verify.mode == MODE::VERIFY_INTERP) entry->captured = Dump(entry->function);
		if(g_verify.optimize || UsesArm()) Optimize(entry->function, g_verify.optStats);
		entry->optimized = CountInstructions(entry->function);
		entry->armOk = CompileArm(entry->function, entry->arm, error, &entry->armInfo);
		if(!entry->armOk) g_verify.armRefused[error]++;
		else
		{
			if(entry->armInfo.gprSpilled || entry->armInfo.qSpilled) g_verify.armSpilledBlocks++;
			g_verify.armBytes += entry->arm.size();
			if(UsesArm()) entry->armFunction = std::make_unique<CMemoryFunction>(entry->arm.data(), entry->arm.size());
		}
		entry->opCounts.assign(static_cast<size_t>(Op::Return) + 1, 0);
		for(const auto& b : entry->function.blocks)
			for(ValueId id : b.insts) entry->opCounts[static_cast<size_t>(entry->function.insts[id].op)]++;
		return *entry;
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
		std::fprintf(g_verify.log, "MISMATCH block %04X-%04X (execution %llu of it)\n", block->GetBeginAddress(), block->GetEndAddress(),
		             static_cast<unsigned long long>(count));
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

	bool Hook(CMIPS& context, CBasicBlock* block)
	{
		if(&context != g_verify.context) return false;
		g_verify.executions++;
		auto& entry = EntryFor(block);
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

		if(g_verify.mode == MODE::RUN_ARM)
		{
			(*entry.armFunction)(&context);
			g_verify.ran++;
			if(g_verify.executions >= g_verify.nextSummary)
			{
				g_verify.nextSummary = g_verify.executions + (16 << 20);
				WriteSummaryFile();
			}
			return true;
		}

		for(size_t n = 0; n < entry.opCounts.size(); n++) g_verify.opWeighted[n] += entry.opCounts[n];
		auto memory = reinterpret_cast<uint8_t*>(context.m_vuMem);
		MIPSSTATE before = context.m_State;
		g_verify.memoryBefore.assign(memory, memory + g_verify.memSize);

		//VuRec first, its kicks only logged
		std::vector<uint32_t> kicksOther, kicksJit;
		CVpu::g_kickLog = &kicksOther;
		CVpu::g_kickLogOnly = true;
		if(UsesArm())
			(*entry.armFunction)(&context);
		else if(entry.armOk)
		{
			//The IR blocks run: the ARM instructions this execution would run
			auto& counts = g_verify.blockCounts;
			counts.assign(entry.function.blocks.size(), 0);
			Interpret(entry.function, context, &counts);
			uint64_t dynamic = entry.armInfo.prologue, iterations = 1;
			for(size_t n = 0; n < counts.size(); n++)
			{
				dynamic += counts[n] * entry.armInfo.blockInstructions[n];
				iterations = std::max<uint64_t>(iterations, counts[n]);
			}
			g_verify.armDynamic += dynamic;
			for(size_t n = 0; n < counts.size(); n++)
			{
				if(!counts[n]) continue;
				for(ValueId v : entry.function.blocks[n].insts)
				{
					size_t op = static_cast<size_t>(entry.function.insts[v].op);
					g_verify.opRun[op] += counts[n];
					g_verify.armRunByOp[op] += counts[n] * entry.armInfo.valueInstructions[v];
				}
			}
			//A loop block (Play compiles a VU loop as one block) runs its pairs once per iteration
			g_verify.pairsRun += iterations * entry.pairs;
		}
		else
			Interpret(entry.function, context);
		CVpu::g_kickLog = nullptr;
		CVpu::g_kickLogOnly = false;
		MIPSSTATE other = context.m_State;
		g_verify.memoryOther.assign(memory, memory + g_verify.memSize);

		//Then the JIT from the same state, for real (its results are kept)
		context.m_State = before;
		std::memcpy(memory, g_verify.memoryBefore.data(), g_verify.memSize);
		CVpu::g_kickLog = &kicksJit;
		block->Execute();
		CVpu::g_kickLog = nullptr;

		g_verify.verified++;
		std::vector<size_t> stateDiffs;
		auto a = reinterpret_cast<const uint8_t*>(&other);
		auto b = reinterpret_cast<const uint8_t*>(&context.m_State);
		for(size_t offset = 0; offset < offsetof(MIPSSTATE, tlbEntries); offset += 4)
		{
			if(std::memcmp(a + offset, b + offset, 4) != 0) stateDiffs.push_back(offset);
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
		if(UsesArm() && (g_verify.executions >= g_verify.nextSummary))
		{
			g_verify.nextSummary = g_verify.executions + (1 << 20);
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
}

std::string VuRec::VerifySummary()
{
	std::ostringstream out;
	static const char* modes[] = {"verify (interpreter)", "verify (arm)", "run (arm)"};
	out << "vurec " << modes[static_cast<int>(g_verify.mode)] << ": " << g_verify.executions << " VU1 block executions, " << g_verify.verified
	    << " verified, " << g_verify.ran << " ran, " << g_verify.notConverted << " not converted; " << g_verify.mismatches << " mismatches in "
	    << g_verify.mismatchBlocks << " blocks\n";
	for(const auto& [why, n] : g_verify.unsupported) out << "  not converted (" << n << " blocks): " << why << "\n";
	for(const auto& [why, n] : g_verify.armRefused) out << "  arm refused (" << n << " blocks): " << why << "\n";
	uint64_t converted = g_verify.executions - g_verify.notConverted;
	if(!converted) return out.str();
	out << "  IR instructions per block execution: " << static_cast<double>(g_verify.weightedOriginal) / converted << " captured, "
	    << static_cast<double>(g_verify.weightedOptimized) / converted << " optimized; VU pairs per block execution "
	    << static_cast<double>(g_verify.pairs) / converted << "\n";
	const auto& s = g_verify.optStats;
	out << "  optimizer (blocks compiled): loads forwarded " << s.loadsForwarded << ", lanes extracted " << s.lanesExtracted << ", stores removed "
	    << s.storesRemoved << ", folded " << s.folded << ", branches folded " << s.branchesFolded << ", dead " << s.removed << ", cse " << s.cse << "\n";
	if(g_verify.armExecutions)
	{
		out << "  arm: " << static_cast<double>(g_verify.armWeighted) / g_verify.armExecutions << " instructions per block execution (static; "
		    << static_cast<double>(g_verify.armWeighted) / g_verify.pairs << " per VU pair), " << g_verify.entries.size() << " blocks, "
		    << g_verify.armBytes / 1024 << " KB of code, " << g_verify.armSpilledBlocks << " blocks with spills\n";
		if(g_verify.armDynamic)
			out << "  arm run (PC, from the IR blocks run): " << static_cast<double>(g_verify.armDynamic) / g_verify.armExecutions
			    << " instructions per block execution, " << static_cast<double>(g_verify.armDynamic) / g_verify.pairsRun << " per VU pair run ("
			    << static_cast<double>(g_verify.pairsRun) / g_verify.armExecutions << " pairs per execution)\n";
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
