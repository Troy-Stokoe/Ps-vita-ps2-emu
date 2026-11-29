// VuRec verification harness: the IR interpreter against the existing JIT, block by block.
#include "VuRecVerify.h"
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <map>
#include <memory>
#include <sstream>
#include <vector>
#include "MIPS.h"
#include "MipsExecutor.h"
#include "ee/Vpu.h"
#include "ee/VuBasicBlock.h"
#include "VuRecCapture.h"
#include "VuRecInterp.h"
#include "VuRecOpt.h"

using namespace VuRec;

namespace
{
	struct ENTRY
	{
		bool ok = false;
		std::string error;
		CFunction function;
		size_t original = 0, optimized = 0; //IR instructions
		std::vector<uint32_t> opCounts;    //per Op, in the optimized function
		uint64_t executions = 0;
		std::string captured;              //Dump() before optimizing
	};

	struct VERIFY
	{
		CMIPS* context = nullptr;
		uint32_t memSize = 0;
		FILE* log = nullptr;
		std::map<const CBasicBlock*, std::unique_ptr<ENTRY>> entries;
		std::map<std::string, uint64_t> unsupported;
		uint64_t executions = 0, verified = 0, notConverted = 0, mismatches = 0, mismatchBlocks = 0;
		bool optimize = false;
		OPT_STATS optStats;
		uint64_t weightedOriginal = 0, weightedOptimized = 0; //IR instructions times executions
		std::map<uint32_t, uint64_t> mismatchByBlock;
		std::vector<uint64_t> opWeighted = std::vector<uint64_t>(static_cast<size_t>(Op::Return) + 1, 0);
	};

	VERIFY g_verify;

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
				if(field.size > 16) text << "+" << (offset - field.offset);
				else if(offset != field.offset) text << "+" << (offset - field.offset);
				return text.str();
			}
		}
		return "state+" + std::to_string(offset);
	}

	ENTRY& EntryFor(CBasicBlock* block)
	{
		auto& entry = g_verify.entries[block];
		if(!entry)
		{
			entry = std::make_unique<ENTRY>();
			auto vuBlock = static_cast<CVuBasicBlock*>(block);
			entry->ok = CaptureBlock(*vuBlock, entry->function, entry->error);
			if(!entry->ok) g_verify.unsupported[entry->error]++;
			if(entry->ok)
			{
				entry->original = CountInstructions(entry->function);
				entry->captured = Dump(entry->function);
				if(g_verify.optimize) Optimize(entry->function, g_verify.optStats);
				entry->optimized = CountInstructions(entry->function);
				entry->opCounts.assign(static_cast<size_t>(Op::Return) + 1, 0);
				for(const auto& b : entry->function.blocks)
					for(ValueId id : b.insts) entry->opCounts[static_cast<size_t>(entry->function.insts[id].op)]++;
			}
		}
		return *entry;
	}

	bool Hook(CMIPS& context, CBasicBlock* block)
	{
		if(&context != g_verify.context) return false;
		g_verify.executions++;
		auto& entry = EntryFor(block);
		if(!entry.ok)
		{
			g_verify.notConverted++;
			return false;
		}

		g_verify.weightedOriginal += entry.original;
		g_verify.weightedOptimized += entry.optimized;
		entry.executions++;
		for(size_t n = 0; n < entry.opCounts.size(); n++) g_verify.opWeighted[n] += entry.opCounts[n];
		auto memory = reinterpret_cast<uint8_t*>(context.m_vuMem);
		MIPSSTATE before = context.m_State;
		std::vector<uint8_t> memoryBefore(memory, memory + g_verify.memSize);

		//The interpreter first, its kicks only logged
		std::vector<uint32_t> kicksIr, kicksJit;
		CVpu::g_kickLog = &kicksIr;
		CVpu::g_kickLogOnly = true;
		Interpret(entry.function, context);
		CVpu::g_kickLog = nullptr;
		CVpu::g_kickLogOnly = false;
		MIPSSTATE afterIr = context.m_State;
		std::vector<uint8_t> memoryIr(memory, memory + g_verify.memSize);

		//Then the JIT from the same state, for real (its results are kept)
		context.m_State = before;
		std::memcpy(memory, memoryBefore.data(), g_verify.memSize);
		CVpu::g_kickLog = &kicksJit;
		block->Execute();
		CVpu::g_kickLog = nullptr;

		g_verify.verified++;
		std::vector<size_t> stateDiffs;
		auto a = reinterpret_cast<const uint8_t*>(&afterIr);
		auto b = reinterpret_cast<const uint8_t*>(&context.m_State);
		for(size_t offset = 0; offset < offsetof(MIPSSTATE, tlbEntries); offset += 4)
		{
			if(std::memcmp(a + offset, b + offset, 4) != 0) stateDiffs.push_back(offset);
		}
		std::vector<size_t> memoryDiffs;
		for(size_t offset = 0; offset < g_verify.memSize; offset += 4)
		{
			if(std::memcmp(memoryIr.data() + offset, memory + offset, 4) != 0) memoryDiffs.push_back(offset);
		}
		bool kicksDiffer = kicksIr != kicksJit;
		if(stateDiffs.empty() && memoryDiffs.empty() && !kicksDiffer) return true;

		g_verify.mismatches++;
		auto& count = g_verify.mismatchByBlock[block->GetBeginAddress()];
		if(count == 0) g_verify.mismatchBlocks++;
		count++;
		if(g_verify.log && (count <= 2) && (g_verify.mismatchBlocks <= 50))
		{
			std::fprintf(g_verify.log, "MISMATCH block %04X-%04X (execution %llu of it)\n", block->GetBeginAddress(), block->GetEndAddress(),
			             static_cast<unsigned long long>(count));
			for(size_t n = 0; n < stateDiffs.size() && n < 24; n++)
			{
				size_t offset = stateDiffs[n];
				uint32_t ir, jit, was;
				std::memcpy(&ir, a + offset, 4);
				std::memcpy(&jit, b + offset, 4);
				std::memcpy(&was, reinterpret_cast<const uint8_t*>(&before) + offset, 4);
				std::fprintf(g_verify.log, "  %-28s ir %08X jit %08X (before %08X)\n", FieldAt(offset).c_str(), ir, jit, was);
			}
			for(size_t n = 0; n < memoryDiffs.size() && n < 8; n++)
			{
				size_t offset = memoryDiffs[n];
				uint32_t ir, jit;
				std::memcpy(&ir, memoryIr.data() + offset, 4);
				std::memcpy(&jit, memory + offset, 4);
				std::fprintf(g_verify.log, "  vumem+%04zX ir %08X jit %08X\n", offset, ir, jit);
			}
			if(kicksDiffer) std::fprintf(g_verify.log, "  kicks: ir %zu, jit %zu\n", kicksIr.size(), kicksJit.size());
			if(count == 1) std::fputs(Dump(entry.function).c_str(), g_verify.log);
			std::fflush(g_verify.log);
		}
		return true;
	}
}

void VuRec::StartVerify(CMIPS& vu1Context, uint32_t vuMemSize, const std::string& logPath, bool optimize)
{
	g_verify.optimize = optimize;
	g_verify.context = &vu1Context;
	g_verify.memSize = vuMemSize;
	g_verify.log = std::fopen(logPath.c_str(), "w");
	CMipsExecutor::g_vuBlockHook = &Hook;
}

std::string VuRec::VerifySummary()
{
	std::ostringstream out;
	out << "vurec verify: " << g_verify.executions << " VU1 block executions, " << g_verify.verified << " verified, " << g_verify.notConverted
	    << " not converted; " << g_verify.mismatches << " mismatches in " << g_verify.mismatchBlocks << " blocks\n";
	for(const auto& [why, n] : g_verify.unsupported) out << "  not converted (" << n << " blocks): " << why << "\n";
	if(g_verify.verified)
	{
		out << "  IR instructions per block execution: " << static_cast<double>(g_verify.weightedOriginal) / g_verify.verified << " captured, "
		    << static_cast<double>(g_verify.weightedOptimized) / g_verify.verified << " optimized\n";
		const auto& s = g_verify.optStats;
		out << "  optimizer (blocks compiled): loads forwarded " << s.loadsForwarded << ", lanes extracted " << s.lanesExtracted << ", stores removed "
		    << s.storesRemoved << ", folded " << s.folded << ", branches folded " << s.branchesFolded << ", dead " << s.removed << ", cse " << s.cse << "\n";
		std::vector<std::pair<uint64_t, size_t>> ops;
		for(size_t n = 0; n < g_verify.opWeighted.size(); n++)
			if(g_verify.opWeighted[n]) ops.push_back({g_verify.opWeighted[n], n});
		std::sort(ops.rbegin(), ops.rend());
		out << "  IR per block execution by op (static, optimized):";
		for(const auto& [w, n] : ops) out << " " << OpName(static_cast<Op>(n)) << " " << static_cast<double>(w) / g_verify.verified;
		out << "\n";

		//The hottest blocks, captured and optimized, for working on the passes
		std::vector<std::pair<uint64_t, const ENTRY*>> hot;
		uint64_t pairs = 0;
		for(const auto& [block, entry] : g_verify.entries)
		{
			if(!entry->ok) continue;
			hot.push_back({entry->executions * entry->optimized, entry.get()});
			pairs += entry->executions * ((entry->function.end - entry->function.begin) / 8 + 1);
		}
		out << "  VU pairs per block execution: " << static_cast<double>(pairs) / g_verify.verified << "\n";
		std::sort(hot.rbegin(), hot.rend());
		if(FILE* file = std::fopen("vurec_hot.txt", "w"))
		{
			for(size_t n = 0; n < hot.size() && n < 6; n++)
			{
				const auto& e = *hot[n].second;
				std::fprintf(file, "==== block %04X-%04X: %llu executions, %zu IR captured, %zu optimized (%.1f%% of all IR run)\n",
				             e.function.begin, e.function.end, static_cast<unsigned long long>(e.executions), e.original, e.optimized,
				             100.0 * hot[n].first / g_verify.weightedOptimized);
				std::fputs("---- captured\n", file);
				std::fputs(e.captured.c_str(), file);
				std::fputs("---- optimized\n", file);
				std::fputs(Dump(e.function).c_str(), file);
			}
			std::fclose(file);
		}
	}
	return out.str();
}
