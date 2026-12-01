// EeRec verification (docs/EE_RECOMPILER.md): EE blocks through VuRec's converter, optimizer and IR
// interpreter, checked against the existing JIT block by block on the PC.
#include "EeRecVerify.h"
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <sstream>
#include <vector>
#include "BasicBlock.h"
#include "MIPS.h"
#include "MipsExecutor.h"
#include "MipsJitter.h"
#include "Jitter_CodeGen_AArch32.h"
#include "offsetof_def.h"
#include "vurec/VuRecCapture.h"
#include "vurec/VuRecInterp.h"
#include "vurec/VuRecOpt.h"

namespace
{
	struct ENTRY
	{
		uint32_t begin = 0, end = 0;
		std::vector<uint32_t> code;
		bool ok = false;
		bool hasCalls = false;
		std::string error;
		VuRec::CFunction function;
		uint64_t executions = 0, mismatches = 0;
	};

	struct VERIFY
	{
		bool optimize = false;
		FILE* log = nullptr;
		std::map<std::pair<const void*, uint32_t>, std::unique_ptr<ENTRY>> entries;
		uint64_t executions = 0, verified = 0, notConverted = 0, withCalls = 0, slowPath = 0;
		uint64_t mismatches = 0, mismatchBlocks = 0, logged = 0;
		uint64_t storesCompared = 0;
		std::map<std::string, uint64_t> unsupported; //reason -> blocks
		uint64_t irCaptured = 0, irOptimized = 0, guestInstructions = 0; //weighted by executions verified
		VuRec::OPT_STATS optStats;
	} g_verify;

	//A field name for an offset in CMIPS (for the log)
	std::string FieldName(uint32_t offset)
	{
		struct RANGE
		{
			const char* name;
			size_t begin, size, stride;
		};
		static const RANGE ranges[] = {
		    {"nPC", offsetof(CMIPS, m_State.nPC), 4, 4},
		    {"nDelayedJumpAddr", offsetof(CMIPS, m_State.nDelayedJumpAddr), 4, 4},
		    {"nHasException", offsetof(CMIPS, m_State.nHasException), 4, 4},
		    {"cycleQuota", offsetof(CMIPS, m_State.cycleQuota), 4, 4},
		    {"nGPR", offsetof(CMIPS, m_State.nGPR), sizeof(MIPSSTATE::nGPR), 16},
		    {"nHI", offsetof(CMIPS, m_State.nHI), 8, 4},
		    {"nLO", offsetof(CMIPS, m_State.nLO), 8, 4},
		    {"nHI1", offsetof(CMIPS, m_State.nHI1), 8, 4},
		    {"nLO1", offsetof(CMIPS, m_State.nLO1), 8, 4},
		    {"nSA", offsetof(CMIPS, m_State.nSA), 4, 4},
		    {"nCOP1", offsetof(CMIPS, m_State.nCOP1), sizeof(MIPSSTATE::nCOP1), 4},
		    {"nCOP1A", offsetof(CMIPS, m_State.nCOP1A), 4, 4},
		    {"nFCSR", offsetof(CMIPS, m_State.nFCSR), 4, 4},
		    {"nCOP2", offsetof(CMIPS, m_State.nCOP2), sizeof(MIPSSTATE::nCOP2), 16},
		    {"nCOP2A", offsetof(CMIPS, m_State.nCOP2A), 16, 16},
		    {"nCOP2VI", offsetof(CMIPS, m_State.nCOP2VI), sizeof(MIPSSTATE::nCOP2VI), 4},
		    {"nCOP0", offsetof(CMIPS, m_State.nCOP0), sizeof(MIPSSTATE::nCOP0), 4},
		};
		char text[96];
		for(const auto& r : ranges)
		{
			if((offset >= r.begin) && (offset < r.begin + r.size))
			{
				std::snprintf(text, sizeof(text), "%s[%u]+%u", r.name, static_cast<unsigned>((offset - r.begin) / r.stride),
				              static_cast<unsigned>((offset - r.begin) % r.stride));
				return text;
			}
		}
		std::snprintf(text, sizeof(text), "state+%u", static_cast<unsigned>(offset - offsetof(CMIPS, m_State)));
		return text;
	}

	ENTRY* Prepare(CMIPS& context, CBasicBlock* block)
	{
		uint32_t begin = block->GetBeginAddress(), end = block->GetEndAddress();
		auto& slot = g_verify.entries[{static_cast<const void*>(block), begin}];
		std::vector<uint32_t> code;
		for(uint32_t a = begin; a <= end; a += 4) code.push_back(context.m_pMemoryMap->GetInstruction(a));
		if(slot && (slot->end == end) && (slot->code == code)) return slot.get();
		slot = std::make_unique<ENTRY>();
		auto entry = slot.get();
		entry->begin = begin;
		entry->end = end;
		entry->code = std::move(code);
		CMipsJitter jitter(new Jitter::CCodeGen_AArch32());
		jitter.SetCaptureOnly(true);
		jitter.Begin();
		jitter.SetGuestFastRam(context.m_fastRamKind);
		block->CompileRange(&jitter);
		jitter.End();
		entry->ok = VuRec::ConvertCaptured(jitter, begin, end, entry->function, entry->error);
		if(!entry->ok)
		{
			g_verify.unsupported[entry->error]++;
			return entry;
		}
		for(const auto& inst : entry->function.insts)
			if(inst.op == VuRec::Op::Call) entry->hasCalls = true;
		g_verify.irCaptured += VuRec::CountInstructions(entry->function);
		if(g_verify.optimize) VuRec::Optimize(entry->function, g_verify.optStats);
		g_verify.irOptimized += VuRec::CountInstructions(entry->function);
		return entry;
	}

	void LogMismatch(const ENTRY& entry, const MIPSSTATE& before, const MIPSSTATE& interp, const MIPSSTATE& jit, const std::vector<uint32_t>& diffs,
	                 const VuRec::GUEST_TRACE& trace, const std::vector<size_t>& storeDiffs)
	{
		if(!g_verify.log) return;
		auto field = [](const MIPSSTATE& s, uint32_t offset) {
			uint32_t v;
			std::memcpy(&v, reinterpret_cast<const uint8_t*>(&s) + offset, 4);
			return v;
		};
		std::fprintf(g_verify.log, "=== mismatch: block %08X-%08X (execution %llu of it)\n", entry.begin, entry.end, static_cast<unsigned long long>(entry.executions));
		size_t stateBase = offsetof(CMIPS, m_State);
		for(size_t n = 0; n < diffs.size() && n < 24; n++)
		{
			uint32_t o = diffs[n];
			std::fprintf(g_verify.log, "  %-24s before %08X  eerec %08X  jit %08X\n", FieldName(static_cast<uint32_t>(o + stateBase)).c_str(), field(before, o),
			             field(interp, o), field(jit, o));
		}
		for(size_t n = 0; n < storeDiffs.size() && n < 8; n++)
		{
			const auto& store = trace.stores[storeDiffs[n]];
			std::fprintf(g_verify.log, "  store %zu (%u bytes): eerec", storeDiffs[n], store.size);
			for(uint32_t b = 0; b < store.size; b++) std::fprintf(g_verify.log, " %02X", store.bytes[b]);
			std::fprintf(g_verify.log, " / memory now");
			for(uint32_t b = 0; b < store.size; b++) std::fprintf(g_verify.log, " %02X", store.host[b]);
			std::fprintf(g_verify.log, "\n");
		}
		if(g_verify.logged <= 3) std::fprintf(g_verify.log, "%s", VuRec::Dump(entry.function).c_str());
		std::fflush(g_verify.log);
	}

	bool Hook(CMIPS& context, CBasicBlock* block)
	{
		g_verify.executions++;
		auto entry = Prepare(context, block);
		if(!entry->ok)
		{
			g_verify.notConverted++;
			return false;
		}
		if(entry->hasCalls)
		{
			g_verify.withCalls++;
			return false;
		}
		entry->executions++;
		MIPSSTATE before = context.m_State;
		VuRec::GUEST_TRACE trace;
		VuRec::g_guestTrace = &trace;
		VuRec::Interpret(entry->function, context);
		VuRec::g_guestTrace = nullptr;
		MIPSSTATE interp = context.m_State;
		context.m_State = before;
		block->Execute();
		if(trace.slowPath)
		{
			g_verify.slowPath++;
			return true;
		}
		g_verify.verified++;
		g_verify.guestInstructions += (entry->end - entry->begin) / 4 + 1;
		std::vector<uint32_t> diffs;
		auto a = reinterpret_cast<const uint8_t*>(&interp);
		auto b = reinterpret_cast<const uint8_t*>(&context.m_State);
		if(std::memcmp(a, b, sizeof(MIPSSTATE)) != 0)
		{
			for(uint32_t o = 0; o + 4 <= sizeof(MIPSSTATE); o += 4)
				if(std::memcmp(a + o, b + o, 4) != 0) diffs.push_back(o);
		}
		std::vector<size_t> storeDiffs;
		//The bytes memory must hold: every store replayed in order (later ones partly over earlier ones)
		std::map<uint8_t*, std::pair<uint8_t, size_t>> image; //host byte -> (value, store index)
		for(size_t n = 0; n < trace.stores.size(); n++)
		{
			const auto& store = trace.stores[n];
			for(uint32_t b = 0; b < store.size; b++) image[store.host + b] = {store.bytes[b], n};
		}
		for(const auto& [host, value] : image)
		{
			g_verify.storesCompared++;
			if(*host != value.first)
			{
				if(storeDiffs.empty() || (storeDiffs.back() != value.second)) storeDiffs.push_back(value.second);
			}
		}
		if(!diffs.empty() || !storeDiffs.empty())
		{
			g_verify.mismatches++;
			if(entry->mismatches++ == 0) g_verify.mismatchBlocks++;
			if((entry->mismatches <= 2) && (g_verify.mismatchBlocks <= 60))
			{
				g_verify.logged++;
				LogMismatch(*entry, before, interp, context.m_State, diffs, trace, storeDiffs);
			}
		}
		return true;
	}
}

void EeRec::StartVerify(const std::string& logPath, bool optimize)
{
	g_verify.optimize = optimize;
	g_verify.log = std::fopen(logPath.c_str(), "w");
	CMipsExecutor::g_eeBlockHook = &Hook;
}

std::string EeRec::VerifySummary()
{
	std::ostringstream out;
	auto& v = g_verify;
	out << "eerec verify" << (v.optimize ? " (optimized)" : "") << ": " << v.executions << " EE block executions, " << v.verified << " verified, "
	    << v.notConverted << " not converted, " << v.withCalls << " in blocks with helper calls, " << v.slowPath << " reached a memory handler; "
	    << v.mismatches << " mismatches in " << v.mismatchBlocks << " blocks; " << v.storesCompared << " stores compared\n";
	for(const auto& [why, n] : v.unsupported) out << "  not converted (" << n << " blocks): " << why << "\n";
	out << "  blocks: " << v.entries.size() << "; IR instructions (each block once): " << v.irCaptured << " captured, " << v.irOptimized << " optimized\n";
	const auto& s = v.optStats;
	out << "  optimizer: loads forwarded " << s.loadsForwarded << ", stores removed " << s.storesRemoved << ", folded " << s.folded << ", dead " << s.removed
	    << ", cse " << s.cse << ", promoted " << s.promoted << "\n";
	return out.str();
}
