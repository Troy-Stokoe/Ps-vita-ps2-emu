// EeRec groundwork: the Jitter IR of EE blocks (Play's EE front end in the Vita app's modes),
// captured from an EE RAM dump and run through VuRec's converter (src/common/vurec). Reports,
// weighted by each block's share of EE samples, the Jitter operations and symbol types the EE
// front end makes and what the converter does not take yet. Nothing is executed: any host.
//
// Usage: eerec_dump eeram.bin ADDRESS[:WEIGHT] [...] [--print N] [--vu0-macro-flags]
//   One block per address (to its branch and delay slot, like the EE executor).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "MIPS.h"
#include "COP_SCU.h"
#include "COP_FPU.h"
#include "ee/COP_VU.h"
#include "ee/MA_EE.h"
#include "ee/EeBasicBlock.h"
#include "MipsJitter.h"
#include "Jitter_CodeGen_AArch32.h"
#include "Jitter_Statement.h"
#include "offsetof_def.h"
#include "Ps2Const.h"
#include "vurec/VuRecCapture.h"
#include "vurec/VuRecOpt.h"
#include "vurec/VuRecArm.h"
#include "vurec/VuRecRegion.h"
#include "eerec/EeRecRun.h"

namespace
{
	class CCaptureBlock : public CEeBasicBlock
	{
	public:
		using CEeBasicBlock::CEeBasicBlock;
		void Capture(CMipsJitter* jitter)
		{
			CompileRange(jitter);
		}
	};
}

int main(int argc, char** argv)
{
	if(argc < 3)
	{
		std::fprintf(stderr, "usage: %s eeram.bin ADDRESS[:WEIGHT] [...] [--print N] [--vu0-macro-flags]\n", argv[0]);
		return 2;
	}
	unsigned int print = 0;
	bool verbose = false;
	bool dumpIr = false;
	bool trace = false;
	std::string armDir;
	std::vector<std::pair<uint32, double>> addresses;
	for(int i = 2; i < argc; i++)
	{
		if(!std::strcmp(argv[i], "--print") && (i + 1 < argc)) print = std::atoi(argv[++i]);
		else if(!std::strcmp(argv[i], "--vu0-macro-flags")) CCOP_VU::g_macroFlagRuns = true;
		else if(!std::strcmp(argv[i], "--verbose")) verbose = true;
		else if(!std::strcmp(argv[i], "--ir")) dumpIr = true;
		else if(!std::strcmp(argv[i], "--trace")) trace = true; //the trace EeRec builds at each address
		else if(!std::strcmp(argv[i], "--arm-out") && (i + 1 < argc)) armDir = argv[++i];
		else if(!std::strcmp(argv[i], "--no-vu0-macro-flags")) CCOP_VU::g_macroFlagRuns = false;
		else
		{
			char* rest = nullptr;
			uint32 address = static_cast<uint32>(std::strtoul(argv[i], &rest, 16));
			double weight = (rest && *rest == ':') ? std::atof(rest + 1) : 1.0;
			addresses.emplace_back(address, weight);
		}
	}

	std::vector<uint8> ram(PS2::EE_RAM_SIZE);
	if(FILE* file = std::fopen(argv[1], "rb"))
	{
		size_t read = std::fread(ram.data(), 1, ram.size(), file);
		std::fclose(file);
		if(read != ram.size()) std::fprintf(stderr, "warning: %s is %zu bytes\n", argv[1], read);
	}
	else
	{
		std::fprintf(stderr, "cannot open %s\n", argv[1]);
		return 1;
	}

	CMIPS ee(MEMORYMAP_ENDIAN_LSBF, true);
	CMA_EE arch;
	CCOP_SCU scu(MIPS_REGSIZE_64);
	CCOP_FPU fpu(MIPS_REGSIZE_64);
	CCOP_VU vu(MIPS_REGSIZE_64);
	ee.m_pMemoryMap->InsertReadMap(0x00000000, PS2::EE_RAM_SIZE - 1, ram.data(), 0x00);
	ee.m_pMemoryMap->InsertWriteMap(0x00000000, PS2::EE_RAM_SIZE - 1, ram.data(), 0x00);
	ee.m_pMemoryMap->InsertInstructionMap(0x00000000, PS2::EE_RAM_SIZE - 1, ram.data(), 0x00);
	ee.m_pArch = &arch;
	ee.m_pCOP[0] = &scu;
	ee.m_pCOP[1] = &fpu;
	ee.m_pCOP[2] = &vu;
	ee.MapPages(0x00000000, PS2::EE_RAM_SIZE, ram.data());

	//The Vita app's modes (as jit_arm_dump)
	Jitter::CCodeGen_AArch32::SetChainedFrames(true);
	Jitter::CCodeGen_AArch32::SetGuestMemoryOps(true);
	Jitter::CCodeGen_AArch32::SetConservativeAllocation(false);
	ee.m_fastRamBase = ram.data();
	ee.m_fastRamKind = 1;
	Jitter::CCodeGen_AArch32::SetPinnedFields(offsetof(CMIPS, m_State.cycleQuota), offsetof(CMIPS, m_fastRamBase));
	CMA_MIPSIV::SetSignExtTracking(true);
	Jitter::CCodeGen_AArch32::SetExceptionPoison(offsetof(CMIPS, m_State.nHasException));
	CBasicBlock::EnableMemoryExceptionPoison(true);

	if(trace)
	{
		for(auto [start, weight] : addresses) std::fputs(EeRec::DebugTrace(ee, start & ~3U, dumpIr).c_str(), stdout);
		return 0;
	}
	std::map<std::string, double> ops, symbols, failures, armRefused;
	double armWeighted = 0, armGuestWeighted = 0, armWeight = 0;
	VuRec::OPT_STATS optStats;
	double weightTotal = 0, weightConverted = 0, statementsWeighted = 0, guestWeighted = 0;
	unsigned int printed = 0;
	for(auto [start, weight] : addresses)
	{
		start &= ~3U;
		uint32 end = start;
		for(uint32 address = start; address < start + 0x1000; address += 4)
		{
			uint32 opcode = ee.m_pMemoryMap->GetInstruction(address);
			auto type = arch.IsInstructionBranch(&ee, address, opcode);
			end = address;
			if(type == MIPS_BRANCH_NORMAL)
			{
				end = address + 4;
				break;
			}
			if(type == MIPS_BRANCH_NODELAY) break;
		}
		uint32 guest = ((end - start) / 4) + 1;
		CCaptureBlock block(ee, start, end, BLOCK_CATEGORY_PS2_EE);
		CMipsJitter jitter(new Jitter::CCodeGen_AArch32());
		jitter.SetCaptureOnly(true);
		jitter.Begin();
		jitter.SetGuestFastRam(ee.m_fastRamKind);
		block.Capture(&jitter);
		jitter.End();

		auto captured = jitter.GetCapturedBlocks();
		uint64 count = 0;
		for(const auto& cb : captured)
		{
			for(const auto& statement : *cb.statements)
			{
				count++;
				ops[std::to_string(static_cast<int>(statement.op))] += weight;
				statement.VisitOperands([&](const Jitter::SymbolRefPtr& ref, bool) {
					symbols[std::to_string(static_cast<int>(ref->GetSymbol()->m_type))] += weight;
				});
			}
		}
		statementsWeighted += count * weight;
		guestWeighted += guest * weight;
		weightTotal += weight;

		VuRec::CFunction function;
		std::string error;
		bool converted = VuRec::ConvertCaptured(jitter, start, end, function, error);
		if(converted) weightConverted += weight;
		else failures[error] += weight;
		uint32_t armInstructions = 0;
		if(converted)
		{
			{
				VuRec::CInst pc;
				pc.op = VuRec::Op::Const;
				pc.type = VuRec::Type::I32;
				pc.cst[0] = start;
				VuRec::ValueId pcId = function.Add(pc);
				VuRec::CInst store;
				store.op = VuRec::Op::StoreField;
				store.type = VuRec::Type::I32;
				store.offset = offsetof(CMIPS, m_State.nPC);
				store.a = pcId;
				VuRec::ValueId storeId = function.Add(store);
				function.blocks[0].insts.insert(function.blocks[0].insts.begin(), {pcId, storeId});
			}
			VuRec::Optimize(function, optStats);
			if(verbose)
			{
				bool complete = false;
				auto successors = VuRec::StaticSuccessors(function, complete, 0xFFFFFFFF);
				std::printf("  successors (%s):", complete ? "complete" : "incomplete");
				for(uint32_t t : successors) std::printf(" %08X", t);
				std::printf("\n");
			}
			if(dumpIr) std::printf("%s", VuRec::Dump(function).c_str());
			std::vector<uint8_t> code;
			std::string armError;
			VuRec::ARM_INFO info;
			if(VuRec::CompileArm(function, code, armError, &info))
			{
				//Without the prologue: the code a chain of blocks runs per block
				for(uint32_t n : info.blockInstructions) armInstructions += n; //inline code only (out of line slow paths excluded)
				armWeighted += armInstructions * weight;
				armGuestWeighted += guest * weight;
				armWeight += weight;
				if(!armDir.empty())
				{
					char path[1024];
					std::snprintf(path, sizeof(path), "%s/%08X.bin", armDir.c_str(), start);
					if(FILE* out = std::fopen(path, "wb"))
					{
						std::fwrite(code.data(), 1, code.size(), out);
						std::fclose(out);
					}
				}
			}
			else
			{
				armRefused[armError] += weight;
			}
		}
		std::printf("%08X %08X %u guest, %llu statements, %zu basic blocks, weight %.2f: %s\n", start, end, guest,
		            static_cast<unsigned long long>(count), captured.size(), weight, converted ? "converted" : error.c_str());
		if(printed < print)
		{
			printed++;
			for(const auto& cb : captured)
			{
				std::printf("--- basic block %u\n", cb.id);
				std::ostringstream out;
				Jitter::DumpStatementList(out, *cb.statements);
				std::fputs(out.str().c_str(), stdout);
			}
		}
	}
	std::printf("\nweight %.2f; converted %.2f (%.1f%%); Jitter statements per EE instruction %.2f\n", weightTotal, weightConverted,
	            weightTotal ? 100.0 * weightConverted / weightTotal : 0.0, guestWeighted ? statementsWeighted / guestWeighted : 0.0);
	auto printSorted = [](const char* title, const std::map<std::string, double>& m, double total) {
		std::vector<std::pair<double, std::string>> sorted;
		for(const auto& [name, n] : m) sorted.emplace_back(n, name);
		std::sort(sorted.rbegin(), sorted.rend());
		std::printf("%s\n", title);
		for(const auto& [n, name] : sorted) std::printf("  %6.2f%%  %s\n", total ? 100.0 * n / total : 0.0, name.c_str());
	};
	double opsTotal = 0;
	for(const auto& [k, v] : ops) opsTotal += v;
	printSorted("Jitter operations (by number, weighted):", ops, opsTotal);
	double symTotal = 0;
	for(const auto& [k, v] : symbols) symTotal += v;
	printSorted("symbol types (weighted):", symbols, symTotal);
	printSorted("not converted (share of weight):", failures, weightTotal);
	std::printf("EeRec ARM code (optimized, VuRec back end, no prologue): %.2f instructions per EE instruction over %.1f%% of the weight\n",
	            armGuestWeighted ? armWeighted / armGuestWeighted : 0.0, weightTotal ? 100.0 * armWeight / weightTotal : 0.0);
	printSorted("ARM back end refused (share of weight):", armRefused, weightTotal);
	return 0;
}
