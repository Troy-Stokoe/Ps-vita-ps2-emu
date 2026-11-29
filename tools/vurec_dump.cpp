// VuRec tooling: the Jitter IR Play's VU front end makes for VU blocks, captured before the Jitter's own
// optimizer runs (the input of the VuRec compiler, src/common/vurec). Reads the blocks of a PC run's
// vublocks.txt (--vu-block-counts: range, executions, code) and prints either every block's statements
// (--print N: the N heaviest) or a histogram of operations and symbol types over the top blocks,
// weighted by executions.
//
// Usage: vurec_dump vublocks.txt [--top N] [--print N]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "MIPS.h"
#include "ee/MA_VU.h"
#include "ee/VuBasicBlock.h"
#include "MipsJitter.h"
#include "Jitter_CodeGen_AArch32.h"
#include "Jitter_Statement.h"
#include "Ps2Const.h"

namespace
{
	class CCaptureBlock : public CVuBasicBlock
	{
	public:
		using CVuBasicBlock::CVuBasicBlock;
		void Capture(CMipsJitter* jitter)
		{
			CompileRange(jitter);
		}
	};

	struct BLOCK
	{
		uint32 begin = 0;
		uint32 end = 0;
		uint64 executions = 0;
		std::vector<uint32> code;
	};

	std::vector<BLOCK> LoadBlocks(const char* path)
	{
		std::vector<BLOCK> blocks;
		std::ifstream file(path);
		std::string line;
		std::getline(file, line);
		while(std::getline(file, line))
		{
			std::istringstream fields(line);
			std::string b, e, n, code;
			fields >> b >> e >> n >> code;
			BLOCK block;
			block.begin = std::strtoul(b.c_str(), nullptr, 16);
			block.end = std::strtoul(e.c_str(), nullptr, 16);
			block.executions = std::strtoull(n.c_str(), nullptr, 10);
			for(size_t i = 0; i + 8 <= code.size(); i += 8) block.code.push_back(std::strtoul(code.substr(i, 8).c_str(), nullptr, 16));
			blocks.push_back(block);
		}
		return blocks;
	}
}

int main(int argc, char** argv)
{
	if(argc < 2)
	{
		std::fprintf(stderr, "usage: %s vublocks.txt [--top N] [--print N]\n", argv[0]);
		return 1;
	}
	unsigned int top = 40, print = 0;
	for(int i = 2; i < argc; i++)
	{
		if(!std::strcmp(argv[i], "--top") && (i + 1 < argc)) top = std::atoi(argv[++i]);
		else if(!std::strcmp(argv[i], "--print") && (i + 1 < argc)) print = std::atoi(argv[++i]);
	}
	auto blocks = LoadBlocks(argv[1]);
	std::stable_sort(blocks.begin(), blocks.end(), [](const BLOCK& a, const BLOCK& b) {
		return a.executions * a.code.size() > b.executions * b.code.size();
	});
	if(blocks.size() > top) blocks.resize(top);

	// The Vita app's modes (CEmuSession::SetSafeJit(false))
	Jitter::CCodeGen_AArch32::SetChainedFrames(true);
	Jitter::CCodeGen_AArch32::SetGuestMemoryOps(true);
	Jitter::CCodeGen_AArch32::SetConservativeAllocation(false);

	std::map<std::string, uint64> ops, symbols;
	uint64 statementsTotal = 0;
	unsigned int printed = 0;
	for(const auto& b : blocks)
	{
		std::vector<uint8> micro(PS2::MICROMEM1SIZE), data(PS2::VUMEM1SIZE);
		for(size_t i = 0; i < b.code.size(); i++) std::memcpy(micro.data() + b.begin + i * 4, &b.code[i], 4);
		CMIPS vu1(MEMORYMAP_ENDIAN_LSBF);
		CMA_VU arch(PS2::VUMEM1SIZE - 1);
		vu1.m_pMemoryMap->InsertReadMap(0x00000000, 0x00003FFF, data.data(), 0x00);
		vu1.m_pMemoryMap->InsertWriteMap(0x00000000, 0x00003FFF, data.data(), 0x00);
		vu1.m_pMemoryMap->InsertInstructionMap(0x00000000, 0x00003FFF, micro.data(), 0x01);
		vu1.m_pArch = &arch;
		vu1.m_pAddrTranslator = CMIPS::TranslateAddress64;
		vu1.m_vuMem = data.data();

		CCaptureBlock block(vu1, b.begin, b.end, BLOCK_CATEGORY_PS2_VU);
		CMipsJitter jitter(new Jitter::CCodeGen_AArch32());
		jitter.SetCaptureOnly(true);
		jitter.Begin();
		block.Capture(&jitter);
		jitter.End();

		auto captured = jitter.GetCapturedBlocks();
		uint64 count = 0;
		for(const auto& cb : captured)
		{
			for(const auto& statement : *cb.statements)
			{
				count++;
				ops[std::to_string(static_cast<int>(statement.op))] += b.executions;
				statement.VisitOperands([&](const Jitter::SymbolRefPtr& ref, bool) {
					symbols[std::to_string(static_cast<int>(ref->GetSymbol()->m_type))] += b.executions;
				});
			}
		}
		statementsTotal += count * b.executions;
		if(printed < print)
		{
			printed++;
			std::printf("=== block %04X-%04X, %llu executions, %llu statements in %zu basic blocks\n", b.begin, b.end,
			            static_cast<unsigned long long>(b.executions), static_cast<unsigned long long>(count), captured.size());
			for(const auto& cb : captured)
			{
				std::printf("--- basic block %u\n", cb.id);
				std::ostringstream out;
				Jitter::DumpStatementList(out, *cb.statements);
				std::fputs(out.str().c_str(), stdout);
			}
		}
	}
	std::printf("statements (weighted by executions): %llu\n", static_cast<unsigned long long>(statementsTotal));
	std::vector<std::pair<uint64, std::string>> sorted;
	for(const auto& [name, n] : ops) sorted.emplace_back(n, name);
	std::sort(sorted.rbegin(), sorted.rend());
	for(const auto& [n, name] : sorted) std::printf("  op %-24s %6.2f%%\n", name.c_str(), 100.0 * n / statementsTotal);
	for(const auto& [type, n] : symbols) std::printf("  symbol type %s: %llu\n", type.c_str(), static_cast<unsigned long long>(n));
	return 0;
}
