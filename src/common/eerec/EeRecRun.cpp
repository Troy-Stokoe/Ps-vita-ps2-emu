// EeRec on the device (docs/EE_RECOMPILER.md): hot EE code compiled by VuRec's pipeline, installed in
// place of the JIT's blocks.
#include "EeRecRun.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <sstream>
#include <vector>
#include "BasicBlock.h"
#include "MIPS.h"
#include "MipsJitter.h"
#include "MemoryFunction.h"
#include "MemStream.h"
#include "AArch32Assembler.h"
#include "Jitter_CodeGen_AArch32.h"
#include "offsetof_def.h"
#include "ee/EeBasicBlock.h"
#include "ee/EeExecutor.h"
#include "vurec/VuRecArm.h"
#include "vurec/VuRecCapture.h"
#include "vurec/VuRecInterp.h"
#include "vurec/VuRecOpt.h"
#include "vurec/VuRecRegion.h"

bool EeRec::g_regions = true;
bool EeRec::g_singles = true;
uint32_t EeRec::g_maxMembers = 8;

namespace
{
	struct RUN
	{
		EeRec::RUN_MODE mode = EeRec::RUN_MODE::RUN;
		std::string directory;
		FILE* log = nullptr;
		uint32_t built = 0, regions = 0, singles = 0, linkSlots = 0, loops = 0, members = 0;
		uint64_t guestInstructions = 0, armBytes = 0, irCaptured = 0, irOptimized = 0, armInstructions = 0;
		std::map<std::string, uint32_t> failed; //reason -> starts
		uint64_t executions = 0, verified = 0, slowPath = 0, mismatches = 0, ulpMismatches = 0, logged = 0;
		VuRec::OPT_STATS optStats;
	} g_run;

	typedef CAArch32Assembler ASM;

	alignas(16) const uint32_t g_clampMasks[8] = {0x7F7FFFFF, 0x7F7FFFFF, 0x7F7FFFFF, 0x7F7FFFFF, 0xFF7FFFFF, 0xFF7FFFFF, 0xFF7FFFFF, 0xFF7FFFFF};

	void LoadConst(ASM& a, ASM::REGISTER r, uint32_t value)
	{
		a.Movw(r, static_cast<uint16>(value & 0xFFFF));
		if(value >> 16) a.Movt(r, static_cast<uint16>(value >> 16));
	}

	//A block of EeRec code. Its native code (the JIT's conventions) is a stub: the chained frame's
	//prolog (entered from C++), the link entry (entered from linked blocks with the quota in r9),
	//a call of the EeRec function, then the indirect dispatch (or the epilog: quota spent, exception)
	class CEeRecBlock : public CBasicBlock
	{
	public:
		CEeRecBlock(CMIPS& context, uint32 begin, uint32 end)
		    : CBasicBlock(context, begin, end, BLOCK_CATEGORY_PS2_EE)
		{
		}

		//The trace: its members' code (members[0] is this block), stitched (exits to a member go on there)
		bool Build(std::vector<VuRec::CFunction>& members, uint32 linkNext, uint32 linkBranch, std::string& error)
		{
			std::vector<const VuRec::CFunction*> pointers;
			for(const auto& m : members) pointers.push_back(&m);
			m_ir = (members.size() == 1) ? members[0] : VuRec::StitchRegion(pointers, 0xFFFFFFFF);
			m_linkNext = linkNext;
			m_linkBranch = linkBranch;
			//Checking: the reference is the stitched code before the optimizer (it checks the optimizer too)
			if(g_run.mode == EeRec::RUN_MODE::VERIFY) m_reference = m_ir;
			g_run.irCaptured += VuRec::CountInstructions(m_ir);
			//Fields as SSA values across the whole trace, stored where it leaves
			VuRec::g_promoteStraight = true;
			VuRec::Optimize(m_ir, g_run.optStats);
			VuRec::g_promoteStraight = false;
			g_run.irOptimized += VuRec::CountInstructions(m_ir);
			std::vector<uint8_t> code;
			VuRec::ARM_INFO info;
			if(g_run.mode == EeRec::RUN_MODE::RUN)
			{
				//Code in the JIT's chained frame: linked blocks jump straight into it
				VuRec::ARM_OPTIONS options;
				options.jitChain = true;
				options.linkTargets[0] = reinterpret_cast<uintptr_t>(&NextBlockTrampoline);
				options.linkTargets[1] = reinterpret_cast<uintptr_t>(&BranchBlockTrampoline);
				//The executor links the slots to this block's own next and branch targets: other members' exits
				//go through the indirect dispatch
				options.linkPcs[0] = m_linkNext;
				options.linkPcs[1] = m_linkBranch;
				options.dispatch = reinterpret_cast<uintptr_t>(&RegionExitTrampoline);
				if(!VuRec::CompileArm(m_ir, code, error, &info, nullptr, &options)) return false;
				for(uint32_t n : info.blockInstructions) g_run.armInstructions += n;
				g_run.armBytes += code.size();
				SetNativeCode(code.data(), code.size(), info.chainEntry);
				if(info.linkSlots[0] >= 0) SetLinkSlot(LINK_SLOT_NEXT, static_cast<uint32>(info.linkSlots[0]), info.linkSlotDefaults[0]);
				if(info.linkSlots[1] >= 0) SetLinkSlot(LINK_SLOT_BRANCH, static_cast<uint32>(info.linkSlots[1]), info.linkSlotDefaults[1]);
				g_run.linkSlots += (info.linkSlots[0] >= 0) + (info.linkSlots[1] >= 0);
				m_ir = VuRec::CFunction();
				return true;
			}
			if(!VuRec::CompileArm(m_ir, code, error, &info)) return false;
			for(uint32_t n : info.blockInstructions) g_run.armInstructions += n;
			m_code = CMemoryFunction(code.data(), code.size());
			g_run.armBytes += code.size();
			MakeStub();
			if(g_run.mode != EeRec::RUN_MODE::VERIFY) m_ir = VuRec::CFunction(); //kept for checking only
			return true;
		}

		void Execute() override
		{
			if(g_run.mode == EeRec::RUN_MODE::VERIFY)
			{
				Verify();
				return;
			}
			CBasicBlock::Execute();
		}

	private:
		void MakeStub()
		{
			Framework::CMemStream stream;
			ASM a;
			a.SetStream(&stream);
			auto slowExit = a.CreateLabel();
			//Prolog (CCodeGen_AArch32::Emit_Prolog, chained; as Tier2.cpp)
			a.Stmdb(ASM::rSP, 0x4FF0); //push {r4-r11, lr}
			a.Vpush(ASM::d8, 8);
			a.Mov(ASM::r11, ASM::r0);
			a.Ldr(ASM::r9, ASM::r11, ASM::MakeImmediateLdrAddress(offsetof(CMIPS, m_State.cycleQuota)));
			a.Ldr(ASM::r10, ASM::r11, ASM::MakeImmediateLdrAddress(offsetof(CMIPS, m_fastRamBase)));
			LoadConst(a, ASM::r1, static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&g_clampMasks[0])));
			a.Vld1_32x4(ASM::q6, ASM::r1);
			LoadConst(a, ASM::r1, static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&g_clampMasks[4])));
			a.Vld1_32x4(ASM::q7, ASM::r1);
			a.Mov(ASM::r0, ASM::rSP);
			a.Bic(ASM::rSP, ASM::rSP, ASM::MakeImmediateAluOperand(0xF, 0));
			a.Sub(ASM::rSP, ASM::rSP, ASM::MakeImmediateAluOperand(0xC, 0));
			a.Stmdb(ASM::rSP, 1 << ASM::r0);
			a.Sub(ASM::rSP, ASM::rSP, ASM::MakeImmediateAluOperand(0x2, 12)); //0x200
			uint32_t linkEntry = static_cast<uint32_t>(stream.GetSize());
			if(g_run.mode == EeRec::RUN_MODE::VERIFY)
			{
				//Checking: back to the executor, which calls Execute
				LoadConst(a, ASM::r12, m_begin);
				a.Str(ASM::r12, ASM::r11, ASM::MakeImmediateLdrAddress(offsetof(CMIPS, m_State.nPC)));
				a.BCc(ASM::CONDITION_AL, slowExit);
			}
			else
			{
				a.Str(ASM::r9, ASM::r11, ASM::MakeImmediateLdrAddress(offsetof(CMIPS, m_State.cycleQuota)));
				a.Mov(ASM::r0, ASM::r11);
				LoadConst(a, ASM::r12, static_cast<uint32_t>(reinterpret_cast<uintptr_t>(m_code.GetCode())));
				a.Blx(ASM::r12);
				a.Ldr(ASM::r9, ASM::r11, ASM::MakeImmediateLdrAddress(offsetof(CMIPS, m_State.cycleQuota)));
				a.Ldr(ASM::r12, ASM::r11, ASM::MakeImmediateLdrAddress(offsetof(CMIPS, m_State.nHasException)));
				a.Cmp(ASM::r12, ASM::MakeImmediateAluOperand(0, 0));
				a.BCc(ASM::CONDITION_NE, slowExit);
				a.Cmp(ASM::r9, ASM::MakeImmediateAluOperand(0, 0));
				a.BCc(ASM::CONDITION_LE, slowExit);
				//The next block: the indirect dispatch (nPC was stored by the code)
				uintptr_t thunk = Jitter::CCodeGen_AArch32::GetChainedThunk(reinterpret_cast<uintptr_t>(&RegionExitTrampoline));
				LoadConst(a, ASM::r12, static_cast<uint32_t>(thunk));
				a.Bx(ASM::r12);
			}
			//Back to the executor (as Tier2.cpp: the quota poison undone, the quota flag, the epilog)
			a.MarkLabel(slowExit);
			{
				auto noPoison = a.CreateLabel();
				a.Cmp(ASM::r9, ASM::MakeImmediateAluOperand(0x0E, 2)); //0xE0000000
				a.BCc(ASM::CONDITION_GE, noPoison);
				a.Add(ASM::r9, ASM::r9, ASM::MakeImmediateAluOperand(0x01, 1)); //0x40000000
				a.MarkLabel(noPoison);
				a.Ldr(ASM::rLR, ASM::r11, ASM::MakeImmediateLdrAddress(offsetof(CMIPS, m_State.nHasException)));
				a.Cmp(ASM::r9, ASM::MakeImmediateAluOperand(0, 0));
				a.Or(ASM::CONDITION_LE, ASM::rLR, ASM::rLR, ASM::MakeImmediateAluOperand(0x80, 0));
				a.Str(ASM::rLR, ASM::r11, ASM::MakeImmediateLdrAddress(offsetof(CMIPS, m_State.nHasException)));
				a.Str(ASM::r9, ASM::r11, ASM::MakeImmediateLdrAddress(offsetof(CMIPS, m_State.cycleQuota)));
				a.Add(ASM::rSP, ASM::rSP, ASM::MakeImmediateAluOperand(0x2, 12)); //0x200
				a.Ldmia(ASM::rSP, 1 << ASM::r3);
				a.Mov(ASM::rSP, ASM::r3);
				a.Vpop(ASM::d8, 8);
				a.Ldmia(ASM::rSP, 0x4FF0);
				a.Bx(ASM::rLR);
			}
			a.ResolveLabelReferences();
			SetNativeCode(stream.GetBuffer(), stream.GetSize(), linkEntry);
		}

		void Verify()
		{
			auto& state = m_context.m_State;
			g_run.executions++;
			MIPSSTATE before = state;
			VuRec::GUEST_TRACE trace;
			VuRec::g_guestTrace = &trace;
			VuRec::Interpret(m_reference, m_context);
			VuRec::g_guestTrace = nullptr;
			MIPSSTATE interp = state;
			state = before;
			reinterpret_cast<int (*)(CMIPS*)>(m_code.GetCode())(&m_context);
			if(trace.slowPath)
			{
				g_run.slowPath++;
				return;
			}
			g_run.verified++;
			std::vector<uint32_t> diffs;
			auto x = reinterpret_cast<const uint8_t*>(&interp);
			auto y = reinterpret_cast<const uint8_t*>(&state);
			if(std::memcmp(x, y, sizeof(MIPSSTATE)) != 0)
				for(uint32_t o = 0; o + 4 <= sizeof(MIPSSTATE); o += 4)
					if(std::memcmp(x + o, y + o, 4) != 0) diffs.push_back(o);
			std::map<uint8_t*, uint8_t> image;
			for(const auto& store : trace.stores)
				for(uint32_t b = 0; b < store.size; b++) image[store.host + b] = store.bytes[b];
			uint32_t storeDiffs = 0;
			for(const auto& [host, value] : image)
				if(*host != value) storeDiffs++;
			if(diffs.empty() && !storeDiffs) return;
			//Float results a few units apart only: the reference's scalar C++ runs in the EE's FPU rounding mode
			//(toward zero) where NEON rounds to nearest, as the JIT
			bool ulps = !storeDiffs;
			for(uint32_t o : diffs)
			{
				int32_t vi, va;
				std::memcpy(&vi, x + o, 4);
				std::memcpy(&va, y + o, 4);
				int64_t d = static_cast<int64_t>(vi) - static_cast<int64_t>(va);
				if((d > 8) || (d < -8)) ulps = false;
			}
			if(ulps)
			{
				g_run.ulpMismatches++;
				return;
			}
			g_run.mismatches++;
			if(g_run.log && (m_mismatches++ < 2) && (g_run.logged++ < 60))
			{
				std::fprintf(g_run.log, "MISMATCH %08X-%08X: %u stored bytes differ\n", m_begin, m_end, storeDiffs);
				for(size_t n = 0; n < diffs.size() && n < 16; n++)
				{
					uint32_t o = diffs[n], vb, vi, va;
					std::memcpy(&vb, reinterpret_cast<const uint8_t*>(&before) + o, 4);
					std::memcpy(&vi, x + o, 4);
					std::memcpy(&va, y + o, 4);
					std::fprintf(g_run.log, "  state+%u before %08X interp %08X arm %08X\n", o, vb, vi, va);
				}
				std::fflush(g_run.log);
			}
			if((g_run.verified & 0xFFFFF) == 0) EeRec::WriteRunSummary();
		}

		VuRec::CFunction m_ir;
		CMemoryFunction m_code;
		uint32 m_linkNext = 0, m_linkBranch = 0;
		VuRec::CFunction m_reference;
		uint32_t m_mismatches = 0;
	};

	//A block's end: its first branch and the delay slot (as the executor partitions code); also the branch
	uint32 BlockEnd(CMIPS& context, uint32 begin, uint32& branch)
	{
		branch = MIPS_INVALID_PC;
		for(uint32 scan = begin; scan < begin + 0x1000; scan += 4)
		{
			uint32 opcode = context.m_pMemoryMap->GetInstruction(scan);
			auto type = context.m_pArch->IsInstructionBranch(&context, scan, opcode);
			if(type == MIPS_BRANCH_NORMAL)
			{
				branch = scan;
				return scan + 4;
			}
			if(type == MIPS_BRANCH_NODELAY) return scan;
		}
		return begin + 0xFFC;
	}

	//One block's code (CEeBasicBlock's front end), entered with nPC at its start (said first, so exits fold)
	bool CaptureMember(CMIPS& context, uint32 begin, uint32 end, VuRec::CFunction& f, std::string& error)
	{
		CMipsJitter jitter(new Jitter::CCodeGen_AArch32());
		jitter.SetCaptureOnly(true);
		jitter.Begin();
		jitter.SetGuestFastRam(context.m_fastRamKind);
		CEeBasicBlock block(context, begin, end, BLOCK_CATEGORY_PS2_EE);
		block.CompileRange(&jitter);
		jitter.End();
		if(!VuRec::ConvertCaptured(jitter, begin, end, f, error)) return false;
		VuRec::CInst pc;
		pc.op = VuRec::Op::Const;
		pc.type = VuRec::Type::I32;
		pc.cst[0] = begin;
		VuRec::ValueId pcId = f.Add(pc);
		VuRec::CInst store;
		store.op = VuRec::Op::StoreField;
		store.type = VuRec::Type::I32;
		store.offset = offsetof(CMIPS, m_State.nPC);
		store.a = pcId;
		VuRec::ValueId storeId = f.Add(store);
		auto& entry = f.blocks[0].insts;
		entry.insert(entry.begin(), {pcId, storeId});
		return true;
	}

	BasicBlockPtr Build(CMIPS& context, uint32 address, const std::function<bool(uint32)>& excluded, std::vector<Tier2::RANGE>& ranges)
	{
		//The trace: blocks reached from the start through exits to constant addresses (both ways of
		//branches, calls) and the return sites of calls, breadth first, code that has run only
		std::vector<VuRec::CFunction> members;
		std::vector<uint32> work{address};
		std::set<uint32> seen{address};
		uint32 instructions = 0;
		uint32 firstEnd = 0, firstBranch = MIPS_INVALID_PC;
		std::string error;
		for(size_t next = 0; (next < work.size()) && (members.size() < EeRec::g_maxMembers) && (instructions < 192); next++)
		{
			uint32 pc = work[next];
			if((pc != address) && excluded(pc)) continue;
			uint32 branch = MIPS_INVALID_PC;
			uint32 end = BlockEnd(context, pc, branch);
			VuRec::CFunction f;
			std::string why;
			if(!CaptureMember(context, pc, end, f, why))
			{
				if(pc == address)
				{
					g_run.failed[why]++;
					return nullptr;
				}
				continue;
			}
			if(pc == address)
			{
				firstEnd = end;
				firstBranch = branch;
			}
			instructions += (end - pc) / 4 + 1;
			ranges.push_back({pc, end});
			if(EeRec::g_regions)
			{
				VuRec::CFunction analysed = f;
				VuRec::OPT_STATS ignored;
				VuRec::Optimize(analysed, ignored);
				bool complete = false;
				auto successors = VuRec::StaticSuccessors(analysed, complete, 0xFFFFFFFF);
				//A call comes back after its delay slot
				if(branch != MIPS_INVALID_PC)
				{
					uint32 opcode = context.m_pMemoryMap->GetInstruction(branch);
					bool call = ((opcode >> 26) == 0x03) || (((opcode >> 26) == 0x00) && ((opcode & 0x3F) == 0x09));
					if(call) successors.push_back(branch + 8);
				}
				for(uint32 s : successors)
				{
					if(seen.insert(s).second) work.push_back(s);
				}
			}
			members.push_back(std::move(f));
		}
		if((members.size() == 1) && !EeRec::g_singles)
		{
			g_run.failed["single block (eerec_singles=0)"]++;
			return nullptr;
		}
		//The executor links this block's slots to its own block's next address and branch target
		uint32 linkNext = firstEnd + 4;
		uint32 linkBranch = 1; //no static branch: no exit matches
		if(firstBranch != MIPS_INVALID_PC)
		{
			uint32 opcode = context.m_pMemoryMap->GetInstruction(firstBranch);
			uint32 target = context.m_pArch->GetInstructionEffectiveAddress(&context, firstBranch, opcode);
			if(target != MIPS_INVALID_PC) linkBranch = target;
		}
		auto block = std::make_shared<CEeRecBlock>(context, address, firstEnd);
		if(!block->Build(members, linkNext, linkBranch, error))
		{
			g_run.failed[error]++;
			return nullptr;
		}
		g_run.built++;
		if(members.size() > 1) g_run.regions++;
		else g_run.singles++;
		g_run.members += static_cast<uint32_t>(members.size());
		g_run.guestInstructions += instructions;
		if((g_run.built & 63) == 0) EeRec::WriteRunSummary();
		return block;
	}
}

void EeRec::StartRun(RUN_MODE mode, const std::string& directory)
{
	g_run.mode = mode;
	g_run.directory = directory;
	if(mode == RUN_MODE::VERIFY) g_run.log = std::fopen((directory + "eerec_verify.txt").c_str(), "w");
	CEeExecutor::g_eerecBuild = &Build;
}

std::string EeRec::RunSummary()
{
	std::ostringstream out;
	auto& r = g_run;
	out << "eerec " << ((r.mode == RUN_MODE::VERIFY) ? "verify" : "run") << ": " << r.built << " blocks built (" << r.regions << " traces of " << r.members << " blocks in all, " << r.singles
	    << " single blocks), " << r.guestInstructions << " EE instructions, " << r.armBytes / 1024 << " KB of code; IR " << r.irCaptured << " captured, "
	    << r.irOptimized << " optimized; " << r.linkSlots << " link slots, " << r.loops << " looping on their start; inline ARM instructions per EE instruction "
	    << (r.guestInstructions ? static_cast<double>(r.armInstructions) / r.guestInstructions : 0.0) << "\n";
	for(const auto& [why, n] : r.failed) out << "  not built (" << n << "): " << why << "\n";
	if(r.mode == RUN_MODE::VERIFY)
		out << "  verify: " << r.executions << " executions, " << r.verified << " compared, " << r.slowPath << " reached a memory handler, " << r.mismatches
		    << " mismatches, " << r.ulpMismatches << " with float results a few units apart only\n";
	return out.str();
}

void EeRec::WriteRunSummary()
{
	if(FILE* file = std::fopen((g_run.directory + "eerec_summary.txt").c_str(), "w"))
	{
		std::fputs(RunSummary().c_str(), file);
		std::fclose(file);
	}
}
