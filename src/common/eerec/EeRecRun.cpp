// EeRec on the device (docs/EE_RECOMPILER.md): hot EE code compiled by VuRec's pipeline, installed in
// place of the JIT's blocks.
#include "EeRecRun.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <condition_variable>
#include <deque>
#include <thread>
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <sstream>
#include <vector>
#include "BasicBlock.h"
#include "JitCache.h"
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
bool EeRec::g_promote = false;
bool EeRec::g_inlineDispatch = true;
bool EeRec::g_quotaR9 = true;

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
		uint32_t cacheHits = 0, cacheStored = 0, cacheStale = 0, cacheUncacheable = 0;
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
			VuRec::g_promoteStraight = EeRec::g_promote;
			VuRec::g_noPromote = !EeRec::g_promote;
			VuRec::Optimize(m_ir, g_run.optStats);
			VuRec::g_promoteStraight = false;
			VuRec::g_noPromote = false;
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

		//Code compiled elsewhere (the background compiler) installed: the JIT chain function and its link slots
		void Install(const std::vector<uint8_t>& code, const VuRec::ARM_INFO& info)
		{
			SetNativeCode(code.data(), code.size(), info.chainEntry);
			if(info.linkSlots[0] >= 0) SetLinkSlot(LINK_SLOT_NEXT, static_cast<uint32>(info.linkSlots[0]), info.linkSlotDefaults[0]);
			if(info.linkSlots[1] >= 0) SetLinkSlot(LINK_SLOT_BRANCH, static_cast<uint32>(info.linkSlots[1]), info.linkSlotDefaults[1]);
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

	//Successors of a block (constant exits after the optimizer), by start and code: blocks are members
	//of many traces, the optimizer runs once for each
	struct SUCCESSORS
	{
		std::vector<uint32_t> code;
		std::vector<uint32_t> targets;
	};
	std::map<uint32, SUCCESSORS> g_successors;

	const std::vector<uint32_t>& Successors(CMIPS& context, uint32 begin, uint32 end, const VuRec::CFunction& f)
	{
		std::vector<uint32_t> code;
		for(uint32 a = begin; a <= end; a += 4) code.push_back(context.m_pMemoryMap->GetInstruction(a));
		auto& entry = g_successors[begin];
		if(!entry.code.empty() && (entry.code == code)) return entry.targets;
		VuRec::CFunction analysed = f;
		VuRec::OPT_STATS ignored;
		VuRec::Optimize(analysed, ignored);
		bool complete = false;
		entry.targets = VuRec::StaticSuccessors(analysed, complete, 0xFFFFFFFF);
		entry.code = std::move(code);
		return entry.targets;
	}

	//The trace: blocks reached from the start through exits to constant addresses (both ways of
	//branches, calls) and the return sites of calls, breadth first, code that has run only
	bool GatherMembers(CMIPS& context, uint32 address, const std::function<bool(uint32)>& excluded, std::vector<VuRec::CFunction>& members,
	                   std::vector<Tier2::RANGE>& ranges, uint32& firstEnd, uint32& firstBranch, uint32& instructions)
	{
		std::vector<uint32> work{address};
		std::set<uint32> seen{address};
		instructions = 0;
		firstEnd = 0;
		firstBranch = MIPS_INVALID_PC;
		for(size_t next = 0; (next < work.size()) && (members.size() < EeRec::g_maxMembers) && (instructions < 192); next++)
		{
			uint32 pc = work[next];
			if((pc != address) && ((pc & 3) || (pc < 0x100000) || excluded(pc))) continue;
			uint32 branch = MIPS_INVALID_PC;
			uint32 end = BlockEnd(context, pc, branch);
			VuRec::CFunction f;
			std::string why;
			if(!CaptureMember(context, pc, end, f, why))
			{
				if(pc == address)
				{
					g_run.failed[why]++;
					return false;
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
				//Successors from the block's branch: its static target, the fall-through of conditional
				//branches, the return site of calls (jr: none)
				std::vector<uint32> successors;
				if(branch == MIPS_INVALID_PC)
				{
					successors.push_back(end + 4);
				}
				else
				{
					uint32 opcode = context.m_pMemoryMap->GetInstruction(branch);
					uint32 primary = opcode >> 26, funct = opcode & 0x3F;
					uint32 target = context.m_pArch->GetInstructionEffectiveAddress(&context, branch, opcode);
					bool jump = (primary == 0x02) || (primary == 0x03) || ((primary == 0x00) && ((funct == 0x08) || (funct == 0x09)));
					bool call = (primary == 0x03) || ((primary == 0x00) && (funct == 0x09));
					if(target != MIPS_INVALID_PC) successors.push_back(target);
					if(!jump || call) successors.push_back(branch + 8);
				}
				for(uint32 s : successors)
				{
					if(seen.insert(s).second) work.push_back(s);
				}
			}
			members.push_back(std::move(f));
		}
		return true;
	}

	//Background compilation (run mode): the EE thread captures the members, a worker stitches, optimizes
	//and compiles them, then asks the executor for the address again; the block is installed then
	struct JOB
	{
		uint32 address = 0, firstEnd = 0, linkNext = 0, linkBranch = 0, instructions = 0;
		std::vector<VuRec::CFunction> members;
		std::vector<Tier2::RANGE> ranges;
		std::vector<uint32> code; //the members' guest code when captured (installed only if unchanged)
		CJitCache::KEY cacheKey;  //where the code goes in the persistent cache
		uint32 dispatchMask = 0;
		bool ok = false;
		std::string error;
		std::vector<uint8_t> arm;
		VuRec::ARM_INFO info;
		size_t irCaptured = 0, irOptimized = 0;
	};

	struct COMPILER
	{
		std::mutex mutex;
		std::condition_variable wake;
		std::deque<std::unique_ptr<JOB>> queue;
		std::map<uint32, std::unique_ptr<JOB>> done;
		std::set<uint32> inFlight;
		std::thread thread;
		CMIPS* context = nullptr;
		bool started = false;
	} g_compiler;

	std::vector<uint32> GuestCode(CMIPS& context, const std::vector<Tier2::RANGE>& ranges)
	{
		std::vector<uint32> code;
		for(const auto& r : ranges)
			for(uint32 a = r.begin; a <= r.end; a += 4) code.push_back(context.m_pMemoryMap->GetInstruction(a));
		return code;
	}

	//Persistent cache (Play's JIT cache file, its own category): a trace is found by its start and the
	//code of its first block; the record holds the members' ranges and guest code (checked before the
	//code is used: the trace may have been gathered over other code) then the ARM code, relocated
	constexpr uint32 CACHE_CATEGORY = 0x45455243; //EERC
	constexpr uint32 CACHE_VERSION = 1;

	CJitCache::KEY CacheKey(CMIPS& context, uint32 address)
	{
		uint32 branch = MIPS_INVALID_PC;
		uint32 end = BlockEnd(context, address, branch);
		uint64 h0 = 0xCBF29CE484222325ULL, h1 = 0x84222325CBF29CE4ULL;
		for(uint32 a = address; a <= end; a += 4)
		{
			uint32 word = context.m_pMemoryMap->GetInstruction(a);
			h0 = (h0 ^ word) * 0x100000001B3ULL;
			h1 = (h1 ^ (word + a)) * 0x100000001B3ULL;
		}
		CJitCache::KEY key;
		key.category = CACHE_CATEGORY;
		key.begin = address;
		key.size = (end - address) / 4 + 1;
		key.hints = CACHE_VERSION | (EeRec::g_maxMembers << 8) | (EeRec::g_promote << 16) | (EeRec::g_regions << 17) | (EeRec::g_singles << 18) |
		            (EeRec::g_inlineDispatch << 19) | (EeRec::g_quotaR9 << 20);
		key.hash.nD0 = h0;
		key.hash.nD1 = h1;
		return key;
	}

	void CacheStore(const JOB& job)
	{
		auto& cache = CJitCache::GetInstance();
		if(!cache.IsOpen()) return;
		std::vector<uint32> meta;
		meta.push_back(job.firstEnd);
		meta.push_back(job.instructions);
		meta.push_back(static_cast<uint32>(job.ranges.size()));
		for(const auto& r : job.ranges)
		{
			meta.push_back(r.begin);
			meta.push_back(r.end);
		}
		meta.insert(meta.end(), job.code.begin(), job.code.end());
		uint32 metaBytes = static_cast<uint32>((meta.size() + 1) * 4);
		CJitCache::ENTRY entry;
		entry.code.resize(metaBytes);
		uint32 words = static_cast<uint32>(meta.size());
		std::memcpy(entry.code.data(), &words, 4);
		std::memcpy(entry.code.data() + 4, meta.data(), meta.size() * 4);
		entry.code.insert(entry.code.end(), job.arm.begin(), job.arm.end());
		for(const auto& r : job.info.relocs)
		{
			CJitCache::RELOC reloc;
			reloc.offset = metaBytes + r.offset;
			reloc.type = (r.kind == VuRec::ARM_RELOC::THUNK) ? CJitCache::RELOC_THUNK : CJitCache::RELOC_MOVW_MOVT;
			if(!cache.Classify(r.target, reloc.range, reloc.rangeOffset))
			{
				g_run.cacheUncacheable++;
				return;
			}
			entry.relocs.push_back(reloc);
		}
		entry.linkEntryOffset = metaBytes + job.info.chainEntry;
		for(int s = 0; s < 2; s++) entry.trampolineOffset[s] = (job.info.linkSlots[s] >= 0) ? metaBytes + job.info.linkSlots[s] : ~0U;
		cache.Store(job.cacheKey, std::move(entry));
		g_run.cacheStored++;
	}

	void CompileJob(JOB& job)
	{
		std::vector<const VuRec::CFunction*> pointers;
		for(const auto& m : job.members) pointers.push_back(&m);
		VuRec::CFunction f = (job.members.size() == 1) ? job.members[0] : VuRec::StitchRegion(pointers, 0xFFFFFFFF);
		job.members.clear();
		job.irCaptured = VuRec::CountInstructions(f);
		VuRec::g_promoteStraight = EeRec::g_promote;
		VuRec::g_noPromote = !EeRec::g_promote;
		VuRec::OPT_STATS stats;
		VuRec::Optimize(f, stats);
		job.irOptimized = VuRec::CountInstructions(f);
		VuRec::ARM_OPTIONS options;
		options.jitChain = true;
		options.linkTargets[0] = reinterpret_cast<uintptr_t>(&NextBlockTrampoline);
		options.linkTargets[1] = reinterpret_cast<uintptr_t>(&BranchBlockTrampoline);
		options.linkPcs[0] = job.linkNext;
		options.linkPcs[1] = job.linkBranch;
		options.dispatch = reinterpret_cast<uintptr_t>(&RegionExitTrampoline);
		options.inlineDispatch = EeRec::g_inlineDispatch;
		options.quotaInR9 = EeRec::g_quotaR9;
		options.dispatchMask = job.dispatchMask;
		job.ok = VuRec::CompileArm(f, job.arm, job.error, &job.info, nullptr, &options);
		if(job.ok) CacheStore(job);
	}

	std::shared_ptr<CBasicBlock> CacheFind(CMIPS& context, uint32 address, const CJitCache::KEY& key, const std::function<bool(uint32)>& excluded,
	                                       std::vector<Tier2::RANGE>& ranges)
	{
		auto& cache = CJitCache::GetInstance();
		CJitCache::ENTRY entry;
		if(!cache.IsOpen() || !cache.Find(key, entry)) return nullptr;
		auto stale = [&]() -> std::shared_ptr<CBasicBlock> {
			g_run.cacheStale++;
			return nullptr;
		};
		const uint8* data = entry.code.data();
		auto word = [&](size_t n) {
			uint32 w = 0;
			std::memcpy(&w, data + n * 4, 4);
			return w;
		};
		if(entry.code.size() < 16) return stale();
		uint32 words = word(0);
		size_t metaBytes = (static_cast<size_t>(words) + 1) * 4;
		if((words < 3) || (metaBytes > entry.code.size())) return stale();
		uint32 firstEnd = word(1), instructions = word(2), count = word(3);
		if(4 + static_cast<size_t>(count) * 2 > static_cast<size_t>(words) + 1) return stale();
		std::vector<Tier2::RANGE> cachedRanges;
		size_t n = 4;
		for(uint32 r = 0; r < count; r++, n += 2)
		{
			Tier2::RANGE range;
			range.begin = word(n);
			range.end = word(n + 1);
			if((range.end < range.begin) || (range.end - range.begin > 0x1000)) return stale();
			if((range.begin != address) && excluded(range.begin)) return stale();
			cachedRanges.push_back(range);
		}
		//The guest code the trace was compiled from
		for(const auto& r : cachedRanges)
			for(uint32 a = r.begin; a <= r.end; a += 4, n++)
				if((n > words) || (context.m_pMemoryMap->GetInstruction(a) != word(n))) return stale();
		if(n != static_cast<size_t>(words) + 1) return stale();
		//The ARM code, relocated (pointers into this executable, chained thunks made here)
		std::vector<uint8_t> arm(entry.code.begin() + metaBytes, entry.code.end());
		for(const auto& reloc : entry.relocs)
		{
			if((reloc.offset < metaBytes) || (reloc.offset + 4 > entry.code.size())) return stale();
			uintptr_t value = cache.Resolve(reloc.range, reloc.rangeOffset);
			if(!value) return stale();
			if(reloc.type == CJitCache::RELOC_THUNK) value = Jitter::CCodeGen_AArch32::GetChainedThunk(value);
			CJitCache::ApplyReloc(arm.data(), reloc.type, reloc.offset - static_cast<uint32>(metaBytes), value);
		}
		VuRec::ARM_INFO info;
		info.chainEntry = entry.linkEntryOffset - static_cast<uint32>(metaBytes);
		for(int s = 0; s < 2; s++)
		{
			if(entry.trampolineOffset[s] == ~0U) continue;
			info.linkSlots[s] = static_cast<int32_t>(entry.trampolineOffset[s] - metaBytes);
			std::memcpy(&info.linkSlotDefaults[s], arm.data() + info.linkSlots[s], 4);
		}
		auto block = std::make_shared<CEeRecBlock>(context, address, firstEnd);
		block->Install(arm, info);
		ranges = cachedRanges;
		g_run.cacheHits++;
		g_run.built++;
		if(cachedRanges.size() > 1) g_run.regions++;
		else g_run.singles++;
		g_run.members += count;
		g_run.guestInstructions += instructions;
		g_run.armBytes += arm.size();
		g_run.linkSlots += (info.linkSlots[0] >= 0) + (info.linkSlots[1] >= 0);
		if((g_run.built & 63) == 0) EeRec::WriteRunSummary();
		return block;
	}

	void CompilerThread()
	{
		for(;;)
		{
			std::unique_ptr<JOB> job;
			{
				std::unique_lock<std::mutex> lock(g_compiler.mutex);
				g_compiler.wake.wait(lock, [] { return !g_compiler.queue.empty(); });
				job = std::move(g_compiler.queue.front());
				g_compiler.queue.pop_front();
			}
			CompileJob(*job);
			uint32 address = job->address;
			{
				std::lock_guard<std::mutex> lock(g_compiler.mutex);
				g_compiler.done[address] = std::move(job);
				g_compiler.inFlight.erase(address);
			}
			static_cast<CEeExecutor*>(g_compiler.context->m_executor.get())->RequestTier2(address);
		}
	}

	BasicBlockPtr BuildAsync(CMIPS& context, uint32 address, const std::function<bool(uint32)>& excluded, std::vector<Tier2::RANGE>& ranges, bool& pending)
	{
		if(!g_compiler.started)
		{
			//Thunks made here (the EE thread) before the worker looks them up
			Jitter::CCodeGen_AArch32::GetChainedThunk(reinterpret_cast<uintptr_t>(&NextBlockTrampoline));
			Jitter::CCodeGen_AArch32::GetChainedThunk(reinterpret_cast<uintptr_t>(&BranchBlockTrampoline));
			Jitter::CCodeGen_AArch32::GetChainedThunk(reinterpret_cast<uintptr_t>(&RegionExitTrampoline));
			g_compiler.context = &context;
			g_compiler.started = true;
			g_compiler.thread = std::thread(CompilerThread);
			g_compiler.thread.detach();
		}
		std::unique_ptr<JOB> ready;
		{
			std::lock_guard<std::mutex> lock(g_compiler.mutex);
			if(g_compiler.inFlight.count(address))
			{
				pending = true;
				return nullptr;
			}
			auto found = g_compiler.done.find(address);
			if(found != g_compiler.done.end())
			{
				ready = std::move(found->second);
				g_compiler.done.erase(found);
			}
		}
		if(ready && (GuestCode(context, ready->ranges) == ready->code))
		{
			if(!ready->ok)
			{
				g_run.failed[ready->error]++;
				return nullptr;
			}
			auto block = std::make_shared<CEeRecBlock>(context, address, ready->firstEnd);
			block->Install(ready->arm, ready->info);
			ranges = ready->ranges;
			g_run.built++;
			if(ready->ranges.size() > 1) g_run.regions++;
			else g_run.singles++;
			g_run.members += static_cast<uint32_t>(ready->ranges.size());
			g_run.guestInstructions += ready->instructions;
			g_run.irCaptured += ready->irCaptured;
			g_run.irOptimized += ready->irOptimized;
			g_run.armBytes += ready->arm.size();
			for(uint32_t n : ready->info.blockInstructions) g_run.armInstructions += n;
			g_run.linkSlots += (ready->info.linkSlots[0] >= 0) + (ready->info.linkSlots[1] >= 0);
			if((g_run.built & 63) == 0) EeRec::WriteRunSummary();
			return block;
		}
		//From the persistent cache, else captured now (the EE thread) and compiled by the worker
		CJitCache::KEY key = CacheKey(context, address);
		if(auto cached = CacheFind(context, address, key, excluded, ranges)) return cached;
		auto job = std::make_unique<JOB>();
		job->address = address;
		job->cacheKey = key;
		job->dispatchMask = context.m_indirectAddressMask;
		uint32 firstBranch = MIPS_INVALID_PC;
		if(!GatherMembers(context, address, excluded, job->members, job->ranges, job->firstEnd, firstBranch, job->instructions)) return nullptr;
		if((job->members.size() == 1) && !EeRec::g_singles)
		{
			g_run.failed["single block (eerec_singles=0)"]++;
			return nullptr;
		}
		job->linkNext = job->firstEnd + 4;
		job->linkBranch = 1;
		if(firstBranch != MIPS_INVALID_PC)
		{
			uint32 opcode = context.m_pMemoryMap->GetInstruction(firstBranch);
			uint32 target = context.m_pArch->GetInstructionEffectiveAddress(&context, firstBranch, opcode);
			if(target != MIPS_INVALID_PC) job->linkBranch = target;
		}
		job->code = GuestCode(context, job->ranges);
		{
			std::lock_guard<std::mutex> lock(g_compiler.mutex);
			g_compiler.inFlight.insert(address);
			g_compiler.queue.push_back(std::move(job));
		}
		g_compiler.wake.notify_one();
		pending = true;
		return nullptr;
	}

	BasicBlockPtr Build(CMIPS& context, uint32 address, const std::function<bool(uint32)>& excluded, std::vector<Tier2::RANGE>& ranges, bool& pending)
	{
		if(g_run.mode == EeRec::RUN_MODE::RUN) return BuildAsync(context, address, excluded, ranges, pending);
		std::vector<VuRec::CFunction> members;
		uint32 instructions = 0, firstEnd = 0, firstBranch = MIPS_INVALID_PC;
		std::string error;
		if(!GatherMembers(context, address, excluded, members, ranges, firstEnd, firstBranch, instructions)) return nullptr;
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

std::string EeRec::DebugTrace(CMIPS& context, uint32_t address, bool dumpIr)
{
	std::vector<VuRec::CFunction> members;
	std::vector<Tier2::RANGE> ranges;
	uint32 instructions = 0, firstEnd = 0, firstBranch = MIPS_INVALID_PC;
	if(!GatherMembers(context, address, [](uint32) { return false; }, members, ranges, firstEnd, firstBranch, instructions)) return "no trace\n";
	std::vector<const VuRec::CFunction*> pointers;
	size_t memberInsts = 0;
	for(const auto& m : members)
	{
		pointers.push_back(&m);
		memberInsts += VuRec::CountInstructions(m);
	}
	VuRec::CFunction f = (members.size() == 1) ? members[0] : VuRec::StitchRegion(pointers, 0xFFFFFFFF);
	size_t stitched = VuRec::CountInstructions(f);
	VuRec::g_promoteStraight = EeRec::g_promote;
	VuRec::g_noPromote = !EeRec::g_promote;
	VuRec::OPT_STATS stats;
	VuRec::Optimize(f, stats);
	VuRec::g_promoteStraight = false;
	VuRec::g_noPromote = false;
	size_t optimized = VuRec::CountInstructions(f);
	std::vector<uint8_t> code;
	std::string error;
	VuRec::ARM_INFO info;
	VuRec::ARM_OPTIONS options;
	options.jitChain = true;
	bool compiled = VuRec::CompileArm(f, code, error, &info, nullptr, &options);
	uint32_t inlineInstructions = 0;
	for(uint32_t n : info.blockInstructions) inlineInstructions += n;
	std::ostringstream out;
	out << std::hex << "trace " << address << std::dec << ": " << members.size() << " members, " << instructions << " EE instructions; IR " << memberInsts
	    << " in members, " << stitched << " stitched, " << optimized << " optimized; " << f.blocks.size() << " IR blocks; ARM "
	    << (compiled ? "" : ("refused: " + error + " ")) << inlineInstructions << " inline instructions, " << code.size() << " bytes\n";
	out << "  members:";
	for(const auto& r : ranges) out << std::hex << " " << r.begin << "-" << r.end << std::dec;
	out << "\n";
	if(dumpIr) out << VuRec::Dump(f);
	return out.str();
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
	out << "  persistent cache: " << r.cacheHits << " traces loaded, " << r.cacheStored << " stored, " << r.cacheStale << " stale (other code), "
	    << r.cacheUncacheable << " not storable\n";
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
