// VuRec AArch32/NEON back end (docs/VU_RECOMPILER.md).
//
// The function's blocks are laid out in reverse post-order (VU blocks have no loops inside; a
// function with a back edge is refused). Every SSA value gets one place for its whole life by
// linear scan over that layout: a core register (r4-r10, lr), a NEON register (q3-q13) or a stack
// slot. Constants, &context[offset] and the context itself are not allocated: they are made
// again where they are used (immediates where the instruction takes one).
//
// Registers:
//   r11        the context (CMIPS*), for the whole function
//   r0-r2      operands not in registers (a, b, c); call arguments
//   r3         a result not in a register
//   r12        addresses, constants
//   q0-q2      temporaries of the multi-instruction operations
//   q14, q15   operands not in registers (a, b; a third one in q0, which every operation reads
//              before using q0); q14 also a result not in a register
//   q12, q13   the clamp masks when the function clamps (else allocated)
//   q4-q7, r4-r10 are kept across calls; lr, q3 and q8-q13 are not, so a value alive across a call
//   only gets those.
//
// Floating point: each operation is the instruction Play's AArch32 JIT uses for it (NEON for
// vectors: flush to zero, default NaN; VFP for scalars), so results are the same bit for bit.
#include "VuRecArm.h"
#include "VuRecOpt.h"
#include <algorithm>
#include <cstring>
#include <functional>
#include <map>
#include <cstddef>
#include "AArch32Assembler.h"
#include "MIPS.h"
#include "MemStream.h"
#include "Jitter_CodeGen_AArch32.h"
#include "Jitter_Statement.h"
#include "offsetof_def.h"

using namespace VuRec;

bool VuRec::g_pinPointer = true;
bool VuRec::g_spillNextUse = true;
bool VuRec::g_phiHints = true;

namespace
{
	typedef CAArch32Assembler ASM;

	enum class Place : uint8_t
	{
		None,      //no value
		Gpr,       //core register
		Q,         //NEON register
		Spill,     //stack slot
		ConstI,    //32-bit constant (cst[0])
		ConstQ,    //128-bit constant spilled: loaded from the literal pool where used
		FieldRef,  //r11 + offset
		Context,   //r11
		FusedCmp,  //a compare done by the selects that use it
		FieldRemat, //spilled, loaded again from its field (nothing writes it) where used
		Pinned,    //a pointer field (VU memory) loaded into r10 at each entry, kept there
	};

	struct VALUE
	{
		Place place = Place::None;
		bool vector = false;
		uint8_t reg = 0;
		uint32_t slot = 0; //byte offset in the frame
		int32_t start = -1, end = -1;
		std::vector<int32_t> usePos; //positions of its uses (layout order)
		bool crossesCall = false;
	};

	ASM::DOUBLE_REGISTER Lo(ASM::QUAD_REGISTER q)
	{
		return static_cast<ASM::DOUBLE_REGISTER>(q);
	}

	ASM::DOUBLE_REGISTER Hi(ASM::QUAD_REGISTER q)
	{
		return static_cast<ASM::DOUBLE_REGISTER>(q + 1);
	}

	ASM::SINGLE_REGISTER S(int index)
	{
		return static_cast<ASM::SINGLE_REGISTER>(index);
	}

	bool AluImmediate(uint32_t value, ASM::ImmediateAluOperand& operand)
	{
		uint32_t shadow = value;
		for(unsigned int i = 0; i < 16; i++)
		{
			if((shadow & 0xFF) == shadow)
			{
				operand = ASM::MakeImmediateAluOperand(static_cast<uint8_t>(shadow), static_cast<uint8_t>(i));
				return true;
			}
			shadow = (shadow << 2) | (shadow >> 30);
		}
		return false;
	}

	ASM::CONDITION ArmCondition(Cond cond)
	{
		switch(cond)
		{
		case Cond::EQ: return ASM::CONDITION_EQ;
		case Cond::NE: return ASM::CONDITION_NE;
		case Cond::BL: return ASM::CONDITION_CC;
		case Cond::BE: return ASM::CONDITION_LS;
		case Cond::AB: return ASM::CONDITION_HI;
		case Cond::AE: return ASM::CONDITION_CS;
		case Cond::LT: return ASM::CONDITION_LT;
		case Cond::LE: return ASM::CONDITION_LE;
		case Cond::GT: return ASM::CONDITION_GT;
		case Cond::GE: return ASM::CONDITION_GE;
		default: return ASM::CONDITION_NV;
		}
	}

	class CArmCompiler
	{
	public:
		CArmCompiler(const CFunction& f, const uint32_t* chainTable, bool jitChain = false)
		    : m_f(f)
		    , m_chainTable(chainTable)
		    , m_jitChain(jitChain)
		    , m_values(f.insts.size())
		    , m_valueInstructions(f.insts.size(), 0)
		{
		}

		void SetOptions(const ARM_OPTIONS& options)
		{
			m_options = options;
			m_quotaR9 = m_jitChain && options.quotaInR9;
		}

		bool IsQuota(const CInst& i) const
		{
			return m_quotaR9 && (i.offset == offsetof(CMIPS, m_State.cycleQuota)) && (i.type == Type::I32);
		}

		bool Compile(std::vector<uint8_t>& code, std::string& error, ARM_INFO* info)
		{
			if(!Layout(error)) return false;
			PassMark("layout");
			if(!Check(error)) return false;
			PassMark("check");
			Classify();
			FindFusedCompares();
			PassMark("classify");
			Intervals();
			PassMark("intervals");
			FindWrites();
			PassMark("writes");
			PinPointer();
			Allocate(false);
			PassMark("allocate");
			Allocate(true);
			PassMark("allocate2");
			ReuseSlots();
			PassMark("slots");
			if((((m_gSlots * 4 + 15) & ~15U) + m_qSlots * 16 > (m_chainTable ? CHAIN_FLAG : 60000)) || (m_gSlots * 4 > 4000))
			{
				error = "frame too large";
				return false;
			}

			m_asm.SetStream(&m_stream);
			for(uint32_t b : m_order) m_labels[b] = m_asm.CreateLabel();
			Prologue();
			uint32_t prologue = static_cast<uint32_t>(m_stream.GetSize() / 4);
			std::vector<uint32_t> blockInstructions(m_f.blocks.size(), 0);
			uint64_t lastPool = 0;
			for(size_t n = 0; n < m_order.size(); n++)
			{
				uint32_t b = m_order[n];
				m_asm.MarkLabel(m_labels[b]);
				m_nextBlock = (n + 1 < m_order.size()) ? static_cast<int32_t>(m_order[n + 1]) : -1;
				m_currentBlock = b;
				auto start = m_stream.GetSize();
				for(ValueId id : m_f.blocks[b].insts)
				{
					auto before = m_stream.GetSize();
					if(!Emit(id, error)) return false;
					if(!m_emitError.empty())
					{
						error = m_emitError;
						return false;
					}
					m_valueInstructions[id] = static_cast<uint16_t>((m_stream.GetSize() - before) / 4);
				}
				blockInstructions[b] = static_cast<uint32_t>((m_stream.GetSize() - start) / 4);
				//Large functions (VU programs): a literal pool between blocks every 48 KB, branched
				//over (Thumb literal loads reach 64 KB ahead)
				if((m_stream.GetSize() - lastPool > 0xC000) && (n + 1 < m_order.size()))
				{
					auto over = m_asm.CreateLabel();
					m_asm.BCc(ASM::CONDITION_AL, over);
					m_asm.ResolveLiteralReferences();
					m_asm.MarkLabel(over);
					lastPool = m_stream.GetSize();
				}
			}
			//Out of line code (guest memory page lookups and handler calls), after every block
			PassMark("emit");
			for(size_t n = 0; n < m_cold.size(); n++) m_cold[n]();
			m_cold.clear();
			PassMark("cold");
			m_asm.ResolveLabelReferences();
			PassMark("labels");
			uint32_t instructions = static_cast<uint32_t>(m_stream.GetSize() / 4);
			m_asm.ResolveLiteralReferences();
			PassMark("literals");
			code.assign(m_stream.GetBuffer(), m_stream.GetBuffer() + m_stream.GetSize());
			if(info)
			{
				info->instructions = instructions;
				info->prologue = prologue;
				info->blockInstructions = std::move(blockInstructions);
				info->valueInstructions = std::move(m_valueInstructions);
				info->chainEntry = m_chainEntry;
				for(int s = 0; s < 2; s++)
				{
					info->linkSlots[s] = m_linkSlots[s];
					info->linkSlotDefaults[s] = m_linkSlotDefaults[s];
				}
				info->relocs = std::move(m_relocs);
				info->frameBytes = m_frameBytes;
				info->gprSpilled = m_gprSpilled;
				info->qSpilled = m_qSpilled;
				info->rematerialized = m_rematerialized;
			}
			return true;
		}

	private:
		//---- Analysis ---------------------------------------------------------------------

		std::vector<uint32_t> Successors(const CBlock& block) const
		{
			std::vector<uint32_t> result;
			if(block.insts.empty()) return result;
			const auto& last = m_f.insts[block.insts.back()];
			if(last.op == Op::Jmp) result.push_back(last.target);
			else if(last.op == Op::CondJmp)
			{
				result.push_back(last.target);
				if(last.next != last.target) result.push_back(last.next);
			}
			return result;
		}

		bool Layout(std::string& error)
		{
			if(m_f.blocks.empty())
			{
				error = "no blocks";
				return false;
			}
			std::vector<uint8_t> seen(m_f.blocks.size(), 0);
			std::vector<std::pair<uint32_t, size_t>> stack;
			stack.push_back({0, 0});
			seen[0] = 1;
			while(!stack.empty())
			{
				uint32_t blockIndex = stack.back().first;
				auto successors = Successors(m_f.blocks[blockIndex]);
				size_t& next = stack.back().second;
				if(next < successors.size())
				{
					uint32_t s = successors[next++];
					if(s >= m_f.blocks.size())
					{
						error = "jump outside the function";
						return false;
					}
					if(!seen[s])
					{
						seen[s] = 1;
						stack.push_back({s, 0});
					}
					continue;
				}
				m_order.push_back(blockIndex);
				stack.pop_back();
			}
			std::reverse(m_order.begin(), m_order.end());
			if(m_jitChain && (m_order.size() > 2))
			{
				//EeRec: blocks leaving to the executor (quota spent) after the rest: the hot path runs straight on
				std::stable_partition(m_order.begin() + 1, m_order.end(), [this](uint32_t b) {
					const auto& insts = m_f.blocks[b].insts;
					return insts.empty() || (m_f.insts[insts.back()].op != Op::Return);
				});
			}
			for(uint32_t b : m_order)
			{
				const auto& insts = m_f.blocks[b].insts;
				if(insts.empty())
				{
					error = "empty block";
					return false;
				}
				Op last = m_f.insts[insts.back()].op;
				if((last != Op::Jmp) && (last != Op::CondJmp) && (last != Op::ExitDyn) && (last != Op::Return) && (last != Op::Bail))
				{
					error = "block without terminator";
					return false;
				}
			}
			return true;
		}

		static uint32_t Log2(uint32_t value)
		{
			uint32_t result = 0;
			while((1U << result) < value) result++;
			return result;
		}

		bool Check(std::string& error)
		{
			for(uint32_t b : m_order)
			{
				for(ValueId id : m_f.blocks[b].insts)
				{
					const auto& i = m_f.insts[id];
					switch(i.op)
					{
					case Op::GuestLoad:
					case Op::GuestStore:
					{
						typedef Jitter::GUEST_MEMOP_INFO INFO;
						uint32_t info = i.cst[0];
						if(INFO::GetFastRam(info) == INFO::FAST_RAM_IOP)
						{
							error = "guest memory: IOP fast RAM";
							return false;
						}
						if(INFO::GetPageTableOffset(info) + 2 * sizeof(void*) > 0x1000)
						{
							error = "guest memory: page table field out of reach";
							return false;
						}
						break;
					}
					case Op::FpCmp:
						if((i.cond != Cond::AB) && (i.cond != Cond::BE) && (i.cond != Cond::BL) && (i.cond != Cond::EQ))
						{
							error = "fp.cmp condition";
							return false;
						}
						break;
					case Op::Cmp:
					case Op::CondJmp:
						if(ArmCondition(i.cond) == ASM::CONDITION_NV)
						{
							error = "condition";
							return false;
						}
						break;
					case Op::LoadRef:
					case Op::StoreRef:
						if((i.scale == 0) || (i.scale & (i.scale - 1)) || (i.scale > 16))
						{
							error = "ref scale";
							return false;
						}
						break;
					case Op::Call:
						if(i.args.size() > 4)
						{
							error = "call with more than 4 arguments";
							return false;
						}
						for(ValueId arg : i.args)
						{
							if(m_f.insts[arg].type == Type::V128)
							{
								error = "call with a vector argument";
								return false;
							}
						}
						if(i.retType == Type::V128)
						{
							error = "call returning a vector";
							return false;
						}
						break;
					case Op::MdClampS:
						m_clamp = true;
						break;
					default:
						break;
					}
				}
			}
			return true;
		}

		bool Defines(const CInst& i) const
		{
			switch(i.op)
			{
			case Op::Nop:
			case Op::StoreField:
			case Op::StoreRef:
			case Op::StoreRefMasked:
			case Op::GuestStore:
			case Op::Jmp:
			case Op::CondJmp:
			case Op::ExitDyn:
			case Op::Return:
			case Op::Bail:
				return false;
			case Op::Call:
				return i.retType != Type::None;
			default:
				return true;
			}
		}

		void Classify()
		{
			for(uint32_t b : m_order)
			{
				for(ValueId id : m_f.blocks[b].insts)
				{
					const auto& i = m_f.insts[id];
					auto& v = m_values[id];
					if(!Defines(i)) continue;
					Type type = (i.op == Op::Call) ? i.retType : i.type;
					if(i.op == Op::FieldRef) v.place = Place::FieldRef;
					else if(i.op == Op::CtxRef) v.place = Place::Context;
					else if((i.op == Op::Const) && (type != Type::V128)) v.place = Place::ConstI;
					else
					{
						v.vector = (type == Type::V128);
						v.place = v.vector ? Place::Q : Place::Gpr; //decided by the allocation
					}
				}
			}
		}

		//A compare used only as a select's condition is not computed: the select compares
		//(its operands then live until the select)
		void FindFusedCompares()
		{
			std::vector<uint32_t> uses(m_f.insts.size(), 0);
			std::vector<uint8_t> selectUses(m_f.insts.size(), 0);
			for(uint32_t b : m_order)
			{
				for(ValueId id : m_f.blocks[b].insts)
				{
					const auto& i = m_f.insts[id];
					auto count = [&](ValueId v) {
						if(v) uses[v]++;
					};
					count(i.a);
					count(i.b);
					count(i.c);
					for(ValueId arg : i.args) count(arg);
					if((i.op == Op::Select) && (i.a != i.b) && (i.a != i.c)) selectUses[i.a]++;
				}
			}
			for(uint32_t b : m_order)
			{
				for(ValueId id : m_f.blocks[b].insts)
				{
					const auto& i = m_f.insts[id];
					if((i.op == Op::Cmp) && (uses[id] >= 1) && (uses[id] == selectUses[id])) m_values[id].place = Place::FusedCmp;
				}
			}
		}

		//Values an instruction reads (a fused compare: its operands)
		template <typename F>
		void ForEachUse(const CInst& i, F use) const
		{
			auto one = [&](ValueId v) {
				if(!v) return;
				if(m_values[v].place == Place::FusedCmp)
				{
					const auto& cmp = m_f.insts[v];
					if(cmp.a) use(cmp.a);
					if(cmp.b) use(cmp.b);
					return;
				}
				use(v);
			};
			one(i.a);
			one(i.b);
			one(i.c);
			for(ValueId arg : i.args) one(arg);
		}

		//Live ranges over the layout. Values live across a back edge (a loop inside the
		//function) cover the whole loop: block liveness, then each value's range spans every
		//block it is live in or out of
		void Intervals()
		{
			//Liveness per value, walking back from its uses to its definition (the same sets as the
			//dataflow over all blocks and values, without its blocks x values bit sets: those of a whole
			//VU program were hundreds of MB and took minutes on the Vita)
			size_t count = m_f.insts.size();
			size_t nb = m_f.blocks.size();
			auto tracked = [&](ValueId v) {
				Place p = m_values[v].place;
				return (p == Place::Gpr) || (p == Place::Q);
			};
			std::vector<int32_t> blockStart(nb, 0), blockEnd(nb, 0);
			std::vector<int32_t> defBlock(count, -1), defPos(count, -1);
			std::vector<uint8_t> inOrder(nb, 0);
			int32_t pos = 0;
			for(uint32_t b : m_order)
			{
				inOrder[b] = 1;
				for(ValueId id : m_f.blocks[b].insts)
				{
					if(Defines(m_f.insts[id]))
					{
						defBlock[id] = static_cast<int32_t>(b);
						defPos[id] = pos;
					}
					pos++;
				}
			}
			//Uses: (value, block, phi) where the block is the predecessor a phi argument comes from
			struct USE
			{
				ValueId value;
				uint32_t block;
				bool phi;
			};
			std::vector<USE> uses;
			pos = 0;
			for(uint32_t b : m_order)
			{
				blockStart[b] = pos;
				for(ValueId id : m_f.blocks[b].insts)
				{
					const auto& i = m_f.insts[id];
					if(i.op == Op::Phi)
					{
						//Arguments: used at the end of their predecessors
						for(size_t k = 0; k < i.args.size(); k++)
							if(tracked(i.args[k])) uses.push_back({i.args[k], i.phiPreds[k], true});
					}
					else
					ForEachUse(i, [&](ValueId v) {
						if(!tracked(v)) return;
						//(live into the block unless defined before here in it)
						if((defBlock[v] != static_cast<int32_t>(b)) || (defPos[v] > pos)) uses.push_back({v, b, false});
						auto& value = m_values[v];
						if(pos > value.end) value.end = pos;
						value.usePos.push_back(pos);
					});
					if((i.op == Op::Call) || (i.op == Op::GuestLoad) || (i.op == Op::GuestStore)) m_calls.push_back(pos);
					auto& v = m_values[id];
					if(Defines(i))
					{
						v.start = pos;
						if(v.end < pos) v.end = pos;
					}
					pos++;
				}
				blockEnd[b] = pos - 1;
			}
			std::vector<std::vector<uint32_t>> preds(nb);
			for(uint32_t b : m_order)
				for(uint32_t s : Successors(m_f.blocks[b])) preds[s].push_back(b);
			std::stable_sort(uses.begin(), uses.end(), [](const USE& x, const USE& y) { return x.value < y.value; });
			//Marks: the value whose live-in / live-out a block was last given (values from 1)
			std::vector<ValueId> inMark(nb, 0), outMark(nb, 0);
			std::vector<std::pair<uint32_t, bool>> work; //(block, live in: else live out)
			for(size_t u = 0; u < uses.size(); u++)
			{
				ValueId v = uses[u].value;
				if((v < 1) || (v >= count)) continue;
				auto& value = m_values[v];
				work.push_back({uses[u].block, !uses[u].phi});
				while(!work.empty())
				{
					auto [b, in] = work.back();
					work.pop_back();
					if(in)
					{
						if(inMark[b] == v) continue;
						inMark[b] = v;
						if((value.start < 0) || (blockStart[b] < value.start)) value.start = blockStart[b];
						if(blockStart[b] > value.end) value.end = blockStart[b];
						for(uint32_t p : preds[b]) work.push_back({p, false});
					}
					else
					{
						if(!inOrder[b] || (outMark[b] == v)) continue;
						outMark[b] = v;
						if(blockEnd[b] > value.end) value.end = blockEnd[b];
						if((value.start < 0) || (blockEnd[b] < value.start)) value.start = blockEnd[b];
						if(defBlock[v] != static_cast<int32_t>(b)) work.push_back({b, true});
					}
				}
			}
			for(auto& v : m_values)
			{
				if((v.place != Place::Gpr) && (v.place != Place::Q)) continue;
				//(m_calls ascending: the first call after the start)
				auto call = std::upper_bound(m_calls.begin(), m_calls.end(), v.start);
				if((call != m_calls.end()) && (*call < v.end)) v.crossesCall = true;
			}
		}

		//The operand an operation starts by copying into its result (MOVMASKED: a; LOADREFMASKED,
		//BITSELECT: c), which may then share the result's register
		static ValueId CopiedOperand(const CInst& i)
		{
			switch(i.op)
			{
			case Op::MdMovMasked: return (i.a != i.b) ? i.a : 0;
			case Op::MdInsert: return i.a;
			case Op::LoadRefMasked: return i.c;
			case Op::MdBitSelect: return ((i.c != i.a) && (i.c != i.b)) ? i.c : 0;
			default: return 0;
			}
		}

		//Linear scan for one class (core or NEON registers)
		void Allocate(bool vector)
		{
			std::vector<uint8_t> callee, caller;
			if(vector)
			{
				callee = {ASM::q4, ASM::q5, ASM::q6, ASM::q7};
				if(m_jitChain) callee = {ASM::q4, ASM::q5}; //d12-d15: the JIT's clamp masks, kept along the chain
				caller = {ASM::q3, ASM::q8, ASM::q9, ASM::q10, ASM::q11};
				if(!m_clamp)
				{
					caller.push_back(ASM::q12);
					caller.push_back(ASM::q13);
				}
			}
			else
			{
				callee = {ASM::r4, ASM::r5, ASM::r6, ASM::r7, ASM::r8, ASM::r9, ASM::r10};
				if(m_pinned) callee = {ASM::r4, ASM::r5, ASM::r6, ASM::r7, ASM::r8, ASM::r9};
				if(m_quotaR9) callee = m_pinned ? std::vector<uint8_t>{ASM::r4, ASM::r5, ASM::r6, ASM::r7, ASM::r8} : std::vector<uint8_t>{ASM::r4, ASM::r5, ASM::r6, ASM::r7, ASM::r8, ASM::r10};
				caller = {ASM::rLR};
			}
			std::vector<ValueId> intervals;
			for(ValueId id = 0; id < m_values.size(); id++)
			{
				const auto& v = m_values[id];
				Place expected = vector ? Place::Q : Place::Gpr;
				if((v.place == expected) && (v.start >= 0)) intervals.push_back(id);
			}
			std::sort(intervals.begin(), intervals.end(), [&](ValueId x, ValueId y) {
				return m_values[x].start < m_values[y].start;
			});
			std::vector<ValueId> active;
			std::map<uint8_t, bool> used;
			for(uint8_t r : callee) used[r] = false;
			for(uint8_t r : caller) used[r] = false;
			auto isCallee = [&](uint8_t r) { return std::find(callee.begin(), callee.end(), r) != callee.end(); };
			//Phis and their arguments (vurec_phi_hints): the same register where their intervals allow it,
			//so that the jump into a loop header moves nothing
			std::map<ValueId, std::vector<ValueId>> related;
			std::vector<uint8_t> assigned(m_values.size(), 0);
			if(g_phiHints)
				for(uint32_t b : m_order)
					for(ValueId p : m_f.blocks[b].insts)
					{
						const auto& i = m_f.insts[p];
						if(i.op != Op::Phi) break;
						for(ValueId a : i.args)
						{
							if(!a || (a == p)) continue;
							related[p].push_back(a);
							related[a].push_back(p);
						}
					}
			for(ValueId id : intervals)
			{
				auto& v = m_values[id];
				for(auto it = active.begin(); it != active.end();)
				{
					if(m_values[*it].end < v.start)
					{
						used[m_values[*it].reg] = false;
						it = active.erase(it);
					}
					else
						++it;
				}
				//A masked move or select may take the register of the source it copies when that
				//source ends here (no copy then); its emitter allows that one sharing
				if(vector)
				{
					ValueId hint = CopiedOperand(m_f.insts[id]);
					if(hint && (m_values[hint].place == Place::Q) && (m_values[hint].end == v.start))
					{
						auto it = std::find(active.begin(), active.end(), hint);
						uint8_t reg = m_values[hint].reg;
						if((it != active.end()) && (!v.crossesCall || isCallee(reg)))
						{
							active.erase(it);
							v.reg = reg;
							assigned[id] = 1;
							active.push_back(id);
							continue;
						}
					}
				}
				int found = -1;
				if(g_phiHints)
				{
					auto rel = related.find(id);
					if(rel != related.end())
						for(ValueId r : rel->second)
						{
							const auto& o = m_values[r];
							if(!assigned[r] || (o.place != (vector ? Place::Q : Place::Gpr)) || used[o.reg]) continue;
							if(v.crossesCall && !isCallee(o.reg)) continue;
							found = o.reg;
							break;
						}
				}
				if((found < 0) && !v.crossesCall)
				{
					for(uint8_t r : caller)
						if(!used[r])
						{
							found = r;
							break;
						}
				}
				if(found < 0)
				{
					for(uint8_t r : callee)
						if(!used[r])
						{
							found = r;
							break;
						}
				}
				if(found >= 0)
				{
					v.reg = static_cast<uint8_t>(found);
					used[v.reg] = true;
					assigned[id] = 1;
					active.push_back(id);
					continue;
				}
				//Full: the interval that ends last leaves its register (or this one goes to memory)
				//(one made again from its field first: it costs no store)
				if(g_spillNextUse)
				{
					//The value whose next use is farthest away for the uses it would cost (loads, and a store unless
					//made again from its field) goes to memory: a long value used all along (an address base) stays
					auto score = [&](ValueId x) {
						const auto& o = m_values[x];
						auto next = std::upper_bound(o.usePos.begin(), o.usePos.end(), v.start);
						int32_t at = (next != o.usePos.end()) ? *next : o.end;
						double cost = static_cast<double>(o.usePos.size()) + (Rematerializable(x) ? 0.0 : 1.0);
						return static_cast<double>(at - v.start + 1) / std::max(cost, 1.0);
					};
					ValueId best = id;
					double bestScore = score(id);
					for(ValueId other : active)
					{
						if(v.crossesCall && !isCallee(m_values[other].reg)) continue;
						double s = score(other);
						if(s > bestScore)
						{
							best = other;
							bestScore = s;
						}
					}
					if(best == id)
						Spill(id);
					else
					{
						v.reg = m_values[best].reg;
						assigned[id] = 1;
						Spill(best);
						active.erase(std::find(active.begin(), active.end(), best));
						active.push_back(id);
					}
					continue;
				}
				ValueId victim = 0, rematVictim = 0;
				for(ValueId other : active)
				{
					const auto& o = m_values[other];
					if(v.crossesCall && !isCallee(o.reg)) continue;
					if(!victim || (o.end > m_values[victim].end)) victim = other;
					if(Rematerializable(other) && (o.end > v.end) && (!rematVictim || (o.end > m_values[rematVictim].end))) rematVictim = other;
				}
				if(rematVictim && !Rematerializable(id)) victim = rematVictim;
				if(victim && (m_values[victim].end > v.end))
				{
					v.reg = m_values[victim].reg;
					assigned[id] = 1;
					Spill(victim);
					active.erase(std::find(active.begin(), active.end(), victim));
					active.push_back(id);
				}
				else
				{
					Spill(id);
				}
			}
		}

		//A value loaded from a field nothing in the function writes: made again from the field
		//where used (no spill store, no slot)
		bool Rematerializable(ValueId id) const
		{
			const auto& i = m_f.insts[id];
			if(i.op == Op::LoadPtrField)
			{
				//A pointer field (VU memory, RAM base, page table): calls never change it, so only stores to it count
				if(m_guestMemory && !IsGuestDataField(i.offset, sizeof(void*))) return false;
				for(const auto& [lo, hi] : m_written)
					if((i.offset < hi) && (lo < i.offset + sizeof(void*))) return false;
				return !m_pointerFieldWritten;
			}
			if((i.op != Op::LoadField) || m_anyContextWrite || IsQuota(i)) return false;
			uint32_t size = (i.type == Type::V128) ? 16 : 4;
			if(m_guestMemory && !IsGuestDataField(i.offset, size)) return false;
			for(const auto& [lo, hi] : m_written)
				if((i.offset < hi) && (lo < i.offset + size)) return false;
			return true;
		}

		//The VU memory pointer (a pointer field nothing in the function writes, used 4 times or more)
		//kept in r10 for the whole function: loaded at each entry instead of at each use (in VU1
		//code nearly every LQ/SQ uses it, and as the longest interval it was the first spilled)
		void PinPointer()
		{
			if(m_jitChain || !g_pinPointer) return;
			std::map<uint32_t, uint32_t> uses;
			std::vector<ValueId> loads;
			for(uint32_t b : m_order)
				for(ValueId id : m_f.blocks[b].insts)
				{
					const auto& i = m_f.insts[id];
					if(i.op == Op::LoadPtrField) loads.push_back(id);
					auto count = [&](ValueId v) {
						if(v && (m_f.insts[v].op == Op::LoadPtrField)) uses[m_f.insts[v].offset]++;
					};
					if(i.op == Op::Phi)
						for(ValueId arg : i.args) count(arg);
					else
						ForEachUse(i, count);
				}
			uint32_t bestOffset = 0, bestUses = 0;
			for(const auto& [offset, n] : uses)
			{
				if(n <= bestUses) continue;
				bool ok = true;
				for(ValueId id : loads)
					if((m_f.insts[id].offset == offset) && ((m_values[id].place != Place::Gpr) || !Rematerializable(id))) ok = false;
				if(ok)
				{
					bestOffset = offset;
					bestUses = n;
				}
			}
			if(bestUses < 4) return;
			m_pinned = true;
			m_pinnedOffset = bestOffset;
			for(ValueId id : loads)
				if(m_f.insts[id].offset == bestOffset) m_values[id].place = Place::Pinned;
		}

		void FindWrites()
		{
			for(uint32_t b : m_order)
				for(ValueId id : m_f.blocks[b].insts)
				{
					const auto& i = m_f.insts[id];
					if(i.op == Op::Call) m_anyContextWrite = true;
					else if((i.op == Op::GuestLoad) || (i.op == Op::GuestStore)) m_guestMemory = true;
					else if(i.op == Op::StoreField) m_written.push_back({i.offset, i.offset + ((i.type == Type::V128) ? 16U : 4U)});
					else if((i.op == Op::StoreRef) || (i.op == Op::StoreRefMasked))
					{
						const auto& base = m_f.insts[i.a];
						if(base.op == Op::FieldRef) m_written.push_back({base.offset, base.offset + 256}); //a ring (or a field) near it
						else if(!PointsToVuMemory(i.a)) m_anyContextWrite = m_pointerFieldWritten = true;
					}
				}
		}

		bool PointsToVuMemory(ValueId ref) const
		{
			const auto& i = m_f.insts[ref];
			if(i.op == Op::LoadPtrField) return true;
			if(i.op == Op::AddRef) return PointsToVuMemory(i.a);
			return false;
		}

		void Spill(ValueId id)
		{
			auto& v = m_values[id];
			const auto& i = m_f.insts[id];
			if(Rematerializable(id))
			{
				v.place = Place::FieldRemat;
				m_rematerialized++;
				return;
			}
			if(v.vector && (i.op == Op::Const))
			{
				v.place = Place::ConstQ;
				m_qSpilled++;
				return;
			}
			if(v.vector)
			{
				v.slot = m_qSlots * 16;
				m_qSlots++;
				m_qSpilled++;
			}
			else
			{
				v.slot = m_gSlots * 4;
				m_gSlots++;
				m_gprSpilled++;
			}
			v.place = Place::Spill;
		}

		//Spill slots shared by values whose intervals do not overlap (as registers are): a slot
		//per value made big functions' frames too large (ldr/str reach 4 KB)
		void ReuseSlots()
		{
			for(int vector = 0; vector < 2; vector++)
			{
				std::vector<ValueId> spilled;
				for(ValueId id = 0; id < m_values.size(); id++)
					if((m_values[id].place == Place::Spill) && (m_values[id].vector == (vector != 0))) spilled.push_back(id);
				std::sort(spilled.begin(), spilled.end(), [&](ValueId x, ValueId y) { return m_values[x].start < m_values[y].start; });
				std::vector<std::pair<int32_t, uint32_t>> active; //(end, slot)
				std::vector<uint32_t> free;
				uint32_t slots = 0;
				for(ValueId id : spilled)
				{
					auto& v = m_values[id];
					for(size_t n = 0; n < active.size();)
						if(active[n].first < v.start)
						{
							free.push_back(active[n].second);
							active[n] = active.back();
							active.pop_back();
						}
						else
							n++;
					uint32_t slot = 0;
					if(!free.empty())
					{
						slot = free.back();
						free.pop_back();
					}
					else
						slot = slots++;
					v.slot = slot * (vector ? 16 : 4);
					active.push_back({std::max(v.end, v.start), slot});
				}
				if(vector) m_qSlots = slots;
				else m_gSlots = slots;
			}
		}

		//---- Emission helpers ---------------------------------------------------------------

		//Core slots first (ldr/str immediates reach 4 KB), the 16-byte vector slots after them
		uint32_t GprSlot(const VALUE& v) const
		{
			return v.slot;
		}

		uint32_t QSlot(const VALUE& v) const
		{
			return ((m_gSlots * 4 + 15) & ~15U) + v.slot;
		}

		void LoadConst(ASM::REGISTER rd, uint32_t value)
		{
			ASM::ImmediateAluOperand imm;
			if(AluImmediate(value, imm)) m_asm.Mov(rd, imm);
			else if(AluImmediate(~value, imm)) m_asm.Mvn(rd, imm);
			else
			{
				m_asm.Movw(rd, static_cast<uint16_t>(value));
				if(value >> 16) m_asm.Movt(rd, static_cast<uint16_t>(value >> 16));
			}
		}

		//A pointer (always movw/movt: relocated when the code comes from the persistent cache)
		void LoadPointer(ASM::REGISTER rd, uintptr_t pointer)
		{
			ARM_RELOC reloc;
			reloc.offset = static_cast<uint32_t>(m_stream.GetSize());
			reloc.kind = ARM_RELOC::MOVW_MOVT;
			reloc.target = pointer;
			m_relocs.push_back(reloc);
			m_asm.Movw(rd, static_cast<uint16_t>(pointer));
			m_asm.Movt(rd, static_cast<uint16_t>(static_cast<uint32_t>(pointer) >> 16));
		}

		//The indirect dispatch at an exit (nPC stored): the next block's link entry from the context's table
		//(entries of 8 bytes: masked guest PC, link entry), falling through on a miss
		void InlineDispatch(uint32_t pc, bool known)
		{
			auto miss = m_asm.CreateLabel();
			LoadConst(ASM::r3, static_cast<uint32_t>(offsetof(CMIPS, m_indirectTable)));
			m_asm.Ldr(ASM::r1, ASM::r11, ASM::MakeRegisterLdrAddress(ASM::r3));
			m_asm.Cmp(ASM::r1, ASM::MakeImmediateAluOperand(0, 0));
			m_asm.BCc(ASM::CONDITION_EQ, miss);
			uint32_t indexMask = (1U << CMIPS::INDIRECT_TABLE_BITS) - 1;
			if(known)
			{
				uint32_t masked = pc & m_options.dispatchMask;
				AddImmScratch(ASM::r1, ((masked >> 2) & indexMask) * 8);
				m_asm.Ldr(ASM::r2, ASM::r1, ASM::MakeImmediateLdrAddress(0));
				LoadConst(ASM::r3, masked);
				m_asm.Cmp(ASM::r2, ASM::r3);
			}
			else
			{
				m_asm.Ldr(ASM::r0, ASM::r11, ASM::MakeImmediateLdrAddress(offsetof(CMIPS, m_State.nPC)));
				LoadConst(ASM::r2, m_options.dispatchMask);
				m_asm.And(ASM::r0, ASM::r0, ASM::r2);
				m_asm.Ubfx(ASM::r3, ASM::r0, 2, CMIPS::INDIRECT_TABLE_BITS);
				m_asm.Add(ASM::r1, ASM::r1, ASM::MakeRegisterAluOperand(ASM::r3, ASM::MakeConstantShift(ASM::SHIFT_LSL, 3)));
				m_asm.Ldr(ASM::r2, ASM::r1, ASM::MakeImmediateLdrAddress(0));
				m_asm.Cmp(ASM::r2, ASM::r0);
			}
			m_asm.BCc(ASM::CONDITION_NE, miss);
			m_asm.Ldr(ASM::rPC, ASM::r1, ASM::MakeImmediateLdrAddress(4));
			m_asm.MarkLabel(miss);
		}

		//r1 += value (r3 scratch)
		void AddImmScratch(ASM::REGISTER rd, uint32_t value)
		{
			ASM::ImmediateAluOperand imm;
			if(value == 0) return;
			if(AluImmediate(value, imm))
			{
				m_asm.Add(rd, rd, imm);
				return;
			}
			LoadConst(ASM::r3, value);
			m_asm.Add(rd, rd, ASM::r3);
		}

		//A jump through a code word holding the chained thunk of 'target' (its offset returned)
		uint32_t JumpThunk(uintptr_t target)
		{
			m_stream.Write32(0xE51FF004); //ldr pc, [pc, #-4]
			uint32_t offset = static_cast<uint32_t>(m_stream.GetSize());
			ARM_RELOC reloc;
			reloc.offset = offset;
			reloc.kind = ARM_RELOC::THUNK;
			reloc.target = target;
			m_relocs.push_back(reloc);
			m_stream.Write32(static_cast<uint32_t>(Jitter::CCodeGen_AArch32::GetChainedThunk(target)));
			return offset;
		}

		//rd = rn + value (rd != rn when value is not an immediate)
		void AddImm(ASM::REGISTER rd, ASM::REGISTER rn, uint32_t value)
		{
			ASM::ImmediateAluOperand imm;
			if(value == 0)
			{
				if(rd != rn) m_asm.Mov(rd, rn);
			}
			else if(AluImmediate(value, imm))
				m_asm.Add(rd, rn, imm);
			else if(AluImmediate(0U - value, imm))
				m_asm.Sub(rd, rn, imm);
			else
			{
				LoadConst(rd, value);
				m_asm.Add(rd, rn, rd);
			}
		}

		void Word(uint32_t word)
		{
			m_stream.Write32(word);
		}

		static uint32_t EncodeQd(ASM::QUAD_REGISTER q)
		{
			uint32_t d = static_cast<uint32_t>(q);
			return (((d >> 4) & 1) << 22) | ((d & 0xF) << 12);
		}

		//VST1.32 {d, d+1}, [rn] with no alignment hint
		void Vst1Unaligned(ASM::QUAD_REGISTER q, ASM::REGISTER rn)
		{
			Word(0xF4000A8F | EncodeQd(q) | (static_cast<uint32_t>(rn) << 16));
		}

		void MoveQ(ASM::QUAD_REGISTER dst, ASM::QUAD_REGISTER src)
		{
			if(dst != src) m_asm.Vorr(dst, src, src);
		}

		//VMOV.I32 / VMVN.I32 Qd, #imm8 << (8 * byte), when the four lanes are one such value
		bool SplatImmediate(ASM::QUAD_REGISTER q, const uint32_t (&w)[4])
		{
			if((w[0] != w[1]) || (w[0] != w[2]) || (w[0] != w[3])) return false;
			for(uint32_t invert = 0; invert < 2; invert++)
			{
				uint32_t value = invert ? ~w[0] : w[0];
				for(uint32_t byte = 0; byte < 4; byte++)
				{
					if(value & ~(0xFFU << (byte * 8))) continue;
					uint32_t imm8 = (value >> (byte * 8)) & 0xFF;
					uint32_t cmode = byte * 2;
					Word(0xF2800050 | (((imm8 >> 7) & 1) << 24) | (((imm8 >> 4) & 7) << 16) | (imm8 & 0xF) | (cmode << 8) | (invert << 5) |
					     EncodeQd(q));
					return true;
				}
			}
			return false;
		}

		void LoadLiteral(ASM::QUAD_REGISTER q, const uint32_t (&w)[4])
		{
			if(SplatImmediate(q, w)) return;
			m_asm.Adrl(ASM::r12, LITERAL128(w[0], w[1], w[2], w[3]));
			m_asm.Vld1_32x4(q, ASM::r12);
		}

		void LoadLiteral(ASM::QUAD_REGISTER q, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3)
		{
			uint32_t w[4] = {w0, w1, w2, w3};
			LoadLiteral(q, w);
		}

		//A core register holding the value (its own, or 'scratch' loaded with it)
		ASM::REGISTER UseR(ValueId id, ASM::REGISTER scratch)
		{
			const auto& v = m_values[id];
			const auto& i = m_f.insts[id];
			switch(v.place)
			{
			case Place::Gpr:
				return static_cast<ASM::REGISTER>(v.reg);
			case Place::Spill:
				m_asm.Ldr(scratch, ASM::rSP, ASM::MakeImmediateLdrAddress(GprSlot(v)));
				return scratch;
			case Place::ConstI:
				LoadConst(scratch, i.cst[0]);
				return scratch;
			case Place::FieldRef:
				AddImm(scratch, ASM::r11, i.offset);
				return scratch;
			case Place::Context:
				return ASM::r11;
			case Place::FieldRemat:
				m_asm.Ldr(scratch, ContextBase(i.offset), ASM::MakeImmediateLdrAddress(i.offset & 0xFFF));
				return scratch;
			case Place::Pinned:
				return ASM::r10;
			default:
				return scratch;
			}
		}

		//The value in a given register
		void UseRInto(ValueId id, ASM::REGISTER rd)
		{
			auto r = UseR(id, rd);
			if(r != rd) m_asm.Mov(rd, r);
		}

		ASM::REGISTER DefR(ValueId id)
		{
			const auto& v = m_values[id];
			return (v.place == Place::Gpr) ? static_cast<ASM::REGISTER>(v.reg) : ASM::r3;
		}

		void CommitR(ValueId id, ASM::REGISTER reg)
		{
			const auto& v = m_values[id];
			if(v.place == Place::Spill) m_asm.Str(reg, ASM::rSP, ASM::MakeImmediateLdrAddress(GprSlot(v)));
		}

		ASM::QUAD_REGISTER UseQ(ValueId id, ASM::QUAD_REGISTER scratch)
		{
			const auto& v = m_values[id];
			const auto& i = m_f.insts[id];
			switch(v.place)
			{
			case Place::Q:
				return static_cast<ASM::QUAD_REGISTER>(v.reg);
			case Place::Spill:
				AddImm(ASM::r12, ASM::rSP, QSlot(v));
				m_asm.Vld1_32x4(scratch, ASM::r12);
				return scratch;
			case Place::ConstQ:
				LoadLiteral(scratch, i.cst);
				return scratch;
			case Place::FieldRemat:
				AddImm(ASM::r12, ASM::r11, i.offset);
				if(i.offset & 15) m_asm.Vld1_32x4_u(scratch, ASM::r12);
				else m_asm.Vld1_32x4(scratch, ASM::r12);
				return scratch;
			default:
				return scratch;
			}
		}

		ASM::QUAD_REGISTER DefQ(ValueId id)
		{
			const auto& v = m_values[id];
			return (v.place == Place::Q) ? static_cast<ASM::QUAD_REGISTER>(v.reg) : ASM::q14;
		}

		void CommitQ(ValueId id, ASM::QUAD_REGISTER reg)
		{
			const auto& v = m_values[id];
			if(v.place == Place::Spill)
			{
				AddImm(ASM::r12, ASM::rSP, QSlot(v));
				m_asm.Vst1_32x4(reg, ASM::r12);
			}
		}

		//---- Phi moves: entering block 'to' from 'from', each phi takes its argument -------------
		struct LOCATION
		{
			Place place = Place::None; //Gpr, Q, Spill; None: the temporary (r3 or q15)
			uint8_t reg = 0;
			uint32_t slot = 0;
			bool vector = false;
			bool operator==(const LOCATION& o) const
			{
				if((place != o.place) || (vector != o.vector)) return false;
				if((place == Place::Gpr) || (place == Place::Q)) return reg == o.reg;
				if(place == Place::Spill) return slot == o.slot;
				return place == Place::None;
			}
		};

		LOCATION LocationOf(ValueId v) const
		{
			const auto& value = m_values[v];
			LOCATION l;
			l.vector = value.vector;
			l.place = value.place;
			l.reg = value.reg;
			l.slot = value.slot;
			return l;
		}

		bool IsHome(const LOCATION& l) const
		{
			return (l.place == Place::Gpr) || (l.place == Place::Q) || (l.place == Place::Spill);
		}

		bool HasPhis(uint32_t b) const
		{
			const auto& insts = m_f.blocks[b].insts;
			return !insts.empty() && (m_f.insts[insts[0]].op == Op::Phi);
		}

		void EmitPhiMoves(uint32_t from, uint32_t to)
		{
			struct MOVE
			{
				ValueId dst, src;
				bool fromTemp;
			};
			std::vector<MOVE> moves;
			for(ValueId id : m_f.blocks[to].insts)
			{
				const auto& i = m_f.insts[id];
				if(i.op != Op::Phi) break;
				for(size_t k = 0; k < i.args.size(); k++)
				{
					if(i.phiPreds[k] != from) continue;
					if(!(LocationOf(id) == LocationOf(i.args[k]))) moves.push_back({id, i.args[k], false});
				}
			}
			auto srcLocation = [&](const MOVE& m) {
				if(m.fromTemp)
				{
					LOCATION t;
					t.place = Place::None;
					t.vector = m_values[m.dst].vector;
					return t;
				}
				return LocationOf(m.src);
			};
			//One move: the source (or the temporary) into the phi's place
			auto emit = [&](const MOVE& m) {
				const auto& dst = m_values[m.dst];
				if(!dst.vector)
				{
					ASM::REGISTER r;
					if(m.fromTemp) r = ASM::r3;
					else r = (dst.place == Place::Gpr) ? static_cast<ASM::REGISTER>(dst.reg) : ASM::r0;
					if(!m.fromTemp) UseRInto(m.src, r);
					if(dst.place == Place::Gpr)
					{
						if(r != static_cast<ASM::REGISTER>(dst.reg)) m_asm.Mov(static_cast<ASM::REGISTER>(dst.reg), r);
					}
					else
						m_asm.Str(r, ASM::rSP, ASM::MakeImmediateLdrAddress(GprSlot(dst)));
					return;
				}
				ASM::QUAD_REGISTER q = m.fromTemp ? ASM::q15 : UseQ(m.src, ASM::q14);
				if(dst.place == Place::Q)
					MoveQ(static_cast<ASM::QUAD_REGISTER>(dst.reg), q);
				else
				{
					AddImm(ASM::r12, ASM::rSP, QSlot(dst));
					m_asm.Vst1_32x4(q, ASM::r12);
				}
			};
			while(!moves.empty())
			{
				bool progress = false;
				for(size_t n = 0; n < moves.size(); n++)
				{
					//Ready: no other pending move still reads this one's destination
					auto dst = LocationOf(moves[n].dst);
					bool blocked = false;
					for(size_t k = 0; k < moves.size(); k++)
						if((k != n) && IsHome(srcLocation(moves[k])) && (srcLocation(moves[k]) == dst)) blocked = true;
					if(blocked) continue;
					emit(moves[n]);
					moves.erase(moves.begin() + n);
					progress = true;
					break;
				}
				if(progress) continue;
				//A cycle: the first move's destination saved in the temporary, its readers read that
				for(const auto& m : moves)
					if(m.fromTemp) m_emitError = "phi moves: two cycles at once";
				if(!m_emitError.empty()) return;
				auto saved = LocationOf(moves[0].dst);
				if(!saved.vector)
				{
					if(saved.place == Place::Gpr) m_asm.Mov(ASM::r3, static_cast<ASM::REGISTER>(saved.reg));
					else m_asm.Ldr(ASM::r3, ASM::rSP, ASM::MakeImmediateLdrAddress(saved.slot));
				}
				else
				{
					if(saved.place == Place::Q) MoveQ(ASM::q15, static_cast<ASM::QUAD_REGISTER>(saved.reg));
					else
					{
						AddImm(ASM::r12, ASM::rSP, ((m_gSlots * 4 + 15) & ~15U) + saved.slot);
						m_asm.Vld1_32x4(ASM::q15, ASM::r12);
					}
				}
				for(auto& m : moves)
					if(!m.fromTemp && (LocationOf(m.src) == saved)) m.fromTemp = true;
			}
		}

		//Base for a 32-bit context access at 'offset' (used with offset & 0xFFF)
		ASM::REGISTER ContextBase(uint32_t offset)
		{
			if(offset < 0x1000) return ASM::r11;
			AddImm(ASM::r12, ASM::r11, offset & ~0xFFFU);
			return ASM::r12;
		}

		bool IsConstI(ValueId id, uint32_t& value) const
		{
			if(m_values[id].place != Place::ConstI) return false;
			value = m_f.insts[id].cst[0];
			return true;
		}

		//Lanes of src where mask bit is set (bit 0 = lane 0) into dst; d0 is used
		void Blend(ASM::QUAD_REGISTER dst, ASM::QUAD_REGISTER src, uint8_t mask)
		{
			for(unsigned int half = 0; half < 2; half++)
			{
				auto dstHalf = half ? Hi(dst) : Lo(dst);
				auto srcHalf = half ? Hi(src) : Lo(src);
				uint8_t halfMask = (mask >> (half * 2)) & 3;
				if(halfMask == 3) m_asm.Vorr(dstHalf, srcHalf, srcHalf);
				else if(halfMask != 0)
				{
					m_asm.Vmov_I64(ASM::d0, (halfMask == 1) ? 0x0F : 0xF0);
					m_asm.Vbit(dstHalf, srcHalf, ASM::d0);
				}
			}
		}

		//Sum of the four 32-bit lanes of q0 into rd (r12 used)
		void SumLanes(ASM::REGISTER rd)
		{
			m_asm.Vpaddl_U32(ASM::q1, ASM::q0);
			m_asm.Vmov(ASM::r12, ASM::d2, 0);
			m_asm.Vmov(rd, ASM::d3, 0);
			m_asm.Add(rd, rd, ASM::r12);
		}

		static uint32_t EncodeD(ASM::DOUBLE_REGISTER d, int bitHigh, int shiftLow)
		{
			uint32_t r = static_cast<uint32_t>(d);
			return (((r >> 4) & 1) << bitHigh) | ((r & 0xF) << shiftLow);
		}

		//VSHL.I64 Dd, Dm, #shift (1..63)
		void Vshl64(ASM::DOUBLE_REGISTER dd, ASM::DOUBLE_REGISTER dm, uint32_t shift)
		{
			Word(0xF2800590 | (shift << 16) | EncodeD(dd, 22, 12) | EncodeD(dm, 5, 0));
		}

		//VSHR.U64 Dd, Dm, #shift (1..64)
		void Vshr64(ASM::DOUBLE_REGISTER dd, ASM::DOUBLE_REGISTER dm, uint32_t shift)
		{
			Word(0xF3800090 | (((64 - shift) & 0x3F) << 16) | EncodeD(dd, 22, 12) | EncodeD(dm, 5, 0));
		}

		//VSRA.U64 Dd, Dm, #shift (1..64): Dd += Dm >> shift
		void Vsra64(ASM::DOUBLE_REGISTER dd, ASM::DOUBLE_REGISTER dm, uint32_t shift)
		{
			Word(0xF3800190 | (((64 - shift) & 0x3F) << 16) | EncodeD(dd, 22, 12) | EncodeD(dm, 5, 0));
		}

		//VADD.I64 Dd, Dn, Dm
		void Vadd64(ASM::DOUBLE_REGISTER dd, ASM::DOUBLE_REGISTER dn, ASM::DOUBLE_REGISTER dm)
		{
			Word(0xF2300800 | EncodeD(dd, 22, 12) | EncodeD(dn, 7, 16) | EncodeD(dm, 5, 0));
		}

		//VSLI.32 Qd, Qm, #shift (0..31): Qd = (Qm << shift) | (Qd & ((1 << shift) - 1))
		void Vsli32(ASM::QUAD_REGISTER qd, ASM::QUAD_REGISTER qm, uint32_t shift)
		{
			Word(0xF3800550 | ((32 + shift) << 16) | EncodeD(Lo(qd), 22, 12) | EncodeD(Lo(qm), 5, 0));
		}

		//Sign (bits 7..4: x..w) and zero (3..0) flags from masks in q1 (sign) and q2 (zero):
		//per lane t = s << 4 | z, then t0 << 3 | t1 << 2 | t2 << 1 | t3 with 64-bit shifts
		//(each half holds two lanes; what crosses into the high words is not used)
		void PackSignZero(ASM::REGISTER rd)
		{
			m_asm.Vshr_U32(ASM::q1, ASM::q1, 31);
			m_asm.Vshr_U32(ASM::q2, ASM::q2, 31);
			Vsli32(ASM::q2, ASM::q1, 4);
			Vshl64(ASM::d0, ASM::d4, 3);  //t0 << 3
			Vsra64(ASM::d0, ASM::d4, 30); //+ t1 << 2
			Vshl64(ASM::d1, ASM::d5, 1);  //t2 << 1
			Vsra64(ASM::d1, ASM::d5, 32); //+ t3
			Vadd64(ASM::d0, ASM::d0, ASM::d1);
			m_asm.Vmov(rd, ASM::d0, 0);
		}

		void Prologue()
		{
			m_frameBytes = ((m_gSlots * 4 + 15) & ~15U) + m_qSlots * 16;
			if(m_jitChain)
			{
				//The JIT's chained prolog (CCodeGen_AArch32::Emit_Prolog), for entries from C++
				m_asm.Stmdb(ASM::rSP, 0x4FF0); //r4-r11, lr
				m_asm.Vpush(ASM::d8, 8);
				m_asm.Mov(ASM::r11, ASM::r0);
				m_asm.Ldr(ASM::r9, ASM::r11, ASM::MakeImmediateLdrAddress(offsetof(CMIPS, m_State.cycleQuota)));
				m_asm.Ldr(ASM::r10, ASM::r11, ASM::MakeImmediateLdrAddress(offsetof(CMIPS, m_fastRamBase)));
				LoadLiteral(ASM::q6, 0x7F7FFFFF, 0x7F7FFFFF, 0x7F7FFFFF, 0x7F7FFFFF);
				LoadLiteral(ASM::q7, 0xFF7FFFFF, 0xFF7FFFFF, 0xFF7FFFFF, 0xFF7FFFFF);
				m_asm.Mov(ASM::r0, ASM::rSP);
				m_asm.Bic(ASM::rSP, ASM::rSP, ASM::MakeImmediateAluOperand(0xF, 0));
				m_asm.Sub(ASM::rSP, ASM::rSP, ASM::MakeImmediateAluOperand(0xC, 0));
				m_asm.Stmdb(ASM::rSP, 1 << ASM::r0);
				m_asm.Sub(ASM::rSP, ASM::rSP, ASM::MakeImmediateAluOperand(0x2, 12)); //0x200
				//Link entry: the quota from r9 into the context (the code keeps it there), the spill frame
				m_chainEntry = static_cast<uint32_t>(m_stream.GetSize());
				if(!m_quotaR9) m_asm.Str(ASM::r9, ASM::r11, ASM::MakeImmediateLdrAddress(offsetof(CMIPS, m_State.cycleQuota)));
				if(m_frameBytes)
				{
					ASM::ImmediateAluOperand imm;
					if(AluImmediate(m_frameBytes, imm)) m_asm.Sub(ASM::rSP, ASM::rSP, imm);
					else
					{
						LoadConst(ASM::r12, m_frameBytes);
						m_asm.Sub(ASM::rSP, ASM::rSP, ASM::r12);
					}
				}
				if(m_clamp) LoadClampMasks();
				return;
			}
			if(m_chainTable) m_frameBytes = CHAIN_FRAME; //one frame for the whole chain (its last 16 bytes: the chained flag)
			m_asm.Stmdb(ASM::rSP, 0x4FF0); //r4-r11, lr
			m_asm.Vpush(ASM::d8, 8);
			m_asm.Mov(ASM::r11, ASM::r0);
			//16-byte aligned frame (the slots are accessed with aligned VLD1/VST1)
			m_asm.Mov(ASM::r0, ASM::rSP);
			m_asm.Bic(ASM::rSP, ASM::rSP, ASM::MakeImmediateAluOperand(0xF, 0));
			m_asm.Sub(ASM::rSP, ASM::rSP, ASM::MakeImmediateAluOperand(0xC, 0));
			m_asm.Stmdb(ASM::rSP, 1 << ASM::r0);
			if(m_frameBytes)
			{
				ASM::ImmediateAluOperand imm;
				if(AluImmediate(m_frameBytes, imm)) m_asm.Sub(ASM::rSP, ASM::rSP, imm);
				else
				{
					LoadConst(ASM::r12, m_frameBytes);
					m_asm.Sub(ASM::rSP, ASM::rSP, ASM::r12);
				}
			}
			if(m_chainTable)
			{
				//First entry: not chained (a bail then returns 0). Blocks jumping here come in below
				m_asm.Mov(ASM::r0, ASM::MakeImmediateAluOperand(0, 0));
				m_asm.Str(ASM::r0, ASM::rSP, ASM::MakeImmediateLdrAddress(CHAIN_FLAG));
				m_chainEntry = static_cast<uint32_t>(m_stream.GetSize());
			}
			if(m_clamp) LoadClampMasks();
			if(m_pinned) m_asm.Ldr(ASM::r10, ContextBase(m_pinnedOffset), ASM::MakeImmediateLdrAddress(m_pinnedOffset & 0xFFF));
		}

		static constexpr uint32_t CHAIN_FLAG = CHAIN_FRAME - 16;

		//Leaving through an exit that continues: to the next block's code when the table has it
		void ChainExit()
		{
			auto exit = m_asm.CreateLabel();
			m_asm.Ldr(ASM::r0, ASM::r11, ASM::MakeImmediateLdrAddress(offsetof(MIPSSTATE, nPC)));
			m_asm.Ubfx(ASM::r0, ASM::r0, 3, 11);
			LoadConst(ASM::r12, static_cast<uint32_t>(reinterpret_cast<uintptr_t>(m_chainTable)));
			m_asm.Ldr(ASM::r12, ASM::r12, ASM::MakeRegisterLdrAddress(ASM::r0, ASM::SHIFT_LSL, 2));
			m_asm.Mov(ASM::r0, ASM::MakeImmediateAluOperand(1, 0));
			m_asm.Cmp(ASM::r12, ASM::MakeImmediateAluOperand(0, 0));
			m_asm.BCc(ASM::CONDITION_EQ, exit);
			m_asm.Str(ASM::r0, ASM::rSP, ASM::MakeImmediateLdrAddress(CHAIN_FLAG));
			m_asm.Bx(ASM::r12);
			m_asm.MarkLabel(exit);
			Epilogue(); //r0 = 1
		}

		void LoadClampMasks()
		{
			LoadLiteral(ASM::q12, 0x7F7FFFFF, 0x7F7FFFFF, 0x7F7FFFFF, 0x7F7FFFFF);
			LoadLiteral(ASM::q13, 0xFF7FFFFF, 0xFF7FFFFF, 0xFF7FFFFF, 0xFF7FFFFF);
		}

		//EeRec (JIT chain): the spill frame dropped, the pinned registers loaded again
		void LeaveJitFrame()
		{
			if(m_frameBytes)
			{
				ASM::ImmediateAluOperand imm;
				if(AluImmediate(m_frameBytes, imm)) m_asm.Add(ASM::rSP, ASM::rSP, imm);
				else
				{
					LoadConst(ASM::r12, m_frameBytes);
					m_asm.Add(ASM::rSP, ASM::rSP, ASM::r12);
				}
			}
			if(!m_quotaR9) m_asm.Ldr(ASM::r9, ASM::r11, ASM::MakeImmediateLdrAddress(offsetof(CMIPS, m_State.cycleQuota)));
			m_asm.Ldr(ASM::r10, ASM::r11, ASM::MakeImmediateLdrAddress(offsetof(CMIPS, m_fastRamBase)));
		}

		void Epilogue()
		{
			if(m_jitChain)
			{
				//Back to the executor: the chained epilog (the quota is in the context already, or stored from r9)
				if(m_quotaR9) m_asm.Str(ASM::r9, ASM::r11, ASM::MakeImmediateLdrAddress(offsetof(CMIPS, m_State.cycleQuota)));
				LeaveJitFrame();
				m_asm.Add(ASM::rSP, ASM::rSP, ASM::MakeImmediateAluOperand(0x2, 12)); //0x200
				m_asm.Ldmia(ASM::rSP, 1 << ASM::r3);
				m_asm.Mov(ASM::rSP, ASM::r3);
				m_asm.Vpop(ASM::d8, 8);
				m_asm.Ldmia(ASM::rSP, 0x8FF0); //r4-r11, pc
				return;
			}
			if(m_frameBytes)
			{
				ASM::ImmediateAluOperand imm;
				if(AluImmediate(m_frameBytes, imm)) m_asm.Add(ASM::rSP, ASM::rSP, imm);
				else
				{
					LoadConst(ASM::r12, m_frameBytes);
					m_asm.Add(ASM::rSP, ASM::rSP, ASM::r12);
				}
			}
			m_asm.Ldmia(ASM::rSP, 1 << ASM::r3);
			m_asm.Mov(ASM::rSP, ASM::r3);
			m_asm.Vpop(ASM::d8, 8);
			m_asm.Ldmia(ASM::rSP, 0x8FF0); //r4-r11, pc
		}

		//The address of a LoadRef/StoreRef(Masked) in r12, or a base register and immediate offset
		struct ADDRESS
		{
			ASM::REGISTER base = ASM::r12;
			uint32_t offset = 0;
		};

		ADDRESS Address(const CInst& i, bool needRegister)
		{
			ADDRESS result;
			ASM::REGISTER base;
			uint32_t offset = 0;
			if(m_values[i.a].place == Place::FieldRef)
			{
				base = ASM::r11;
				offset = m_f.insts[i.a].offset;
			}
			else
				base = UseR(i.a, ASM::r0);
			uint32_t scale = ((i.op == Op::LoadRef) || (i.op == Op::StoreRef)) ? i.scale : 1;
			uint32_t index = 0;
			if(i.b && IsConstI(i.b, index))
			{
				offset += index * scale;
			}
			else if(i.b)
			{
				uint8_t shift = static_cast<uint8_t>(Log2(scale));
				bool contextBase = m_values[i.a].place == Place::FieldRef;
				if(!needRegister && (offset < 4096) && contextBase && m_r12.valid && (m_r12.index == i.b) && (m_r12.shift == shift))
				{
					//r12 = context + index << shift from the access just before (a ring's time and value)
					result.offset = offset;
					return result;
				}
				m_r12.valid = false;
				auto indexReg = UseR(i.b, ASM::r1);
				auto addIndex = [&](ASM::REGISTER from) {
					if(shift)
						m_asm.Add(ASM::r12, from, ASM::MakeRegisterAluOperand(indexReg, ASM::MakeConstantShift(ASM::SHIFT_LSL, shift)));
					else
						m_asm.Add(ASM::r12, from, indexReg);
				};
				if(!needRegister && (offset < 4096))
				{
					//base + index, the offset in the load/store
					addIndex(base);
					result.offset = offset;
					if(contextBase)
					{
						m_r12.valid = true;
						m_r12.index = i.b;
						m_r12.shift = shift;
					}
					return result;
				}
				ASM::REGISTER sum = base;
				if(offset)
				{
					AddImm(ASM::r12, base, offset);
					sum = ASM::r12;
				}
				addIndex(sum);
				return result;
			}
			if(!needRegister && (offset < 4096))
			{
				result.base = base;
				result.offset = offset;
				return result;
			}
			m_r12.valid = false;
			AddImm(ASM::r12, base, offset);
			return result;
		}

		bool Aligned16(const CInst& i) const
		{
			//Context fields: their offset; elsewhere (VU memory) not assumed
			if(m_values[i.a].place != Place::FieldRef) return false;
			uint32_t scale = ((i.op == Op::LoadRef) || (i.op == Op::StoreRef)) ? i.scale : 1;
			uint32_t index = 0;
			if(i.b && !IsConstI(i.b, index) && ((scale & 15) != 0)) return false;
			return ((m_f.insts[i.a].offset + index * scale) & 15) == 0;
		}

		//---- Operations ----------------------------------------------------------------------

		template <typename F>
		void IntBinary(ValueId id, const CInst& i, F regOp)
		{
			auto d = DefR(id);
			auto a = UseR(i.a, ASM::r0);
			auto b = UseR(i.b, ASM::r1);
			regOp(d, a, b);
			CommitR(id, d);
		}

		void Alu(ValueId id, const CInst& i)
		{
			auto d = DefR(id);
			uint32_t value = 0;
			ASM::ImmediateAluOperand imm;
			if(IsConstI(i.b, value))
			{
				auto a = UseR(i.a, ASM::r0);
				bool done = true;
				switch(i.op)
				{
				case Op::Add:
					if(AluImmediate(value, imm)) m_asm.Add(d, a, imm);
					else if(AluImmediate(0U - value, imm)) m_asm.Sub(d, a, imm);
					else done = false;
					break;
				case Op::Sub:
					if(AluImmediate(value, imm)) m_asm.Sub(d, a, imm);
					else if(AluImmediate(0U - value, imm)) m_asm.Add(d, a, imm);
					else done = false;
					break;
				case Op::And:
					if(AluImmediate(value, imm)) m_asm.And(d, a, imm);
					else if(AluImmediate(~value, imm)) m_asm.Bic(d, a, imm);
					else if((value != 0) && (value != 0xFFFFFFFFU) && ((value & (value + 1)) == 0)) m_asm.Ubfx(d, a, 0, static_cast<uint8_t>(32 - __builtin_clz(value))); //(VU memory addresses: & 0x3FFF)
					else done = false;
					break;
				case Op::Or:
					if(AluImmediate(value, imm)) m_asm.Or(d, a, imm);
					else done = false;
					break;
				case Op::Xor:
					if(AluImmediate(value, imm)) m_asm.Eor(d, a, imm);
					else done = false;
					break;
				default:
					done = false;
					break;
				}
				if(done)
				{
					CommitR(id, d);
					return;
				}
			}
			auto a = UseR(i.a, ASM::r0);
			auto b = UseR(i.b, ASM::r1);
			switch(i.op)
			{
			case Op::Add: m_asm.Add(d, a, b); break;
			case Op::Sub: m_asm.Sub(d, a, b); break;
			case Op::And: m_asm.And(d, a, b); break;
			case Op::Or: m_asm.Or(d, a, b); break;
			case Op::Xor: m_asm.Eor(d, a, b); break;
			default: break;
			}
			CommitR(id, d);
		}

		void Shift(ValueId id, const CInst& i, ASM::SHIFT type)
		{
			auto d = DefR(id);
			auto a = UseR(i.a, ASM::r0);
			uint32_t amount = 0;
			if(IsConstI(i.b, amount))
			{
				amount &= 31;
				if(amount == 0) m_asm.Mov(d, a);
				else m_asm.Mov(d, ASM::MakeRegisterAluOperand(a, ASM::MakeConstantShift(type, static_cast<uint8_t>(amount))));
			}
			else
			{
				auto b = UseR(i.b, ASM::r1);
				m_asm.And(ASM::r2, b, ASM::MakeImmediateAluOperand(0x1F, 0));
				m_asm.Mov(d, ASM::MakeRegisterAluOperand(a, ASM::MakeVariableShift(type, ASM::r2)));
			}
			CommitR(id, d);
		}

		//Flags from comparing a and b (b as an immediate when it can be)
		void Compare(const CInst& i)
		{
			auto a = UseR(i.a, ASM::r0);
			uint32_t value = 0;
			ASM::ImmediateAluOperand imm;
			if(IsConstI(i.b, value) && AluImmediate(value, imm)) m_asm.Cmp(a, imm);
			else if(IsConstI(i.b, value) && AluImmediate(0U - value, imm)) m_asm.Cmn(a, imm);
			else m_asm.Cmp(a, UseR(i.b, ASM::r1));
		}

		template <void (ASM::*OP)(ASM::QUAD_REGISTER, ASM::QUAD_REGISTER, ASM::QUAD_REGISTER)>
		void Md3(ValueId id, const CInst& i)
		{
			auto a = UseQ(i.a, ASM::q14);
			auto b = UseQ(i.b, ASM::q15);
			auto d = DefQ(id);
			(m_asm.*OP)(d, a, b);
			CommitQ(id, d);
		}

		template <void (ASM::*OP)(ASM::QUAD_REGISTER, ASM::QUAD_REGISTER)>
		void Md2(ValueId id, const CInst& i)
		{
			auto a = UseQ(i.a, ASM::q14);
			auto d = DefQ(id);
			(m_asm.*OP)(d, a);
			CommitQ(id, d);
		}

		template <void (ASM::*OP)(ASM::QUAD_REGISTER, ASM::QUAD_REGISTER, uint8)>
		void MdShift(ValueId id, const CInst& i)
		{
			auto a = UseQ(i.a, ASM::q14);
			auto d = DefQ(id);
			if(i.imm == 0) MoveQ(d, a);
			else (m_asm.*OP)(d, a, i.imm);
			CommitQ(id, d);
		}

		//Scalar VFP: a in s0, b in s2, result from s4
		template <void (ASM::*OP)(ASM::SINGLE_REGISTER, ASM::SINGLE_REGISTER, ASM::SINGLE_REGISTER)>
		void Fp3(ValueId id, const CInst& i)
		{
			m_asm.Vmov(ASM::d0, UseR(i.a, ASM::r0), 0);
			m_asm.Vmov(ASM::d1, UseR(i.b, ASM::r1), 0);
			(m_asm.*OP)(ASM::s4, ASM::s0, ASM::s2);
			auto d = DefR(id);
			m_asm.Vmov(d, ASM::d2, 0);
			CommitR(id, d);
		}

		template <void (ASM::*OP)(ASM::SINGLE_REGISTER, ASM::SINGLE_REGISTER)>
		void Fp2(ValueId id, const CInst& i)
		{
			m_asm.Vmov(ASM::d0, UseR(i.a, ASM::r0), 0);
			(m_asm.*OP)(ASM::s4, ASM::s0);
			auto d = DefR(id);
			m_asm.Vmov(d, ASM::d2, 0);
			CommitR(id, d);
		}

		//NEON on the first lanes (as the JIT does FP_MIN/FP_MAX): a in s0, b in s4, result s8
		template <void (ASM::*OP)(ASM::QUAD_REGISTER, ASM::QUAD_REGISTER, ASM::QUAD_REGISTER)>
		void FpNeon(ValueId id, const CInst& i)
		{
			m_asm.Vmov(ASM::d0, UseR(i.a, ASM::r0), 0);
			m_asm.Vmov(ASM::d2, UseR(i.b, ASM::r1), 0);
			(m_asm.*OP)(ASM::q2, ASM::q0, ASM::q1);
			auto d = DefR(id);
			m_asm.Vmov(d, ASM::d4, 0);
			CommitR(id, d);
		}

		//EeRec: a guest memory access as Play's AArch32 JIT makes it (Emit_GuestLoad/Store and their 64 and
		//128-bit forms): RAM inline (fast RAM: base + address), the page lookup and the handler call out
		//of line, the exception poison after the handler
		void EmitGuestAccess(ValueId id, const CInst& i)
		{
			typedef Jitter::GUEST_MEMOP_INFO INFO;
			uint32_t info = i.cst[0];
			uint32_t size = INFO::GetSize(info);
			bool sign = INFO::IsSignExtend(info);
			bool store = (i.op == Op::GuestStore);
			bool fast = (INFO::GetFastRam(info) == INFO::FAST_RAM_EE);
			uint32_t tableOffset = INFO::GetPageTableOffset(info);
			uint32_t handler = i.cst[1];
			auto address = UseR(i.a, ASM::r0);
			//Operands and result: core registers for 1-4 bytes, NEON for 8 and 16
			ASM::REGISTER valueR = ASM::r2, resultR = ASM::r3;
			ASM::QUAD_REGISTER valueQ = ASM::q14, resultQ = ASM::q14;
			if(store)
			{
				if(size <= 4) valueR = UseR(i.c, ASM::r2);
				else valueQ = UseQ(i.c, ASM::q14);
			}
			else
			{
				if(size <= 4) resultR = DefR(id);
				else resultQ = DefQ(id);
			}
			//An access at host address r3 (wide) or [r12 + offset register] (narrow)
			auto access = [this, size, sign, store, valueR, resultR, valueQ, resultQ](ASM::REGISTER base, ASM::REGISTER offset, bool wide) {
				if(size <= 4)
				{
					auto addr = ASM::MakeRegisterLdrAddress(offset);
					switch(size)
					{
					case 4:
						if(store) m_asm.Str(valueR, base, addr);
						else m_asm.Ldr(resultR, base, addr);
						break;
					case 2:
						if(store) m_asm.Strh(valueR, base, addr);
						else if(sign) m_asm.Ldrsh(resultR, base, offset);
						else m_asm.Ldrh(resultR, base, addr);
						break;
					default:
						if(store) m_asm.Strb(valueR, base, addr);
						else if(sign) m_asm.Ldrsb(resultR, base, offset);
						else m_asm.Ldrb(resultR, base, addr);
						break;
					}
					return;
				}
				(void)base;
				(void)offset;
				(void)wide;
				//r3: the host address
				if(size == 16)
				{
					if(store) m_asm.Vst1_32x4(valueQ, ASM::r3);
					else m_asm.Vld1_32x4(resultQ, ASM::r3);
				}
				else if(store)
				{
					m_asm.Vmov(ASM::r0, Lo(valueQ), 0);
					m_asm.Vmov(ASM::r1, Lo(valueQ), 1);
					m_asm.Strd(ASM::r0, ASM::r3, ASM::MakeImmediateLdrAddress(0));
				}
				else
				{
					m_asm.Vld1_32x2(Lo(resultQ), ASM::r3);
					m_asm.Vmov_I64(Hi(resultQ), 0);
				}
			};
			auto done = m_asm.CreateLabel();
			auto cold = m_asm.CreateLabel();
			uint32_t constant = 0;
			bool known = IsConstI(i.a, constant);
			if(known && fast && ((constant & 0xFE000000) == 0))
			{
				//A constant RAM address: base + constant, no check
				auto base = i.b ? UseR(i.b, ASM::r12) : ASM::r12;
				if(!i.b) m_asm.Ldr(ASM::r12, ASM::r11, ASM::MakeImmediateLdrAddress(tableOffset + sizeof(void*)));
				uint32_t aligned = (size > 4) ? (constant & ~(size - 1)) : constant;
				LoadConst(ASM::r3, aligned);
				if(size <= 4)
				{
					access(base, ASM::r3, false);
				}
				else
				{
					m_asm.Add(ASM::r3, base, ASM::r3);
					access(ASM::r3, ASM::r3, true);
				}
				if(!store)
				{
					if(size <= 4) CommitR(id, resultR);
					else CommitQ(id, resultQ);
				}
				return;
			}
			if(known)
			{
				//A constant address outside RAM (scratchpad, ...): its page entry at a known index, inline;
				//the handler out of line when the page is unmapped
				m_asm.Ldr(ASM::r12, ASM::r11, ASM::MakeImmediateLdrAddress(tableOffset));
				uint32_t index = (constant >> 12) * 4;
				if(index < 0x1000)
				{
					m_asm.Ldr(ASM::r12, ASM::r12, ASM::MakeImmediateLdrAddress(index));
				}
				else
				{
					LoadConst(ASM::r3, index);
					m_asm.Ldr(ASM::r12, ASM::r12, ASM::MakeRegisterLdrAddress(ASM::r3));
				}
				m_asm.Cmp(ASM::r12, ASM::MakeImmediateAluOperand(0, 0));
				m_asm.BCc(ASM::CONDITION_EQ, cold);
				uint32_t offset = constant & 0xFFF;
				if(size == 4) offset &= ~3U;
				else if(size == 2) offset &= ~1U;
				else if(size > 4) offset &= ~(size - 1);
				if(size <= 4)
				{
					LoadConst(ASM::r3, offset);
					access(ASM::r12, ASM::r3, false);
				}
				else
				{
					AddImm(ASM::r3, ASM::r12, offset);
					access(ASM::r3, ASM::r3, true);
				}
			}
			else if(fast)
			{
				//RAM (0 to 32 MB): base + address
				auto base = i.b ? UseR(i.b, ASM::r12) : ASM::r12;
				if(!i.b) m_asm.Ldr(ASM::r12, ASM::r11, ASM::MakeImmediateLdrAddress(tableOffset + sizeof(void*)));
				m_asm.Tst(address, ASM::MakeImmediateAluOperand(0xFE, 4));
				m_asm.BCc(ASM::CONDITION_NE, cold);
				if(size <= 4)
				{
					access(base, address, false);
				}
				else
				{
					m_asm.Bic(ASM::r3, address, ASM::MakeImmediateAluOperand(static_cast<uint8_t>(size - 1), 0));
					m_asm.Add(ASM::r3, base, ASM::r3);
					access(ASM::r3, ASM::r3, true);
				}
			}
			else
			{
				m_asm.BCc(ASM::CONDITION_AL, cold);
			}
			m_asm.MarkLabel(done);
			if(!store)
			{
				if(size <= 4) CommitR(id, resultR);
				else CommitQ(id, resultQ);
			}
			bool poison = Jitter::CCodeGen_AArch32::GetExceptionPoison();
			m_cold.push_back([=]() {
				auto slow = m_asm.CreateLabel();
				m_asm.MarkLabel(cold);
				//The page: table[address >> 12], 0 when unmapped
				m_asm.Ldr(ASM::r12, ASM::r11, ASM::MakeImmediateLdrAddress(tableOffset));
				m_asm.Mov(ASM::r3, ASM::MakeRegisterAluOperand(address, ASM::MakeConstantShift(ASM::SHIFT_LSR, 12)));
				m_asm.Ldr(ASM::r12, ASM::r12, ASM::MakeRegisterLdrAddress(ASM::r3, ASM::SHIFT_LSL, 2));
				m_asm.Cmp(ASM::r12, ASM::MakeImmediateAluOperand(0, 0));
				m_asm.BCc(ASM::CONDITION_EQ, slow);
				if(size <= 4)
				{
					if(size == 4)
					{
						m_asm.Ubfx(ASM::r3, address, 2, 10);
						m_asm.Mov(ASM::r3, ASM::MakeRegisterAluOperand(ASM::r3, ASM::MakeConstantShift(ASM::SHIFT_LSL, 2)));
					}
					else
					{
						m_asm.Ubfx(ASM::r3, address, 0, 12);
						if(size == 2) m_asm.Bic(ASM::r3, ASM::r3, ASM::MakeImmediateAluOperand(1, 0));
					}
					access(ASM::r12, ASM::r3, false);
				}
				else
				{
					uint8_t shift = (size == 16) ? 4 : 3;
					m_asm.Ubfx(ASM::r3, address, shift, 12 - shift);
					m_asm.Add(ASM::r3, ASM::r12, ASM::MakeRegisterAluOperand(ASM::r3, ASM::MakeConstantShift(ASM::SHIFT_LSL, shift)));
					access(ASM::r3, ASM::r3, true);
				}
				m_asm.BCc(ASM::CONDITION_AL, done);
				//The handler: (context, address) -> value, (context, value, address), or with a value pointer
				m_asm.MarkLabel(slow);
				if(size <= 4)
				{
					if(store)
					{
						m_asm.Mov(ASM::r12, address);
						if(valueR != ASM::r1) m_asm.Mov(ASM::r1, valueR);
						m_asm.Mov(ASM::r2, ASM::r12);
					}
					else if(address != ASM::r1)
					{
						m_asm.Mov(ASM::r1, address);
					}
					m_asm.Mov(ASM::r0, ASM::r11);
					LoadPointer(ASM::r12, handler);
					m_asm.Blx(ASM::r12);
					if(!store)
					{
						if(sign && (size == 1)) m_asm.Sxtb(resultR, ASM::r0);
						else if(sign && (size == 2)) m_asm.Sxth(resultR, ASM::r0);
						else if(resultR != ASM::r0) m_asm.Mov(resultR, ASM::r0);
					}
				}
				else
				{
					//A 16-byte buffer on the stack for the value
					m_asm.Sub(ASM::rSP, ASM::rSP, ASM::MakeImmediateAluOperand(16, 0));
					if(store)
					{
						Vst1Unaligned(valueQ, ASM::rSP);
					}
					if(address != ASM::r1) m_asm.Mov(ASM::r1, address);
					m_asm.Mov(ASM::r0, ASM::r11);
					m_asm.Mov(ASM::r2, ASM::rSP);
					LoadPointer(ASM::r12, handler);
					m_asm.Blx(ASM::r12);
					if(!store)
					{
						m_asm.Vld1_32x4_u(resultQ, ASM::rSP);
						if(size == 8) m_asm.Vmov_I64(Hi(resultQ), 0);
					}
					m_asm.Add(ASM::rSP, ASM::rSP, ASM::MakeImmediateAluOperand(16, 0));
				}
				if(m_clamp) LoadClampMasks();
				if(poison)
				{
					//An exception raised by the handler: the quota's top two bits set, as the JIT does
					auto skip = m_asm.CreateLabel();
					m_asm.Ldr(ASM::r12, ASM::r11, ASM::MakeImmediateLdrAddress(offsetof(CMIPS, m_State.nHasException)));
					m_asm.Cmp(ASM::r12, ASM::MakeImmediateAluOperand(0, 0));
					m_asm.BCc(ASM::CONDITION_EQ, skip);
					if(m_quotaR9)
					{
						m_asm.Or(ASM::r9, ASM::r9, ASM::MakeImmediateAluOperand(3, 1));
					}
					else
					{
						m_asm.Ldr(ASM::r12, ASM::r11, ASM::MakeImmediateLdrAddress(offsetof(CMIPS, m_State.cycleQuota)));
						m_asm.Or(ASM::r12, ASM::r12, ASM::MakeImmediateAluOperand(3, 1));
						m_asm.Str(ASM::r12, ASM::r11, ASM::MakeImmediateLdrAddress(offsetof(CMIPS, m_State.cycleQuota)));
					}
					m_asm.MarkLabel(skip);
				}
				m_asm.BCc(ASM::CONDITION_AL, done);
			});
		}

		bool Emit(ValueId id, std::string& error)
		{
			const auto& i = m_f.insts[id];
			//r12 is kept only from one 32-bit indexed access to the next (nothing else touches it there)
			if(!(((i.op == Op::LoadRef) || (i.op == Op::StoreRef)) && (i.type == Type::I32))) m_r12.valid = false;
			switch(i.op)
			{
			case Op::Nop:
			case Op::FieldRef:
			case Op::CtxRef:
				break;
			case Op::Const:
				if(i.type == Type::V128)
				{
					if(m_values[id].place == Place::ConstQ) break; //made where used
					auto d = DefQ(id);
					LoadLiteral(d, i.cst);
					CommitQ(id, d);
				}
				break;
			case Op::LoadField:
				if(m_values[id].place == Place::FieldRemat) break; //loaded where used
				if(i.type == Type::V128)
				{
					auto d = DefQ(id);
					AddImm(ASM::r12, ASM::r11, i.offset);
					if(i.offset & 15) m_asm.Vld1_32x4_u(d, ASM::r12);
					else m_asm.Vld1_32x4(d, ASM::r12);
					CommitQ(id, d);
				}
				else if(IsQuota(i))
				{
					auto d = DefR(id);
					m_asm.Mov(d, ASM::r9);
					CommitR(id, d);
				}
				else
				{
					auto d = DefR(id);
					m_asm.Ldr(d, ContextBase(i.offset), ASM::MakeImmediateLdrAddress(i.offset & 0xFFF));
					CommitR(id, d);
				}
				break;
			case Op::StoreField:
				if(m_f.insts[i.a].type == Type::V128)
				{
					auto a = UseQ(i.a, ASM::q14);
					AddImm(ASM::r12, ASM::r11, i.offset);
					if(i.offset & 15) Vst1Unaligned(a, ASM::r12);
					else m_asm.Vst1_32x4(a, ASM::r12);
				}
				else if(IsQuota(i))
				{
					auto a = UseR(i.a, ASM::r0);
					m_asm.Mov(ASM::r9, a);
				}
				else
				{
					auto a = UseR(i.a, ASM::r0);
					m_asm.Str(a, ContextBase(i.offset), ASM::MakeImmediateLdrAddress(i.offset & 0xFFF));
				}
				break;
			case Op::LoadPtrField:
			{
				if((m_values[id].place == Place::FieldRemat) || (m_values[id].place == Place::Pinned)) break; //loaded where used (or at the entry)
				auto d = DefR(id);
				m_asm.Ldr(d, ContextBase(i.offset), ASM::MakeImmediateLdrAddress(i.offset & 0xFFF));
				CommitR(id, d);
				break;
			}
			case Op::AddRef:
			{
				uint32_t value = 0;
				auto d = DefR(id);
				auto a = UseR(i.a, ASM::r0);
				if(IsConstI(i.b, value)) AddImm(d, a, value);
				else m_asm.Add(d, a, UseR(i.b, ASM::r1));
				CommitR(id, d);
				break;
			}
			case Op::LoadRef:
				if(i.type == Type::V128)
				{
					bool aligned = Aligned16(i);
					auto address = Address(i, true);
					auto d = DefQ(id);
					if(aligned) m_asm.Vld1_32x4(d, address.base);
					else m_asm.Vld1_32x4_u(d, address.base);
					CommitQ(id, d);
				}
				else
				{
					auto address = Address(i, false);
					auto d = DefR(id);
					m_asm.Ldr(d, address.base, ASM::MakeImmediateLdrAddress(address.offset));
					CommitR(id, d);
				}
				break;
			case Op::StoreRef:
				if(m_f.insts[i.c].type == Type::V128)
				{
					bool aligned = Aligned16(i);
					auto value = UseQ(i.c, ASM::q14);
					auto address = Address(i, true);
					if(aligned) m_asm.Vst1_32x4(value, address.base);
					else Vst1Unaligned(value, address.base);
				}
				else
				{
					auto value = UseR(i.c, ASM::r2);
					auto address = Address(i, false);
					m_asm.Str(value, address.base, ASM::MakeImmediateLdrAddress(address.offset));
				}
				break;
			case Op::LoadRefMasked:
			{
				auto address = Address(i, true);
				m_asm.Vld1_32x4_u(ASM::q1, address.base);
				auto c = UseQ(i.c, ASM::q14);
				auto d = DefQ(id);
				MoveQ(d, c);
				Blend(d, ASM::q1, i.mask);
				CommitQ(id, d);
				break;
			}
			case Op::StoreRefMasked:
			{
				auto value = UseQ(i.c, ASM::q14);
				auto address = Address(i, true);
				if((i.mask & 0xF) == 0xF)
				{
					Vst1Unaligned(value, address.base);
					break;
				}
				//The lanes through r2: the base may be r0 (a pointer reloaded from its field or a spill slot)
				for(unsigned int lane = 0; lane < 4; lane++)
				{
					if(!(i.mask & (1 << lane))) continue;
					m_asm.Vmov(ASM::r2, (lane < 2) ? Lo(value) : Hi(value), lane & 1);
					m_asm.Str(ASM::r2, address.base, ASM::MakeImmediateLdrAddress(lane * 4));
				}
				break;
			}
			case Op::Add:
			case Op::Sub:
			case Op::And:
			case Op::Or:
			case Op::Xor:
				Alu(id, i);
				break;
			case Op::Not:
			{
				auto d = DefR(id);
				m_asm.Mvn(d, UseR(i.a, ASM::r0));
				CommitR(id, d);
				break;
			}
			case Op::Shl: Shift(id, i, ASM::SHIFT_LSL); break;
			case Op::Srl: Shift(id, i, ASM::SHIFT_LSR); break;
			case Op::Sra: Shift(id, i, ASM::SHIFT_ASR); break;
			case Op::Cmp:
			{
				if(m_values[id].place == Place::FusedCmp) break;
				Compare(i);
				auto d = DefR(id);
				m_asm.Mov(d, ASM::MakeImmediateAluOperand(0, 0));
				m_asm.MovCc(ArmCondition(i.cond), d, ASM::MakeImmediateAluOperand(1, 0));
				CommitR(id, d);
				break;
			}
			case Op::Select:
			{
				if(m_values[i.a].place == Place::FusedCmp)
				{
					//d = c, then b where the compare holds (the loads below leave the flags)
					const auto& cmp = m_f.insts[i.a];
					Compare(cmp);
					auto b = UseR(i.b, ASM::r1);
					auto c = UseR(i.c, ASM::r2);
					auto d = DefR(id);
					m_asm.Mov(d, c);
					m_asm.MovCc(ArmCondition(cmp.cond), d, b);
					CommitR(id, d);
					break;
				}
				auto cond = UseR(i.a, ASM::r0);
				auto b = UseR(i.b, ASM::r1);
				auto c = UseR(i.c, ASM::r2);
				auto d = DefR(id);
				m_asm.Mov(d, c);
				m_asm.Tst(cond, cond);
				m_asm.MovCc(ASM::CONDITION_NE, d, b);
				CommitR(id, d);
				break;
			}
			case Op::MdAddW: Md3<&ASM::Vadd_I32>(id, i); break;
			case Op::MdSubW: Md3<&ASM::Vsub_I32>(id, i); break;
			case Op::MdAddS: Md3<&ASM::Vadd_F32>(id, i); break;
			case Op::MdSubS: Md3<&ASM::Vsub_F32>(id, i); break;
			case Op::MdMulS: Md3<&ASM::Vmul_F32>(id, i); break;
			case Op::MdMinS: Md3<&ASM::Vmin_F32>(id, i); break;
			case Op::MdMaxS: Md3<&ASM::Vmax_F32>(id, i); break;
			case Op::MdCmpEqW: Md3<&ASM::Vceq_I32>(id, i); break;
			case Op::MdCmpGtW: Md3<&ASM::Vcgt_I32>(id, i); break;
			case Op::MdMinW: Md3<&ASM::Vmin_I32>(id, i); break;
			case Op::MdMaxW: Md3<&ASM::Vmax_I32>(id, i); break;
			case Op::MdAnd: Md3<&ASM::Vand>(id, i); break;
			case Op::MdOr: Md3<&ASM::Vorr>(id, i); break;
			case Op::MdXor: Md3<&ASM::Veor>(id, i); break;
			case Op::MdAbsS: Md2<&ASM::Vabs_F32>(id, i); break;
			case Op::MdNegS: Md2<&ASM::Vneg_F32>(id, i); break;
			case Op::MdNot: Md2<&ASM::Vmvn>(id, i); break;
			case Op::MdToInt32TruncS: Md2<&ASM::Vcvt_S32_F32>(id, i); break;
			case Op::MdToSingleI32: Md2<&ASM::Vcvt_F32_S32>(id, i); break;
			case Op::MdSllW: MdShift<&ASM::Vshl_I32>(id, i); break;
			case Op::MdSrlW: MdShift<&ASM::Vshr_U32>(id, i); break;
			case Op::MdSraW: MdShift<&ASM::Vshr_I32>(id, i); break;
			case Op::MdDivS:
			{
				//VFP per lane in s registers (q0-q2), as the JIT does
				MoveQ(ASM::q1, UseQ(i.a, ASM::q14));
				MoveQ(ASM::q2, UseQ(i.b, ASM::q15));
				for(int lane = 0; lane < 4; lane++) m_asm.Vdiv_F32(S(lane), S(4 + lane), S(8 + lane));
				auto d = DefQ(id);
				MoveQ(d, ASM::q0);
				CommitQ(id, d);
				break;
			}
			case Op::MdClampS:
			{
				auto a = UseQ(i.a, ASM::q14);
				auto d = DefQ(id);
				m_asm.Vmin_I32(d, a, ASM::q12);
				m_asm.Vmin_U32(d, d, ASM::q13);
				CommitQ(id, d);
				break;
			}
			case Op::MdBitSelect:
			{
				//(c & a) | (~c & b): VBSL with the selector in the destination
				auto a = UseQ(i.a, ASM::q14);
				auto b = UseQ(i.b, ASM::q15);
				auto c = UseQ(i.c, ASM::q0);
				auto d = DefQ(id);
				if((d != a) && (d != b))
				{
					MoveQ(d, c);
					m_asm.Vbsl(d, a, b);
				}
				else
				{
					MoveQ(ASM::q0, c);
					m_asm.Vbsl(ASM::q0, a, b);
					MoveQ(d, ASM::q0);
				}
				CommitQ(id, d);
				break;
			}
			case Op::MdExpandW:
			{
				auto a = UseR(i.a, ASM::r0);
				auto d = DefQ(id);
				m_asm.Vdup(d, a);
				CommitQ(id, d);
				break;
			}
			case Op::MdExpandLane:
			{
				auto a = UseQ(i.a, ASM::q14);
				auto d = DefQ(id);
				uint8_t lane = i.imm & 3;
				m_asm.Vdup_32(d, (lane < 2) ? Lo(a) : Hi(a), lane & 1);
				CommitQ(id, d);
				break;
			}
			case Op::MdExtract:
			{
				auto a = UseQ(i.a, ASM::q14);
				auto d = DefR(id);
				uint8_t lane = i.imm & 3;
				m_asm.Vmov(d, (lane < 2) ? Lo(a) : Hi(a), lane & 1);
				CommitR(id, d);
				break;
			}
			case Op::MdInsert:
			{
				auto a = UseQ(i.a, ASM::q14);
				auto b = UseR(i.b, ASM::r0);
				auto d = DefQ(id);
				uint8_t lane = i.imm & 3;
				MoveQ(d, a);
				m_asm.Vmov((lane < 2) ? Lo(d) : Hi(d), b, lane & 1);
				CommitQ(id, d);
				break;
			}
			case Op::MdMovMasked:
			{
				auto a = UseQ(i.a, ASM::q14);
				auto b = UseQ(i.b, ASM::q15);
				auto d = DefQ(id);
				MoveQ(d, a);
				Blend(d, b, i.mask);
				CommitQ(id, d);
				break;
			}
			case Op::MdMakeSz:
			{
				auto a = UseQ(i.a, ASM::q14);
				m_asm.Vcltz_I32(ASM::q1, a);
				m_asm.Vceqz_F32(ASM::q2, a);
				auto d = DefR(id);
				PackSignZero(d);
				CommitR(id, d);
				break;
			}
			case Op::MdCmpEqZS: Md2<&ASM::Vceqz_F32>(id, i); break;
			case Op::MdMakeSzSplit:
			{
				auto s = UseQ(i.a, ASM::q14);
				auto z = UseQ(i.b, ASM::q15);
				m_asm.Vcltz_I32(ASM::q1, s);
				m_asm.Vcltz_I32(ASM::q2, z);
				auto d = DefR(id);
				PackSignZero(d);
				CommitR(id, d);
				break;
			}
			case Op::MdMakeSzAcc:
			{
				//Sign: bit 31 of the accumulator; zero: its bit 0 (what the JIT's rebuilt value
				//gives: +-0 when bit 0 is set, a NaN otherwise)
				auto a = UseQ(i.a, ASM::q14);
				m_asm.Vcltz_I32(ASM::q1, a);
				m_asm.Vshl_I32(ASM::q2, a, 31);
				m_asm.Vcltz_I32(ASM::q2, ASM::q2);
				auto d = DefR(id);
				PackSignZero(d);
				CommitR(id, d);
				break;
			}
			case Op::MdAccumSz:
			{
				auto value = UseQ(i.b, ASM::q15);
				m_asm.Vceqz_F32(ASM::q0, value);
				MoveQ(ASM::q1, value);
				m_asm.Vsri_32(ASM::q1, ASM::q0, 31);
				uint8_t dest = i.mask & 0xF;
				if(dest != 0xF)
				{
					uint8_t lo = ((dest & 8) ? 0x0F : 0) | ((dest & 4) ? 0xF0 : 0);
					uint8_t hi = ((dest & 2) ? 0x0F : 0) | ((dest & 1) ? 0xF0 : 0);
					m_asm.Vmov_I64(ASM::d4, lo);
					m_asm.Vmov_I64(ASM::d5, hi);
					m_asm.Vand(ASM::q1, ASM::q1, ASM::q2);
				}
				auto acc = UseQ(i.a, ASM::q14);
				auto d = DefQ(id);
				m_asm.Vorr(d, acc, ASM::q1);
				CommitQ(id, d);
				break;
			}
			case Op::MdMakeClip:
			{
				auto a = UseQ(i.a, ASM::q14);
				auto upper = UseQ(i.b, ASM::q15);
				auto lower = UseQ(i.c, ASM::q0);
				m_asm.Vcgt_F32(ASM::q1, a, upper); //a > upper
				m_asm.Vcgt_F32(ASM::q2, lower, a); //a < lower
				LoadLiteral(ASM::q0, 1, 4, 16, 0);
				m_asm.Vand(ASM::q1, ASM::q1, ASM::q0);
				LoadLiteral(ASM::q0, 2, 8, 32, 0);
				m_asm.Vand(ASM::q2, ASM::q2, ASM::q0);
				m_asm.Vorr(ASM::q0, ASM::q1, ASM::q2);
				auto d = DefR(id);
				SumLanes(d);
				CommitR(id, d);
				break;
			}
			case Op::FpAdd: Fp3<&ASM::Vadd_F32>(id, i); break;
			case Op::FpSub: Fp3<&ASM::Vsub_F32>(id, i); break;
			case Op::FpMul: Fp3<&ASM::Vmul_F32>(id, i); break;
			case Op::FpDiv: Fp3<&ASM::Vdiv_F32>(id, i); break;
			case Op::FpSqrt: Fp2<&ASM::Vsqrt_F32>(id, i); break;
			case Op::FpAbs: Fp2<&ASM::Vabs_F32>(id, i); break;
			case Op::FpNeg: Fp2<&ASM::Vneg_F32>(id, i); break;
			case Op::FpToInt32Trunc: Fp2<&ASM::Vcvt_S32_F32>(id, i); break;
			case Op::FpFromInt32: Fp2<&ASM::Vcvt_F32_S32>(id, i); break;
			case Op::FpMin: FpNeon<&ASM::Vmin_F32>(id, i); break;
			case Op::FpMax: FpNeon<&ASM::Vmax_F32>(id, i); break;
			case Op::FpRcp:
			case Op::FpRsqrt:
			{
				m_asm.Vmov(ASM::d0, UseR(i.a, ASM::r0), 0);
				LoadConst(ASM::r12, 0x3F800000);
				m_asm.Vmov(ASM::d1, ASM::r12, 0); //s2 = 1.0
				if(i.op == Op::FpRsqrt) m_asm.Vsqrt_F32(ASM::s0, ASM::s0);
				m_asm.Vdiv_F32(ASM::s4, ASM::s2, ASM::s0);
				auto d = DefR(id);
				m_asm.Vmov(d, ASM::d2, 0);
				CommitR(id, d);
				break;
			}
			case Op::FpCmp:
			{
				m_asm.Vmov(ASM::d0, UseR(i.a, ASM::r0), 0);
				m_asm.Vmov(ASM::d1, UseR(i.b, ASM::r1), 0);
				auto d = DefR(id);
				m_asm.Mov(d, ASM::MakeImmediateAluOperand(0, 0));
				m_asm.Vcmp_F32(ASM::s0, ASM::s2);
				m_asm.Vmrs(ASM::rPC);
				ASM::CONDITION cond = ASM::CONDITION_EQ;
				switch(i.cond)
				{
				case Cond::AB: cond = ASM::CONDITION_GT; break;
				case Cond::BE: cond = ASM::CONDITION_LS; break;
				case Cond::BL: cond = ASM::CONDITION_MI; break;
				default: cond = ASM::CONDITION_EQ; break;
				}
				m_asm.MovCc(cond, d, ASM::MakeImmediateAluOperand(1, 0));
				CommitR(id, d);
				break;
			}
			case Op::FpClampS:
			{
				//Signed min with 0x7F7FFFFF, then unsigned min with 0xFF7FFFFF
				auto d = DefR(id);
				m_asm.Mov(d, UseR(i.a, ASM::r0));
				LoadConst(ASM::r12, 0x7F7FFFFF);
				m_asm.Cmp(d, ASM::r12);
				m_asm.MovCc(ASM::CONDITION_GT, d, ASM::r12);
				LoadConst(ASM::r12, 0xFF7FFFFF);
				m_asm.Cmp(d, ASM::r12);
				m_asm.MovCc(ASM::CONDITION_HI, d, ASM::r12);
				CommitR(id, d);
				break;
			}
			case Op::Call:
			{
				for(size_t n = 0; n < i.args.size(); n++) UseRInto(i.args[n], static_cast<ASM::REGISTER>(n));
				if(m_quotaR9) m_asm.Str(ASM::r9, ASM::r11, ASM::MakeImmediateLdrAddress(offsetof(CMIPS, m_State.cycleQuota))); //a call may read or write it
				LoadPointer(ASM::r12, static_cast<uintptr_t>(i.cst[0]));
				m_asm.Blx(ASM::r12);
				if(m_quotaR9) m_asm.Ldr(ASM::r9, ASM::r11, ASM::MakeImmediateLdrAddress(offsetof(CMIPS, m_State.cycleQuota)));
				if(m_clamp) LoadClampMasks();
				if(Defines(i))
				{
					auto d = DefR(id);
					m_asm.Mov(d, ASM::r0);
					CommitR(id, d);
				}
				break;
			}
			case Op::Mul:
			case Op::Muls:
			{
				auto a = UseR(i.a, ASM::r0);
				auto b = UseR(i.b, ASM::r1);
				auto d = DefR(id);
				m_asm.Umull(d, ASM::r12, a, b); //the low half is the same signed or not
				CommitR(id, d);
				break;
			}
			case Op::MulHi:
			case Op::MulsHi:
			{
				auto a = UseR(i.a, ASM::r0);
				auto b = UseR(i.b, ASM::r1);
				auto d = DefR(id);
				if(i.op == Op::MulHi) m_asm.Umull(ASM::r12, d, a, b);
				else m_asm.Smull(ASM::r12, d, a, b);
				CommitR(id, d);
				break;
			}
			case Op::Lzc:
			{
				auto d = DefR(id);
				m_asm.Clz(d, UseR(i.a, ASM::r0));
				CommitR(id, d);
				break;
			}
			case Op::MdUnpackLoWD:
			case Op::MdUnpackHiWD:
			{
				//{b.x, a.x, b.y, a.y}: VZIP.32 of (b, a) leaves it in the first register
				auto a = UseQ(i.a, ASM::q14);
				auto b = UseQ(i.b, ASM::q15);
				bool hi = (i.op == Op::MdUnpackHiWD);
				m_asm.Vorr(Lo(ASM::q0), hi ? Hi(b) : Lo(b), hi ? Hi(b) : Lo(b));
				m_asm.Vorr(Lo(ASM::q1), hi ? Hi(a) : Lo(a), hi ? Hi(a) : Lo(a));
				m_asm.Vzip_I32(ASM::q0, ASM::q1);
				auto d = DefQ(id);
				MoveQ(d, ASM::q0);
				CommitQ(id, d);
				break;
			}
			case Op::GuestLoad:
			case Op::GuestStore:
				EmitGuestAccess(id, i);
				break;
			case Op::Phi:
				break; //its value is moved in by the jumps into the block
			case Op::Jmp:
				EmitPhiMoves(m_currentBlock, i.target);
				if(static_cast<int32_t>(i.target) != m_nextBlock) m_asm.BCc(ASM::CONDITION_AL, m_labels[i.target]);
				break;
			case Op::CondJmp:
				if(HasPhis(i.target) || HasPhis(i.next))
				{
					error = "conditional jump into a phi block";
					return false;
				}
				Compare(i);
				m_asm.BCc(ArmCondition(i.cond), m_labels[i.target]);
				if(static_cast<int32_t>(i.next) != m_nextBlock) m_asm.BCc(ASM::CONDITION_AL, m_labels[i.next]);
				break;
			case Op::ExitDyn:
				if(m_jitChain)
				{
					LeaveJitFrame();
					//The constant nPC this exit leaves to, if any
					uint32_t exitPc = 0;
					bool exitPcKnown = false;
					for(ValueId other : m_f.blocks[m_currentBlock].insts)
					{
						const auto& o = m_f.insts[other];
						if((o.op == Op::StoreField) && (o.offset == offsetof(CMIPS, m_State.nPC)) && (o.type == Type::I32))
						{
							const auto& v = m_f.insts[o.a];
							exitPcKnown = (v.op == Op::Const);
							exitPc = v.cst[0];
						}
					}
					int slot = -1;
					for(int s = 0; s < 2; s++)
					{
						if(!m_options.linkTargets[s] || (m_options.linkTargets[s] != static_cast<uintptr_t>(i.cst[0])) || (m_linkSlots[s] >= 0)) continue;
						if(m_options.linkPcs[s] && (!exitPcKnown || (exitPc != m_options.linkPcs[s]))) continue;
						slot = s;
					}
					uintptr_t target = static_cast<uintptr_t>(i.cst[0]);
					if((slot < 0) && m_options.dispatch) target = m_options.dispatch;
					if((slot < 0) && m_options.dispatch && m_options.inlineDispatch) InlineDispatch(exitPc, exitPcKnown);
					//A link slot (the executor patches its word to the next block), or the next block through the
					//JIT's chained thunk of the exit's target (the indirect dispatch)
					uint32_t word = JumpThunk(target);
					if(slot >= 0)
					{
						m_linkSlots[slot] = static_cast<int32_t>(word);
						m_linkSlotDefaults[slot] = static_cast<uint32_t>(Jitter::CCodeGen_AArch32::GetChainedThunk(target));
					}
					break;
				}
				if(m_chainTable)
				{
					ChainExit();
					break;
				}
				[[fallthrough]];
			case Op::Return:
				m_asm.Mov(ASM::r0, ASM::MakeImmediateAluOperand(1, 0)); //ran
				Epilogue();
				break;
			case Op::Bail:
				//Not run: nothing was written (0; in a chain the blocks before ran: 1, nPC is this block)
				if(m_chainTable)
					m_asm.Ldr(ASM::r0, ASM::rSP, ASM::MakeImmediateLdrAddress(CHAIN_FLAG));
				else
					m_asm.Mov(ASM::r0, ASM::MakeImmediateAluOperand(0, 0));
				Epilogue();
				break;
			default:
				error = std::string("op ") + OpName(i.op);
				return false;
			}
			return true;
		}

		const CFunction& m_f;
		const uint32_t* m_chainTable = nullptr;
		bool m_jitChain = false;
		bool m_quotaR9 = false;
		ARM_OPTIONS m_options;
		int32_t m_linkSlots[2] = {-1, -1};
		uint32_t m_linkSlotDefaults[2] = {};
		std::vector<ARM_RELOC> m_relocs;
		uint32_t m_chainEntry = 0;
		std::vector<VALUE> m_values;
		std::vector<uint16_t> m_valueInstructions;
		std::vector<uint32_t> m_order;
		std::vector<int32_t> m_calls;
		std::map<uint32_t, ASM::LABEL> m_labels;
		int32_t m_nextBlock = -1;
		uint32_t m_currentBlock = 0;
		std::string m_emitError;
		struct
		{
			bool valid = false;
			ValueId index = 0;
			uint8_t shift = 0;
		} m_r12;
		bool m_clamp = false;
		uint32_t m_qSlots = 0, m_gSlots = 0, m_frameBytes = 0;
		uint32_t m_gprSpilled = 0, m_qSpilled = 0, m_rematerialized = 0;
		std::vector<std::pair<uint32_t, uint32_t>> m_written;
		bool m_anyContextWrite = false;
		bool m_pointerFieldWritten = false; //a store through an unknown pointer (calls do not count: they never change pointer fields)
		bool m_pinned = false; //the VU memory pointer in r10 (PinPointer)
		uint32_t m_pinnedOffset = 0;
		bool m_guestMemory = false; //guest memory accesses: their handlers may write system fields
		std::vector<std::function<void()>> m_cold;
		ASM m_asm;
		Framework::CMemStream m_stream;
	};
}

bool VuRec::CompileArm(const CFunction& f, std::vector<uint8_t>& code, std::string& error, ARM_INFO* info, const uint32_t* chainTable,
                       const ARM_OPTIONS* options)
{
	CArmCompiler compiler(f, chainTable, options && options->jitChain);
	if(options) compiler.SetOptions(*options);
	return compiler.Compile(code, error, info);
}
