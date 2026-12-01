// VuRec: a VU block's Jitter IR (Play's VU front end, the reference semantics) captured and converted
// into VuRec IR (docs/VU_RECOMPILER.md).
#include "VuRecCapture.h"
#include <map>
#include <memory>
#include "MipsJitter.h"
#include "Jitter_CodeGen_AArch32.h"
#include "Jitter_Statement.h"
#include "ee/VuBasicBlock.h"

using namespace VuRec;

namespace
{
	struct CONVERTER
	{
		CFunction& f;
		std::string& error;
		std::map<uint32_t, ValueId> temporaries; //Jitter temporary id -> value
		std::map<uint32_t, std::pair<ValueId, ValueId>> temporaries64; //64-bit temporaries: (low, high) halves
		std::map<uint32_t, uint32_t> blockIndex;  //Jitter block id -> block index
		ValueId ctxRef = 0;

		bool Fail(const std::string& why)
		{
			if(error.empty()) error = why;
			return false;
		}

		ValueId Emit(CBlock& block, const CInst& inst)
		{
			ValueId id = f.Add(inst);
			block.insts.push_back(id);
			return id;
		}

		static Type TypeOf(Jitter::SYM_TYPE type)
		{
			switch(type)
			{
			case Jitter::SYM_RELATIVE128:
			case Jitter::SYM_TEMPORARY128:
				return Type::V128;
			case Jitter::SYM_REL_REFERENCE:
			case Jitter::SYM_TMP_REFERENCE:
			case Jitter::SYM_CONTEXT:
			case Jitter::SYM_CONSTANTPTR:
				return Type::Ref;
			default:
				return Type::I32;
			}
		}

		//The value of a source operand (context fields are loaded where they are read)
		bool Use(CBlock& block, const Jitter::SymbolRefPtr& ref, ValueId& value)
		{
			auto symbol = ref->GetSymbol();
			CInst inst;
			switch(symbol->m_type)
			{
			case Jitter::SYM_CONSTANT:
				inst.op = Op::Const;
				inst.type = Type::I32;
				inst.cst[0] = symbol->m_valueLow;
				value = Emit(block, inst);
				return true;
			case Jitter::SYM_CONSTANTPTR:
				inst.op = Op::Const;
				inst.type = Type::Ref;
				inst.cst[0] = symbol->m_valueLow;
				inst.cst[1] = symbol->m_valueHigh;
				value = Emit(block, inst);
				return true;
			case Jitter::SYM_CONTEXT:
				inst.op = Op::CtxRef;
				inst.type = Type::Ref;
				value = Emit(block, inst);
				return true;
			case Jitter::SYM_RELATIVE:
			case Jitter::SYM_FP_RELATIVE32:
				inst.op = Op::LoadField;
				inst.type = Type::I32;
				inst.offset = symbol->m_valueLow;
				value = Emit(block, inst);
				return true;
			case Jitter::SYM_RELATIVE128:
				inst.op = Op::LoadField;
				inst.type = Type::V128;
				inst.offset = symbol->m_valueLow;
				value = Emit(block, inst);
				return true;
			case Jitter::SYM_REL_REFERENCE:
				inst.op = Op::LoadPtrField;
				inst.type = Type::Ref;
				inst.offset = symbol->m_valueLow;
				value = Emit(block, inst);
				return true;
			case Jitter::SYM_TEMPORARY:
			case Jitter::SYM_TEMPORARY128:
			case Jitter::SYM_TMP_REFERENCE:
			case Jitter::SYM_FP_TEMPORARY32:
			{
				auto found = temporaries.find(symbol->m_valueLow);
				if(found == temporaries.end()) return Fail("temporary used before its definition: " + symbol->ToString());
				value = found->second;
				return true;
			}
			default:
				return Fail("source symbol type " + std::to_string(static_cast<int>(symbol->m_type)));
			}
		}

		static bool Is64(const Jitter::SymbolRefPtr& ref)
		{
			if(!ref) return false;
			auto type = ref->GetSymbol()->m_type;
			return (type == Jitter::SYM_RELATIVE64) || (type == Jitter::SYM_TEMPORARY64) || (type == Jitter::SYM_CONSTANT64);
		}

		ValueId Const32(CBlock& block, uint32_t value)
		{
			CInst inst;
			inst.op = Op::Const;
			inst.type = Type::I32;
			inst.cst[0] = value;
			return Emit(block, inst);
		}

		ValueId Bin(CBlock& block, Op op, ValueId a, ValueId b, Cond cond = Cond::Never)
		{
			CInst inst;
			inst.op = op;
			inst.type = Type::I32;
			inst.a = a;
			inst.b = b;
			inst.cond = cond;
			return Emit(block, inst);
		}

		ValueId Sel(CBlock& block, ValueId c, ValueId a, ValueId b)
		{
			CInst inst;
			inst.op = Op::Select;
			inst.type = Type::I32;
			inst.a = c;
			inst.b = a;
			inst.c = b;
			return Emit(block, inst);
		}

		//EeRec: the fast RAM base of a guest access (the pointer field after the page table pointer), 0 without
		ValueId FastRamBase(CBlock& block, uint32_t memInfo)
		{
			if(Jitter::GUEST_MEMOP_INFO::GetFastRam(memInfo) == Jitter::GUEST_MEMOP_INFO::FAST_RAM_NONE) return 0;
			CInst inst;
			inst.op = Op::LoadPtrField;
			inst.type = Type::Ref;
			inst.offset = Jitter::GUEST_MEMOP_INFO::GetPageTableOffset(memInfo) + sizeof(void*);
			return Emit(block, inst);
		}

		//EeRec: a 64-bit operand as its two 32-bit halves (context fields loaded where read)
		bool Use64(CBlock& block, const Jitter::SymbolRefPtr& ref, ValueId& lo, ValueId& hi)
		{
			auto symbol = ref->GetSymbol();
			switch(symbol->m_type)
			{
			case Jitter::SYM_CONSTANT64:
				lo = Const32(block, symbol->m_valueLow);
				hi = Const32(block, symbol->m_valueHigh);
				return true;
			case Jitter::SYM_RELATIVE64:
			{
				CInst inst;
				inst.op = Op::LoadField;
				inst.type = Type::I32;
				inst.offset = symbol->m_valueLow;
				lo = Emit(block, inst);
				inst.offset = symbol->m_valueLow + 4;
				hi = Emit(block, inst);
				return true;
			}
			case Jitter::SYM_TEMPORARY64:
			{
				auto found = temporaries64.find(symbol->m_valueLow);
				if(found == temporaries64.end()) return Fail("64-bit temporary used before its definition: " + symbol->ToString());
				lo = found->second.first;
				hi = found->second.second;
				return true;
			}
			default:
				return Fail("64-bit source symbol type " + std::to_string(static_cast<int>(symbol->m_type)));
			}
		}

		bool Define64(CBlock& block, const Jitter::SymbolRefPtr& ref, ValueId lo, ValueId hi)
		{
			auto symbol = ref->GetSymbol();
			switch(symbol->m_type)
			{
			case Jitter::SYM_TEMPORARY64:
				temporaries64[symbol->m_valueLow] = {lo, hi};
				return true;
			case Jitter::SYM_RELATIVE64:
			{
				CInst inst;
				inst.op = Op::StoreField;
				inst.type = Type::I32;
				inst.offset = symbol->m_valueLow;
				inst.a = lo;
				Emit(block, inst);
				inst.offset = symbol->m_valueLow + 4;
				inst.a = hi;
				Emit(block, inst);
				return true;
			}
			default:
				return Fail("64-bit destination symbol type " + std::to_string(static_cast<int>(symbol->m_type)));
			}
		}

		//64-bit shift by a constant amount (0-63), on halves
		void Shift64(CBlock& block, Jitter::OPERATION op, ValueId lo, ValueId hi, uint32_t n, ValueId& rlo, ValueId& rhi)
		{
			n &= 63;
			if(n == 0)
			{
				rlo = lo;
				rhi = hi;
				return;
			}
			switch(op)
			{
			case Jitter::OP_SLL64:
				if(n >= 32)
				{
					rhi = (n == 32) ? lo : Bin(block, Op::Shl, lo, Const32(block, n - 32));
					rlo = Const32(block, 0);
				}
				else
				{
					rhi = Bin(block, Op::Or, Bin(block, Op::Shl, hi, Const32(block, n)), Bin(block, Op::Srl, lo, Const32(block, 32 - n)));
					rlo = Bin(block, Op::Shl, lo, Const32(block, n));
				}
				break;
			case Jitter::OP_SRL64:
				if(n >= 32)
				{
					rlo = (n == 32) ? hi : Bin(block, Op::Srl, hi, Const32(block, n - 32));
					rhi = Const32(block, 0);
				}
				else
				{
					rlo = Bin(block, Op::Or, Bin(block, Op::Srl, lo, Const32(block, n)), Bin(block, Op::Shl, hi, Const32(block, 32 - n)));
					rhi = Bin(block, Op::Srl, hi, Const32(block, n));
				}
				break;
			default: //OP_SRA64
				if(n >= 32)
				{
					rlo = (n == 32) ? hi : Bin(block, Op::Sra, hi, Const32(block, n - 32));
					rhi = Bin(block, Op::Sra, hi, Const32(block, 31));
				}
				else
				{
					rlo = Bin(block, Op::Or, Bin(block, Op::Srl, lo, Const32(block, n)), Bin(block, Op::Shl, hi, Const32(block, 32 - n)));
					rhi = Bin(block, Op::Sra, hi, Const32(block, n));
				}
				break;
			}
		}

		//A statement's result: a temporary names the value; a context field gets a store
		bool Define(CBlock& block, const Jitter::SymbolRefPtr& ref, ValueId value)
		{
			auto symbol = ref->GetSymbol();
			switch(symbol->m_type)
			{
			case Jitter::SYM_TEMPORARY:
			case Jitter::SYM_TEMPORARY128:
			case Jitter::SYM_TMP_REFERENCE:
			case Jitter::SYM_FP_TEMPORARY32:
				temporaries[symbol->m_valueLow] = value;
				return true;
			case Jitter::SYM_RELATIVE:
			case Jitter::SYM_FP_RELATIVE32:
			case Jitter::SYM_RELATIVE128:
			{
				CInst inst;
				inst.op = Op::StoreField;
				inst.type = (symbol->m_type == Jitter::SYM_RELATIVE128) ? Type::V128 : Type::I32;
				inst.offset = symbol->m_valueLow;
				inst.a = value;
				Emit(block, inst);
				return true;
			}
			default:
				return Fail("destination symbol type " + std::to_string(static_cast<int>(symbol->m_type)));
			}
		}

		bool Convert(CBlock& block, const Jitter::STATEMENT& s, size_t blockPosition, const Jitter::CJitter& jitter,
		             const std::vector<Jitter::CJitter::CAPTURED_BLOCK>& captured, std::vector<ValueId>& params)
		{
			auto dstType = s.dst ? TypeOf(s.dst->GetSymbol()->m_type) : Type::None;
			auto unary = [&](Op op, Type type) {
				ValueId a = 0;
				if(!Use(block, s.src1, a)) return false;
				CInst inst;
				inst.op = op;
				inst.type = type;
				inst.a = a;
				return Define(block, s.dst, Emit(block, inst));
			};
			auto binary = [&](Op op, Type type) {
				ValueId a = 0, b = 0;
				if(!Use(block, s.src1, a) || !Use(block, s.src2, b)) return false;
				CInst inst;
				inst.op = op;
				inst.type = type;
				inst.a = a;
				inst.b = b;
				inst.cond = static_cast<Cond>(s.jmpCondition);
				return Define(block, s.dst, Emit(block, inst));
			};
			auto ternary = [&](Op op, Type type) {
				ValueId a = 0, b = 0, c = 0;
				if(!Use(block, s.src1, a) || !Use(block, s.src2, b) || !Use(block, s.src3, c)) return false;
				CInst inst;
				inst.op = op;
				inst.type = type;
				inst.a = a;
				inst.b = b;
				inst.c = c;
				inst.mask = static_cast<uint8_t>(s.jmpCondition) & 0xF;
				return Define(block, s.dst, Emit(block, inst));
			};
			//A vector shift by a constant amount
			auto shift = [&](Op op) {
				ValueId a = 0;
				if(!Use(block, s.src1, a)) return false;
				auto amount = s.src2->GetSymbol();
				if(amount->m_type != Jitter::SYM_CONSTANT) return Fail("vector shift by a variable");
				CInst inst;
				inst.op = op;
				inst.type = Type::V128;
				inst.a = a;
				inst.imm = static_cast<uint8_t>(amount->m_valueLow & 31);
				return Define(block, s.dst, Emit(block, inst));
			};
			auto jumpTarget = [&](uint32_t jitterBlockId, uint32_t& index) {
				auto found = blockIndex.find(jitterBlockId);
				if(found == blockIndex.end()) return Fail("jump to an unknown block");
				index = found->second;
				return true;
			};
			uint32_t nextIndex = static_cast<uint32_t>(blockPosition + 1);

			switch(s.op)
			{
			case Jitter::OP_NOP:
				return true;
			case Jitter::OP_MOV:
			{
				if(Is64(s.dst))
				{
					ValueId lo = 0, hi = 0;
					if(!Use64(block, s.src1, lo, hi)) return false;
					return Define64(block, s.dst, lo, hi);
				}
				ValueId a = 0;
				if(!Use(block, s.src1, a)) return false;
				return Define(block, s.dst, a);
			}
			case Jitter::OP_ADD: return binary(Op::Add, Type::I32);
			case Jitter::OP_SUB: return binary(Op::Sub, Type::I32);
			case Jitter::OP_AND: return binary(Op::And, Type::I32);
			case Jitter::OP_OR: return binary(Op::Or, Type::I32);
			case Jitter::OP_XOR: return binary(Op::Xor, Type::I32);
			case Jitter::OP_NOT: return unary(Op::Not, Type::I32);
			case Jitter::OP_SLL: return binary(Op::Shl, Type::I32);
			case Jitter::OP_SRL: return binary(Op::Srl, Type::I32);
			case Jitter::OP_SRA: return binary(Op::Sra, Type::I32);
			case Jitter::OP_LZC: return unary(Op::Lzc, Type::I32);
			case Jitter::OP_CMP: return binary(Op::Cmp, Type::I32);
			case Jitter::OP_SELECT: return ternary(Op::Select, Type::I32);
			case Jitter::OP_RELTOREF:
			{
				auto offset = s.src1->GetSymbol();
				if(offset->m_type != Jitter::SYM_CONSTANT) return Fail("RELTOREF of a variable");
				CInst inst;
				inst.op = Op::FieldRef;
				inst.type = Type::Ref;
				inst.offset = offset->m_valueLow;
				return Define(block, s.dst, Emit(block, inst));
			}
			case Jitter::OP_ADDREF: return binary(Op::AddRef, Type::Ref);
			case Jitter::OP_LOADFROMREF:
			{
				ValueId a = 0, b = 0;
				if(!Use(block, s.src1, a)) return false;
				if(s.src2 && !Use(block, s.src2, b)) return false;
				CInst inst;
				inst.op = Op::LoadRef;
				inst.type = (dstType == Type::V128) ? Type::V128 : Type::I32;
				inst.a = a;
				inst.b = b;
				inst.scale = s.src2 ? static_cast<uint8_t>(s.jmpCondition) : 1;
				return Define(block, s.dst, Emit(block, inst));
			}
			case Jitter::OP_STOREATREF:
			{
				ValueId a = 0, b = 0, c = 0;
				if(!Use(block, s.src1, a)) return false;
				CInst inst;
				inst.op = Op::StoreRef;
				if(s.src3)
				{
					if(!Use(block, s.src2, b) || !Use(block, s.src3, c)) return false;
					inst.scale = static_cast<uint8_t>(s.jmpCondition);
					inst.type = TypeOf(s.src3->GetSymbol()->m_type);
				}
				else
				{
					if(!Use(block, s.src2, c)) return false;
					inst.type = TypeOf(s.src2->GetSymbol()->m_type);
				}
				if(inst.type != Type::V128) inst.type = Type::I32;
				inst.a = a;
				inst.b = b;
				inst.c = c;
				Emit(block, inst);
				return true;
			}
			case Jitter::OP_MD_LOADFROMREF_MASKED: return ternary(Op::LoadRefMasked, Type::V128);
			case Jitter::OP_MD_STOREATREF_MASKED:
			{
				ValueId a = 0, b = 0, c = 0;
				if(!Use(block, s.src1, a) || !Use(block, s.src2, b) || !Use(block, s.src3, c)) return false;
				CInst inst;
				inst.op = Op::StoreRefMasked;
				inst.type = Type::V128;
				inst.a = a;
				inst.b = b;
				inst.c = c;
				inst.mask = static_cast<uint8_t>(s.jmpCondition) & 0xF;
				Emit(block, inst);
				return true;
			}
			case Jitter::OP_MD_ADD_W: return binary(Op::MdAddW, Type::V128);
			case Jitter::OP_MD_SUB_W: return binary(Op::MdSubW, Type::V128);
			case Jitter::OP_MD_ADD_S: return binary(Op::MdAddS, Type::V128);
			case Jitter::OP_MD_SUB_S: return binary(Op::MdSubS, Type::V128);
			case Jitter::OP_MD_MUL_S: return binary(Op::MdMulS, Type::V128);
			case Jitter::OP_MD_DIV_S: return binary(Op::MdDivS, Type::V128);
			case Jitter::OP_MD_ABS_S: return unary(Op::MdAbsS, Type::V128);
			case Jitter::OP_MD_NEG_S: return unary(Op::MdNegS, Type::V128);
			case Jitter::OP_MD_MIN_S: return binary(Op::MdMinS, Type::V128);
			case Jitter::OP_MD_MAX_S: return binary(Op::MdMaxS, Type::V128);
			case Jitter::OP_MD_CLAMP_S: return unary(Op::MdClampS, Type::V128);
			case Jitter::OP_MD_CMPEQ_W: return binary(Op::MdCmpEqW, Type::V128);
			case Jitter::OP_MD_CMPGT_W: return binary(Op::MdCmpGtW, Type::V128);
			case Jitter::OP_MD_MIN_W: return binary(Op::MdMinW, Type::V128);
			case Jitter::OP_MD_MAX_W: return binary(Op::MdMaxW, Type::V128);
			case Jitter::OP_MD_AND: return binary(Op::MdAnd, Type::V128);
			case Jitter::OP_MD_OR: return binary(Op::MdOr, Type::V128);
			case Jitter::OP_MD_XOR: return binary(Op::MdXor, Type::V128);
			case Jitter::OP_MD_NOT: return unary(Op::MdNot, Type::V128);
			case Jitter::OP_MD_BITSELECT: return ternary(Op::MdBitSelect, Type::V128);
			case Jitter::OP_MD_SLLW: return shift(Op::MdSllW);
			case Jitter::OP_MD_UNPACK_LOWER_WD: return binary(Op::MdUnpackLoWD, Type::V128);
			case Jitter::OP_MD_UNPACK_UPPER_WD: return binary(Op::MdUnpackHiWD, Type::V128);
			case Jitter::OP_MD_SRLW: return shift(Op::MdSrlW);
			case Jitter::OP_MD_SRAW: return shift(Op::MdSraW);
			case Jitter::OP_MD_EXPAND_W:
			{
				if(s.src2)
				{
					//A lane of a vector
					ValueId a = 0;
					if(!Use(block, s.src1, a)) return false;
					auto lane = s.src2->GetSymbol();
					if(lane->m_type != Jitter::SYM_CONSTANT) return Fail("EXPAND_W of a variable lane");
					CInst inst;
					inst.op = Op::MdExpandLane;
					inst.type = Type::V128;
					inst.a = a;
					inst.imm = static_cast<uint8_t>(lane->m_valueLow & 3);
					return Define(block, s.dst, Emit(block, inst));
				}
				return unary(Op::MdExpandW, Type::V128);
			}
			case Jitter::OP_MD_MOV_MASKED:
			{
				ValueId a = 0, b = 0;
				if(!Use(block, s.src1, a) || !Use(block, s.src2, b)) return false;
				CInst inst;
				inst.op = Op::MdMovMasked;
				inst.type = Type::V128;
				inst.a = a;
				inst.b = b;
				inst.mask = static_cast<uint8_t>(s.jmpCondition) & 0xF;
				return Define(block, s.dst, Emit(block, inst));
			}
			case Jitter::OP_MD_MAKESZ: return unary(Op::MdMakeSz, Type::I32);
			case Jitter::OP_MD_ACCUMSZ:
			{
				ValueId a = 0, b = 0;
				if(!Use(block, s.src1, a) || !Use(block, s.src2, b)) return false;
				CInst inst;
				inst.op = Op::MdAccumSz;
				inst.type = Type::V128;
				inst.a = a;
				inst.b = b;
				inst.mask = static_cast<uint8_t>(s.jmpCondition) & 0xF;
				return Define(block, s.dst, Emit(block, inst));
			}
			case Jitter::OP_MD_MAKESZ_ACC: return unary(Op::MdMakeSzAcc, Type::I32);
			case Jitter::OP_MD_MAKECLIP: return ternary(Op::MdMakeClip, Type::I32);
			case Jitter::OP_MD_TOINT32_TRUNC_S: return unary(Op::MdToInt32TruncS, Type::V128);
			case Jitter::OP_MD_TOSINGLE_I32: return unary(Op::MdToSingleI32, Type::V128);
			case Jitter::OP_FP_ADD_S: return binary(Op::FpAdd, Type::I32);
			case Jitter::OP_FP_SUB_S: return binary(Op::FpSub, Type::I32);
			case Jitter::OP_FP_MUL_S: return binary(Op::FpMul, Type::I32);
			case Jitter::OP_FP_DIV_S: return binary(Op::FpDiv, Type::I32);
			case Jitter::OP_FP_SQRT_S: return unary(Op::FpSqrt, Type::I32);
			case Jitter::OP_FP_RSQRT_S: return unary(Op::FpRsqrt, Type::I32);
			case Jitter::OP_FP_RCPL_S: return unary(Op::FpRcp, Type::I32);
			case Jitter::OP_FP_ABS_S: return unary(Op::FpAbs, Type::I32);
			case Jitter::OP_FP_NEG_S: return unary(Op::FpNeg, Type::I32);
			case Jitter::OP_FP_MAX_S: return binary(Op::FpMax, Type::I32);
			case Jitter::OP_FP_MIN_S: return binary(Op::FpMin, Type::I32);
			case Jitter::OP_FP_CMP_S: return binary(Op::FpCmp, Type::I32);
			case Jitter::OP_FP_CLAMP_S: return unary(Op::FpClampS, Type::I32);
			case Jitter::OP_FP_TOINT32_TRUNC_S: return unary(Op::FpToInt32Trunc, Type::I32);
			case Jitter::OP_FP_TOSINGLE_I32: return unary(Op::FpFromInt32, Type::I32);
			case Jitter::OP_PARAM:
			{
				ValueId a = 0;
				if(!Use(block, s.src1, a)) return false;
				params.push_back(a);
				return true;
			}
			case Jitter::OP_CALL:
			{
				CInst inst;
				inst.op = Op::Call;
				auto fn = s.src1->GetSymbol();
				inst.cst[0] = fn->m_valueLow;
				inst.cst[1] = fn->m_valueHigh;
				//OP_PARAM statements come last argument first (popped off the stack)
				inst.args.assign(params.rbegin(), params.rend());
				params.clear();
				//The return value, if any, is named by the OP_RETVAL that follows
				inst.retType = Type::None;
				Emit(block, inst);
				return true;
			}
			case Jitter::OP_RETVAL:
			{
				//The call just emitted returns this value
				if(block.insts.empty() || (f.insts[block.insts.back()].op != Op::Call)) return Fail("RETVAL without a call");
				auto& call = f.insts[block.insts.back()];
				call.retType = (dstType == Type::V128) ? Type::V128 : Type::I32;
				call.type = call.retType;
				return Define(block, s.dst, block.insts.back());
			}
			case Jitter::OP_JMP:
			{
				CInst inst;
				inst.op = Op::Jmp;
				if(!jumpTarget(s.jmpBlock, inst.target)) return false;
				Emit(block, inst);
				return true;
			}
			case Jitter::OP_GOTO:
			{
				uint32_t blockId = 0;
				if(!jitter.GetCapturedLabel(s.jmpBlock, blockId)) return Fail("goto an unknown label");
				CInst inst;
				inst.op = Op::Jmp;
				if(!jumpTarget(blockId, inst.target)) return false;
				Emit(block, inst);
				return true;
			}
			case Jitter::OP_CONDJMP:
			{
				ValueId a = 0, b = 0;
				if(!Use(block, s.src1, a) || !Use(block, s.src2, b)) return false;
				CInst inst;
				inst.op = Op::CondJmp;
				inst.a = a;
				inst.b = b;
				inst.cond = static_cast<Cond>(s.jmpCondition);
				if(!jumpTarget(s.jmpBlock, inst.target)) return false;
				inst.next = nextIndex;
				Emit(block, inst);
				return true;
			}
			case Jitter::OP_ADD64:
			case Jitter::OP_SUB64:
			case Jitter::OP_AND64:
			{
				ValueId alo = 0, ahi = 0, blo = 0, bhi = 0;
				if(!Use64(block, s.src1, alo, ahi) || !Use64(block, s.src2, blo, bhi)) return false;
				ValueId lo = 0, hi = 0;
				if(s.op == Jitter::OP_AND64)
				{
					lo = Bin(block, Op::And, alo, blo);
					hi = Bin(block, Op::And, ahi, bhi);
				}
				else if(s.op == Jitter::OP_ADD64)
				{
					lo = Bin(block, Op::Add, alo, blo);
					ValueId carry = Bin(block, Op::Cmp, lo, alo, Cond::BL);
					hi = Bin(block, Op::Add, Bin(block, Op::Add, ahi, bhi), carry);
				}
				else
				{
					lo = Bin(block, Op::Sub, alo, blo);
					ValueId borrow = Bin(block, Op::Cmp, alo, blo, Cond::BL);
					hi = Bin(block, Op::Sub, Bin(block, Op::Sub, ahi, bhi), borrow);
				}
				return Define64(block, s.dst, lo, hi);
			}
			case Jitter::OP_CMP64:
			{
				ValueId alo = 0, ahi = 0, blo = 0, bhi = 0;
				if(!Use64(block, s.src1, alo, ahi) || !Use64(block, s.src2, blo, bhi)) return false;
				auto cond = static_cast<Cond>(s.jmpCondition);
				ValueId result = 0;
				if((cond == Cond::EQ) || (cond == Cond::NE))
				{
					ValueId diff = Bin(block, Op::Or, Bin(block, Op::Xor, alo, blo), Bin(block, Op::Xor, ahi, bhi));
					result = Bin(block, Op::Cmp, diff, Const32(block, 0), cond);
				}
				else
				{
					//The high halves decide (strictly, signed or not as the condition), the low halves
					//(unsigned) when they are equal
					Cond strict = cond, low = cond;
					switch(cond)
					{
					case Cond::LT: low = Cond::BL; break;
					case Cond::LE: strict = Cond::LT; low = Cond::BE; break;
					case Cond::GT: low = Cond::AB; break;
					case Cond::GE: strict = Cond::GT; low = Cond::AE; break;
					case Cond::BE: strict = Cond::BL; break;
					case Cond::AE: strict = Cond::AB; break;
					case Cond::BL:
					case Cond::AB: break;
					default: return Fail("CMP64 condition " + std::to_string(static_cast<int>(cond)));
					}
					ValueId hiEqual = Bin(block, Op::Cmp, ahi, bhi, Cond::EQ);
					result = Sel(block, hiEqual, Bin(block, Op::Cmp, alo, blo, low), Bin(block, Op::Cmp, ahi, bhi, strict));
				}
				return Define(block, s.dst, result);
			}
			case Jitter::OP_MERGETO64:
			{
				ValueId lo = 0, hi = 0;
				if(!Use(block, s.src1, lo) || !Use(block, s.src2, hi)) return false;
				return Define64(block, s.dst, lo, hi);
			}
			case Jitter::OP_EXTLOW64:
			case Jitter::OP_EXTHIGH64:
			{
				ValueId lo = 0, hi = 0;
				if(!Use64(block, s.src1, lo, hi)) return false;
				return Define(block, s.dst, (s.op == Jitter::OP_EXTLOW64) ? lo : hi);
			}
			case Jitter::OP_SLL64:
			case Jitter::OP_SRL64:
			case Jitter::OP_SRA64:
			{
				auto amount = s.src2->GetSymbol();
				ValueId lo = 0, hi = 0, rlo = 0, rhi = 0;
				if(!Use64(block, s.src1, lo, hi)) return false;
				if(amount->m_type == Jitter::SYM_CONSTANT)
				{
					Shift64(block, s.op, lo, hi, amount->m_valueLow, rlo, rhi);
					return Define64(block, s.dst, rlo, rhi);
				}
				//By a variable (amount & 63): every shift by 0-31, no shift by 32 or more anywhere
				ValueId n = 0;
				if(!Use(block, s.src2, n)) return false;
				ValueId sh = Bin(block, Op::And, n, Const32(block, 31));
				ValueId big = Bin(block, Op::And, n, Const32(block, 32));
				ValueId back = Bin(block, Op::Sub, Const32(block, 31), sh); //31 - s
				ValueId smallLo = 0, smallHi = 0, bigLo = 0, bigHi = 0;
				switch(s.op)
				{
				case Jitter::OP_SLL64:
					smallHi = Bin(block, Op::Or, Bin(block, Op::Shl, hi, sh), Bin(block, Op::Srl, Bin(block, Op::Srl, lo, Const32(block, 1)), back));
					smallLo = Bin(block, Op::Shl, lo, sh);
					bigHi = smallLo;
					bigLo = Const32(block, 0);
					break;
				case Jitter::OP_SRL64:
					smallLo = Bin(block, Op::Or, Bin(block, Op::Srl, lo, sh), Bin(block, Op::Shl, Bin(block, Op::Shl, hi, Const32(block, 1)), back));
					smallHi = Bin(block, Op::Srl, hi, sh);
					bigLo = smallHi;
					bigHi = Const32(block, 0);
					break;
				default: //OP_SRA64
					smallLo = Bin(block, Op::Or, Bin(block, Op::Srl, lo, sh), Bin(block, Op::Shl, Bin(block, Op::Shl, hi, Const32(block, 1)), back));
					smallHi = Bin(block, Op::Sra, hi, sh);
					bigLo = smallHi;
					bigHi = Bin(block, Op::Sra, hi, Const32(block, 31));
					break;
				}
				rlo = Sel(block, big, bigLo, smallLo);
				rhi = Sel(block, big, bigHi, smallHi);
				return Define64(block, s.dst, rlo, rhi);
			}
			case Jitter::OP_MUL:
			case Jitter::OP_MULS:
			{
				if(!Is64(s.dst)) return Fail("32-bit MUL");
				ValueId a = 0, b = 0;
				if(!Use(block, s.src1, a) || !Use(block, s.src2, b)) return false;
				bool sign = (s.op == Jitter::OP_MULS);
				ValueId lo = Bin(block, sign ? Op::Muls : Op::Mul, a, b);
				ValueId hi = Bin(block, sign ? Op::MulsHi : Op::MulHi, a, b);
				return Define64(block, s.dst, lo, hi);
			}
			case Jitter::OP_GUESTLOAD:
			{
				ValueId address = 0;
				if(!Use(block, s.src1, address)) return false;
				auto handler = s.src3->GetSymbol();
				uint32_t size = Jitter::GUEST_MEMOP_INFO::GetSize(s.memInfo);
				CInst inst;
				inst.op = Op::GuestLoad;
				inst.type = (size >= 8) ? Type::V128 : Type::I32;
				inst.a = address;
				inst.b = FastRamBase(block, s.memInfo);
				inst.cst[0] = s.memInfo;
				inst.cst[1] = handler->m_valueLow;
				inst.cst[2] = handler->m_valueHigh;
				ValueId value = Emit(block, inst);
				if(size == 8)
				{
					if(!Is64(s.dst)) return Fail("64-bit guest load into a non 64-bit symbol");
					CInst extract;
					extract.op = Op::MdExtract;
					extract.type = Type::I32;
					extract.a = value;
					extract.imm = 0;
					ValueId lo = Emit(block, extract);
					extract.imm = 1;
					ValueId hi = Emit(block, extract);
					return Define64(block, s.dst, lo, hi);
				}
				return Define(block, s.dst, value);
			}
			case Jitter::OP_GUESTSTORE:
			{
				ValueId address = 0, value = 0;
				if(!Use(block, s.src1, address)) return false;
				auto handler = s.src3->GetSymbol();
				uint32_t size = Jitter::GUEST_MEMOP_INFO::GetSize(s.memInfo);
				CInst inst;
				inst.op = Op::GuestStore;
				if(size == 8)
				{
					ValueId lo = 0, hi = 0;
					if(!Use64(block, s.src2, lo, hi)) return false;
					CInst zero;
					zero.op = Op::Const;
					zero.type = Type::V128;
					ValueId v = Emit(block, zero);
					CInst insert;
					insert.op = Op::MdInsert;
					insert.type = Type::V128;
					insert.a = v;
					insert.b = lo;
					insert.imm = 0;
					v = Emit(block, insert);
					insert.a = v;
					insert.b = hi;
					insert.imm = 1;
					value = Emit(block, insert);
					inst.type = Type::V128;
				}
				else
				{
					if(!Use(block, s.src2, value)) return false;
					inst.type = (size == 16) ? Type::V128 : Type::I32;
				}
				inst.a = address;
				inst.b = FastRamBase(block, s.memInfo);
				inst.c = value;
				inst.cst[0] = s.memInfo;
				inst.cst[1] = handler->m_valueLow;
				inst.cst[2] = handler->m_valueHigh;
				Emit(block, inst);
				return true;
			}
			case Jitter::OP_EXTERNJMP_DYN:
			{
				auto fn = s.src1->GetSymbol();
				CInst inst;
				inst.op = Op::ExitDyn;
				inst.cst[0] = fn->m_valueLow;
				inst.cst[1] = fn->m_valueHigh;
				Emit(block, inst);
				return true;
			}
			default:
				return Fail("operation " + std::to_string(static_cast<int>(s.op)));
			}
		}
	};
}

bool VuRec::CaptureBlock(CVuBasicBlock& block, CFunction& function, std::string& error)
{
	CMipsJitter jitter(new Jitter::CCodeGen_AArch32());
	jitter.SetCaptureOnly(true);
	jitter.Begin();
	block.CaptureIr(&jitter);
	jitter.End();
	return ConvertCaptured(jitter, block.GetBeginAddress(), block.GetEndAddress(), function, error);
}

bool VuRec::ConvertCaptured(CMipsJitter& jitter, uint32_t begin, uint32_t end, CFunction& function, std::string& error)
{
	auto captured = jitter.GetCapturedBlocks();
	CONVERTER converter{function, error};
	for(size_t i = 0; i < captured.size(); i++) converter.blockIndex[captured[i].id] = static_cast<uint32_t>(i);
	function.blocks.resize(captured.size());
	function.begin = begin;
	function.end = end;
	std::vector<ValueId> params;
	for(size_t i = 0; i < captured.size(); i++)
	{
		auto& irBlock = function.blocks[i];
		for(const auto& statement : *captured[i].statements)
		{
			if(!converter.Convert(irBlock, statement, i, jitter, captured, params))
			{
				error += " (in operation " + std::to_string(static_cast<int>(statement.op)) + ")";
				return false;
			}
		}
		//A block that does not end in a jump falls through to the next one (the last returns)
		bool terminated = false;
		if(!irBlock.insts.empty())
		{
			auto op = function.insts[irBlock.insts.back()].op;
			terminated = (op == Op::Jmp) || (op == Op::CondJmp) || (op == Op::ExitDyn) || (op == Op::Return);
		}
		if(!terminated)
		{
			CInst inst;
			if(i + 1 < captured.size())
			{
				inst.op = Op::Jmp;
				inst.target = static_cast<uint32_t>(i + 1);
			}
			else
			{
				inst.op = Op::Return;
			}
			irBlock.insts.push_back(function.Add(inst));
		}
	}
	return true;
}
