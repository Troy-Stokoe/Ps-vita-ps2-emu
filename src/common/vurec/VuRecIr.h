#pragma once
// VuRec intermediate representation (docs/VU_RECOMPILER.md).
//
// A VU block's code, converted from the Jitter IR that Play's VU front end makes (the reference
// semantics). Values are SSA: each instruction defines at most one value, named by its index in
// CFunction::insts. Context fields (CMIPS at fixed byte offsets), references (host pointers) and
// VU memory accesses are explicit operations, so the passes can keep fields in registers across
// the whole block and fold the VU pipeline bookkeeping.
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace VuRec
{
	typedef uint32_t ValueId; //index in CFunction::insts; 0 is "no value"

	enum class Type : uint8_t
	{
		None,
		I32,  //32 bits (integers, float bits)
		V128, //4 x 32 bits
		Ref,  //host pointer
	};

	enum class Op : uint16_t
	{
		Nop,
		//Values
		Const,    //cst (I32: cst[0]; V128: cst[0..3]; Ref: cst[0] | cst[1] << 32)
		Phi,      //at the start of a block: args[n] when entered from phiPreds[n]
		CtxRef,   //the CMIPS context's address (Ref)
		LoadField, //context field at 'offset' (I32 or V128)
		StoreField, //context field at 'offset' := a (I32 or V128)
		FieldRef,  //&context[offset] (Ref)
		LoadPtrField, //*(void**)&context[offset] (Ref)
		AddRef,    //a (Ref) + b (I32, bytes)
		LoadRef,   //*(a + b * scale) (I32 or V128); b may be 0 (no index)
		LoadRefMasked, //V128: lanes of *(a + b) where mask bit set, else lanes of c
		StoreRef,  //*(a + b * scale) := c (I32 or V128)
		StoreRefMasked, //V128: lanes of c where mask bit set stored at a + b
		//Integer (I32)
		Add,
		Sub,
		And,
		Or,
		Xor,
		Not,
		Shl,
		Srl,
		Sra,
		Mul,  //low 32 bits, unsigned
		Muls, //low 32 bits, signed
		Lzc,
		Cmp,    //(a cond b) ? 1 : 0
		Select, //a ? b : c
		//Vector (V128)
		MdAddW,
		MdSubW,
		MdAddS,
		MdSubS,
		MdMulS,
		MdDivS,
		MdAbsS,
		MdNegS,
		MdMinS,
		MdMaxS,
		MdClampS,
		MdCmpEqW,
		MdCmpGtW,
		MdMinW,
		MdMaxW,
		MdAnd,
		MdOr,
		MdXor,
		MdNot,
		MdBitSelect, //(c & a) | (~c & b)
		MdSllW,      //by imm
		MdSrlW,
		MdSraW,
		MdExpandW,     //a (I32) in every lane
		MdExpandLane,  //lane 'imm' of a (V128) in every lane
		MdMovMasked,   //lanes of b where mask bit set, else lanes of a
		MdMakeSz,      //I32: sign bits (7..4: x..w), zero bits (3..0: x..w)
		MdAccumSz,     //V128 accumulator a, value b, dest mask: see VuRecInterp.cpp
		MdMakeSzAcc,   //I32 from an accumulator
		MdMakeClip,    //I32: 6 clip bits of a against bounds b (upper) and c (lower)
		MdCmpEqZS,     //V128: lanes of a equal to zero as floats (the zero test of MdAccumSz): all ones, else 0
		MdMakeSzSplit, //I32: MdMakeSzAcc of an accumulator kept as S = a (sign: bit 31) and Z = b (zero: bit 31)
		MdToInt32TruncS,
		MdToSingleI32,
		MdExtract, //I32: lane 'imm' of a (V128)
		MdInsert,  //V128: a with lane 'imm' replaced by b (I32)
		//Scalar float (bits in I32)
		FpAdd,
		FpSub,
		FpMul,
		FpDiv,
		FpSqrt,
		FpRsqrt,
		FpRcp,
		FpAbs,
		FpNeg,
		FpMin,
		FpMax,
		FpCmp,       //(a cond b) ? 1 : 0, as floats
		FpClampS,
		FpToInt32Trunc,
		FpFromInt32,
		//Calls: args in 'args' (values), function pointer in cst
		Call,
		//Terminators
		Jmp,     //to block 'target'
		CondJmp, //if (a cond b) to block 'target', else to block 'next'
		ExitDyn, //leave the block through a link slot (an external dynamic jump; cst: the trampoline)
		Return,  //leave the function (end of the last block)
		Bail,    //leave the function without having run (nothing written yet): the caller runs the block another way
	};

	//Conditions as Jitter::CONDITION (unsigned BL BE AB AE, signed LT LE GT GE)
	enum class Cond : uint8_t
	{
		Never = 0,
		EQ,
		NE,
		BL,
		BE,
		AB,
		AE,
		LT,
		LE,
		GT,
		GE,
	};

	struct CInst
	{
		Op op = Op::Nop;
		Type type = Type::None;
		Cond cond = Cond::Never;
		uint8_t mask = 0;    //lane mask (bit 0: x) of masked operations; MdAccumSz's dest
		uint8_t scale = 1;   //LoadRef/StoreRef index scale (1 or 4)
		uint8_t imm = 0;     //shift amounts, lane numbers
		ValueId a = 0, b = 0, c = 0;
		uint32_t offset = 0; //context byte offset
		uint32_t cst[4] = {};
		uint32_t target = 0, next = 0; //block indices of terminators
		Type retType = Type::None;     //Call
		std::vector<ValueId> args;     //Call; Phi: the value from each of phiPreds
		std::vector<uint32_t> phiPreds; //Phi: predecessor blocks (args[n] comes from phiPreds[n])
	};

	struct CBlock
	{
		std::vector<ValueId> insts; //in order; the last one is a terminator
	};

	class CFunction
	{
	public:
		CFunction()
		{
			insts.emplace_back(); //value 0: none
		}

		ValueId Add(const CInst& inst)
		{
			insts.push_back(inst);
			return static_cast<ValueId>(insts.size() - 1);
		}

		std::vector<CInst> insts;
		std::vector<CBlock> blocks; //block 0 is the entry
		uint32_t begin = 0, end = 0; //VU code range (end: upper word of the last pair)
	};

	std::string Dump(const CFunction&);
	const char* OpName(Op);
}
