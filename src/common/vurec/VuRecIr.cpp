#include "VuRecIr.h"
#include <cstddef>
#include "MIPS.h"
#include "offsetof_def.h"
#include <sstream>

using namespace VuRec;

const char* VuRec::OpName(Op op)
{
	switch(op)
	{
	case Op::Nop: return "nop";
	case Op::Const: return "const";
	case Op::Phi: return "phi";
	case Op::CtxRef: return "ctxref";
	case Op::LoadField: return "ldfield";
	case Op::StoreField: return "stfield";
	case Op::FieldRef: return "fieldref";
	case Op::LoadPtrField: return "ldptrfield";
	case Op::AddRef: return "addref";
	case Op::LoadRef: return "ldref";
	case Op::LoadRefMasked: return "ldrefmasked";
	case Op::StoreRef: return "stref";
	case Op::StoreRefMasked: return "strefmasked";
	case Op::Add: return "add";
	case Op::Sub: return "sub";
	case Op::And: return "and";
	case Op::Or: return "or";
	case Op::Xor: return "xor";
	case Op::Not: return "not";
	case Op::Shl: return "shl";
	case Op::Srl: return "srl";
	case Op::Sra: return "sra";
	case Op::Mul: return "mul";
	case Op::Muls: return "muls";
	case Op::MulHi: return "mulhi";
	case Op::MulsHi: return "mulshi";
	case Op::GuestLoad: return "guestload";
	case Op::GuestStore: return "gueststore";
	case Op::Lzc: return "lzc";
	case Op::Cmp: return "cmp";
	case Op::Select: return "select";
	case Op::MdAddW: return "md.addw";
	case Op::MdSubW: return "md.subw";
	case Op::MdAddS: return "md.adds";
	case Op::MdSubS: return "md.subs";
	case Op::MdMulS: return "md.muls";
	case Op::MdDivS: return "md.divs";
	case Op::MdAbsS: return "md.abss";
	case Op::MdNegS: return "md.negs";
	case Op::MdMinS: return "md.mins";
	case Op::MdMaxS: return "md.maxs";
	case Op::MdClampS: return "md.clamps";
	case Op::MdCmpEqW: return "md.cmpeqw";
	case Op::MdCmpGtW: return "md.cmpgtw";
	case Op::MdMinW: return "md.minw";
	case Op::MdMaxW: return "md.maxw";
	case Op::MdAnd: return "md.and";
	case Op::MdOr: return "md.or";
	case Op::MdXor: return "md.xor";
	case Op::MdNot: return "md.not";
	case Op::MdBitSelect: return "md.bitselect";
	case Op::MdSllW: return "md.sllw";
	case Op::MdSrlW: return "md.srlw";
	case Op::MdSraW: return "md.sraw";
	case Op::MdExpandW: return "md.expandw";
	case Op::MdExpandLane: return "md.expandlane";
	case Op::MdMovMasked: return "md.movmasked";
	case Op::MdMakeSz: return "md.makesz";
	case Op::MdAccumSz: return "md.accumsz";
	case Op::MdMakeSzAcc: return "md.makeszacc";
	case Op::MdMakeClip: return "md.makeclip";
	case Op::MdToInt32TruncS: return "md.toint32";
	case Op::MdToSingleI32: return "md.tosingle";
	case Op::MdExtract: return "md.extract";
	case Op::MdUnpackLoWD: return "md.unpacklowd";
	case Op::MdUnpackHiWD: return "md.unpackhiwd";
	case Op::MdCmpEqZS: return "md.cmpeqzs";
	case Op::MdMakeSzSplit: return "md.makeszsplit";
	case Op::MdInsert: return "md.insert";
	case Op::FpAdd: return "fp.add";
	case Op::FpSub: return "fp.sub";
	case Op::FpMul: return "fp.mul";
	case Op::FpDiv: return "fp.div";
	case Op::FpSqrt: return "fp.sqrt";
	case Op::FpRsqrt: return "fp.rsqrt";
	case Op::FpRcp: return "fp.rcp";
	case Op::FpAbs: return "fp.abs";
	case Op::FpNeg: return "fp.neg";
	case Op::FpMin: return "fp.min";
	case Op::FpMax: return "fp.max";
	case Op::FpCmp: return "fp.cmp";
	case Op::FpClampS: return "fp.clamps";
	case Op::FpToInt32Trunc: return "fp.toint32";
	case Op::FpFromInt32: return "fp.fromint32";
	case Op::Call: return "call";
	case Op::Jmp: return "jmp";
	case Op::CondJmp: return "condjmp";
	case Op::ExitDyn: return "exitdyn";
	case Op::Return: return "return";
	case Op::Bail: return "bail";
	}
	return "?";
}

std::string VuRec::Dump(const CFunction& f)
{
	static const char* conds[] = {"never", "eq", "ne", "bl", "be", "ab", "ae", "lt", "le", "gt", "ge"};
	std::ostringstream out;
	out << std::hex;
	for(size_t b = 0; b < f.blocks.size(); b++)
	{
		out << "block " << std::dec << b << std::hex << ":\n";
		for(ValueId id : f.blocks[b].insts)
		{
			const auto& i = f.insts[id];
			out << "  v" << std::dec << id << std::hex << " = " << OpName(i.op);
			if(i.op == Op::Const)
				out << " " << i.cst[0] << (i.type == Type::V128 ? "..." : "");
			if((i.op == Op::LoadField) || (i.op == Op::StoreField) || (i.op == Op::FieldRef) || (i.op == Op::LoadPtrField) || (i.op == Op::Phi))
				out << " [" << std::dec << i.offset << std::hex << "]" << (i.type == Type::V128 ? ".128" : "");
			if(i.a) out << " v" << std::dec << i.a << std::hex;
			if(i.b) out << " v" << std::dec << i.b << std::hex;
			if(i.c) out << " v" << std::dec << i.c << std::hex;
			if((i.op == Op::Cmp) || (i.op == Op::CondJmp) || (i.op == Op::FpCmp)) out << " " << conds[static_cast<int>(i.cond) % 11];
			if(i.mask) out << " mask " << static_cast<int>(i.mask);
			if((i.op == Op::Jmp) || (i.op == Op::CondJmp)) out << " -> " << std::dec << i.target << std::hex;
			if(i.op == Op::CondJmp) out << " else " << std::dec << i.next << std::hex;
			if(i.op == Op::Phi)
				for(size_t n = 0; n < i.args.size(); n++) out << " [b" << std::dec << i.phiPreds[n] << ": v" << i.args[n] << "]" << std::hex;
			out << "\n";
		}
	}
	return out.str();
}

bool VuRec::IsGuestDataField(uint32_t offset, uint32_t size)
{
	struct RANGE
	{
		size_t begin, end;
	};
	static const RANGE ranges[] = {
	    {offsetof(CMIPS, m_State.nPC), offsetof(CMIPS, m_State.nPC) + sizeof(MIPSSTATE::nPC)}, //handlers never move the PC (exceptions: a flag and the quota poison)
	    //Handlers never change it either (an exception sets nHasException; the executor acts on it after the block). Not
	    //the quota: the exception poison after a handler call changes it
	    {offsetof(CMIPS, m_State.nDelayedJumpAddr), offsetof(CMIPS, m_State.nDelayedJumpAddr) + sizeof(MIPSSTATE::nDelayedJumpAddr)},
	    {offsetof(CMIPS, m_State.nGPR), offsetof(CMIPS, m_State.nGPR) + sizeof(MIPSSTATE::nGPR)},
	    {offsetof(CMIPS, m_State.nHI), offsetof(CMIPS, m_State.nHI) + sizeof(MIPSSTATE::nHI)},
	    {offsetof(CMIPS, m_State.nLO), offsetof(CMIPS, m_State.nLO) + sizeof(MIPSSTATE::nLO)},
	    {offsetof(CMIPS, m_State.nHI1), offsetof(CMIPS, m_State.nHI1) + sizeof(MIPSSTATE::nHI1)},
	    {offsetof(CMIPS, m_State.nLO1), offsetof(CMIPS, m_State.nLO1) + sizeof(MIPSSTATE::nLO1)},
	    {offsetof(CMIPS, m_State.nSA), offsetof(CMIPS, m_State.nSA) + sizeof(MIPSSTATE::nSA)},
	    {offsetof(CMIPS, m_State.nCOP1), offsetof(CMIPS, m_State.nCOP1) + sizeof(MIPSSTATE::nCOP1)},
	    {offsetof(CMIPS, m_State.nCOP1A), offsetof(CMIPS, m_State.nCOP1A) + sizeof(MIPSSTATE::nCOP1A)},
	    {offsetof(CMIPS, m_State.nFCSR), offsetof(CMIPS, m_State.nFCSR) + sizeof(MIPSSTATE::nFCSR)},
	    {offsetof(CMIPS, m_State.nCOP2), offsetof(CMIPS, m_State.nCOP2) + sizeof(MIPSSTATE::nCOP2)},
	    {offsetof(CMIPS, m_State.nCOP2A), offsetof(CMIPS, m_State.nCOP2A) + sizeof(MIPSSTATE::nCOP2A)},
	    {offsetof(CMIPS, m_State.nCOP2VI), offsetof(CMIPS, m_State.nCOP2VI) + sizeof(MIPSSTATE::nCOP2VI)},
	};
	for(const auto& range : ranges)
	{
		if((offset >= range.begin) && (offset + size <= range.end)) return true;
	}
	return false;
}
