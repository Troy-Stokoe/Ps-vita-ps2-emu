// VuRec IR interpreter (docs/VU_RECOMPILER.md): the reference for checking VuRec against the
// existing JIT on the PC. Semantics of the x86 Jitter back end, operation by operation.
#include "VuRecInterp.h"
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include "MIPS.h"

using namespace VuRec;

namespace
{
	struct V128
	{
		uint32_t w[4];
	};

	inline float F(uint32_t bits)
	{
		float value;
		std::memcpy(&value, &bits, 4);
		return value;
	}

	inline uint32_t B(float value)
	{
		uint32_t bits;
		std::memcpy(&bits, &value, 4);
		return bits;
	}

	inline uintptr_t Ptr(const V128& v)
	{
		return static_cast<uintptr_t>(v.w[0]) | (static_cast<uintptr_t>(v.w[1]) << 32);
	}

	inline V128 FromPtr(uintptr_t p)
	{
		V128 v = {};
		v.w[0] = static_cast<uint32_t>(p);
		v.w[1] = static_cast<uint32_t>(static_cast<uint64_t>(p) >> 32);
		return v;
	}

	inline bool Compare(Cond cond, uint32_t a, uint32_t b)
	{
		int32_t sa = static_cast<int32_t>(a), sb = static_cast<int32_t>(b);
		switch(cond)
		{
		case Cond::EQ: return a == b;
		case Cond::NE: return a != b;
		case Cond::BL: return a < b;
		case Cond::BE: return a <= b;
		case Cond::AB: return a > b;
		case Cond::AE: return a >= b;
		case Cond::LT: return sa < sb;
		case Cond::LE: return sa <= sb;
		case Cond::GT: return sa > sb;
		case Cond::GE: return sa >= sb;
		default: return false;
		}
	}

	inline bool CompareFloat(Cond cond, float a, float b)
	{
		switch(cond)
		{
		case Cond::EQ: return a == b;
		case Cond::NE: return a != b;
		case Cond::BL:
		case Cond::LT: return a < b;
		case Cond::BE:
		case Cond::LE: return a <= b;
		case Cond::AB:
		case Cond::GT: return a > b;
		case Cond::AE:
		case Cond::GE: return a >= b;
		default: return false;
		}
	}

	//cvttss2si / cvttps2dq: truncation, 0x80000000 when out of range or NaN
	inline uint32_t TruncToInt(float value)
	{
		if(!(value >= -2147483648.0f && value < 2147483648.0f)) return 0x80000000;
		return static_cast<uint32_t>(static_cast<int32_t>(value));
	}

	//minps/maxps: the second operand when either is NaN or both are zero
	inline float MinPs(float a, float b)
	{
		return (a < b) ? a : b;
	}

	inline float MaxPs(float a, float b)
	{
		return (a > b) ? a : b;
	}

	//MD_CLAMP_S: signed min with 0x7F7FFFFF, then unsigned min with 0xFF7FFFFF
	inline uint32_t Clamp(uint32_t value)
	{
		int32_t s = static_cast<int32_t>(value);
		if(s > 0x7F7FFFFF) s = 0x7F7FFFFF;
		uint32_t u = static_cast<uint32_t>(s);
		if(u > 0xFF7FFFFFU) u = 0xFF7FFFFFU;
		return u;
	}

	//MD_MAKESZ: bits 7..4 sign (x..w), 3..0 equal to zero as a float (x..w)
	inline uint32_t MakeSz(const V128& v)
	{
		uint32_t result = 0;
		for(int lane = 0; lane < 4; lane++)
		{
			if(v.w[lane] & 0x80000000) result |= 0x80 >> lane;
			if(F(v.w[lane]) == 0.0f) result |= 0x08 >> lane;
		}
		return result;
	}
}

bool VuRec::Interpret(const CFunction& f, CMIPS& context, std::vector<uint64_t>* blockCounts, std::vector<uint32_t>* finalValues)
{
	std::vector<V128> values(f.insts.size());
	auto ctx = reinterpret_cast<uint8_t*>(&context);
	auto field32 = [&](uint32_t offset) -> uint32_t& { return *reinterpret_cast<uint32_t*>(ctx + offset); };
	uint32_t blockIndex = 0, previousBlock = ~0U;
	std::vector<std::pair<ValueId, V128>> phiValues;
	while(true)
	{
		const auto& block = f.blocks[blockIndex];
		if(blockCounts) (*blockCounts)[blockIndex]++;
		//Phis (at the start): all read from the edge taken, then all set
		phiValues.clear();
		for(ValueId id : block.insts)
		{
			const auto& i = f.insts[id];
			if(i.op != Op::Phi) break;
			for(size_t n = 0; n < i.phiPreds.size(); n++)
				if(i.phiPreds[n] == previousBlock) phiValues.push_back({id, values[i.args[n]]});
		}
		for(const auto& [id, value] : phiValues) values[id] = value;
		previousBlock = blockIndex;
		bool jumped = false;
		for(ValueId id : block.insts)
		{
			const auto& i = f.insts[id];
			auto& r = values[id];
			const V128& a = values[i.a];
			const V128& b = values[i.b];
			const V128& c = values[i.c];
			switch(i.op)
			{
			case Op::Nop:
			case Op::Phi:
				break;
			case Op::Const:
				std::memcpy(r.w, i.cst, 16);
				break;
			case Op::CtxRef:
				r = FromPtr(reinterpret_cast<uintptr_t>(&context));
				break;
			case Op::LoadField:
				if(i.type == Type::V128)
					std::memcpy(r.w, ctx + i.offset, 16);
				else
					r.w[0] = field32(i.offset);
				break;
			case Op::StoreField:
				if(i.type == Type::V128)
					std::memcpy(ctx + i.offset, a.w, 16);
				else
					field32(i.offset) = a.w[0];
				break;
			case Op::FieldRef:
				r = FromPtr(reinterpret_cast<uintptr_t>(ctx + i.offset));
				break;
			case Op::LoadPtrField:
			{
				uintptr_t p;
				std::memcpy(&p, ctx + i.offset, sizeof(p));
				r = FromPtr(p);
				break;
			}
			case Op::AddRef:
				r = FromPtr(Ptr(a) + b.w[0]);
				break;
			case Op::LoadRef:
			{
				auto p = reinterpret_cast<const uint8_t*>(Ptr(a) + (i.b ? b.w[0] * i.scale : 0));
				if(i.type == Type::V128)
					std::memcpy(r.w, p, 16);
				else
					std::memcpy(r.w, p, 4);
				break;
			}
			case Op::LoadRefMasked:
			{
				auto p = reinterpret_cast<const uint32_t*>(Ptr(a) + b.w[0]);
				for(int lane = 0; lane < 4; lane++) r.w[lane] = (i.mask & (1 << lane)) ? p[lane] : c.w[lane];
				break;
			}
			case Op::StoreRef:
			{
				auto p = reinterpret_cast<uint8_t*>(Ptr(a) + (i.b ? b.w[0] * i.scale : 0));
				if(i.type == Type::V128)
					std::memcpy(p, c.w, 16);
				else
					std::memcpy(p, c.w, 4);
				break;
			}
			case Op::StoreRefMasked:
			{
				auto p = reinterpret_cast<uint32_t*>(Ptr(a) + b.w[0]);
				for(int lane = 0; lane < 4; lane++)
					if(i.mask & (1 << lane)) p[lane] = c.w[lane];
				break;
			}
			case Op::Add: r.w[0] = a.w[0] + b.w[0]; break;
			case Op::Sub: r.w[0] = a.w[0] - b.w[0]; break;
			case Op::And: r.w[0] = a.w[0] & b.w[0]; break;
			case Op::Or: r.w[0] = a.w[0] | b.w[0]; break;
			case Op::Xor: r.w[0] = a.w[0] ^ b.w[0]; break;
			case Op::Not: r.w[0] = ~a.w[0]; break;
			case Op::Shl: r.w[0] = a.w[0] << (b.w[0] & 31); break;
			case Op::Srl: r.w[0] = a.w[0] >> (b.w[0] & 31); break;
			case Op::Sra: r.w[0] = static_cast<uint32_t>(static_cast<int32_t>(a.w[0]) >> (b.w[0] & 31)); break;
			case Op::Mul: r.w[0] = a.w[0] * b.w[0]; break;
			case Op::Muls: r.w[0] = static_cast<uint32_t>(static_cast<int32_t>(a.w[0]) * static_cast<int32_t>(b.w[0])); break;
			case Op::Lzc: r.w[0] = a.w[0] ? static_cast<uint32_t>(__builtin_clz(a.w[0])) : 32; break;
			case Op::Cmp: r.w[0] = Compare(i.cond, a.w[0], b.w[0]) ? 1 : 0; break;
			case Op::Select: r.w[0] = a.w[0] ? b.w[0] : c.w[0]; break;
			case Op::MdAddW: for(int l = 0; l < 4; l++) r.w[l] = a.w[l] + b.w[l]; break;
			case Op::MdSubW: for(int l = 0; l < 4; l++) r.w[l] = a.w[l] - b.w[l]; break;
			case Op::MdAddS: for(int l = 0; l < 4; l++) r.w[l] = B(F(a.w[l]) + F(b.w[l])); break;
			case Op::MdSubS: for(int l = 0; l < 4; l++) r.w[l] = B(F(a.w[l]) - F(b.w[l])); break;
			case Op::MdMulS: for(int l = 0; l < 4; l++) r.w[l] = B(F(a.w[l]) * F(b.w[l])); break;
			case Op::MdDivS: for(int l = 0; l < 4; l++) r.w[l] = B(F(a.w[l]) / F(b.w[l])); break;
			case Op::MdAbsS: for(int l = 0; l < 4; l++) r.w[l] = a.w[l] & 0x7FFFFFFF; break;
			case Op::MdNegS: for(int l = 0; l < 4; l++) r.w[l] = a.w[l] ^ 0x80000000; break;
			case Op::MdMinS: for(int l = 0; l < 4; l++) r.w[l] = B(MinPs(F(a.w[l]), F(b.w[l]))); break;
			case Op::MdMaxS: for(int l = 0; l < 4; l++) r.w[l] = B(MaxPs(F(a.w[l]), F(b.w[l]))); break;
			case Op::MdClampS: for(int l = 0; l < 4; l++) r.w[l] = Clamp(a.w[l]); break;
			case Op::MdCmpEqW: for(int l = 0; l < 4; l++) r.w[l] = (a.w[l] == b.w[l]) ? 0xFFFFFFFF : 0; break;
			case Op::MdCmpGtW:
				for(int l = 0; l < 4; l++) r.w[l] = (static_cast<int32_t>(a.w[l]) > static_cast<int32_t>(b.w[l])) ? 0xFFFFFFFF : 0;
				break;
			case Op::MdMinW:
				for(int l = 0; l < 4; l++) r.w[l] = (static_cast<int32_t>(a.w[l]) < static_cast<int32_t>(b.w[l])) ? a.w[l] : b.w[l];
				break;
			case Op::MdMaxW:
				for(int l = 0; l < 4; l++) r.w[l] = (static_cast<int32_t>(a.w[l]) > static_cast<int32_t>(b.w[l])) ? a.w[l] : b.w[l];
				break;
			case Op::MdAnd: for(int l = 0; l < 4; l++) r.w[l] = a.w[l] & b.w[l]; break;
			case Op::MdOr: for(int l = 0; l < 4; l++) r.w[l] = a.w[l] | b.w[l]; break;
			case Op::MdXor: for(int l = 0; l < 4; l++) r.w[l] = a.w[l] ^ b.w[l]; break;
			case Op::MdNot: for(int l = 0; l < 4; l++) r.w[l] = ~a.w[l]; break;
			case Op::MdBitSelect: for(int l = 0; l < 4; l++) r.w[l] = (c.w[l] & a.w[l]) | (~c.w[l] & b.w[l]); break;
			case Op::MdSllW: for(int l = 0; l < 4; l++) r.w[l] = a.w[l] << i.imm; break;
			case Op::MdSrlW: for(int l = 0; l < 4; l++) r.w[l] = a.w[l] >> i.imm; break;
			case Op::MdSraW: for(int l = 0; l < 4; l++) r.w[l] = static_cast<uint32_t>(static_cast<int32_t>(a.w[l]) >> i.imm); break;
			case Op::MdExpandW: for(int l = 0; l < 4; l++) r.w[l] = a.w[0]; break;
			case Op::MdExpandLane:
			{
				uint32_t value = a.w[i.imm & 3];
				for(int l = 0; l < 4; l++) r.w[l] = value;
				break;
			}
			case Op::MdMovMasked: for(int l = 0; l < 4; l++) r.w[l] = (i.mask & (1 << l)) ? b.w[l] : a.w[l]; break;
			case Op::MdMakeSz: r.w[0] = MakeSz(a); break;
			case Op::MdAccumSz:
				//The value with bit 0 replaced by "equal to zero" (dest lanes only), or'd into the accumulator
				for(int l = 0; l < 4; l++)
				{
					uint32_t flags = (b.w[l] & ~1U) | ((F(b.w[l]) == 0.0f) ? 1 : 0);
					bool active = (i.mask & (8 >> l)) != 0; //VU dest: x = bit 3 = lane 0
					r.w[l] = a.w[l] | (active ? flags : 0);
				}
				break;
			case Op::MdCmpEqZS:
				for(int l = 0; l < 4; l++) r.w[l] = (F(a.w[l]) == 0.0f) ? 0xFFFFFFFF : 0;
				break;
			case Op::MdMakeSzSplit:
			{
				V128 v;
				for(int l = 0; l < 4; l++) v.w[l] = (a.w[l] & 0x80000000) | ((b.w[l] & 0x80000000) ? 0 : 0x7FFFFFFF);
				r.w[0] = MakeSz(v);
				break;
			}
			case Op::MdMakeSzAcc:
			{
				V128 v;
				for(int l = 0; l < 4; l++) v.w[l] = (a.w[l] & 0x80000000) | ((a.w[l] & 1) ? 0 : 0x7FFFFFFF);
				r.w[0] = MakeSz(v);
				break;
			}
			case Op::MdMakeClip:
			{
				uint32_t clip = 0;
				for(int l = 0; l < 3; l++)
				{
					//x86's "greater" is CMPNLEPS (not less or equal): true when either is NaN
					if(!(F(a.w[l]) <= F(b.w[l]))) clip |= 1 << (l * 2);
					if(F(a.w[l]) < F(c.w[l])) clip |= 2 << (l * 2);
				}
				r.w[0] = clip;
				break;
			}
			case Op::MdToInt32TruncS: for(int l = 0; l < 4; l++) r.w[l] = TruncToInt(F(a.w[l])); break;
			case Op::MdToSingleI32: for(int l = 0; l < 4; l++) r.w[l] = B(static_cast<float>(static_cast<int32_t>(a.w[l]))); break;
			case Op::MdExtract: r.w[0] = a.w[i.imm & 3]; break;
			case Op::MdInsert:
				r = a;
				r.w[i.imm & 3] = b.w[0];
				break;
			case Op::FpAdd: r.w[0] = B(F(a.w[0]) + F(b.w[0])); break;
			case Op::FpSub: r.w[0] = B(F(a.w[0]) - F(b.w[0])); break;
			case Op::FpMul: r.w[0] = B(F(a.w[0]) * F(b.w[0])); break;
			case Op::FpDiv: r.w[0] = B(F(a.w[0]) / F(b.w[0])); break;
			case Op::FpSqrt: r.w[0] = B(std::sqrt(F(a.w[0]))); break;
			case Op::FpRsqrt: r.w[0] = B(1.0f / std::sqrt(F(a.w[0]))); break;
			case Op::FpRcp: r.w[0] = B(1.0f / F(a.w[0])); break;
			case Op::FpAbs: r.w[0] = a.w[0] & 0x7FFFFFFF; break;
			case Op::FpNeg: r.w[0] = a.w[0] ^ 0x80000000; break;
			case Op::FpMin: r.w[0] = B(MinPs(F(a.w[0]), F(b.w[0]))); break;
			case Op::FpMax: r.w[0] = B(MaxPs(F(a.w[0]), F(b.w[0]))); break;
			case Op::FpCmp: r.w[0] = CompareFloat(i.cond, F(a.w[0]), F(b.w[0])) ? 1 : 0; break;
			case Op::FpClampS: r.w[0] = Clamp(a.w[0]); break;
			case Op::FpToInt32Trunc: r.w[0] = TruncToInt(F(a.w[0])); break;
			case Op::FpFromInt32: r.w[0] = B(static_cast<float>(static_cast<int32_t>(a.w[0]))); break;
			case Op::Call:
			{
				//Integer-class arguments (context pointer, words) in order
				uint64_t args[4] = {};
				for(size_t n = 0; n < i.args.size() && n < 4; n++)
				{
					const auto& arg = f.insts[i.args[n]];
					const auto& v = values[i.args[n]];
					args[n] = (arg.type == Type::Ref) ? static_cast<uint64_t>(Ptr(v)) : v.w[0];
				}
				uintptr_t fn = static_cast<uintptr_t>(i.cst[0]) | (static_cast<uintptr_t>(i.cst[1]) << 32);
				typedef uint64_t (*CALL4)(uint64_t, uint64_t, uint64_t, uint64_t);
				uint64_t result = reinterpret_cast<CALL4>(fn)(args[0], args[1], args[2], args[3]);
				r = {};
				r.w[0] = static_cast<uint32_t>(result);
				break;
			}
			case Op::Jmp:
				blockIndex = i.target;
				jumped = true;
				break;
			case Op::CondJmp:
				blockIndex = Compare(i.cond, a.w[0], b.w[0]) ? i.target : i.next;
				jumped = true;
				break;
			case Op::ExitDyn:
			case Op::Return:
				if(finalValues)
				{
					finalValues->resize(values.size() * 4);
					for(size_t n = 0; n < values.size(); n++) std::memcpy(finalValues->data() + n * 4, values[n].w, 16);
				}
				return true;
			case Op::Bail:
				return false;
			}
			if(jumped) break;
		}
		if(!jumped) return true;
	}
}
