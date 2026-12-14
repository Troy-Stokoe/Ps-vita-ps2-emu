#include "VuRecSpec.h"
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>
#include "MIPS.h"

using namespace VuRec;

namespace
{
	enum
	{
		STALE_KEY = -1,          //key value of a time before pipeTime (all are the same: ready)
		FAR_KEY = 1 << 30,       //key value of a time more than SPEC_FUTURE ahead (and below 2^28)
		SPEC_FLOOR = 64,         //pipeTime at least this on entry
		SPEC_FUTURE = 16,        //times further ahead are "far" (a range)
		SPEC_MAX_BLOCKS = 8,     //VU blocks on a path
		SPEC_MAX_LEAVES = 256,
		SPEC_MAX_INSTS = 60000,
		SPEC_BAND = (1 << 21) + 256, //pipeTime this far from a signed or unsigned wrap (a Run moves it at most 1 << 20)
	};

	enum class WC : uint8_t
	{
		NONE,    //not a field the IR may touch as a word
		DATA,    //read from the context (data)
		CONTROL, //a constant of the key
		TIME,    //pipeTime-relative
		INDEX,   //a flag ring's index (low 8 bits in the key)
		QUOTA,   //cycleQuota: never runs out inside a function
	};

	//Bases of relative values
	enum
	{
		BASE_TIME = 0,
		BASE_INDEX0 = 1, //mac, sticky, clip
		BASE_QUOTA = 4,
		BASE_COUNT = 5,
	};

	struct LAYOUT
	{
		std::vector<WC> cls;            //per word (offset / 4)
		std::vector<uint32_t> control;  //word offsets in key order
		std::vector<uint32_t> times;
		uint32_t indexes[3];
		uint32_t pipeTime, quota;
		uint32_t words;

		LAYOUT()
		{
			words = static_cast<uint32_t>(sizeof(CMIPS) / 4);
			cls.assign(words, WC::NONE);
			auto set = [&](size_t offset, size_t size, WC c) {
				for(size_t o = offset; o < offset + size; o += 4) cls[o / 4] = c;
			};
			set(0, offsetof(MIPSSTATE, tlbEntries), WC::DATA);
			set(offsetof(CMIPS, m_vuStickyAccumulator), 4, WC::DATA);
			set(offsetof(CMIPS, m_vuStallPending), 4, WC::DATA);
			set(offsetof(CMIPS, m_branchTaken), 4, WC::DATA);
			set(offsetof(CMIPS, m_vuStickyAccumulator128), 16, WC::DATA);
			auto control = [&](size_t offset, size_t size) {
				set(offset, size, WC::CONTROL);
				for(size_t o = offset; o < offset + size; o += 4) this->control.push_back(static_cast<uint32_t>(o));
			};
			control(offsetof(MIPSSTATE, nPC), 4);
			control(offsetof(MIPSSTATE, nDelayedJumpAddr), 4);
			control(offsetof(MIPSSTATE, nHasException), 4);
			control(offsetof(MIPSSTATE, pipeFmacWrite), sizeof(MIPSSTATE::pipeFmacWrite));
			control(offsetof(MIPSSTATE, savedNextBlockIntRegIdx), 4);
			control(offsetof(MIPSSTATE, cmsar0), 4);
			control(offsetof(MIPSSTATE, callMsEnabled), 4);
			control(offsetof(MIPSSTATE, callMsAddr), 4);
			auto time = [&](size_t offset, size_t size) {
				set(offset, size, WC::TIME);
				for(size_t o = offset; o < offset + size; o += 4) times.push_back(static_cast<uint32_t>(o));
			};
			pipeTime = offsetof(MIPSSTATE, pipeTime);
			time(pipeTime, 4);
			time(offsetof(MIPSSTATE, pipeQ.counter), 4);
			time(offsetof(MIPSSTATE, pipeP.counter), 4);
			time(offsetof(MIPSSTATE, pipeMac.pipeTimes), sizeof(MIPSSTATE::pipeMac.pipeTimes));
			time(offsetof(MIPSSTATE, pipeSticky.pipeTimes), sizeof(MIPSSTATE::pipeSticky.pipeTimes));
			time(offsetof(MIPSSTATE, pipeClip.pipeTimes), sizeof(MIPSSTATE::pipeClip.pipeTimes));
			indexes[0] = offsetof(MIPSSTATE, pipeMac.index);
			indexes[1] = offsetof(MIPSSTATE, pipeSticky.index);
			indexes[2] = offsetof(MIPSSTATE, pipeClip.index);
			for(uint32_t o : indexes) control(o, 4); //Play keeps them in 0..7: key constants
			quota = offsetof(MIPSSTATE, cycleQuota);
			set(quota, 4, WC::QUOTA);
		}

		WC Class(uint32_t offset) const
		{
			if((offset & 3) || (offset / 4 >= words)) return WC::NONE;
			return cls[offset / 4];
		}
		int IndexOf(uint32_t offset) const
		{
			for(int n = 0; n < 3; n++)
				if(indexes[n] == offset) return n;
			return -1;
		}
	};

	const LAYOUT& Layout()
	{
		static LAYOUT layout;
		return layout;
	}

	uint32_t Word(const CMIPS& c, uint32_t offset)
	{
		uint32_t v;
		std::memcpy(&v, reinterpret_cast<const uint8_t*>(&c) + offset, 4);
		return v;
	}

	//Key layout: [start] [control words...] [time rels...] [index low 8 x3]
	bool Compare(Cond cond, uint32_t a, uint32_t b)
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

	bool InBand(uint32_t t)
	{
		//pipeTime restarts at 0 per program. Below 2^28 every time a function makes is far from both wraps
		return (t >= SPEC_FLOOR) && (t < (1U << 28));
	}

	//A time far ahead: no compare in a function can reach it
	bool FarOk(uint32_t t, uint32_t now)
	{
		return (t < (1U << 28)) && (t > now + SPEC_FUTURE);
	}

	//A past time: a real time (non-negative) before pipeTime
	bool StaleOk(uint32_t t, uint32_t now)
	{
		return (static_cast<int32_t>(t) >= 0) && (t < now);
	}

	enum class K : uint8_t
	{
		NONE,
		INPUT,   //word: still the context's value at entry
		CONST,   //bits (I32: c[0]; V128: c[0..3]; Ref: never)
		SYM,     //an instruction of the made function
		LANE,    //word: lane 'lane' of V128 'id'
		REL,     //base + rel (stale: the value of word 'stale' at entry + delta)
		REFCTX,
		REFFIELD, //&context[c[0]]
	};

	struct AV
	{
		K k = K::NONE;
		Type type = Type::None;
		uint8_t lane = 0;
		uint8_t base = 0;
		ValueId id = 0;
		uint32_t c[4] = {};
		int32_t rel = 0;
		int32_t delta = 0;
		int32_t stale = -1; //word offset, or -1
		int32_t rlo = 0, rhi = 0; //a range [rel + rlo, rel + rhi]: a time only known to be past or far ahead

		static AV Const32(uint32_t v)
		{
			AV a;
			a.k = K::CONST;
			a.type = Type::I32;
			a.c[0] = v;
			return a;
		}
		static AV Const128(const uint32_t* v)
		{
			AV a;
			a.k = K::CONST;
			a.type = Type::V128;
			std::memcpy(a.c, v, 16);
			return a;
		}
		static AV Sym(ValueId id, Type t)
		{
			AV a;
			a.k = K::SYM;
			a.type = t;
			a.id = id;
			return a;
		}
		static AV Lane(ValueId id, uint8_t lane)
		{
			AV a;
			a.k = K::LANE;
			a.type = Type::I32;
			a.id = id;
			a.lane = lane;
			return a;
		}
		static AV Rel(uint8_t base, int32_t rel)
		{
			AV a;
			a.k = K::REL;
			a.type = Type::I32;
			a.base = base;
			a.rel = rel;
			return a;
		}
		bool IsConst32() const { return (k == K::CONST) && (type == Type::I32); }
	};

	struct PATH
	{
		std::map<uint32_t, AV> words; //written words
		std::vector<AV> env;          //values of the current raw function
		const CFunction* raw = nullptr;
		uint32_t rawBlock = 0;
		size_t rawPos = 0;
		uint32_t outBlock = 0;
		uint32_t pc = 0;
		uint32_t blocks = 0; //VU blocks done
		std::vector<uint32_t> visited; //block starts on the path
	};
}

struct CSpecializer::IMPL
{
	RawLookup lookup;
	std::map<std::pair<uint32_t, std::vector<uint32_t>>, std::unique_ptr<SPEC_FUNCTION>> cache;
	std::map<const SPEC_FUNCTION*, std::vector<uint32_t>> sensitive;
	std::map<uint32_t, std::set<std::vector<uint8_t>>> masks;
	std::map<std::pair<uint32_t, std::vector<uint32_t>>, SPEC_FUNCTION*> bodies;
	std::map<std::string, uint64_t> errors;
};

uint32_t CSpecializer::SpecLeafOffset()
{
	return offsetof(CMIPS, m_vuStallPending);
}

CSpecializer::CSpecializer(RawLookup lookup)
    : m_impl(std::make_unique<IMPL>())
{
	m_impl->lookup = std::move(lookup);
}

CSpecializer::~CSpecializer() = default;

bool CSpecializer::ComputeKey(const CMIPS& context, std::vector<uint32_t>& key, std::string* why) const
{
	const auto& L = Layout();
	key.clear();
	key.push_back(context.m_State.nPC & 0x3FFF);
	for(uint32_t o : L.control) key.push_back(Word(context, o));
	uint32_t now = Word(context, L.pipeTime);
	if(!InBand(now))
	{
		if(why) { char t[64]; std::snprintf(t, sizeof(t), "pipeTime out of range (%s)", now < 64 ? "low <64" : now < 128 ? "low <128" : now < 256 ? "low <256" : "high"); *why = t; }
		return false;
	}
	for(uint32_t o : L.times)
	{
		uint32_t t = Word(context, o);
		int64_t rel = static_cast<int64_t>(static_cast<int32_t>(t - now));
		if(rel > SPEC_FUTURE)
		{
			if(!FarOk(t, now))
			{
				if(why) { char t[96]; std::snprintf(t, sizeof(t), "a time far ahead not a real time (word %u)", o); *why = t; }
				return false;
			}
			rel = FAR_KEY;
		}
		if(rel < 0)
		{
			if(!StaleOk(t, now))
			{
				if(why) *why = "a past time not a real time";
				return false;
			}
			rel = STALE_KEY;
		}
		key.push_back(static_cast<uint32_t>(static_cast<int32_t>(rel)));
	}

	return true;
}

namespace
{
	class CBuilder
	{
	public:
		CBuilder(const LAYOUT& layout, const RawLookup& lookup, uint32_t start, const std::vector<uint32_t>& key, SPEC_FUNCTION& fn)
		    : L(layout)
		    , m_lookup(lookup)
		    , m_start(start)
		    , m_key(key)
		    , m_fn(fn)
		{
			size_t n = 1;
			for(uint32_t o : L.control) m_control[o] = key[n++];
			for(uint32_t o : L.times) m_timeRel[o] = static_cast<int32_t>(key[n++]);

		}

		bool Build()
		{
			auto& f = m_fn.ir;
			f.blocks.resize(2);
			f.begin = m_start;
			f.end = m_start;
			{
				CInst j;
				j.op = Op::Jmp;
				j.target = 1;
				f.blocks[0].insts.push_back(f.Add(j));
			}
			PATH first;
			first.pc = m_start;
			first.outBlock = 1;
			std::vector<PATH> work;
			work.push_back(std::move(first));
			while(!work.empty())
			{
				PATH p = std::move(work.back());
				work.pop_back();
				if(!RunPath(p, work)) return false;
				if(f.insts.size() > SPEC_MAX_INSTS)
				{
					m_fn.error = "too large";
					return false;
				}
				if(m_fn.leaves.size() > SPEC_MAX_LEAVES)
				{
					m_fn.error = "too many paths";
					return false;
				}
			}
			return true;
		}

		std::vector<uint32_t> sensitive; //stale time words whose old value a fold relied on
		std::set<uint32_t> usedTimes; //time words the function reads
		bool m_marking = true;

	private:
		const LAYOUT& L;
		const RawLookup& m_lookup;
		uint32_t m_start;
		const std::vector<uint32_t>& m_key;
		SPEC_FUNCTION& m_fn;
		std::map<uint32_t, uint32_t> m_control;
		std::map<uint32_t, int32_t> m_timeRel;
		uint32_t m_indexLow[3] = {};
		std::map<uint32_t, ValueId> m_inputI32, m_inputV128;
		ValueId m_baseLoad[BASE_COUNT] = {};
		std::map<uint32_t, ValueId> m_staleLoad;
		std::map<std::vector<uint32_t>, ValueId> m_consts;

		//---- emitting ----
		ValueId EmitEntry(const CInst& inst)
		{
			auto& f = m_fn.ir;
			ValueId id = f.Add(inst);
			auto& b = f.blocks[0].insts;
			b.insert(b.end() - 1, id);
			return id;
		}
		ValueId Emit(PATH& p, const CInst& inst)
		{
			auto& f = m_fn.ir;
			ValueId id = f.Add(inst);
			f.blocks[p.outBlock].insts.push_back(id);
			return id;
		}
		ValueId ConstId(Type t, const uint32_t* bits)
		{
			std::vector<uint32_t> k = {static_cast<uint32_t>(t), bits[0], (t == Type::V128) ? bits[1] : 0, (t == Type::V128) ? bits[2] : 0, (t == Type::V128) ? bits[3] : 0};
			auto found = m_consts.find(k);
			if(found != m_consts.end()) return found->second;
			CInst c;
			c.op = Op::Const;
			c.type = t;
			std::memcpy(c.cst, bits, (t == Type::V128) ? 16 : 4);
			ValueId id = EmitEntry(c);
			m_consts[k] = id;
			return id;
		}
		ValueId Const32(uint32_t v)
		{
			return ConstId(Type::I32, &v);
		}
		ValueId InputI32(uint32_t offset)
		{
			auto found = m_inputI32.find(offset);
			if(found != m_inputI32.end()) return found->second;
			CInst l;
			l.op = Op::LoadField;
			l.type = Type::I32;
			l.offset = offset;
			return m_inputI32[offset] = EmitEntry(l);
		}
		ValueId InputV128(uint32_t offset)
		{
			auto found = m_inputV128.find(offset);
			if(found != m_inputV128.end()) return found->second;
			CInst l;
			l.op = Op::LoadField;
			l.type = Type::V128;
			l.offset = offset;
			return m_inputV128[offset] = EmitEntry(l);
		}
		ValueId BaseLoad(uint8_t base)
		{
			if(m_baseLoad[base]) return m_baseLoad[base];
			uint32_t offset = (base == BASE_TIME) ? L.pipeTime : (base == BASE_QUOTA) ? L.quota : L.indexes[base - BASE_INDEX0];
			return m_baseLoad[base] = InputI32(offset);
		}
		ValueId Bin(PATH& p, Op op, Type t, ValueId a, ValueId b)
		{
			CInst i;
			i.op = op;
			i.type = t;
			i.a = a;
			i.b = b;
			return Emit(p, i);
		}

		ValueId Mat(PATH& p, const AV& v)
		{
			switch(v.k)
			{
			case K::CONST: return ConstId(v.type, v.c);
			case K::SYM: return v.id;
			case K::LANE:
			{
				CInst e;
				e.op = Op::MdExtract;
				e.type = Type::I32;
				e.a = v.id;
				e.imm = v.lane;
				return Emit(p, e);
			}
			case K::REL:
			{
				ValueId baseId = (v.stale >= 0) ? InputI32(static_cast<uint32_t>(v.stale)) : BaseLoad(v.base);
				int32_t add = (v.stale >= 0) ? v.delta : v.rel;
				if(add == 0) return baseId;
				return Bin(p, Op::Add, Type::I32, baseId, Const32(static_cast<uint32_t>(add)));
			}
			case K::REFCTX:
			{
				CInst c;
				c.op = Op::CtxRef;
				c.type = Type::Ref;
				return Emit(p, c);
			}
			case K::REFFIELD:
			{
				CInst c;
				c.op = Op::FieldRef;
				c.type = Type::Ref;
				c.offset = v.c[0];
				return Emit(p, c);
			}
			default: return 0;
			}
		}

		//---- the state's words ----
		AV Initial(uint32_t offset, bool& ok)
		{
			switch(L.Class(offset))
			{
			case WC::DATA:
			{
				AV a;
				a.k = K::INPUT;
				return a;
			}
			case WC::CONTROL: return AV::Const32(m_control[offset]);
			case WC::TIME:
			{
				if(m_marking) usedTimes.insert(offset);
				AV a = AV::Rel(BASE_TIME, m_timeRel[offset]);
				if(offset != L.pipeTime && a.rel == STALE_KEY) { a.stale = static_cast<int32_t>(offset); a.rel = -1; a.rlo = -(1 << 29) + 1; }
				else if(offset != L.pipeTime && a.rel == FAR_KEY) { a.stale = static_cast<int32_t>(offset); a.rel = SPEC_FUTURE + 1; a.rhi = (1 << 29); }
				return a;
			}
			case WC::INDEX: return AV::Rel(static_cast<uint8_t>(BASE_INDEX0 + L.IndexOf(offset)), 0);
			case WC::QUOTA: return AV::Rel(BASE_QUOTA, 0);
			default: ok = false; return AV();
			}
		}
		AV GetWord(PATH& p, uint32_t offset, bool& ok)
		{
			auto found = p.words.find(offset);
			if(found != p.words.end()) return found->second;
			return Initial(offset, ok);
		}
		AV ReadI32(PATH& p, uint32_t offset, bool& ok)
		{
			AV w = GetWord(p, offset, ok);
			if(w.k == K::INPUT) return AV::Sym(InputI32(offset), Type::I32);
			return w;
		}
		AV ReadV128(PATH& p, uint32_t offset, bool& ok)
		{
			AV w[4];
			bool allInput = (offset & 15) == 0, allConst = true, sameLanes = true;
			for(int l = 0; l < 4; l++)
			{
				w[l] = GetWord(p, offset + 4 * l, ok);
				if(w[l].k != K::INPUT) allInput = false;
				if(!w[l].IsConst32()) allConst = false;
				if((w[l].k != K::LANE) || (w[l].lane != l) || (w[l].id != w[0].id)) sameLanes = false;
			}
			if(!ok) return AV();
			if(allInput) return AV::Sym(InputV128(offset), Type::V128);
			if(sameLanes) return AV::Sym(w[0].id, Type::V128);
			if(allConst)
			{
				uint32_t bits[4] = {w[0].c[0], w[1].c[0], w[2].c[0], w[3].c[0]};
				return AV::Const128(bits);
			}
			uint32_t zero[4] = {};
			ValueId v = ConstId(Type::V128, zero);
			for(int l = 0; l < 4; l++)
			{
				AV e = (w[l].k == K::INPUT) ? AV::Sym(InputI32(offset + 4 * l), Type::I32) : w[l];
				CInst ins;
				ins.op = Op::MdInsert;
				ins.type = Type::V128;
				ins.a = v;
				ins.b = Mat(p, e);
				ins.imm = static_cast<uint8_t>(l);
				v = Emit(p, ins);
			}
			return AV::Sym(v, Type::V128);
		}
		bool WriteI32(PATH& p, uint32_t offset, const AV& v)
		{
			if(L.Class(offset) == WC::NONE) return false;
			p.words[offset] = v;
			return true;
		}
		bool WriteV128(PATH& p, uint32_t offset, const AV& v)
		{
			for(int l = 0; l < 4; l++)
			{
				if(L.Class(offset + 4 * l) == WC::NONE) return false;
				if(v.k == K::CONST)
					p.words[offset + 4 * l] = AV::Const32(v.c[l]);
				else
					p.words[offset + 4 * l] = AV::Lane(v.id, static_cast<uint8_t>(l));
			}
			return true;
		}

		//---- folding ----
		//Times are pipeTime-relative. A time before pipeTime is "past": its key word is STALE_KEY and the
		//function reads it (a range [rel - 2^29, rel] for folding). A pipeline reset to the constant 0 is past
		//too (pipeTime >= 1 by the guard).
		static bool ZeroTime(const AV& k, const AV& t)
		{
			return k.IsConst32() && (k.c[0] == 0) && (t.k == K::REL) && (t.base == BASE_TIME);
		}
		bool FoldCompare(Cond cond, const AV& a, const AV& b, bool& result)
		{
			if(ZeroTime(a, b) || ZeroTime(b, a))
			{
				AV x = a, y = b;
				AV& k = a.IsConst32() ? x : y;
				k = AV::Rel(BASE_TIME, -1);
				k.rlo = -(1 << 29) + 1; //[-2^29, -1]
				return FoldCompare(cond, x, y, result);
			}
			if(a.IsConst32() && b.IsConst32())
			{
				result = Compare(cond, a.c[0], b.c[0]);
				return true;
			}
			if((a.k == K::REL) && (b.k == K::REL) && (a.base == b.base))
			{
				//Relative values never cross a wrap (guards): compare as plain integers. Ranges: the result
				//must be the same over the whole range (compares are monotone: the corners decide)
				auto test = [&](int64_t x, int64_t y) {
					switch(cond)
					{
					case Cond::EQ: return x == y;
					case Cond::NE: return x != y;
					case Cond::BL: case Cond::LT: return x < y;
					case Cond::BE: case Cond::LE: return x <= y;
					case Cond::AB: case Cond::GT: return x > y;
					case Cond::AE: case Cond::GE: return x >= y;
					default: return false;
					}
				};
				bool ar = a.rlo != a.rhi, br = b.rlo != b.rhi;
				//Unsigned compares: every value must be non-negative. Ranges are (real times and 0); others are
				//pipeTime + rel with pipeTime >= SPEC_FLOOR
				bool isUnsigned = (cond == Cond::BL) || (cond == Cond::BE) || (cond == Cond::AB) || (cond == Cond::AE);
				if(isUnsigned && ((!ar && (a.rel < -SPEC_FLOOR)) || (!br && (b.rel < -SPEC_FLOOR)))) return false;
				int64_t xl = int64_t(a.rel) + a.rlo, xh = int64_t(a.rel) + a.rhi, yl = int64_t(b.rel) + b.rlo, yh = int64_t(b.rel) + b.rhi;
				if((cond == Cond::EQ) || (cond == Cond::NE))
				{
					if(!ar && !br)
						result = test(xh, yh);
					else if((xh < yl) || (yh < xl))
						result = (cond == Cond::NE);
					else
						return false;
				}
				else
				{
					result = test(xh, yh);
					if((test(xl, yl) != result) || (test(xl, yh) != result) || (test(xh, yl) != result)) return false;
				}
				if(a.stale >= 0) sensitive.push_back(static_cast<uint32_t>(a.stale));
				if(b.stale >= 0) sensitive.push_back(static_cast<uint32_t>(b.stale));
				return true;
			}
			//cycleQuota (q0 + rel) against a constant k: folded as for a quota that does not run out, which holds
			//for every q0 >= k - rel + 1 (the function's quotaMin; Run checks it)
			auto quota = [&](const AV& q, const AV& k, bool swap) {
				int64_t kv = static_cast<int32_t>(k.c[0]);
				bool isUnsigned = (cond == Cond::BL) || (cond == Cond::BE) || (cond == Cond::AB) || (cond == Cond::AE);
				if((kv < -(1 << 20)) || (kv > (1 << 20)) || (isUnsigned && (kv < 0))) return false;
				int64_t x = (int64_t(1) << 30) + q.rel, y = kv;
				if(swap) std::swap(x, y);
				switch(cond)
				{
				case Cond::EQ: result = x == y; break;
				case Cond::NE: result = x != y; break;
				case Cond::BL: case Cond::LT: result = x < y; break;
				case Cond::BE: case Cond::LE: result = x <= y; break;
				case Cond::AB: case Cond::GT: result = x > y; break;
				case Cond::AE: case Cond::GE: result = x >= y; break;
				default: return false;
				}
				m_fn.quotaMin = std::max<int64_t>(m_fn.quotaMin, kv - q.rel + 1);
				return true;
			};
			if((a.k == K::REL) && (a.base == BASE_QUOTA) && b.IsConst32()) return quota(a, b, false);
			if((b.k == K::REL) && (b.base == BASE_QUOTA) && a.IsConst32()) return quota(b, a, true);
			return false;
		}

		bool FoldInt(const CInst& i, const AV& a, const AV& b, const AV& c, AV& r)
		{
			if(i.type != Type::I32) return false;
			//Relative values
			if(a.k == K::REL)
			{
				if(((i.op == Op::Add) || (i.op == Op::Sub)) && b.IsConst32())
				{
					int32_t d = static_cast<int32_t>(b.c[0]);
					if(i.op == Op::Sub) d = -d;
					r = a;
					r.rel += d;
					r.delta += d;
					return true;
				}
				if((i.op == Op::Add) && (b.k == K::REL)) return false;
				if((i.op == Op::Sub) && (b.k == K::REL) && (b.base == a.base) && (a.stale < 0) && (b.stale < 0))
				{
					r = AV::Const32(static_cast<uint32_t>(a.rel - b.rel));
					return true;
				}
				if((i.op == Op::And) && b.IsConst32() && (a.base >= BASE_INDEX0) && (a.base < BASE_QUOTA) && (b.c[0] <= 0xFF) && (((b.c[0] + 1) & b.c[0]) == 0))
				{
					r = AV::Const32((m_indexLow[a.base - BASE_INDEX0] + static_cast<uint32_t>(a.rel)) & b.c[0]);
					return true;
				}
				if(i.op == Op::Cmp)
				{
					bool res;
					if(!FoldCompare(i.cond, a, b, res)) return false;
					r = AV::Const32(res ? 1 : 0);
					return true;
				}
				return false;
			}
			if((b.k == K::REL) && a.IsConst32() && (i.op == Op::Add))
			{
				r = b;
				r.rel += static_cast<int32_t>(a.c[0]);
				r.delta += static_cast<int32_t>(a.c[0]);
				return true;
			}
			if((i.op == Op::Cmp) && (b.k == K::REL))
			{
				bool res;
				if(!FoldCompare(i.cond, a, b, res)) return false;
				r = AV::Const32(res ? 1 : 0);
				return true;
			}
			if(i.op == Op::Select)
			{
				if(b.IsConst32() && c.IsConst32() && (b.c[0] == c.c[0]))
				{
					r = b;
					return true;
				}
				if(a.IsConst32())
				{
					r = a.c[0] ? b : c;
					return true;
				}
				return false;
			}
			if(!a.IsConst32()) return false;
			if((i.op != Op::Not) && !b.IsConst32()) return false;
			uint32_t x = a.c[0], y = b.c[0], v = 0;
			switch(i.op)
			{
			case Op::Add: v = x + y; break;
			case Op::Sub: v = x - y; break;
			case Op::And: v = x & y; break;
			case Op::Or: v = x | y; break;
			case Op::Xor: v = x ^ y; break;
			case Op::Not: v = ~x; break;
			case Op::Shl: v = x << (y & 31); break;
			case Op::Srl: v = x >> (y & 31); break;
			case Op::Sra: v = static_cast<uint32_t>(static_cast<int32_t>(x) >> (y & 31)); break;
			case Op::Mul: v = x * y; break;
			case Op::Cmp: v = Compare(i.cond, x, y) ? 1 : 0; break;
			default: return false;
			}
			r = AV::Const32(v);
			return true;
		}

		bool FoldVector(const CInst& i, const AV& a, const AV& b, AV& r)
		{
			uint32_t v[4];
			auto ca = [&]() { return (a.k == K::CONST) && (a.type == Type::V128); };
			auto cb = [&]() { return (b.k == K::CONST) && (b.type == Type::V128); };
			switch(i.op)
			{
			case Op::MdExpandW:
				if(!a.IsConst32()) return false;
				for(int l = 0; l < 4; l++) v[l] = a.c[0];
				break;
			case Op::MdExpandLane:
				if(!ca()) return false;
				for(int l = 0; l < 4; l++) v[l] = a.c[i.imm & 3];
				break;
			case Op::MdAnd:
			case Op::MdOr:
			case Op::MdXor:
			case Op::MdAddW:
			case Op::MdSubW:
			case Op::MdMovMasked:
				if(!ca() || !cb()) return false;
				for(int l = 0; l < 4; l++)
				{
					uint32_t x = a.c[l], y = b.c[l];
					switch(i.op)
					{
					case Op::MdAnd: v[l] = x & y; break;
					case Op::MdOr: v[l] = x | y; break;
					case Op::MdXor: v[l] = x ^ y; break;
					case Op::MdAddW: v[l] = x + y; break;
					case Op::MdSubW: v[l] = x - y; break;
					default: v[l] = (i.mask & (1 << l)) ? y : x; break;
					}
				}
				break;
			case Op::MdNot:
				if(!ca()) return false;
				for(int l = 0; l < 4; l++) v[l] = ~a.c[l];
				break;
			case Op::MdExtract:
				if(!ca()) return false;
				r = AV::Const32(a.c[i.imm & 3]);
				return true;
			case Op::MdInsert:
				if(!ca() || !b.IsConst32()) return false;
				std::memcpy(v, a.c, 16);
				v[i.imm & 3] = b.c[0];
				break;
			default: return false;
			}
			r = AV::Const128(v);
			return true;
		}

		//---- running ----
		AV& Env(PATH& p, ValueId id)
		{
			return p.env[id];
		}

		bool Unsupported(const CFunction& raw, std::string& why)
		{
			for(const auto& b : raw.blocks)
				for(ValueId id : b.insts)
					switch(raw.insts[id].op)
					{
					case Op::Call: why = "call"; return true;
					case Op::Bail: why = "bail"; return true;
					case Op::Phi: why = "phi"; return true;
					case Op::GuestLoad:
					case Op::GuestStore: why = "guest memory"; return true;
					default: break;
					}
			return false;
		}

		//The path's end: its state written back, the leaf's index left in the scratch word
		void EndLeaf(PATH& p, bool continues)
		{
			auto& f = m_fn.ir;
			uint32_t index = static_cast<uint32_t>(m_fn.leaves.size());
			SPEC_LEAF leaf;
			leaf.continues = continues;
			leaf.nextPc = p.pc;
			leaf.blocks = p.blocks;
			uint32_t leafWord = offsetof(CMIPS, m_vuStallPending);
			std::map<uint32_t, AV> out = p.words;
			out[leafWord] = AV::Const32(index);
			for(auto it = out.begin(); it != out.end(); ++it)
			{
				uint32_t offset = it->first;
				const AV& v = it->second;
				if(v.k == K::INPUT) continue;
				//A whole vector field from one value: one store
				if(((offset & 15) == 0) && (v.k == K::LANE) && (v.lane == 0))
				{
					bool whole = true;
					for(int l = 1; l < 4; l++)
					{
						auto n = out.find(offset + 4 * l);
						if((n == out.end()) || (n->second.k != K::LANE) || (n->second.id != v.id) || (n->second.lane != l)) whole = false;
					}
					if(whole)
					{
						auto in = m_inputV128.find(offset);
						bool same = (in != m_inputV128.end()) && (in->second == v.id);
						if(!same)
						{
							CInst s;
							s.op = Op::StoreField;
							s.type = Type::V128;
							s.offset = offset;
							s.a = v.id;
							Emit(p, s);
						}
						std::advance(it, 3);
						continue;
					}
				}
				if(v.k == K::LANE)
				{
					auto in = m_inputV128.find(offset & ~15U);
					if((in != m_inputV128.end()) && (in->second == v.id) && (v.lane == ((offset & 15) / 4))) continue;
				}
				if(v.k == K::SYM)
				{
					auto in = m_inputI32.find(offset);
					if((in != m_inputI32.end()) && (in->second == v.id)) continue;
				}
				if((v.k == K::REL) && (v.stale == static_cast<int32_t>(offset)) && (v.delta == 0)) continue;
				CInst s;
				s.op = Op::StoreField;
				s.type = Type::I32;
				s.offset = offset;
				s.a = Mat(p, v);
				Emit(p, s);
			}
			CInst r;
			r.op = Op::Return;
			Emit(p, r);
			m_marking = false; //the next key reads every word: not a use
			//The key after it
			bool ok = true;
			AV pt = GetWord(p, L.pipeTime, ok);
			leaf.unknown = "pipeTime not relative";
			if((pt.k == K::REL) && (pt.base == BASE_TIME) && (pt.stale < 0))
			{
				leaf.timeAdvance = pt.rel;
				std::vector<uint32_t> key;
				key.push_back(p.pc);
				bool known = true;
				for(uint32_t o : L.control)
				{
					AV w = GetWord(p, o, ok);
					if(!w.IsConst32() && known) { known = false; char t[64]; std::snprintf(t, sizeof(t), "control %u kind %d", o, static_cast<int>(w.k)); leaf.unknown = t; }
					key.push_back(w.c[0]);
				}
				for(uint32_t o : L.times)
				{
					AV w = GetWord(p, o, ok);
					auto unknown = [&](const char* why) {
						if(known) leaf.unknown = why;
						known = false;
						key.push_back(0);
					};
					if(w.IsConst32() && (w.c[0] == 0))
					{
						key.push_back(static_cast<uint32_t>(STALE_KEY)); //a reset pipeline: past (pipeTime >= SPEC_FLOOR)
						continue;
					}
					if((w.k != K::REL) || (w.base != BASE_TIME))
					{
						char t[64];
						std::snprintf(t, sizeof(t), "time %u kind %d", o, static_cast<int>(w.k));
						if(known) leaf.unknown = t;
						known = false;
						key.push_back(0);
						continue;
					}
					int32_t rel = w.rel - pt.rel;
					if(w.rlo != w.rhi)
					{
						int64_t lo = int64_t(rel) + w.rlo, hi = int64_t(rel) + w.rhi;
						if(hi < 0)
							key.push_back(static_cast<uint32_t>(STALE_KEY));
						else if(lo > SPEC_FUTURE)
							key.push_back(static_cast<uint32_t>(FAR_KEY));
						else
							unknown("a time range came near");
						continue;
					}
					if(rel > SPEC_FUTURE)
						key.push_back(static_cast<uint32_t>(FAR_KEY)); //exactly pipeTime + rel: a real far time
					else if(rel >= 0)
						key.push_back(static_cast<uint32_t>(rel));
					else if(w.rel >= -SPEC_FLOOR)
						key.push_back(static_cast<uint32_t>(STALE_KEY)); //now + rel >= 0: a real past time
					else
						unknown("a time below the floor");
				}
				leaf.hasNextKey = known && ok;
				if(leaf.hasNextKey) leaf.unknown.clear();
				if(leaf.hasNextKey) leaf.nextKey = std::move(key);
			}
			m_marking = true;
			m_fn.blocksMax = std::max(m_fn.blocksMax, p.blocks);
			m_fn.leaves.push_back(std::move(leaf));
			(void)f;
		}

		//Forks on a value that is a select of two constants (made here): false when it is not one
		bool ForkOnSelect(PATH& p, uint32_t offset, std::vector<PATH>& work)
		{
			bool ok = true;
			AV v = GetWord(p, offset, ok);
			if(v.k != K::SYM) return false;
			const CInst& s = m_fn.ir.insts[v.id];
			if((s.op != Op::Select) || (m_fn.ir.insts[s.b].op != Op::Const) || (m_fn.ir.insts[s.c].op != Op::Const)) return false;
			uint32_t yes = m_fn.ir.insts[s.b].cst[0], no = m_fn.ir.insts[s.c].cst[0];
			auto& f = m_fn.ir;
			uint32_t taken = static_cast<uint32_t>(f.blocks.size());
			f.blocks.resize(f.blocks.size() + 2);
			CInst j;
			j.op = Op::CondJmp;
			j.cond = Cond::NE;
			j.a = s.a;
			j.b = Const32(0);
			j.target = taken;
			j.next = taken + 1;
			Emit(p, j);
			PATH other = p;
			p.outBlock = taken;
			p.words[offset] = AV::Const32(yes);
			other.outBlock = taken + 1;
			other.words[offset] = AV::Const32(no);
			work.push_back(std::move(other));
			return true;
		}

		//Runs a path to its end: a leaf, or forks pushed on the work list
		bool RunPath(PATH& p, std::vector<PATH>& work)
		{
			auto& f = m_fn.ir;
			while(true)
			{
				if(!p.raw)
				{
					//At a VU block's start
					if((p.blocks > 0) && (p.pc == m_start))
					{
						EndLeaf(p, true);
						return true;
					}
					bool again = std::find(p.visited.begin(), p.visited.end(), p.pc) != p.visited.end();
					p.visited.push_back(p.pc);
					const CFunction* raw = ((p.blocks >= SPEC_MAX_BLOCKS) || again) ? nullptr : m_lookup(p.pc);
					std::string why;
					if(!raw || Unsupported(*raw, why))
					{
						if(p.blocks == 0)
						{
							m_fn.error = raw ? why : "start block not captured";
							return false;
						}
						EndLeaf(p, false);
						return true;
					}
					p.raw = raw;
					p.env.assign(raw->insts.size(), AV());
					p.rawBlock = 0;
					p.rawPos = 0;
				}
				const CFunction& raw = *p.raw;
				const auto& insts = raw.blocks[p.rawBlock].insts;
				if(p.rawPos >= insts.size())
				{
					m_fn.error = "raw block without terminator";
					return false;
				}
				ValueId rid = insts[p.rawPos++];
				const CInst& i = raw.insts[rid];
				bool ok = true;
				auto arg = [&](ValueId v) -> AV { return v ? p.env[v] : AV(); };
				AV a = arg(i.a), b = arg(i.b), c = arg(i.c);
				AV r;
				switch(i.op)
				{
				case Op::Nop: break;
				case Op::Const:
					if(i.type == Type::V128)
						r = AV::Const128(i.cst);
					else if(i.type == Type::I32)
						r = AV::Const32(i.cst[0]);
					else
					{
						CInst k = i;
						r = AV::Sym(Emit(p, k), i.type);
					}
					break;
				case Op::CtxRef: r.k = K::REFCTX; r.type = Type::Ref; break;
				case Op::FieldRef: r.k = K::REFFIELD; r.type = Type::Ref; r.c[0] = i.offset; break;
				case Op::LoadPtrField:
				{
					CInst k;
					k.op = Op::LoadPtrField;
					k.type = Type::Ref;
					k.offset = i.offset;
					auto found = m_inputI32.find(0x80000000U | i.offset);
					ValueId id = (found != m_inputI32.end()) ? found->second : (m_inputI32[0x80000000U | i.offset] = EmitEntry(k));
					r = AV::Sym(id, Type::Ref);
					break;
				}
				case Op::LoadField:
					r = (i.type == Type::V128) ? ReadV128(p, i.offset, ok) : ReadI32(p, i.offset, ok);
					if((i.type != Type::V128) && (i.type != Type::I32)) ok = false;
					break;
				case Op::StoreField:
					ok = (i.type == Type::V128) ? WriteV128(p, i.offset, a.k == K::CONST ? a : AV::Sym(Mat(p, a), Type::V128)) : WriteI32(p, i.offset, a);
					break;
				case Op::AddRef:
					if((a.k == K::REFFIELD) && b.IsConst32())
					{
						r = a;
						r.c[0] += b.c[0];
					}
					else if(a.k == K::SYM)
						r = AV::Sym(Bin(p, Op::AddRef, Type::Ref, a.id, Mat(p, b)), Type::Ref);
					else
						ok = false;
					break;
				case Op::LoadRef:
				case Op::StoreRef:
				{
					bool store = i.op == Op::StoreRef;
					if(a.k == K::REFFIELD)
					{
						AV idx = i.b ? b : AV::Const32(0);
						if(!idx.IsConst32())
						{
							{ char t[160]; std::snprintf(t, sizeof(t), "field access at a variable index (pc %04X, raw v%u, base %X, index kind %d base %d rel %d src v%u %s)", p.pc, static_cast<unsigned>(rid), a.c[0], static_cast<int>(idx.k), idx.base, idx.rel, static_cast<unsigned>(i.b), OpName(raw.insts[i.b].op)); m_fn.error = t; }
							return false;
						}
						uint32_t offset = a.c[0] + idx.c[0] * i.scale;
						if(store)
							ok = (i.type == Type::V128) ? WriteV128(p, offset, c.k == K::CONST ? c : AV::Sym(Mat(p, c), Type::V128)) : WriteI32(p, offset, c);
						else
							r = (i.type == Type::V128) ? ReadV128(p, offset, ok) : ReadI32(p, offset, ok);
					}
					else if(a.k == K::SYM)
					{
						CInst k = i;
						k.a = a.id;
						k.b = i.b ? Mat(p, b) : 0;
						k.c = store ? Mat(p, c) : 0;
						ValueId id = Emit(p, k);
						if(!store) r = AV::Sym(id, i.type);
					}
					else
						ok = false;
					break;
				}
				case Op::LoadRefMasked:
				case Op::StoreRefMasked:
				{
					if(a.k != K::SYM)
					{
						m_fn.error = "masked field access";
						return false;
					}
					CInst k = i;
					k.a = a.id;
					k.b = Mat(p, b);
					k.c = Mat(p, c);
					ValueId id = Emit(p, k);
					if(i.op == Op::LoadRefMasked) r = AV::Sym(id, i.type);
					break;
				}
				case Op::Jmp:
					p.rawBlock = i.target;
					p.rawPos = 0;
					continue;
				case Op::CondJmp:
				{
					bool res;
					if(FoldCompare(i.cond, a, b, res))
					{
						p.rawBlock = res ? i.target : i.next;
						p.rawPos = 0;
						continue;
					}
					uint32_t taken = static_cast<uint32_t>(f.blocks.size());
					f.blocks.resize(f.blocks.size() + 2);
					CInst j;
					j.op = Op::CondJmp;
					j.cond = i.cond;
					j.a = Mat(p, a);
					j.b = Mat(p, b);
					j.target = taken;
					j.next = taken + 1;
					Emit(p, j);
					PATH other = p;
					other.outBlock = taken + 1;
					other.rawBlock = i.next;
					other.rawPos = 0;
					work.push_back(std::move(other));
					p.outBlock = taken;
					p.rawBlock = i.target;
					p.rawPos = 0;
					continue;
				}
				case Op::Return:
				case Op::ExitDyn:
				{
					//The VU block is done: where next
					p.raw = nullptr;
					p.blocks++;
					if(ForkOnSelect(p, offsetof(MIPSSTATE, nDelayedJumpAddr), work)) {}
					if(ForkOnSelect(p, offsetof(MIPSSTATE, nPC), work)) {}
					AV exc = GetWord(p, offsetof(MIPSSTATE, nHasException), ok);
					AV pc = GetWord(p, offsetof(MIPSSTATE, nPC), ok);
					AV delayed = GetWord(p, offsetof(MIPSSTATE, nDelayedJumpAddr), ok);
					if(!exc.IsConst32() || !pc.IsConst32() || !delayed.IsConst32())
					{
						//Not known: the path ends here (the executor goes on from the state)
						p.pc = pc.IsConst32() ? pc.c[0] : ~0U;
						EndLeaf(p, false);
						return true;
					}
					p.pc = pc.c[0] & 0x3FFF;
					if(exc.c[0] != 0)
					{
						EndLeaf(p, false);
						return true;
					}
					continue;
				}
				case Op::Bail:
				case Op::Call:
				case Op::Phi:
					m_fn.error = "unexpected op";
					return false;
				default:
				{
					if(i.type == Type::V128 || ((i.op >= Op::MdAddW) && (i.op <= Op::MdInsert)))
					{
						if(FoldVector(i, a, b, r)) break;
					}
					else if(FoldInt(i, a, b, c, r))
						break;
					CInst k = i;
					k.a = i.a ? Mat(p, a) : 0;
					k.b = i.b ? Mat(p, b) : 0;
					k.c = i.c ? Mat(p, c) : 0;
					for(auto& arg : k.args) arg = Mat(p, p.env[arg]);
					r = AV::Sym(Emit(p, k), i.type);
					break;
				}
				}
				if(!ok)
				{
					if(m_fn.error.empty()) m_fn.error = std::string("unsupported field or op ") + OpName(i.op);
					return false;
				}
				p.env[rid] = r;
			}
		}
	};
}

SPEC_FUNCTION* CSpecializer::Get(uint32_t start, const std::vector<uint32_t>& key)
{
	auto& slot = m_impl->cache[{start, key}];
	if(slot) return slot.get();
	slot = std::make_unique<SPEC_FUNCTION>();
	SPEC_FUNCTION& fn = *slot;
	fn.start = start;
	fn.key = key;
	auto masked = [&](const std::vector<uint8_t>& used) {
		std::vector<uint32_t> k = key;
		for(size_t n = 0; n < k.size(); n++)
			if((n >= used.size()) || !used[n]) k[n] = 0xFFFFFFFEU;
		return k;
	};
	//A function made for a key differing only in words it does not read
	for(const auto& used : m_impl->masks[start])
	{
		auto found = m_impl->bodies.find({start, masked(used)});
		if(found == m_impl->bodies.end()) continue;
		SPEC_FUNCTION* body = found->second;
		fn.ok = true;
		fn.body = body;
		fn.used = body->used;
		fn.quotaMin = body->quotaMin;
		fn.blocksMax = body->blocksMax;
		fn.leaves = body->leaves;
		for(auto& leaf : fn.leaves)
		{
			leaf.hasNextKey = false;
			leaf.next = nullptr;
			leaf.unknown = "alias";
		}
		m_impl->sensitive[&fn] = m_impl->sensitive[body];
		stats.aliases++;
		return &fn;
	}
	CBuilder builder(Layout(), m_impl->lookup, start, key, fn);
	fn.ok = builder.Build();
	if(fn.ok)
	{
		stats.functions++;
		stats.outInsts += fn.ir.insts.size();
		std::sort(builder.sensitive.begin(), builder.sensitive.end());
		builder.sensitive.erase(std::unique(builder.sensitive.begin(), builder.sensitive.end()), builder.sensitive.end());
		m_impl->sensitive[&fn] = builder.sensitive;
		const auto& L = Layout();
		fn.used.assign(key.size(), 1);
		for(size_t n = 0; n < L.times.size(); n++)
		{
			size_t position = 1 + L.control.size() + n;
			if((position < fn.used.size()) && !builder.usedTimes.count(L.times[n])) fn.used[position] = 0;
		}
		m_impl->masks[start].insert(fn.used);
		m_impl->bodies[{start, masked(fn.used)}] = &fn;
		if(dumpNext)
		{
			dumpNext = false;
			if(FILE* file = std::fopen("vurec_spec_dump.txt", "w"))
			{
				std::fputs(Dump(fn.ir).c_str(), file);
				std::fclose(file);
			}
		}
	}
	else
	{
		stats.failed++;
		m_impl->errors[fn.error]++;
		fn.ir = CFunction();
	}
	return &fn;
}

uint32_t CSpecializer::Run(CMIPS& context, uint32_t maxRuns, const std::function<bool(SPEC_FUNCTION&, CMIPS&)>& run)
{
	lastBlocks = 0;
	std::vector<uint32_t> key;
	std::string why;
	if(!ComputeKey(context, key, &why))
	{
		stats.guardFails++;
		m_impl->errors["guard: " + why]++;
		return 0;
	}
	uint32_t start = context.m_State.nPC & 0x3FFF;
	SPEC_FUNCTION* fn = Get(start, key);
	uint32_t runs = 0;
	uint32_t startTime = context.m_State.pipeTime;
	while(fn && fn->ok && (runs < maxRuns))
	{
		uint32_t now = context.m_State.pipeTime;
		if(!InBand(now) || (now - startTime > (1U << 20))) break;
		bool stale = true;
		for(uint32_t w : m_impl->sensitive[fn])
			if(!StaleOk(Word(context, w), now) && !FarOk(Word(context, w), now)) stale = false;
		if(!stale)
		{
			stats.guardFails++;
			break;
		}
		{
			int64_t q0 = static_cast<int32_t>(context.m_State.cycleQuota);
			if((q0 < fn->quotaMin) || (q0 > (int64_t(1) << 30)))
			{
				stats.quotaStops++;
				break;
			}
		}
		if(!run(*fn, context)) break;
		runs++;
		stats.runs++;
		uint32_t leafIndex = Word(context, SpecLeafOffset());
		if(leafIndex >= fn->leaves.size()) break;
		SPEC_LEAF& leaf = fn->leaves[leafIndex];
		lastBlocks += leaf.blocks;
		if(!leaf.continues)
		{
			stats.leavesStop++;
			break;
		}
		stats.leavesContinue++;
		if(leaf.hasNextKey)
		{
			if(!leaf.next) leaf.next = Get(start, leaf.nextKey);
			fn = leaf.next;
		}
		else
		{
			stats.keyLookups++;
			m_impl->errors["next key: " + leaf.unknown]++;
			if(!ComputeKey(context, key)) break;
			fn = Get(start, key);
		}
	}
	return runs;
}

std::string CSpecializer::Summary() const
{
	std::ostringstream out;
	out << "vurec spec: " << stats.functions << " functions (" << stats.failed << " keys failed), " << stats.runs << " runs, leaves "
	    << stats.leavesContinue << " continuing / " << stats.leavesStop << " stopping, " << stats.keyLookups << " key lookups, "
	    << stats.guardFails << " guard fails, " << stats.quotaStops << " quota stops, " << stats.aliases << " aliases, " << stats.outInsts << " IR made\n";
	for(const auto& [why, n] : m_impl->errors) out << "  failed (" << n << "): " << why << "\n";
	//Which key words vary
	{
		const auto& L = Layout();
		std::vector<std::string> names = {"pc"};
		for(uint32_t o : L.control) names.push_back("c" + std::to_string(o));
		for(uint32_t o : L.times) names.push_back("t" + std::to_string(o));
		std::vector<std::set<uint32_t>> values(names.size());
		for(const auto& [k, fn] : m_impl->cache)
			for(size_t n = 0; n < k.second.size() && n < values.size(); n++) values[n].insert(k.second[n]);
		out << "  key words that vary (distinct values):";
		for(size_t n = 0; n < values.size(); n++)
			if(values[n].size() > 1) out << " " << names[n] << "=" << values[n].size();
		out << "\n";
	}
	return out.str();
}
