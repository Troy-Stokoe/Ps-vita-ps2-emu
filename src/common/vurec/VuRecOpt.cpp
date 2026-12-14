// VuRec optimization passes (docs/VU_RECOMPILER.md). Each keeps the function's results exactly the
// same; the verification harness checks the optimized function against the existing JIT.
#include "VuRecOpt.h"
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <map>
#include <functional>
#include <sstream>
#include <tuple>
#include "MIPS.h"
#include <set>
#include <vector>

using namespace VuRec;

namespace
{
	//4-byte context words as bits (dead store analysis: a set per block, copied and compared often;
	//std::set's nodes made it slow on the Vita)
	class WORD_SET
	{
	public:
		void insert(uint32_t w)
		{
			size_t i = w / 4;
			if(i / 64 >= m_bits.size()) m_bits.resize(i / 64 + 1, 0);
			m_bits[i / 64] |= 1ULL << (i % 64);
		}
		void erase(uint32_t w)
		{
			size_t i = w / 4;
			if(i / 64 < m_bits.size()) m_bits[i / 64] &= ~(1ULL << (i % 64));
		}
		size_t count(uint32_t w) const
		{
			size_t i = w / 4;
			return (i / 64 < m_bits.size()) ? ((m_bits[i / 64] >> (i % 64)) & 1) : 0;
		}
		void clear()
		{
			std::fill(m_bits.begin(), m_bits.end(), 0);
		}
		bool empty() const
		{
			for(uint64_t b : m_bits)
				if(b) return false;
			return true;
		}
		bool operator==(const WORD_SET& other) const
		{
			size_t n = std::max(m_bits.size(), other.m_bits.size());
			for(size_t i = 0; i < n; i++)
				if(Word(i) != other.Word(i)) return false;
			return true;
		}
		bool operator!=(const WORD_SET& other) const
		{
			return !(*this == other);
		}
		WORD_SET& operator&=(const WORD_SET& other)
		{
			for(size_t i = 0; i < m_bits.size(); i++) m_bits[i] &= other.Word(i);
			return *this;
		}
		//this \ other
		void Subtract(const WORD_SET& other)
		{
			for(size_t i = 0; i < m_bits.size(); i++) m_bits[i] &= ~other.Word(i);
		}
		template <typename F>
		void RemoveIf(F&& remove)
		{
			for(size_t i = 0; i < m_bits.size(); i++)
				for(uint64_t bits = m_bits[i]; bits; bits &= bits - 1)
				{
					uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(bits));
					if(remove(static_cast<uint32_t>((i * 64 + bit) * 4))) m_bits[i] &= ~(1ULL << bit);
				}
		}

	private:
		uint64_t Word(size_t i) const
		{
			return (i < m_bits.size()) ? m_bits[i] : 0;
		}
		std::vector<uint64_t> m_bits;
	};

	bool IsPure(Op op)
	{
		switch(op)
		{
		case Op::StoreField:
		case Op::StoreRef:
		case Op::StoreRefMasked:
		case Op::Call:
		case Op::GuestLoad:
		case Op::GuestStore:
		case Op::Jmp:
		case Op::CondJmp:
		case Op::ExitDyn:
		case Op::Return:
		case Op::Bail:
		case Op::Nop:
			return false;
		default:
			return true;
		}
	}

	//Values that are byte ranges of the context: what a reference points into
	enum class RefKind
	{
		Unknown, //anything (a pointer loaded from a field: VU memory, never the context)
		Context, //&context[offset] (+ variable index)
		Other,   //a pointer loaded from the context (VU memory): never aliases context fields
	};

	struct REF_INFO
	{
		RefKind kind = RefKind::Unknown;
		uint32_t offset = 0;
	};

	class COptimizer
	{
	public:
		explicit COptimizer(CFunction& f)
		    : m_f(f)
		    , m_replace(f.insts.size())
		{
			for(ValueId id = 0; id < m_replace.size(); id++) m_replace[id] = id;
		}

		void Run(OPT_STATS& stats)
		{
			if(g_promoteFields && !std::getenv("VUREC_NOPROMOTE")) PromoteFields(stats);
			Rewrite();
			PassMark("promote");
			for(int pass = 0; pass < 3; pass++)
			{
				ForwardFieldsGlobal(stats);
				Rewrite();
				PassMark("forward");
				for(auto& block : m_f.blocks) Fold(block, stats);
				Rewrite();
				PassMark("fold");
				Cse(stats);
				Rewrite();
				PassMark("cse");
				if(pass == 0)
				{
					if(g_splitSticky) SplitSticky(stats);
					Rewrite();
				}
			}
			DeadStoresGlobal(stats);
			PassMark("deadstores");
			if(SinkStores(stats)) DeadStoresGlobal(stats);
			PassMark("sink");
			DeadCode(stats);
			PassMark("deadcode");
			if(m_guardOffset) stats.guards++;
			InsertGuard();
		}

	private:
		ValueId Resolve(ValueId id) const
		{
			while(m_replace[id] != id) id = m_replace[id];
			return id;
		}

		void Replace(ValueId from, ValueId to)
		{
			m_replace[from] = Resolve(to);
		}

		void Rewrite()
		{
			for(auto& inst : m_f.insts)
			{
				inst.a = Resolve(inst.a);
				inst.b = Resolve(inst.b);
				inst.c = Resolve(inst.c);
				for(auto& arg : inst.args) arg = Resolve(arg);
			}
		}

		REF_INFO RefOf(ValueId id) const
		{
			const auto& inst = m_f.insts[id];
			REF_INFO info;
			if(inst.op == Op::FieldRef)
			{
				info.kind = RefKind::Context;
				info.offset = inst.offset;
			}
			else if(inst.op == Op::AddRef)
			{
				auto base = RefOf(inst.a);
				if(base.kind == RefKind::Context) info.kind = RefKind::Context, info.offset = base.offset;
				else info.kind = base.kind;
			}
			else if(inst.op == Op::LoadPtrField)
			{
				info.kind = RefKind::Other;
			}
			return info;
		}

		//The context bytes [lo, hi) a LoadRef/StoreRef(Masked) can touch, when its reference is a
		//context field plus an index bounded by an 'and' with a constant (the flag rings: index & 7)
		bool ContextRange(const CInst& access, uint32_t& lo, uint32_t& hi) const
		{
			const auto& base = m_f.insts[access.a];
			if(base.op != Op::FieldRef) return false;
			uint32_t size = (access.type == Type::V128) ? 16 : 4;
			uint32_t scale = ((access.op == Op::LoadRef) || (access.op == Op::StoreRef)) ? access.scale : 1;
			uint32_t maxIndex = 0;
			if(access.b)
			{
				if(!MaxValue(access.b, maxIndex)) return false;
				if(maxIndex > 0x10000) return false;
			}
			lo = base.offset;
			hi = base.offset + maxIndex * scale + size;
			return true;
		}

		//The flag pipelines' ring indices: every writer stores (index + 1) & 7 (MIPS.h FLAG_PIPELINE),
		//so a loaded index is 0..7
		static bool IsRingIndexField(uint32_t offset)
		{
			return (offset == offsetof(MIPSSTATE, pipeMac.index)) || (offset == offsetof(MIPSSTATE, pipeSticky.index)) ||
			       (offset == offsetof(MIPSSTATE, pipeClip.index));
		}

		static constexpr uint32_t RING_MASK = FLAG_PIPELINE_SLOTS - 1;

		//An upper bound of an I32 value, when one is known
		bool MaxValue(ValueId id, uint32_t& max, int depth = 0) const
		{
			if(IsConst(id, max)) return true;
			if(depth > 8) return false;
			const auto& inst = m_f.insts[id];
			if(inst.op == Op::And)
			{
				uint32_t ma = 0, mb = 0;
				bool ka = MaxValue(inst.a, ma, depth + 1), kb = MaxValue(inst.b, mb, depth + 1);
				if(ka && kb) max = std::min(ma, mb);
				else if(ka) max = ma;
				else if(kb) max = mb;
				else return false;
				return true;
			}
			if((inst.op == Op::LoadField) && (inst.type == Type::I32) && IsRingIndexField(inst.offset))
			{
				max = RING_MASK;
				return true;
			}
			//The integer branch delay's register (CVuBasicBlock): a VI register number, 0 to 15
			if((inst.op == Op::LoadField) && (inst.type == Type::I32) && (inst.offset == offsetof(MIPSSTATE, savedNextBlockIntRegIdx)))
			{
				max = 15;
				return true;
			}
			if(inst.op == Op::Phi)
			{
				max = 0;
				for(ValueId arg : inst.args)
				{
					uint32_t m = 0;
					if((Resolve(arg) == id) || !MaxValue(Resolve(arg), m, depth + 1)) return false;
					max = std::max(max, m);
				}
				return !inst.args.empty();
			}
			return false;
		}

		//A flag ring slot index as (x + c) & 7 of some base value x
		bool RingSlot(ValueId index, ValueId& x, uint32_t& c) const
		{
			index = Resolve(index);
			const auto& inst = m_f.insts[index];
			uint32_t mask = 0, max = 0;
			ValueId p = 0;
			if((inst.op == Op::And) && IsConst(inst.b, mask)) p = inst.a;
			else if((inst.op == Op::And) && IsConst(inst.a, mask)) p = inst.b;
			if(p && (mask == RING_MASK))
			{
				p = Resolve(p);
				const auto& add = m_f.insts[p];
				uint32_t k = 0;
				if((add.op == Op::Add) && IsConst(add.b, k))
				{
					x = Resolve(add.a);
					c = k & RING_MASK;
				}
				else
				{
					x = p;
					c = 0;
				}
				return true;
			}
			if(MaxValue(index, max) && (max <= RING_MASK))
			{
				x = index;
				c = 0;
				return true;
			}
			return false;
		}

		//A 32-bit ring access (context field + slot * 4): (field offset, x, c)
		typedef std::tuple<uint32_t, ValueId, uint32_t> RING_KEY;

		bool RingKey(const CInst& access, RING_KEY& key) const
		{
			if((access.type != Type::I32) || !access.b || (access.scale != 4)) return false;
			if((access.op != Op::LoadRef) && (access.op != Op::StoreRef)) return false;
			const auto& base = m_f.insts[Resolve(access.a)];
			if(base.op != Op::FieldRef) return false;
			ValueId x = 0;
			uint32_t c = 0;
			if(!RingSlot(access.b, x, c)) return false;
			key = RING_KEY(base.offset, x, c);
			return true;
		}

		static constexpr uint32_t RING_BYTES = FLAG_PIPELINE_SLOTS * 4;

		bool IsConstV(ValueId id, uint32_t (&value)[4]) const
		{
			const auto& inst = m_f.insts[id];
			if((inst.op != Op::Const) || (inst.type != Type::V128)) return false;
			std::memcpy(value, inst.cst, 16);
			return true;
		}

		bool IsConst(ValueId id, uint32_t& value) const
		{
			const auto& inst = m_f.insts[id];
			if((inst.op != Op::Const) || (inst.type != Type::I32)) return false;
			value = inst.cst[0];
			return true;
		}

		ValueId MakeConst(CBlock& block, size_t position, uint32_t value)
		{
			CInst inst;
			inst.op = Op::Const;
			inst.type = Type::I32;
			inst.cst[0] = value;
			ValueId id = m_f.Add(inst);
			m_replace.push_back(id);
			block.insts.insert(block.insts.begin() + position, id);
			return id;
		}

		//Known contents of context fields within a block: offset -> (value, 4 or 16 bytes)
		struct KNOWN
		{
			ValueId value;
			uint32_t size;
		};

		typedef std::map<uint32_t, KNOWN> KNOWN_MAP;

		//(the fields known never overlap, and are at most 16 bytes: only those starting less than 16
		//bytes before 'offset' can overlap it)
		static void EraseOverlapping(KNOWN_MAP& known, uint32_t offset, uint32_t size)
		{
			auto it = known.lower_bound((offset >= 15) ? (offset - 15) : 0);
			while((it != known.end()) && (it->first < offset + size))
				it = (offset < it->first + it->second.size) ? known.erase(it) : std::next(it);
		}

		//The known vector holding the word at 'offset' (a lane), or end
		static KNOWN_MAP::const_iterator VectorHolding(const KNOWN_MAP& known, uint32_t offset)
		{
			auto it = known.upper_bound(offset);
			if(it == known.begin()) return known.end();
			--it;
			if((it->second.size == 16) && (offset < it->first + 16) && (((offset - it->first) & 3) == 0)) return it;
			return known.end();
		}

		//Every lane of a V128 value is a finite float or another pattern MdClampS keeps (a clamp of
		//it is the value): clamps, int conversions, and sign/lane moves of such (depth: how far back)
		bool Clamped(ValueId v, int depth) const
		{
			const auto& d = m_f.insts[v];
			switch(d.op)
			{
			case Op::MdClampS:
			case Op::MdToSingleI32:
				return true;
			case Op::MdAbsS:
			case Op::MdNegS:
			case Op::MdExpandLane:
				return (depth > 0) && Clamped(d.a, depth - 1);
			case Op::MdMovMasked:
				return (depth > 0) && Clamped(d.a, depth - 1) && Clamped(d.b, depth - 1);
			case Op::MdBitSelect:
				return (depth > 0) && Clamped(d.a, depth - 1) && Clamped(d.b, depth - 1);
			default:
				break;
			}
			if(!g_finiteMore) return false;
			auto finite = [](uint32_t bits) { return ((bits >> 23) & 0xFF) != 0xFF; };
			switch(d.op)
			{
			case Op::Const:
				return (d.type == Type::V128) && finite(d.cst[0]) && finite(d.cst[1]) && finite(d.cst[2]) && finite(d.cst[3]);
			case Op::MdExpandW:
			{
				uint32_t c = 0;
				return d.a && IsConst(d.a, c) && finite(c);
			}
			case Op::MdMinS:
			case Op::MdMaxS:
				return (depth > 0) && Clamped(d.a, depth - 1) && Clamped(d.b, depth - 1);
			case Op::LoadField:
				//VF0: (0, 0, 0, 1) from reset; VU writes to it go to a scratch register (VUShared)
				return (d.type == Type::V128) && (d.offset == offsetof(MIPSSTATE, nCOP2[0]));
			case Op::Phi:
			{
				//Every way in (the phi itself, around a loop: no new value)
				if(depth <= 0) return false;
				for(ValueId arg : d.args)
				{
					ValueId a = Resolve(arg);
					if(a == v) continue;
					if(!Clamped(a, depth - 1)) return false;
				}
				return !d.args.empty();
			}
			default:
				return false;
			}
		}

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

		//Reachable blocks in reverse post-order from the entry
		std::vector<uint32_t> ReversePostOrder() const
		{
			std::vector<uint32_t> order;
			if(m_f.blocks.empty()) return order;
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
					if(!seen[s])
					{
						seen[s] = 1;
						stack.push_back({s, 0});
					}
					continue;
				}
				order.push_back(blockIndex);
				stack.pop_back();
			}
			std::reverse(order.begin(), order.end());
			return order;
		}

		//Field forwarding across blocks: a block starts with what all of its predecessors know at
		//their ends (a predecessor not done yet, a back edge, knows nothing). A value known on every
		//path into a block was defined on every path, so its definition dominates the block
		void ForwardFieldsGlobal(OPT_STATS& stats)
		{
			auto order = ReversePostOrder();
			std::vector<std::vector<uint32_t>> preds(m_f.blocks.size());
			for(uint32_t b : order)
				for(uint32_t s : Successors(m_f.blocks[b])) preds[s].push_back(b);
			std::vector<KNOWN_MAP> exits(m_f.blocks.size());
			std::vector<uint8_t> done(m_f.blocks.size(), 0);
			for(uint32_t b : order)
			{
				KNOWN_MAP entry;
				bool first = true;
				for(uint32_t p : preds[b])
				{
					if(!done[p])
					{
						entry.clear();
						break;
					}
					if(first)
					{
						entry = exits[p];
						first = false;
						continue;
					}
					for(auto it = entry.begin(); it != entry.end();)
					{
						auto found = exits[p].find(it->first);
						bool same = (found != exits[p].end()) && (found->second.size == it->second.size) &&
						            (Resolve(found->second.value) == Resolve(it->second.value));
						it = same ? std::next(it) : entry.erase(it);
					}
				}
				exits[b] = ForwardFields(m_f.blocks[b], stats, std::move(entry));
				done[b] = 1;
			}
		}

		KNOWN_MAP ForwardFields(CBlock& block, OPT_STATS& stats, KNOWN_MAP known)
		{
			//Flag ring slots known in this block: (field, x, c) -> value
			std::map<RING_KEY, ValueId> ring;
			auto forgetRings = [&](uint32_t offset, uint32_t size) {
				for(auto it = ring.begin(); it != ring.end();)
				{
					uint32_t base = std::get<0>(it->first);
					bool overlaps = (base < offset + size) && (offset < base + RING_BYTES);
					it = overlaps ? ring.erase(it) : std::next(it);
				}
			};
			auto forgetOverlapping = [&](uint32_t offset, uint32_t size) {
				EraseOverlapping(known, offset, size);
				forgetRings(offset, size);
			};
			for(size_t n = 0; n < block.insts.size(); n++)
			{
				ValueId id = block.insts[n];
				auto& inst = m_f.insts[id];
				RING_KEY key;
				if(((inst.op == Op::LoadRef) || (inst.op == Op::StoreRef)) && RingKey(inst, key))
				{
					uint32_t base = std::get<0>(key);
					if(inst.op == Op::LoadRef)
					{
						auto found = ring.find(key);
						if(found != ring.end())
						{
							Replace(id, found->second);
							inst.op = Op::Nop;
							stats.loadsForwarded++;
						}
						else
							ring[key] = id;
						continue;
					}
					//A slot written: the fields of the ring forgotten, its other slots kept only
					//when they are the same x with another c (never the same slot)
					EraseOverlapping(known, base, RING_BYTES);
					for(auto it = ring.begin(); it != ring.end();)
					{
						bool sameRing = std::get<0>(it->first) == base;
						bool kept = !sameRing || ((std::get<1>(it->first) == std::get<1>(key)) && (std::get<2>(it->first) != std::get<2>(key)));
						it = kept ? std::next(it) : ring.erase(it);
					}
					ring[key] = inst.c;
					continue;
				}
				switch(inst.op)
				{
				case Op::LoadField:
				{
					uint32_t size = (inst.type == Type::V128) ? 16 : 4;
					auto found = known.find(inst.offset);
					if((found != known.end()) && (found->second.size == size))
					{
						Replace(id, found->second.value);
						inst.op = Op::Nop;
						stats.loadsForwarded++;
						break;
					}
					if(size == 4)
					{
						//A lane of a known vector
						auto holding = VectorHolding(known, inst.offset);
						if(holding != known.end())
						{
							inst.op = Op::MdExtract;
							inst.a = holding->second.value;
							inst.imm = static_cast<uint8_t>((inst.offset - holding->first) / 4);
							stats.lanesExtracted++;
							break;
						}
					}
					forgetOverlapping(inst.offset, size);
					known[inst.offset] = {id, size};
					break;
				}
				case Op::StoreField:
				{
					uint32_t size = (inst.type == Type::V128) ? 16 : 4;
					if(size == 4)
					{
						//A lane of a known vector (MFIR, ILW into a VF): the vector with that lane
						//replaced is known instead
						ValueId vector = 0;
						uint32_t base = 0;
						auto holding = VectorHolding(known, inst.offset);
						if(holding != known.end())
						{
							vector = holding->second.value;
							base = holding->first;
						}
						if(vector)
						{
							CInst insert;
							insert.op = Op::MdInsert;
							insert.type = Type::V128;
							insert.a = vector;
							insert.b = inst.a;
							insert.imm = static_cast<uint8_t>((inst.offset - base) / 4);
							uint32_t storeOffset = inst.offset;
							ValueId insertId = m_f.Add(insert);
							m_replace.push_back(insertId);
							block.insts.insert(block.insts.begin() + n + 1, insertId);
							n++;
							forgetOverlapping(storeOffset, 4);
							known[base] = {insertId, 16};
							stats.lanesInserted++;
							break;
						}
					}
					forgetOverlapping(inst.offset, size);
					known[inst.offset] = {inst.a, size};
					break;
				}
				case Op::StoreRef:
				case Op::StoreRefMasked:
				{
					auto ref = RefOf(inst.a);
					if(ref.kind == RefKind::Other) break; //VU memory
					uint32_t value = 0;
					uint32_t size = (inst.type == Type::V128) ? 16 : 4;
					if((ref.kind == RefKind::Context) && (m_f.insts[inst.a].op == Op::FieldRef) && (!inst.b || IsConst(inst.b, value)))
					{
						//A context field at a known place
						uint32_t offset = ref.offset + (inst.b ? value * inst.scale : 0);
						forgetOverlapping(offset, size);
						if(inst.op == Op::StoreRef) known[offset] = {inst.c, size};
						break;
					}
					uint32_t lo = 0, hi = 0;
					if(ContextRange(inst, lo, hi))
					{
						forgetOverlapping(lo, hi - lo);
						break;
					}
					//Anywhere in the context
					known.clear();
					ring.clear();
					break;
				}
				case Op::Call:
					if(g_contextFreeCall && g_contextFreeCall(m_f, inst)) break;
					known.clear();
					ring.clear();
					break;
				case Op::GuestLoad:
				case Op::GuestStore:
					//A memory handler may change system fields, never guest data
					for(auto it = known.begin(); it != known.end();)
						it = IsGuestDataField(it->first, it->second.size) ? std::next(it) : known.erase(it);
					ring.clear();
					break;
				default:
					break;
				}
			}
			return known;
		}

		//How far pipeTime can move inside the function, when it only moves forward by small
		//constants: every store to it is (a loaded pipeTime) + c, nothing else may write it and
		//there is no loop. Then any loaded pipeTime is the entry's + [0, drift]. false otherwise
		bool PipeTimeDrift(uint32_t& drift)
		{
			if(m_driftKnown)
			{
				drift = m_drift;
				return m_driftOk;
			}
			m_driftKnown = true;
			m_driftOk = false;
			m_drift = 0;
			constexpr uint32_t pipeTime = offsetof(MIPSSTATE, pipeTime);
			auto order = ReversePostOrder();
			std::vector<int32_t> rank(m_f.blocks.size(), -1);
			for(size_t n = 0; n < order.size(); n++) rank[order[n]] = static_cast<int32_t>(n);
			for(uint32_t b : order)
			{
				for(uint32_t s : Successors(m_f.blocks[b]))
					if(rank[s] <= rank[b]) return false; //a loop
				for(ValueId id : m_f.blocks[b].insts)
				{
					const auto& inst = m_f.insts[id];
					switch(inst.op)
					{
					case Op::Call:
					case Op::GuestLoad:
					case Op::GuestStore:
						return false;
					case Op::StoreRef:
					case Op::StoreRefMasked:
					{
						if(RefOf(inst.a).kind == RefKind::Other) break;
						uint32_t lo = 0, hi = 0;
						if(!ContextRange(inst, lo, hi) || ((lo < pipeTime + 4) && (pipeTime < hi))) return false;
						break;
					}
					case Op::StoreField:
					{
						uint32_t size = (inst.type == Type::V128) ? 16 : 4;
						if(!((inst.offset < pipeTime + 4) && (pipeTime < inst.offset + size))) break;
						if((inst.offset != pipeTime) || (size != 4)) return false;
						ValueId v = Resolve(inst.a);
						uint32_t c = 0;
						const auto& def = m_f.insts[v];
						if((def.op == Op::Add) && IsConst(def.b, c) && IsPipeTimeLoad(Resolve(def.a)) && (c < 0x1000)) m_drift += c;
						else if(!IsPipeTimeLoad(v)) return false;
						break;
					}
					default:
						break;
					}
				}
			}
			if(m_drift >= 0x10000) return false;
			m_driftOk = true;
			drift = m_drift;
			return true;
		}

		bool IsPipeTimeLoad(ValueId v) const
		{
			const auto& inst = m_f.insts[v];
			return (inst.op == Op::LoadField) && (inst.type == Type::I32) && (inst.offset == offsetof(MIPSSTATE, pipeTime));
		}

		//a cond b decided at compile time: both constants, or x + oa against x + ob of one x.
		//Equality holds whatever x is; the ordered forms only while x + offset does not wrap,
		//which the function's entry guard checks for the entry pipeTime (m_guardOffset)
		bool DecideCompare(Cond cond, ValueId a, ValueId b, bool& result)
		{
			uint32_t ca = 0, cb = 0;
			bool ka = a && IsConst(a, ca), kb = b && IsConst(b, cb);
			ValueId xa = a, xb = b;
			uint32_t oa = 0, ob = 0;
			if(ka && kb)
			{
				xa = xb = 0;
				oa = ca;
				ob = cb;
			}
			else
			{
				auto split = [&](ValueId& v, uint32_t& offset) {
					const auto& def = m_f.insts[v];
					uint32_t c = 0;
					if((def.op == Op::Add) && IsConst(def.b, c))
					{
						v = def.a;
						offset = c;
					}
				};
				split(xa, oa);
				split(xb, ob);
			}
			if(xa != xb) return false;
			bool ordered = (cond != Cond::EQ) && (cond != Cond::NE);
			if(ordered && !(ka && kb))
			{
				//Only a loaded pipeTime (the entry's + [0, drift]) with small offsets: guarded
				uint32_t drift = 0;
				if(!IsPipeTimeLoad(xa) || (oa >= 0x10000) || (ob >= 0x10000) || !PipeTimeDrift(drift)) return false;
				m_guardOffset = std::max(m_guardOffset, std::max(oa, ob) + drift + 1);
			}
			int32_t sa = static_cast<int32_t>(oa), sb = static_cast<int32_t>(ob);
			switch(cond)
			{
			case Cond::EQ: result = oa == ob; return true;
			case Cond::NE: result = oa != ob; return true;
			case Cond::BL: result = oa < ob; return true;
			case Cond::BE: result = oa <= ob; return true;
			case Cond::AB: result = oa > ob; return true;
			case Cond::AE: result = oa >= ob; return true;
			case Cond::LT: result = sa < sb; return true;
			case Cond::LE: result = sa <= sb; return true;
			case Cond::GT: result = sa > sb; return true;
			case Cond::GE: result = sa >= sb; return true;
			default: return false;
			}
		}

		//The entry guard for the folded ordered compares: the function bails (the block runs
		//another way) when pipeTime + [0, K) would wrap, as a signed or an unsigned value
		void InsertGuard()
		{
			if(!m_guardOffset) return;
			uint32_t k = m_guardOffset;
			uint32_t moved = static_cast<uint32_t>(m_f.blocks.size());
			uint32_t bail = moved + 1, second = moved + 2;
			for(auto& block : m_f.blocks)
			{
				if(block.insts.empty()) continue;
				auto& last = m_f.insts[block.insts.back()];
				if(((last.op == Op::Jmp) || (last.op == Op::CondJmp)) && (last.target == 0)) last.target = moved;
				if((last.op == Op::CondJmp) && (last.next == 0)) last.next = moved;
			}
			m_f.blocks.push_back(m_f.blocks[0]); //moved: the old entry
			for(auto& inst : m_f.insts)
				if(inst.op == Op::Phi)
					for(auto& pred : inst.phiPreds)
						if(pred == 0) pred = moved;
			auto add = [&](CBlock& block, CInst inst) {
				ValueId id = m_f.Add(inst);
				block.insts.push_back(id);
				return id;
			};
			auto constant = [&](CBlock& block, uint32_t value) {
				CInst c;
				c.op = Op::Const;
				c.type = Type::I32;
				c.cst[0] = value;
				return add(block, c);
			};
			CBlock guard, bailBlock, guard2;
			CInst load;
			load.op = Op::LoadField;
			load.type = Type::I32;
			load.offset = offsetof(MIPSSTATE, pipeTime);
			ValueId time = add(guard, load);
			auto check = [&](CBlock& block, uint32_t zoneStart, uint32_t next) {
				CInst sub;
				sub.op = Op::Sub;
				sub.type = Type::I32;
				sub.a = time;
				sub.b = constant(block, zoneStart);
				ValueId into = add(block, sub);
				CInst jump;
				jump.op = Op::CondJmp;
				jump.cond = Cond::BL;
				jump.a = into;
				jump.b = constant(block, k);
				jump.target = bail;
				jump.next = next;
				add(block, jump);
			};
			check(guard, 0x80000000U - k, second); //signed: (INT_MAX - K, INT_MAX]
			check(guard2, 0U - k, moved);         //unsigned: (UINT_MAX - K, UINT_MAX]
			CInst out;
			out.op = Op::Bail;
			add(bailBlock, out);
			m_f.blocks[0] = guard;
			m_f.blocks.push_back(bailBlock);
			m_f.blocks.push_back(guard2);
		}

		void Fold(CBlock& block, OPT_STATS& stats)
		{
			bool phiFolded = false;
			FoldInsts(block, stats, phiFolded);
			//(a phi made a constant: the phis left stay first in the block)
			if(phiFolded)
				std::stable_partition(block.insts.begin(), block.insts.end(), [&](ValueId id) { return m_f.insts[id].op == Op::Phi; });
		}

		void FoldInsts(CBlock& block, OPT_STATS& stats, bool& phiFolded)
		{
			for(size_t n = 0; n < block.insts.size(); n++)
			{
				ValueId id = block.insts[n];
				auto& inst = m_f.insts[id];
				uint32_t ca = 0, cb = 0, cc = 0;
				bool ka = inst.a && IsConst(inst.a, ca), kb = inst.b && IsConst(inst.b, cb), kc = inst.c && IsConst(inst.c, cc);
				auto toConst = [&](uint32_t value) {
					inst.op = Op::Const;
					inst.type = Type::I32;
					inst.cst[0] = value;
					inst.cst[1] = inst.cst[2] = inst.cst[3] = 0;
					inst.a = inst.b = inst.c = 0;
					stats.folded++;
				};
				auto toValue = [&](ValueId value) {
					Replace(id, value);
					inst.op = Op::Nop;
					stats.folded++;
				};
				uint32_t va[4] = {}, vb[4] = {}, vc[4] = {};
				bool qa = inst.a && IsConstV(inst.a, va), qb = inst.b && IsConstV(inst.b, vb), qc = inst.c && IsConstV(inst.c, vc);
				auto toConstV = [&](const uint32_t (&value)[4]) {
					inst.op = Op::Const;
					inst.type = Type::V128;
					std::memcpy(inst.cst, value, 16);
					inst.a = inst.b = inst.c = 0;
					inst.mask = inst.imm = 0;
					stats.folded++;
				};
				//Integer-exact lane operations on constants (the same on every back end)
				auto laneFold = [&](auto fn) {
					uint32_t r[4];
					for(int l = 0; l < 4; l++) r[l] = fn(va[l], vb[l], vc[l], l);
					toConstV(r);
				};
				switch(inst.op)
				{
				case Op::Phi:
				{
					//All the same (or itself): that value
					ValueId same = 0;
					bool trivial = true;
					for(ValueId arg : inst.args)
					{
						ValueId v = Resolve(arg);
						if(v == id) continue;
						if(same && (v != same)) trivial = false;
						same = v;
					}
					if(trivial && same)
					{
						toValue(same);
						break;
					}
					//All constants of one value (made in different blocks: CSE cannot join them)
					if(g_phiConstFold && !inst.args.empty())
					{
						uint32_t value[4] = {}, other[4] = {};
						bool equal = true, first = true;
						for(ValueId arg : inst.args)
						{
							ValueId v = Resolve(arg);
							if(v == id) continue;
							const auto& c = m_f.insts[v];
							if((c.op != Op::Const) || (c.type != inst.type) || ((c.type != Type::I32) && (c.type != Type::V128)))
							{
								equal = false;
								break;
							}
							std::memcpy(first ? value : other, c.cst, 16);
							if(c.type == Type::I32) (first ? value : other)[1] = (first ? value : other)[2] = (first ? value : other)[3] = 0;
							if(!first && std::memcmp(value, other, 16)) equal = false;
							first = false;
						}
						if(equal && !first)
						{
							inst.args.clear();
							inst.phiPreds.clear();
							phiFolded = true;
							if(inst.type == Type::I32) toConst(value[0]);
							else toConstV(value);
						}
					}
					break;
				}
				case Op::LoadRef:
				case Op::StoreRef:
				{
					//A context field at a constant index: a plain field access
					uint32_t index = 0;
					const auto& base = m_f.insts[inst.a];
					if((base.op != Op::FieldRef) || (inst.b && !IsConst(inst.b, index))) break;
					uint32_t offset = base.offset + index * inst.scale;
					if(inst.op == Op::LoadRef)
					{
						inst.op = Op::LoadField;
						inst.a = inst.b = 0;
					}
					else
					{
						inst.op = Op::StoreField;
						inst.a = inst.c;
						inst.b = inst.c = 0;
					}
					inst.offset = offset;
					stats.folded++;
					break;
				}
				case Op::MdExpandW:
					if(ka) laneFold([&](uint32_t, uint32_t, uint32_t, int) { return ca; });
					break;
				case Op::MdExpandLane:
					if(qa) laneFold([&](uint32_t, uint32_t, uint32_t, int) { return va[inst.imm & 3]; });
					else if(m_f.insts[inst.a].op == Op::MdExpandW) toValue(inst.a);
					break;
				case Op::MdExtract:
					if(qa) toConst(va[inst.imm & 3]);
					else if(m_f.insts[inst.a].op == Op::MdExpandW) toValue(m_f.insts[inst.a].a);
					else if(m_f.insts[inst.a].op == Op::MdInsert)
					{
						const auto& insert = m_f.insts[inst.a];
						if((insert.imm & 3) == (inst.imm & 3)) toValue(insert.b);
						else
						{
							inst.a = insert.a; //another lane: the vector before the insert
							stats.folded++;
						}
					}
					break;
				case Op::MdAddW:
					if(qa && qb) laneFold([](uint32_t a, uint32_t b, uint32_t, int) { return a + b; });
					break;
				case Op::MdSubW:
					if(qa && qb) laneFold([](uint32_t a, uint32_t b, uint32_t, int) { return a - b; });
					else if(inst.a == inst.b) laneFold([](uint32_t, uint32_t, uint32_t, int) { return 0u; });
					break;
				case Op::MdAnd:
					if(qa && qb) laneFold([](uint32_t a, uint32_t b, uint32_t, int) { return a & b; });
					else if(inst.a == inst.b) toValue(inst.a);
					break;
				case Op::MdOr:
					if(qa && qb) laneFold([](uint32_t a, uint32_t b, uint32_t, int) { return a | b; });
					else if(qa && !(va[0] | va[1] | va[2] | va[3])) toValue(inst.b);
					else if(qb && !(vb[0] | vb[1] | vb[2] | vb[3])) toValue(inst.a);
					else if(inst.a == inst.b) toValue(inst.a);
					break;
				case Op::MdXor:
					if(qa && qb) laneFold([](uint32_t a, uint32_t b, uint32_t, int) { return a ^ b; });
					else if(inst.a == inst.b) laneFold([](uint32_t, uint32_t, uint32_t, int) { return 0u; });
					break;
				case Op::MdNot:
					if(qa) laneFold([](uint32_t a, uint32_t, uint32_t, int) { return ~a; });
					break;
				case Op::MdSllW:
					if(qa) laneFold([&](uint32_t a, uint32_t, uint32_t, int) { return a << inst.imm; });
					else if(inst.imm == 0) toValue(inst.a);
					break;
				case Op::MdSrlW:
					if(qa) laneFold([&](uint32_t a, uint32_t, uint32_t, int) { return a >> inst.imm; });
					else if(inst.imm == 0) toValue(inst.a);
					break;
				case Op::MdSraW:
					if(qa) laneFold([&](uint32_t a, uint32_t, uint32_t, int) { return static_cast<uint32_t>(static_cast<int32_t>(a) >> inst.imm); });
					else if(inst.imm == 0) toValue(inst.a);
					break;
				case Op::MdCmpEqW:
					if(qa && qb) laneFold([](uint32_t a, uint32_t b, uint32_t, int) { return (a == b) ? 0xFFFFFFFFu : 0u; });
					break;
				case Op::MdCmpGtW:
					if(qa && qb) laneFold([](uint32_t a, uint32_t b, uint32_t, int) { return (static_cast<int32_t>(a) > static_cast<int32_t>(b)) ? 0xFFFFFFFFu : 0u; });
					else if(inst.a == inst.b) laneFold([](uint32_t, uint32_t, uint32_t, int) { return 0u; });
					break;
				case Op::MdMinW:
					if(qa && qb) laneFold([](uint32_t a, uint32_t b, uint32_t, int) { return (static_cast<int32_t>(a) < static_cast<int32_t>(b)) ? a : b; });
					break;
				case Op::MdMaxW:
					if(qa && qb) laneFold([](uint32_t a, uint32_t b, uint32_t, int) { return (static_cast<int32_t>(a) > static_cast<int32_t>(b)) ? a : b; });
					break;
				case Op::MdClampS:
					if(qa)
					{
						laneFold([](uint32_t a, uint32_t, uint32_t, int) {
							int32_t s = static_cast<int32_t>(a);
							if(s > 0x7F7FFFFF) s = 0x7F7FFFFF;
							uint32_t u = static_cast<uint32_t>(s);
							return (u > 0xFF7FFFFFU) ? 0xFF7FFFFFU : u;
						});
					}
					else if(Clamped(inst.a, 4)) toValue(inst.a); //(every lane already finite)
					else if(g_clampBeforeLane && (m_f.insts[inst.a].op == Op::MdExpandLane))
					{
						//clamp(lane l of x in every lane) is lane l of clamp(x): one clamp of x serves
						//every lane broadcast from it (CSE joins them)
						const CInst lane = m_f.insts[inst.a];
						CInst clamp;
						clamp.op = Op::MdClampS;
						clamp.type = Type::V128;
						clamp.a = lane.a;
						ValueId clampId = m_f.Add(clamp);
						m_replace.push_back(clampId);
						block.insts.insert(block.insts.begin() + n, clampId);
						n++;
						auto& self = m_f.insts[id]; //(insts may have moved)
						self.op = Op::MdExpandLane;
						self.a = clampId;
						self.imm = lane.imm;
						stats.folded++;
					}
					break;
				case Op::MdBitSelect:
					if(qa && qb && qc) laneFold([](uint32_t a, uint32_t b, uint32_t c, int) { return (c & a) | (~c & b); });
					else if(inst.a == inst.b) toValue(inst.a);
					else if(qc && !(vc[0] | vc[1] | vc[2] | vc[3])) toValue(inst.b);
					else if(qc && ((vc[0] & vc[1] & vc[2] & vc[3]) == 0xFFFFFFFF)) toValue(inst.a);
					break;
				case Op::MdMovMasked:
					if((inst.mask & 0xF) == 0) toValue(inst.a);
					else if((inst.mask & 0xF) == 0xF) toValue(inst.b);
					else if(inst.a == inst.b) toValue(inst.a);
					else if(qa && qb) laneFold([&](uint32_t a, uint32_t b, uint32_t, int l) { return (inst.mask & (1 << l)) ? b : a; });
					break;
				case Op::Add:
					if(ka && kb) toConst(ca + cb);
					else if(kb && (cb == 0)) toValue(inst.a);
					else if(ka && (ca == 0)) toValue(inst.b);
					else if(kb && (m_f.insts[inst.a].op == Op::Add))
					{
						//(x + c1) + c2 -> x + (c1 + c2)
						const auto& inner = m_f.insts[inst.a];
						uint32_t c1 = 0;
						if(IsConst(inner.b, c1))
						{
							ValueId x = inner.a;
							ValueId sum = MakeConst(block, n, c1 + cb);
							n++;
							auto& self = m_f.insts[id];
							self.a = x;
							self.b = sum;
							stats.folded++;
						}
					}
					break;
				case Op::Sub:
					if(ka && kb) toConst(ca - cb);
					else if(kb && (cb == 0)) toValue(inst.a);
					else if(inst.a == inst.b) toConst(0);
					break;
				case Op::And:
				{
					uint32_t max = 0;
					bool lowMask = kb && (cb != 0) && (((cb + 1) & cb) == 0); //2^n - 1
					if(ka && kb) toConst(ca & cb);
					else if((kb && (cb == 0)) || (ka && (ca == 0))) toConst(0);
					else if(kb && (cb == 0xFFFFFFFF)) toValue(inst.a);
					else if(lowMask && MaxValue(inst.a, max) && (max <= cb)) toValue(inst.a); //already in range
					else if(lowMask && (m_f.insts[inst.a].op == Op::Add))
					{
						//((z & m2) + k) & m -> (z + k) & m when m2 keeps m's bits (addition mod 2^n)
						const auto& add = m_f.insts[inst.a];
						uint32_t k = 0, m2 = 0;
						if(!IsConst(add.b, k)) break;
						const auto& inner = m_f.insts[add.a];
						if((inner.op != Op::And) || !IsConst(inner.b, m2) || ((m2 & cb) != cb)) break;
						ValueId z = inner.a;
						CInst sum;
						sum.op = Op::Add;
						sum.type = Type::I32;
						sum.a = z;
						sum.b = add.b;
						ValueId sumId = m_f.Add(sum);
						m_replace.push_back(sumId);
						block.insts.insert(block.insts.begin() + n, sumId);
						n++;
						m_f.insts[id].a = sumId;
						stats.folded++;
					}
					break;
				}
				case Op::Or:
					if(ka && kb) toConst(ca | cb);
					else if(kb && (cb == 0)) toValue(inst.a);
					else if(ka && (ca == 0)) toValue(inst.b);
					break;
				case Op::Xor:
					if(ka && kb) toConst(ca ^ cb);
					else if(kb && (cb == 0)) toValue(inst.a);
					break;
				case Op::Shl:
					if(ka && kb) toConst(ca << (cb & 31));
					else if(kb && ((cb & 31) == 0)) toValue(inst.a);
					break;
				case Op::Srl:
					if(ka && kb) toConst(ca >> (cb & 31));
					else if(kb && ((cb & 31) == 0)) toValue(inst.a);
					break;
				case Op::Sra:
					if(ka && kb) toConst(static_cast<uint32_t>(static_cast<int32_t>(ca) >> (cb & 31)));
					else if(kb && ((cb & 31) == 0)) toValue(inst.a);
					break;
				case Op::Cmp:
				{
					bool result = false;
					if(DecideCompare(inst.cond, inst.a, inst.b, result)) toConst(result ? 1 : 0);
					break;
				}
				case Op::Select:
					if(ka) toValue(ca ? inst.b : inst.c);
					else if(inst.b == inst.c) toValue(inst.b);
					break;
				case Op::CondJmp:
				{
					bool taken = false;
					if(DecideCompare(inst.cond, inst.a, inst.b, taken))
					{
						inst.op = Op::Jmp;
						inst.target = taken ? inst.target : inst.next;
						inst.a = inst.b = 0;
						stats.branchesFolded++;
						break;
					}
					//(c ? X : Y) ==/!= K with exactly one of X, Y equal to K: a branch on c's compare (the EE's
					//delayed branch: nDelayedJumpAddr = cond ? target : 1, then compared with 1)
					if(kb && ((inst.cond == Cond::EQ) || (inst.cond == Cond::NE)) && (m_f.insts[inst.a].op == Op::Select))
					{
						const auto& select = m_f.insts[inst.a];
						uint32_t x = 0, y = 0;
						if(!IsConst(select.b, x) || !IsConst(select.c, y) || (x == y) || ((x != cb) && (y != cb))) break;
						const auto& test = m_f.insts[select.a];
						if((test.op != Op::Cmp) || (test.type != Type::I32)) break;
						//Taken when the select picks K (== K) or does not (!= K); it picks X when test holds
						bool whenTest = (x == cb) == (inst.cond == Cond::EQ);
						Cond cond = test.cond;
						ValueId a = test.a, b = test.b;
						if(!whenTest)
						{
							static const Cond inverse[] = {Cond::Never, Cond::NE, Cond::EQ, Cond::AE, Cond::AB, Cond::BE, Cond::BL, Cond::GE, Cond::GT, Cond::LE, Cond::LT};
							if(cond == Cond::Never) break;
							cond = inverse[static_cast<int>(cond)];
						}
						inst.cond = cond;
						inst.a = a;
						inst.b = b;
						stats.folded++;
					}
					break;
				}
				default:
					break;
				}
			}
		}

		//A field store overwritten later in the same block, with nothing that could read it in between
		//---- Field promotion (functions with a loop inside) ------------------------------------
		//Context fields as SSA values (Braun et al., "Simple and Efficient Construction of SSA
		//Form"): loads become the current value, phis where paths meet (loop headers), stores
		//go; at each exit the fields written are stored with their current values. Only fields
		//nothing else reaches (no indirect access overlapping them, no calls in the function).

		bool HasBackEdge()
		{
			auto order = ReversePostOrder();
			std::vector<int32_t> rank(m_f.blocks.size(), -1);
			for(size_t n = 0; n < order.size(); n++) rank[order[n]] = static_cast<int32_t>(n);
			for(uint32_t b : order)
				for(uint32_t s : Successors(m_f.blocks[b]))
					if(rank[s] <= rank[b]) return true;
			return false;
		}

		//A vector field stored as a constant (the JIT clears the pending FMAC write slots so) but
		//read word by word: its stores become four word stores, so the words are fields of one
		//size and promotable (the slot masks become known constants at joins: stall checks fold).
		//Only where no vector load or non-constant vector store touches those bytes
		void SplitConstVectorStores(const std::vector<uint32_t>& order)
		{
			auto constLanes = [&](ValueId v, uint32_t lanes[4]) {
				v = Resolve(v);
				const auto& c = m_f.insts[v];
				if((c.op == Op::Const) && (c.type == Type::V128))
				{
					for(int n = 0; n < 4; n++) lanes[n] = c.cst[n];
					return true;
				}
				if((c.op == Op::MdExpandW) && c.a)
				{
					const auto& w = m_f.insts[Resolve(c.a)];
					if((w.op == Op::Const) && (w.type == Type::I32))
					{
						for(int n = 0; n < 4; n++) lanes[n] = w.cst[0];
						return true;
					}
				}
				return false;
			};
			std::set<uint32_t> wordRead, vectorBad, candidates;
			for(uint32_t b : order)
				for(ValueId id : m_f.blocks[b].insts)
				{
					const auto& i = m_f.insts[id];
					if((i.op != Op::LoadField) && (i.op != Op::StoreField)) continue;
					if(i.type == Type::V128)
					{
						uint32_t lanes[4];
						if((i.op == Op::StoreField) && constLanes(i.a, lanes)) candidates.insert(i.offset);
						else vectorBad.insert(i.offset);
					}
					else if(i.type == Type::I32)
						wordRead.insert(i.offset & ~15U);
				}
			std::set<uint32_t> split;
			for(uint32_t offset : candidates)
				if(!vectorBad.count(offset) && wordRead.count(offset) && !(offset & 15)) split.insert(offset);
			if(split.empty()) return;
			for(uint32_t b : order)
			{
				std::vector<ValueId> rebuilt;
				for(ValueId id : m_f.blocks[b].insts)
				{
					const CInst i = m_f.insts[id];
					uint32_t lanes[4];
					if((i.op == Op::StoreField) && (i.type == Type::V128) && split.count(i.offset) && constLanes(i.a, lanes))
					{
						for(uint32_t n = 0; n < 4; n++)
						{
							CInst c;
							c.op = Op::Const;
							c.type = Type::I32;
							c.cst[0] = lanes[n];
							ValueId cid = m_f.Add(c);
							m_replace.push_back(cid);
							CInst st;
							st.op = Op::StoreField;
							st.type = Type::I32;
							st.offset = i.offset + n * 4;
							st.a = cid;
							ValueId sid = m_f.Add(st);
							m_replace.push_back(sid);
							rebuilt.push_back(cid);
							rebuilt.push_back(sid);
						}
						m_f.insts[id].op = Op::Nop;
						continue;
					}
					rebuilt.push_back(id);
				}
				m_f.blocks[b].insts = rebuilt;
			}
		}

		void PromoteFields(OPT_STATS& stats)
		{
			if(std::getenv("VUREC_PROMOTE_WHY")) std::fprintf(stderr, "promote %04X: start noPromote %d back %d straight %d\n", m_f.begin, g_noPromote ? 1 : 0, HasBackEdge() ? 1 : 0, g_promoteStraight ? 1 : 0);
			if(g_noPromote) return;
			const bool why = std::getenv("VUREC_PROMOTE_WHY") != nullptr;
			if(!HasBackEdge() && !g_promoteStraight) return;
			//The entry block must have no predecessor: a fresh one before it if needed
			{
				bool entered = false;
				for(const auto& block : m_f.blocks)
					for(uint32_t s : Successors(block))
						if(s == 0) entered = true;
				if(entered)
				{
					uint32_t moved = static_cast<uint32_t>(m_f.blocks.size());
					for(auto& block : m_f.blocks)
					{
						if(block.insts.empty()) continue;
						auto& last = m_f.insts[block.insts.back()];
						if(((last.op == Op::Jmp) || (last.op == Op::CondJmp)) && (last.target == 0)) last.target = moved;
						if((last.op == Op::CondJmp) && (last.next == 0)) last.next = moved;
					}
					m_f.blocks.push_back(m_f.blocks[0]);
					CInst jump;
					jump.op = Op::Jmp;
					jump.target = moved;
					ValueId id = m_f.Add(jump);
					m_replace.push_back(id);
					m_f.blocks[0].insts = {id};
				}
			}
			auto order = ReversePostOrder();
			if(g_splitConstVectorStores) SplitConstVectorStores(order);
			//Candidates: fixed fields of one size, nothing indirect overlapping
			std::map<uint32_t, uint32_t> fields; //offset -> size
			std::set<uint32_t> excluded;
			std::vector<std::pair<uint32_t, uint32_t>> indirect;
			bool guestMemory = false;
			for(uint32_t b : order)
			{
				for(ValueId id : m_f.blocks[b].insts)
				{
					const auto& i = m_f.insts[id];
					switch(i.op)
					{
					case Op::Call:
						if(!g_promoteAcrossCalls) return;
						break;
					case Op::GuestLoad:
					case Op::GuestStore:
						guestMemory = true;
						break;
					case Op::LoadField:
					case Op::StoreField:
					{
						uint32_t size = (i.type == Type::V128) ? 16 : 4;
						auto found = fields.find(i.offset);
						if((found != fields.end()) && (found->second != size)) excluded.insert(i.offset);
						fields[i.offset] = std::max(fields[i.offset], size);
						break;
					}
					case Op::LoadPtrField:
						indirect.push_back({i.offset, i.offset + 8});
						break;
					case Op::LoadRef:
					case Op::StoreRef:
					case Op::LoadRefMasked:
					case Op::StoreRefMasked:
					{
						if(RefOf(i.a).kind == RefKind::Other) break;
						uint32_t lo = 0, hi = 0;
						if(!ContextRange(i, lo, hi))
						{
							if(why) std::fprintf(stderr, "promote %04X: no: %s anywhere in the context\n", m_f.begin, OpName(i.op));
							return; //anywhere in the context
						}
						indirect.push_back({lo, hi});
						break;
					}
					default:
						break;
					}
				}
			}
			for(auto it = fields.begin(); it != fields.end(); ++it)
			{
				//Every field starting inside this one overlaps it (not only the next: a vector's
				//lanes 0, 1 and 2 accessed alone are three of them)
				for(auto next = std::next(it); (next != fields.end()) && (next->first < it->first + it->second); ++next)
				{
					excluded.insert(it->first);
					excluded.insert(next->first);
				}
				for(const auto& [lo, hi] : indirect)
					if((it->first < hi) && (lo < it->first + it->second)) excluded.insert(it->first);
			}
			//Memory handlers may read or write system fields: only guest data stays promoted across them
			if(guestMemory)
				for(const auto& [offset, size] : fields)
					if(!IsGuestDataField(offset, size)) excluded.insert(offset);
			for(uint32_t offset : excluded) fields.erase(offset);
			//Large functions (VU programs): only the most used fields, as many as registers can
			//hold (more become phi moves through the stack at every join)
			if(g_promoteMaxI32 || g_promoteMaxV128)
			{
				std::map<uint32_t, uint32_t> uses;
				for(uint32_t b : order)
					for(ValueId id : m_f.blocks[b].insts)
					{
						const auto& i = m_f.insts[id];
						if(((i.op == Op::LoadField) || (i.op == Op::StoreField)) && fields.count(i.offset)) uses[i.offset]++;
					}
				std::vector<std::pair<uint32_t, uint32_t>> ranked; //(uses, offset)
				for(const auto& [offset, count] : uses) ranked.push_back({count, offset});
				std::sort(ranked.rbegin(), ranked.rend());
				uint32_t keptI32 = 0, keptV128 = 0;
				std::map<uint32_t, uint32_t> kept;
				for(const auto& [count, offset] : ranked)
				{
					bool vector = fields[offset] == 16;
					uint32_t& n = vector ? keptV128 : keptI32;
					if(n >= (vector ? g_promoteMaxV128 : g_promoteMaxI32)) continue;
					n++;
					kept[offset] = fields[offset];
				}
				fields = kept;
			}
			if(std::getenv("VUREC_PROMOTE_NOSTOREONLY"))
			{
				std::set<uint32_t> loaded;
				for(uint32_t b : order)
					for(ValueId id : m_f.blocks[b].insts)
						if(m_f.insts[id].op == Op::LoadField) loaded.insert(m_f.insts[id].offset);
				for(auto it = fields.begin(); it != fields.end();) it = loaded.count(it->first) ? std::next(it) : fields.erase(it);
			}
			if(const char* lo = std::getenv("VUREC_PROMOTE_LO"))
				for(auto it = fields.begin(); it != fields.end();) it = (it->first < static_cast<uint32_t>(std::atoi(lo))) ? fields.erase(it) : std::next(it);
			if(const char* hi = std::getenv("VUREC_PROMOTE_HI"))
				for(auto it = fields.begin(); it != fields.end();) it = (it->first >= static_cast<uint32_t>(std::atoi(hi))) ? fields.erase(it) : std::next(it);
			if(why)
			{
				std::fprintf(stderr, "promote %04X: %zu fields, %zu excluded:", m_f.begin, fields.size(), excluded.size());
				for(uint32_t o : excluded) std::fprintf(stderr, " %u", o);
				std::fprintf(stderr, "\n");
			}
			if(fields.empty()) return;
			if(std::getenv("VUREC_PRINT_PROMOTED"))
			{
				std::fprintf(stderr, "promote %04X:", m_f.begin);
				for(const auto& [o, s] : fields) std::fprintf(stderr, " %u/%u", o, s);
				std::fprintf(stderr, "\n");
			}
			std::set<uint32_t> dirty;
			for(uint32_t b : order)
				for(ValueId id : m_f.blocks[b].insts)
				{
					const auto& i = m_f.insts[id];
					if((i.op == Op::StoreField) && fields.count(i.offset)) dirty.insert(i.offset);
				}

			size_t nb = m_f.blocks.size();
			std::vector<std::vector<uint32_t>> preds(nb);
			for(uint32_t b : order)
			{
				auto succs = Successors(m_f.blocks[b]);
				for(uint32_t s : succs) preds[s].push_back(b);
			}
			std::vector<std::map<uint32_t, ValueId>> current(nb);
			std::vector<std::map<uint32_t, ValueId>> incomplete(nb);
			std::vector<std::vector<ValueId>> phis(nb);
			std::vector<uint8_t> sealed(nb, 0), filled(nb, 0);
			std::map<uint32_t, ValueId> entryLoads;
			std::vector<ValueId> entryInsts;
			auto typeOf = [&](uint32_t offset) { return (fields[offset] == 16) ? Type::V128 : Type::I32; };
			auto newPhi = [&](uint32_t b, uint32_t offset) {
				CInst phi;
				phi.op = Op::Phi;
				phi.type = typeOf(offset);
				phi.offset = offset;
				ValueId id = m_f.Add(phi);
				m_replace.push_back(id);
				phis[b].push_back(id);
				return id;
			};
			std::function<ValueId(uint32_t, uint32_t)> read;
			auto addOperands = [&](uint32_t offset, ValueId phi, uint32_t b) {
				for(uint32_t p : preds[b])
				{
					ValueId v = read(offset, p);
					m_f.insts[phi].args.push_back(v);
					m_f.insts[phi].phiPreds.push_back(p);
				}
			};
			read = [&](uint32_t offset, uint32_t b) -> ValueId {
				auto found = current[b].find(offset);
				if(found != current[b].end()) return found->second;
				ValueId value = 0;
				if(!sealed[b])
				{
					value = newPhi(b, offset);
					incomplete[b][offset] = value;
				}
				else if(preds[b].empty())
				{
					//The function's entry: the field as it is
					auto entry = entryLoads.find(offset);
					if(entry == entryLoads.end())
					{
						CInst load;
						load.op = Op::LoadField;
						load.type = typeOf(offset);
						load.offset = offset;
						ValueId id = m_f.Add(load);
						m_replace.push_back(id);
						entryInsts.push_back(id);
						entry = entryLoads.insert({offset, id}).first;
					}
					value = entry->second;
				}
				else if(preds[b].size() == 1)
					value = read(offset, preds[b][0]);
				else
				{
					value = newPhi(b, offset);
					current[b][offset] = value;
					addOperands(offset, value, b);
				}
				current[b][offset] = value;
				return value;
			};
			auto trySeal = [&](uint32_t b) {
				if(sealed[b]) return;
				for(uint32_t p : preds[b])
					if(!filled[p]) return;
				sealed[b] = 1;
				for(const auto& [offset, phi] : incomplete[b]) addOperands(offset, phi, b);
				incomplete[b].clear();
			};
			for(uint32_t b : order)
			{
				trySeal(b);
				std::vector<ValueId> rebuilt;
				for(ValueId id : m_f.blocks[b].insts)
				{
					CInst i = m_f.insts[id];
					if((i.op == Op::LoadField) && fields.count(i.offset))
					{
						Replace(id, read(i.offset, b));
						m_f.insts[id].op = Op::Nop;
						stats.promoted++;
						continue;
					}
					if((i.op == Op::StoreField) && fields.count(i.offset))
					{
						current[b][i.offset] = Resolve(i.a);
						m_f.insts[id].op = Op::Nop;
						stats.promoted++;
						continue;
					}
					if(i.op == Op::Call)
					{
						//A barrier: the fields written stored, all of them loaded again after
						for(uint32_t offset : dirty)
						{
							CInst store;
							store.op = Op::StoreField;
							store.type = typeOf(offset);
							store.offset = offset;
							store.a = read(offset, b);
							ValueId sid = m_f.Add(store);
							m_replace.push_back(sid);
							rebuilt.push_back(sid);
						}
						rebuilt.push_back(id);
						for(const auto& [offset, size] : fields)
						{
							CInst load;
							load.op = Op::LoadField;
							load.type = typeOf(offset);
							load.offset = offset;
							ValueId lid = m_f.Add(load);
							m_replace.push_back(lid);
							rebuilt.push_back(lid);
							current[b][offset] = lid;
						}
						continue;
					}
					if((i.op == Op::ExitDyn) || (i.op == Op::Return))
					{
						//Leaving: the fields written, stored as they are now
						for(uint32_t offset : dirty)
						{
							ValueId v = read(offset, b);
							auto entry = entryLoads.find(offset);
							if((entry != entryLoads.end()) && (Resolve(v) == entry->second)) continue; //unchanged
							CInst store;
							store.op = Op::StoreField;
							store.type = typeOf(offset);
							store.offset = offset;
							store.a = v;
							ValueId sid = m_f.Add(store);
							m_replace.push_back(sid);
							rebuilt.push_back(sid);
						}
					}
					rebuilt.push_back(id);
				}
				m_f.blocks[b].insts.swap(rebuilt);
				filled[b] = 1;
				for(uint32_t s : Successors(m_f.blocks[b])) trySeal(s);
			}
			for(uint32_t b : order) trySeal(b);
			//Phis first in their blocks, the entry loads first in the entry
			for(uint32_t b = 0; b < nb; b++)
			{
				if(phis[b].empty()) continue;
				auto& insts = m_f.blocks[b].insts;
				insts.insert(insts.begin(), phis[b].begin(), phis[b].end());
			}
			auto& entry = m_f.blocks[0].insts;
			entry.insert(entry.begin(), entryInsts.begin(), entryInsts.end());
			Rewrite();
			//Edges into phi blocks from blocks that do not end with a plain jump: a block of
			//their own (the back end puts the phi moves before that jump)
			for(uint32_t b = 0; b < nb; b++)
			{
				if(phis[b].empty()) continue;
				for(uint32_t p : preds[b])
				{
					auto& last = m_f.insts[m_f.blocks[p].insts.back()];
					if(last.op == Op::Jmp) continue;
					uint32_t edge = static_cast<uint32_t>(m_f.blocks.size());
					if(last.target == b) last.target = edge;
					if((last.op == Op::CondJmp) && (last.next == b)) last.next = edge;
					CInst jump;
					jump.op = Op::Jmp;
					jump.target = b;
					ValueId id = m_f.Add(jump);
					m_replace.push_back(id);
					CBlock block;
					block.insts.push_back(id);
					m_f.blocks.push_back(block);
					for(ValueId phi : phis[b])
					{
						auto& args = m_f.insts[phi].phiPreds;
						for(auto& pred : args)
							if(pred == p) pred = edge;
					}
				}
			}
			stats.promotedFunctions++;
		}

		//Deferred sticky flags (MdAccumSz chains read by MdMakeSzAcc) as two OR chains: S, the
		//masked values (only bit 31, the sign, is read) and Z, their masked zero tests (bit 31).
		//The same flags, fewer NEON operations. The accumulator's context fields are the block's
		//own (each block clearing them first, outside the state): their stores go
		void SplitSticky(OPT_STATS& stats)
		{
			constexpr uint32_t acc32 = offsetof(CMIPS, m_vuStickyAccumulator), acc128 = offsetof(CMIPS, m_vuStickyAccumulator128);
			auto isAccField = [&](uint32_t offset, uint32_t size) {
				return ((offset < acc32 + 4) && (acc32 < offset + size)) || ((offset < acc128 + 16) && (acc128 < offset + size));
			};
			auto order = ReversePostOrder();
			bool any = false;
			std::vector<uint8_t> bad(m_f.insts.size(), 0);
			for(uint32_t b : order)
			{
				for(ValueId id : m_f.blocks[b].insts)
				{
					const auto& i = m_f.insts[id];
					if(i.op == Op::MdAccumSz) any = true;
					if((i.op == Op::LoadField) && isAccField(i.offset, (i.type == Type::V128) ? 16 : 4)) return; //not all forwarded
					auto use = [&](ValueId v, bool allowed) {
						if(v && !allowed) bad[v] = 1;
					};
					bool accStore = (i.op == Op::StoreField) && isAccField(i.offset, (i.type == Type::V128) ? 16 : 4);
					use(i.a, (i.op == Op::MdAccumSz) || (i.op == Op::MdMakeSzAcc) || accStore);
					use(i.b, false);
					use(i.c, false);
					for(ValueId arg : i.args) use(arg, false);
				}
			}
			if(!any) return;
			for(uint32_t b : order)
				for(ValueId id : m_f.blocks[b].insts)
					if((m_f.insts[id].op == Op::MdAccumSz) && bad[id]) return;

			std::map<ValueId, std::pair<ValueId, ValueId>> split; //accumulator value -> (S, Z)
			for(uint32_t b : order)
			{
				std::vector<ValueId> rebuilt;
				auto emit = [&](CInst inst) {
					ValueId id = m_f.Add(inst);
					m_replace.push_back(id);
					rebuilt.push_back(id);
					return id;
				};
				auto vector = [&](Op op, ValueId a, ValueId c2, uint8_t imm) {
					CInst inst;
					inst.op = op;
					inst.type = Type::V128;
					inst.a = a;
					inst.b = c2;
					inst.imm = imm;
					return emit(inst);
				};
				auto rootOf = [&](ValueId a) -> std::pair<ValueId, ValueId> {
					auto found = split.find(a);
					if(found != split.end()) return found->second;
					//An accumulator from elsewhere: S = it, Z = its bit 0 moved to bit 31
					auto result = std::make_pair(a, vector(Op::MdSllW, a, 0, 31));
					split[a] = result;
					return result;
				};
				auto masked = [&](ValueId v, uint8_t dest) {
					if((dest & 0xF) == 0xF) return v;
					CInst mask;
					mask.op = Op::Const;
					mask.type = Type::V128;
					for(int l = 0; l < 4; l++) mask.cst[l] = (dest & (8 >> l)) ? 0xFFFFFFFF : 0; //VU dest: x = bit 3
					return vector(Op::MdAnd, v, emit(mask), 0);
				};
				for(ValueId id : m_f.blocks[b].insts)
				{
					CInst i = m_f.insts[id];
					if(i.op == Op::MdAccumSz)
					{
						auto [s, z] = rootOf(i.a);
						ValueId s2 = vector(Op::MdOr, s, masked(i.b, i.mask), 0);
						ValueId zero = vector(Op::MdCmpEqZS, i.b, 0, 0);
						ValueId z2 = vector(Op::MdOr, z, masked(zero, i.mask), 0);
						split[id] = {s2, z2};
						m_f.insts[id].op = Op::Nop;
						stats.stickySplit++;
						continue;
					}
					if(i.op == Op::MdMakeSzAcc)
					{
						auto [s, z] = rootOf(i.a);
						auto& self = m_f.insts[id];
						self.op = Op::MdMakeSzSplit;
						self.a = s;
						self.b = z;
					}
					else if((i.op == Op::StoreField) && isAccField(i.offset, (i.type == Type::V128) ? 16 : 4))
					{
						m_f.insts[id].op = Op::Nop;
						continue;
					}
					rebuilt.push_back(id);
				}
				m_f.blocks[b].insts.swap(rebuilt);
			}
		}

		//Immediate dominators (Cooper, Harvey, Kennedy) over the reachable blocks; -1: unreachable
		std::vector<int32_t> Dominators(const std::vector<uint32_t>& order) const
		{
			std::vector<int32_t> idom(m_f.blocks.size(), -1);
			std::vector<int32_t> rpoIndex(m_f.blocks.size(), -1);
			for(size_t n = 0; n < order.size(); n++) rpoIndex[order[n]] = static_cast<int32_t>(n);
			std::vector<std::vector<uint32_t>> preds(m_f.blocks.size());
			for(uint32_t b : order)
				for(uint32_t s : Successors(m_f.blocks[b])) preds[s].push_back(b);
			if(order.empty()) return idom;
			idom[order[0]] = static_cast<int32_t>(order[0]);
			auto intersect = [&](int32_t x, int32_t y) {
				while(x != y)
				{
					while(rpoIndex[x] > rpoIndex[y]) x = idom[x];
					while(rpoIndex[y] > rpoIndex[x]) y = idom[y];
				}
				return x;
			};
			bool changed = true;
			while(changed)
			{
				changed = false;
				for(size_t n = 1; n < order.size(); n++)
				{
					uint32_t b = order[n];
					int32_t newIdom = -1;
					for(uint32_t p : preds[b])
					{
						if(idom[p] == -1) continue;
						newIdom = (newIdom == -1) ? static_cast<int32_t>(p) : intersect(static_cast<int32_t>(p), newIdom);
					}
					if(newIdom != idom[b])
					{
						idom[b] = newIdom;
						changed = true;
					}
				}
			}
			return idom;
		}

		static bool IsCseCandidate(Op op)
		{
			switch(op)
			{
			case Op::Nop:
			case Op::Phi:
			case Op::LoadField:
			case Op::LoadRef:
			case Op::LoadRefMasked:
			case Op::LoadPtrField:
				return false;
			default:
				return IsPure(op);
			}
		}

		//Global common subexpressions: a pure operation computed again where an identical one
		//dominates it is replaced by that one
		void Cse(OPT_STATS& stats)
		{
			auto order = ReversePostOrder();
			auto idom = Dominators(order);
			std::vector<uint32_t> blockOf(m_f.insts.size(), 0);
			for(uint32_t b : order)
				for(ValueId id : m_f.blocks[b].insts) blockOf[id] = b;
			auto dominates = [&](uint32_t a, uint32_t b) {
				while(true)
				{
					if(a == b) return true;
					int32_t up = idom[b];
					if((up == -1) || (static_cast<uint32_t>(up) == b)) return false;
					b = static_cast<uint32_t>(up);
				}
			};
			//Pointer fields (VU memory's address) that nothing in the function may write: their
			//loads are common subexpressions too
			bool anyContextWrite = false;
			std::vector<std::pair<uint32_t, uint32_t>> written; //context byte ranges stored to
			for(uint32_t b : order)
			{
				for(ValueId id : m_f.blocks[b].insts)
				{
					const auto& inst = m_f.insts[id];
					if(inst.op == Op::Call) continue; //memory handlers never change pointer fields (RAM base, page table, VU memory)
					else if(inst.op == Op::StoreField)
						written.push_back({inst.offset, inst.offset + ((inst.type == Type::V128) ? 16 : 4)});
					else if((inst.op == Op::StoreRef) || (inst.op == Op::StoreRefMasked))
					{
						if(RefOf(inst.a).kind == RefKind::Other) continue;
						uint32_t lo = 0, hi = 0;
						if(ContextRange(inst, lo, hi)) written.push_back({lo, hi});
						else anyContextWrite = true;
					}
				}
			}
			auto pointerKept = [&](uint32_t offset) {
				if(anyContextWrite) return false;
				for(const auto& [lo, hi] : written)
					if((offset < hi) && (lo < offset + sizeof(void*))) return false;
				return true;
			};
			typedef std::vector<uint32_t> KEY;
			std::map<KEY, std::vector<ValueId>> seen;
			for(uint32_t b : order)
			{
				for(ValueId id : m_f.blocks[b].insts)
				{
					auto& inst = m_f.insts[id];
					bool candidate = IsCseCandidate(inst.op) || ((inst.op == Op::LoadPtrField) && pointerKept(inst.offset));
					if(!candidate) continue;
					inst.a = Resolve(inst.a);
					inst.b = Resolve(inst.b);
					inst.c = Resolve(inst.c);
					KEY key = {static_cast<uint32_t>(inst.op), static_cast<uint32_t>(inst.type), static_cast<uint32_t>(inst.cond),
					           inst.mask, inst.scale, inst.imm, inst.a, inst.b, inst.c, inst.offset,
					           inst.cst[0], inst.cst[1], inst.cst[2], inst.cst[3]};
					auto& list = seen[key];
					bool replaced = false;
					for(ValueId other : list)
					{
						if(dominates(blockOf[other], b))
						{
							Replace(id, other);
							inst.op = Op::Nop;
							stats.cse++;
							replaced = true;
							break;
						}
					}
					if(!replaced) list.push_back(id);
				}
			}
		}

		//Across blocks: a block's end is covered where all of its successors' entries are (leaving the
		//function covers nothing). Loops: the greatest fixed point (a word is dead where every path
		//overwrites it before anything reads it or the function leaves), from 'every word stored
		//somewhere' down; the stores are removed once it is reached
		void DeadStoresGlobal(OPT_STATS& stats)
		{
			auto order = ReversePostOrder();
			WORD_SET all;
			for(const auto& block : m_f.blocks)
				for(ValueId id : block.insts)
				{
					const auto& inst = m_f.insts[id];
					if(inst.op != Op::StoreField) continue;
					uint32_t size = (inst.type == Type::V128) ? 16 : 4;
					for(uint32_t w = inst.offset; w < inst.offset + size; w += 4) all.insert(w);
				}
			std::vector<WORD_SET> entries(m_f.blocks.size(), all);
			std::vector<uint8_t> done(m_f.blocks.size(), 0);
			auto exitOf = [&](uint32_t b) {
				WORD_SET exit;
				bool first = true;
				for(uint32_t s : Successors(m_f.blocks[b]))
				{
					if(first)
					{
						exit = entries[s];
						first = false;
						continue;
					}
					exit &= entries[s];
				}
				return exit;
			};
			bool changed = !all.empty();
			for(int pass = 0; changed && (pass < 16); pass++)
			{
				changed = false;
				for(size_t n = order.size(); n-- > 0;)
				{
					uint32_t b = order[n];
					auto entry = DeadStores(m_f.blocks[b], stats, exitOf(b), false);
					if(entry != entries[b])
					{
						entries[b] = std::move(entry);
						changed = true;
					}
				}
			}
			if(changed)
			{
				//No fixed point (not seen): what a single pass without loops gives (nothing across back edges)
				for(auto& e : entries) e.clear();
				for(size_t n = order.size(); n-- > 0;)
				{
					uint32_t b = order[n];
					WORD_SET exit;
					bool first = true, back = false;
					for(uint32_t s : Successors(m_f.blocks[b]))
					{
						if(!done[s]) back = true;
						if(first)
						{
							exit = entries[s];
							first = false;
							continue;
						}
						exit &= entries[s];
					}
					if(back) exit.clear();
					entries[b] = DeadStores(m_f.blocks[b], stats, std::move(exit), false);
					done[b] = 1;
				}
			}
			for(uint32_t b : order)
			{
				DeadStores(m_f.blocks[b], stats, exitOf(b), true);
				done[b] = 1;
			}
			m_deadAtEntry = std::move(entries);
			m_deadAtEntryDone = std::move(done);
		}

		//Stores dead on one way out of a block (overwritten there before anything reads them) but not on
		//the other, when that other way only leaves the function (an exit path: no way back) and is
		//entered from this block only: moved to the start of that exit path. Traces check the quota in
		//every member and leave when it is spent; the registers, nPC and quota written before such a
		//check are then stored on that (cold) exit only
		bool SinkStores(OPT_STATS& stats)
		{
			size_t count = m_f.blocks.size();
			std::vector<uint32_t> preds(count, 0), predOf(count, ~0U);
			for(uint32_t b = 0; b < count; b++)
				for(uint32_t t : Successors(m_f.blocks[b]))
				{
					preds[t]++;
					predOf[t] = b; //(the only one, where preds[t] is 1)
				}
			//Exit paths: blocks from which every path leaves without coming back (no cycles)
			std::vector<uint8_t> exitOnly(count, 0);
			auto order = ReversePostOrder();
			for(size_t n = order.size(); n-- > 0;)
			{
				uint32_t b = order[n];
				const auto& insts = m_f.blocks[b].insts;
				if(insts.empty()) continue;
				const auto& last = m_f.insts[insts.back()];
				if((last.op == Op::Return) || (last.op == Op::ExitDyn))
				{
					exitOnly[b] = 1;
					continue;
				}
				auto succ = Successors(m_f.blocks[b]);
				bool all = !succ.empty();
				for(uint32_t t : succ) all = all && exitOnly[t] && (t != b);
				exitOnly[b] = all;
			}
			bool moved = false;
			for(uint32_t b = 0; b < count; b++)
			{
				auto& block = m_f.blocks[b];
				if(block.insts.empty()) continue;
				const auto& last = m_f.insts[block.insts.back()];
				if(last.op != Op::CondJmp) continue;
				uint32_t ways[2] = {last.target, last.next};
				if(ways[0] == ways[1]) continue;
				for(int side = 0; side < 2; side++)
				{
					uint32_t cold = ways[side], hot = ways[side ^ 1];
					if(!exitOnly[cold] || (preds[cold] != 1) || exitOnly[hot] || !m_deadAtEntryDone[hot]) continue;
					WORD_SET sinkable = m_deadAtEntry[hot];
					sinkable.Subtract(m_deadAtEntry[cold]);
					if(sinkable.empty()) continue;
					std::vector<ValueId> sunk;
					auto read = [&](uint32_t offset, uint32_t size) {
						for(uint32_t w = offset; w < offset + size; w += 4) sinkable.erase(w);
					};
					//This block, then (g_sinkThroughJumps) the blocks before it that only jump into the
					//next one scanned, each its only way in: one straight line ending in the branch
					std::vector<uint32_t> line = {b};
					if(g_sinkThroughJumps)
						for(;;)
						{
							uint32_t next = line.back();
							if((preds[next] != 1) || (line.size() >= 8)) break;
							uint32_t p = predOf[next];
							if((p == ~0U) || m_f.blocks[p].insts.empty() || (m_f.insts[m_f.blocks[p].insts.back()].op != Op::Jmp)) break;
							if(std::find(line.begin(), line.end(), p) != line.end()) break;
							line.push_back(p);
						}
					for(size_t l = 0; (l < line.size()) && !sinkable.empty(); l++)
					for(size_t n = m_f.blocks[line[l]].insts.size(); n-- > 0 && !sinkable.empty();)
					{
						auto& scan = m_f.blocks[line[l]];
						ValueId id = scan.insts[n];
						const auto& inst = m_f.insts[id];
						switch(inst.op)
						{
						case Op::StoreField:
						{
							uint32_t size = (inst.type == Type::V128) ? 16 : 4;
							bool all = true;
							for(uint32_t w = inst.offset; w < inst.offset + size; w += 4) all = all && sinkable.count(w);
							if(all)
							{
								sunk.push_back(id);
								scan.insts.erase(scan.insts.begin() + n);
							}
							else
							{
								read(inst.offset, size); //partly needed both ways: what it covers stays
							}
							break;
						}
						case Op::LoadField:
							read(inst.offset, (inst.type == Type::V128) ? 16 : 4);
							break;
						case Op::LoadRef:
						case Op::LoadRefMasked:
						case Op::StoreRef:
						case Op::StoreRefMasked:
						{
							auto ref = RefOf(inst.a);
							if(ref.kind == RefKind::Other) break;
							uint32_t lo = 0, hi = 0;
							if(ContextRange(inst, lo, hi)) read(lo, hi - lo);
							else sinkable.clear();
							break;
						}
						case Op::Call:
							if(g_contextFreeCall && g_contextFreeCall(m_f, inst)) break;
							sinkable.clear();
							break;
						case Op::ExitDyn:
						case Op::Return:
						case Op::Bail:
							sinkable.clear();
							break;
						case Op::GuestLoad:
						case Op::GuestStore:
							sinkable.RemoveIf([](uint32_t w) { return !IsGuestDataField(w, 4); });
							break;
						default:
							break;
						}
					}
					if(sunk.empty()) continue;
					//In their order, at the exit path's start
					auto& target = m_f.blocks[cold].insts;
					target.insert(target.begin(), sunk.rbegin(), sunk.rend());
					stats.storesSunk += static_cast<uint32_t>(sunk.size());
					moved = true;
					break; //this block's stores went one way
				}
			}
			return moved;
		}

		//Walking backwards: 4-byte words of the context overwritten later (and not read in between)
		WORD_SET DeadStores(CBlock& block, OPT_STATS& stats, WORD_SET covered, bool apply = true)
		{
			//Flag ring slots written later in this block, not read in between
			std::set<RING_KEY> ringCovered;
			auto readRings = [&](uint32_t offset, uint32_t size) {
				for(auto it = ringCovered.begin(); it != ringCovered.end();)
				{
					uint32_t base = std::get<0>(*it);
					bool overlaps = (base < offset + size) && (offset < base + RING_BYTES);
					it = overlaps ? ringCovered.erase(it) : std::next(it);
				}
			};
			auto read = [&](uint32_t offset, uint32_t size) {
				for(uint32_t w = offset; w < offset + size; w += 4) covered.erase(w);
				readRings(offset, size);
			};
			for(size_t n = block.insts.size(); n-- > 0;)
			{
				ValueId id = block.insts[n];
				auto& inst = m_f.insts[id];
				RING_KEY key;
				if(((inst.op == Op::LoadRef) || (inst.op == Op::StoreRef)) && RingKey(inst, key))
				{
					uint32_t base = std::get<0>(key);
					if(inst.op == Op::StoreRef)
					{
						if(ringCovered.count(key))
						{
							if(apply)
							{
								inst.op = Op::Nop;
								stats.storesRemoved++;
							}
							continue;
						}
						for(uint32_t w = base; w < base + RING_BYTES; w += 4) covered.erase(w);
						ringCovered.insert(key);
						continue;
					}
					//A slot read: what may be that slot is needed
					for(uint32_t w = base; w < base + RING_BYTES; w += 4) covered.erase(w);
					for(auto it = ringCovered.begin(); it != ringCovered.end();)
					{
						bool sameRing = std::get<0>(*it) == base;
						bool disjoint = (std::get<1>(*it) == std::get<1>(key)) && (std::get<2>(*it) != std::get<2>(key));
						it = (sameRing && !disjoint) ? ringCovered.erase(it) : std::next(it);
					}
					continue;
				}
				switch(inst.op)
				{
				case Op::StoreField:
				{
					uint32_t size = (inst.type == Type::V128) ? 16 : 4;
					bool dead = true;
					for(uint32_t w = inst.offset; w < inst.offset + size; w += 4) dead = dead && covered.count(w);
					if(dead)
					{
						if(apply)
						{
							inst.op = Op::Nop;
							stats.storesRemoved++;
						}
						break;
					}
					for(uint32_t w = inst.offset; w < inst.offset + size; w += 4) covered.insert(w);
					break;
				}
				case Op::LoadField:
					read(inst.offset, (inst.type == Type::V128) ? 16 : 4);
					break;
				case Op::LoadRef:
				case Op::LoadRefMasked:
				case Op::StoreRef:
				case Op::StoreRefMasked:
				{
					auto ref = RefOf(inst.a);
					if(ref.kind == RefKind::Other) break;
					uint32_t lo = 0, hi = 0;
					if(ContextRange(inst, lo, hi))
					{
						read(lo, hi - lo); //a store there is not a full overwrite either: kept
						break;
					}
					covered.clear(); //may read or write anything in the context
					ringCovered.clear();
					break;
				}
				case Op::Call:
					if(g_contextFreeCall && g_contextFreeCall(m_f, inst)) break;
					covered.clear();
					ringCovered.clear();
					break;
				case Op::ExitDyn:
				case Op::Return:
				case Op::Bail:
					covered.clear();
					ringCovered.clear();
					break;
				case Op::GuestLoad:
				case Op::GuestStore:
					//A memory handler may read system fields: stores to them before it are kept
					covered.RemoveIf([](uint32_t w) { return !IsGuestDataField(w, 4); });
					ringCovered.clear();
					break;
				default:
					break; //Jmp and CondJmp: the successors' entries, given
				}
			}
			return covered;
		}

		void DeadCode(OPT_STATS& stats)
		{
			std::vector<uint32_t> uses(m_f.insts.size(), 0);
			for(const auto& block : m_f.blocks)
			{
				for(ValueId id : block.insts)
				{
					const auto& inst = m_f.insts[id];
					if(inst.op == Op::Nop) continue;
					uses[inst.a]++;
					uses[inst.b]++;
					uses[inst.c]++;
					for(ValueId arg : inst.args) uses[arg]++;
				}
			}
			bool changed = true;
			while(changed)
			{
				changed = false;
				for(auto& block : m_f.blocks)
				{
					for(ValueId id : block.insts)
					{
						auto& inst = m_f.insts[id];
						if((inst.op == Op::Nop) || !IsPure(inst.op) || (uses[id] != 0)) continue;
						if(inst.a) uses[inst.a]--;
						if(inst.b) uses[inst.b]--;
						if(inst.c) uses[inst.c]--;
						inst.op = Op::Nop;
						stats.removed++;
						changed = true;
					}
				}
			}
			for(auto& block : m_f.blocks)
			{
				std::vector<ValueId> kept;
				for(ValueId id : block.insts)
					if(m_f.insts[id].op != Op::Nop) kept.push_back(id);
				block.insts.swap(kept);
			}
		}

		CFunction& m_f;
		std::vector<ValueId> m_replace;
		std::vector<WORD_SET> m_deadAtEntry; //DeadStoresGlobal: context words dead at each block's start
		std::vector<uint8_t> m_deadAtEntryDone;
		uint32_t m_guardOffset = 0; //ordered pipeTime compares folded: the entry guard's K
		bool m_driftKnown = false, m_driftOk = false;
		uint32_t m_drift = 0;
	};
}

bool VuRec::g_promoteFields = true;
thread_local void (*VuRec::g_passMark)(const char*) = nullptr;
thread_local bool VuRec::g_promoteStraight = false;
bool VuRec::g_splitConstVectorStores = true;
bool VuRec::g_phiConstFold = true;
bool VuRec::g_finiteMore = true;
bool VuRec::g_clampBeforeLane = true;
thread_local bool VuRec::g_noPromote = false;
thread_local bool VuRec::g_promoteAcrossCalls = false;
thread_local bool (*VuRec::g_contextFreeCall)(const CFunction&, const CInst&) = nullptr;
thread_local uint32_t VuRec::g_promoteMaxI32 = 0;
thread_local uint32_t VuRec::g_promoteMaxV128 = 0;
bool VuRec::g_splitSticky = false;
thread_local bool VuRec::g_sinkThroughJumps = false;

std::string VuRec::CheckSsa(const CFunction& f)
{
	//Reachable blocks, dominators (iterative), definition places
	size_t nb = f.blocks.size();
	std::vector<std::vector<uint32_t>> succs(nb), preds(nb);
	for(uint32_t b = 0; b < nb; b++)
	{
		if(f.blocks[b].insts.empty()) continue;
		const auto& last = f.insts[f.blocks[b].insts.back()];
		if(last.op == Op::Jmp) succs[b].push_back(last.target);
		if(last.op == Op::CondJmp)
		{
			succs[b].push_back(last.target);
			if(last.next != last.target) succs[b].push_back(last.next);
		}
		for(uint32_t s : succs[b]) preds[s].push_back(b);
	}
	std::vector<uint8_t> reach(nb, 0);
	std::vector<uint32_t> stack = {0};
	reach[0] = 1;
	while(!stack.empty())
	{
		uint32_t b = stack.back();
		stack.pop_back();
		for(uint32_t s : succs[b])
			if(!reach[s])
			{
				reach[s] = 1;
				stack.push_back(s);
			}
	}
	std::vector<std::vector<uint8_t>> dom(nb, std::vector<uint8_t>(nb, 1));
	dom[0].assign(nb, 0);
	dom[0][0] = 1;
	bool changed = true;
	while(changed)
	{
		changed = false;
		for(uint32_t b = 1; b < nb; b++)
		{
			if(!reach[b]) continue;
			std::vector<uint8_t> d(nb, 1);
			bool any = false;
			for(uint32_t p : preds[b])
			{
				if(!reach[p]) continue;
				any = true;
				for(size_t k = 0; k < nb; k++) d[k] = d[k] && dom[p][k];
			}
			if(!any) d.assign(nb, 0);
			d[b] = 1;
			if(d != dom[b])
			{
				dom[b] = d;
				changed = true;
			}
		}
	}
	std::vector<int32_t> defBlock(f.insts.size(), -1), defPos(f.insts.size(), -1);
	for(uint32_t b = 0; b < nb; b++)
		for(size_t n = 0; n < f.blocks[b].insts.size(); n++)
		{
			defBlock[f.blocks[b].insts[n]] = static_cast<int32_t>(b);
			defPos[f.blocks[b].insts[n]] = static_cast<int32_t>(n);
		}
	std::ostringstream out;
	auto check = [&](ValueId v, uint32_t useBlock, int32_t usePos, ValueId user) {
		if(!v) return;
		const auto& def = f.insts[v];
		if((def.op == Op::Const) || (def.op == Op::FieldRef) || (def.op == Op::CtxRef)) return; //placement-free
		if(defBlock[v] < 0)
		{
			out << "v" << user << " uses v" << v << " (" << OpName(def.op) << ") defined nowhere\n";
			return;
		}
		uint32_t db = static_cast<uint32_t>(defBlock[v]);
		bool ok = (db == useBlock) ? (defPos[v] < usePos) : (dom[useBlock][db] != 0);
		if(!ok)
			out << "v" << user << " (" << OpName(f.insts[user].op) << ", block " << useBlock << ") uses v" << v << " (" << OpName(def.op) << ", block " << db
			    << ") not before it\n";
	};
	for(uint32_t b = 0; b < nb; b++)
	{
		if(!reach[b]) continue;
		const auto& insts = f.blocks[b].insts;
		for(size_t n = 0; n < insts.size(); n++)
		{
			ValueId id = insts[n];
			const auto& i = f.insts[id];
			if(i.op == Op::Phi)
			{
				for(size_t k = 0; k < i.args.size(); k++)
				{
					uint32_t p = i.phiPreds[k];
					check(i.args[k], p, static_cast<int32_t>(f.blocks[p].insts.size()), id);
				}
				continue;
			}
			check(i.a, b, static_cast<int32_t>(n), id);
			check(i.b, b, static_cast<int32_t>(n), id);
			check(i.c, b, static_cast<int32_t>(n), id);
			for(ValueId arg : i.args) check(arg, b, static_cast<int32_t>(n), id);
		}
	}
	return out.str();
}

void VuRec::Optimize(CFunction& f, OPT_STATS& stats)
{
	COptimizer optimizer(f);
	optimizer.Run(stats);
}

size_t VuRec::CountInstructions(const CFunction& f)
{
	size_t count = 0;
	for(const auto& block : f.blocks) count += block.insts.size();
	return count;
}
