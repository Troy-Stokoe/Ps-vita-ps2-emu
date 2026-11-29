// VuRec optimization passes (docs/VU_RECOMPILER.md). Each keeps the function's results exactly the
// same; the verification harness checks the optimized function against the existing JIT.
#include "VuRecOpt.h"
#include <map>
#include <set>
#include <vector>

using namespace VuRec;

namespace
{
	bool IsPure(Op op)
	{
		switch(op)
		{
		case Op::StoreField:
		case Op::StoreRef:
		case Op::StoreRefMasked:
		case Op::Call:
		case Op::Jmp:
		case Op::CondJmp:
		case Op::ExitDyn:
		case Op::Return:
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
			for(int pass = 0; pass < 3; pass++)
			{
				for(auto& block : m_f.blocks) ForwardFields(block, stats);
				Rewrite();
				for(auto& block : m_f.blocks) Fold(block, stats);
				Rewrite();
			}
			for(auto& block : m_f.blocks) DeadStores(block, stats);
			DeadCode(stats);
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

		void ForwardFields(CBlock& block, OPT_STATS& stats)
		{
			std::map<uint32_t, KNOWN> known;
			auto forgetOverlapping = [&](uint32_t offset, uint32_t size) {
				for(auto it = known.begin(); it != known.end();)
				{
					bool overlaps = (it->first < offset + size) && (offset < it->first + it->second.size);
					it = overlaps ? known.erase(it) : std::next(it);
				}
			};
			for(size_t n = 0; n < block.insts.size(); n++)
			{
				ValueId id = block.insts[n];
				auto& inst = m_f.insts[id];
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
						bool done = false;
						for(const auto& [offset, k] : known)
						{
							if((k.size == 16) && (inst.offset >= offset) && (inst.offset < offset + 16) && (((inst.offset - offset) & 3) == 0))
							{
								inst.op = Op::MdExtract;
								inst.a = k.value;
								inst.imm = static_cast<uint8_t>((inst.offset - offset) / 4);
								stats.lanesExtracted++;
								done = true;
								break;
							}
						}
						if(done) break;
					}
					forgetOverlapping(inst.offset, size);
					known[inst.offset] = {id, size};
					break;
				}
				case Op::StoreField:
				{
					uint32_t size = (inst.type == Type::V128) ? 16 : 4;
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
					//Anywhere in the context
					known.clear();
					break;
				}
				case Op::Call:
					known.clear();
					break;
				default:
					break;
				}
			}
		}

		void Fold(CBlock& block, OPT_STATS& stats)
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
				switch(inst.op)
				{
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
					if(ka && kb) toConst(ca & cb);
					else if((kb && (cb == 0)) || (ka && (ca == 0))) toConst(0);
					else if(kb && (cb == 0xFFFFFFFF)) toValue(inst.a);
					break;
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
					//Both sides "x + constant" with the same x (pipeTime + offsets): decided now
					ValueId xa = inst.a, xb = inst.b;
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
					if(xa != xb) break;
					//Same base (x + oa against x + ob): only equality is exact whatever x is (the
					//ordered forms wrap around with x; pipeTime does after ~2^31 cycles). Ordered
					//compares are left to a guarded version of the function (to come)
					if(!(ka && kb) && (inst.cond != Cond::EQ) && (inst.cond != Cond::NE)) break;
					int32_t sa = static_cast<int32_t>(oa), sb = static_cast<int32_t>(ob);
					bool result = false;
					switch(inst.cond)
					{
					case Cond::EQ: result = oa == ob; break;
					case Cond::NE: result = oa != ob; break;
					case Cond::LT: result = sa < sb; break;
					case Cond::LE: result = sa <= sb; break;
					case Cond::GT: result = sa > sb; break;
					case Cond::GE: result = sa >= sb; break;
					default:
						if(!(ka && kb)) goto noFold;
						switch(inst.cond)
						{
						case Cond::BL: result = oa < ob; break;
						case Cond::BE: result = oa <= ob; break;
						case Cond::AB: result = oa > ob; break;
						case Cond::AE: result = oa >= ob; break;
						default: goto noFold;
						}
					}
					toConst(result ? 1 : 0);
				noFold:
					break;
				}
				case Op::Select:
					if(ka) toValue(ca ? inst.b : inst.c);
					else if(inst.b == inst.c) toValue(inst.b);
					break;
				case Op::CondJmp:
				{
					if(ka && kb)
					{
						bool taken = false;
						int32_t sa = static_cast<int32_t>(ca), sb = static_cast<int32_t>(cb);
						switch(inst.cond)
						{
						case Cond::EQ: taken = ca == cb; break;
						case Cond::NE: taken = ca != cb; break;
						case Cond::BL: taken = ca < cb; break;
						case Cond::BE: taken = ca <= cb; break;
						case Cond::AB: taken = ca > cb; break;
						case Cond::AE: taken = ca >= cb; break;
						case Cond::LT: taken = sa < sb; break;
						case Cond::LE: taken = sa <= sb; break;
						case Cond::GT: taken = sa > sb; break;
						case Cond::GE: taken = sa >= sb; break;
						default: break;
						}
						inst.op = Op::Jmp;
						inst.target = taken ? inst.target : inst.next;
						inst.a = inst.b = 0;
						stats.branchesFolded++;
					}
					break;
				}
				default:
					break;
				}
			}
		}

		//A field store overwritten later in the same block, with nothing that could read it in between
		void DeadStores(CBlock& block, OPT_STATS& stats)
		{
			//Walking backwards: bytes overwritten later (and not read in between)
			std::set<uint32_t> covered; //4-byte words of the context
			auto read = [&](uint32_t offset, uint32_t size) {
				for(uint32_t w = offset; w < offset + size; w += 4) covered.erase(w);
			};
			for(size_t n = block.insts.size(); n-- > 0;)
			{
				ValueId id = block.insts[n];
				auto& inst = m_f.insts[id];
				switch(inst.op)
				{
				case Op::StoreField:
				{
					uint32_t size = (inst.type == Type::V128) ? 16 : 4;
					bool dead = true;
					for(uint32_t w = inst.offset; w < inst.offset + size; w += 4) dead = dead && covered.count(w);
					if(dead)
					{
						inst.op = Op::Nop;
						stats.storesRemoved++;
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
					covered.clear(); //may read or write anything in the context
					break;
				}
				case Op::Call:
				case Op::Jmp:
				case Op::CondJmp:
				case Op::ExitDyn:
				case Op::Return:
					covered.clear();
					break;
				default:
					break;
				}
			}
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
	};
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
