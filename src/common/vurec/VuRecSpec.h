#pragma once
// VuRec specialization (docs/VU_GPU_PATH.md): VU1 code from a block start (a loop header) run as
// Play's captured block IR, with the VU's pipeline bookkeeping (pipeTime, the flag rings' indexes and
// times, the FMAC write slots, Q/P counters) known at compile time. One function per "control
// state" (the key): every timing decision folds, data-dependent branches (VI tests, ...) stay
// branches, and the function stops back at the header (one loop iteration), at a block it cannot
// take (calls: XGKICK...; blocks not captured yet), or where the program leaves.
//
// The key: the control fields' values (nPC, delayed jump, exception, FMAC write slots, the flag
// rings' indexes, which Play keeps in 0..7) and the pipeline times relative to pipeTime. A time
// before pipeTime is "past" and one more than SPEC_FUTURE ahead is "far": each is one key value and
// folds as a range (a fold must hold over the whole range). The cycle quota folds as not running
// out; each function records the quota it needs and Run checks it. Data (VF, VI, ACC, Q/I/P/R,
// flags' values) is read from and written to the context as the IR does. Functions that never
// read a time word serve every key differing only there (aliases). The PC's self-check
// (VUREC_SPEC=<hex start> with --vurec-verify) replays the same blocks' raw IR and compares.
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "VuRecIr.h"

class CMIPS;

namespace VuRec
{
	//The captured (unoptimized) IR of the VU block starting at a micro address; null when not known
	using RawLookup = std::function<const CFunction*(uint32_t pc)>;

	struct SPEC_STATS
	{
		uint64_t functions = 0;     //specialized functions made
		uint64_t failed = 0;        //keys that could not be specialized
		uint64_t runs = 0;          //functions run
		uint64_t leavesContinue = 0, leavesStop = 0;
		uint64_t guardFails = 0;    //pipeTime near a wrap, or times out of range
		uint64_t keyLookups = 0;    //keys computed from the context (no static next key)
		uint64_t outInsts = 0;      //IR instructions made (before optimizing)
		uint64_t quotaStops = 0;    //stopped: the cycle quota could run out inside the next function
		uint64_t aliases = 0;       //keys run by the function of another key (unread words differ)
		uint64_t optInsts = 0;      //after
	};

	struct SPEC_LEAF
	{
		bool continues = false;     //back at the start address
		bool hasNextKey = false;    //the key after it is known at compile time
		std::vector<uint32_t> nextKey;
		uint32_t nextPc = 0;
		int32_t timeAdvance = 0;    //pipeTime after - before
		uint32_t blocks = 0;        //VU blocks run on its path
		std::string unknown;        //why the next key is not known
		struct SPEC_FUNCTION* next = nullptr; //cache of the next key's function
	};

	struct SPEC_FUNCTION
	{
		bool ok = false;
		std::string error;
		uint32_t start = 0;
		std::vector<uint32_t> key;
		CFunction ir;
		std::vector<SPEC_LEAF> leaves;
		uint32_t blocksMax = 0; //VU blocks on its longest path
		int64_t quotaMin = 0;   //cycleQuota (signed) it needs on entry: its folds took the quota as not running out
		std::shared_ptr<void> native; //back end code (Vita)
		SPEC_FUNCTION* body = nullptr; //an alias (the same function for a key differing only in words it does not read): runs body's IR
		std::vector<uint8_t> used;     //key words it depends on
		const CFunction& Ir() const { return body ? body->ir : ir; }
	};

	class CSpecializer
	{
	public:
		explicit CSpecializer(RawLookup lookup);
		~CSpecializer();

		//The key of the context's current state for a function starting at nPC; false: guards fail
		bool ComputeKey(const CMIPS&, std::vector<uint32_t>& key, std::string* why = nullptr) const;
		//The function for a key (made on first use; null: cannot be made)
		SPEC_FUNCTION* Get(uint32_t start, const std::vector<uint32_t>& key);
		//Runs specialized functions from the context's state (its nPC) while each ends back at the
		//start; at most maxRuns. Returns the number run (0: none; the context is unchanged then).
		//run: how a function is run (the PC: VuRecInterp). The leaf a function ended at is read
		//from the context word SpecLeafOffset() (scratch between VU blocks)
		uint32_t Run(CMIPS&, uint32_t maxRuns, const std::function<bool(SPEC_FUNCTION&, CMIPS&)>& run);

		static uint32_t SpecLeafOffset();
		SPEC_STATS stats;
		std::string Summary() const;
		bool dumpNext = false; //debug: Dump() of the next function made goes to vurec_spec_dump.txt
		uint64_t lastBlocks = 0; //VU blocks the last Run() ran

	private:
		struct IMPL;
		std::unique_ptr<IMPL> m_impl;
	};
}
