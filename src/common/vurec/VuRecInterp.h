#pragma once
#include <vector>
#include "VuRecIr.h"

class CMIPS;

namespace VuRec
{
	//EeRec verification: guest memory stores kept here instead of written (loads see them); an
	//access that would reach a handler (unmapped page) sets slowPath and does nothing
	struct GUEST_TRACE
	{
		struct STORE
		{
			uint8_t* host;
			uint32_t size;
			uint8_t bytes[16];
		};
		std::vector<STORE> stores;
		bool slowPath = false;
	};
	extern thread_local GUEST_TRACE* g_guestTrace;
	//Debugging: each block entered (its index), with the VU's VI registers then
	struct BLOCK_TRACE
	{
		uint32_t block;
		uint32_t vi[16];
	};
	extern thread_local std::vector<BLOCK_TRACE>* g_blockTrace;

	//Runs a function on a VU context, with the semantics of the PC's Jitter back end (x86: SSE
	//arithmetic in the thread's MXCSR mode, cvtt* giving 0x80000000 out of range, minps/maxps
	//operand rules). The reference the compiled code is checked against on the PC.
	//blockCounts (optional, one per block): incremented for each block run. false: the function
	//bailed out (Op::Bail) before changing anything
	bool Interpret(const CFunction&, CMIPS&, std::vector<uint64_t>* blockCounts = nullptr, std::vector<uint32_t>* finalValues = nullptr);
}
