#pragma once

// PC runner --vu1-capture DIR: snapshots of VU1 program runs for the VU1 kernel lifter's coverage test
// (design-vu1.md, test plan E0). For every program (start address and micro memory contents) it keeps
// the cycles and runs, and up to MAX_SNAPSHOTS runs in full: micro memory, data memory and registers
// before the run, data memory after it. Inline VU1 only (the hook runs on the emulation thread).
// Files: DIR/vu1cap_<hash>_<addr>_<n>.bin, DIR/vu1cap.txt (one line a program).

#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include "EmuProfile.h"
#include "ee/Vpu.h"
#include "ee/Vif.h"

namespace Vu1Capture
{
	enum
	{
		MAX_SNAPSHOTS = 6,
		MICRO_SIZE = 0x4000,
		DATA_SIZE = 0x4000,
	};
	struct HEADER
	{
		char magic[8]; //"VU1CAP1"
		uint32 address, top, itop, unused;
		uint32 vf[32][4];
		uint32 acc[4];
		uint32 vi[16];
		uint32 q, i, p, r;
		uint64 cycles; //this run
		uint32 finished, reserved;
	};
	struct PROGRAM
	{
		uint64 runs = 0, cycles = 0, unfinished = 0;
		uint32 saved = 0;
	};
	inline std::string g_dir;
	inline std::map<std::pair<uint64, uint32>, PROGRAM> g_programs;
	inline struct
	{
		bool armed = false;
		uint64 key = 0, cyclesBefore = 0;
		uint32 address = 0;
		bool save = false;
		HEADER header;
		std::vector<uint8> micro, before;
	} g_run;

	inline uint64 Hash(const uint8* data, size_t size)
	{
		uint64 hash = 1469598103934665603ull;
		auto words = reinterpret_cast<const uint64*>(data);
		for(size_t n = 0; n < size / 8; n++)
		{
			hash ^= words[n];
			hash *= 1099511628211ull;
			hash ^= hash >> 31;
		}
		return hash;
	}

	inline void Hook(CVpu& vpu, uint32 address, bool before)
	{
		auto& r = g_run;
		uint32 index = (address >> 3) & 2047;
		if(before)
		{
			const uint8* micro = vpu.GetMicroMemory();
			r.key = Hash(micro, MICRO_SIZE);
			r.address = address;
			r.armed = true;
			r.cyclesBefore = EmuProfile::g_vu1Programs.cycles[index];
			auto& program = g_programs[{r.key, address}];
			//The first runs, then one in 512 (later scenes, other batch shapes)
			r.save = (program.saved < MAX_SNAPSHOTS) && ((program.saved < 3) || ((program.runs % 512) == 511));
			if(!r.save) return;
			auto& state = vpu.GetContext().m_State;
			HEADER& h = r.header;
			std::memset(&h, 0, sizeof(h));
			std::memcpy(h.magic, "VU1CAP1", 8);
			h.address = address;
			h.top = vpu.GetVif().GetTOP();
			h.itop = vpu.GetVif().GetITOP();
			std::memcpy(h.vf, state.nCOP2, sizeof(h.vf));
			std::memcpy(h.acc, &state.nCOP2A, sizeof(h.acc));
			for(int n = 0; n < 16; n++) h.vi[n] = state.nCOP2VI[n] & 0xFFFF;
			h.q = state.nCOP2Q;
			h.i = state.nCOP2I;
			h.p = state.nCOP2P;
			h.r = state.nCOP2R;
			r.micro.assign(micro, micro + MICRO_SIZE);
			r.before.assign(vpu.GetVuMemory(), vpu.GetVuMemory() + DATA_SIZE);
			return;
		}
		if(!r.armed || (r.address != address)) return;
		r.armed = false;
		auto& program = g_programs[{r.key, address}];
		uint64 cycles = EmuProfile::g_vu1Programs.cycles[index] - r.cyclesBefore;
		bool finished = vpu.GetContext().m_State.nHasException != 0 || !vpu.IsVuRunning();
		program.runs++;
		program.cycles += cycles;
		if(!finished) program.unfinished++;
		if(!r.save || g_dir.empty()) return;
		r.header.cycles = cycles;
		r.header.finished = finished ? 1 : 0;
		char name[512];
		std::snprintf(name, sizeof(name), "%s/vu1cap_%016llx_%04x_%u.bin", g_dir.c_str(), static_cast<unsigned long long>(r.key), address, program.saved);
		if(std::FILE* file = std::fopen(name, "wb"))
		{
			std::fwrite(&r.header, sizeof(r.header), 1, file);
			std::fwrite(r.micro.data(), 1, MICRO_SIZE, file);
			std::fwrite(r.before.data(), 1, DATA_SIZE, file);
			std::fwrite(vpu.GetVuMemory(), 1, DATA_SIZE, file);
			std::fclose(file);
			program.saved++;
		}
	}

	inline void Write()
	{
		if(g_dir.empty()) return;
		std::string path = g_dir + "/vu1cap.txt";
		if(std::FILE* file = std::fopen(path.c_str(), "w"))
		{
			uint64 total = 0;
			for(const auto& p : g_programs) total += p.second.cycles;
			std::fprintf(file, "hash address runs cycles share unfinished snapshots (VU1 cycles in all: %llu)\n", static_cast<unsigned long long>(total));
			std::vector<std::pair<std::pair<uint64, uint32>, PROGRAM>> sorted(g_programs.begin(), g_programs.end());
			std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.second.cycles > b.second.cycles; });
			for(const auto& p : sorted)
			{
				std::fprintf(file, "%016llx 0x%04X %llu %llu %.2f%% %llu %u\n", static_cast<unsigned long long>(p.first.first), p.first.second,
				             static_cast<unsigned long long>(p.second.runs), static_cast<unsigned long long>(p.second.cycles),
				             total ? 100.0 * p.second.cycles / total : 0.0, static_cast<unsigned long long>(p.second.unfinished), p.second.saved);
			}
			std::fclose(file);
		}
	}
}
