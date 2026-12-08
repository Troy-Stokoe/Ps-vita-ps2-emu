// Replacement for the global operator new/delete on the Vita.
//
// newlib's malloc takes a kernel lock on every call (about 1.3us measured on
// the hardware). Play!'s recompiler allocates constantly while compiling a
// block (statement lists, symbol maps, shared pointers): that alone made
// compiling a block take milliseconds. Small allocations are served from free
// lists by size class instead, behind a spinlock (one atomic exchange when
// uncontended).
//
// Small blocks live in 256 KB chunks, each holding one size class, carved
// from 4 MB slabs as a class needs more (7 Dec 2026: one fixed 512 KB region per
// class filled during RE4's boot, and from then on hundreds of thousands of
// small blocks went to malloc). A table of every chunk of the 32-bit address
// space says which class a chunk holds, so delete finds the class from the
// address and needs no header: pointers outside the chunks go to free(),
// which keeps code that frees malloc memory with delete working. No
// thread_local: operator new runs during static initialization, before the
// Vita's emulated TLS works. Chunks never shrink.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <utility>
#include <psp2/kernel/threadmgr.h>

//-Wl,--wrap (cmake/VitaApp.cmake): the C library's own
extern "C" void* __real_malloc(size_t);
extern "C" void __real_free(void*);
extern "C" void* __real_realloc(void*, size_t);
extern "C" void* __real_calloc(size_t, size_t);
extern "C" void* __real_memalign(size_t, size_t);

namespace
{
	constexpr size_t GRANULE = 8;
	constexpr size_t SMALL_MAX = 256;
	constexpr size_t CLASS_COUNT = SMALL_MAX / GRANULE;
	constexpr uint32_t CHUNK_SHIFT = 18;
	constexpr size_t CHUNK_SIZE = size_t(1) << CHUNK_SHIFT; //256 KB
	constexpr size_t SLAB_CHUNKS = 16; //4 MB from malloc at a time
	static_assert(sizeof(void*) == 4, "the chunk table covers a 32-bit address space");

	struct FREE_BLOCK
	{
		FREE_BLOCK* next;
	};

	//Zero-initialized (constant initialization): usable before any constructor runs.
	uint8_t g_chunkClass[size_t(1) << (32 - CHUNK_SHIFT)]; //per chunk of the address space: class + 1, 0: not ours
	uint8_t* g_slab; //chunks not handed out yet
	size_t g_slabChunks;
	bool g_slabFailed;
	FREE_BLOCK* g_free[CLASS_COUNT];
	uint8_t* g_bump[CLASS_COUNT]; //the class's newest chunk: next free byte and end
	uint8_t* g_bumpEnd[CLASS_COUNT];
	uint32_t g_classChunks[CLASS_COUNT];
	std::atomic_flag g_lock = ATOMIC_FLAG_INIT;
	//(counters for FastNewStats: small blocks malloc served (no slab), waits for the lock)
	std::atomic<uint32_t> g_smallFallbacks{0}, g_largeAllocations{0}, g_lockSleeps{0};

	class CSpinLock
	{
	public:
		CSpinLock()
		{
			//Threads of different priorities share cores: a spinning thread must
			//let a lower priority lock holder run.
			for(unsigned int spins = 0; g_lock.test_and_set(std::memory_order_acquire); spins++)
			{
				if(spins >= 64)
				{
					g_lockSleeps.fetch_add(1, std::memory_order_relaxed);
					sceKernelDelayThread(1);
				}
			}
		}
		~CSpinLock()
		{
			g_lock.clear(std::memory_order_release);
		}
	};

	//alloc_track: blocks over 256 bytes live now (operator new, malloc, realloc, calloc, memalign; FastNew
	//slabs) with the address the allocation returns to; FastNewBigReport lists the callers holding the most
	constexpr size_t BIG_MIN = SMALL_MAX + 1;
	constexpr uint32_t BIG_SLOTS = 1 << 16;
	struct BIG_BLOCK
	{
		void* ptr;
		uint32_t size;
		void* caller;
	};
	BIG_BLOCK g_big[BIG_SLOTS];
	std::atomic_flag g_bigLock = ATOMIC_FLAG_INIT;
	std::atomic<uint32_t> g_bigDropped{0};

	//(open addressing by address, linear probing)
	std::atomic<uint32_t> g_bigLive{0};
	bool g_bigTrack = false; //alloc_track: off, nothing is noted (no lock, no table)
	inline uint32_t BigHash(void* ptr)
	{
		return (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ptr) >> 4) * 2654435761u) >> 16; //16 bits
	}

	void NoteBig(void* ptr, size_t size, void* caller)
	{
		if(!g_bigTrack) return;
		while(g_bigLock.test_and_set(std::memory_order_acquire)) sceKernelDelayThread(1);
		uint32_t slot = BigHash(ptr), probes = 0;
		while(g_big[slot].ptr && (probes < BIG_SLOTS)) slot = (slot + 1) & (BIG_SLOTS - 1), probes++;
		if(probes < BIG_SLOTS)
		{
			g_big[slot] = {ptr, static_cast<uint32_t>(size), caller};
			g_bigLive.fetch_add(1, std::memory_order_relaxed);
		}
		else
			g_bigDropped.fetch_add(1, std::memory_order_relaxed);
		g_bigLock.clear(std::memory_order_release);
	}

	void ForgetBig(void* ptr)
	{
		if(g_bigLive.load(std::memory_order_relaxed) == 0) return;
		while(g_bigLock.test_and_set(std::memory_order_acquire)) sceKernelDelayThread(1);
		for(uint32_t slot = BigHash(ptr), probes = 0; g_big[slot].ptr && (probes < BIG_SLOTS); slot = (slot + 1) & (BIG_SLOTS - 1), probes++)
		{
			if(g_big[slot].ptr != ptr) continue;
			//Backward-shift deletion: entries after it that probed past this slot move back
			uint32_t hole = slot;
			for(uint32_t next = (hole + 1) & (BIG_SLOTS - 1); g_big[next].ptr; next = (next + 1) & (BIG_SLOTS - 1))
			{
				uint32_t home = BigHash(g_big[next].ptr);
				bool stays = (hole <= next) ? ((hole < home) && (home <= next)) : ((hole < home) || (home <= next));
				if(stays) continue;
				g_big[hole] = g_big[next];
				hole = next;
			}
			g_big[hole].ptr = nullptr;
			g_bigLive.fetch_sub(1, std::memory_order_relaxed);
			break;
		}
		g_bigLock.clear(std::memory_order_release);
	}

	__attribute__((noinline)) void* AllocateLarge(size_t size, void* caller)
	{
		void* result = __real_malloc(size);
		if(!result) throw std::bad_alloc();
		if(size >= BIG_MIN) NoteBig(result, size, caller);
		return result;
	}

	//(under the lock) A new chunk for a class: false when malloc has no slab
	bool NewChunk(uint32_t sizeClass)
	{
		if(g_slabChunks == 0)
		{
			if(g_slabFailed) return false;
			auto raw = static_cast<uint8_t*>(__real_malloc(SLAB_CHUNKS * CHUNK_SIZE + CHUNK_SIZE));
			if(!raw)
			{
				g_slabFailed = true;
				return false;
			}
			NoteBig(raw, SLAB_CHUNKS * CHUNK_SIZE + CHUNK_SIZE, reinterpret_cast<void*>(&NewChunk)); //(slabs: caller NewChunk)
			//(the space before the first aligned chunk and after the last stays unused)
			g_slab = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(raw) + CHUNK_SIZE - 1) & ~(uintptr_t(CHUNK_SIZE) - 1));
			g_slabChunks = SLAB_CHUNKS;
		}
		uint8_t* chunk = g_slab;
		g_slab += CHUNK_SIZE;
		g_slabChunks--;
		g_chunkClass[reinterpret_cast<uintptr_t>(chunk) >> CHUNK_SHIFT] = static_cast<uint8_t>(sizeClass + 1);
		g_bump[sizeClass] = chunk;
		g_bumpEnd[sizeClass] = chunk + CHUNK_SIZE;
		g_classChunks[sizeClass]++;
		return true;
	}

	inline void* Allocate(size_t size, void* caller)
	{
		if(size == 0) size = 1;
		if(size > SMALL_MAX)
		{
			g_largeAllocations.fetch_add(1, std::memory_order_relaxed);
			return AllocateLarge(size, caller);
		}
		uint32_t sizeClass = static_cast<uint32_t>((size - 1) / GRANULE);
		size_t blockSize = (sizeClass + 1) * GRANULE;
		{
			CSpinLock lock;
			if(FREE_BLOCK* block = g_free[sizeClass])
			{
				g_free[sizeClass] = block->next;
				return block;
			}
			if((g_bump[sizeClass] + blockSize <= g_bumpEnd[sizeClass]) || NewChunk(sizeClass))
			{
				void* result = g_bump[sizeClass];
				g_bump[sizeClass] += blockSize;
				return result;
			}
		}
		g_smallFallbacks.fetch_add(1, std::memory_order_relaxed);
		return AllocateLarge(size, caller);
	}

	inline void Free(void* ptr)
	{
		if(!ptr) return;
		uint32_t tag = g_chunkClass[reinterpret_cast<uintptr_t>(ptr) >> CHUNK_SHIFT];
		if(tag == 0)
		{
			std::free(ptr); //(__wrap_free forgets it)
			return;
		}
		auto block = static_cast<FREE_BLOCK*>(ptr);
		CSpinLock lock;
		block->next = g_free[tag - 1];
		g_free[tag - 1] = block;
	}
}

//Live blocks over 256 bytes by caller, most bytes first: one line, at most 16 callers as
//caller:KB:count. The callers' addresses are run time ones: FastNewBigReport's own address comes
//first (base=) to place them in the ELF (addr2line).
void FastNewBigReport(char* text, size_t size)
{
	struct CALLER
	{
		void* caller;
		uint32_t bytes, count;
	};
	constexpr uint32_t CALLER_SLOTS = 2048;
	static CALLER callers[CALLER_SLOTS];
	for(auto& c : callers) c = {nullptr, 0, 0};
	uint64_t totalBytes = 0;
	uint32_t live = 0, lost = 0;
	while(g_bigLock.test_and_set(std::memory_order_acquire)) sceKernelDelayThread(1);
	for(uint32_t slot = 0; slot < BIG_SLOTS; slot++)
	{
		if(!g_big[slot].ptr) continue;
		live++;
		totalBytes += g_big[slot].size;
		uint32_t c = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(g_big[slot].caller)) * 2654435761u) >> 21, probes = 0;
		while(callers[c].caller && (callers[c].caller != g_big[slot].caller) && (probes < CALLER_SLOTS)) c = (c + 1) & (CALLER_SLOTS - 1), probes++;
		if(probes == CALLER_SLOTS)
		{
			lost++;
			continue;
		}
		callers[c].caller = g_big[slot].caller;
		callers[c].bytes += g_big[slot].size;
		callers[c].count++;
	}
	g_bigLock.clear(std::memory_order_release);
	size_t used = std::snprintf(text, size, "base=%p total=%uKB blocks=%u dropped=%u lost=%u", reinterpret_cast<void*>(&FastNewBigReport),
	                            static_cast<uint32_t>(totalBytes / 1024), live, g_bigDropped.load(), lost);
	for(uint32_t n = 0; (n < 16) && (used < size); n++)
	{
		uint32_t best = CALLER_SLOTS;
		for(uint32_t c = 0; c < CALLER_SLOTS; c++)
			if(callers[c].caller && ((best == CALLER_SLOTS) || (callers[c].bytes > callers[best].bytes))) best = c;
		if(best == CALLER_SLOTS) break;
		used += std::snprintf(text + used, size - used, " %p:%u:%u", callers[best].caller, callers[best].bytes / 1024, callers[best].count);
		callers[best].caller = nullptr;
	}
}

//What the allocator did so far (perf notes): small blocks from malloc, large blocks, lock waits, and the
//class holding the most chunks (its KB)
void FastNewStats(uint32_t& smallFallbacks, uint32_t& largeAllocations, uint32_t& lockSleeps, uint32_t& fullestClass, uint32_t& fullestUsed)
{
	smallFallbacks = g_smallFallbacks.load(std::memory_order_relaxed);
	largeAllocations = g_largeAllocations.load(std::memory_order_relaxed);
	lockSleeps = g_lockSleeps.load(std::memory_order_relaxed);
	fullestClass = 0;
	fullestUsed = 0;
	for(uint32_t c = 0; c < CLASS_COUNT; c++)
		if(g_classChunks[c] * CHUNK_SIZE > fullestUsed)
		{
			fullestUsed = g_classChunks[c] * static_cast<uint32_t>(CHUNK_SIZE);
			fullestClass = c;
		}
}

void* operator new(size_t size)
{
	return Allocate(size, __builtin_return_address(0));
}

void* operator new[](size_t size)
{
	return Allocate(size, __builtin_return_address(0));
}

void* operator new(size_t size, const std::nothrow_t&) noexcept
{
	try
	{
		return Allocate(size, __builtin_return_address(0));
	}
	catch(...)
	{
		return nullptr;
	}
}

void* operator new[](size_t size, const std::nothrow_t&) noexcept
{
	try
	{
		return Allocate(size, __builtin_return_address(0));
	}
	catch(...)
	{
		return nullptr;
	}
}

void operator delete(void* ptr) noexcept
{
	Free(ptr);
}

void operator delete[](void* ptr) noexcept
{
	Free(ptr);
}

void operator delete(void* ptr, size_t) noexcept
{
	Free(ptr);
}

void operator delete[](void* ptr, size_t) noexcept
{
	Free(ptr);
}

void operator delete(void* ptr, const std::nothrow_t&) noexcept
{
	Free(ptr);
}

void operator delete[](void* ptr, const std::nothrow_t&) noexcept
{
	Free(ptr);
}

//malloc and its kin (linked with -Wl,--wrap): blocks over 256 bytes are noted with their caller
extern "C" void* __wrap_malloc(size_t size)
{
	void* result = __real_malloc(size);
	if(result && (size >= BIG_MIN)) NoteBig(result, size, __builtin_return_address(0));
	return result;
}

extern "C" void __wrap_free(void* ptr)
{
	if(ptr) ForgetBig(ptr);
	__real_free(ptr);
}

extern "C" void* __wrap_realloc(void* ptr, size_t size)
{
	void* result = __real_realloc(ptr, size);
	if(result || (size == 0))
	{
		if(ptr) ForgetBig(ptr);
		if(result && (size >= BIG_MIN)) NoteBig(result, size, __builtin_return_address(0));
	}
	return result;
}

extern "C" void* __wrap_calloc(size_t count, size_t size)
{
	void* result = __real_calloc(count, size);
	if(result && (count * size >= BIG_MIN)) NoteBig(result, count * size, __builtin_return_address(0));
	return result;
}

extern "C" void* __wrap_memalign(size_t alignment, size_t size)
{
	void* result = __real_memalign(alignment, size);
	if(result && (size >= BIG_MIN)) NoteBig(result, size, __builtin_return_address(0));
	return result;
}

//alloc_track (config): note blocks over 256 bytes from now on (bigalloc.txt)
void FastNewSetTracking(bool track)
{
	g_bigTrack = track;
}

bool FastNewTracking()
{
	return g_bigTrack;
}
