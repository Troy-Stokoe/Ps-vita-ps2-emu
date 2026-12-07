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
#include <cstdlib>
#include <new>
#include <psp2/kernel/threadmgr.h>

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

	inline void* AllocateLarge(size_t size)
	{
		void* result = std::malloc(size);
		if(!result) throw std::bad_alloc();
		return result;
	}

	//(under the lock) A new chunk for a class: false when malloc has no slab
	bool NewChunk(uint32_t sizeClass)
	{
		if(g_slabChunks == 0)
		{
			if(g_slabFailed) return false;
			auto raw = static_cast<uint8_t*>(std::malloc(SLAB_CHUNKS * CHUNK_SIZE + CHUNK_SIZE));
			if(!raw)
			{
				g_slabFailed = true;
				return false;
			}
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

	inline void* Allocate(size_t size)
	{
		if(size == 0) size = 1;
		if(size > SMALL_MAX)
		{
			g_largeAllocations.fetch_add(1, std::memory_order_relaxed);
			return AllocateLarge(size);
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
		return AllocateLarge(size);
	}

	inline void Free(void* ptr)
	{
		if(!ptr) return;
		uint32_t tag = g_chunkClass[reinterpret_cast<uintptr_t>(ptr) >> CHUNK_SHIFT];
		if(tag == 0)
		{
			std::free(ptr);
			return;
		}
		auto block = static_cast<FREE_BLOCK*>(ptr);
		CSpinLock lock;
		block->next = g_free[tag - 1];
		g_free[tag - 1] = block;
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
	return Allocate(size);
}

void* operator new[](size_t size)
{
	return Allocate(size);
}

void* operator new(size_t size, const std::nothrow_t&) noexcept
{
	try
	{
		return Allocate(size);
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
		return Allocate(size);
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
