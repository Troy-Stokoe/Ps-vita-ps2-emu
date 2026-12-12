/*
 * vitaps2_pmuprobe.skprx: measuring only (vita-test-plan A4). One system call that lets the
 * calling thread use its own ARM performance counters.
 *
 * The Vita keeps the counters (and PMUSERENR) per thread, and retail firmware has no ScePerf
 * module for user programs, so the counters can only be set up and read by kernel code running
 * as the thread being measured. vitaps2PmuCall runs in the caller's context:
 *   op 0: program six event counters and the cycle counter for this thread, start them
 *   op 1: cycle counter; ops 2-7: event counters 0-5
 *   op 8: stop the counters it started
 *   op 12: all seven counters, the cycle counter first, copied to the second argument (28 bytes)
 *   op 0x1000 | counter << 8 | event: count another event on that counter (after op 0)
 * Events (Cortex-A9): 0x60 instruction-side stall cycles, 0x61 data-side stall cycles, 0x62 main
 * TLB miss stall cycles, 0x68 instructions renamed, 0x03 L1 data refills, 0x01 L1 instruction
 * refills. No hooks; only the performance monitor registers are touched.
 *
 * Called from user code through vitaps2_pmubridge.suprx (loaded after this module, so its import
 * of this library resolves; see src/vita/pmuprobe/pmubridge.c).
 */
#include <psp2kern/kernel/modulemgr.h>
#include <psp2kern/kernel/threadmgr.h>
#include <psp2kern/kernel/sysmem.h>
#include <stdint.h>

static const uint32_t g_events[6] = {0x60, 0x61, 0x62, 0x68, 0x03, 0x01};

static inline void select_counter(uint32_t i) { __asm__ volatile("mcr p15, 0, %0, c9, c12, 5" ::"r"(i)); __asm__ volatile("isb"); }

uint32_t vitaps2PmuCall(uint32_t op, void *user)
{
	uint32_t value = 0;
	if(op == 9) return ksceKernelGetThreadId(); //which thread the call ran as
	if(op == 0)
	{
		__asm__ volatile("mrc p15, 0, %0, c9, c12, 0" : "=r"(value));
		uint32_t pmcr = value;
		for(uint32_t i = 0; i < 6; i++)
		{
			select_counter(i);
			__asm__ volatile("mcr p15, 0, %0, c9, c13, 1" ::"r"(g_events[i]));
		}
		__asm__ volatile("mcr p15, 0, %0, c9, c12, 0" ::"r"((pmcr | 1u) & ~8u)); //enabled, cycle counter every cycle
		__asm__ volatile("mcr p15, 0, %0, c9, c12, 1" ::"r"(0x8000003Fu));
		return pmcr; //what it was (N = counters in bits 11-15)
	}
	if(op == 1)
	{
		__asm__ volatile("mrc p15, 0, %0, c9, c13, 0" : "=r"(value));
		return value;
	}
	if(op >= 2 && op <= 7)
	{
		select_counter(op - 2);
		__asm__ volatile("mrc p15, 0, %0, c9, c13, 2" : "=r"(value));
		return value;
	}
	if((op & 0xFFFFF800u) == 0x1000u) //0x1000 | counter << 8 | event: another event on a counter (after op 0)
	{
		select_counter((op >> 8) & 7);
		__asm__ volatile("mcr p15, 0, %0, c9, c13, 1" ::"r"(op & 0xFFu));
		return 0;
	}
	if(op == 12) //all seven counters (cycle counter first) into user memory, 28 bytes
	{
		uint32_t counters[7];
		__asm__ volatile("mrc p15, 0, %0, c9, c13, 0" : "=r"(counters[0]));
		for(uint32_t i = 0; i < 6; i++)
		{
			select_counter(i);
			__asm__ volatile("mrc p15, 0, %0, c9, c13, 2" : "=r"(counters[i + 1]));
		}
		return (uint32_t)ksceKernelMemcpyKernelToUser(user, counters, sizeof(counters));
	}
	if(op == 8)
	{
		__asm__ volatile("mcr p15, 0, %0, c9, c12, 2" ::"r"(0x8000003Fu));
		return 0;
	}
	return 0xFFFFFFFFu;
}

void _start() __attribute__((weak, alias("module_start")));
int module_start(SceSize args, void *argp)
{
	(void)args;
	(void)argp;
	return SCE_KERNEL_START_SUCCESS;
}

int module_stop(SceSize args, void *argp)
{
	(void)args;
	(void)argp;
	return SCE_KERNEL_STOP_SUCCESS;
}
