/*
 * vitaps2_pmubridge.suprx: measuring only (vita-test-plan A4). Hands VitaPS2 the system call
 * of vitaps2_pmuprobe.skprx. The app is linked before that kernel module is loaded, so it can't
 * import the call itself; this module is loaded after it (its import resolves then) and writes
 * the call's address into the pointer whose address the app passes as the start argument.
 */
#include <psp2/kernel/modulemgr.h>
#include <stdint.h>

uint32_t vitaps2PmuCall(uint32_t op, void *user);

void _start() __attribute__((weak, alias("module_start")));
int module_start(SceSize args, void *argp)
{
	if(args >= sizeof(void *) && argp)
	{
		void **destination = *(void ***)argp;
		if(destination) *destination = (void *)&vitaps2PmuCall;
	}
	return SCE_KERNEL_START_SUCCESS;
}

int module_stop(SceSize args, void *argp)
{
	(void)args;
	(void)argp;
	return SCE_KERNEL_STOP_SUCCESS;
}
