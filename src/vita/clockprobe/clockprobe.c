/*
 * vitaps2_clockprobe.skprx: reads, and only reads, the two ScePower data words an overclocking
 * plugin (PSVshell 1.1) writes to run the CPU at 500 MHz: data segment offsets 0x41C8 (the ARM
 * clock in MHz) and 0x41CC (its divider). PSVshell uses these fixed offsets on any firmware.
 * VitaPS2 (cpu_mhz=500) loads this module first and asks for 500 MHz only when the first word
 * holds the clock the system reports, so the layout is the one the plugin expects. Writes
 * ux0:data/VitaPS2/clockprobe.txt ("ok <mhz> <divider>" or the reason) and does not stay loaded.
 */
#include <psp2kern/kernel/modulemgr.h>
#include <psp2kern/io/fcntl.h>
#include <taihen.h>
#include <stdint.h>

int module_get_offset(SceUID pid, SceUID modid, int segidx, size_t offset, uintptr_t *addr);
int module_get_export_func(SceUID pid, const char *modname, uint32_t libnid, uint32_t funcnid, uintptr_t *func);

#define WORDS_END 0x41D0 //the two words end here: ScePower's data segment must be at least this large

static int put_text(char *line, int length, const char *text)
{
	while(*text != '\0' && length < 120) line[length++] = *text++;
	return length;
}

static int put_number(char *line, int length, uint32_t value)
{
	char digits[12];
	int count = 0;
	do
	{
		digits[count++] = (char)('0' + (value % 10));
		value /= 10;
	} while(value != 0 && count < 11);
	while(count > 0 && length < 120) line[length++] = digits[--count];
	return length;
}

static void write_status(const char *text, int withWords, uint32_t a, uint32_t b)
{
	char line[128];
	int length = put_text(line, 0, text);
	if(withWords)
	{
		line[length++] = ' ';
		length = put_number(line, length, a);
		line[length++] = ' ';
		length = put_number(line, length, b);
	}
	line[length++] = '\n';
	SceUID fd = ksceIoOpen("ux0:data/VitaPS2/clockprobe.txt", SCE_O_WRONLY | SCE_O_CREAT | SCE_O_TRUNC, 0666);
	if(fd >= 0)
	{
		ksceIoWrite(fd, line, length);
		ksceIoClose(fd);
	}
}

void _start() __attribute__((weak, alias("module_start")));
int module_start(SceSize args, void *argp)
{
	tai_module_info_t info;
	uintptr_t mhz = 0, divider = 0;
	(void)args;
	(void)argp;
	info.size = sizeof(info);
	uintptr_t getInfo = 0;
	SceKernelModuleInfo moduleInfo;
	//ksceKernelGetModuleInfo: SceModulemgrForKernel on 3.60, its 3.63+ NIDs after (as PSVshell finds its imports)
	if(module_get_export_func(KERNEL_PID, "SceKernelModulemgr", 0xC445FA63, 0xD269F915, &getInfo) < 0 || getInfo == 0)
		if(module_get_export_func(KERNEL_PID, "SceKernelModulemgr", 0x92C9FFC2, 0xDAA90093, &getInfo) < 0) getInfo = 0;
	if(taiGetModuleInfoForKernel(KERNEL_PID, "ScePower", &info) < 0)
		write_status("no ScePower", 0, 0, 0);
	else if(getInfo == 0)
		write_status("no ksceKernelGetModuleInfo", 0, 0, 0);
	else if((moduleInfo.size = sizeof(moduleInfo), ((int (*)(SceUID, SceUID, SceKernelModuleInfo *))getInfo)(KERNEL_PID, info.modid, &moduleInfo) < 0))
		write_status("no ScePower module info", 0, 0, 0);
	else if(moduleInfo.segments[1].memsz < WORDS_END)
		write_status("ScePower data segment too small, size and needed:", 1, moduleInfo.segments[1].memsz, WORDS_END);
	else if(module_get_offset(KERNEL_PID, info.modid, 1, 0x41C8, &mhz) < 0 || mhz == 0 ||
	        module_get_offset(KERNEL_PID, info.modid, 1, 0x41CC, &divider) < 0 || divider == 0)
		write_status("no ScePower data at 0x41C8", 0, 0, 0);
	else
		write_status("ok", 1, *(volatile uint32_t *)mhz, *(volatile uint32_t *)divider);
	return SCE_KERNEL_START_NO_RESIDENT;
}

int module_stop(SceSize args, void *argp)
{
	(void)args;
	(void)argp;
	return SCE_KERNEL_STOP_SUCCESS;
}
