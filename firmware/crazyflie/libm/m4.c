/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * check.c's frame on the drone's CPU, as QEMU emulates it (qemu-system-arm -M mps2-an386, a Cortex-M4 with the
 * FPv4-SP FPU; tools/libmcheck.py). A vector table; a reset handler that turns the FPU on (CPACR CP10 and CP11, as the
 * firmware's SystemInit does) and leaves FPSCR at its reset value (round to nearest, no flush to zero, no default
 * NaN: the drone's settings), zeroes .bss and runs the check; and Arm semihosting (BKPT 0xAB) to write the records to
 * a file in QEMU's working directory, to say what failed, and to exit (QEMU exits 0 on success, 1 otherwise). */

#include <stdint.h>

int rtb_check(void);

extern uint32_t _sbss, _ebss, _estack;

static int semihost(int op, const void *arg)
{
    register int r0 __asm__("r0") = op;
    register const void *r1 __asm__("r1") = arg;
    __asm__ volatile("bkpt 0xab" : "+r"(r0) : "r"(r1) : "memory");
    return r0;
}

#define SYS_OPEN 0x01
#define SYS_WRITE0 0x04
#define SYS_WRITE 0x05
#define SYS_EXIT 0x18
#define ADP_Stopped_ApplicationExit 0x20026
#define ADP_Stopped_RunTimeErrorUnknown 0x20023

static void quit(const char *why)
{
    if (why) semihost(SYS_WRITE0, why);
    semihost(SYS_EXIT, (const void *)(why ? ADP_Stopped_RunTimeErrorUnknown : ADP_Stopped_ApplicationExit));
    for (;;) {
    }
}

static int fd = -1;

void rtb_out(const void *p, unsigned n)
{
    uint32_t args[3] = {(uint32_t)fd, (uint32_t)p, n};
    if (semihost(SYS_WRITE, args) != 0) quit("libm-check (m4): a semihosting write failed\n");
}

void Reset_Handler(void)
{
    static const char name[] = "libm-arm.bin";
    volatile uint32_t *cpacr = (volatile uint32_t *)0xE000ED88;
    *cpacr |= 0xFu << 20;
    __asm__ volatile("dsb\n\tisb" ::: "memory");
    for (uint32_t *p = &_sbss; p < &_ebss; p++) *p = 0;
    uint32_t args[3] = {(uint32_t)name, 5 /* "wb" */, sizeof name - 1};
    fd = semihost(SYS_OPEN, args);
    if (fd < 0) quit("libm-check (m4): cannot open libm-arm.bin\n");
    quit(rtb_check() ? "libm-check (m4): the check failed\n" : 0);
}

void Fault_Handler(void)
{
    quit("libm-check (m4): a fault\n");
}

__attribute__((section(".vectors"), used)) static void (*const vectors[16])(void) = {
    (void (*)(void))&_estack, Reset_Handler, Fault_Handler, Fault_Handler, Fault_Handler, Fault_Handler,
    Fault_Handler, 0, 0, 0, 0, Fault_Handler, Fault_Handler, 0, Fault_Handler, Fault_Handler,
};
