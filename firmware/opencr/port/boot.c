/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The process frame, in place of startup_stm32f746xx.S's Reset_Handler and system_stm32f7xx.c's SystemInit. ROBOTIS's main() stays the program's main. What the board does before it
 * (Reset_Handler: .data and .bss, SystemInit, then the C++ constructors) happens here in the same order: this
 * constructor runs before every constructor of ROBOTIS's code (priority 101 sorts first in .init_array), with glibc's
 * argc and argv, and leaves the board as reset leaves it, at power-on (tick boundary 0, the first exchange):
 * - the board's memory at the STM32F746's addresses (rtb_port.h): flash erased, registers at their reset values of
 *   zero (the models set what is read), and ITCM RAM at 0 through its fault handler (port/itcm.c);
 * - the exchange with the world (bsp/exchange.c), then the clock started: GO(0) is read before any of ROBOTIS's code
 *   runs, constructors included.
 * The program is linked with its text at 0x10000000 (tools/hostbuild.py), so nothing of the host's lies where the
 * board's flash is. The program ends with _exit, never exit: the board never runs C++ static destructors, and
 * ROBOTIS's do things (~Turtlebot3MotorDriver turns the wheels' torque off over the bus). */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "exchange.h"
#include "rtb_fatal.h"
#include "rtb_port.h"

/* system_stm32f7xx.c's: the core clock after reset, the HSI's 16 MHz, until SystemClock_Config moves it */
uint32_t SystemCoreClock = 16000000u;

void rtb_log(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    fputs("opencr-rtb: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    fflush(stderr);
    va_end(ap);
}

void rtb_fatal(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    fputs("opencr-rtb: fatal: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    fflush(stderr);
    va_end(ap);
    fflush(NULL);
    _exit(RTB_EXIT_FATAL);
}

static void map_at(uint32_t base, uint32_t size, const char *what)
{
    void *p = mmap((void *)(uintptr_t)base, size, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (p != (void *)(uintptr_t)base)
        rtb_fatal("the board's %s at 0x%08X (%u bytes) did not map (got %p)", what, (unsigned)base, (unsigned)size, p);
}

__attribute__((constructor(101))) static void power_on(int argc, char **argv)
{
    rtb_itcm_install();
    map_at(RTB_FLASH_BASE, RTB_FLASH_SIZE, "flash");
    memset((void *)(uintptr_t)RTB_FLASH_BASE, 0xFF, RTB_FLASH_SIZE);
    map_at(RTB_APB_AHB1_BASE, RTB_APB_AHB1_SIZE, "APB1, APB2 and AHB1 peripherals");
    map_at(RTB_AHB2_BASE, RTB_AHB2_SIZE, "AHB2 peripherals");
    map_at(RTB_SCS_BASE, RTB_SCS_SIZE, "system control space");
    rtb_exchange_open(argc, argv);
    rtb_clock_start();
}
