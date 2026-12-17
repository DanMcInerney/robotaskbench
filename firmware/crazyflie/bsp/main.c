/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The firmware process's entry, in place of startup_stm32f40xx.S's Reset_Handler and system_stm32f4xx.c's SystemInit. The start-up sequence is bsp/rtb.h's; the last
 * step before Bitcraze's main is tick boundary 0, the first exchange with the world (GO(0)).
 *
 * The board's parts that are always powered come up first (chips/rtb_chips.h), and the nRF51 says what the STM32 is
 * (its power state persists): if the STM32 does not run, the program is the nRF51 alone, with no firmware and no
 * FreeRTOS, its clock moving from event to event until the nRF51 switches the STM32's power and the program ends. */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOGDI /* wingdi.h's ERROR would clash with stm32f4xx.h's ErrorStatus (rtb_port.h includes it) */
#include <windows.h>
#else
#include <sys/mman.h>
#endif

#include "exchange.h"
#include "rtb.h"
#include "rtb_chips.h"
#include "rtb_clock.h"
#include "rtb_port.h"
#include "rtb_stdperiph.h"

int bitcraze_main(void); /* 2026.08's src/init/main.c, compiled with -Dmain=bitcraze_main */

/* rtb.ld / rtb-pe.ld */
extern char _sdata[], _edata[], _sidata[], _esidata[];
extern char _snzds[], _enzds[];
extern char _sccmbss[], _eccmbss[];

/* rtb-pe.ld: the first bytes of the _sidata block, so that MinGW's ld gives the block section flags (an output
 * section with no input gets none); on ELF it is one more .bss object */
static char sidata_anchor[16] __attribute__((section(".bss.rtb_sidata"), used));

/* system_stm32f4xx.c's: the core clock the firmware computes its timer prescalers from (168 MHz, as
 * SystemInit leaves the PLL on a Crazyflie 2.x with its 8 MHz HSE) */
uint32_t SystemCoreClock = 168000000u;
void SystemInit(void) {}
void SystemCoreClockUpdate(void) {}

static FILE *log_stream(void) { return stderr; }

void rtb_log(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    fputs("cf2-rtb: ", log_stream());
    vfprintf(log_stream(), fmt, ap);
    fputc('\n', log_stream());
    fflush(log_stream());
    va_end(ap);
}

void rtb_fatal(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    fputs("cf2-rtb: fatal: ", log_stream());
    vfprintf(log_stream(), fmt, ap);
    fputc('\n', log_stream());
    fflush(log_stream());
    va_end(ap);
    exit(RTB_EXIT_FATAL);
}

/* The Windows link's target for symbols only dropped sections reference (tools/fileset.py, PE_UNLINKED) */
void rtb_unlinked(void) { rtb_fatal("reached code the drone's link drops (tools/fileset.py PE_UNLINKED)"); }

/* Fixed memory: the system-memory granule at its real address, and the CCM range held with no access */
static void *map_fixed(uintptr_t base, size_t size, int writable)
{
#ifdef _WIN32
    return VirtualAlloc((void *)base, size, writable ? (MEM_RESERVE | MEM_COMMIT) : MEM_RESERVE,
                        writable ? PAGE_READWRITE : PAGE_NOACCESS);
#else
    void *p = mmap((void *)base, size, writable ? (PROT_READ | PROT_WRITE) : PROT_NONE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE | (writable ? 0 : MAP_NORESERVE), -1, 0);
    return p == MAP_FAILED ? NULL : p;
#endif
}

static void map_fixed_memory(void)
{
    void *sysmem = map_fixed(RTB_SYSMEM_RESERVE, RTB_SYSMEM_RESERVE_SIZE, 1);
    if (sysmem != (void *)(uintptr_t)RTB_SYSMEM_RESERVE)
        rtb_fatal("the STM32 system memory at 0x%08X did not map (got %p): system.c and platform_stm32f4.c read it "
                  "at that address",
                  RTB_SYSMEM_RESERVE, sysmem);
    void *itm = map_fixed(RTB_ITM_BASE, RTB_ITM_SIZE, 1);
    if (itm != (void *)(uintptr_t)RTB_ITM_BASE)
        rtb_fatal("the ITM's stimulus ports at 0x%08X did not map (got %p): trace.h's FreeRTOS hooks write them",
                  RTB_ITM_BASE, itm);
    void *ccm = map_fixed(RTB_CCM_BASE, RTB_CCM_SIZE, 0);
    if (ccm != (void *)(uintptr_t)RTB_CCM_BASE)
        rtb_fatal("the CCM range at 0x%08X could not be reserved (got %p): a host object there would trip "
                  "ASSERT_DMA_SAFE",
                  RTB_CCM_BASE, ccm);
}

/* The system memory's contents (RM0090 §2.3.2 and §3.7): erased flash (0xFF), the OTP's device type in block 0, a
 * fixed unique ID per drone, the flash size */
void rtb_sysmem_fill(uint32_t drone)
{
    memset((void *)(uintptr_t)RTB_SYSMEM_RESERVE, 0xFF, RTB_SYSMEM_RESERVE_SIZE);
    memcpy((void *)(uintptr_t)RTB_OTP_BASE, RTB_OTP_DEVICE_TYPE, sizeof(RTB_OTP_DEVICE_TYPE));
    const uint32_t uid[3] = {0x00425452u /* "RTB" */, 0x20260800u + drone, 0x31324643u /* "CF21" */};
    memcpy((void *)(uintptr_t)RTB_UNIQUE_ID, uid, sizeof(uid));
    const uint16_t flash_kb = RTB_FLASH_SIZE_KB;
    memcpy((void *)(uintptr_t)RTB_FLASH_SIZE, &flash_kb, sizeof(flash_kb));
}

static size_t nzds_size(void)
{
    size_t size = (size_t)(_enzds - _snzds);
    if (size > RTB_PERSIST_NZDS)
        rtb_fatal(".nzds is %u bytes, more than the exchange's %u", (unsigned)size, (unsigned)RTB_PERSIST_NZDS);
    return size;
}

/* .nzds is saved only by a program that runs the firmware (else it is the nRF51 alone, the STM32's RAM not in play) */
void rtb_persist_save(rtb_ns restart)
{
    rtb_persist *persist = &rtb_exchange_region()->persist;
    if (rtb_chips_stm32_runs()) {
        memcpy(persist->nzds, _snzds, nzds_size());
        persist->valid |= RTB_PERSIST_NZDS_VALID;
    }
    rtb_chips_save(persist, restart);
}

/* How the STM32 comes out of reset at this power-on: after its supply came up, or after what ended its last run */
static enum rtb_reset reset_of(enum rtb_stm32 stm32, uint32_t previous)
{
    if (stm32 == RTB_STM32_POWER_ON)
        return RTB_RESET_POWER_ON;
    switch (previous) {
    case RTB_STATUS_WATCHDOG:
        return RTB_RESET_WATCHDOG;
    case RTB_STATUS_ASSERT:
    case RTB_STATUS_RESET:
        return RTB_RESET_SOFTWARE;
    case RTB_STATUS_POWER: /* the nRF51 held its reset line and let it go, its supply on throughout */
        return RTB_RESET_PIN;
    default:
        rtb_fatal("the STM32 runs again after status %u, which does not restart it", (unsigned)previous);
    }
}

int main(int argc, char **argv)
{
    map_fixed_memory();
    rtb_exchange_open(argc, argv);
    rtb_exchange *region = rtb_exchange_region();
    rtb_persist *persist = &region->persist;
    rtb_sysmem_fill(region->drone);

    enum rtb_stm32 stm32 = rtb_chips_power_on(persist);
    if (stm32 == RTB_STM32_OFF) {
        rtb_log("power-on: drone %u, boot %u: the STM32 does not run, the nRF51 alone", (unsigned)region->drone,
                (unsigned)region->boots);
        rtb_clock_start();
        rtb_port_unpowered();
    }

    /* What the ARM's startup does before main: .data's initial image (here kept for paramGetDefault, since the
     * loader already placed .data), .ccmbss zeroed, .nzds left as the last run left it, unless the supply went off */
    size_t data_size = (size_t)(_edata - _sdata);
    size_t sidata_size = (size_t)(_esidata - _sidata);
    memcpy(_sidata, _sdata, data_size < sidata_size ? data_size : sidata_size);
    memset(_sccmbss, 0, (size_t)(_eccmbss - _sccmbss));
    if (stm32 == RTB_STM32_POWER_ON)
        persist->valid &= ~RTB_PERSIST_NZDS_VALID;
    if (persist->valid & RTB_PERSIST_NZDS_VALID)
        memcpy(_snzds, persist->nzds, nzds_size());

    rtb_stdperiph_power_on(reset_of(stm32, persist->reset_cause));
    rtb_chips_rail_on(persist);
    rtb_log("power-on: drone %u, boot %u", (unsigned)region->drone, (unsigned)region->boots);
    rtb_faults_install();
    rtb_clock_start();
    bitcraze_main();
    rtb_fatal("Bitcraze's main returned");
}
