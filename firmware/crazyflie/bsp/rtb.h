/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The firmware process's own frame (bsp/main.c): start-up checks, fixed memory, RTB-side failure.
 *
 * Start-up, before Bitcraze's main, each check ending with a clear
 * error and exit code RTB_EXIT_FATAL (the world's `crashed`: an invalid run, never the drone's fault):
 * - on Linux, the kernel runs 32-bit programs (IA32 emulation), checked by the world before it starts the binary and
 *   by the binary's own first instructions surviving;
 * - the STM32's system memory page maps at its real address, 0x1FFF7000 (Linux mmap MAP_FIXED_NOREPLACE, Windows
 *   VirtualAlloc of the 64 KB granule at 0x1FFF0000), holding the OTP's "0;CF21", the unique ID and the flash size,
 *   so that system.c, platform*.c read them as written;
 * - the CCM range 0x10000000-0x1000FFFF is reserved with no access, so no host object lands where ASSERT_DMA_SAFE
 *   (cfassert.h:52) would see CCM;
 * - the ITM's stimulus ports at 0xE0000000 map writable (below);
 * - the exchange opens (bsp/exchange.h);
 * then .data's initial image is copied to _sidata (paramGetDefault, param_logic.c:94-116), .ccmbss is zeroed, .nzds is
 * restored from the exchange's persist area, the chips power on, and Bitcraze's main runs (compiled with
 * -Dmain=bitcraze_main). */
#ifndef RTB_H
#define RTB_H

#include <stdint.h>

#include "rtb_fatal.h" /* rtb_fatal and RTB_EXIT_FATAL (firmware/common/), defined in bsp/main.c */

/* System memory (RM0090 table 1, 39.1; Bitcraze's config.h:50, platform_stm32f4.c) */
#define RTB_SYSMEM_PAGE 0x1FFF7000u
#define RTB_SYSMEM_PAGE_SIZE 0x1000u
#define RTB_SYSMEM_RESERVE 0x1FFF0000u /* Windows reserves whole 64 KB granules */
#define RTB_SYSMEM_RESERVE_SIZE 0x10000u
#define RTB_OTP_BASE 0x1FFF7800u       /* the OTP area platform_stm32f4.c reads the device type from */
#define RTB_UNIQUE_ID 0x1FFF7A10u      /* 96 bits */
#define RTB_FLASH_SIZE 0x1FFF7A22u     /* in KB, 16 bits */
#define RTB_OTP_DEVICE_TYPE "0;CF21"   /* a 2.1+ reports CF21; the exact suffix after it is unconfirmed (§2) */
#define RTB_FLASH_SIZE_KB 1024u
#define RTB_CCM_BASE 0x10000000u
#define RTB_CCM_SIZE 0x10000u

/* The ITM's stimulus ports (ARMv7-M ARM C1.7): config.h includes trace.h, whose FreeRTOS trace hooks write ports 1-3
 * at 0xE0000000 on every task switch, tick and queue send (trace.h:34-49). With no debugger the ITM is disabled and
 * the writes are ignored; the host maps the granule there, writable, as a sink. Found by B0: no register name
 * shows it. A 32-bit Windows program reaches 0xE0000000 only when large-address-aware. */
#define RTB_ITM_BASE 0xE0000000u
#define RTB_ITM_SIZE 0x10000u

/* A line on stderr, prefixed "cf2-rtb: ", for the process manager's log (never read by the world's logic). */
__attribute__((format(printf, 1, 2))) void rtb_log(const char *fmt, ...);

/* Fills the system memory page for drone `drone` (bsp/main.c; the unique ID is fixed per drone index). */
void rtb_sysmem_fill(uint32_t drone);

/* From here on a fault in the firmware's own code is the STM32's hard fault (bsp/faults.c; Linux). */
void rtb_faults_install(void);

/* Before the process ends with a status (bsp/exchange.c's rtb_exchange_end): .nzds (if this program ran the STM32)
 * and the chips' state into the exchange's persist area, for the next power-on, which starts at `restart` on this
 * program's clock (the next tick boundary). */
void rtb_persist_save(uint64_t restart);

#endif
