/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * In place of 2026.08's src/modules/src/bootloader.c, which jumps into ST's ROM bootloader with ARM asm and reads
 * RCC->CSR and SRAM2 directly. Same API (bootloader.h).
 *
 * - check_enter_bootloader: the drone enters the ROM bootloader only after enter_bootloader's own reset, which here
 *   ends the process instead, so a power-on never enters it.
 * - enter_bootloader (reached by USB DFU only): ends the process with status `bootloader`; the motors stay off for
 *   the rest of the episode (§3). */
#include "bootloader.h"

#include "exchange.h"

void check_enter_bootloader() {}

void enter_bootloader(uint32_t r0, uint32_t bl_addr)
{
    (void)r0;
    (void)bl_addr;
    rtb_exchange_end(RTB_STATUS_BOOTLOADER, "enter_bootloader");
}
