/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * In place of 2026.08's src/drivers/src/nvic.c, which holds Cortex-M asm (HardFault_Handler) and the USB OTG
 * interrupt (ST's USB headers). Same API (nvic.h): nvicInit.
 *
 * - nvicInit sets priority group 4, as 2026.08's does (4 bits of preemption, no subpriority).
 * - SysTick_Handler calls FreeRTOS's tick (tickFreeRTOS is the port's xPortSysTickHandler, FreeRTOSConfig.h:118),
 *   as 2026.08's does.
 * - HardFault_Handler, entered from bsp/faults.c, does what 2026.08's does (printHardFault; its prints go to a UART
 *   that nothing hears): the motors stop, the fault LEDs light, the snapshot is stored for the next boot's self-test
 *   to find, and the core spins until the watchdog, if it runs yet, resets it. The snapshot's registers, which the
 *   next boot prints on the console, are 0: the host's are not the drone's. 2026.08 enables none of the other
 *   faults (SCB->SHCSR), so each escalates to this one and delivering one is an RTB fault. NMI and DebugMon are
 *   empty, as 2026.08's. OTG_FS_IRQHandler is left to the vector table's default: the cable is never plugged in
 *   (bsp/usb.c). */
#include "stm32f4xx.h"

#include "cfassert.h"
#include "led.h"
#include "motors.h"
#include "nvic.h"

#include "rtb.h"
#include "rtb_port.h"

#define DONT_DISCARD __attribute__((used))

void nvicInit(void) { NVIC_PriorityGroupConfig(NVIC_PriorityGroup_4); }

extern void tickFreeRTOS(void);

void DONT_DISCARD SysTick_Handler(void) { tickFreeRTOS(); }

void DONT_DISCARD NMI_Handler(void) {}
void DONT_DISCARD DebugMon_Handler(void) {}
void DONT_DISCARD HardFault_Handler(void)
{
    motorsStop();
    ledShowFaultPattern();
    storeAssertHardfaultData(0, 0, 0, 0, 0, 0, 0, 0);
    rtb_port_stuck();
}
void DONT_DISCARD MemManage_Handler(void) { rtb_fatal("MemManage_Handler delivered"); }
void DONT_DISCARD BusFault_Handler(void) { rtb_fatal("BusFault_Handler delivered"); }
void DONT_DISCARD UsageFault_Handler(void) { rtb_fatal("UsageFault_Handler delivered"); }
