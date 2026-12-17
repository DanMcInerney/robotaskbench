/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * RTB's system header for the STM32F405, in place of ST's system_stm32f4xx.h in the host build. The Crazyflie runs
 * its core at 168 MHz from the 8 MHz crystal (HSE_VALUE) through the PLL; nothing on the host sets a clock tree, and
 * SystemInit does nothing (bsp/stdperiph.c). */
#ifndef RTB_SYSTEM_STM32F4XX_H
#define RTB_SYSTEM_STM32F4XX_H

#include <stdint.h>

extern uint32_t SystemCoreClock;
void SystemInit(void);
void SystemCoreClockUpdate(void);

#endif
