/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * RTB's bsp/opencr/system_clock.c. ROBOTIS's SystemClock_Config follows
 * ST's Cube F7 example: the HSE (25 MHz) through the PLL (M 25, N 432, P 2, Q 9) to a 216 MHz SYSCLK with the
 * over-drive on, AHB at /1, APB1 at /4 and APB2 at /2, 7 flash wait states. This one sets the same tree in RTB's RCC
 * model (port/hal.c), which is all the firmware reads of it: SystemCoreClock and the bus clocks the HAL's baud and
 * prescaler sums take. As HAL_RCC_ClockConfig does, it restarts SysTick at the new clock: still every 1 ms. */
#include "stm32f7xx_hal.h"

#include "rtb_port.h"

void SystemClock_Config(void)
{
    rtb_rcc_set(216000000u, 1u, 4u, 2u);
    HAL_InitTick(TICK_INT_PRIORITY);
}
