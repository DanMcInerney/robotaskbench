/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * RTB's hw/driver/drv_micros.c. ROBOTIS's runs TIM5 at 1 MHz from
 * SystemCoreClock / 2 and returns its counter, `TimHandle.Instance->CNT`: a memory read RTB cannot see. This one
 * returns the same count from the simulated clock: microseconds since drv_micros_init started the timer (its update
 * event zeroes the counter), wrapping at 2^32 as TIM5's 32-bit counter does. Each read is a clock read of the port's
 * (rtb_port_read_clock: it costs RTB_CLOCK_READ_NS, and a run of reads with nothing else happening collapses, §3.3).
 * TimHandle stays: the core's HardwareTimer and drv_timer name it. */
#include "drv_micros.h"
#include "variant.h"

#include "rtb_port.h"

TIM_HandleTypeDef TimHandle;

static rtb_ns started;

void drv_micros_init()
{
    __HAL_RCC_TIM5_CLK_ENABLE();
    TimHandle.Instance = TIM5;
    TimHandle.Init.Period = 0xFFFFFFFF;
    TimHandle.Init.Prescaler = (uint32_t)((SystemCoreClock / 2) / 1000000) - 1;
    TimHandle.Init.ClockDivision = 0;
    TimHandle.Init.CounterMode = TIM_COUNTERMODE_UP;
    TimHandle.Init.RepetitionCounter = 0;
    started = rtb_now();
}

uint32_t drv_micros()
{
    return (uint32_t)((rtb_port_read_clock() - started) / RTB_NS_PER_US);
}
