/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * usec_time.c's API on the simulated clock (firmware/common/rtb_clock.h), in place of 2026.08's
 * src/hal/src/usec_time.c (TIM7). usecTimestamp is computed from the clock when read, as TIM7's
 * count would be, so no event is scheduled for TIM7's overflows; each read moves the clock by RTB_CLOCK_READ_NS
 * (port/rtb_port.h, the clock's point 2).
 *
 * This file stands at usec_time.o's place in the link, so its parameter group `usec` (one parameter, `reset`) keeps
 * its place in the parameter table: the tables test compares the table with the ARM build's, order included.
 *
 * TIM7 starts counting microseconds at usecTimerInit, from 0, and reads 0 before it; a `usec.reset` parameter write
 * zeroes it again (usecTimerReset zeroes TIM7 and its overflow count). Every read costs its 250 ns of simulated time,
 * before the timer starts too: the CPU spends it either way.
 *
 * TIM7 counts as 2026.08's usec_time.c programs it. Its clock is APB1's doubled, SystemCoreClock / 2 (84 MHz), and
 * its prescaler is SystemCoreClock / (1000 * 1000) / 2 = 84, which divides by PSC + 1 = 85 (RM0090's timer chapter,
 * second-hand estimate). So each of its "microseconds" lasts 85/84 us, 1.2 % long, as on the drone:
 * what the firmware times with it (the high-level commander's trajectories, the Flow deck's dt, sleepus) is 1.2 %
 * off as there (Bitcraze's master has since subtracted the 1). TIM_TimeBaseInit's update event restarts the
 * prescaler, so counts fall on whole periods from usecTimerInit. A reset's CNT = 0 does not restart the prescaler on
 * the drone; RTB restarts it (assumed: under one count). */
#include <stdbool.h>
#include <stddef.h>

#include "param.h"
#include "usec_time.h"

#include "rtb_clock.h"
#include "rtb_port.h"

extern uint32_t SystemCoreClock; /* bsp/main.c */
static bool isInit;
static uint8_t reset;
static rtb_ns zero_at;

static uint64_t tim7_count(rtb_ns elapsed)
{
    uint64_t mhz = SystemCoreClock / 2u / 1000000u;        /* the timer's clock, 84 */
    uint64_t psc = SystemCoreClock / (1000u * 1000u) / 2u; /* usec_time.c's TIM_Prescaler, 84 */
    return elapsed * mhz / ((psc + 1u) * RTB_NS_PER_US);
}

void usecTimerInit(void)
{
    if (isInit)
        return;
    zero_at = rtb_now();
    isInit = true;
}

void usecTimerReset(void) { zero_at = rtb_now(); }

uint64_t usecTimestamp(void)
{
    rtb_port_advance(rtb_now() + RTB_CLOCK_READ_NS);
    return isInit ? tim7_count(rtb_now() - zero_at) : 0u;
}

static void resetParamCallback(void)
{
    if (reset) {
        usecTimerReset();
        reset = 0;
    }
}

PARAM_GROUP_START(usec)
PARAM_ADD_WITH_CALLBACK(PARAM_UINT8, reset, &reset, &resetParamCallback)
PARAM_GROUP_STOP(usec)
