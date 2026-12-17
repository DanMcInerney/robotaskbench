/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * What the peripheral models (bsp/stdperiph.c) give the rest of RTB's side.
 *
 * Bitcraze's code reaches the peripherals only through ST's library calls, which stdperiph.c implements on host
 * state: the peripheral pointers (GPIOA, TIM2, ...) keep their real addresses and are used as keys, never
 * dereferenced. */
#ifndef RTB_STDPERIPH_H
#define RTB_STDPERIPH_H

#include <stdint.h>

#include "exchange.h"

/* At the end of tick n: DONE's motor channels (motors_def.c's map: M1 TIM2 CH2, M2 TIM2 CH4, M3 TIM2 CH1, M4 TIM4
 * CH4) and LED bits. */
void rtb_stdperiph_done(rtb_done *done);

/* How the STM32 came out of reset (bsp/main.c decides it from the board's power and the previous end) */
enum rtb_reset {
    RTB_RESET_POWER_ON, /* its supply came up */
    RTB_RESET_PIN,      /* the nRF51 released its reset line, its supply on throughout */
    RTB_RESET_SOFTWARE, /* NVIC_SystemReset (an assert, or a plain reset) */
    RTB_RESET_WATCHDOG, /* the IWDG expired */
};

/* At power-on, before Bitcraze's main: the reset flags RCC_GetFlagStatus reports (RM0090 7.3.21). A power-on sets
 * PORRST, PINRST and BORRST; a pin reset PINRST; a watchdog expiry IWDGRST and PINRST; NVIC_SystemReset SFTRST and
 * PINRST (every reset drives the NRST pin, RM0090 7.1.2). */
void rtb_stdperiph_power_on(enum rtb_reset reset);

#endif
