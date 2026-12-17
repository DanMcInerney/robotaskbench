/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * RTB's library configuration header. It shadows src/config/stm32f4xx_conf.h (ST's, in Bitcraze's tree), since RTB's
 * include/ comes first; the host build asserts that no compile read ST's (tools/hostbuild.py). It takes RTB's
 * declarations of each peripheral the 2026.08 CF2 object set uses (probe B0). */
#ifndef RTB_STM32F4XX_CONF_H
#define RTB_STM32F4XX_CONF_H

#include "stm32f4xx_adc.h"
#include "stm32f4xx_dbgmcu.h"
#include "stm32f4xx_dma.h"
#include "stm32f4xx_exti.h"
#include "stm32f4xx_gpio.h"
#include "stm32f4xx_iwdg.h"
#include "stm32f4xx_rcc.h"
#include "stm32f4xx_spi.h"
#include "stm32f4xx_syscfg.h"
#include "stm32f4xx_tim.h"
#include "stm32f4xx_usart.h"
#include "stm32f4xx_misc.h"

/* The library's own argument checks are off, as in Bitcraze's configuration (USE_FULL_ASSERT is not defined). */
#define assert_param(expr) ((void)0)

#endif
