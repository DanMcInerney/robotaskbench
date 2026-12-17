/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * RTB's declarations of ST's standard peripheral library for the independent watchdog, in place of ST's header in the
 * host build: names and values (RM0090 21.4). The
 * functions arm a watchdog in simulated time, counted at the LSI's 32 kHz through the prescaler; its expiry ends the
 * firmware process with status `watchdog` (bsp/stdperiph.c). watchdog.c stays Bitcraze's. */
#ifndef RTB_STM32F4XX_IWDG_H
#define RTB_STM32F4XX_IWDG_H
#include "stm32f4xx.h"

#define IWDG_WriteAccess_Enable ((uint16_t)0x5555)
#define IWDG_WriteAccess_Disable ((uint16_t)0x0000)
#define IWDG_Prescaler_4 ((uint8_t)0x00)
#define IWDG_Prescaler_8 ((uint8_t)0x01)
#define IWDG_Prescaler_16 ((uint8_t)0x02)
#define IWDG_Prescaler_32 ((uint8_t)0x03)
#define IWDG_Prescaler_64 ((uint8_t)0x04)
#define IWDG_Prescaler_128 ((uint8_t)0x05)
#define IWDG_Prescaler_256 ((uint8_t)0x06)
#define IWDG_FLAG_PVU ((uint16_t)0x0001)
#define IWDG_FLAG_RVU ((uint16_t)0x0002)

void IWDG_WriteAccessCmd(uint16_t IWDG_WriteAccess);
void IWDG_SetPrescaler(uint8_t IWDG_Prescaler);
void IWDG_SetReload(uint16_t Reload);
void IWDG_ReloadCounter(void);
void IWDG_Enable(void);
FlagStatus IWDG_GetFlagStatus(uint16_t IWDG_FLAG);

#endif
