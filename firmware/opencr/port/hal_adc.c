/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The ADCs (ST HAL 1.2.6's stm32f7xx_hal_adc.c contract, one regular conversion polled, as analogRead makes it) and
 * what the board puts on their inputs: the battery on BDPIN_BAT_PWR_ADC (pin
 * 29) through R134 47 kΩ over R133 10 kΩ, so the pack voltage over 5.7, against the 3.3 V reference, 12 bits; every
 * other input reads 0 (the unwired IR and illumination inputs, assumed: research question 6). The channel is found by
 * ROBOTIS's own map (variant.cpp). A conversion's 15 ADC clocks (under a microsecond) are not charged. */
#include <math.h>

#include "stm32f7xx_hal.h"
#include "variant.h"

#include "exchange.h"
#include "rtb_fatal.h"
#include "rtb_models.h"
#include "rtb_port.h"

#define VREF 3.3f
#define DIVIDER 5.7f /* (47 kΩ + 10 kΩ) / 10 kΩ */

static float pack_v;
static struct {
    ADC_HandleTypeDef *hadc;
    uint32_t channel, value;
} adcs[3];

static int slot(ADC_HandleTypeDef *hadc)
{
    for (int i = 0; i < 3; i++) {
        if (adcs[i].hadc == hadc || adcs[i].hadc == NULL) {
            adcs[i].hadc = hadc;
            return i;
        }
    }
    rtb_fatal("ADC: a fourth handle %p; the STM32F746 has three ADCs", (void *)hadc);
}

void rtb_adc_tick(const rtb_go *go) { pack_v = go->pack_v; }

HAL_StatusTypeDef HAL_ADC_Init(ADC_HandleTypeDef *hadc)
{
    rtb_port_io();
    if (hadc == NULL)
        return HAL_ERROR;
    if (hadc->State == HAL_ADC_STATE_RESET) {
        hadc->ErrorCode = HAL_ADC_ERROR_NONE;
        hadc->Lock = HAL_UNLOCKED;
        HAL_ADC_MspInit(hadc);
    }
    hadc->State = HAL_ADC_STATE_READY;
    return HAL_OK;
}

__weak void HAL_ADC_MspInit(ADC_HandleTypeDef *hadc) { (void)hadc; }

HAL_StatusTypeDef HAL_ADC_ConfigChannel(ADC_HandleTypeDef *hadc, ADC_ChannelConfTypeDef *sConfig)
{
    rtb_port_io();
    adcs[slot(hadc)].channel = sConfig->Channel;
    return HAL_OK;
}

HAL_StatusTypeDef HAL_ADC_Start(ADC_HandleTypeDef *hadc)
{
    rtb_port_io();
    int i = slot(hadc);
    const Pin2PortMapArray *bat = &g_Pin2PortMapArray[BDPIN_BAT_PWR_ADC];
    float volts = (bat->ADCx == hadc && bat->adc_channel == adcs[i].channel) ? pack_v / DIVIDER : 0.0f;
    float code = floorf(volts / VREF * 4096.0f);
    adcs[i].value = code < 0.0f ? 0u : code > 4095.0f ? 4095u : (uint32_t)code;
    return HAL_OK;
}

HAL_StatusTypeDef HAL_ADC_PollForConversion(ADC_HandleTypeDef *hadc, uint32_t Timeout)
{
    (void)hadc;
    (void)Timeout;
    /* a read: not I/O (rtb_port.h) */
    return HAL_OK;
}

uint32_t HAL_ADC_GetValue(ADC_HandleTypeDef *hadc)
{
    /* a read: not I/O (rtb_port.h) */
    return adcs[slot(hadc)].value;
}
