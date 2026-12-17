/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The DMA model's side for the peripheral models (port/hal_dma.c): starting a stream as ST's HAL_DMA_Start_IT does,
 * moving received bytes into a peripheral-to-memory stream, and ending a memory-to-peripheral one. */
#ifndef RTB_DMA_H
#define RTB_DMA_H

#include "stm32f7xx_hal.h"

void rtb_dma_start(DMA_HandleTypeDef *hdma, uint32_t peripheral, uint32_t memory, uint32_t count);
void rtb_dma_stop(DMA_HandleTypeDef *hdma);
/* Bytes the peripheral received, into the stream's memory; returns how many it took (none once it stops) */
uint32_t rtb_dma_receive(DMA_HandleTypeDef *hdma, const uint8_t *data, uint32_t n);
void rtb_dma_complete(DMA_HandleTypeDef *hdma);

#endif
