/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The DMA controllers as the UARTs use them (ST HAL 1.2.6's stm32f7xx_hal_dma.c contract): a stream's registers are
 * ST's struct in the mapped peripheral memory, so NDTR is where drv_uart.c reads its RX ring's head. A stream runs
 * when the UART starts it (rtb_dma_start); a peripheral-to-memory stream moves bytes when the model delivers them
 * (rtb_dma_receive), lowering NDTR byte by byte, reloading it in circular mode, and raising the stream's line at the
 * half and the end of its count, as its HT and TC flags do. A memory-to-peripheral stream completes when the UART
 * model says its last byte has left (rtb_dma_complete). HAL_DMA_IRQHandler takes the flags and calls the handle's
 * callbacks, half then complete, as ST's does. */
#include "stm32f7xx_hal.h"

#include "rtb_dma.h"
#include "rtb_fatal.h"
#include "rtb_port.h"

#define STREAMS 16

static struct {
    uint32_t size;  /* the count it was started with */
    int half, done; /* HT and TC flags */
} streams[STREAMS];

/* A stream's index (DMA1 0-7, DMA2 8-15) and line, from its registers' address (RM0385 §8.5) */
static int stream_index(const DMA_Stream_TypeDef *s)
{
    uintptr_t a = (uintptr_t)s;
    for (int c = 0; c < 2; c++) {
        uintptr_t base = (c ? DMA2_BASE : DMA1_BASE) + 0x10u;
        if (a >= base && a < base + 8u * 0x18u && (a - base) % 0x18u == 0)
            return c * 8 + (int)((a - base) / 0x18u);
    }
    rtb_fatal("DMA: no stream at 0x%08X", (unsigned)a);
}

static int stream_line(int i)
{
    static const int lines[STREAMS] = {DMA1_Stream0_IRQn, DMA1_Stream1_IRQn, DMA1_Stream2_IRQn, DMA1_Stream3_IRQn,
                                       DMA1_Stream4_IRQn, DMA1_Stream5_IRQn, DMA1_Stream6_IRQn, DMA1_Stream7_IRQn,
                                       DMA2_Stream0_IRQn, DMA2_Stream1_IRQn, DMA2_Stream2_IRQn, DMA2_Stream3_IRQn,
                                       DMA2_Stream4_IRQn, DMA2_Stream5_IRQn, DMA2_Stream6_IRQn, DMA2_Stream7_IRQn};
    return lines[i];
}

HAL_StatusTypeDef HAL_DMA_Init(DMA_HandleTypeDef *hdma)
{
    rtb_port_io();
    if (hdma == NULL)
        return HAL_ERROR;
    stream_index(hdma->Instance);
    hdma->State = HAL_DMA_STATE_READY;
    hdma->ErrorCode = HAL_DMA_ERROR_NONE;
    return HAL_OK;
}

void rtb_dma_start(DMA_HandleTypeDef *hdma, uint32_t peripheral, uint32_t memory, uint32_t count)
{
    DMA_Stream_TypeDef *s = hdma->Instance;
    int i = stream_index(s);
    streams[i].size = count;
    streams[i].half = streams[i].done = 0;
    s->PAR = peripheral;
    s->M0AR = memory;
    s->NDTR = count;
    s->CR = (s->CR & ~(DMA_SxCR_DIR | DMA_SxCR_CIRC)) | hdma->Init.Direction | hdma->Init.Mode | DMA_IT_TC | DMA_IT_TE |
            DMA_IT_DME | (hdma->XferHalfCpltCallback != NULL ? DMA_IT_HT : 0u) | DMA_SxCR_EN;
    hdma->State = HAL_DMA_STATE_BUSY;
}

void rtb_dma_stop(DMA_HandleTypeDef *hdma)
{
    hdma->Instance->CR &= ~DMA_SxCR_EN;
    hdma->State = HAL_DMA_STATE_READY;
}

static void raise(DMA_HandleTypeDef *hdma, int i)
{
    uint32_t cr = hdma->Instance->CR;
    if ((streams[i].half && (cr & DMA_IT_HT)) || (streams[i].done && (cr & DMA_IT_TC)))
        rtb_irq_raise(stream_line(i));
}

uint32_t rtb_dma_receive(DMA_HandleTypeDef *hdma, const uint8_t *data, uint32_t n)
{
    DMA_Stream_TypeDef *s = hdma->Instance;
    int i = stream_index(s);
    uint32_t moved = 0;
    while (moved < n && (s->CR & DMA_SxCR_EN)) {
        uint8_t *memory = (uint8_t *)(uintptr_t)s->M0AR;
        memory[streams[i].size - s->NDTR] = data[moved++];
        s->NDTR--;
        if (s->NDTR == streams[i].size / 2u)
            streams[i].half = 1;
        if (s->NDTR == 0) {
            streams[i].done = 1;
            if (s->CR & DMA_SxCR_CIRC)
                s->NDTR = streams[i].size;
            else
                rtb_dma_stop(hdma);
        }
    }
    raise(hdma, i);
    return moved;
}

void rtb_dma_complete(DMA_HandleTypeDef *hdma)
{
    int i = stream_index(hdma->Instance);
    hdma->Instance->NDTR = 0;
    streams[i].done = 1;
    hdma->Instance->CR &= ~DMA_SxCR_EN;
    raise(hdma, i);
}

void HAL_DMA_IRQHandler(DMA_HandleTypeDef *hdma)
{
    rtb_port_io();
    int i = stream_index(hdma->Instance);
    uint32_t cr = hdma->Instance->CR;
    if (streams[i].half && (cr & DMA_IT_HT)) {
        streams[i].half = 0;
        if (!(cr & DMA_SxCR_CIRC))
            hdma->Instance->CR &= ~DMA_IT_HT;
        if (hdma->XferHalfCpltCallback != NULL)
            hdma->XferHalfCpltCallback(hdma);
    }
    if (streams[i].done && (cr & DMA_IT_TC)) {
        streams[i].done = 0;
        if (!(cr & DMA_SxCR_CIRC)) {
            hdma->Instance->CR &= ~(DMA_IT_TC | DMA_IT_TE | DMA_IT_DME | DMA_IT_HT);
            hdma->State = HAL_DMA_STATE_READY;
        }
        if (hdma->XferCpltCallback != NULL)
            hdma->XferCpltCallback(hdma);
    }
}
