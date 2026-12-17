/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * In place of 2026.08's src/deck/api/deck_spi.c (SPI1 and DMA2 registers): the same API (deck_spi.h) on RTB's SPI
 * bus (chips/rtb_bus.h).
 *
 * As the real driver: spiBeginTransaction takes the bus mutex and sets the speed; spiExchange moves the bytes and
 * blocks until the transfer ends, as on DMA; spiEndTransaction gives the mutex. Bytes go to the chip whose CS pin the
 * deck driver holds low (the Flow v2's PMW3901 on IO3, PB4). The end is an event at the transfer time for the
 * prescaler (rtb_spi_transfer_ns; SPI_BAUDRATE_2MHZ is prescaler 64, about 1.31 MHz), delivered as the RX DMA
 * stream's interrupt (DMA2_Stream0), which gives the semaphore as the driver's ISR does. spiBegin enables both DMA
 * streams' lines at NVIC_SPI_PRI, as spiDMAInit does (deck_spi.c:183-192). */
#include <stdbool.h>
#include <stddef.h>

#include "stm32fxxx.h"

#include "FreeRTOS.h"
#include "semphr.h"

#include "cfassert.h"
#include "deck_spi.h"
#include "nvicconf.h"

#include "rtb_bus.h"
#include "rtb_clock.h"

static bool isInit;
static SemaphoreHandle_t spiMutex;
static StaticSemaphore_t spiMutexBuffer;
static SemaphoreHandle_t rxComplete;
static StaticSemaphore_t rxCompleteBuffer;
static uint16_t prescaler;
static rtb_event transfer_end;

void spiBegin(void)
{
    if (isInit)
        return;
    NVIC_InitTypeDef nvic = {
        .NVIC_IRQChannelPreemptionPriority = NVIC_SPI_PRI,
        .NVIC_IRQChannelSubPriority = 0,
        .NVIC_IRQChannelCmd = ENABLE,
    };
    nvic.NVIC_IRQChannel = DMA2_Stream5_IRQn; /* TX */
    NVIC_Init(&nvic);
    nvic.NVIC_IRQChannel = DMA2_Stream0_IRQn; /* RX */
    NVIC_Init(&nvic);
    rxComplete = xSemaphoreCreateBinaryStatic(&rxCompleteBuffer);
    spiMutex = xSemaphoreCreateMutexStatic(&spiMutexBuffer);
    prescaler = SPI_BaudRatePrescaler_64;
    isInit = true;
}

void spiBeginTransaction(uint16_t baudRatePrescaler)
{
    xSemaphoreTake(spiMutex, portMAX_DELAY);
    prescaler = baudRatePrescaler;
}

void spiEndTransaction() { xSemaphoreGive(spiMutex); }

static void transfer_done(void *arg)
{
    (void)arg;
    BaseType_t woken = pdFALSE;
    xSemaphoreGiveFromISR(rxComplete, &woken);
    portYIELD_FROM_ISR(woken);
}

bool spiExchange(size_t length, const uint8_t *data_tx, uint8_t *data_rx)
{
    ASSERT_DMA_SAFE(data_tx);
    ASSERT_DMA_SAFE(data_rx);
    rtb_spi_exchange(data_tx, data_rx, (uint32_t)length);
    rtb_event_after(&transfer_end, rtb_spi_transfer_ns((uint32_t)length, prescaler), DMA2_Stream0_IRQn, transfer_done,
                    NULL);
    return xSemaphoreTake(rxComplete, portMAX_DELAY) == pdTRUE;
}
