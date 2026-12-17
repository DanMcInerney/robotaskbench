/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The SPI controllers (ST HAL 1.2.6's stm32f7xx_hal_spi.c contract, polled transfers), with the IMU on SPI1
 * (chips/icm20648.c, selected by pin 28). A polled transfer takes its wire time: the CPU spins on TXE and RXNE
 * meanwhile, so the clock moves by 8 bits a byte at the bus clock over the handle's prescaler (SPI1 is on APB2), with
 * whatever falls due delivered on the way. Nothing else is attached: SPI2 and SPI4 read 0xFF. The DMA transfer is
 * linked (drv_spi.c's display path) but the Burger starts none. */
#include "stm32f7xx_hal.h"

#include "rtb_fatal.h"
#include "rtb_models.h"
#include "rtb_port.h"

HAL_StatusTypeDef HAL_SPI_Init(SPI_HandleTypeDef *hspi)
{
    rtb_port_io();
    if (hspi == NULL)
        return HAL_ERROR;
    if (hspi->State == HAL_SPI_STATE_RESET) {
        hspi->Lock = HAL_UNLOCKED;
        HAL_SPI_MspInit(hspi);
    }
    hspi->ErrorCode = HAL_SPI_ERROR_NONE;
    hspi->State = HAL_SPI_STATE_READY;
    return HAL_OK;
}

__weak void HAL_SPI_MspInit(SPI_HandleTypeDef *hspi) { (void)hspi; }

/* SPI_BAUDRATEPRESCALER_2..256 are CR1.BR's 0..7 in bits 5:3: the bus clock over 2^(BR + 1) */
static rtb_ns byte_ns(const SPI_HandleTypeDef *hspi)
{
    uint32_t br = (hspi->Init.BaudRatePrescaler >> 3) & 7u;
    uint32_t pclk = (hspi->Instance == SPI1 || hspi->Instance == SPI4) ? rtb_rcc_pclk2() : rtb_rcc_pclk1();
    return (8ull * 1000000000ull * (2ull << br) + pclk - 1u) / pclk;
}

static HAL_StatusTypeDef transfer(SPI_HandleTypeDef *hspi, const uint8_t *tx, uint8_t *rx, uint16_t size)
{
    rtb_port_io();
    if (hspi->State != HAL_SPI_STATE_READY)
        return HAL_BUSY;
    if (size == 0U)
        return HAL_ERROR;
    hspi->State = HAL_SPI_STATE_BUSY_TX_RX;
    for (uint16_t i = 0; i < size; i++) {
        uint8_t out = tx != NULL ? tx[i] : 0xFF;
        uint8_t in = hspi->Instance == SPI1 ? rtb_icm20648_transfer(out) : 0xFF;
        if (rx != NULL)
            rx[i] = in;
    }
    rtb_port_advance(rtb_now() + byte_ns(hspi) * size);
    hspi->State = HAL_SPI_STATE_READY;
    return HAL_OK;
}

HAL_StatusTypeDef HAL_SPI_TransmitReceive(SPI_HandleTypeDef *hspi, uint8_t *pTxData, uint8_t *pRxData, uint16_t Size,
                                          uint32_t Timeout)
{
    (void)Timeout;
    return transfer(hspi, pTxData, pRxData, Size);
}

HAL_StatusTypeDef HAL_SPI_Transmit(SPI_HandleTypeDef *hspi, uint8_t *pData, uint16_t Size, uint32_t Timeout)
{
    (void)Timeout;
    return transfer(hspi, pData, NULL, Size);
}

/* As ST's in full-duplex master mode: it clocks the buffer's own bytes out while it reads */
HAL_StatusTypeDef HAL_SPI_Receive(SPI_HandleTypeDef *hspi, uint8_t *pData, uint16_t Size, uint32_t Timeout)
{
    (void)Timeout;
    return transfer(hspi, pData, pData, Size);
}

HAL_StatusTypeDef HAL_SPI_TransmitReceive_DMA(SPI_HandleTypeDef *hspi, uint8_t *pTxData, uint8_t *pRxData,
                                              uint16_t Size)
{
    (void)hspi;
    (void)pTxData;
    (void)pRxData;
    (void)Size;
    rtb_fatal("an SPI DMA transfer: the Burger starts none (drv_spi.c's display path)");
}
