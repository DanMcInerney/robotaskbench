/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The UARTs (ST HAL 1.2.6's stm32f7xx_hal_uart.c contract, for what drv_uart.c reaches), and the TTL bus to the
 * XL430s on USART3.
 *
 * Every transmission completes inside the call that starts it: the clock moves by its wire time (8N1 at the handle's
 * baud), delivering whatever falls due on the way, and then the completion runs as on the board: the TX stream's TC
 * (DMA1_Stream3_IRQHandler -> HAL_DMA_IRQHandler -> the UART's TC interrupt) or, by interrupt, the UART's TC
 * (USART3_IRQHandler -> HAL_UART_IRQHandler), then HAL_UART_TxCpltCallback and ROBOTIS's Tx3_Handler, so
 * UARTClass::flush's `while (tx_write_size);`, which reads no clock, finds it 0. Exact under "computation takes no
 * time": the board's CPU only spins meanwhile. (The DMA's own completion, a byte before the UART's, is not told apart.)
 *
 * On USART3 the transmission is a bus write: before the clock moves, the port ends the turn with a WAIT, the bytes
 * and τ, the time the first one left (bsp/exchange.h). The world feeds them to its bus;
 * the RESUME brings the statuses, each stamped at its last byte, and each becomes an event at its stamp that moves
 * the packet into the RX stream's ring (port/hal_dma.c), lowering NDTR, where Dynamixel2Arduino's receive loop finds
 * it. A status that never comes (a dead servo, an unpowered bus) leaves the firmware polling to its own timeout. The
 * other UARTs have nothing attached: their bytes go nowhere, and nothing arrives. */
#include <string.h>

#include "stm32f7xx_hal.h"

#include "exchange.h"
#include "rtb_dma.h"
#include "rtb_fatal.h"
#include "rtb_port.h"

#define BITS_PER_BYTE 10ull /* 8N1 */
#define ARRIVALS 16         /* statuses on their way at once */

static UART_HandleTypeDef *bus; /* USART3's handle, the bus's side */
static struct {
    UART_HandleTypeDef *huart;
    int tc; /* the TC flag: the last byte has left */
} uarts[8];

static struct arrival {
    rtb_event ev;
    uint32_t length;
    uint8_t bytes[RTB_SEGMENT_BYTES];
} arrivals[ARRIVALS];

static int uart_line(const USART_TypeDef *u)
{
    if (u == USART1) return USART1_IRQn;
    if (u == USART2) return USART2_IRQn;
    if (u == USART3) return USART3_IRQn;
    if (u == UART4) return UART4_IRQn;
    if (u == UART5) return UART5_IRQn;
    if (u == USART6) return USART6_IRQn;
    if (u == UART7) return UART7_IRQn;
    if (u == UART8) return UART8_IRQn;
    rtb_fatal("UART: no UART at %p", (const void *)u);
}

static int *tc_flag(UART_HandleTypeDef *huart)
{
    for (unsigned i = 0; i < sizeof(uarts) / sizeof(uarts[0]); i++) {
        if (uarts[i].huart == huart || uarts[i].huart == NULL) {
            uarts[i].huart = huart;
            return &uarts[i].tc;
        }
    }
    rtb_fatal("UART: more handles than UARTs");
}

/* wire_ns in rtb/hosts/links.py: rounded up, a byte having arrived only once its stop bit has */
static rtb_ns wire_ns(uint32_t bytes, uint32_t baud)
{
    return (bytes * BITS_PER_BYTE * 1000000000ull + baud - 1u) / baud;
}

HAL_StatusTypeDef HAL_UART_Init(UART_HandleTypeDef *huart)
{
    rtb_port_io();
    if (huart == NULL)
        return HAL_ERROR;
    uart_line(huart->Instance);
    if (huart->gState == HAL_UART_STATE_RESET) {
        huart->Lock = HAL_UNLOCKED;
        HAL_UART_MspInit(huart);
    }
    huart->ErrorCode = HAL_UART_ERROR_NONE;
    huart->gState = HAL_UART_STATE_READY;
    huart->RxState = HAL_UART_STATE_READY;
    return HAL_OK;
}

__weak void HAL_UART_MspInit(UART_HandleTypeDef *huart) { (void)huart; }
__weak void HAL_UART_RxHalfCpltCallback(UART_HandleTypeDef *huart) { (void)huart; }
__weak void HAL_UART_TxCpltCallback(UART_HandleTypeDef *huart) { (void)huart; }
__weak void HAL_UART_RxCpltCallback(UART_HandleTypeDef *huart) { (void)huart; }

static void arrives(void *arg)
{
    struct arrival *a = arg;
    if (bus->hdmarx != NULL && bus->RxState == HAL_UART_STATE_BUSY_RX)
        rtb_dma_receive(bus->hdmarx, a->bytes, a->length);
}

/* The RESUME's statuses, each an event at its stamp */
static void schedule(const rtb_go *go)
{
    const uint8_t *bytes = go->bytes;
    for (uint32_t i = 0; i < go->rx_count; bytes += go->rx[i].length, i++) {
        const rtb_segment *seg = &go->rx[i];
        if (seg->link != RTB_LINK_DXL || seg->at_ns < rtb_now())
            rtb_fatal("UART: a RESUME segment on link %u at %llu ns, the bus's clock at %llu", (unsigned)seg->link,
                      (unsigned long long)seg->at_ns, (unsigned long long)rtb_now());
        struct arrival *a = NULL;
        for (unsigned k = 0; k < ARRIVALS && a == NULL; k++)
            if (!rtb_event_pending(&arrivals[k].ev))
                a = &arrivals[k];
        if (a == NULL)
            rtb_fatal("UART: more than %u statuses on their way", ARRIVALS);
        a->length = seg->length;
        memcpy(a->bytes, bytes, seg->length);
        rtb_event_at(&a->ev, seg->at_ns, RTB_EVENT_NO_IRQ, arrives, a);
    }
}

/* The bytes on the wire, from now (tau): the clock moves by their wire time, and then a bus write's WAIT hands them to
 * the world at the TX's end, stamped tau, when they began (the servos act on an instruction at its last byte, which the world
 * then serves in the tick it falls in). The advance can pass a tick boundary, so a WAIT's tau can be in the tick
 * before its own. A status cannot come before the instruction's last byte, so nothing is lost by waiting. */
static void send(UART_HandleTypeDef *huart, const uint8_t *data, uint16_t size)
{
    rtb_ns tau = rtb_now();
    rtb_port_advance(tau + wire_ns(size, huart->Init.BaudRate));
    if (huart->Instance == USART3) {
        bus = huart;
        schedule(rtb_exchange_wait(RTB_LINK_DXL, tau, data, size));
    }
    *tc_flag(huart) = 1;
}

/* ST's UART_DMATransmitCplt, normal mode: the DMA is done; the UART's TC interrupt ends the transfer */
static void dma_tx_done(DMA_HandleTypeDef *hdma)
{
    UART_HandleTypeDef *huart = (UART_HandleTypeDef *)hdma->Parent;
    huart->TxXferCount = 0;
    CLEAR_BIT(huart->Instance->CR3, USART_CR3_DMAT);
    SET_BIT(huart->Instance->CR1, USART_CR1_TCIE);
    rtb_irq_raise(uart_line(huart->Instance));
}

HAL_StatusTypeDef HAL_UART_Transmit_DMA(UART_HandleTypeDef *huart, uint8_t *pData, uint16_t Size)
{
    rtb_port_io();
    if (huart->gState != HAL_UART_STATE_READY)
        return HAL_BUSY;
    if (pData == NULL || Size == 0U || huart->hdmatx == NULL)
        return HAL_ERROR;
    huart->pTxBuffPtr = pData;
    huart->TxXferSize = Size;
    huart->TxXferCount = Size;
    huart->ErrorCode = HAL_UART_ERROR_NONE;
    huart->gState = HAL_UART_STATE_BUSY_TX;
    huart->hdmatx->XferCpltCallback = dma_tx_done;
    huart->hdmatx->XferHalfCpltCallback = NULL;
    rtb_dma_start(huart->hdmatx, (uint32_t)(uintptr_t)&huart->Instance->TDR, (uint32_t)(uintptr_t)pData, Size);
    SET_BIT(huart->Instance->CR3, USART_CR3_DMAT);
    send(huart, pData, Size);
    rtb_dma_complete(huart->hdmatx);
    rtb_irq_deliver();
    return HAL_OK;
}

HAL_StatusTypeDef HAL_UART_Transmit_IT(UART_HandleTypeDef *huart, uint8_t *pData, uint16_t Size)
{
    rtb_port_io();
    if (huart->gState != HAL_UART_STATE_READY)
        return HAL_BUSY;
    if (pData == NULL || Size == 0U)
        return HAL_ERROR;
    huart->pTxBuffPtr = pData;
    huart->TxXferSize = Size;
    huart->TxXferCount = Size;
    huart->ErrorCode = HAL_UART_ERROR_NONE;
    huart->gState = HAL_UART_STATE_BUSY_TX;
    send(huart, pData, Size);
    huart->TxXferCount = 0;
    SET_BIT(huart->Instance->CR1, USART_CR1_TCIE);
    rtb_irq_raise(uart_line(huart->Instance));
    rtb_irq_deliver();
    return HAL_OK;
}

/* ST's UART_DMAReceiveCplt and UART_DMARxHalfCplt */
static void dma_rx_done(DMA_HandleTypeDef *hdma)
{
    UART_HandleTypeDef *huart = (UART_HandleTypeDef *)hdma->Parent;
    if (!(hdma->Instance->CR & DMA_SxCR_CIRC)) {
        huart->RxXferCount = 0U;
        CLEAR_BIT(huart->Instance->CR3, USART_CR3_DMAR);
        huart->RxState = HAL_UART_STATE_READY;
    }
    HAL_UART_RxCpltCallback(huart);
}

static void dma_rx_half(DMA_HandleTypeDef *hdma) { HAL_UART_RxHalfCpltCallback((UART_HandleTypeDef *)hdma->Parent); }

HAL_StatusTypeDef HAL_UART_Receive_DMA(UART_HandleTypeDef *huart, uint8_t *pData, uint16_t Size)
{
    rtb_port_io();
    if (huart->RxState != HAL_UART_STATE_READY)
        return HAL_BUSY;
    if (pData == NULL || Size == 0U || huart->hdmarx == NULL)
        return HAL_ERROR;
    huart->pRxBuffPtr = pData;
    huart->RxXferSize = Size;
    huart->ErrorCode = HAL_UART_ERROR_NONE;
    huart->RxState = HAL_UART_STATE_BUSY_RX;
    huart->hdmarx->XferCpltCallback = dma_rx_done;
    huart->hdmarx->XferHalfCpltCallback = dma_rx_half;
    rtb_dma_start(huart->hdmarx, (uint32_t)(uintptr_t)&huart->Instance->RDR, (uint32_t)(uintptr_t)pData, Size);
    SET_BIT(huart->Instance->CR1, USART_CR1_PEIE);
    SET_BIT(huart->Instance->CR3, USART_CR3_EIE | USART_CR3_DMAR);
    return HAL_OK;
}

/* ST's handler, for what the model raises: the TC that ends a transmission (UART_EndTransmit_IT) */
void HAL_UART_IRQHandler(UART_HandleTypeDef *huart)
{
    rtb_port_io();
    int *tc = tc_flag(huart);
    if (*tc && (huart->Instance->CR1 & USART_CR1_TCIE)) {
        *tc = 0;
        CLEAR_BIT(huart->Instance->CR1, USART_CR1_TCIE);
        huart->gState = HAL_UART_STATE_READY;
        HAL_UART_TxCpltCallback(huart);
    }
}
