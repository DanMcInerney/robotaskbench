/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * In place of 2026.08's src/drivers/src/uart_syslink.c (USART6, DMA2, the TXEN EXTI and CoreDebug): the same API
 * (uart_syslink.h) on RTB's nRF51 (chips/rtb_bus.h), for the functions kept code calls.
 *
 * - uartslkInit enables USART6 and its TX DMA stream (DMA2_Stream7) at NVIC_SYSLINK_UART_PRI and
 *   NVIC_SYSLINK_DMA_PRI, as uartslkInit and uartslkDmaInit do (uart_syslink.c:125-129, 212-216).
 * - Sending (uartslkSendDataDmaBlocking): the caller holds the UART, the frame takes bytes x 10 us at 1 Mbaud
 *   (rtb_uart_transfer_ns), and the caller blocks on its semaphore until the TX DMA stream's interrupt gives it; then
 *   the nRF51 has the frame (rtb_nrf51_receive).
 * - Receiving: the nRF51 hands whole frames to rtb_syslink_send as it starts sending. They go over the line one after
 *   another at 1 Mbaud, the line idle between them; RX is per byte (RXNE, CONFIG_SYSLINK_RX_DMA is off by default),
 *   so the driver never uses the USART's IDLE flag. When a frame's last byte arrives, USART6's interrupt runs the
 *   real driver's byte state machine over the frame (uart_syslink.c:467-560): start bytes, type, length, data,
 *   Fletcher-8 checksum, and ASSERT(0) on a checksum error or a full packet queue, as on a drone with no debugger
 *   attached. The packet enters the queue at its last byte, as on the drone; delivering a frame's bytes together
 *   there instead of one interrupt each is declared (nothing else reads them between). With USART6 disabled
 *   (uartslkPauseRx), or a frame not yet read when the next one lands, the bytes are lost, as an overrun loses them.
 * - TXEN, the nRF's hardware RTS (PA4, EXTI4), is never asserted: the nRF51's RX buffer never fills (declared). So
 *   the DMA pause counters uartSyslinkDumpDebugProbe prints stay 0.
 * uartslkTest, uartslkSendData, uartslkSendDataIsrBlocking and uartslkPutchar have no caller in kept code and are not
 * defined. */
#include <stdbool.h>
#include <string.h>

#include "stm32fxxx.h"

#include "FreeRTOS.h"
#include "queue.h"
#include "semphr.h"
#include "task.h"

#include "cfassert.h"
#include "nvicconf.h"
#include "static_mem.h"
#include "syslink.h"
#include "uart_syslink.h"

#define DEBUG_MODULE "U-SLK"
#include "debug.h"

#include "rtb.h"
#include "rtb_bus.h"
#include "rtb_clock.h"
#include "rtb_port.h"

#define UARTSLK_CLKSUM_SIZE 2

static bool isInit;
static xSemaphoreHandle waitUntilSendDone;
static StaticSemaphore_t waitUntilSendDoneBuffer;
static xSemaphoreHandle uartBusy;
static StaticSemaphore_t uartBusyBuffer;
static xQueueHandle syslinkPacketDelivery;
STATIC_MEM_QUEUE_ALLOC(syslinkPacketDelivery, 8, sizeof(SyslinkPacket));
static bool syslinkPacketDeliveryReadyToReceive;

static SyslinkPacket slp;
static SyslinkRxState rxState = waitForFirstStart;
static uint8_t dataIndex;
static uint8_t cksum[UARTSLK_CLKSUM_SIZE];

/* Frames on their way to the STM32: the nRF51's TX line, one frame at a time, in order */
#define RX_FRAMES 16
static struct {
    uint8_t bytes[SYSLINK_MTU + 6];
    uint32_t len;
} rx_frames[RX_FRAMES];
static unsigned rx_head, rx_count;
static rtb_event rx_event;
static rtb_ns rx_line_free; /* when the nRF51's TX line is next idle */
/* What USART6 has received and its interrupt has not yet read */
static uint8_t rx_unread[SYSLINK_MTU + 6];
static uint32_t rx_unread_len;
static uint32_t rx_lost;

/* A frame on its way to the nRF51 */
static uint8_t dmaTXBuffer[SYSLINK_MTU + 6];
static uint32_t tx_len;
static rtb_event tx_event;

void uartslkInit(void)
{
    if (isInit)
        return;
    waitUntilSendDone = xSemaphoreCreateBinaryStatic(&waitUntilSendDoneBuffer);
    uartBusy = xSemaphoreCreateMutexStatic(&uartBusyBuffer);
    syslinkPacketDelivery = STATIC_MEM_QUEUE_CREATE(syslinkPacketDelivery);
    NVIC_InitTypeDef nvic = {
        .NVIC_IRQChannel = DMA2_Stream7_IRQn,
        .NVIC_IRQChannelPreemptionPriority = NVIC_SYSLINK_DMA_PRI,
        .NVIC_IRQChannelSubPriority = 0,
        .NVIC_IRQChannelCmd = ENABLE,
    };
    NVIC_Init(&nvic);
    nvic.NVIC_IRQChannel = USART6_IRQn;
    nvic.NVIC_IRQChannelPreemptionPriority = NVIC_SYSLINK_UART_PRI;
    NVIC_Init(&nvic);
    isInit = true;
}

void uartslkPauseRx(void) { NVIC_DisableIRQ(USART6_IRQn); }

void uartslkResumeRx(void)
{
    rxState = waitForFirstStart;
    NVIC_EnableIRQ(USART6_IRQn);
}

void uartslkEnableIncoming() { syslinkPacketDeliveryReadyToReceive = true; }

void uartslkGetPacketBlocking(SyslinkPacket *packet) { xQueueReceive(syslinkPacketDelivery, packet, portMAX_DELAY); }

/* uart_syslink.c:642-648, with the counters TXEN never moves */
void uartSyslinkDumpDebugProbe()
{
    DEBUG_PRINT("STM dmaPausedCounter: %ld\n", 0L);
    DEBUG_PRINT("STM dmaTxStreamPausedCounter: %ld\n", 0L);
    DEBUG_PRINT("STM dmaResumedCounter: %ld\n", 0L);
    DEBUG_PRINT("STM dmaTxStreamResumedCounter: %ld\n", 0L);
    DEBUG_PRINT("STM dmaSendWhileNrfBufferFull: %ld\n", 0L);
}

/* ---- Sending ---- */

/* The TX DMA stream's transfer-complete interrupt (uartslkDmaTXIsr) */
static void tx_done(void *arg)
{
    (void)arg;
    rtb_nrf51_receive(dmaTXBuffer, tx_len);
    BaseType_t woken = pdFALSE;
    xSemaphoreGiveFromISR(waitUntilSendDone, &woken);
    portYIELD_FROM_ISR(woken);
}

void uartslkSendDataDmaBlocking(uint32_t size, uint8_t *data)
{
    if (!isInit)
        return; /* as the real one, whose DMA uartslkInit sets up */
    if (size > sizeof(dmaTXBuffer))
        rtb_fatal("uart_syslink: a %u-byte frame is longer than syslink's %u", (unsigned)size,
                  (unsigned)sizeof(dmaTXBuffer));
    xSemaphoreTake(uartBusy, portMAX_DELAY);
    memcpy(dmaTXBuffer, data, size);
    tx_len = size;
    rtb_event_after(&tx_event, rtb_uart_transfer_ns(size), DMA2_Stream7_IRQn, tx_done, NULL);
    xSemaphoreTake(waitUntilSendDone, portMAX_DELAY);
    xSemaphoreGive(uartBusy);
}

/* ---- Receiving ---- */

/* uartslkHandleDataFromISR (uart_syslink.c:467-560), one byte */
static void handle_byte(uint8_t c, BaseType_t *const woken)
{
    switch (rxState) {
    case waitForFirstStart:
        rxState = (c == SYSLINK_START_BYTE1) ? waitForSecondStart : waitForFirstStart;
        break;
    case waitForSecondStart:
        rxState = (c == SYSLINK_START_BYTE2) ? waitForType : waitForFirstStart;
        break;
    case waitForType:
        cksum[0] = c;
        cksum[1] = c;
        slp.type = c;
        rxState = waitForLength;
        break;
    case waitForLength:
        if (c <= SYSLINK_MTU) {
            slp.length = c;
            cksum[0] += c;
            cksum[1] += cksum[0];
            dataIndex = 0;
            rxState = (c > 0) ? waitForData : waitForChksum1;
        } else {
            rxState = waitForFirstStart;
        }
        break;
    case waitForData:
        slp.data[dataIndex] = c;
        cksum[0] += c;
        cksum[1] += cksum[0];
        dataIndex++;
        if (dataIndex == slp.length)
            rxState = waitForChksum1;
        break;
    case waitForChksum1:
        if (cksum[0] == c) {
            rxState = waitForChksum2;
        } else {
            rxState = waitForFirstStart; /* checksum error */
            if (!(CoreDebug->DHCSR & CoreDebug_DHCSR_C_DEBUGEN_Msk)) {
                ASSERT(0);
            }
        }
        break;
    case waitForChksum2:
        if (cksum[1] == c) {
            if (!xQueueIsQueueFullFromISR(syslinkPacketDelivery)) {
                if (syslinkPacketDeliveryReadyToReceive)
                    xQueueSendFromISR(syslinkPacketDelivery, (void *)&slp, woken);
            } else if (!(CoreDebug->DHCSR & CoreDebug_DHCSR_C_DEBUGEN_Msk)) {
                ASSERT(0); /* queue overflow */
            }
        } else {
            rxState = waitForFirstStart; /* checksum error */
            ASSERT(0);
        }
        rxState = waitForFirstStart;
        break;
    default:
        ASSERT(0);
        break;
    }
}

/* USART6's interrupt (uartslkIsr's RXNE branch), over the bytes received since it last ran */
void __attribute__((used)) USART6_IRQHandler(void)
{
    BaseType_t woken = pdFALSE;
    uint32_t len = rx_unread_len;
    rx_unread_len = 0;
    for (uint32_t i = 0; i < len; i++)
        handle_byte(rx_unread[i], &woken);
    portYIELD_FROM_ISR(woken);
}

static void rx_arrived(void *arg);

static void rx_schedule(void)
{
    if (rx_count == 0)
        return;
    rtb_ns start = rx_line_free > rtb_now() ? rx_line_free : rtb_now();
    rtb_ns end = start + rtb_uart_transfer_ns(rx_frames[rx_head].len);
    rx_line_free = end;
    rtb_event_at(&rx_event, end, RTB_EVENT_NO_IRQ, rx_arrived, NULL);
}

/* A frame's last byte is in: USART6 has it, and its interrupt follows the NVIC's rules */
static void rx_arrived(void *arg)
{
    (void)arg;
    uint32_t len = rx_frames[rx_head].len;
    if (!NVIC_GetEnableIRQ(USART6_IRQn) || rx_unread_len != 0) {
        rx_lost++;
        rtb_log("uart_syslink: a %u-byte frame from the nRF51 lost (USART6 %s; %u lost)", (unsigned)len,
                rx_unread_len ? "not read in time" : "disabled", (unsigned)rx_lost);
    } else {
        memcpy(rx_unread, rx_frames[rx_head].bytes, len);
        rx_unread_len = len;
    }
    rx_head = (rx_head + 1u) % RX_FRAMES;
    rx_count--;
    rx_schedule();
    if (rx_unread_len != 0) {
        rtb_irq_raise(USART6_IRQn);
        rtb_irq_deliver();
    }
}

void rtb_syslink_send(const uint8_t *frame, size_t len)
{
    if (len > sizeof(rx_frames[0].bytes))
        rtb_fatal("uart_syslink: the nRF51 sent a %u-byte frame", (unsigned)len);
    if (rx_count == RX_FRAMES)
        rtb_fatal("uart_syslink: more than %d frames on the wire at once", RX_FRAMES);
    unsigned slot = (rx_head + rx_count) % RX_FRAMES;
    memcpy(rx_frames[slot].bytes, frame, len);
    rx_frames[slot].len = (uint32_t)len;
    rx_count++;
    if (rx_count == 1)
        rx_schedule();
}
