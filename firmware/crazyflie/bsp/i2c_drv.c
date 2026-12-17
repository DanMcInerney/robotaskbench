/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * In place of 2026.08's src/drivers/src/i2c_drv.c (I2C and DMA registers): the same API (i2c_drv.h) on RTB's buses
 * (chips/rtb_bus.h).
 *
 * As the real driver: a mutex per bus; the caller copies its message in, the transfer runs, and the caller blocks
 * on the bus's semaphore, with the driver's 1000 ms timeout, until the transfer ends. Here the chips answer at the
 * transfer's start and the end is an event at the bus's transfer time (rtb_i2c_transfer_ns), delivered as the bus's
 * event interrupt (I2C1_EV, I2C3_EV), which gives the semaphore as the driver's ISR does. i2cdrvInit enables the
 * bus's event and error lines at NVIC_I2C_PRI, as i2cdrvInitBus does (i2c_drv.c:272-278). A NACK is retried as the
 * driver's error ISR retries it (I2C_MAX_RETRIES, 2, i2c_drv.c:585), and each attempt costs its time on the wire up
 * to the NACK. A message that times out (1000 ms) is abandoned as the driver abandons it. */
#include <stdbool.h>
#include <string.h>

#include "FreeRTOS.h"
#include "queue.h"
#include "semphr.h"
#include "task.h"

#include "cfassert.h"
#include "i2c_drv.h"
#include "nvicconf.h"

#include "rtb.h"
#include "rtb_bus.h"
#include "rtb_clock.h"

#define I2C_DEFAULT_CLOCK_SPEED 400000
#define I2C_MAX_RETRIES 2
#define I2C_MESSAGE_TIMEOUT M2T(1000)

static const I2cDef sensorBusDef = {
    .i2cPort = I2C3,
    .i2cEVIRQn = I2C3_EV_IRQn,
    .i2cERIRQn = I2C3_ER_IRQn,
    .i2cClockSpeed = I2C_DEFAULT_CLOCK_SPEED,
};
static const I2cDef deckBusDef = {
    .i2cPort = I2C1,
    .i2cEVIRQn = I2C1_EV_IRQn,
    .i2cERIRQn = I2C1_ER_IRQn,
    .i2cClockSpeed = I2C_DEFAULT_CLOCK_SPEED,
};

I2cDrv sensorsBus = {.def = &sensorBusDef};
I2cDrv deckBus = {.def = &deckBusDef};

static rtb_event transfer_end[RTB_I2C_BUSES];

static int bus_of(const I2cDrv *i2c) { return i2c == &sensorsBus ? RTB_I2C3 : RTB_I2C1; }

void i2cdrvInit(I2cDrv *i2c)
{
    NVIC_InitTypeDef nvic = {
        .NVIC_IRQChannelPreemptionPriority = NVIC_I2C_PRI,
        .NVIC_IRQChannelSubPriority = 0,
        .NVIC_IRQChannelCmd = ENABLE,
    };
    nvic.NVIC_IRQChannel = (uint8_t)i2c->def->i2cEVIRQn;
    NVIC_Init(&nvic);
    nvic.NVIC_IRQChannel = (uint8_t)i2c->def->i2cERIRQn;
    NVIC_Init(&nvic);
    i2c->isBusFreeSemaphore = xSemaphoreCreateBinaryStatic(&i2c->isBusFreeSemaphoreBuffer);
    i2c->isBusFreeMutex = xSemaphoreCreateMutexStatic(&i2c->isBusFreeMutexBuffer);
}

void i2cdrvCreateMessage(I2cMessage *message, uint8_t slaveAddress, I2cDirection direction, uint32_t length,
                         const uint8_t *buffer)
{
    ASSERT_DMA_SAFE(buffer);
    message->slaveAddress = slaveAddress;
    message->direction = direction;
    message->isInternal16bit = false;
    message->internalAddress = I2C_NO_INTERNAL_ADDRESS;
    message->messageLength = length;
    message->status = i2cAck;
    message->buffer = (uint8_t *)buffer;
    message->nbrOfRetries = I2C_MAX_RETRIES;
}

void i2cdrvCreateMessageIntAddr(I2cMessage *message, uint8_t slaveAddress, bool IsInternal16, uint16_t intAddress,
                                I2cDirection direction, uint32_t length, const uint8_t *buffer)
{
    ASSERT_DMA_SAFE(buffer);
    message->slaveAddress = slaveAddress;
    message->direction = direction;
    message->isInternal16bit = IsInternal16;
    message->internalAddress = intAddress;
    message->messageLength = length;
    message->status = i2cAck;
    message->buffer = (uint8_t *)buffer;
    message->nbrOfRetries = I2C_MAX_RETRIES;
}

/* One attempt of the message on the wire: returns 1 if every address and written byte was ACKed, and the bytes it
 * moved up to its end or its NACK (address bytes included) and the STARTs it took, for its time */
static int attempt(int bus, I2cMessage *m, uint32_t *bytes, uint32_t *starts)
{
    uint8_t index[2];
    uint32_t index_len = 0;
    if (m->internalAddress != I2C_NO_INTERNAL_ADDRESS) {
        if (m->isInternal16bit)
            index[index_len++] = (uint8_t)(m->internalAddress >> 8);
        index[index_len++] = (uint8_t)(m->internalAddress & 0xFF);
    }
    rtb_i2c_segment seg[2];
    int count = 0;
    if (m->direction == i2cWrite) {
        /* the index and the data go out as one write: the real driver sends them back to back */
        static uint8_t wire[2 + 256];
        if (m->messageLength > sizeof(wire) - index_len)
            rtb_fatal("i2c_drv: a %u-byte write is longer than RTB's %u", (unsigned)m->messageLength,
                      (unsigned)(sizeof(wire) - index_len));
        memcpy(wire, index, index_len);
        memcpy(wire + index_len, m->buffer, m->messageLength);
        seg[count++] = (rtb_i2c_segment){m->slaveAddress, 0, wire, index_len + m->messageLength};
    } else {
        if (index_len)
            seg[count++] = (rtb_i2c_segment){m->slaveAddress, 0, index, index_len};
        seg[count++] = (rtb_i2c_segment){m->slaveAddress, 1, m->buffer, m->messageLength};
    }
    return rtb_i2c_transfer_counted(bus, seg, count, bytes, starts);
}

static void transfer_done(void *arg)
{
    I2cDrv *i2c = (I2cDrv *)arg;
    BaseType_t woken = pdFALSE;
    xSemaphoreGiveFromISR(i2c->isBusFreeSemaphore, &woken);
    portYIELD_FROM_ISR(woken);
}

bool i2cdrvMessageTransfer(I2cDrv *i2c, I2cMessage *message)
{
    bool status = false;
    int bus = bus_of(i2c);
    xSemaphoreTake(i2c->isBusFreeMutex, portMAX_DELAY);
    memcpy(&i2c->txMessage, message, sizeof(I2cMessage));

    rtb_ns wire = 0;
    int ok = 0;
    for (int tries = 0; tries <= i2c->txMessage.nbrOfRetries && !ok; tries++) {
        uint32_t bytes, starts;
        ok = attempt(bus, &i2c->txMessage, &bytes, &starts);
        wire += rtb_i2c_transfer_ns(bytes, starts);
    }
    i2c->txMessage.status = ok ? i2cAck : i2cNack;
    rtb_event_after(&transfer_end[bus], wire, (int)i2c->def->i2cEVIRQn, transfer_done, i2c);

    if (xSemaphoreTake(i2c->isBusFreeSemaphore, I2C_MESSAGE_TIMEOUT) == pdTRUE) {
        if (i2c->txMessage.status == i2cAck)
            status = true;
    } else {
        rtb_event_cancel(&transfer_end[bus]);
    }
    xSemaphoreGive(i2c->isBusFreeMutex);
    return status;
}
