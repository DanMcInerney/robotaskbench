/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The PMW3901 optical flow sensor on the Flow v2: SPI1, mode 0, chip select on the deck's IO3, PB4, as Bitcraze's pmw3901.c and flowdeck_v1v2.c drive it. Figures are from the driver unless marked; PixArt's datasheet is not public.
 *
 * - A transaction is one CS-low period: an address byte (bit 7 set: write), then a data byte to write or one to read.
 *   Address 0x16 read is the motion burst: 12 bytes. 0x7F selects the register bank; the vendor's init writes in other
 *   banks are taken and have no effect.
 * - IDs: product 0x00 = 0x49, inverse 0x5F = 0xB6 (the values the driver requires). 0x3A = 0x5A is the power-up
 *   reset: motion cleared.
 * - Motion: each tick adds GO's counts along the chip's own x and y, fractions carried. Reading the motion register
 *   (0x02) or the burst latches the whole counts into the delta registers and clears them. The motion byte is 0xB0
 *   when motion was latched (bit 7 and the reserved bits 5:4 the driver's `== 0xB0` sees set) and 0x30 when there was
 *   none (assumed: bits 5:4 as with motion).
 * - Burst: motion, observation (0x00, assumed), delta X and Y (int16 LE), squal (GO's), raw sum 0x40, max 0x80, min
 *   0x20 (assumed), shutter (GO's), upper byte first.
 * - MISO during an address byte, and after the bytes a transaction defines, is 0x00 (assumed). */
#include <string.h>

#include "models.h"
#include "regchip.h"
#include "rtb.h"
#include "rtb_bus.h"
#include "rtb_gpio.h"

#define CS_PORT RTB_PB
#define CS_PIN 4
#define BURST 0x16
#define BURST_LEN 12

enum { PRODUCT_ID = 0x00, MOTION = 0x02, DELTA_X_L = 0x03, SQUAL = 0x07, POWER_UP_RESET = 0x3A, INVERSE_ID = 0x5F,
       BANK = 0x7F };

static struct {
    rtb_spi_chip spi;
    uint8_t r[0x80]; /* bank 0 */
    uint8_t bank;
    double acc[2];   /* counts not yet latched */
    uint32_t squal, shutter;
    /* the transaction */
    int pos;         /* bytes moved since CS fell */
    uint8_t address;
    uint8_t burst[BURST_LEN];
} flow;

static void reset_registers(void)
{
    memset(flow.r, 0, sizeof(flow.r));
    flow.r[PRODUCT_ID] = 0x49;
    flow.r[INVERSE_ID] = 0xB6;
    flow.r[MOTION] = 0x30;
    flow.bank = 0;
    flow.acc[0] = flow.acc[1] = 0.0;
}

/* Latches the accumulated motion into the motion and delta registers */
static void latch_motion(void)
{
    int16_t d[2];
    for (int i = 0; i < 2; i++) {
        double whole = (double)(int64_t)flow.acc[i]; /* toward zero: the fraction carries */
        flow.acc[i] -= whole;
        d[i] = (int16_t)rtb_quantize(whole, -32768, 32767); /* beyond int16, the excess is lost */
    }
    flow.r[MOTION] = (d[0] != 0 || d[1] != 0) ? 0xB0 : 0x30;
    rtb_put_le16(&flow.r[DELTA_X_L], (uint16_t)d[0]);
    rtb_put_le16(&flow.r[DELTA_X_L + 2], (uint16_t)d[1]);
    flow.r[SQUAL] = (uint8_t)flow.squal;
}

static void fill_burst(void)
{
    latch_motion();
    uint8_t *b = flow.burst;
    b[0] = flow.r[MOTION];
    b[1] = 0x00; /* observation (assumed) */
    memcpy(&b[2], &flow.r[DELTA_X_L], 4);
    b[6] = (uint8_t)flow.squal;
    b[7] = 0x40; /* raw data sum, max, min (assumed) */
    b[8] = 0x80;
    b[9] = 0x20;
    b[10] = (uint8_t)(flow.shutter >> 8);
    b[11] = (uint8_t)flow.shutter;
}

static uint8_t read_register(uint8_t address)
{
    if (flow.bank != 0)
        rtb_fatal("PMW3901: a read of 0x%02X in bank 0x%02X is not modelled", address, flow.bank);
    if (address == MOTION)
        latch_motion();
    return flow.r[address];
}

static void write_register(uint8_t address, uint8_t value)
{
    if (address == BANK) {
        flow.bank = value;
        return;
    }
    if (flow.bank != 0)
        return; /* the vendor's init in the other banks */
    if (address == POWER_UP_RESET) {
        if (value == 0x5A)
            reset_registers();
        return;
    }
    if (address == PRODUCT_ID || address == INVERSE_ID || (address >= MOTION && address <= SQUAL))
        return; /* read-only */
    flow.r[address] = value;
}

static uint8_t flow_exchange(rtb_spi_chip *chip, uint8_t mosi)
{
    (void)chip;
    int pos = flow.pos++;
    if (pos == 0) {
        flow.address = mosi;
        if (mosi == BURST)
            fill_burst();
        return 0x00;
    }
    uint8_t address = flow.address & 0x7F;
    if (flow.address & 0x80) {
        if (pos == 1)
            write_register(address, mosi);
        return 0x00;
    }
    if (address == BURST)
        return pos - 1 < BURST_LEN ? flow.burst[pos - 1] : 0x00;
    return pos == 1 ? read_register(address) : 0x00;
}

/* rtb_gpio.h's watch on the CS pin (rtb_bus.h: the bus selects by the pin's level and reports no edges) */
static void cs_changed(int port, int pin, int level, void *arg)
{
    (void)port;
    (void)pin;
    (void)level;
    (void)arg;
    flow.pos = 0; /* a falling edge starts a transaction; a rising one ends it */
}

void rtb_pmw3901_power_on(void)
{
    memset(&flow, 0, sizeof(flow));
    reset_registers();
    flow.spi.name = "PMW3901";
    flow.spi.cs_port = CS_PORT;
    flow.spi.cs_pin = CS_PIN;
    flow.spi.exchange = flow_exchange;
    rtb_spi_attach(&flow.spi);
    rtb_gpio_watch(CS_PORT, CS_PIN, cs_changed, NULL);
}

void rtb_pmw3901_tick(const rtb_go *go)
{
    flow.acc[0] += (double)go->flow_counts[0];
    flow.acc[1] += (double)go->flow_counts[1];
    flow.squal = go->squal > 0xFF ? 0xFF : go->squal;
    flow.shutter = go->shutter > 0xFFFF ? 0xFFFF : go->shutter;
}
