/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The buses' wiring (chips/rtb_bus.h): which chips hear a transfer, ACKs as wired-OR, read bytes as wired-AND, and
 * each bus's transfer time. The drivers (bsp/i2c_drv.c, bsp/deck_spi.c, bsp/uart_syslink.c)
 * schedule a transfer's end with its time; register behaviour is the chips'.
 * STAGE: final in shape. */
#include <stddef.h>

#include "rtb.h"
#include "rtb_bus.h"
#include "rtb_gpio.h"

/* Transfer times (rtb_bus.h) */
rtb_ns rtb_i2c_transfer_ns(uint32_t bytes_on_wire, uint32_t starts)
{
    /* 400 kHz: 2.5 us a bit; 9 bits a byte (8 and the ACK); a START or repeated START and the STOP about 1 bit each */
    return (rtb_ns)(bytes_on_wire * 9u + starts + 1u) * 2500u;
}

rtb_ns rtb_spi_transfer_ns(uint32_t bytes, uint16_t prescaler)
{
    /* SPI1 is on APB2 (84 MHz); ST's prescaler constants are BR[2:0] << 3, dividing by 2 << BR */
    uint32_t divider = 2u << ((prescaler >> 3) & 7u);
    return ((rtb_ns)bytes * 8u * divider * 1000000000ull) / 84000000u;
}

rtb_ns rtb_uart_transfer_ns(uint32_t bytes) { return (rtb_ns)bytes * 10000u; /* 1 Mbaud, 10 bits a byte */ }

static rtb_i2c_chip *i2c_chips[RTB_I2C_BUSES];
static rtb_spi_chip *spi_chips;

void rtb_i2c_attach(rtb_i2c_chip *chip)
{
    if (chip->bus < 0 || chip->bus >= RTB_I2C_BUSES)
        rtb_fatal("i2c: chip %s on bus %d, which does not exist", chip->name, chip->bus);
    rtb_i2c_chip **p = &i2c_chips[chip->bus];
    while (*p != NULL)
        p = &(*p)->next;
    chip->next = NULL;
    *p = chip;
}

#define RTB_I2C_MAX_LISTENERS 8

int rtb_i2c_transfer(int bus, const rtb_i2c_segment *segments, int count)
{
    uint32_t bytes, starts;
    return rtb_i2c_transfer_counted(bus, segments, count, &bytes, &starts);
}

int rtb_i2c_transfer_counted(int bus, const rtb_i2c_segment *segments, int count, uint32_t *bytes, uint32_t *starts)
{
    *bytes = 0;
    *starts = 0;
    if (bus < 0 || bus >= RTB_I2C_BUSES)
        rtb_fatal("i2c: transfer on bus %d, which does not exist", bus);
    /* every chip a START addressed in this transfer, in attach order, to receive the STOP */
    rtb_i2c_chip *involved[RTB_I2C_MAX_LISTENERS];
    int n_involved = 0;
    int ok = 1;
    for (int s = 0; s < count && ok; s++) {
        const rtb_i2c_segment *seg = &segments[s];
        ++*starts;
        ++*bytes; /* the address byte */
        rtb_i2c_chip *listening[RTB_I2C_MAX_LISTENERS];
        int n = 0, acked = 0;
        for (rtb_i2c_chip *c = i2c_chips[bus]; c != NULL; c = c->next) {
            if (c->address != seg->address)
                continue;
            if (n == RTB_I2C_MAX_LISTENERS)
                rtb_fatal("i2c: more than %d chips at address 0x%02X", RTB_I2C_MAX_LISTENERS, seg->address);
            int ack = c->start(c, seg->read);
            listening[n++] = c;
            acked |= ack;
            int known = 0;
            for (int i = 0; i < n_involved; i++)
                known |= involved[i] == c;
            if (!known && n_involved < RTB_I2C_MAX_LISTENERS)
                involved[n_involved++] = c;
        }
        if (!acked) {
            ok = 0;
            break;
        }
        for (uint32_t i = 0; i < seg->len && ok; i++) {
            ++*bytes;
            if (seg->read) {
                uint8_t value = 0xFF; /* the bus idles high */
                for (int k = 0; k < n; k++)
                    value &= listening[k]->read(listening[k], i + 1u == seg->len);
                seg->data[i] = value;
            } else {
                int ack = 0;
                for (int k = 0; k < n; k++)
                    ack |= listening[k]->write(listening[k], seg->data[i]);
                ok = ack;
            }
        }
    }
    for (int i = 0; i < n_involved; i++)
        if (involved[i]->stop != NULL)
            involved[i]->stop(involved[i]);
    return ok;
}

void rtb_spi_attach(rtb_spi_chip *chip)
{
    rtb_spi_chip **p = &spi_chips;
    while (*p != NULL)
        p = &(*p)->next;
    chip->next = NULL;
    *p = chip;
}

void rtb_spi_exchange(const uint8_t *tx, uint8_t *rx, uint32_t len)
{
    for (uint32_t i = 0; i < len; i++) {
        uint8_t mosi = tx != NULL ? tx[i] : 0xFF;
        uint8_t miso = 0xFF;
        for (rtb_spi_chip *c = spi_chips; c != NULL; c = c->next)
            if (rtb_gpio_level(c->cs_port, c->cs_pin) == 0)
                miso &= c->exchange(c, mosi);
        if (rx != NULL)
            rx[i] = miso;
    }
}
