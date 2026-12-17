/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * An I2C chip that is a file of registers (chips/regchip.h). */
#include <math.h>

#include "regchip.h"
#include "rtb_fatal.h"

static rtb_regchip *of(rtb_i2c_chip *chip) { return (rtb_regchip *)chip->state; }

static const char *const PHASE_NAMES[] = {"IDLE", "IGNORING", "INDEX", "DATA", "READ"}; /* for the refusals */

static int on_start(rtb_i2c_chip *chip, int read)
{
    rtb_regchip *c = of(chip);
    if (c->ops->answers != NULL && !c->ops->answers(c)) {
        c->phase = RTB_REGCHIP_IGNORING;
        return 0;
    }
    c->took_part = 1;
    if (read) {
        c->phase = RTB_REGCHIP_READ;
    } else {
        c->phase = RTB_REGCHIP_INDEX;
        c->index_got = 0;
        c->index_partial = 0;
    }
    return 1;
}

static int on_write(rtb_i2c_chip *chip, uint8_t byte)
{
    rtb_regchip *c = of(chip);
    const rtb_regchip_ops *ops = c->ops;
    switch (c->phase) {
    case RTB_REGCHIP_IGNORING:
        return 0;
    case RTB_REGCHIP_INDEX:
        if (ops->pairs) {
            c->index = byte & ops->index_mask;
            c->phase = RTB_REGCHIP_DATA;
            return 1;
        }
        c->index_partial = (c->index_partial << 8) | byte;
        if (++c->index_got == ops->index_bytes) {
            c->index = c->index_partial & ops->index_mask;
            c->phase = RTB_REGCHIP_DATA;
        }
        return 1;
    case RTB_REGCHIP_DATA:
        ops->write(c, c->index, byte);
        c->written++;
        if (ops->pairs)
            c->phase = RTB_REGCHIP_INDEX;
        else if (ops->increment)
            c->index = (c->index + 1u) & ops->index_mask;
        return 1;
    case RTB_REGCHIP_IDLE:
    case RTB_REGCHIP_READ:
    default:
        rtb_refused(chip->name, "write", RTB_NAMES(PHASE_NAMES), (int)c->phase); /* only after a write START */
    }
}

static uint8_t on_read(rtb_i2c_chip *chip, int last)
{
    (void)last;
    rtb_regchip *c = of(chip);
    switch (c->phase) {
    case RTB_REGCHIP_IGNORING:
        return 0xFF;
    case RTB_REGCHIP_READ: {
        uint8_t v = c->ops->read(c, c->index);
        if (c->ops->increment)
            c->index = (c->index + 1u) & c->ops->index_mask;
        return v;
    }
    case RTB_REGCHIP_IDLE:
    case RTB_REGCHIP_INDEX:
    case RTB_REGCHIP_DATA:
    default:
        rtb_refused(chip->name, "read", RTB_NAMES(PHASE_NAMES), (int)c->phase); /* only after a read START */
    }
}

static void on_stop(rtb_i2c_chip *chip)
{
    rtb_regchip *c = of(chip);
    if (c->took_part && c->ops->stop != NULL)
        c->ops->stop(c);
    c->phase = RTB_REGCHIP_IDLE;
    c->took_part = 0;
    c->written = 0;
}

void rtb_regchip_attach(rtb_regchip *c, const char *name, int bus, uint8_t address, const rtb_regchip_ops *ops,
                        void *model)
{
    c->i2c.name = name;
    c->i2c.bus = bus;
    c->i2c.address = address;
    c->i2c.start = on_start;
    c->i2c.write = on_write;
    c->i2c.read = on_read;
    c->i2c.stop = on_stop;
    c->i2c.state = c;
    c->ops = ops;
    c->model = model;
    c->index = 0;
    c->phase = RTB_REGCHIP_IDLE;
    c->took_part = c->index_got = 0;
    c->written = 0;
    rtb_i2c_attach(&c->i2c);
}

int32_t rtb_quantize(double value, int32_t lo, int32_t hi)
{
    double r = floor(value + 0.5); /* GO's readings are finite: chips.c checks them at the boundary */
    if (r < (double)lo)
        return lo;
    if (r > (double)hi)
        return hi;
    return (int32_t)r;
}
