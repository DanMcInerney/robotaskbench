/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The PCA9534 I/O expander on the Multi-ranger, at I2C1 0x20, as
 * Bitcraze's pca95x4.c and multiranger.c drive it: its pins are the five VL53L1x chips' XSHUT lines (chips.c wires
 * them). Figures are the PCA9534 datasheet's unless marked.
 *
 * - Registers, chosen by the command byte (no auto-increment): 0x00 input (pin levels, through the polarity
 *   register), 0x01 output latch (reads return the latch), 0x02 polarity, 0x03 configuration (1: input).
 * - Power-on: output 0xFF, polarity 0x00, configuration 0xFF.
 * - A pin configured as an input floats to the board's level: high, on the assumption (unconfirmed, no schematic
 *   read) that the deck pulls each XSHUT up, so all five rangers are awake at power-on. An output drives its latch.
 *   Wired pins hear each change of level. */
#include <string.h>

#include "models.h"
#include "regchip.h"
#include "rtb.h"

enum { INPUT = 0x00, OUTPUT = 0x01, POLARITY = 0x02, CONFIG = 0x03 };
#define PULLED_UP 0xFFu /* (unconfirmed) every pin's level when no one drives it */

static struct {
    rtb_regchip i2c;
    uint8_t r[4];
    uint8_t level; /* the pins as they stand */
    rtb_pin_fn fn[8];
    void *arg[8];
} pca;

static uint8_t pin_levels(void)
{
    return (uint8_t)((pca.r[CONFIG] & PULLED_UP) | (~pca.r[CONFIG] & pca.r[OUTPUT]));
}

static void settle(void)
{
    uint8_t now = pin_levels();
    uint8_t changed = (uint8_t)(now ^ pca.level);
    pca.level = now;
    for (int pin = 0; pin < 8; pin++)
        if ((changed & (1u << pin)) && pca.fn[pin] != NULL)
            pca.fn[pin](pca.arg[pin], (now >> pin) & 1);
}

static void check(uint32_t index)
{
    if (index > CONFIG)
        rtb_fatal("PCA9534: command byte 0x%02X selects no register", (unsigned)index);
}

static uint8_t pca_read(rtb_regchip *c, uint32_t index)
{
    (void)c;
    check(index);
    if (index == INPUT)
        return (uint8_t)(pca.level ^ pca.r[POLARITY]);
    return pca.r[index];
}

static void pca_write(rtb_regchip *c, uint32_t index, uint8_t value)
{
    (void)c;
    check(index);
    if (index == INPUT)
        return; /* read-only */
    pca.r[index] = value;
    settle();
}

static const rtb_regchip_ops pca_ops = {
    .index_bytes = 1, .index_mask = 0xFF, .increment = 0, .read = pca_read, .write = pca_write};

void rtb_pca9534_power_on(void)
{
    memset(&pca, 0, sizeof(pca));
    pca.r[OUTPUT] = 0xFF;
    pca.r[POLARITY] = 0x00;
    pca.r[CONFIG] = 0xFF;
    pca.level = pin_levels();
    rtb_regchip_attach(&pca.i2c, "PCA9534", RTB_I2C1, 0x20, &pca_ops, NULL);
}

void rtb_pca9534_wire(int pin, rtb_pin_fn fn, void *arg)
{
    if (pin < 0 || pin > 7 || pca.fn[pin] != NULL)
        rtb_fatal("PCA9534: pin P%d cannot be wired", pin);
    pca.fn[pin] = fn;
    pca.arg[pin] = arg;
}
