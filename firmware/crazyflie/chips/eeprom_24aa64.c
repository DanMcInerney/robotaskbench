/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The 24AA64 EEPROM at I2C1 0x50, as Bitcraze's eeprom.c drives it:
 * the configuration block and parameter storage. Figures are the 24AA64 datasheet's unless
 * marked.
 *
 * - 8 KB, a 16-bit address sent MSB first (its top 3 bits ignored), 32-byte pages. Sequential reads run on and wrap at
 *   8 KB; a write's data bytes wrap within their page.
 * - A write of at least one data byte after the two address bytes starts a write cycle at its STOP: 5 ms (assumed,
 *   the datasheet's maximum), during which the chip answers no START, read or write. A shorter write (eeprom.c's ACK
 *   poll is a bare 1-byte write, up to 30 of them) starts no cycle and changes nothing, so polling does not prolong
 *   the cycle it waits for.
 * - The memory is the exchange's persist area: blank (0xFF) at the episode's first power-on, as on a new board, and
 *   kept across firmware restarts within the episode, as a real EEPROM keeps it. A write commits at its STOP: the
 *   chip's own supply carries the cycle through an STM32 reset. */
#include <string.h>

#include "models.h"
#include "regchip.h"
#include "rtb.h"
#include "rtb_clock.h"

#define EEPROM_SIZE RTB_PERSIST_EEPROM
#define PAGE 32u
#define WRITE_CYCLE_NS (5ull * RTB_NS_PER_MS) /* (assumed) */

static struct {
    rtb_regchip i2c;
    uint8_t memory[EEPROM_SIZE];
    rtb_ns busy_until;
    /* the page write in progress */
    uint32_t page;           /* the page's first address */
    uint32_t first;          /* the first data byte's offset in the page */
    uint8_t latch[PAGE];
    uint32_t latched;        /* bit i: latch[i] holds a byte to write */
} ee;

static int ee_answers(rtb_regchip *c)
{
    (void)c;
    return rtb_now() >= ee.busy_until;
}

static uint8_t ee_read(rtb_regchip *c, uint32_t index)
{
    (void)c;
    return ee.memory[index];
}

static void ee_write(rtb_regchip *c, uint32_t index, uint8_t value)
{
    if (c->written == 0) {
        ee.page = index & ~(PAGE - 1u);
        ee.first = index & (PAGE - 1u);
        ee.latched = 0;
    }
    uint32_t at = (ee.first + c->written) & (PAGE - 1u);
    ee.latch[at] = value;
    ee.latched |= 1u << at;
}

static void ee_stop(rtb_regchip *c)
{
    if (c->written == 0)
        return; /* a read, or a write shorter than its address: no cycle */
    for (uint32_t i = 0; i < PAGE; i++)
        if (ee.latched & (1u << i))
            ee.memory[ee.page + i] = ee.latch[i];
    ee.latched = 0;
    ee.busy_until = rtb_now() + WRITE_CYCLE_NS;
}

static const rtb_regchip_ops ee_ops = {.index_bytes = 2,
                                       .index_mask = EEPROM_SIZE - 1u,
                                       .increment = 1,
                                       .answers = ee_answers,
                                       .read = ee_read,
                                       .write = ee_write,
                                       .stop = ee_stop};

void rtb_eeprom_power_on(rtb_persist *persist)
{
    memset(&ee, 0, sizeof(ee));
    memcpy(ee.memory, persist->eeprom, EEPROM_SIZE);
    rtb_regchip_attach(&ee.i2c, "24AA64", RTB_I2C1, 0x50, &ee_ops, NULL);
}

void rtb_eeprom_save(rtb_persist *persist) { memcpy(persist->eeprom, ee.memory, EEPROM_SIZE); }
