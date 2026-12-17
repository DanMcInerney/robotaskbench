/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * What the I2C chip models share, and the one place it lives: a chip that is a file of registers behind its address.
 * After the address byte of a write, the master sends the register index (1 byte, or 2 sent MSB first), then data
 * bytes; a read (after a repeated START) returns data from the index. The index survives between transfers, as it
 * does on the chips, and moves on after each data byte where the chip auto-increments. A chip takes part in a
 * transfer only while it answers its address (chips/rtb_bus.h's multi-drop rules): a chip that does not ACK its
 * START reads 0xFF (the bus's idle level, so the wired-AND is untouched) and NACKs every byte.
 *
 * A transfer's phase, `phase`, changes at each START and STOP and moves on with the written bytes:
 * - IDLE between transfers; a STOP returns every phase to it.
 * - A START the chip does not ACK: IGNORING, until the next START.
 * - A write START the chip ACKs: INDEX, collecting the index bytes (`index_got` of them so far); with the index whole,
 *   DATA, each data byte written at the index. In pairs mode each byte moves INDEX to DATA or DATA back to INDEX.
 * - A read START the chip ACKs: READ, each byte read from the index.
 * `took_part` spans the transfer's segments: some START of it was ACKed, so its STOP reaches the model.
 * The phase has no mover: regchip.c's bus callbacks assign it, deliberately, as they run for every byte on the bus,
 * each byte's move sits under the case of the phase it leaves, and START and STOP may come in any phase, so a table
 * would refuse nothing those switches do not (a byte in a phase that takes none ends the program there).
 *
 * Each I2C chip model (bmi088.c, bmp3xx.c, vl53l1x.c, pca9534.c, eeprom_24aa64.c) embeds an rtb_regchip and supplies
 * its register behaviour in an rtb_regchip_ops. */
#ifndef RTB_REGCHIP_H
#define RTB_REGCHIP_H

#include <stdint.h>

#include "rtb_bus.h"

typedef struct rtb_regchip rtb_regchip;

enum rtb_regchip_phase { RTB_REGCHIP_IDLE, RTB_REGCHIP_IGNORING, RTB_REGCHIP_INDEX, RTB_REGCHIP_DATA, RTB_REGCHIP_READ };

typedef struct {
    int index_bytes;     /* 1, or 2 sent MSB first */
    uint32_t index_mask; /* the index wraps within this (0xFF, 0x1FFF, 0xFFFF) */
    int increment;       /* 1: the index moves on after each data byte */
    /* 1: a write is index, data, index, data ... (BMP3's burst write); a lone index byte at the end only sets the
     * index. 0: a write is the index, then data bytes. */
    int pairs;
    /* 1 if the chip answers its address now; 0 if it is powered down or busy (the EEPROM in its write cycle). NULL:
     * always. Asked at each START. */
    int (*answers)(rtb_regchip *c);
    uint8_t (*read)(rtb_regchip *c, uint32_t index);
    /* `c->written` is the count of data bytes this transfer took before this one */
    void (*write)(rtb_regchip *c, uint32_t index, uint8_t value);
    /* The STOP after a transfer whose START the chip ACKed; `c->written` counts the data bytes it took. May be NULL. */
    void (*stop)(rtb_regchip *c);
} rtb_regchip_ops;

struct rtb_regchip {
    rtb_i2c_chip i2c;          /* on its bus; i2c.address is the chip's address now */
    const rtb_regchip_ops *ops;
    void *model;               /* the chip model's own state */
    uint32_t index;            /* the register index */
    /* the transfer in progress */
    enum rtb_regchip_phase phase;
    int took_part;             /* some START of this transfer was ACKed */
    int index_got;             /* INDEX: the index bytes received */
    uint32_t index_partial;    /* INDEX: their value so far */
    uint32_t written;          /* data bytes taken this transfer */
};

/* Attaches the chip to its bus (rtb_i2c_attach) at `address`. */
void rtb_regchip_attach(rtb_regchip *c, const char *name, int bus, uint8_t address, const rtb_regchip_ops *ops,
                        void *model);

/* Little helpers the models share for their register contents */
static inline void rtb_put_be16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)(v >> 8);
    p[1] = (uint8_t)v;
}
static inline void rtb_put_le16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
}
static inline uint16_t rtb_get_be16(const uint8_t *p) { return (uint16_t)((p[0] << 8) | p[1]); }

/* A reading turned into a chip's integer format: rounded to nearest (halves up) and saturated to [lo, hi] */
int32_t rtb_quantize(double value, int32_t lo, int32_t hi);

#endif
