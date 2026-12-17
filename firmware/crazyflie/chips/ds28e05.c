/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The decks' 1-wire memories: one DS28E05 on the Flow v2 and one on the Multi-ranger, on the nRF51's 1-wire bus, laid out as Bitcraze's deck info format (2026.08's
 * deck_backend_onewire.c infoDecode; the nRF51's memory.c reads them), and a third on the launcher deck when the
 * exchange header's decks has RTB_DECK_LAUNCHER.
 *
 * - ROM ID: family 0x0D (unconfirmed: the DS28E05's family code), a fixed 6-byte serial, then the Dallas CRC8 of the
 *   7 bytes before it. The 1-wire search takes the 0 branch first at each bit where devices differ (LSB of the family
 *   byte first), so the serials set the order the nRF51 finds the decks, and so the order they initialise. Flow v2 is
 *   first: its serial has the 0 at the first bit where the two differ. That order exercises the VL53L1x multi-drop.
 *   The launcher's serial is 0x13: at bit 0 it goes with the Multi-ranger's, at bit 1 after it, so it is found last.
 * - Memory, 112 bytes: header 0xEB; usedPins (uint32 LE; unconfirmed: the deck drivers' own usedGpio | usedPeriph,
 *   which 2026.08 only prints); VID 0xBC; PID 0x0F (bcFlow2) or 0x0C (bcMultiranger); the low byte of the CRC-32 of
 *   the 7 bytes before it. The launcher deck is its owner's, not Bitcraze's: VID 0 and PID 0, so the firmware finds
 *   its driver by the name alone (deck_info.c's findDriver), as Bitcraze's deck guide has an owner's deck do. At 8 the TLV area: version 0, its length, the name (type 1) and the revision (type 2, "A",
 *   unconfirmed), then the low byte of the CRC-32 of version, length and data. The rest reads 0xFF, as erased
 *   (assumed).
 * - Reads past the 112 bytes return 0xFF (assumed; the STM32 reads none it uses).
 * - The memories are write-protected (declared): every write fails (chips/nrf51.c). */
#include <string.h>

#include "exchange.h"
#include "models.h"
#include "rtb.h"

#define FAMILY 0x0D /* (unconfirmed) */
#define HEADER_ID 0xEB
#define VID_BITCRAZE 0xBC
#define TLV_VERSION_POS 8
#define TLV_DATA_POS 10
enum { TLV_NAME = 1, TLV_REVISION = 2 };

static const struct deck {
    const char *name;
    uint8_t pid;
    uint32_t used_pins;     /* (unconfirmed) */
    uint8_t serial[6];
    uint8_t vid;
} decks[RTB_DS28E05_MAX] = {
    /* Flow v2 first: serial bit 0 is 0 where the Multi-ranger's is 1 */
    {"bcFlow2", 0x0F, 0x1C4C /* IO3 | I2C | SPI */, {0x10, 0x00, 0x00, 0x00, 0x00, 0x00}, VID_BITCRAZE},
    {"bcMultiranger", 0x0C, 0x000C /* I2C */, {0x11, 0x00, 0x00, 0x00, 0x00, 0x00}, VID_BITCRAZE},
    {"rtbLauncher", 0x00, 0x00B0 /* IO1 | IO2 | IO4 */, {0x13, 0x00, 0x00, 0x00, 0x00, 0x00}, 0x00},
};
static int count; /* the memories on the bus at this power-on */

static struct {
    uint8_t rom[RTB_DS28E05_MAX][8];
    uint8_t memory[RTB_DS28E05_MAX][RTB_DS28E05_SIZE];
} ow;

/* Dallas/Maxim CRC8 (x^8 + x^5 + x^4 + 1, LSB first), as on the ROM ID */
static uint8_t crc8(const uint8_t *p, size_t len)
{
    uint8_t crc = 0;
    for (size_t i = 0; i < len; i++) {
        crc ^= p[i];
        for (int b = 0; b < 8; b++)
            crc = (uint8_t)((crc & 1) ? (crc >> 1) ^ 0x8C : crc >> 1);
    }
    return crc;
}

/* CRC-32 (0xEDB88320, initial and final 0xFFFFFFFF), as 2026.08's crc32CalculateBuffer */
static uint32_t crc32(const uint8_t *p, size_t len)
{
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= p[i];
        for (int b = 0; b < 8; b++)
            crc = (crc & 1) ? (crc >> 1) ^ 0xEDB88320u : crc >> 1;
    }
    return crc ^ 0xFFFFFFFFu;
}

static size_t put_tlv(uint8_t *p, uint8_t type, const char *value)
{
    size_t len = strlen(value);
    p[0] = type;
    p[1] = (uint8_t)len;
    memcpy(&p[2], value, len);
    return len + 2;
}

static void build(int i)
{
    const struct deck *d = &decks[i];
    uint8_t *rom = ow.rom[i];
    rom[0] = FAMILY;
    memcpy(&rom[1], d->serial, 6);
    rom[7] = crc8(rom, 7);

    uint8_t *m = ow.memory[i];
    memset(m, 0xFF, RTB_DS28E05_SIZE);
    m[0] = HEADER_ID;
    m[1] = (uint8_t)d->used_pins;
    m[2] = (uint8_t)(d->used_pins >> 8);
    m[3] = (uint8_t)(d->used_pins >> 16);
    m[4] = (uint8_t)(d->used_pins >> 24);
    m[5] = d->vid;
    m[6] = d->pid;
    m[7] = (uint8_t)crc32(m, 7);
    size_t len = 0;
    len += put_tlv(&m[TLV_DATA_POS + len], TLV_NAME, d->name);
    len += put_tlv(&m[TLV_DATA_POS + len], TLV_REVISION, "A");
    m[TLV_VERSION_POS] = 0;
    m[TLV_VERSION_POS + 1] = (uint8_t)len;
    m[TLV_DATA_POS + len] = (uint8_t)crc32(&m[TLV_VERSION_POS], len + 2);
}

void rtb_ds28e05_power_on(void)
{
    count = (rtb_exchange_region()->decks & RTB_DECK_LAUNCHER) ? 3 : 2;
    for (int i = 0; i < count; i++)
        build(i);
}

int rtb_ds28e05_count(void) { return count; }

void rtb_ds28e05_rom(int which, uint8_t rom[8]) { memcpy(rom, ow.rom[which], 8); }

void rtb_ds28e05_read(int which, uint32_t address, uint8_t *out, uint32_t len)
{
    for (uint32_t i = 0; i < len; i++)
        out[i] = address + i < RTB_DS28E05_SIZE ? ow.memory[which][address + i] : 0xFF;
}
