/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The buses between RTB's replaced drivers and the chip models. The drivers own timing and the FreeRTOS side (a caller blocks on a semaphore until its
 * transfer's simulated end, as on DMA); the chips own register behaviour and answer bytes at once, when the driver
 * moves them. A chip that needs time (an EEPROM write cycle, a VL53L1x measurement, the gyro's next sample) schedules
 * its own events on the clock (firmware/common/rtb_clock.h) and reads rtb_now(). Each bus's transfer time is one
 * formula (below, bsp/bus.c), which its driver schedules the transfer's end with.
 *
 * I2C (bsp/i2c_drv.c): I2C1 is the deck bus, I2C3 the sensor bus, 400 kHz. A transfer is a START, the address byte,
 * the bytes, optionally a repeated START and more, then a STOP, all at once at the transfer's start (the caller then
 * waits out rtb_i2c_transfer_ns). Multi-drop: every chip at the addressed 7-bit address takes part. The address byte
 * and each written byte are ACKed if any of them ACKs; a read byte is the wired-AND of all of them. A chip's address
 * is read at each START, so a chip can move (a VL53L1x writing 0x0001). The driver's 16-bit register index goes MSB
 * first, as two written bytes; reads use a repeated START; 2 retries; a NACK fails the message.
 *
 * SPI (bsp/deck_spi.c): the deck's SPI1, mode 0. Bytes go to the chip whose CS pin the firmware drives low
 * (rtb_gpio.h's level, read at each byte). A chip that needs the CS edges (where a transaction starts and ends)
 * watches its pin itself (rtb_gpio_watch); the bus does not report them.
 *
 * Syslink UART (bsp/uart_syslink.c <-> chips/nrf51.c): USART6 at 1 Mbaud to the nRF51. */
#ifndef RTB_BUS_H
#define RTB_BUS_H

#include <stddef.h>
#include <stdint.h>

#include "rtb_clock.h"

enum rtb_i2c_bus { RTB_I2C1 = 0 /* deckBus */, RTB_I2C3 = 1 /* sensorsBus */, RTB_I2C_BUSES };

typedef struct rtb_i2c_chip rtb_i2c_chip;
struct rtb_i2c_chip {
    const char *name;
    int bus;          /* enum rtb_i2c_bus */
    uint8_t address;  /* 7-bit; the chip may change it */
    /* A START (or repeated START) addressed to the chip: read = 1 for a read. Return 1 to ACK. */
    int (*start)(rtb_i2c_chip *chip, int read);
    /* A byte the master writes. Return 1 to ACK. */
    int (*write)(rtb_i2c_chip *chip, uint8_t byte);
    /* A byte the master reads; `last` is 1 for the byte the master NACKs. */
    uint8_t (*read)(rtb_i2c_chip *chip, int last);
    /* The STOP that ends the transfer (or the abandoned transfer after a NACK). May be NULL. */
    void (*stop)(rtb_i2c_chip *chip);
    void *state;
    rtb_i2c_chip *next; /* the bus's list; the bus's */
};

/* Transfer times, the one formula each bus uses (bsp/bus.c) */
rtb_ns rtb_i2c_transfer_ns(uint32_t bytes_on_wire, uint32_t starts); /* 400 kHz: 9 bits a byte, + start/stop */
rtb_ns rtb_spi_transfer_ns(uint32_t bytes, uint16_t prescaler);       /* 8 bits a byte at 84 MHz / prescaler */
rtb_ns rtb_uart_transfer_ns(uint32_t bytes);                           /* 1 Mbaud, 10 bits a byte */

/* The chips register at power-on (chips/chips.c), in a fixed order. */
void rtb_i2c_attach(rtb_i2c_chip *chip);

/* One I2C transfer as the driver performs it: the segments of one START...STOP sequence. Returns 1 if every address
 * and written byte was ACKed by at least one chip; on a NACK the rest is abandoned and STOP sent. Driver-side. */
typedef struct {
    uint8_t address;
    int read;
    uint8_t *data;
    uint32_t len;
} rtb_i2c_segment;
int rtb_i2c_transfer(int bus, const rtb_i2c_segment *segments, int count);
/* The same, also counting what went on the wire before the transfer ended: the bytes (each address byte included, a
 * NACKed byte included, nothing after it) and the STARTs, for its time (rtb_i2c_transfer_ns). Driver-side. */
int rtb_i2c_transfer_counted(int bus, const rtb_i2c_segment *segments, int count, uint32_t *bytes, uint32_t *starts);

typedef struct rtb_spi_chip rtb_spi_chip;
struct rtb_spi_chip {
    const char *name;
    int cs_port, cs_pin;  /* rtb_gpio.h: the chip is selected while the firmware drives this pin low */
    uint8_t (*exchange)(rtb_spi_chip *chip, uint8_t mosi); /* one byte, full duplex: returns MISO */
    void *state;
    rtb_spi_chip *next;
};
void rtb_spi_attach(rtb_spi_chip *chip);
/* Driver-side: exchanges len bytes with the selected chip (MISO 0xFF if none is selected). */
void rtb_spi_exchange(const uint8_t *tx, uint8_t *rx, uint32_t len);

/* Syslink UART. Each side hands over whole frames as they are on the wire (BC CF type len data ckA ckB); the
 * receiving side's arrival time is the sender's business:
 * - STM32 -> nRF51: uart_syslink.c calls rtb_nrf51_receive when the frame's last byte has gone out (after
 *   uartslkSendDataDmaBlocking's transfer time).
 * - nRF51 -> STM32: the nRF51 calls rtb_syslink_send when it starts sending; uart_syslink.c delivers the bytes into
 *   its queue at their arrival times (rtb_uart_transfer_ns), in USART6's interrupt context. TXEN (the nRF's
 *   hardware RTS) is never asserted. */
void rtb_nrf51_receive(const uint8_t *frame, size_t len); /* chips/nrf51.c */
void rtb_syslink_send(const uint8_t *frame, size_t len);  /* bsp/uart_syslink.c */

#endif
