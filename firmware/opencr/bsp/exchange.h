/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The world <-> OpenCR exchange (research/2026-11-02/turtlebot3.md §1.4, T8): the contract between the firmware
 * process (bsp/exchange.c, the port and models that read GO and fill DONE) and the world (rtb/robots/
 * turtlebot3/firmware.py, which mirrors every record with `Record`s). The magic identifies the board.
 * Every field is little-endian with no implicit padding: the _Static_asserts at the bottom pin
 * each offset. Change a layout and its Python mirror together.
 *
 * Transport: firmware/common/rtb_transport.h (`opencr-rtb --exchange-fd M --go-fd G --done-fd D`
 * on Linux). Standalone, with no transport named: `opencr-rtb [--ticks N]`, GO all zero but its seq, kind and tick,
 * every WAIT answered with a RESUME carrying nothing (no servo answers), and the run stopped cleanly at tick boundary
 * N. Either way the run's end prints one line on stdout: the tick, the exchanges, the WAITs, the ITCM accesses and
 * what the firmware read of the IMU, and standalone a hash of every DONE.
 *
 * Turns. A turn is one GO and the DONE that answers it; `seq` counts them since power-on (GO's seq is the turns so far
 * plus 1, and its DONE carries the same). The world starts tick n with GO(kind TICK, tick n), its readings sampled at
 * n. The firmware runs; when it has written the Dynamixel bus and must wait for the answer it ends the turn with
 * DONE(kind WAIT) at the write's last byte (its `now_ns`): the bytes it began sending at `wait_ns` (τ) on
 * `wait_link`, which can be in the tick before (a write that crosses a tick boundary). The world feeds them to its bus
 * and answers with GO(kind RESUME, the same tick), its rx segments the statuses stamped at their last bytes' arrival
 * (none for a SYNC WRITE, a dead servo or an unpowered bus). At tick boundary n + 1 the firmware ends the tick with
 * DONE(kind TICK, tick n): the outputs, and USB IN in its tx segments, the IN transfer the SOF at that boundary
 * started, stamped there. So a tick is one TICK turn and any number of WAIT turns. `status` and `kind` are separate
 * words, so a WAIT is never read as an end.
 *
 * USB (port/usb_cdc.c). A TICK GO's rx holds what reached the board's USB device in the tick,
 * (n, n + 1] ms, each segment stamped at its last byte: OUT transfers on RTB_LINK_USB, and on RTB_LINK_USB_CONTROL the
 * class requests the host's cdc-acm sends on endpoint 0, each its 8-byte setup packet and then its data stage
 * (SET_CONTROL_LINE_STATE from the program's DTR and RTS, SET_LINE_CODING from its baud).
 *
 * The world ends a run cleanly by writing seq = RTB_GO_STOP in place of the next GO: the firmware exits at once with
 * RTB_EXIT_STOPPED. A firmware that ends itself writes its last DONE with that status and exits RTB_EXIT_CODE(status).
 *
 * Python mirror (struct, little-endian, "<" formats):
 *   header   "<8I"                     magic size_region size_go size_done boots reserved[3]
 *   segment  "<2I Q"                   link length at_ns
 *   go       "<4I 3f 3f f I 2I" + 8 * segment + "2048s"
 *   done     "<4I Q 120s 2I Q 4I 2I" + 8 * segment + "2048s"
 */
#ifndef RTB_EXCHANGE_H
#define RTB_EXCHANGE_H

#include <stddef.h>
#include <stdint.h>

#include "rtb_clock.h"

#define RTB_EXCHANGE_MAGIC 0x434F4252u /* "RBOC" */

#define RTB_SEGMENTS_MAX 8
#define RTB_SEGMENT_BYTES 2048 /* every segment's bytes together, packed in segment order */
#define RTB_MESSAGE_MAX 120

/* The links a segment travels on */
enum rtb_link {
    RTB_LINK_DXL = 1, /* the TTL bus to the XL430s: USART3 at 1 Mbaud */
    RTB_LINK_USB = 2, /* USB CDC to turtlebot3_node: its bulk data, OUT in a TICK GO, IN in a DONE(TICK) */
    RTB_LINK_USB_CONTROL = 3, /* the same port's class requests on endpoint 0, in a TICK GO */
};

enum rtb_go_kind { RTB_GO_TICK = 0, RTB_GO_RESUME = 1 };
enum rtb_done_kind { RTB_DONE_TICK = 0, RTB_DONE_WAIT = 1 };

/* The firmware's status. Anything but RUNNING ends the process with RTB_EXIT_CODE(status). No end of the OpenCR's
 * is modelled: what would end it (the CDC reset paths, port/usb_cdc.c) ends the program through rtb_fatal instead. */
enum rtb_status { RTB_STATUS_RUNNING = 0 };
#define RTB_EXIT_CODE(status) (40 + (status))
#define RTB_EXIT_STOPPED 0
#define RTB_GO_STOP 0xFFFFFFFFu /* rtb_transport.h's RTB_TRANSPORT_STOP */

/* One run of bytes on a link: rx, when its last byte arrives; tx, when its first byte leaves */
typedef struct {
    uint32_t link;   /* enum rtb_link */
    uint32_t length; /* its bytes, the next `length` of the record's `bytes` */
    uint64_t at_ns;
} rtb_segment;

typedef struct {
    uint32_t magic;
    uint32_t size_region;    /* sizeof(rtb_exchange) */
    uint32_t size_go;
    uint32_t size_done;
    uint32_t boots; /* power-ons since the episode began, from 1 */
    uint32_t reserved[3];
} rtb_header;

/* The buttons, bit per push switch (pressed: the switch to 3.3 V, so its pin reads high; port/hal_gpio.c) */
#define RTB_BUTTON_1 1u /* BDPIN_PUSH_SW_1, pin 34 */
#define RTB_BUTTON_2 2u /* BDPIN_PUSH_SW_2, pin 35 */

/* GO: world to firmware */
typedef struct {
    uint32_t seq;            /* turns since power-on, plus 1; written last */
    uint32_t kind;           /* enum rtb_go_kind */
    uint32_t tick;           /* n: the tick this turn is in */
    uint32_t buttons;        /* RTB_BUTTON_* held down */
    float specific_force[3]; /* m/s^2 at the IMU site, in the board's frame (x forward, y left, z up), 1 g up at rest */
    float angular_rate[3];   /* rad/s, the same frame */
    float pack_v;            /* the battery pack's terminal voltage */
    uint32_t reserved;
    uint32_t rx_count;       /* segments in rx */
    uint32_t rx_bytes;       /* their bytes in all */
    rtb_segment rx[RTB_SEGMENTS_MAX];
    uint8_t bytes[RTB_SEGMENT_BYTES];
} rtb_go;

/* The board's lights, bit per LED lit */
#define RTB_LED_USER_1 (1u << 0) /* BDPIN_LED_USER_1..4, pins 22-25, lit when low */
#define RTB_LED_USER_2 (1u << 1)
#define RTB_LED_USER_3 (1u << 2)
#define RTB_LED_USER_4 (1u << 3)
#define RTB_LED_STATUS (1u << 4) /* BDPIN_LED_STATUS, pin 36, lit when low */

/* DONE: firmware to world */
typedef struct {
    uint32_t seq;      /* the GO's it answers; written last */
    uint32_t kind;     /* enum rtb_done_kind */
    uint32_t tick;     /* n */
    uint32_t status;   /* enum rtb_status */
    uint64_t now_ns;   /* the firmware's clock as it wrote this */
    char message[RTB_MESSAGE_MAX];
    uint32_t wait_link; /* a WAIT: the link it waits on, enum rtb_link; else 0 */
    uint32_t reserved0;
    uint64_t wait_ns;  /* a WAIT: τ, when its tx began */
    uint32_t leds;     /* RTB_LED_* as the pins stand */
    uint32_t buzzer_edges; /* the buzzer pin's (31) level changes since the last DONE */
    uint32_t buzzer_level;
    uint32_t dxl_power; /* BDPIN_DXL_PWR_EN (32): the bus's supply, 1 on */
    uint32_t tx_count;
    uint32_t tx_bytes;
    rtb_segment tx[RTB_SEGMENTS_MAX];
    uint8_t bytes[RTB_SEGMENT_BYTES];
} rtb_done;

/* The region the world maps */
typedef struct {
    rtb_header header;
    rtb_go go;
    rtb_done done;
} rtb_exchange;

_Static_assert(sizeof(rtb_header) == 32, "sizeof(rtb_header)");
_Static_assert(sizeof(rtb_segment) == 16, "sizeof(rtb_segment)");
_Static_assert(offsetof(rtb_go, specific_force) == 16, "offsetof(rtb_go, specific_force)");
_Static_assert(offsetof(rtb_go, pack_v) == 40, "offsetof(rtb_go, pack_v)");
_Static_assert(offsetof(rtb_go, rx_count) == 48, "offsetof(rtb_go, rx_count)");
_Static_assert(offsetof(rtb_go, rx) == 56, "offsetof(rtb_go, rx)");
_Static_assert(offsetof(rtb_go, bytes) == 184, "offsetof(rtb_go, bytes)");
_Static_assert(sizeof(rtb_go) == 2232, "sizeof(rtb_go)");
_Static_assert(offsetof(rtb_done, now_ns) == 16, "offsetof(rtb_done, now_ns)");
_Static_assert(offsetof(rtb_done, message) == 24, "offsetof(rtb_done, message)");
_Static_assert(offsetof(rtb_done, wait_link) == 144, "offsetof(rtb_done, wait_link)");
_Static_assert(offsetof(rtb_done, wait_ns) == 152, "offsetof(rtb_done, wait_ns)");
_Static_assert(offsetof(rtb_done, leds) == 160, "offsetof(rtb_done, leds)");
_Static_assert(offsetof(rtb_done, tx_count) == 176, "offsetof(rtb_done, tx_count)");
_Static_assert(offsetof(rtb_done, tx) == 184, "offsetof(rtb_done, tx)");
_Static_assert(offsetof(rtb_done, bytes) == 312, "offsetof(rtb_done, bytes)");
_Static_assert(sizeof(rtb_done) == 2360, "sizeof(rtb_done)");
_Static_assert(offsetof(rtb_exchange, go) == 32, "offsetof(rtb_exchange, go)");
_Static_assert(offsetof(rtb_exchange, done) == 2264, "offsetof(rtb_exchange, done)");
_Static_assert(sizeof(rtb_exchange) == 4624, "sizeof(rtb_exchange)");

/* bsp/exchange.c */
int rtb_exchange_open(int argc, char **argv);
/* Tick boundary n (the port's rtb_port_tick): DONE(TICK, n - 1) unless n is 0, then GO(TICK, n), whose readings the
 * models take (rtb_models_tick). */
void rtb_exchange_tick(uint32_t n);
/* A WAIT turn, at the write's last byte: `length` bytes the firmware began sending on `link` at `at_ns`. Returns
 * the RESUME GO, whose rx segments the caller delivers. */
const rtb_go *rtb_exchange_wait(uint32_t link, rtb_ns at_ns, const uint8_t *data, uint32_t length);
/* The GO this turn answers: its readings */
const rtb_go *rtb_exchange_go(void);
/* Whether a world is attached (a USB host is there), or the run is standalone */
int rtb_exchange_attached(void);

#endif
