/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The OpenCR's USB CDC device on turtlebot3_node's link: what bsp.c, vcp.c
 * and USBSerial.cpp call of ST's USB device library and ROBOTIS's CDC interface (§3.2's 13 symbols), written from
 * reading ROBOTIS's usbd_cdc_interface.c at OpenCR 1.5.2 (MCD-ST Liberty V2: read, not compiled). The world's side is
 * rtb/hosts/links.py's UsbCdcLink (the bytes' times) and rtb/kits/turtlebot3_firmware.py (the exchange).
 *
 * The host. With the world attached, the robot computer's USB host configures the device ENUMERATION_NS after
 * USBD_Start (assumed), which runs CDC_Itf_Init's reset (nothing has moved before it). Standalone no host is there and
 * the device is never configured, as PR T4a's detached run was: every write is refused. The device's state, `device`:
 * NONE until USBD_Init; STOPPED until USBD_Start; DEFAULT (ST's USBD_STATE_DEFAULT, the host's enumeration, its
 * ADDRESSED state within it) until ENUMERATION_NS have passed with the world attached; then CONFIGURED
 * (USBD_STATE_CONFIGURED), for good. `device_to` makes every move, each from the state before it only: USBD_Init's,
 * USBD_Start's (so a USBD_Start without USBD_Init, or twice, ends the program), and CONFIGURED's, which `configured`
 * asks for when it is first asked after its time rather than at an event of its own, so that the move adds nothing to
 * the program's clock. `device` is the one state: the handle's dev_state is left as USBD_Init leaves it, as ROBOTIS's
 * code reads it only in usbd_cdc_interface.c, which is not here.
 *
 * What arrives, in a TICK GO's rx, each segment an event at its stamp (its last byte; RTB_EVENT_NO_IRQ, as every model
 * event of this port, for ROBOTIS's USB interrupt's work):
 * - RTB_LINK_USB: an OUT transfer's bytes, in 64-byte packets, each one CDC_Itf_Receive: into the 16,384-byte ring,
 *   the reset checks, and the endpoint re-armed only while more than a packet of APP_RX_DATA_SIZE (2,048) stays free.
 *   While it is not armed the host holds the packets (it retries a NAKed OUT), and the next SOF that re-arms takes them.
 * - RTB_LINK_USB_CONTROL: a class request on endpoint 0, its setup packet then its data stage, as cdc-acm sends them:
 *   SET_CONTROL_LINE_STATE (DTR is is_opened; RTS arms the JUMP_BOOT_STR check of the next OUT packet; any one sets
 *   is_reopen, which nothing clears) and SET_LINE_CODING (1,200 baud resets the board at the next receive).
 * The two resets end the program through rtb_fatal (the board would restart into its bootloader, which RTB does not
 * model); only turtlebot3_node opens the port, at 1 Mbaud, so no solver reaches them.
 *
 * What leaves: at each SOF, the 1 ms frame's start, which is the tick boundary, CDC_Itf_SofISR's work: the endpoint
 * re-armed if the ring has room again, then CDC_Itf_TxISR's: unless an IN transfer is in flight, the TX ring's
 * contiguous run (a multiple of 64 bytes cut by one, so that no zero-length packet is needed) becomes one IN transfer,
 * the DONE(TICK)'s tx segment stamped at the SOF, in flight for usb_ns of its size (the world's link stamps its arrival
 * the same way). The SOF's work runs at the boundary whatever PRIMASK holds: it is RTB's model of ROBOTIS's interrupt
 * code, which is not compiled, and the firmware masks interrupts only in sections that move no clock.
 *
 * The poll collapse (rtb_port.h): a byte moved either way, a control request and an IN transfer are I/O; reading an
 * empty ring is not. CDC_Itf_Getch on an empty ring spins until a byte comes, as ROBOTIS's does, and
 * CDC_Itf_IsTxTransmitted's FALSE is read in USBSerial::flush's spin: each such read is charged as a clock read, so
 * that the spin reaches the event that ends it as the board's interrupt would. */
#include <string.h>

#include "usbd_cdc.h"
#include "usbd_cdc_interface.h"
#include "usbd_core.h"
#include "usbd_desc.h"

#include "exchange.h"
#include "rtb_fatal.h"
#include "rtb_models.h"
#include "rtb_port.h"

#define APP_RX_BUF_SIZE (1024 * 16) /* ROBOTIS's sizes (read) */
#define APP_RX_DATA_SIZE (1024 * 2)
#define APP_TX_DATA_SIZE (1024 * 2)
#define PACKET CDC_DATA_FS_MAX_PACKET_SIZE /* 64 */
#define ENUMERATION_NS (150ull * RTB_NS_PER_MS) /* USBD_Start to configured (assumed) */
/* usb_ns's figures are rtb/hosts/links.py's, which owns them; tests/test_turtlebot3_firmware.py holds these equal */
#define USB_BITS_PER_S 12000000ull /* links.py's USB_BITS_PER_S */
#define USB_PACKET_NS 10000ull     /* links.py's USB_PACKET_NS */
#define HOST_HOLDS 16384u          /* OUT bytes the host may hold while the endpoint NAKs (engineering bound) */
#define ARRIVALS 32                /* segments on their way: two ticks' worth and more */

USBD_DescriptorsTypeDef VCP_Desc;
USBD_ClassTypeDef USBD_CDC;
USBD_CDC_ItfTypeDef USBD_CDC_fops;
uint32_t usb_cdc_debug_cnt[16];

static const char JUMP_BOOT_STR[] = "OpenCR 5555AAAA";

enum usb_device { USB_DEVICE_NONE, USB_DEVICE_STOPPED, USB_DEVICE_DEFAULT, USB_DEVICE_CONFIGURED };
static enum usb_device device;
static rtb_ns started_ns;          /* DEFAULT: USBD_Start's time */
static int is_opened, is_reopen, reset_status, reset_status_baud;
static uint32_t bitrate;

static uint8_t tx_ring[APP_TX_DATA_SIZE];
static uint32_t tx_in, tx_out;
static rtb_event tx_done; /* pending while an IN transfer is in flight (usbd_cdc.c's TxState) */

static uint8_t rxd[APP_RX_BUF_SIZE];
static uint32_t rxd_in, rxd_out;
static int rx_full; /* the endpoint not re-armed (usb_rx_full) */

static uint8_t held[HOST_HOLDS];       /* OUT bytes the host holds, in order */
static uint8_t held_sizes[HOST_HOLDS]; /* their packets' sizes */
static uint32_t held_bytes, held_packets;

struct arrival {
    rtb_event ev;
    uint32_t link, length;
    uint8_t bytes[RTB_SEGMENT_BYTES];
};
static struct arrival arrivals[ARRIVALS];

static rtb_ns usb_ns(uint32_t n)
{
    uint64_t packets = n ? (n + PACKET - 1) / PACKET : 1;
    return (n * 8ull * 1000000000ull + USB_BITS_PER_S - 1) / USB_BITS_PER_S + packets * USB_PACKET_NS;
}

static const char *const DEVICE_NAMES[] = {"NONE", "STOPPED", "DEFAULT", "CONFIGURED"}; /* for the refusals */

/* The one mover (the file's text): each state is entered from the one before it, any other move ends the program */
static void device_to(enum usb_device next)
{
    if ((unsigned)next >= USB_DEVICE_STOPPED && (unsigned)next <= USB_DEVICE_CONFIGURED && device == next - 1) {
        device = next;
        return;
    }
    rtb_no_move("USB device", RTB_NAMES(DEVICE_NAMES), (int)device, (int)next);
}

static int configured(void)
{
    if (device == USB_DEVICE_DEFAULT && rtb_exchange_attached() && rtb_now() >= started_ns + ENUMERATION_NS)
        device_to(USB_DEVICE_CONFIGURED);
    return device == USB_DEVICE_CONFIGURED;
}

static uint32_t rx_available(void) { return (APP_RX_BUF_SIZE + rxd_in - rxd_out) % APP_RX_BUF_SIZE; }

static uint32_t tx_room(void) { return APP_TX_DATA_SIZE - (APP_TX_DATA_SIZE + tx_in - tx_out) % APP_TX_DATA_SIZE; }

/* CDC_Itf_Receive: one OUT packet */
static void receive(const uint8_t *buf, uint32_t len)
{
    for (uint32_t i = 0; i < len; i++) {
        rxd[rxd_in] = buf[i];
        rxd_in = (rxd_in + 1) % APP_RX_BUF_SIZE;
    }
    if (reset_status) {
        reset_status = 0;
        if (len >= 15 && memcmp(buf, JUMP_BOOT_STR, 15) == 0)
            rtb_fatal("USB: \"%s\" after RTS: the board would reset to its bootloader", JUMP_BOOT_STR);
    }
    if (reset_status_baud)
        rtb_fatal("USB: a receive after SET_LINE_CODING at 1200 baud: the board would reset to its bootloader");
    if (APP_RX_DATA_SIZE - rx_available() - 1 <= PACKET)
        rx_full = 1;
}

/* The held packets, while the endpoint is armed */
static void pump(void)
{
    uint32_t bytes = 0, packets = 0;
    while (!rx_full && packets < held_packets) {
        receive(held + bytes, held_sizes[packets]);
        bytes += held_sizes[packets++];
    }
    if (packets == 0)
        return;
    memmove(held, held + bytes, held_bytes - bytes);
    memmove(held_sizes, held_sizes + packets, held_packets - packets);
    held_bytes -= bytes;
    held_packets -= packets;
    rtb_port_io();
}

static void out_transfer(const uint8_t *data, uint32_t length)
{
    if (!configured())
        rtb_refused("USB device", "out", RTB_NAMES(DEVICE_NAMES), (int)device);
    if (held_bytes + length > HOST_HOLDS)
        rtb_fatal("USB: the host holds more than %u bytes the board has not taken", HOST_HOLDS);
    for (uint32_t off = 0; off < length; off += PACKET) {
        uint32_t n = length - off < PACKET ? length - off : PACKET;
        memcpy(held + held_bytes, data + off, n);
        held_bytes += n;
        held_sizes[held_packets++] = (uint8_t)n;
    }
    pump();
}

/* CDC_Itf_Control, for the two requests cdc-acm sends: the setup packet, then the data stage */
static void control(const uint8_t *setup, uint32_t length)
{
    if (!configured())
        rtb_refused("USB device", "control", RTB_NAMES(DEVICE_NAMES), (int)device);
    if (length < 8 || length != 8u + (uint32_t)(setup[6] | setup[7] << 8))
        rtb_fatal("USB: a control request of %u bytes, its setup packet saying %u more", (unsigned)length,
                  (unsigned)(length < 8 ? 0 : setup[6] | setup[7] << 8));
    uint32_t value = (uint32_t)(setup[2] | setup[3] << 8);
    switch (setup[1]) {
    case CDC_SET_LINE_CODING:
        if (length != 15)
            rtb_fatal("USB: SET_LINE_CODING with %u bytes of data, not 7", (unsigned)(length - 8));
        bitrate = (uint32_t)setup[8] | (uint32_t)setup[9] << 8 | (uint32_t)setup[10] << 16 | (uint32_t)setup[11] << 24;
        if (bitrate == 1200)
            reset_status_baud = 1;
        break;
    case CDC_SET_CONTROL_LINE_STATE:
        if (value & 0x02)
            reset_status = 1;
        is_opened = (int)(value & 0x01);
        is_reopen = 1;
        break;
    default:
        rtb_fatal("USB: control request 0x%02X, which cdc-acm does not send this device", (unsigned)setup[1]);
    }
    rtb_port_io();
}

static void arrives(void *arg)
{
    struct arrival *a = arg;
    if (a->link == RTB_LINK_USB_CONTROL)
        control(a->bytes, a->length);
    else
        out_transfer(a->bytes, a->length);
}

static void tx_complete(void *arg) { (void)arg; } /* the transfer's end: the event no longer pending */

void rtb_usb_tick(const rtb_go *go)
{
    rtb_ns now = rtb_now();
    const uint8_t *bytes = go->bytes;
    for (uint32_t i = 0; i < go->rx_count; bytes += go->rx[i].length, i++) {
        const rtb_segment *seg = &go->rx[i];
        if ((seg->link != RTB_LINK_USB && seg->link != RTB_LINK_USB_CONTROL) || seg->at_ns <= now ||
            seg->at_ns > now + RTB_TICK_NS)
            rtb_fatal("USB: a TICK segment on link %u at %llu ns, outside the tick from %llu ns", (unsigned)seg->link,
                      (unsigned long long)seg->at_ns, (unsigned long long)now);
        struct arrival *a = NULL;
        for (unsigned k = 0; k < ARRIVALS && a == NULL; k++)
            if (!rtb_event_pending(&arrivals[k].ev))
                a = &arrivals[k];
        if (a == NULL)
            rtb_fatal("USB: more than %u segments on their way", ARRIVALS);
        a->link = seg->link;
        a->length = seg->length;
        memcpy(a->bytes, bytes, seg->length);
        rtb_event_at(&a->ev, seg->at_ns, RTB_EVENT_NO_IRQ, arrives, a);
    }
}

void rtb_usb_sof(rtb_done *done)
{
    if (!configured())
        return;
    if (rx_full && APP_RX_DATA_SIZE - rx_available() - 1 > PACKET) {
        rx_full = 0;
        pump();
    }
    if (rtb_event_pending(&tx_done) || tx_out == tx_in)
        return;
    uint32_t size = tx_out > tx_in ? APP_TX_DATA_SIZE - tx_out : tx_in - tx_out;
    if (size % PACKET == 0)
        size -= 1;
    if (done->tx_count >= RTB_SEGMENTS_MAX || done->tx_bytes + size > RTB_SEGMENT_BYTES)
        rtb_fatal("USB: an IN transfer of %u bytes does not fit the DONE", (unsigned)size);
    done->tx[done->tx_count++] = (rtb_segment){.link = RTB_LINK_USB, .length = size, .at_ns = rtb_now()};
    memcpy(done->bytes + done->tx_bytes, tx_ring + tx_out, size);
    done->tx_bytes += size;
    tx_out = (tx_out + size) % APP_TX_DATA_SIZE;
    rtb_event_at(&tx_done, rtb_now() + usb_ns(size), RTB_EVENT_NO_IRQ, tx_complete, NULL);
    rtb_port_io();
}

USBD_StatusTypeDef USBD_Init(USBD_HandleTypeDef *pdev, USBD_DescriptorsTypeDef *pdesc, uint8_t id)
{
    rtb_port_io();
    device_to(USB_DEVICE_STOPPED);
    pdev->pDesc = pdesc;
    pdev->id = id;
    pdev->dev_state = USBD_STATE_DEFAULT;
    return USBD_OK;
}

USBD_StatusTypeDef USBD_RegisterClass(USBD_HandleTypeDef *pdev, USBD_ClassTypeDef *pclass)
{
    rtb_port_io();
    pdev->pClass = pclass;
    return USBD_OK;
}

uint8_t USBD_CDC_RegisterInterface(USBD_HandleTypeDef *pdev, USBD_CDC_ItfTypeDef *fops)
{
    rtb_port_io();
    pdev->pUserData = fops;
    return USBD_OK;
}

USBD_StatusTypeDef USBD_Start(USBD_HandleTypeDef *pdev)
{
    (void)pdev;
    rtb_port_io();
    device_to(USB_DEVICE_DEFAULT);
    started_ns = rtb_now();
    return USBD_OK;
}

int32_t CDC_Itf_Write(uint8_t *p_buf, uint32_t length)
{
    if (!configured() || (!is_opened && !is_reopen))
        return -1; /* nothing moves: not I/O */
    if (length >= tx_room())
        return 0;
    for (uint32_t i = 0; i < length; i++) {
        tx_ring[tx_in] = p_buf[i];
        tx_in = (tx_in + 1) % APP_TX_DATA_SIZE;
    }
    rtb_port_io();
    return (int32_t)length;
}

uint32_t CDC_Itf_Available(void) { return rx_available(); }

int32_t CDC_Itf_Peek(void) { return rxd_in == rxd_out ? -1 : rxd[rxd_out]; }

uint8_t CDC_Itf_Getch(void)
{
    while (rxd_in == rxd_out)
        rtb_port_read_clock();
    uint8_t ch = rxd[rxd_out];
    rxd_out = (rxd_out + 1) % APP_RX_BUF_SIZE;
    rtb_port_io();
    return ch;
}

BOOL CDC_Itf_IsTxTransmitted(void)
{
    if (tx_in == tx_out)
        return TRUE;
    rtb_port_read_clock();
    return FALSE;
}
