/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The OpenCR's records on the per-tick transport (bsp/exchange.h on firmware/common/rtb_transport.h). The world's side is rtb/kits/turtlebot3_firmware.py. Without a transport the
 * firmware runs alone: GO stays zero, every WAIT gets an empty RESUME, DONE goes into a running hash, and --ticks N
 * stops the run at tick boundary N. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "exchange.h"
#include "rtb_fatal.h"
#include "rtb_models.h"
#include "rtb_port.h"
#include "rtb_transport.h"

_Static_assert(RTB_GO_STOP == RTB_TRANSPORT_STOP, "exchange.h's stop is the transport's");

static rtb_exchange *region;
static rtb_exchange alone; /* the region when no world is attached */
static int attached;
static rtb_go go_tick;   /* this tick's GO: its readings */
static rtb_go go_resume; /* the last RESUME */
static rtb_done building; /* DONE(TICK, n), filled during tick n */
static uint32_t turns, waits, tick_now;
static long stop_tick = -1;
static int trace; /* --trace: every WAIT to stderr */
static uint64_t done_hash = 0xcbf29ce484222325ull; /* standalone: FNV-1a over every DONE */

int rtb_exchange_open(int argc, char **argv)
{
    for (int i = 1; i < argc; i++)
        trace |= strcmp(argv[i], "--trace") == 0;
    region = (rtb_exchange *)rtb_transport_open(argc, argv, sizeof(rtb_exchange));
    if (region == NULL) {
        region = &alone;
        alone.header = (rtb_header){.magic = RTB_EXCHANGE_MAGIC, .size_region = sizeof(rtb_exchange),
                                    .size_go = sizeof(rtb_go), .size_done = sizeof(rtb_done), .boots = 1};
        stop_tick = rtb_arg_number(argc, argv, "--ticks", -1);
        return 0;
    }
    attached = 1;
    if (rtb_arg(argc, argv, "--ticks") != NULL)
        rtb_fatal("exchange: --ticks is for a standalone run; the world ends an attached run with a STOP");
    const rtb_header *h = &region->header;
    if (h->magic != RTB_EXCHANGE_MAGIC || h->size_region != sizeof(rtb_exchange) ||
        h->size_go != sizeof(rtb_go) || h->size_done != sizeof(rtb_done))
        rtb_fatal("exchange: the world's region is magic 0x%08X region %u sizes %u/%u; this firmware wants 0x%08X "
                  "region %u sizes %u/%u",
                  (unsigned)h->magic, (unsigned)h->size_region, (unsigned)h->size_go, (unsigned)h->size_done,
                  (unsigned)RTB_EXCHANGE_MAGIC, (unsigned)sizeof(rtb_exchange),
                  (unsigned)sizeof(rtb_go), (unsigned)sizeof(rtb_done));
    return 0;
}

const rtb_go *rtb_exchange_go(void) { return &go_tick; }

int rtb_exchange_attached(void) { return attached; }

static void hash_bytes(const void *data, size_t size)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < size; i++) {
        done_hash ^= p[i];
        done_hash *= 0x100000001b3ull;
    }
}

/* The run's end, on stdout, attached or not (the world reads it into its record): the tick, the turns, the WAITs, the
 * ITCM accesses, what the firmware read of the IMU, and standalone the hash of every DONE */
__attribute__((noreturn)) static void stop(void)
{
    rtb_icm20648_counts imu = rtb_icm20648_read_counts();
    printf("opencr-rtb stopped at tick %u: %u turns, %u waits, %u ITCM accesses, IMU %u WHO_AM_I reads, %u data reads "
           "(the last in tick %u)",
           (unsigned)tick_now, (unsigned)turns, (unsigned)waits, (unsigned)rtb_itcm_accesses(), (unsigned)imu.who_am_i,
           (unsigned)imu.data, (unsigned)imu.last_data_tick);
    if (!attached)
        printf(", done-hash %016llx", (unsigned long long)done_hash);
    printf("\n");
    fflush(NULL);
    _exit(RTB_EXIT_STOPPED); /* not exit: the board runs no static destructors (port/boot.c) */
}

/* A DONE into the region: every field, then seq last */
static void publish(rtb_done *d, uint32_t kind)
{
    d->seq = turns;
    d->kind = kind;
    d->tick = tick_now;
    d->status = RTB_STATUS_RUNNING;
    d->now_ns = rtb_now();
    rtb_models_done(d);
    if (!attached) {
        hash_bytes(d, sizeof(*d));
        return;
    }
    memcpy((uint8_t *)&region->done + sizeof(uint32_t), (const uint8_t *)d + sizeof(uint32_t),
           sizeof(*d) - sizeof(uint32_t));
    rtb_transport_publish(&region->done.seq, turns);
}

/* The next GO, of the kind the turn expects; its segments checked once, here */
static void receive(rtb_go *go, uint32_t kind)
{
    uint32_t seq = turns + 1u;
    if (attached) {
        if (!rtb_transport_wait(&region->go.seq, seq))
            stop();
        memcpy(go, &region->go, sizeof(*go));
        if (go->kind != kind || go->tick != tick_now)
            rtb_fatal("exchange: turn %u is GO kind %u for tick %u; the firmware is at tick %u waiting for kind %u",
                      (unsigned)seq, (unsigned)go->kind, (unsigned)go->tick, (unsigned)tick_now, (unsigned)kind);
        uint32_t bytes = 0;
        if (go->rx_count > RTB_SEGMENTS_MAX)
            rtb_fatal("exchange: GO %u has %u segments", (unsigned)seq, (unsigned)go->rx_count);
        for (uint32_t i = 0; i < go->rx_count; i++) {
            if (go->rx[i].length > RTB_SEGMENT_BYTES) /* each before the sum, which cannot then wrap */
                rtb_fatal("exchange: GO %u's segment %u is %u bytes", (unsigned)seq, (unsigned)i,
                          (unsigned)go->rx[i].length);
            bytes += go->rx[i].length;
        }
        if (bytes != go->rx_bytes || bytes > RTB_SEGMENT_BYTES)
            rtb_fatal("exchange: GO %u's segments hold %u bytes, it says %u", (unsigned)seq, (unsigned)bytes,
                      (unsigned)go->rx_bytes);
    } else {
        memset(go, 0, sizeof(*go));
        go->seq = seq;
        go->kind = kind;
        go->tick = tick_now;
    }
    turns = seq;
}

void rtb_exchange_tick(uint32_t n)
{
    if (n > 0) {
        rtb_usb_sof(&building); /* the frame's SOF at this boundary: USB IN (port/usb_cdc.c) */
        publish(&building, RTB_DONE_TICK);
        memset(&building, 0, sizeof(building));
    }
    tick_now = n;
    if (!attached && stop_tick >= 0 && (long)n >= stop_tick)
        stop();
    receive(&go_tick, RTB_GO_TICK);
    rtb_models_tick(&go_tick);
}

const rtb_go *rtb_exchange_wait(uint32_t link, rtb_ns at_ns, const uint8_t *data, uint32_t length)
{
    static rtb_done wait;
    if (length > RTB_SEGMENT_BYTES)
        rtb_fatal("exchange: a %u-byte write on link %u is more than a DONE holds", (unsigned)length, (unsigned)link);
    memset(&wait, 0, sizeof(wait));
    wait.wait_link = link;
    wait.wait_ns = at_ns;
    wait.tx_count = 1;
    wait.tx_bytes = length;
    wait.tx[0] = (rtb_segment){.link = link, .length = length, .at_ns = at_ns};
    memcpy(wait.bytes, data, length);
    if (trace) {
        char hex[3 * 64 + 1] = "";
        for (uint32_t i = 0; i < length && i < 64; i++)
            snprintf(hex + 3 * i, 4, " %02x", data[i]);
        rtb_log("WAIT %u at %llu ns on link %u:%s", (unsigned)(turns + 0), (unsigned long long)at_ns, (unsigned)link,
                hex);
    }
    publish(&wait, RTB_DONE_WAIT);
    waits++;
    receive(&go_resume, RTB_GO_RESUME);
    return &go_resume;
}
