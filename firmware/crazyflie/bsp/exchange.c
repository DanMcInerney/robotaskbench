/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The Crazyflie's records on the per-tick transport (bsp/exchange.h on common/rtb_transport.h).
 * The world uses rtb/robots/crazyflie/firmware.py.
 *
 * Without a transport the firmware runs alone (the bench and the firmware's e2e test): GO stays zero, DONE goes
 * nowhere but into a running hash, an end is logged, and --ticks N stops the run at tick boundary N. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "exchange.h"
#include "rtb.h"
#include "rtb_chips.h"
#include "rtb_clock.h"
#include "rtb_port.h"
#include "rtb_stdperiph.h"
#include "rtb_transport.h"

_Static_assert(RTB_GO_STOP == RTB_TRANSPORT_STOP, "exchange.h's stop is the transport's");

static rtb_exchange *region;
static rtb_exchange alone; /* the region when no world is attached */
static int attached;
static rtb_done building; /* DONE(n), filled during tick n */
static uint32_t ticks_started;
static long stop_tick = -1;              /* standalone: --ticks */
static uint64_t done_hash = 0xcbf29ce484222325ull; /* standalone: FNV-1a over every DONE record */

static void open_alone(int argc, char **argv)
{
    region = &alone;
    alone.magic = RTB_EXCHANGE_MAGIC;
    alone.size_region = sizeof(rtb_exchange);
    alone.size_go = sizeof(rtb_go);
    alone.size_done = sizeof(rtb_done);
    alone.size_persist = sizeof(rtb_persist);
    alone.drone = (uint32_t)rtb_arg_number(argc, argv, "--drone", 0);
    alone.boots = 1;
    memset(alone.persist.eeprom, 0xFF, sizeof(alone.persist.eeprom));
    stop_tick = rtb_arg_number(argc, argv, "--ticks", -1);
}

int rtb_exchange_open(int argc, char **argv)
{
    region = (rtb_exchange *)rtb_transport_open(argc, argv, sizeof(rtb_exchange));
    if (region == NULL) {
        open_alone(argc, argv);
        return 0;
    }
    attached = 1;
    if (rtb_arg(argc, argv, "--ticks") != NULL)
        rtb_fatal("exchange: --ticks is for a standalone run; the world ends an attached run with a STOP");
    if (region->magic != RTB_EXCHANGE_MAGIC || region->size_region != sizeof(rtb_exchange) ||
        region->size_go != sizeof(rtb_go) || region->size_done != sizeof(rtb_done) ||
        region->size_persist != sizeof(rtb_persist))
        rtb_fatal("exchange: the world's region is magic 0x%08X region %u sizes %u/%u/%u; this firmware wants "
                  "0x%08X region %u sizes %u/%u/%u",
                  region->magic, region->size_region, region->size_go, region->size_done, region->size_persist,
                  RTB_EXCHANGE_MAGIC, (unsigned)sizeof(rtb_exchange), (unsigned)sizeof(rtb_go), (unsigned)sizeof(rtb_done),
                  (unsigned)sizeof(rtb_persist));
    long drone = rtb_arg_number(argc, argv, "--drone", (long)region->drone);
    if ((uint32_t)drone != region->drone)
        rtb_fatal("exchange: --drone %ld, but the world's region says drone %u", drone, (unsigned)region->drone);
    return 0;
}

rtb_exchange *rtb_exchange_region(void)
{
    if (region == NULL)
        rtb_fatal("exchange: used before rtb_exchange_open");
    return region;
}

static void hash_bytes(const void *data, size_t size)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < size; i++) {
        done_hash ^= p[i];
        done_hash *= 0x100000001b3ull;
    }
}

/* DONE(n) into the region: every field, then seq last */
static void publish_done(uint32_t n, enum rtb_status status, const char *message)
{
    building.seq = n + 1u;
    building.tick = n;
    building.now_ns = rtb_now();
    rtb_stdperiph_done(&building);
    building.status = (uint32_t)status;
    if (message != NULL)
        snprintf(building.message, sizeof(building.message), "%s", message);
    if (!attached) {
        hash_bytes(&building, sizeof(building));
        return;
    }
    region->done.seq = 0;
    memcpy((uint8_t *)&region->done + sizeof(uint32_t), (const uint8_t *)&building + sizeof(uint32_t),
           sizeof(building) - sizeof(uint32_t));
    rtb_transport_publish(&region->done.seq, n + 1u);
}

__attribute__((noreturn)) static void stop(uint32_t n)
{
    if (!attached)
        printf("cf2-rtb stopped at tick %u: done-hash %016llx, %llu task switches\n", (unsigned)n,
               (unsigned long long)done_hash, (unsigned long long)rtb_port_switches());
    rtb_log("stopped at tick %u by %s", (unsigned)n, attached ? "the world" : "--ticks");
    fflush(NULL);
    exit(RTB_EXIT_STOPPED);
}

void rtb_exchange_tick(uint32_t n)
{
    if (n > 0)
        publish_done(n - 1u, RTB_STATUS_RUNNING, NULL);
    memset(&building, 0, sizeof(building));
    rtb_go go;
    if (attached) {
        if (!rtb_transport_wait(&region->go.seq, n + 1u))
            stop(n);
        memcpy(&go, &region->go, sizeof(go));
        if (go.tick != n)
            rtb_fatal("exchange: GO for tick %u arrived at tick %u", go.tick, n);
    } else {
        if (stop_tick >= 0 && (long)n >= stop_tick)
            stop(n);
        memset(&go, 0, sizeof(go));
        go.seq = n + 1u;
        go.tick = n;
    }
    ticks_started = n + 1u;
    rtb_chips_tick(&go, &building);
}

void rtb_exchange_end(enum rtb_status status, const char *message)
{
    uint32_t n = ticks_started ? ticks_started - 1u : 0u;
    rtb_persist_save((rtb_ns)(n + 1u) * RTB_TICK_NS); /* the next program's tick 0 is the world's n + 1 */
    if (rtb_chips_stm32_runs()) /* else the nRF51 alone's end, which is no reset of the STM32's */
        region->persist.reset_cause = (uint32_t)status;
    building.vl53_due = 0; /* the chips end with the program: nothing they said is due survives into the next one */
    rtb_log("ends with status %d at %llu ns (tick %u): %s", (int)status, (unsigned long long)rtb_now(), (unsigned)n,
            message ? message : "");
    publish_done(n, status, message);
    if (!attached)
        printf("cf2-rtb ended at tick %u with status %d: done-hash %016llx, %llu task switches\n", (unsigned)n,
               (int)status, (unsigned long long)done_hash, (unsigned long long)rtb_port_switches());
    fflush(NULL);
    exit(RTB_EXIT_CODE(status));
}
