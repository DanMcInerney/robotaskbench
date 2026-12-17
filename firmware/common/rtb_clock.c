/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The simulated clock and its event queue (rtb_clock.h). It moves only through rtb_clock_advance_to, which the
 * program's port calls at its points: it passes tick boundaries (rtb_port_tick) and due events (rtb_port_event) in
 * time order. */
#include <stddef.h>

#include "rtb_clock.h"
#include "rtb_fatal.h"

static rtb_ns now_ns;
static rtb_event *queue; /* sorted by (at, order) */
static uint64_t next_order;
static uint32_t next_tick; /* the first tick boundary not yet passed; 0 until rtb_clock_start */
static const char *const CLOCK_NAMES[] = {"NOT_STARTED", "STARTED"}; /* next_tick 0, or not: for the refusals */

rtb_ns rtb_now(void) { return now_ns; }
uint32_t rtb_tick(void) { return (uint32_t)(now_ns / RTB_TICK_NS); }

static int before(const rtb_event *a, const rtb_event *b) { return a->at < b->at || (a->at == b->at && a->order < b->order); }

void rtb_event_cancel(rtb_event *ev)
{
    if (ev->pending == RTB_EVENT_QUEUED) {
        for (rtb_event **p = &queue; *p != NULL; p = &(*p)->next) {
            if (*p == ev) {
                *p = ev->next;
                break;
            }
        }
    } else if (ev->pending == RTB_EVENT_WAITING) {
        rtb_port_event_forget(ev);
    }
    ev->pending = RTB_EVENT_IDLE;
    ev->next = NULL;
}

void rtb_event_at(rtb_event *ev, rtb_ns at, int irqn, rtb_event_fn fn, void *arg)
{
    if (at < now_ns)
        rtb_fatal("clock: an event scheduled %llu ns in the past", (unsigned long long)(now_ns - at));
    rtb_event_cancel(ev);
    ev->at = at;
    ev->order = next_order++;
    ev->irqn = irqn;
    ev->fn = fn;
    ev->arg = arg;
    rtb_event **p = &queue;
    while (*p != NULL && before(*p, ev))
        p = &(*p)->next;
    ev->next = *p;
    *p = ev;
    ev->pending = RTB_EVENT_QUEUED;
}

void rtb_event_after(rtb_event *ev, rtb_ns delay, int irqn, rtb_event_fn fn, void *arg)
{
    rtb_event_at(ev, now_ns + delay, irqn, fn, arg);
}

int rtb_event_pending(const rtb_event *ev) { return ev->pending != RTB_EVENT_IDLE; }

/* The port's side */
void rtb_clock_start(void)
{
    if (next_tick != 0)
        rtb_refused("clock", "start", RTB_NAMES(CLOCK_NAMES), 1);
    next_tick = 1;
    rtb_port_tick(0);
}

rtb_ns rtb_clock_next(void)
{
    rtb_ns boundary = (rtb_ns)next_tick * RTB_TICK_NS;
    return (queue != NULL && queue->at < boundary) ? queue->at : boundary;
}

void rtb_clock_advance_to(rtb_ns t)
{
    if (next_tick == 0)
        rtb_refused("clock", "advance_to", RTB_NAMES(CLOCK_NAMES), 0);
    for (;;) {
        /* Re-read every round: what runs on the way (an interrupt reading the clock) may have moved it */
        rtb_ns boundary = (rtb_ns)next_tick * RTB_TICK_NS;
        rtb_event *ev = queue;
        if (boundary <= t && (ev == NULL || boundary <= ev->at)) {
            if (boundary > now_ns)
                now_ns = boundary;
            rtb_port_tick(next_tick++);
        } else if (ev != NULL && ev->at <= t) {
            queue = ev->next;
            ev->next = NULL;
            ev->pending = RTB_EVENT_IDLE;
            if (ev->at > now_ns)
                now_ns = ev->at;
            rtb_port_event(ev);
        } else {
            break;
        }
    }
    if (t > now_ns)
        now_ns = t;
}
