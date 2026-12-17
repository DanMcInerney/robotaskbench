/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The simulated clock and its event queue, for any firmware program RTB steps in lockstep with the world. Nothing here knows a robot: the Crazyflie's port
 * (firmware/crazyflie/port/) drives it, and the next firmware in the loop (the TurtleBot3's OpenCR) can take it as it
 * is with a port of its own.
 *
 * One clock, in nanoseconds since the program's power-on. Nothing else in the program knows wall time. It moves only
 * through rtb_clock_advance_to, which the program's port calls at the points it chooses (the Crazyflie's three:
 * port/rtb_port.h), passing on the way, in time order, every tick boundary (every RTB_TICK_NS: one exchange with the
 * world, one physics step) and every event due; at a tie the boundary goes first. Computation takes no simulated time
 * (declared departure, decision 5). A model that needs a free-running counter computes it from rtb_now() when read,
 * never from an event per tick.
 *
 * Events are one-shot callbacks at a simulated time, kept in caller-owned storage (no allocation), ordered by time
 * and then by the order they were scheduled, so a run is the same every time. Each names the interrupt line it is
 * delivered as, in the port's numbering (the Crazyflie's: IRQn_Type), or RTB_EVENT_NO_IRQ: the port runs it when it
 * falls due wherever the clock is, outside any interrupt of its own, for model bookkeeping the firmware cannot observe
 * directly (a chip's register changing, a write cycle ending, a chip driving a pin, a watchdog's deadline). An event
 * on a line is the port's once due: it may hold it, still pending (RTB_EVENT_WAITING), until the line is taken.
 *
 * RTB's own failures here end the program through rtb_fatal (rtb_fatal.h). */
#ifndef RTB_CLOCK_H
#define RTB_CLOCK_H

#include <stdint.h>

typedef uint64_t rtb_ns;

#define RTB_NS_PER_US 1000ull
#define RTB_NS_PER_MS 1000000ull
#define RTB_TICK_NS RTB_NS_PER_MS /* the 1 ms tick: one world exchange, one physics step */

/* The clock now. Reading it does not advance it. */
rtb_ns rtb_now(void);
/* The tick count n: the clock's whole ticks (the tick boundary last passed). */
uint32_t rtb_tick(void);

typedef void (*rtb_event_fn)(void *arg);

#define RTB_EVENT_NO_IRQ 0x7FFF /* not delivered as an interrupt */

/* An event's state: IDLE; QUEUED by rtb_event_at; due, IDLE again as the clock hands it to the port (or as it is
 * cancelled), unless the port holds it for its line, WAITING, until the line's interrupt runs it (IDLE) or it is
 * cancelled. The clock and the port move it by plain assignment, as each runs for every event; it is not persisted. */
enum rtb_event_state { RTB_EVENT_IDLE, RTB_EVENT_QUEUED, RTB_EVENT_WAITING };

/* An event's storage belongs to its owner (a driver, a chip); its fields are the clock's and the port's. */
typedef struct rtb_event {
    rtb_ns at;
    uint64_t order;   /* scheduling order, for ties */
    int irqn;         /* the port's line number (negative for core exceptions), or RTB_EVENT_NO_IRQ */
    rtb_event_fn fn;
    void *arg;
    struct rtb_event *next;
    enum rtb_event_state pending;
} rtb_event;

/* Schedules ev at absolute time `at` (>= rtb_now()); rescheduling a pending event moves it. */
void rtb_event_at(rtb_event *ev, rtb_ns at, int irqn, rtb_event_fn fn, void *arg);
/* The same, `delay` after now. */
void rtb_event_after(rtb_event *ev, rtb_ns delay, int irqn, rtb_event_fn fn, void *arg);
void rtb_event_cancel(rtb_event *ev);
int rtb_event_pending(const rtb_event *ev); /* queued, or due and waiting for its interrupt */

/* The port's side, not for drivers or models: */
/* Power-on: tick boundary 0 (the first exchange), before any firmware code runs. */
void rtb_clock_start(void);
/* The next event's time, or the next tick boundary if that is sooner. */
rtb_ns rtb_clock_next(void);
/* Moves the clock to `t` (never back), passing every tick boundary and every event due on the way, in time order,
 * boundaries first at a tie. Re-entrant: what runs on the way may move the clock further (the Crazyflie's interrupts
 * reading usecTimestamp). */
void rtb_clock_advance_to(rtb_ns t);

/* What the program's port provides; the clock calls them from inside rtb_clock_advance_to, in time order. */
void rtb_port_tick(uint32_t n);            /* tick boundary n: the exchange with the world, then the port's tick */
void rtb_port_event(rtb_event *ev);        /* an event fell due: run it, or hold it until its line is taken */
void rtb_port_event_forget(rtb_event *ev); /* a due event the port holds was cancelled or rescheduled */

#endif
