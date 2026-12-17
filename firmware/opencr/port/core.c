/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The Cortex-M7 as the port runs it (port/rtb_port.h): the NVIC's lines and priorities, PRIMASK, exception nesting,
 * the clock's hooks and points, the poll collapse, and CMSIS's core intrinsics (port/cmsis_gcc.h). */
#include <stddef.h>

#include "exchange.h"
#include "rtb_fatal.h"
#include "rtb_port.h"

#define LINES (RTB_IRQ_LINES + 1) /* the NVIC's 98, then SysTick at the end */
#define SYSTICK_SLOT RTB_IRQ_LINES
#define THREAD_PRIORITY 0x100     /* below every exception */
#define PRIO_BITS 4u              /* __NVIC_PRIO_BITS on the STM32F7 */
#define NESTING_MAX 32

static uint8_t enabled[LINES], pending[LINES], priority[LINES]; /* priority: the 4-bit field the NVIC keeps */
static uint32_t grouping = 7u;  /* AIRCR.PRIGROUP after reset: no preemption bits, all subpriority */
static int primask;
static int running[NESTING_MAX]; /* the running exceptions' group priorities, innermost last */
static unsigned depth;
static uint32_t reads; /* clock reads since the last I/O */

static int slot(int irqn)
{
    if (irqn == RTB_SYSTICK_IRQN)
        return SYSTICK_SLOT;
    if (irqn < 0 || irqn >= RTB_IRQ_LINES)
        rtb_fatal("NVIC: no line %d on the STM32F746", irqn);
    return irqn;
}

static int exception_number(int s) { return s == SYSTICK_SLOT ? 15 : s + 16; }

/* NVIC_GetPriorityGrouping's split, as core_cm7.h computes it */
static uint32_t sub_bits(void) { return (grouping + PRIO_BITS < 7u) ? 0u : grouping - 7u + PRIO_BITS; }
static uint32_t preempt_bits(void) { return (7u - grouping > PRIO_BITS) ? PRIO_BITS : 7u - grouping; }
static int group_priority(int s) { return priority[s] >> sub_bits(); }

void rtb_irq_set_grouping(uint32_t value)
{
    if (value > 7u)
        rtb_fatal("NVIC: priority grouping %u", (unsigned)value);
    grouping = value;
}

void rtb_irq_set_priority(int irqn, uint32_t preempt, uint32_t sub)
{
    uint32_t pb = preempt_bits(), sb = sub_bits();
    priority[slot(irqn)] = (uint8_t)(((preempt & ((1u << pb) - 1u)) << sb) | (sub & ((1u << sb) - 1u)));
}

void rtb_irq_enable_line(int irqn)
{
    enabled[slot(irqn)] = 1;
    rtb_irq_deliver();
}
void rtb_irq_disable_line(int irqn) { enabled[slot(irqn)] = 0; }
void rtb_irq_raise(int irqn) { pending[slot(irqn)] = 1; }

static int execution_priority(void) { return depth ? running[depth - 1] : THREAD_PRIORITY; }

/* The pending, enabled line taken next, or -1: highest priority (the whole field), then lowest exception number */
static int next_line(void)
{
    int best = -1;
    for (int s = 0; s < LINES; s++) {
        if (!pending[s] || !enabled[s])
            continue;
        if (best < 0 || priority[s] < priority[best] ||
            (priority[s] == priority[best] && exception_number(s) < exception_number(best)))
            best = s;
    }
    return best;
}

void rtb_irq_deliver(void)
{
    while (!primask) {
        int s = next_line();
        if (s < 0 || group_priority(s) >= execution_priority())
            return;
        if (depth == NESTING_MAX)
            rtb_fatal("NVIC: interrupts nested %u deep", depth);
        pending[s] = 0;
        running[depth] = group_priority(s);
        depth++;
        rtb_port_io();
        rtb_vector(s == SYSTICK_SLOT ? RTB_SYSTICK_IRQN : s)();
        depth--;
    }
}

/* ---- the clock's points */

void rtb_port_io(void) { reads = 0; }

void rtb_port_advance(rtb_ns t) { rtb_clock_advance_to(t); }

rtb_ns rtb_port_read_clock(void)
{
    rtb_ns now = rtb_now();
    if (++reads > RTB_POLL_READS) {
        rtb_ns next = rtb_clock_next(), cap = now + RTB_POLL_CAP_NS;
        rtb_clock_advance_to(next < cap ? next : cap);
    } else {
        rtb_clock_advance_to(now + RTB_CLOCK_READ_NS);
    }
    return rtb_now();
}

/* The clock's hooks (firmware/common/rtb_clock.h). Every event is a model's: it runs where it falls due, and any line
 * it raised is taken then if the NVIC lets it. */
void rtb_port_tick(uint32_t n)
{
    rtb_exchange_tick(n);
    rtb_port_io();
    rtb_irq_deliver();
}

void rtb_port_event(rtb_event *ev)
{
    if (ev->irqn != RTB_EVENT_NO_IRQ)
        rtb_fatal("clock: an event on line %d; the OpenCR's models raise their lines themselves", ev->irqn);
    ev->fn(ev->arg);
    rtb_port_io();
    rtb_irq_deliver();
}

void rtb_port_event_forget(rtb_event *ev)
{
    (void)ev;
    rtb_fatal("clock: the OpenCR's port holds no event");
}

/* ---- CMSIS's core intrinsics (port/cmsis_gcc.h) */

void __enable_irq(void)
{
    primask = 0;
    rtb_irq_deliver();
}
void __disable_irq(void) { primask = 1; }
uint32_t __get_PRIMASK(void) { return (uint32_t)primask; }
void __set_PRIMASK(uint32_t value)
{
    primask = (int)(value & 1u);
    rtb_irq_deliver();
}
/* One thread and no other bus master: a barrier orders nothing the compiler has not already ordered */
void __NOP(void) { __asm__ volatile("" ::: "memory"); }
void __ISB(void) { __asm__ volatile("" ::: "memory"); }
void __DSB(void) { __asm__ volatile("" ::: "memory"); }
