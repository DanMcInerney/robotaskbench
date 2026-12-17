/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * RTB's FreeRTOS port, in place of portable/GCC/ARM_CM4F/port.c: the single-threaded lockstep scheduler.
 *
 * Each task is a Windows fiber or a POSIX ucontext with its own 256 KB stack; one runs at a time and switches only
 * here, where PendSV would switch on the Cortex-M4. FreeRTOS's own stack buffer for a task holds only the pointer to
 * its context, at the top, where pxPortInitialiseStack leaves pxTopOfStack. So, declared: uxTaskGetStackHighWaterMark
 * reports every task's stack as nearly unused, and configCHECK_FOR_STACK_OVERFLOW 1 never trips; a host stack that
 * overflows its 256 KB hits a guard page, a bad access like any other (bsp/faults.c).
 *
 * Interrupt masking is the Cortex-M4's: PRIMASK, and BASEPRI with its 4 implemented bits. A critical section raises
 * BASEPRI to configMAX_SYSCALL_INTERRUPT_PRIORITY (0x50 as stored), as the ARM port does, and the checks the ARM port
 * makes with configASSERT are made here the same way (a critical section entered from an interrupt, one left that was
 * never entered, an interrupt calling a FromISR function at a priority above the syscall priority, a task function
 * returning): each ends in Bitcraze's assertFail, as on the drone. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOGDI /* wingdi.h's ERROR would clash with stm32f4xx.h's ErrorStatus */
#include <windows.h>
#else
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>
#endif

#include "FreeRTOS.h"
#include "task.h"

#include "exchange.h"
#include "rtb.h"
#include "rtb_clock.h"
#include "rtb_port.h"

#define PRIO_MASK ((0xFFu << (8u - __NVIC_PRIO_BITS)) & 0xFFu)               /* 0xF0: the implemented bits */
#define SYSCALL_PRIO (configMAX_SYSCALL_INTERRUPT_PRIORITY & PRIO_MASK)       /* 0x50 */
#define KERNEL_PRIO (configKERNEL_INTERRUPT_PRIORITY & PRIO_MASK)             /* 0xF0: SysTick and PendSV */
#define MAX_PRIGROUP (7u - __NVIC_PRIO_BITS)                                  /* the ARM port's ulMaxPRIGROUPValue */
#define EXCEPTIONS (16 + RTB_IRQ_LINES)

/* ---- Masking, nesting and what waits ---- */

static uint32_t primask;
static uint32_t basepri;
/* As the ARM port's uxCriticalNesting: non-zero until the scheduler starts, so the boot code's critical sections
 * never unmask */
static UBaseType_t critical_nesting = 0xaaaaaaaaUL;
static int started;
static const char *const SCHEDULER_NAMES[] = {"NOT_STARTED", "RUNNING"}; /* `started`, as FreeRTOS's taskSCHEDULER_* */
static int advancing;     /* the clock is delivering events (rtb_port_advance): yields wait */
static int yield_pending; /* PendSV's pending bit */
static uint64_t activity; /* interrupts taken and switches made, for wfi */

/* Basic blocks of a counted file (rtb_port.h) the drone is taken to run in 1 ms: 8 cycles each at 168 MHz (assumed:
 * a pass of capAngle's loop is a compare, its flags' move, a branch and a subtraction) */
#define BLOCKS_PER_TICK (168000u / 8u)
static uint32_t blocks; /* run since the last tick boundary */

#define RTB_ISR_MAX 16
static struct {
    int exception;
    uint8_t priority;
} isr_stack[RTB_ISR_MAX];
static unsigned isr_depth;

static uint32_t pending[(EXCEPTIONS + 31) / 32]; /* by exception number */
/* Clock events due, each holding its line pending until its interrupt runs it: per exception, in the order they fell
 * due (the peripheral's flag, set again for the next one while one is left) */
static rtb_event *line_head[EXCEPTIONS], *line_tail[EXCEPTIONS];

void rtb_irq_disable(void) { primask = 1; }
uint32_t rtb_irq_primask(void) { return primask; }
uint32_t rtb_irq_basepri(void) { return basepri; }
int rtb_irq_deferred(void) { return !started || primask || basepri || critical_nesting || isr_depth; }

static void service(void);

void rtb_irq_enable(void)
{
    primask = 0;
    service();
}

void rtb_irq_set_basepri(uint32_t value)
{
    basepri = value & PRIO_MASK;
    service();
}

static void set_icsr(void)
{
    uint32_t active = isr_depth ? (uint32_t)isr_stack[isr_depth - 1].exception : 0u;
    uint32_t icsr = SCB->ICSR & ~(SCB_ICSR_VECTACTIVE_Msk | SCB_ICSR_RETTOBASE_Msk);
    icsr |= active & SCB_ICSR_VECTACTIVE_Msk;
    if (isr_depth == 1)
        icsr |= SCB_ICSR_RETTOBASE_Msk; /* returning from it goes to task context */
    SCB->ICSR = icsr;
}

static uint8_t exception_priority(int exception)
{
    if (exception >= 16)
        return NVIC->IP[exception - 16];
    if (exception >= 4)
        return SCB->SHP[exception - 4];
    return 0; /* HardFault (bsp/faults.c), above every configurable one: no line is of a higher group than 0 */
}

void rtb_isr_enter(int exception_number)
{
    if (isr_depth >= RTB_ISR_MAX)
        rtb_fatal("port: interrupts nested deeper than %d", RTB_ISR_MAX);
    isr_stack[isr_depth].exception = exception_number;
    isr_stack[isr_depth].priority = exception_priority(exception_number);
    isr_depth++;
    set_icsr();
}

void rtb_isr_leave(void)
{
    if (isr_depth == 0)
        rtb_fatal("port: interrupt left with none active");
    isr_depth--;
    set_icsr();
}

unsigned rtb_isr_depth(void) { return isr_depth; }
int rtb_isr_active(void) { return isr_depth ? isr_stack[isr_depth - 1].exception : 0; }
BaseType_t xPortIsInsideInterrupt(void) { return isr_depth ? pdTRUE : pdFALSE; }

/* ---- Interrupt lines (the NVIC's pending bits, and SysTick's) ---- */

static int exception_of(IRQn_Type irqn)
{
    int exception = (int)irqn + 16;
    if (exception < 1 || exception >= EXCEPTIONS)
        rtb_fatal("port: interrupt line %d does not exist", (int)irqn);
    return exception;
}

void rtb_irq_raise(IRQn_Type irqn)
{
    int e = exception_of(irqn);
    pending[e / 32] |= 1u << (e % 32);
}

void rtb_irq_clear(IRQn_Type irqn)
{
    int e = exception_of(irqn);
    pending[e / 32] &= ~(1u << (e % 32));
}

int rtb_irq_is_pending(IRQn_Type irqn)
{
    int e = exception_of(irqn);
    return (pending[e / 32] >> (e % 32)) & 1u;
}

static int exception_enabled(int exception)
{
    if (exception >= 16)
        return (NVIC->ISER[(exception - 16) >> 5] >> ((exception - 16) & 31)) & 1u;
    if (exception == 15)
        return (SysTick->CTRL & (SysTick_CTRL_ENABLE_Msk | SysTick_CTRL_TICKINT_Msk)) ==
               (SysTick_CTRL_ENABLE_Msk | SysTick_CTRL_TICKINT_Msk);
    return 1;
}

/* Group priority (the preemption field, AIRCR.PRIGROUP): bits [7 : PRIGROUP + 1] of the priority byte */
static unsigned group_of(uint32_t priority)
{
    unsigned prigroup = (SCB->AIRCR & SCB_AIRCR_PRIGROUP_Msk) >> SCB_AIRCR_PRIGROUP_Pos;
    return (priority & 0xFFu) >> (prigroup + 1u);
}

/* The pending line to take now, or 0: enabled, PRIMASK clear, and of higher group priority than the execution
 * priority (the running exception's, or BASEPRI's while it masks); highest priority first, then lowest number. */
static int next_line(void)
{
    if (primask)
        return 0;
    unsigned limit = 0x100u;
    if (isr_depth)
        limit = group_of(isr_stack[isr_depth - 1].priority);
    if (basepri && group_of(basepri) < limit)
        limit = group_of(basepri);
    int best = 0;
    unsigned best_priority = 0x100u;
    for (int w = 0; w < (int)(sizeof(pending) / sizeof(pending[0])); w++) {
        for (uint32_t bits = pending[w]; bits != 0; bits &= bits - 1u) {
            int e = w * 32 + __builtin_ctz(bits);
            if (!exception_enabled(e))
                continue;
            unsigned priority = exception_priority(e);
            if (group_of(priority) < limit && priority < best_priority) {
                best = e;
                best_priority = priority;
            }
        }
    }
    return best;
}

/* Takes a line: its first waiting clock event, which stands for the replaced driver's handler, or else the handler in
 * the vector table */
static void take_line(int e)
{
    uint32_t bit = 1u << (e % 32);
    pending[e / 32] &= ~bit;
    activity++;
    rtb_isr_enter(e);
    rtb_event *ev = line_head[e];
    if (ev != NULL) {
        line_head[e] = ev->next;
        if (line_head[e] == NULL)
            line_tail[e] = NULL;
        else
            pending[e / 32] |= bit;
        ev->next = NULL;
        ev->pending = RTB_EVENT_IDLE;
        ev->fn(ev->arg);
    } else {
        rtb_vector(e)();
    }
    rtb_isr_leave();
}

/* ---- Clock events delivered as interrupts ---- */

void rtb_port_event(rtb_event *ev)
{
    if (ev->irqn == RTB_EVENT_NO_IRQ) {
        ev->fn(ev->arg);
        return;
    }
    int e = exception_of((IRQn_Type)ev->irqn);
    ev->pending = RTB_EVENT_WAITING;
    ev->next = NULL;
    if (line_tail[e] != NULL)
        line_tail[e]->next = ev;
    else
        line_head[e] = ev;
    line_tail[e] = ev;
    pending[e / 32] |= 1u << (e % 32);
    service();
}

void rtb_port_event_forget(rtb_event *ev)
{
    int e = exception_of((IRQn_Type)ev->irqn);
    rtb_event *prev = NULL;
    for (rtb_event *x = line_head[e]; x != NULL; prev = x, x = x->next) {
        if (x != ev)
            continue;
        if (prev != NULL)
            prev->next = x->next;
        else
            line_head[e] = x->next;
        if (line_tail[e] == x)
            line_tail[e] = prev;
        ev->next = NULL;
        if (line_head[e] == NULL)
            pending[e / 32] &= ~(1u << (e % 32)); /* the peripheral's flag, cleared with its cause */
        return;
    }
    rtb_fatal("port: a waiting event was not waiting");
}

/* ---- Tasks ---- */

#define RTB_TASK_STACK (256u * 1024u)
#define RTB_TASK_MAGIC 0x4B534154u /* "TASK" */

typedef struct rtb_task {
    uint32_t magic;
    TaskFunction_t code;
    void *params;
#ifdef _WIN32
    void *fiber;
#else
    ucontext_t context;
    void *map;
    size_t map_size;
#endif
} rtb_task;

extern void *volatile pxCurrentTCB; /* tasks.c's; a TCB's first member is pxTopOfStack */
static rtb_task *running;
static uint64_t switches;

uint64_t rtb_port_switches(void) { return switches; }

static rtb_task *task_at(StackType_t *top)
{
    rtb_task *t = (rtb_task *)(uintptr_t)top[0];
    if (t == NULL || t->magic != RTB_TASK_MAGIC)
        rtb_fatal("port: a task's stack top holds no task context");
    return t;
}

static rtb_task *current_task(void) { return task_at(*(StackType_t *volatile *)pxCurrentTCB); }

/* What the ARM port's prvTaskExitError does when a task function returns */
static void task_returned(void)
{
    configASSERT(critical_nesting == ~0UL);
    portDISABLE_INTERRUPTS();
    rtb_fatal("port: a task function returned and assertFail came back");
}

static void task_entry(void)
{
    rtb_task *t = running;
    service(); /* what became pending while it was being switched to is taken on the way in */
    t->code(t->params);
    task_returned();
}

#ifdef _WIN32
static void WINAPI fiber_entry(void *arg)
{
    (void)arg;
    task_entry();
}
#endif

StackType_t *pxPortInitialiseStack(StackType_t *pxTopOfStack, TaskFunction_t pxCode, void *pvParameters)
{
    rtb_task *t = calloc(1, sizeof(*t));
    if (t == NULL)
        rtb_fatal("port: out of host memory for a task");
    t->magic = RTB_TASK_MAGIC;
    t->code = pxCode;
    t->params = pvParameters;
#ifdef _WIN32
    t->fiber = CreateFiberEx(0, RTB_TASK_STACK, 0, fiber_entry, t);
    if (t->fiber == NULL)
        rtb_fatal("port: CreateFiberEx failed (error %lu)", (unsigned long)GetLastError());
#else
    size_t page = (size_t)sysconf(_SC_PAGESIZE);
    t->map_size = RTB_TASK_STACK + page;
    t->map = mmap(NULL, t->map_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (t->map == MAP_FAILED || mprotect(t->map, page, PROT_NONE) != 0)
        rtb_fatal("port: a task's stack did not map");
    if (getcontext(&t->context) != 0)
        rtb_fatal("port: getcontext failed");
    t->context.uc_stack.ss_sp = (char *)t->map + page;
    t->context.uc_stack.ss_size = RTB_TASK_STACK;
    t->context.uc_link = NULL;
    makecontext(&t->context, task_entry, 0);
#endif
    pxTopOfStack[0] = (StackType_t)(uintptr_t)t;
    return pxTopOfStack;
}

/* portCLEAN_UP_TCB: the idle task (or the deleting task) frees a deleted task's context; it never runs again */
void rtb_port_task_free(StackType_t *top)
{
    rtb_task *t = task_at(top);
    if (t == running)
        rtb_fatal("port: the running task's context freed");
    t->magic = 0;
#ifdef _WIN32
    DeleteFiber(t->fiber);
#else
    munmap(t->map, t->map_size);
#endif
    free(t);
}

#ifndef _WIN32
uintptr_t rtb_port_stack_end(uintptr_t sp)
{
    if (running == NULL)
        return 0;
    uintptr_t start = (uintptr_t)running->context.uc_stack.ss_sp, end = start + RTB_TASK_STACK;
    return sp >= start && sp < end ? end : 0;
}
#endif

static void switch_to(rtb_task *next)
{
    rtb_task *prev = running;
    running = next;
    switches++;
#ifdef _WIN32
    (void)prev;
    SwitchToFiber(next->fiber);
#else
    if (swapcontext(&prev->context, &next->context) != 0)
        rtb_fatal("port: swapcontext failed");
#endif
}

/* PendSV's body: pick the next task with BASEPRI at the syscall priority, as the ARM port does, then switch */
static void pend_sv(void)
{
    yield_pending = 0;
    activity++;
    uint32_t saved = basepri;
    basepri = SYSCALL_PRIO;
    vTaskSwitchContext();
    basepri = saved;
    rtb_task *next = current_task();
    if (next != running)
        switch_to(next);
}

/* ---- The delivery point ---- */

/* Runs what may run now, in the Cortex-M4's order: pending lines by priority (nested inside a running interrupt when
 * they outrank it), then, in task context with nothing masked, a deferred yield (PendSV, the lowest priority). A
 * yield switches tasks; the task switched to carries on the loop where it left it. */
static void service(void)
{
    if (!started)
        return;
    for (;;) {
        int line = next_line();
        if (line)
            take_line(line);
        else if (yield_pending && !advancing && !rtb_irq_deferred())
            pend_sv();
        else
            return;
    }
}

void rtb_irq_deliver(void) { service(); }

void rtb_port_advance(uint64_t t_ns)
{
    advancing++;
    rtb_clock_advance_to(t_ns);
    advancing--;
    service();
}

void rtb_port_tick(uint32_t n)
{
    blocks = 0;
    rtb_exchange_tick(n);
    if (started) {
        rtb_irq_raise(SysTick_IRQn);
        service();
    }
}

void __sanitizer_cov_trace_pc(void)
{
    if (++blocks >= BLOCKS_PER_TICK)
        rtb_port_advance(((rtb_ns)rtb_tick() + 1u) * RTB_TICK_NS);
}

void rtb_port_stuck(void)
{
    for (;;)
        rtb_port_advance(rtb_clock_next());
}

void rtb_port_unpowered(void)
{
    if (started)
        rtb_refused("port", "unpowered", RTB_NAMES(SCHEDULER_NAMES), started);
    rtb_port_stuck();
}

void rtb_port_wfi(void)
{
    if (!started)
        rtb_refused("port", "wfi", RTB_NAMES(SCHEDULER_NAMES), started);
    uint64_t before = activity;
    service();
    if (activity == before)
        rtb_port_advance(rtb_clock_next());
}

/* ---- FreeRTOS's port interface ---- */

BaseType_t xPortStartScheduler(void)
{
    /* As the ARM port: PendSV and SysTick at the kernel's priority, the lowest; SysTick at configTICK_RATE_HZ (the
     * simulated clock's tick boundaries raise it) */
    SCB->SHP[14 - 4] = (uint8_t)KERNEL_PRIO; /* exception 14, PendSV */
    SCB->SHP[15 - 4] = (uint8_t)KERNEL_PRIO; /* exception 15, SysTick */
    SysTick->LOAD = configCPU_CLOCK_HZ / configTICK_RATE_HZ - 1u;
    SysTick->VAL = 0;
    SysTick->CTRL = SysTick_CTRL_CLKSOURCE_Msk | SysTick_CTRL_TICKINT_Msk | SysTick_CTRL_ENABLE_Msk;

    /* vTaskStartScheduler masked interrupts; the first task starts unmasked */
    critical_nesting = 0;
    basepri = 0;
    primask = 0;
    started = 1;
    rtb_log("scheduler starts at %llu ns with %lu tasks, the first '%s'", (unsigned long long)rtb_now(),
            (unsigned long)uxTaskGetNumberOfTasks(), pcTaskGetName(NULL));
    rtb_task *first = current_task();
#ifdef _WIN32
    if (ConvertThreadToFiber(NULL) == NULL)
        rtb_fatal("port: ConvertThreadToFiber failed (error %lu)", (unsigned long)GetLastError());
    running = first;
    switches++;
    SwitchToFiber(first->fiber);
#else
    static ucontext_t boot;
    running = first;
    switches++;
    if (swapcontext(&boot, &first->context) != 0)
        rtb_fatal("port: swapcontext failed");
#endif
    rtb_fatal("port: the scheduler returned to main");
}

void vPortEndScheduler(void) { rtb_fatal("port: vPortEndScheduler"); }

/* The tick interrupt's body (FreeRTOSConfig.h:118 names it tickFreeRTOS; bsp/nvic.c's SysTick_Handler calls it), as
 * the Cortex-M4 port's: masked to the syscall priority, the kernel's tick, then a deferred switch if one is due */
void xPortSysTickHandler(void)
{
    uint32_t old = ulPortRaiseBASEPRI();
    if (xTaskIncrementTick() != pdFALSE)
        yield_pending = 1;
    vPortSetBASEPRI(old);
}

/* PendSV and SVC carry the Cortex-M port's context switches (FreeRTOSConfig.h:117,119); the lockstep port switches
 * tasks itself, so neither is ever delivered */
void xPortPendSVHandler(void) { rtb_fatal("port: PendSV delivered"); }
void vPortSVCHandler(void) { rtb_fatal("port: SVC delivered"); }

void vPortEnterCritical(void)
{
    basepri = SYSCALL_PRIO;
    critical_nesting++;
    /* As the ARM port: a critical section must not be entered from an interrupt (use the FromISR functions) */
    if (critical_nesting == 1)
        configASSERT((SCB->ICSR & SCB_ICSR_VECTACTIVE_Msk) == 0);
}

void vPortExitCritical(void)
{
    configASSERT(critical_nesting);
    critical_nesting--;
    if (critical_nesting == 0) {
        basepri = 0;
        service();
    }
}

uint32_t ulPortRaiseBASEPRI(void)
{
    uint32_t old = basepri;
    basepri = SYSCALL_PRIO;
    return old;
}

void vPortSetBASEPRI(uint32_t ulNewMaskValue) { rtb_irq_set_basepri(ulNewMaskValue); }
void vPortDisableInterrupts(void) { basepri = SYSCALL_PRIO; }
void vPortEnableInterrupts(void) { rtb_irq_set_basepri(0); }

/* portYIELD (task code, and Bitcraze's interrupts that call it, sensors_bmi088_bmp3xx.c:1001) and
 * portYIELD_FROM_ISR set PendSV pending; it is taken at the delivery point that finds nothing masking it */
void vPortYield(void)
{
    yield_pending = 1;
    service();
}

void vPortYieldFromISR(void)
{
    yield_pending = 1;
    service();
}

/* As the ARM port: a FromISR function called from an interrupt whose priority is above the syscall priority, or with
 * subpriority bits in the grouping, fails configASSERT */
void vPortValidateInterruptPriority(void)
{
    int exception = rtb_isr_active();
    if (exception >= 16)
        configASSERT(NVIC->IP[exception - 16] >= SYSCALL_PRIO);
    configASSERT((SCB->AIRCR & SCB_AIRCR_PRIGROUP_Msk) <= (MAX_PRIGROUP << SCB_AIRCR_PRIGROUP_Pos));
}

void vPortSuppressTicksAndSleep(TickType_t xExpectedIdleTime) { (void)xExpectedIdleTime; }
