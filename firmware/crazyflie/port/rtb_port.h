/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The lockstep port's interface to the rest of RTB's C: interrupt delivery, nesting, the core registers that show it,
 * interrupt masking and the tick boundary. Owned by port/ and
 * bsp/core.c.
 *
 * Execution model: one thread. Each FreeRTOS task is a Windows fiber or a POSIX ucontext with its own 256 KB stack.
 * Nothing runs concurrently and there are no host timers; the only signals are a bad access's (bsp/faults.c).
 * Simulated interrupts are plain calls made by the port at its delivery points, inside rtb_isr_enter/rtb_isr_leave.
 *
 * Interrupt lines are the chip's: IRQn_Type from stm32f4xx.h (NVIC lines 0..81, the core's exceptions negative).
 * A peripheral model raises a line with rtb_irq_raise; the NVIC model (bsp/core.c: NVIC_EnableIRQ, NVIC_Init, the
 * priorities) decides whether and when it is taken; the port calls the line's handler from the vector table
 * (bsp/vectors.c: rtb_vector), by the chip's handler names (EXTI15_10_IRQHandler, SysTick_Handler, ...), so that
 * Bitcraze's own handlers and callbacks run as on the drone.
 *
 * The clock (firmware/common/rtb_clock.h) moves at four points, all the port's:
 * 1. The idle hook's `wfi`, which runs only when every task is blocked: the clock jumps to the next event or tick
 *    boundary and delivers it.
 * 2. A usecTimestamp() read (bsp/usec_time.c): +RTB_CLOCK_READ_NS. Events that fall due there are delivered at once
 *    and preempt the reader when the NVIC would let their interrupt preempt it; otherwise they wait, pending, until a
 *    critical section, masked interrupts or a lower-or-equal-priority interrupt ends (EXTI14_Callback reads
 *    usecTimestamp in its interrupt, sensors_bmi088_bmp3xx.c:997). The read returns the clock after any preemption,
 *    as the reading instruction runs after the interrupt.
 * 3. Computation takes none of it, but for a long loop whose length a client sets (tools/fileset.py, COUNTED: an
 *    angle wrapped 360 degrees at a time, which for a large enough one never ends). Those files count the basic
 *    blocks they run, and a tick's worth of them since the last tick boundary (port.c, BLOCKS_PER_TICK) moves the
 *    clock to the next one, where its interrupts and the tasks above preempt the loop as they would the drone's. So
 *    a loop that never ends starves the idle hook, and the watchdog resets the firmware.
 * 4. A fault (bsp/faults.c) or an STM32 with no power (below) leaves nothing to run: the clock moves on from event to
 *    event.
 * A transfer starting does not move it: the transfer schedules its end as an event and its caller blocks. The kept
 * firmware reads no free-running counter (no DWT->CYCCNT, no SysTick->VAL: grep of 2026.08), so none is modelled. A
 * task that polls anything else (a flag, xTaskGetTickCount) without blocking or reading usecTimestamp, or any other
 * loop that never ends, freezes simulated time, and the world's wall guard ends the run as `hung` (§3).
 *
 * Delivery points, the only places a simulated interrupt or a task switch can happen:
 * - a tick boundary, in this order: the world exchange and the chips' readings (bsp/exchange.c), then SysTick
 *   (xTaskIncrementTick), then the clock's events due at the boundary (the gyro's INT3 edge, nRF51 frames, transfer
 *   ends);
 * - the clock moving at a usecTimestamp() read or at `wfi`, with an event due;
 * - a model raising a line and calling rtb_irq_deliver (a chip driving an EXTI pin);
 * - leaving a critical section, a masked region or an interrupt, and a yield.
 * Interrupts delivered only there hide races inside an operation that the chip could interleave (declared beside
 * "computation takes no simulated time", design decision 5).
 *
 * Which interrupt runs when, as the Cortex-M4 decides it:
 * - A pending line is taken when it is enabled, PRIMASK is clear, and its group priority is higher (numerically
 *   lower) than the execution priority: the running exception's, or BASEPRI's while BASEPRI masks. So an interrupt
 *   nests inside a lower-priority one; the nesting is counted, and SCB->ICSR.VECTACTIVE names the innermost exception
 *   throughout. Several pending lines go highest priority first, then lowest exception number.
 * - A clock event named after a line (a transfer's end, a UART frame) sets that line pending when it
 *   falls due, as the peripheral's flag would, and runs as the line's handler when the line is taken by the rules
 *   above; several due on one line run one per entry, in the order they fell due. A replaced driver enables its
 *   lines and sets their priorities in its init, as the real driver does (NVIC_Init, nvicconf.h).
 * - A yield (portYIELD, portYIELD_FROM_ISR) is PendSV's: deferred while an interrupt runs, PRIMASK or BASEPRI masks
 *   (a critical section included), or the clock is delivering events, and taken when the last of those ends.
 * Before the first task starts nothing is delivered (the ARM port's critical nesting starts non-zero, so the boot
 * code's critical sections never unmask); vTaskStartScheduler masks interrupts, and the first task starts unmasked. */
#ifndef RTB_PORT_H
#define RTB_PORT_H

#include <stdint.h>
#include "stm32f4xx.h"

#include "rtb_clock.h"

#define RTB_CLOCK_READ_NS 250ull /* a usecTimestamp() read (assumed: about one loop of a busy wait at 168 MHz) */

/* Raising and clearing lines (peripheral models: EXTI, SysTick; NVIC_SetPendingIRQ) */
void rtb_irq_raise(IRQn_Type irqn);     /* sets the line pending (NVIC ISPR); taken at the next delivery point */
void rtb_irq_clear(IRQn_Type irqn);     /* clears it (NVIC ICPR) */
int rtb_irq_is_pending(IRQn_Type irqn);
/* A delivery point: runs the pending lines that may be taken now and, in task context with nothing masked, a
 * deferred yield (models call it after raising a line, e.g. a chip driving a pin). */
void rtb_irq_deliver(void);

/* Exception context. Exception numbers are IRQn + 16 (SysTick 15, EXTI15_10 56, USART6 87). */
void rtb_isr_enter(int exception_number); /* pushes it; SCB->ICSR.VECTACTIVE = it */
void rtb_isr_leave(void);                 /* pops it; VECTACTIVE = the one below, 0 in task context */
unsigned rtb_isr_depth(void);             /* the nesting count: 0 in task context */
int rtb_isr_active(void);                 /* the running exception's number, 0 in task context */

/* Masking: PRIMASK (__disable_irq / __enable_irq) and BASEPRI (FreeRTOS's portDISABLE_INTERRUPTS,
 * portSET_INTERRUPT_MASK_FROM_ISR, at configMAX_SYSCALL_INTERRUPT_PRIORITY). Declared for CMSIS in cmsis_gcc.h.
 * BASEPRI keeps the top __NVIC_PRIO_BITS bits of what is written, as the register does. */
void rtb_irq_disable(void);
void rtb_irq_enable(void);
uint32_t rtb_irq_primask(void);
uint32_t rtb_irq_basepri(void);
void rtb_irq_set_basepri(uint32_t value);
/* 1 while a yield (PendSV, the lowest priority) must wait: before the first task, inside an interrupt, in a critical
 * section, or with PRIMASK or BASEPRI masking. */
int rtb_irq_deferred(void);

/* `wfi`: the idle hook's wait for an interrupt, reached through include/rtb_asm.h's trampoline (and __WFI). Anything
 * pending is taken first; otherwise the clock jumps to its next event or tick boundary (every task is blocked, or the
 * idle task would not be running) and delivers it. This is where lockstep happens. */
void rtb_port_wfi(void);

/* The clock's side. rtb_port_advance moves the clock to t (never back) through every tick boundary and event on the
 * way, then takes a deferred yield if it may: the clock's points 1 and 2. The clock calls the port's three hooks
 * (rtb_clock.h) from inside it, in time order: rtb_port_tick (the exchange, then SysTick once the scheduler runs),
 * rtb_port_event (run the event, or pend its line until it is taken) and rtb_port_event_forget. */
void rtb_port_advance(uint64_t t_ns);

/* The STM32 does not run (bsp/main.c, the program being the nRF51 alone): no code runs and nothing is delivered;
 * the clock moves from event to event and boundary to boundary, the exchange at each, until the program ends. */
__attribute__((noreturn)) void rtb_port_unpowered(void);

/* The core spins and no line can be taken (a hard fault's handler, a lockup): the clock moves on from event to event
 * until the watchdog, if it runs, ends the program. */
__attribute__((noreturn)) void rtb_port_stuck(void);

/* A basic block of a counted file, which GCC calls this before (-fsanitize-coverage=trace-pc): the clock's point 3. */
void __sanitizer_cov_trace_pc(void);

/* The end of the running task's stack, if `sp` is on it, else 0 (Linux; bsp/faults.c). */
uintptr_t rtb_port_stack_end(uintptr_t sp);

/* Task switches since the scheduler started (the standalone summary and probe B1). */
uint64_t rtb_port_switches(void);

/* The vector table (bsp/vectors.c): the handler for an exception number, the chip's names resolved at link time to
 * Bitcraze's strong definitions or RTB's weak default. */
typedef void (*rtb_handler)(void);
rtb_handler rtb_vector(int exception_number);

/* Fault ends (bsp/core.c and main.c): NVIC_SystemReset, the IWDG and the bootloader end the process through
 * rtb_exchange_end (bsp/exchange.h); RTB's own failures, never the firmware's, through rtb_fatal (bsp/rtb.h). */

#endif
