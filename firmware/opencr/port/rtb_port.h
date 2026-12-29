/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The OpenCR's lockstep port: the program frame, the simulated clock's moving points, the poll collapse, the
 * Cortex-M7's interrupt model and the board's memory (research/2026-11-02/turtlebot3.md §3.3). Owned by port/ (PR
 * T4a); its models are port/hal*.c, its records bsp/exchange.h.
 *
 * Execution model: one thread, ROBOTIS's main() as the program's own, no RTOS. Simulated interrupts are plain calls
 * the port makes at its delivery points; a handler runs to completion, nested inside whatever it preempts, as the
 * core's exception entry would run it. The one signal is SIGSEGV, for ITCM RAM at address 0 (port/itcm.c).
 *
 * The clock (firmware/common/rtb_clock.h) moves only at these points:
 * 1. A clock read: HAL_GetTick (millis) and drv_micros (micros) call rtb_port_read_clock, which charges
 *    RTB_CLOCK_READ_NS. After RTB_POLL_READS reads in a row with no I/O in between, the next read jumps the clock to
 *    the next event or tick boundary, at most RTB_POLL_CAP_NS ahead (poll collapse avoids busy-wait spin). I/O is: a byte moved, a pin changed or a peripheral register written, and every event and
 *    tick boundary; reads are not (a pin, an ADC result, a backup register, an empty USB FIFO). Events are never
 *    skipped: a jump stops at the next one.
 * 2. A transfer the firmware waits for without reading a clock, which moves the clock by its wire time inside the
 *    call, as the board's CPU only spins over it: a UART transmission (port/hal_uart.c; USART3's goes to the world
 *    as a WAIT at its end, stamped with its start) and a polled SPI transfer (port/hal_spi.c, the IMU's).
 * 3. A flash erase or program (port/hal.c): the CPU stalls on the flash's busy flag with interrupts masked, as
 *    the board's does when code runs from the bank being written (times assumed).
 * 4. A delay the firmware times by the clock: HAL_Delay, which polls HAL_GetTick as ST's does.
 * Computation takes no simulated time otherwise (declared departure). A loop that spins
 * on anything else, reading no clock, freezes simulated time, and the world's wall guard ends the run as `hung`.
 *
 * Delivery points, the only places an interrupt runs:
 * - a tick boundary (after the exchange with the world) and every event as it falls due, wherever the clock moves;
 * - a model raising a line and calling rtb_irq_deliver;
 * - __enable_irq / __set_PRIMASK(0), HAL_NVIC_EnableIRQ on a pending line, and the end of a handler.
 * Which runs is the Cortex-M7's rule: a pending, enabled line is taken when PRIMASK is clear and its group priority
 * (after NVIC_SetPriorityGrouping's split, 4 bits on the STM32F7) is higher (numerically lower) than the running
 * exception's; several go highest priority first, then lowest exception number. Every event of the clock is the
 * models' (RTB_EVENT_NO_IRQ): a peripheral's state changes at its time whatever the masks, and the model raises its
 * line, as the peripheral's flag would. */
#ifndef RTB_PORT_H
#define RTB_PORT_H

#include <stdint.h>

#include "rtb_clock.h"

#define RTB_CLOCK_READ_NS 250ull     /* a millis() or micros() read (assumed: a few dozen instructions at 216 MHz) */
#define RTB_POLL_READS 16u           /* reads in a row with no I/O before the clock jumps (engineering constant, T4) */
#define RTB_POLL_CAP_NS 100000ull    /* the longest jump (engineering constant, T4) */

#define RTB_IRQ_LINES 98             /* the STM32F746's NVIC lines, 0..97 (stm32f746xx.h's IRQn_Type) */
#define RTB_SYSTICK_IRQN (-1)        /* SysTick_IRQn: exception 15 */

/* The clock's points (above). rtb_port_read_clock returns the clock after the read. */
rtb_ns rtb_port_read_clock(void);
void rtb_port_io(void); /* I/O (above): the poll run starts again */
void rtb_port_advance(rtb_ns t);

/* The NVIC, PRIMASK and the running exception (port/core.c). Lines are IRQn_Type: 0..97, SysTick -1. */
void rtb_irq_raise(int irqn);
void rtb_irq_enable_line(int irqn);
void rtb_irq_disable_line(int irqn);
void rtb_irq_set_priority(int irqn, uint32_t preempt, uint32_t sub);
void rtb_irq_set_grouping(uint32_t grouping); /* NVIC_PRIORITYGROUP_0..4: AIRCR.PRIGROUP's value */
void rtb_irq_deliver(void);

/* The vector table (port/vectors.c): an exception's handler by the chip's name, ROBOTIS's strong definition or RTB's
 * default (which ends the program: an interrupt nothing on the board handles). */
typedef void (*rtb_handler)(void);
rtb_handler rtb_vector(int irqn);

/* The RCC model (port/hal.c): the clock tree SystemClock_Config sets */
void rtb_rcc_set(uint32_t sysclk_hz, uint32_t ahb_div, uint32_t apb1_div, uint32_t apb2_div);
uint32_t rtb_rcc_pclk1(void);
uint32_t rtb_rcc_pclk2(void);

/* The board's memory, mapped at the STM32F746's addresses (port/boot.c), so that ST's register structs and ROBOTIS's
 * flash reads land where they do on the board: the flash (erased), the peripheral buses kept code reads registers on
 * (the DMA streams' NDTR, the RTC, the RCC, the GPIO ports), and the Cortex-M7's system control space (core_cm7.h's
 * inline cache maintenance writes SCB). */
#define RTB_FLASH_BASE 0x08000000u
#define RTB_FLASH_SIZE 0x00100000u /* 1 MB, the STM32F746ZG's */
#define RTB_APB_AHB1_BASE 0x40000000u
#define RTB_APB_AHB1_SIZE 0x00080000u
#define RTB_AHB2_BASE 0x50000000u
#define RTB_AHB2_SIZE 0x00061000u
#define RTB_SCS_BASE 0xE000E000u
#define RTB_SCS_SIZE 0x00001000u

/* The Cortex-M7's ITCM RAM at 0x00000000, which Linux cannot map (port/itcm.c): every access is a SIGSEGV the
 * handler performs on the model */
#define RTB_ITCM_SIZE 0x00004000u /* 16 KB */
void rtb_itcm_install(void);
uint32_t rtb_itcm_accesses(void);

/* Logging and the program's prefix (port/boot.c) */
__attribute__((format(printf, 1, 2))) void rtb_log(const char *fmt, ...);

#endif
