/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The STM32's hard fault, for a bad memory access or instruction in the firmware's own code (nvic.c's
 * HardFault_Handler). A client can cause one: 2026.08 follows offsets and lengths out of its packets that it checks
 * too little (a piecewise trajectory's offset, crtp_commander_high_level.c; a deck memory's section, deck_memory.c,
 * whose deckInfo() is then NULL). On the drone such an access either reads whatever lies at that address or raises a
 * fault, which ends in HardFault_Handler: the motors stop and the core spins until the watchdog resets it. Which of
 * the two depends on the chip's memory map and contents, which the host's are not, so, declared, here it always
 * raises the fault; and a wild access that lands in the host program's own memory reads or writes that, as the
 * drone's would its own RAM. An integer division by zero, which the Cortex-M4 answers with 0, faults here too.
 *
 * The host says it with a signal. The firmware's code is told from RTB's and the C library's by where it lies
 * (rtb.ld keeps the three apart): the code at fault is the code that raised the signal, or, when that is the C
 * library's (a memcpy, or an abort after a smashed stack) or no code at all (a call through a bad pointer), its
 * nearest caller on the task's stack. A fault in RTB's own code, or one whose caller cannot be found, keeps the
 * signal's default end: the world's `crashed`, an invalid run, never the drone's.
 *
 * A fault in the hard fault's own handler is the Cortex-M4's lockup: nothing runs until the watchdog resets it.
 *
 * Linux only. On Windows a bad access still ends the program as `crashed`. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE /* ucontext.h's REG_EIP and REG_ESP */
#endif
#include "rtb.h"
#include "rtb_port.h"

#ifdef _WIN32

void rtb_faults_install(void) {}

#else

#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <ucontext.h>

#define HARD_FAULT 3 /* its exception number: above every configurable one, so once entered no line is taken */

__attribute__((noreturn)) void HardFault_Handler(void); /* nvic.c */

/* rtb.ld */
extern const uint8_t _rtb_code_start[], _rtb_code_end[], _libc_code_start[], _libc_code_end[];
extern const uint8_t _firmware_code_start[], _firmware_code_end[];

enum code { CODE_NONE, CODE_RTB, CODE_LIBC, CODE_FIRMWARE };

static const int SIGNALS[] = {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGABRT};
static uint8_t signal_stack[64 * 1024] __attribute__((aligned(16)));
static uint8_t fault_stack[64 * 1024] __attribute__((aligned(16))); /* the task's own may be what overflowed */
static int faulted;

static enum code code_at(uintptr_t a)
{
    if (a >= (uintptr_t)_rtb_code_start && a < (uintptr_t)_rtb_code_end)
        return CODE_RTB;
    if (a >= (uintptr_t)_libc_code_start && a < (uintptr_t)_libc_code_end)
        return CODE_LIBC;
    if (a >= (uintptr_t)_firmware_code_start && a < (uintptr_t)_firmware_code_end)
        return CODE_FIRMWARE;
    return CODE_NONE;
}

/* 1 if `a` is a call's return address: an x86 call ends there, E8 with its 4-byte offset, or FF /2, 2 to 7 bytes long.
 * (A code pointer saved on the stack rarely follows one.) */
static int after_call(uintptr_t a)
{
    const uint8_t *p = (const uint8_t *)a;
    if (p[-5] == 0xE8)
        return 1;
    for (int n = 2; n <= 7; n++)
        if (p[-n] == 0xFF && (p[1 - n] & 0x38) == 0x10)
            return 1;
    return 0;
}

static enum code code_at_fault(uintptr_t pc, uintptr_t sp)
{
    enum code code = code_at(pc);
    uintptr_t end = rtb_port_stack_end(sp); /* 0 on neither stack: the search below finds no caller */
    if (sp >= (uintptr_t)fault_stack && sp < (uintptr_t)fault_stack + sizeof(fault_stack))
        end = (uintptr_t)fault_stack + sizeof(fault_stack);
    for (uintptr_t at = sp & ~(uintptr_t)3; (code == CODE_NONE || code == CODE_LIBC) && at < end; at += 4) {
        uintptr_t word = *(const uintptr_t *)at;
        if (code_at(word) != CODE_NONE && after_call(word))
            code = code_at(word);
    }
    return code;
}

__attribute__((noreturn)) static void hard_fault(void)
{
    rtb_isr_enter(HARD_FAULT);
    HardFault_Handler();
}

static void on_signal(int number, siginfo_t *info, void *context)
{
    (void)info;
    greg_t *regs = ((ucontext_t *)context)->uc_mcontext.gregs;
    uintptr_t pc = (uintptr_t)regs[REG_EIP];
    if (code_at_fault(pc, (uintptr_t)regs[REG_ESP]) != CODE_FIRMWARE) {
        signal(number, SIG_DFL); /* the instruction runs again, or abort raises again, and ends the program */
        return;
    }
    rtb_log("%s: signal %d in the firmware's code, at 0x%08x", faulted ? "lockup" : "hard fault", number, (unsigned)pc);
    regs[REG_EIP] = (greg_t)(uintptr_t)(faulted ? rtb_port_stuck : hard_fault);
    regs[REG_ESP] = (greg_t)(uintptr_t)(fault_stack + sizeof(fault_stack) - 20); /* 16-byte aligned as after a call */
    faulted = 1;
}

void rtb_faults_install(void)
{
    stack_t stack = {.ss_sp = signal_stack, .ss_size = sizeof(signal_stack)};
    struct sigaction action = {.sa_sigaction = on_signal, .sa_flags = SA_SIGINFO | SA_ONSTACK};
    int failed = sigaltstack(&stack, NULL);
    for (size_t i = 0; i < sizeof(SIGNALS) / sizeof(SIGNALS[0]); i++)
        failed |= sigaction(SIGNALS[i], &action, NULL);
    if (failed)
        rtb_fatal("faults: the signal handlers did not install");
}

#endif
