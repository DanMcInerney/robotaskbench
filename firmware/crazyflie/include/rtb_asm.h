/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Included first in every host translation unit (-include rtb_asm.h).
 *
 * 2026.08's idle hook (system.c:412-434) ends in `__asm volatile ("wfi")` under #ifndef DEBUG. Defining DEBUG for
 * that file is not an option (it changes cfassert.h and FreeRTOSConfig.h too), so this header defines an assembler
 * macro named `wfi` for every translation unit: the instruction becomes a call to port/rtb_wfi.c's trampoline, which
 * saves every register, the flags and the x87/SSE state (the asm statement declares no clobbers), aligns the stack
 * and calls the port's rtb_port_wfi. So the real idle hook runs unchanged: watchdog reset, assert dump, then a wait
 * for the next interrupt, which is where lockstep happens. x86 has no instruction named wfi for this to hide. */
#ifndef RTB_ASM_H
#define RTB_ASM_H

/* Ubuntu's GCC defines _FORTIFY_SOURCE, whose checked memcpy ends the program where the drone's, which checks nothing,
 * writes on: a client can make one write up to 25 bytes before the trajectory memory (a write's address and length
 * wrap past 2^32 in crtpCommanderHighLevelWriteTrajectory). What those bytes land on is what the linker put there, on
 * either (declared; here another of that file's variables, its trajectory descriptions). */
#undef _FORTIFY_SOURCE

#if !defined(__ASSEMBLER__)
#define RTB_ASM_STR2(x) #x
#define RTB_ASM_STR(x) RTB_ASM_STR2(x)
__asm__(".macro wfi\n\tcall " RTB_ASM_STR(__USER_LABEL_PREFIX__) "rtb_wfi_trampoline\n.endm");
#endif

#endif
