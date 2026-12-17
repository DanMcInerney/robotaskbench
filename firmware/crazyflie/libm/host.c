/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The host programs' side of newlib's libm (tools/libm.py links this file into libnewlibm.a beside newlib's objects). Compiled against the host's own headers, not newlib's, and
 * without the FMA flags newlib's objects take.
 *
 * - __errno: newlib's wrappers (wf_acos.c and the others) set errno through it; on the drone it is newlib's libc's,
 *   here it is the host C library's errno. Nothing in the firmware reads errno after a math call (it is compiled with
 *   -fno-math-errno), so this only keeps the wrappers' code as newlib wrote it.
 * - The CPU check: the drone's libm fuses multiply-adds (FPv4's VFMA), so the hosts' copy is compiled with FMA3
 *   (tools/libm.py) to give the same bits. A CPU without FMA3, or an OS that does not save AVX state, would end the
 *   program on an illegal instruction at the first fused operation; this check says so at start instead, before
 *   main, as an RTB-side failure (common/rtb_fatal.h's RTB_EXIT_FATAL, the world's `crashed`). */

#include <cpuid.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>

#include "rtb_fatal.h"

int *__errno(void)
{
    return &errno;
}

int rtb_newlib_host_checked;

static int fma3_usable(void)
{
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return 0;
    if (!(c & bit_FMA) || !(c & bit_AVX) || !(c & bit_OSXSAVE)) return 0;
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (lo & 6) == 6; /* the OS saves SSE and AVX state */
}

__attribute__((constructor)) static void rtb_newlib_host_check(void)
{
    if (!fma3_usable()) {
        /* rtb_fatal's message and exit (bsp/main.c), written here because libm-check links this file without
         * bsp/main.c */
        fputs("cf2-rtb: fatal: this CPU has no usable FMA3: the firmware's libm is the drone's newlib, which fuses "
              "multiply-adds, and RTB's host build of it needs x86 FMA3 to give the same bits\n",
              stderr);
        fflush(stderr);
        exit(RTB_EXIT_FATAL);
    }
    rtb_newlib_host_checked = 1;
}
