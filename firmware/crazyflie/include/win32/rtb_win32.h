/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Forced into every Bitcraze object of the Windows host build (tools/hostbuild.py): what kept code takes from
 * newlib's C library and the MinGW-w64 runtime lacks. B0 lists each use.
 * - bzero: newlib's <string.h> declares it (through <strings.h>), as glibc's does; crtpservice.c:88,
 *   pptraj_compressed.c:250 and ws2812_cf2.c:193 call it with only <string.h> included. */
#ifndef RTB_WIN32_H
#define RTB_WIN32_H

#include <stddef.h>
#include <string.h>

static inline void bzero(void *s, size_t n) { memset(s, 0, n); }

#endif
