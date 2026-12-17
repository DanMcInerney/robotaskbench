/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * What newlib's headers declare and glibc's do not, where kept code relies on it. The host build forces this file into every compile after abi/stdint.h.
 *
 * utoa: newlib's <stdlib.h> declares `char *utoa(unsigned, char *, int)` (2.4.0, outside __STRICT_ANSI__) and the
 * core's WString.cpp calls it with no declaration of its own; the board links the core's definition (itoa.c, whose
 * own itoa.h leaves utoa's declaration commented out). C++ only: itoa.c defines it with an `unsigned long` value, the
 * same width, and C would call the two declarations a conflict. */
#ifndef RTB_ABI_NEWLIB_H
#define RTB_ABI_NEWLIB_H

#ifdef __cplusplus
extern "C" char *utoa(unsigned, char *, int);
#endif

#endif
