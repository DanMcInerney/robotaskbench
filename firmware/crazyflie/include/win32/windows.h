/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Not Windows' windows.h: on the Windows host build only, Bitcraze's objects see this file first. FatFS's ff.h
 * (src/lib/FatFS/ff.h:37-41) takes its integer types from <windows.h> when _WIN32 is defined, as a Windows
 * development build of FatFS; the drone's build takes ff.h's C99 branch (ff.h:42-50). This file gives ff.h exactly
 * the C99 branch's types, so FatFS and its users (ff.c, ffunicode.c, fatfs_sd.c, usddeck.c: the micro-SD deck)
 * compile as on the drone, without Windows' headers (whose `select` clashes with fatfs_sd.c's). Nothing else in kept
 * code includes <windows.h>; RTB's own files (bsp/) include the real one. B0 found the clash. */
#ifndef RTB_WIN32_WINDOWS_H_SHIM
#define RTB_WIN32_WINDOWS_H_SHIM

#include <stdint.h>

typedef unsigned int UINT;
typedef unsigned char BYTE;
typedef uint16_t WORD;
typedef uint32_t DWORD;
typedef WORD WCHAR;

#endif
