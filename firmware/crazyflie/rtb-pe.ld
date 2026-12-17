/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The host link script for the static 32-bit Windows build (PE), INSERTed into MinGW ld's default script. rtb.ld explains the sections; this file differs in three ways:
 * - i686 C symbols carry a leading underscore, so each symbol is given in both spellings (probe P-A);
 * - PE section names are kept to 8 characters (.deckdrv, .deckbe, .evtrig);
 * - MinGW's default order is .text, .data, .rdata, ..., .bss, so the tables go after .rdata: [_stext, _etext] then
 *   spans code, .data (matched first by paramGetDefault), read-only data and the tables, and .bss lies after.
 * Two more facts of MinGW's toolchain (B0). GCC's -fdata-sections names a PE variable's section .data$name whether or
 * not it is zero-initialised (i386_pe_unique_section has no .bss$ prefix), so zero-initialised variables lie in .data
 * as file zeros (.data is 0x1cc84 bytes against the ELF's 0x2d88): paramGetDefault finds them in [_sdata, _edata)
 * and reads their copy in _sidata, zero, the same default the ELF's .bss branch gives. And a section with no input
 * is given no flags at all, so .sidata starts with bsp/main.c's 16-byte anchor in `.bss.rtb_sidata`. .sidata and.ccmbss are initialised (zeros) in the file; bsp/main.c writes both before Bitcraze's main.
 *
 * FreeRTOS's heap (.data$ucHeap, rtb.ld says why) gets a section of its own, at a section boundary and so at 8 bytes
 * whatever .data's sorted members before it weigh. Before .data, so its rule matches ahead of .data's own
 * `*(SORT(.data$*))`; inside [_stext, _etext] then, which only parameter addresses are looked up in. */

SECTIONS
{
  .param BLOCK(__section_alignment__) : SUBALIGN(4)
  { PROVIDE(__param_start = .); PROVIDE(_param_start = .); KEEP(*(.param)) KEEP(*(.param.*)) PROVIDE(__param_stop = .); PROVIDE(_param_stop = .); }
  .log BLOCK(__section_alignment__) : SUBALIGN(4)
  { PROVIDE(__log_start = .); PROVIDE(_log_start = .); KEEP(*(.log)) KEEP(*(.log.*)) PROVIDE(__log_stop = .); PROVIDE(_log_stop = .); }
  .deckdrv BLOCK(__section_alignment__) : SUBALIGN(4)
  { PROVIDE(__deckDriver_start = .); PROVIDE(_deckDriver_start = .); KEEP(*(.deckDriver)) KEEP(*(.deckDriver.*)) PROVIDE(__deckDriver_stop = .); PROVIDE(_deckDriver_stop = .); }
  .deckbe BLOCK(__section_alignment__) : SUBALIGN(4)
  { PROVIDE(__deckBackend_start = .); PROVIDE(_deckBackend_start = .); KEEP(*(.deckBackend)) KEEP(*(.deckBackend.*)) PROVIDE(__deckBackend_stop = .); PROVIDE(_deckBackend_stop = .); }
  .evtrig BLOCK(__section_alignment__) : SUBALIGN(4)
  { PROVIDE(__eventtrigger_start = .); PROVIDE(_eventtrigger_start = .); KEEP(*(.eventtrigger)) KEEP(*(.eventtrigger.*)) PROVIDE(__eventtrigger_stop = .); PROVIDE(_eventtrigger_stop = .); }
}
INSERT AFTER .rdata;

SECTIONS
{
  .ucHeap BLOCK(__section_alignment__) : { *(.data$ucHeap) }
}
INSERT BEFORE .data;

SECTIONS
{
  .nzds BLOCK(__section_alignment__) :
  { PROVIDE(__snzds = .); PROVIDE(_snzds = .); KEEP(*(.nzds)) KEEP(*(.nzds.*)) PROVIDE(__enzds = .); PROVIDE(_enzds = .); }
  .sidata BLOCK(__section_alignment__) :
  { PROVIDE(__sidata = .); PROVIDE(_sidata = .); KEEP(*(.bss.rtb_sidata)) . = __sidata + SIZEOF(.data);
    PROVIDE(__esidata = .); PROVIDE(_esidata = .); }
  .ccmbss BLOCK(__section_alignment__) :
  { PROVIDE(__sccmbss = .); PROVIDE(_sccmbss = .); *(.ccmbss) *(.ccmbss.*) PROVIDE(__eccmbss = .); PROVIDE(_eccmbss = .); }
}
INSERT AFTER .bss;

__stext = ADDR(.text);
_stext = ADDR(.text);
__etext = ADDR(.evtrig) + SIZEOF(.evtrig);
_etext = ADDR(.evtrig) + SIZEOF(.evtrig);
__sdata = ADDR(.data);
_sdata = ADDR(.data);
__edata = ADDR(.data) + SIZEOF(.data);
_edata = ADDR(.data) + SIZEOF(.data);
