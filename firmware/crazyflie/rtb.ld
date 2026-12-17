/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The host link script for the static 32-bit Linux build (ELF), INSERTed into ld's default script. rtb-pe.ld is the Windows build's.
 *
 * Tables: .param, .log, .deckDriver, .deckBackend and .eventtrigger, each with _start/_stop symbols, as 2026.08's
 * tools/make/F405/linker/sections_FLASH.ld:51-78 collects them. SUBALIGN(4) divides every entry size (the 12- and
 * 20-byte entries; SUBALIGN(8) would leave gaps, probe P-A), and the objects are compiled with -malign-data=abi.
 *
 * paramGetDefault (param_logic.c:94-116) sorts a parameter's address: [_sdata, _edata] reads its initial value at
 * _sidata plus the offset; [_stext, _etext] reads the variable itself; anything else is 0. So:
 * - _sdata/_edata span .data; _sidata is a block of .data's size after .bss, which bsp/main.c fills with .data's
 *   initial image before Bitcraze's main;
 * - _stext/_etext span code, read-only data and the tables, as the ARM script's do (sections_FLASH.ld:35-81). On
 *   ELF the tables come just before .data, so the span also covers the relro sections between .rodata and them;
 *   .data and .bss lie after _etext. The tables test asserts both.
 * Also: .nzds (cfassert's snapshot, kept across a reset through the exchange's persist area) and .ccmbss (zeroed).
 *
 * FreeRTOS's heap, heap_4.c's `static uint8_t ucHeap[]` (.bss.ucHeap), in .ucHeap at 8 bytes, as the drone's lies:
 * heap_4 uses it from its first 8-byte boundary, so at 4 mod 8 the heap has 8 bytes less (tools/heapalign.py, which
 * checks every build against the ARM one). Before .bss, so its rule matches ahead of .bss's own `*(.bss.*)`. */

/* Whose code is whose, for bsp/faults.c: RTB's in .rtb_code, the C library's in .libc_code, and the firmware's, with
 * newlib's libm, in .text. RTB's is its added objects' (obj/rtb/..., hostbuild.py's names) and, in Bitcraze's partial
 * links (built-in.o), its replacements', which are the only ones with a plain .text (tools/fileset.py, ONE_TEXT). */
SECTIONS
{
  .rtb_code :
  {
    _rtb_code_start = .;
    *rtb/crazyflie/*.o(.text .text.*)
    *rtb/common/*.o(.text .text.*)
    *built-in.o(.text .text.unlikely)
    _rtb_code_end = .;
  }
  .libc_code : { _libc_code_start = .; *libc.a:(.text .text.*) _libc_code_end = .; }
}
INSERT BEFORE .text;

SECTIONS
{
  .RamFunc : { *(.RamFunc) *(.RamFunc.*) }
}
INSERT AFTER .text;

_firmware_code_start = ADDR(.text);
_firmware_code_end = ADDR(.text) + SIZEOF(.text);
ASSERT(_rtb_code_end > _rtb_code_start && _libc_code_end > _libc_code_start, "rtb.ld: RTB's or libc's code not found")

SECTIONS
{
  .param : ALIGN(4) SUBALIGN(4) { _param_start = .; KEEP(*(.param)) KEEP(*(.param.*)) _param_stop = .; }
  .log : ALIGN(4) SUBALIGN(4) { _log_start = .; KEEP(*(.log)) KEEP(*(.log.*)) _log_stop = .; }
  .deckDriver : ALIGN(4) SUBALIGN(4) { _deckDriver_start = .; KEEP(*(.deckDriver)) KEEP(*(.deckDriver.*)) _deckDriver_stop = .; }
  .deckBackend : ALIGN(4) SUBALIGN(4) { _deckBackend_start = .; KEEP(*(.deckBackend)) KEEP(*(.deckBackend.*)) _deckBackend_stop = .; }
  .eventtrigger : ALIGN(4) SUBALIGN(4) { _eventtrigger_start = .; KEEP(*(.eventtrigger)) KEEP(*(.eventtrigger.*)) _eventtrigger_stop = .; }
  .nzds : ALIGN(8) { _snzds = .; KEEP(*(.nzds)) KEEP(*(.nzds.*)) _enzds = .; }
}
INSERT BEFORE .data;

SECTIONS
{
  .ucHeap (NOLOAD) : ALIGN(8) { *(.bss.ucHeap) }
}
INSERT BEFORE .bss;

SECTIONS
{
  .ccmbss (NOLOAD) : ALIGN(16) { _sccmbss = .; *(.ccmbss) *(.ccmbss.*) _eccmbss = .; }
  .rtb_sidata (NOLOAD) : ALIGN(16) { _sidata = .; . = . + SIZEOF(.data); _esidata = .; }
}
INSERT AFTER .bss;

/* ld's default script sets _edata after .data (and .data1, empty here), and PROVIDEs _etext after .text */
_stext = ADDR(.text);
_etext = ADDR(.eventtrigger) + SIZEOF(.eventtrigger);
_sdata = ADDR(.data);
