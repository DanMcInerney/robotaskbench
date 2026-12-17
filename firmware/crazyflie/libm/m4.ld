/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * check.c on QEMU's mps2-an386 (m4.c): everything in the 4 MB SSRAM at address 0, where the vector table must be and
 * where QEMU's loader puts the ELF's segments, so .data needs no copy; the stack at its top. */

MEMORY
{
  RAM (rwx) : ORIGIN = 0x00000000, LENGTH = 4M
}

ENTRY(Reset_Handler)

SECTIONS
{
  .vectors : { KEEP(*(.vectors)) } > RAM
  .text : { *(.text .text.*) *(.rodata .rodata.*) } > RAM
  .ARM.exidx : { *(.ARM.exidx .ARM.exidx.*) } > RAM
  .data : { *(.data .data.*) } > RAM
  .bss (NOLOAD) : ALIGN(4) { _sbss = .; *(.bss .bss.*) *(COMMON) . = ALIGN(4); _ebss = .; } > RAM
  _estack = ORIGIN(RAM) + LENGTH(RAM);
}
