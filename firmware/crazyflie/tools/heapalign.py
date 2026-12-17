"""FreeRTOS's heap at the drone's alignment in every host build (build.sh step 3).

    python3 heapalign.py ARM_ELF HOST...   # exit 1 unless ucHeap % 8 in each HOST is the ARM build's

heap_4.c keeps the heap in `static uint8_t ucHeap[configTOTAL_HEAP_SIZE]` (vendor/FreeRTOS/portable/MemMang/heap_4.c:64)
and uses it from its first 8-byte boundary (portBYTE_ALIGNMENT) to the last one before its end (prvHeapInit,
heap_4.c:334-379). So at 4 mod 8 the 30,000-byte heap has 8 bytes less than at 0 mod 8: the boot's "Free heap" line
(system.c:328) and every block's address differ from the drone's. Nothing in C aligns a uint8_t array; the ARM link
happens to put it at 0 mod 8, and rtb.ld and rtb-pe.ld align it in the host links. This check makes either drifting
fail the build. The address is the symbol's, read with toc.py's ELF and PE readers.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toc  # noqa: E402

ALIGNMENT = 8  # portBYTE_ALIGNMENT: FreeRTOS's GCC/ARM_CM4F portmacro.h


def heap(path: str) -> int:
    try:
        return toc.load(path).symbol("ucHeap")
    except KeyError:
        sys.exit(f"heapalign: {path} has no ucHeap symbol")


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit("usage: heapalign.py ARM_ELF HOST...")
    arm, *hosts = sys.argv[1:]
    want = heap(arm) % ALIGNMENT
    lines = [f"{Path(arm).name}: ucHeap at 0x{heap(arm):08x}, {want} mod {ALIGNMENT}"]
    wrong = []
    for h in hosts:
        at = heap(h)
        lines.append(f"{Path(h).name}: ucHeap at 0x{at:08x}, {at % ALIGNMENT} mod {ALIGNMENT}")
        if at % ALIGNMENT != want:
            wrong.append(h)
    print("; ".join(lines))
    if wrong:
        sys.exit(f"heapalign: FreeRTOS's heap is not at the ARM build's alignment ({want} mod {ALIGNMENT}) in "
                 f"{', '.join(wrong)}")


if __name__ == "__main__":
    main()
