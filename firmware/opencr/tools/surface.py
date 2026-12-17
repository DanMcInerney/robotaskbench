"""The surface RTB provides the Burger's firmware: what ROBOTIS's kept objects
leave undefined once only what the board reaches is kept.

    python3 surface.py HOST_OUT > surface.json

HOST_OUT is hostbuild.py's output (its report.json names the objects). The kept objects alone, without RTB's files or
the files RTB replaces, are linked as the board links (--gc-sections), with these roots: `main`; every exception
handler kept code defines (the vector table names them); and every HAL callback and MSP hook kept code defines (ST's
HAL calls them, so RTB's does). Whatever is still undefined is RTB's to provide, by owner (OWNERS, first match). An
unresolved symbol nothing defines is reported, not hidden: the link ignores it only to measure."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

OWNERS = [
    ("ST HAL", r"^HAL_"),
    ("USB device stack and CDC interface", r"^(USBD_|VCP_Desc$|CDC_Itf_|usb_cdc_)"),
    ("CMSIS", r"^(__DSB|__ISB|__DMB|__disable_irq|__enable_irq|__get_PRIMASK|__set_PRIMASK|__NOP|__WFI|"
              r"SystemCoreClock)$"),
    ("RTB's replacements (fileset.py)", r"^(drv_micros|drv_micros_init|SystemClock_Config|TimHandle)$"),
    ("libm", r"^(a?sinf?|a?cosf?|a?tanf?|atan2f?|powf?|sqrtf?|expf?|logf?|log10f?|roundf?|lroundf?|floorf?|ceilf?|"
             r"fabsf?|fmodf?)$"),
    ("libc and the C++ runtime", r"^(mem|str|malloc|free|realloc|calloc|abort|exit|__cxa_|__dso_handle$|_Zn|_Zd|"
                                 r"__gxx_|snprintf$|sprintf$|vsnprintf$|printf$|puts$|putchar$|atoi$|atof$)"),
]
ROOTS = re.compile(r"^(main|\w+_Handler|\w+_IRQHandler|HAL_\w+Callback|HAL_\w+_Msp(De)?Init)$")


def nm(*args: str) -> list[list[str]]:
    out = subprocess.run(["nm", *args], capture_output=True, text=True, check=True).stdout
    return [line.split() for line in out.splitlines() if line.strip()]


def owner(sym: str) -> str:
    for name, pattern in OWNERS:
        if re.search(pattern, sym):
            return name
    return "other"


def measure(out: Path) -> dict:
    report = json.loads((out / "report.json").read_text())
    objs = [o["object"] for o in report["objects"] if o["kind"] == "kept"]
    defined = {f[2] for o in objs for f in nm("--defined-only", o) if len(f) == 3 and f[1] in "TtWDdBbRrV"}
    roots = sorted(s for s in defined if ROOTS.match(s))
    elf, dso = out / "surface.elf", out / "surface-dso.o"
    # ld will not leave a hidden symbol undefined, and the C++ runtime's __dso_handle is one: define it
    (out / "surface-dso.c").write_text("void *__dso_handle = 0;\n")
    subprocess.run(["gcc", "-m32", "-c", "-o", str(dso), str(out / "surface-dso.c")], check=True)
    subprocess.run(["ld", "-m", "elf_i386", "--gc-sections", "-e", "main", "--unresolved-symbols=ignore-all", "-o",
                    str(elf), str(dso), *[a for r in roots for a in ("-u", r)], *objs], check=True)
    undefined = sorted({f[1] for f in nm("-u", str(elf)) if len(f) == 2})
    by_owner: dict[str, list[str]] = {}
    for s in undefined:
        by_owner.setdefault(owner(s), []).append(s)
    return {"roots": roots, "count": len(undefined), "by_owner": by_owner}


if __name__ == "__main__":
    print(json.dumps(measure(Path(sys.argv[1])), indent=1))
