"""The surface RTB's headers and stdperiph.c must cover, from the ARM reference build (probe B0; re-run on a re-pin).

    python3 surface.py BUILD_DIR OBJECTS_JSON [--nm arm-none-eabi-nm] > surface.json

- headers: the ST and CMSIS-core headers kept code includes by name (RTB's include/ must provide each);
- identifiers: names defined in ST's and CMSIS's headers that kept code (its sources and Bitcraze's headers it reads)
  uses, by defining header;
- symbols: link-level symbols kept objects need that only left-out objects define, with the object defining each;
- registers: kept source lines that reach a peripheral or core register directly (`PERIPH->FIELD`)."""

import argparse
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

from fileset import disposition

ST_DIRS = ("src/lib/CMSIS/STM32F4xx/", "src/lib/STM32F4xx_StdPeriph_Driver/", "src/lib/STM32_USB_Device_Library/",
           "src/lib/STM32_USB_OTG_Driver/", "vendor/CMSIS/CMSIS/Core/Include/",
           "vendor/FreeRTOS/portable/GCC/ARM_CM4F/")
ST_FILES = ("src/config/stm32f4xx_conf.h",)
COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
IDENT = re.compile(r"\b[A-Za-z_]\w*\b")
PERIPHS = ("ADC1", "ADC2", "ADC3", "ADC", "CRC", "DBGMCU", "DMA1", "DMA2", "DMA1_Stream\\d", "DMA2_Stream\\d", "EXTI",
           "FLASH", "GPIO[A-I]", "I2C[1-3]", "IWDG", "PWR", "RCC", "RTC", "SDIO", "SPI[1-3]", "SYSCFG", "TIM\\d+",
           "USART[1-36]", "UART[45]", "WWDG", "SCB", "CoreDebug", "NVIC", "SysTick", "ITM", "DWT", "TPI", "FPU",
           "MPU", "USB_OTG_FS", "USB_OTG_HS")
REG = re.compile(r"\b(" + "|".join(PERIPHS) + r")\s*->\s*(\w+)")


def rel(build: Path, p: str) -> str:
    """A path from a .cmd file (relative to BUILD_DIR, or absolute) as relative to the checkout, or '' if outside."""
    p = p.strip()
    if not p or "$(" in p or ":" in p:
        return ""
    if p.startswith("/"):
        return ""  # the toolchain's own headers
    q = (build / p).resolve()
    try:
        return str(q.relative_to(build.parent.resolve())).replace("\\", "/")
    except ValueError:
        return ""


def deps(build: Path, obj: str) -> list[str]:
    text = (build / Path(obj).parent / f".{Path(obj).name}.cmd").read_text()
    m = re.search(r"^deps_\S+ := \\\n(.*?)(?:\n\n|\Z)", text, re.M | re.S)
    if not m:
        return []
    out = []
    for line in m.group(1).splitlines():
        r = rel(build, line.rstrip(" \\"))
        if r:
            out.append(r)
    return out


def is_st(p: str) -> bool:
    return p.startswith(ST_DIRS) or p in ST_FILES


def defined_names(text: str) -> set[str]:
    """Names a C header defines: macros, typedefs, enum constants, functions, struct tags."""
    text = COMMENT.sub(" ", text)
    names = set(re.findall(r"^\s*#\s*define\s+(\w+)", text, re.M))
    names |= set(re.findall(r"}\s*(\w+)\s*;", text))  # typedef struct {...} NAME;
    names |= set(re.findall(r"typedef\s+[^;{}]*?\b(\w+)\s*;", text))
    names |= set(re.findall(r"typedef\s+[^;{}]*?\(\s*\*\s*(\w+)\s*\)", text))
    for body in re.findall(r"enum\s*\w*\s*{([^}]*)}", text):
        names |= set(re.findall(r"(?:^|,)\s*(\w+)", body))
    names |= set(re.findall(r"\b(\w+)\s*\([^;{)]*\)\s*[;{]", text))
    names -= {"if", "while", "for", "switch", "return", "sizeof", "defined"}
    return names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("build", type=Path)
    ap.add_argument("objects", type=Path)
    ap.add_argument("--nm", default="arm-none-eabi-nm")
    a = ap.parse_args()
    build = a.build.resolve()
    root = build.parent
    objs = json.loads(a.objects.read_text())
    kept, gone = [], []
    for o in objs:
        src = rel(build, o["src"])
        (kept if disposition(src)[0] == "kept" else gone).append((o, src))

    # headers and identifiers
    st_used: dict[str, set[str]] = defaultdict(set)  # ST header -> kept objects reading it
    read: set[str] = set()  # kept sources and the non-ST headers they read
    for o, src in kept:
        read.add(src)
        for d in deps(build, o["obj"]):
            (st_used[d].add(src) if is_st(d) else read.add(d))
    tokens: dict[str, set[str]] = defaultdict(set)  # identifier -> files using it
    includes: dict[str, set[str]] = defaultdict(set)  # ST header name -> files including it by name
    st_names = {Path(h).name for h in st_used}
    for f in sorted(read):
        text = (root / f).read_text(errors="replace")
        for inc in re.findall(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', text, re.M):
            if Path(inc).name in st_names:
                includes[Path(inc).name].add(f)
        body = re.sub(r"^\s*#\s*include.*$", " ", COMMENT.sub(" ", text), flags=re.M)
        for t in set(IDENT.findall(body)):
            tokens[t].add(f)
    by_header: dict[str, list[str]] = {}
    for h in sorted(st_used):
        names = defined_names((root / h).read_text(errors="replace"))
        used = sorted(n for n in names if n in tokens)
        if used:
            by_header[h] = used

    # link-level symbols
    def nm(args, files):
        out = subprocess.run([a.nm, *args, *files], capture_output=True, text=True, cwd=build).stdout
        return out

    def symbols(files, flag):
        res = defaultdict(set)
        cur = None
        for line in nm([flag], files).splitlines():
            if line.endswith(":") and not line.startswith(" "):
                cur = line[:-1]
                continue
            parts = line.split()
            if parts:
                res[parts[-1]].add(cur)
        return res

    kept_o = [o["obj"] for o, _ in kept]
    gone_o = [o["obj"] for o, _ in gone]
    need = symbols(kept_o, "-u")
    have = symbols(kept_o, "--defined-only")
    other = symbols(gone_o, "--defined-only")
    syms = {}
    for s in sorted(need):
        if s in have:
            continue
        syms[s] = {"defined_by": sorted(other.get(s, [])) or ["(toolchain library)"], "used_by": sorted(need[s])}

    # direct register accesses in kept sources
    regs = []
    for o, src in kept:
        text = COMMENT.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), (root / src).read_text(errors="replace"))
        for i, line in enumerate(text.splitlines(), 1):
            for m in REG.finditer(line):
                regs.append({"file": src, "line": i, "access": f"{m.group(1)}->{m.group(2)}"})

    json.dump({"objects": {"kept": len(kept), "replaced_or_left_out": [s for _, s in gone]},
               "headers": {h: sorted(includes.get(Path(h).name, [])) for h in sorted(st_used)},
               "identifiers": by_header, "symbols": syms, "registers": regs}, __import__("sys").stdout, indent=1)


if __name__ == "__main__":
    main()
