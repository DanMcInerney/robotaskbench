"""The firmware's tables, read from a built binary: parameters, logs, deck drivers, deck discovery backends and event
triggers.

    python3 toc.py BINARY [--build arm|linux|windows] > toc.json
    python3 toc.py --equal A.json B.json [C.json ...]   # exit 1, naming the first difference, unless all are equal
    python3 toc.py --adds GROUP DRIVER A.json B.json      # exit 1 unless B is A plus GROUP's variables and DRIVER

BINARY is the ARM reference build's cf2.elf, the Linux host build's cf2-rtb (ELF32) or the Windows host build's
cf2-rtb.exe (PE32). Python's standard library only. Each table is found by its linker symbols (_param_start ..
_param_stop and so on: Bitcraze's sections_FLASH.ld puts them inside .text, rtb.ld and rtb-pe.ld in sections of
their own) and read entry by entry with the ILP32 layouts every one of the three builds shares (layoutparity.py):

- param: struct param_s {uint8 type, extended_type; char *name; void *address, *callback, *getter} (20 bytes);
- log: struct log_s {uint8 type; char *name; void *address} (12 bytes);
- deckDriver and deckBackend: pointers to struct deck_driver {uint8 vid, pid; char *name; ...} and to
  DeckDiscoveryBackend_t {char *name; ...};
- eventtrigger: eventtrigger {char *name; eventtriggerPayloadDesc *payloadDesc; uint8 numPayloadVariables; ...}
  (20 bytes), each payload description {enum (one byte) type; char *name} (8 bytes).

A variable's `id` is its index among the table's non-group entries, the id CRTP carries (param_logic.c's
variableGetIndex, log.c's). `crc` is the TOC CRC cflib caches the table under, chained as param_logic.c:237-261 and
log.c:187-210 chain it (CRC-32 of the last CRC, the type byte and the name). A parameter's `default` is the value
paramGetDefault reports, from the binary's initial image, in hex: the variable's bytes in .data's load image or in
[_stext, _etext] (constants), else zeros (.bss, and addresses outside the image such as the flash-size register);
null where a default getter supplies it. Everything but `build` must be equal
across the three builds.

`--adds` compares two builds of one release, the second with an out-of-tree driver (the launcher deck's, build.sh):
leaving out of the second the parameter and log group GROUP and the deck driver DRIVER, which the first must not
have, gives the first, every other entry's id, type and default included. The CRCs, which chain every entry, are not
compared."""

import argparse
import json
import struct
import sys
import zlib

PARAM_GROUP, PARAM_START, PARAM_EXTENDED = 0x80, 0x01, 0x10
LOG_GROUP, LOG_START = 0x80, 0x01
SHT_NOBITS, SHT_SYMTAB, SHF_ALLOC, SHF_TLS = 8, 2, 2, 0x400


class Elf32:
    def __init__(self, data: bytes):
        self.data = data
        shoff, = struct.unpack_from("<I", data, 0x20)
        shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x2E)
        secs = [struct.unpack_from("<IIIIIIIIII", data, shoff + i * shentsize) for i in range(shnum)]
        self.sections = [{"type": s[1], "flags": s[2], "addr": s[3], "offset": s[4], "size": s[5], "link": s[6]}
                         for s in secs]
        self.symbols = {}
        for s in self.sections:
            if s["type"] != SHT_SYMTAB:
                continue
            strtab = self.sections[s["link"]]
            for off in range(s["offset"], s["offset"] + s["size"], 16):
                name, value, _size, info, _other, shndx = struct.unpack_from("<IIIBBH", data, off)
                if name and shndx:
                    n = data[strtab["offset"] + name:data.index(b"\0", strtab["offset"] + name)].decode()
                    self.symbols.setdefault(n, value)

    def read(self, va: int, n: int) -> bytes:
        """From the section holding va: file bytes, or zeros for .bss (never .tbss, which overlaps what follows)"""
        holding = [s for s in self.sections if s["flags"] & SHF_ALLOC and not s["flags"] & SHF_TLS
                   and s["addr"] <= va and va + n <= s["addr"] + s["size"]]
        for s in sorted(holding, key=lambda s: s["type"] == SHT_NOBITS):
            if s["type"] == SHT_NOBITS:
                return bytes(n)
            o = s["offset"] + va - s["addr"]
            return self.data[o:o + n]
        raise ValueError(f"0x{va:08x} (+{n}) is in no section")

    def symbol(self, name: str) -> int:
        return self.symbols[name]


class Pe32:
    def __init__(self, data: bytes):
        self.data = data
        pe, = struct.unpack_from("<I", data, 0x3C)
        if data[pe:pe + 4] != b"PE\0\0":
            raise ValueError("not a PE file")
        nsec, _ts, symptr, nsym, optsize = struct.unpack_from("<HIIIH", data, pe + 6)
        opt = pe + 24
        if struct.unpack_from("<H", data, opt)[0] != 0x10B:
            raise ValueError("not PE32")
        self.base, = struct.unpack_from("<I", data, opt + 28)
        self.sections = []
        for i in range(nsec):
            vsize, rva, rawsize, rawptr = struct.unpack_from("<IIII", data, opt + optsize + i * 40 + 8)
            self.sections.append({"rva": rva, "vsize": vsize, "rawsize": rawsize, "rawptr": rawptr})
        strtab = symptr + nsym * 18
        self.symbols = {}
        i = 0
        while i < nsym:
            off = symptr + i * 18
            raw, value, secno, _type, _cls, naux = struct.unpack_from("<8sIhHBB", data, off)
            if raw[:4] == b"\0\0\0\0":
                p = strtab + struct.unpack_from("<I", raw, 4)[0]
                name = data[p:data.index(b"\0", p)].decode()
            else:
                name = raw.rstrip(b"\0").decode()
            if secno > 0:
                self.symbols.setdefault(name, self.base + self.sections[secno - 1]["rva"] + value)
            i += 1 + naux

    def read(self, va: int, n: int) -> bytes:
        rva = va - self.base
        for s in self.sections:
            if s["rva"] <= rva and rva + n <= s["rva"] + max(s["vsize"], s["rawsize"]):
                o = rva - s["rva"]
                chunk = self.data[s["rawptr"] + o:s["rawptr"] + min(o + n, s["rawsize"])] if o < s["rawsize"] else b""
                return chunk + bytes(n - len(chunk))
        raise ValueError(f"0x{va:08x} (+{n}) is in no section")

    def symbol(self, name: str) -> int:
        return self.symbols["_" + name]  # i686 C symbols carry a leading underscore


def load(path: str):
    data = open(path, "rb").read()
    if data[:4] == b"\x7fELF":
        if data[4] != 1:
            raise ValueError(f"{path}: not a 32-bit ELF")
        return Elf32(data)
    if data[:2] == b"MZ":
        return Pe32(data)
    raise ValueError(f"{path}: neither ELF nor PE")


def cstr(b, va: int) -> str | None:
    if not va:
        return None
    out = bytearray()
    while True:
        chunk = b.read(va + len(out), 1)
        if chunk == b"\0":
            return out.decode()
        out += chunk


def u32(b, va: int) -> int:
    return struct.unpack("<I", b.read(va, 4))[0]


def span(b, name: str, stride: int) -> range:
    start, stop = b.symbol(f"_{name}_start"), b.symbol(f"_{name}_stop")
    if (stop - start) % stride:
        raise ValueError(f"_{name}_start..stop is {stop - start} bytes, not a whole number of {stride}-byte entries")
    return range(start, stop, stride)


def crc_chain(entries) -> str:
    crc = 0
    for typ, name in entries:
        crc = zlib.crc32(struct.pack("<IB", crc, typ) + (name or "").encode())
    return f"0x{crc:08x}"


PARAM_BYTES = {0: 1, 1: 2, 2: 4, 3: 8}


def param_default(b, address: int, size: int) -> str:
    """paramGetDefault (param_logic.c:98-123): .data's initial image, else a constant in [_stext, _etext], else zero"""
    if b.symbol("_sdata") <= address <= b.symbol("_edata") or b.symbol("_stext") <= address <= b.symbol("_etext"):
        return b.read(address, size).hex()
    return bytes(size).hex()


def params(b) -> dict:
    raw, out, group = [], [], None
    for va in span(b, "param", 20):
        typ, ext = b.read(va, 2)
        name, address, _callback, getter = struct.unpack("<IIII", b.read(va + 4, 16))
        name = cstr(b, name)
        raw.append((typ, name))
        if typ & PARAM_GROUP:
            if typ & PARAM_START:
                group = name
            continue
        default = None if getter else param_default(b, address, PARAM_BYTES[typ & 0x03])
        out.append({"id": len(out), "group": group, "name": name, "type": typ, "extended_type": ext,
                    "default": default})
    return {"crc": crc_chain(raw), "entries": len(raw), "variables": out}


def logs(b) -> dict:
    raw, out, group = [], [], None
    for va in span(b, "log", 12):
        typ = b.read(va, 1)[0]
        name = cstr(b, u32(b, va + 4))
        raw.append((typ, name))
        if typ & LOG_GROUP:
            if typ & LOG_START:
                group = name
            continue
        out.append({"id": len(out), "group": group, "name": name, "type": typ})
    return {"crc": crc_chain(raw), "entries": len(raw), "variables": out}


def deck_drivers(b) -> list:
    out = []
    for va in span(b, "deckDriver", 4):
        d = u32(b, va)
        vid, pid = b.read(d, 2)
        out.append({"vid": vid, "pid": pid, "name": cstr(b, u32(b, d + 4))})
    return out


def deck_backends(b) -> list:
    return [cstr(b, u32(b, u32(b, va))) for va in span(b, "deckBackend", 4)]


def event_triggers(b) -> list:
    out = []
    for va in span(b, "eventtrigger", 20):
        name, desc = struct.unpack("<II", b.read(va, 8))
        n = b.read(va + 8, 1)[0]
        payload = [[b.read(desc + 8 * i, 1)[0], cstr(b, u32(b, desc + 8 * i + 4))] for i in range(n)]
        out.append({"name": cstr(b, name), "payload": payload, "payload_size": b.read(va + 16, 1)[0]})
    return out


def toc(path: str, build: str) -> dict:
    b = load(path)
    return {"build": build, "param": params(b), "log": logs(b), "deck_drivers": deck_drivers(b),
            "deck_backends": deck_backends(b), "event_triggers": event_triggers(b)}


def first_difference(a, b, where="") -> str | None:
    if type(a) is not type(b):
        return f"{where or '/'}: {a!r} against {b!r}"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return f"{where}/{k}: only in {'the first' if k in a else 'the second'}"
            d = first_difference(a[k], b[k], f"{where}/{k}")
            if d:
                return d
        return None
    if isinstance(a, list):
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_difference(x, y, f"{where}/{i}")
            if d:
                return d
        return f"{where}: {len(a)} entries against {len(b)}" if len(a) != len(b) else None
    return None if a == b else f"{where}: {a!r} against {b!r}"


def without(doc: dict, group: str, driver: str) -> dict:
    """The tables less `group`'s variables (ids renumbered as the firmware would) and the deck driver `driver`, with
    no CRCs or entry counts."""
    out = {"deck_drivers": [d for d in doc["deck_drivers"] if d["name"] != driver],
           "deck_backends": doc["deck_backends"], "event_triggers": doc["event_triggers"]}
    for table in ("param", "log"):
        kept = [v for v in doc[table]["variables"] if v["group"] != group]
        out[table] = [{**v, "id": i} for i, v in enumerate(kept)]
    return out


def adds(group: str, driver: str, first: dict, second: dict) -> str | None:
    """Why `second` is not `first` plus `group` and `driver` (see the module's text), or None."""
    for table in ("param", "log"):
        if any(v["group"] == group for v in first[table]["variables"]):
            return f"the first build's {table} table already has group {group}"
        if not any(v["group"] == group for v in second[table]["variables"]):
            return f"the second build's {table} table has no group {group}"
    if not any(d["name"] == driver for d in second["deck_drivers"]) or \
            any(d["name"] == driver for d in first["deck_drivers"]):
        return f"the deck driver {driver} is not the second build's alone"
    diff = first_difference(without(first, group, driver), without(second, group, driver))
    return f"apart from {group} and {driver} they differ at {diff}" if diff else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--build", default="", help="the build's name in the output (arm, linux, windows)")
    ap.add_argument("--equal", action="store_true", help="compare toc.json files instead of reading a binary")
    ap.add_argument("--adds", nargs=2, metavar=("GROUP", "DRIVER"),
                    help="the second toc.json is the first plus this group and deck driver")
    a = ap.parse_args()
    if a.adds:
        if len(a.paths) != 2:
            ap.error("--adds compares two toc.json files")
        first, second = (json.load(open(p)) for p in a.paths)
        why = adds(*a.adds, first, second)
        if why:
            sys.exit(f"{a.paths[1]} is not {a.paths[0]} plus {' and '.join(a.adds)}: {why}")
        added = {t: sum(v["group"] == a.adds[0] for v in second[t]["variables"]) for t in ("param", "log")}
        print(f"{a.paths[1]} is {a.paths[0]} plus group {a.adds[0]} ({added['param']} parameters, {added['log']} "
              f"logs) and deck driver {a.adds[1]}")
        return
    if not a.equal:
        if len(a.paths) != 1:
            ap.error("one binary at a time")
        json.dump(toc(a.paths[0], a.build), sys.stdout, indent=1)
        print()
        return
    docs = [json.load(open(p)) for p in a.paths]
    for p, d in zip(a.paths[1:], docs[1:]):
        diff = first_difference({k: v for k, v in docs[0].items() if k != "build"},
                                {k: v for k, v in d.items() if k != "build"})
        if diff:
            sys.exit(f"{a.paths[0]} and {p} differ at {diff}")
    t = docs[0]
    print(f"equal: {len(a.paths)} tables, {len(t['param']['variables'])} parameters (crc {t['param']['crc']}), "
          f"{len(t['log']['variables'])} logs (crc {t['log']['crc']}), {len(t['deck_drivers'])} deck drivers, "
          f"{len(t['deck_backends'])} backends, {len(t['event_triggers'])} event triggers")


if __name__ == "__main__":
    main()
