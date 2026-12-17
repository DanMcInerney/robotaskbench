"""A firmware's C header as C sees it, for the contract tests between the world's Python mirrors (rtb/hosts/firmware.py's
`Record`s) and the headers they mirror: the Crazyflie's bsp/exchange.h and rtb_transport.h now, the next firmware's own
headers next. It reads a header's numeric `RTB_` defines and enum values, its typedef'd structs' fields and its static
asserts, and checks a set of mirrors against them field by field and offset by offset."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from rtb.hosts.firmware import Record


def c_int(expr: str, names: dict[str, int], records: dict[str, Record] | None = None) -> int:
    """A C integer expression of a header's: numbers with a u suffix, names already known, sizeof one of `records`."""
    expr = re.sub(r"sizeof\((\w+)\)", lambda m: str((records or {})[m.group(1)].size), expr)
    expr = re.sub(r"\b(0[xX][0-9a-fA-F]+|\d+)[uU]\b", r"\1", expr)
    return int(eval(expr, {"__builtins__": {}}, dict(names)))  # noqa: S307


@dataclass
class Header:
    text: str  # the header with its comments taken out
    names: dict[str, int]  # its numeric RTB_ defines and enum values
    structs: dict[str, list[tuple[str, str, str]]]  # each typedef'd struct's fields: (C type, name, count expression)
    asserts: list[tuple[str, str, str]]  # each static assert: (sizeof or offsetof, its argument, the value)


def read(path: Path, records: dict[str, Record]) -> Header:
    """The header at `path`; `records` (by C name) give the sizeof its expressions take."""
    text = re.sub(r"/\*.*?\*/|//[^\n]*", "", Path(path).read_text(encoding="utf-8"), flags=re.S)
    names: dict[str, int] = {}
    for name, value in re.findall(r"^#define\s+(RTB_\w+)\s+(.+?)\s*$", text, re.M):
        try:
            names[name] = c_int(value, names, records)
        except (NameError, SyntaxError):  # a macro with arguments, or one of other macros' text
            pass
    for body in re.findall(r"enum\s+\w+\s*\{(.*?)\}", text, re.S):
        for name, value in re.findall(r"(RTB_\w+)\s*=\s*([^,]+)", body):
            names[name] = c_int(value, names, records)
    structs = {name: re.findall(r"(\w+)\s+(\w+)\s*(?:\[([^\]]+)\])?\s*;", body)
               for body, name in re.findall(r"typedef struct\s*\{(.*?)\}\s*(\w+)\s*;", text, re.S)}
    asserts = re.findall(r"_Static_assert\((sizeof|offsetof)\(([^)]*)\)\s*==\s*([^,]+),", text)
    return Header(text, names, structs, asserts)


def mirror_differences(header: Header, records: dict[str, Record]) -> list[str]:
    """Where the mirrors are not the header's: each record's fields (name, C type, count) against its struct's, and
    every static assert's sizeof and offsetof against the mirror's. Empty: they are the header's. A header that pins
    no offsets is a difference too."""
    out = []
    for cname, record in records.items():
        if cname not in header.structs:
            out.append(f"{cname}: no such struct in the header")
            continue
        c_fields = [(n, t, c_int(count, header.names, records) if count else 1) for t, n, count in header.structs[cname]]
        if c_fields != record.fields:
            out.append(f"{cname}: the header has {c_fields}, the mirror {record.fields}")
    if not header.asserts:
        out.append("the header pins no offsets")
    for kind, arg, expr in header.asserts:
        want = c_int(expr, header.names, records)
        if kind == "sizeof":
            got = records[arg.strip()].size
        else:
            struct_name, field_name = (x.strip() for x in arg.split(","))
            got = records[struct_name].offset[field_name]
        if got != want:
            out.append(f"{kind}({arg}) is {want} in the header, {got} in the mirror")
    return out
