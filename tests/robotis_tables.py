"""A small parser for exactly the four forms ROBOTIS's sources declare a control table in, each to {name: (address, size)}:

- **the OpenCR sketch's items** (`turtlebot3.cpp`): `enum ControlTableItemAddr { ADDR_X = n, ... }` gives the
  addresses, `dxl_slave.addControlItem(ADDR_X, control_items.field[...])` which variable serves each, and
  `typedef struct ControlItemVariables { type field[...]; ... }` its size, for the items a Burger registers: from the
  first call to the manipulator's `if (p_tb3_model_info->has_manipulator == true)` that follows it;
- **the node's** (`control_table.hpp`): `ControlItem name = {addr, EEPROM|RAM, length, READ|READ_WRITE};`;
- **Dynamixel2Arduino's** (`actuator.cpp`): the rows `{ControlTableItem::NAME, addr, length}` of a named
  `ModelControlTableInfo_t` array (its `#if ENABLE_ACTUATOR_...` guards read as enabled, as they are by default), and
  which arrays a model's `case` in `getModelControlTable`'s switch points at;
- **DynamixelSDK's** (`*.model`): the `[control table]` section's `Address<TAB>Size<TAB>Data Name` rows, and
  `dynamixel.model`'s `Number<TAB>Name` rows, which file holds each model number's table.

Anything else in those spots raises, so a pin that changes a form fails loudly instead of losing items. It is not
tests/c_header.py, which reads only RTB's own `RTB_` names.
"""

from __future__ import annotations

import re

C_SIZES = {"bool": 1, "int8_t": 1, "uint8_t": 1, "int16_t": 2, "uint16_t": 2, "int32_t": 4, "uint32_t": 4,
           "float": 4}
MANIPULATOR = "if (p_tb3_model_info->has_manipulator == true)"


def _block(text: str, opening: str, closing: str) -> str:
    start = text.find(opening)
    if start < 0:
        raise LookupError(f"no {opening!r}")
    end = text.find(closing, start)
    if end < 0:
        raise LookupError(f"{opening!r} never closes with {closing!r}")
    return text[start + len(opening):end]


def _uncomment(text: str) -> str:
    return re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", text, flags=re.S))


def firmware_items(text: str) -> dict[str, tuple[int, int]]:
    """The sketch's items a Burger registers: {ADDR_NAME: (address, size)}."""
    text = _uncomment(text.replace("\r\n", "\n"))
    addrs = {}
    for entry in _block(text, "enum ControlTableItemAddr{", "};").split(","):
        if entry.strip():
            m = re.fullmatch(r"\s*(ADDR_\w+)\s*=\s*(\d+)\s*", entry)
            if not m:
                raise ValueError(f"an enum entry not of the form ADDR_X = n: {entry!r}")
            addrs[m[1]] = int(m[2])
    types = {}
    for decl in _block(text, "typedef struct ControlItemVariables{", "}ControlItemVariables;").split(";"):
        if decl.strip():
            m = re.fullmatch(r"\s*(\w+)\s+(\w+)\s*(\[[^\]]*\])?\s*", decl)
            if not m:
                raise ValueError(f"a struct member not of the form type name[...]: {decl!r}")
            types[m[2]] = m[1]
    first = text.find("dxl_slave.addControlItem(")
    cut = text.find(MANIPULATOR, first)
    if first < 0 or cut < 0:
        raise LookupError(f"no {MANIPULATOR!r} after the first addControlItem: the Burger's items cannot be told "
                          "from the manipulator's")
    burger = text[first:cut]
    items = {}
    for call in re.findall(r"dxl_slave\.addControlItem\(([^;]*)\);", burger):
        m = re.fullmatch(r"\s*(ADDR_\w+)\s*,\s*control_items\.(\w+)\s*(\[[^\]]*\])?\s*", call)
        if not m or m[1] not in addrs or C_SIZES.get(types.get(m[2])) is None:
            raise ValueError(f"an addControlItem call this parser does not resolve: {call!r}")
        items[m[1]] = (addrs[m[1]], C_SIZES[types[m[2]]])
    return items


def node_items(text: str) -> dict[str, tuple[int, int]]:
    """turtlebot3_node's ControlTable: {name: (address, length)}."""
    text = _uncomment(text.replace("\r\n", "\n"))
    body = _block(text, "typedef struct\n{\n  ControlItem", "} ControlTable;")
    items = {}
    for line in ("ControlItem" + body).split(";"):
        if line.strip():
            m = re.fullmatch(r"\s*ControlItem\s+(\w+)\s*=\s*\{(\d+),\s*(EEPROM|RAM),\s*(\d+),\s*(READ|READ_WRITE)\}\s*",
                             line)
            if not m:
                raise ValueError(f"a ControlItem not of the form name = {{addr, area, length, access}}: {line!r}")
            items[m[1]] = (int(m[2]), int(m[4]))
    return items


def d2a_rows(text: str, array: str) -> dict[str, tuple[int, int]]:
    """One of Dynamixel2Arduino's control-table arrays: {ITEM: (address, length)}, its LAST_DUMMY_ITEM left out."""
    text = _uncomment(text.replace("\r\n", "\n"))
    body = _block(text, f"const ModelControlTableInfo_t {array}[] PROGMEM = {{", "\n};")
    rows = {}
    for line in body.splitlines():
        line = line.strip()
        if not line or line.startswith(("#if", "#endif", "||")):
            continue
        m = re.fullmatch(r"\{ControlTableItem::(\w+),\s*(\d+),\s*(\d+)\},?", line)
        if not m:
            raise ValueError(f"{array}: a row not of the form {{ControlTableItem::NAME, addr, length}}: {line!r}")
        if m[1] != "LAST_DUMMY_ITEM":
            rows[m[1]] = (int(m[2]), int(m[3]))
    return rows


def d2a_tables_for(text: str, model: str) -> tuple[str, str]:
    """The (common, model-specific) arrays Dynamixel2Arduino's switch gives `model` (e.g. "XL430_W250")."""
    text = _uncomment(text.replace("\r\n", "\n"))
    m = re.search(rf"case {model}:(.*?)break;", text, re.S)
    if not m:
        raise LookupError(f"no case {model} in the switch")
    common = re.search(r"p_common_ctable = (\w+);", m[1])
    dep = re.search(r"p_dep_ctable = (\w+);", m[1])
    if not common or not dep:
        raise ValueError(f"case {model} does not name both its tables: {m[1]!r}")
    return common[1], dep[1]


def _tab_rows(text: str, header: str, row: str, what: str) -> list[re.Match]:
    """The rows after a tab-separated `header` line, up to the next `[section]`, each matching `row`."""
    lines = [line for line in text.replace("\r\n", "\n").split("\n") if line.strip()]
    if header not in lines:
        raise LookupError(f"{what}: no {header!r} line")
    rows = []
    for line in lines[lines.index(header) + 1:]:
        if line.startswith("["):
            break
        m = re.fullmatch(row, line)
        if not m:
            raise ValueError(f"{what}: a row not of the form {row!r}: {line!r}")
        rows.append(m)
    return rows


def sdk_items(text: str) -> dict[str, tuple[int, int]]:
    """A DynamixelSDK `.model` file's control table: {Data Name: (address, size)}."""
    if "[control table]" not in text:
        raise LookupError("no [control table] section")
    table = text[text.index("[control table]") + len("[control table]"):]
    rows = _tab_rows(table, "Address\tSize\tData Name", r"(\d+)\t(\d+)\t([^\t]+)", "[control table]")
    items = {m[3]: (int(m[1]), int(m[2])) for m in rows}
    if len(items) != len(rows):
        raise ValueError("[control table]: a Data Name twice")
    return items


def sdk_models(text: str) -> dict[int, str]:
    """DynamixelSDK's `dynamixel.model`: {model number: its table's file name}."""
    return {int(m[1]): m[2] for m in _tab_rows(text, "Number\tName", r"(\d+)\t(\w+\.model)", "dynamixel.model")}
