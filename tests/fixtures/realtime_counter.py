"""A counter-echo stand-in kit on the real-time host, for rtdev.c's answers (tests/test_realtime_rtdev.py): the stand-in of
tests/fixtures/realtime_standin.py with a different chip and program, so no product's kit is needed.

The chip at 0x28 on `/dev/i2c-1` (tests/fixtures/realtime_counter_devices.py, the devices process's) echoes the write of a
transaction in its read, and holds the process for `STALL_S` once, at its `STALL_AT`th transaction, as a world does that is
away for that long: nothing is polled, nothing answered. The robot's program,
`echo`, is the bus's only user. It sends `ECHOES` transactions, each with a counter of its own (a call that failed is sent again
with a new one), and checks each answer's echo against the counter it sent. It exits 0 whatever it saw, since the launcher runs
a spawner that fails once more, and the boot ends with it; its verdict is the JSON line it prints, which the test reads. Like
the stand-in it isn't in `rtb.kits`: `register()` puts it there, in the host's test process and in the world lane's.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

from rtb.hosts.realtime import I2c, Realtime, Unit
from rtb.hosts.realtime.kit import RealtimeWire
from rtb.kits.wire import WIFI, WIFI_TOLERANCE, KitLink


def _standin():
    spec = importlib.util.spec_from_file_location("realtime_standin", Path(__file__).with_name("realtime_standin.py"))
    module = sys.modules["realtime_standin"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


standin = _standin()

NAME = "counter"
CHIP = 0x28
STALL_AT, STALL_S = 20, 2.1  # past rtdev.c's ANSWER_S of 2 s
ECHOES = 60

PROGRAM = f"""
import ctypes, fcntl, json, os, struct


class Msg(ctypes.Structure):
    _fields_ = [("addr", ctypes.c_uint16), ("flags", ctypes.c_uint16), ("len", ctypes.c_uint16), ("buf", ctypes.c_void_p)]


class Data(ctypes.Structure):
    _fields_ = [("msgs", ctypes.POINTER(Msg)), ("nmsgs", ctypes.c_uint32)]


libc = ctypes.CDLL(None, use_errno=True)
libc.ioctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_void_p]
bus = os.open("/dev/i2c-1", os.O_RDWR)
fcntl.ioctl(bus, 0x0703, {CHIP})  # I2C_SLAVE
sent, errors, wrong, answered = 0, [], [], 0
while answered < {ECHOES}:
    sent += 1
    out, back = ctypes.create_string_buffer(struct.pack("<I", sent), 4), ctypes.create_string_buffer(4)
    msgs = (Msg * 2)(Msg({CHIP}, 0, 4, ctypes.cast(out, ctypes.c_void_p)), Msg({CHIP}, 1, 4, ctypes.cast(back, ctypes.c_void_p)))
    if libc.ioctl(bus, 0x0707, ctypes.byref(Data(msgs, 2))) < 0:  # I2C_RDWR
        errors.append([sent, ctypes.get_errno()])
        continue
    answered += 1
    if struct.unpack("<I", back.raw)[0] != sent:
        wrong.append([sent, struct.unpack("<I", back.raw)[0]])
print(json.dumps({{"sent": sent, "errors": errors, "wrong": wrong}}), flush=True)
"""

REALTIME = Realtime("pupper", cpus=1, memory="1g", nodes=(I2c("/dev/i2c-1", "i2c", bus_hz=100_000, nack_errno=121),),
                    units=(Unit("echo", ("python3", "-I", "-c", PROGRAM), "pi", ends=True),), env={"PATH": "/usr/bin:/bin"})
SHEET = replace(standin.SHEET, id=NAME)


class Kit(standin.Kit):
    sheet = SHEET
    REALTIME = REALTIME
    DEVICES = str(Path(__file__).with_name("realtime_counter_devices.py"))

    def devices_config(self, seed: int) -> dict:
        return {"chip": CHIP, "stall_at": STALL_AT, "stall_s": STALL_S}

    def booted(self, host) -> bool:
        return host.exits.get("echo") == 0


class Wire(RealtimeWire):
    pass


KIT_LINK = KitLink(wire=Wire, about=lambda options, look: "A counter-echo stand-in robot: no interface.",
                   realtime=REALTIME, radio=WIFI, camera_on_link=False, camera_stream=None, tolerance=WIFI_TOLERANCE,
                   task_bands_s={}, port_of=None)


def register() -> None:
    """This module as the kit `counter` and its wire module, dark."""
    import rtb.kits as kits

    me = sys.modules[__name__]
    sys.modules[f"rtb.robots.{NAME}.kit"] = sys.modules[f"rtb.robots.{NAME}.wire"] = me
    if NAME not in kits.DARK:
        kits.DARK = (*kits.DARK, NAME)
