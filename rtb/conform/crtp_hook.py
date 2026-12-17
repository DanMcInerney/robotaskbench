"""Logs every CRTP packet at cflib's link layer, in the SDK's own process: `rtb dev record crazyflie` puts this file on the
command's PYTHONPATH as `sitecustomize`, so Python loads it at start-up, before the script, and the SDK runs unmodified.

A real Crazyflie's link is the Crazyradio over USB, where no relay can sit, so the packets are taken where cflib hands
them to its link driver and takes them back (`cflib.crtp.get_link_driver`'s driver: `send_packet`, `receive_packet`),
the same for any URI: `radio://` to a real drone, `udp://` to RTB's wire. Below that the radio driver polls the drone
about a thousand times a second with null packets when it has nothing to send, and queues every acknowledgement that
carries a payload (cflib 0.1.34, `crtp/radiodriver.py`: "there is always a byte filled in the data even with null
packets"): those are the link's own, port 15 channel 3 (null, or the link's RSSI), and are left out here, before any
work, as cflib's services ignore them. A packet the radio lost is sent again by the radio itself where the link has
safelink (`needs_resending = not self._has_safelink`), unseen here; on a radio without it (and never on UDP) cflib
resends a request that got no answer, and the resends are logged.

Only the first Python process logs: it takes RTB_RECORD_CRTP out of its environment, so a child it starts (a
multiprocessing worker, a subprocess) neither logs nor truncates the file. The `sitecustomize` this file shadows, if
the environment has one (Debian's and Ubuntu's Pythons ship one), still runs, first.

It imports nothing of RTB, as the SDK's environment need not have it, and writes JSON lines in the recording's packet
format (rtb/conform/recording.py) to the file named by RTB_RECORD_CRTP, timed from the first packet.
"""

import atexit
import importlib.machinery
import importlib.util
import json
import os
import sys
import threading
import time

NULL = 0xF3  # port 15, channel 3: a header with these bits all set is the radio's (cflib adds the reserved 0x0C)


def _shadowed() -> None:
    """Run the `sitecustomize` later on the path, which Python would have run but for this one."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != here]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", path)
    if spec is not None and spec.loader is not None:
        spec.loader.exec_module(importlib.util.module_from_spec(spec))


_shadowed()
_path = os.environ.pop("RTB_RECORD_CRTP", None)
if _path:
    import cflib.crtp

    _lock = threading.Lock()
    _start = []
    _file = open(_path, "w", encoding="utf-8", newline="\n")
    atexit.register(_file.close)

    def _log(to, pk):
        now = time.perf_counter()
        raw = bytes([pk.header]) + bytes(pk.data)
        with _lock:
            if not _start:
                _start.append(now)
            _file.write(json.dumps({"t": round(now - _start[0], 4), "to": to, "ch": "crtp", "hex": raw.hex()}) + "\n")
            _file.flush()

    _get_link_driver = cflib.crtp.get_link_driver

    def _logged_link_driver(*args, **kwargs):
        link = _get_link_driver(*args, **kwargs)
        if link is not None:
            send, receive = link.send_packet, link.receive_packet

            def send_packet(pk):
                _log("robot", pk)
                return send(pk)

            def receive_packet(wait=0):
                pk = receive(wait)
                if pk is not None and pk.header & NULL != NULL:
                    _log("sdk", pk)
                return pk

            link.send_packet, link.receive_packet = send_packet, receive_packet
        return link

    cflib.crtp.get_link_driver = _logged_link_driver
