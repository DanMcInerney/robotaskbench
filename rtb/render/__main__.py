"""The renderer's own process, in its container: `python -m rtb.render SOCKET --device DEVICE` (start.py starts it).

It draws on DEVICE for every camera that connects at SOCKET (pool.py), and logs beside the socket, since its container
is removed with it. Python's lock changes hands every `SWITCH_S`, not 5 ms, or a thread that reads a new trial's models
would hold up another's picture.
"""

from __future__ import annotations

import argparse
import signal
import socket
import sys
import time
from pathlib import Path

from ..core.paths import cache_root
from ..keeper import wire
from .wire import status

IDLE_S = 300.0  # with no camera for this long, the renderer ends, once no other's camera would feel it
QUIET_SHARE = 0.1  # of that, with nobody drawing: between two trials of a run no camera is open for some seconds
LOOK_S = 1.0
SWITCH_S = 0.0005


def others_draw(path: Path) -> bool:
    """Whether another checkout's renderer of this device has a camera. As a renderer ends the driver closes all it held
    there, and every live camera and world waits up to 0.4 s: the trials that ran were void."""
    return any((status(other) or {}).get("open") for other in path.parent.parent.glob(f"*/{path.name}") if other != path)


def report_frames(path: Path, device: str, share: float) -> None:
    """Tell the keeper. Without it the renderer goes on, and the keeper falls back to its measured history."""
    try:
        line = wire.connect(path, .1)
        try:
            line.send({"op": "frames", "device": device, "share": share})
        finally:
            line.close()
    except OSError:
        pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rtb.render", description=__doc__.split("\n\n")[0])
    ap.add_argument("socket", type=Path)
    ap.add_argument("--device", required=True, help="cpu, or gpu:<k>")
    ap.add_argument("--keeper", type=Path, help="keeper socket for live frame timing")
    ap.add_argument("--idle", type=float, default=IDLE_S, help="seconds with no camera connected before it ends")
    ap.add_argument("--worker-fd", type=int, help="internal: this is a worker of the door that made it")
    a = ap.parse_args(argv)
    sys.setswitchinterval(SWITCH_S)
    with open(a.socket.with_suffix(".log"), "a", encoding="utf-8") as log:
        def say(text: str) -> None:
            log.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {text}\n")
            log.flush()

        if a.worker_fd is not None:
            from .filament import Engine
            from .serve import Worker

            signal.signal(signal.SIGINT, signal.SIG_IGN)  # the door's to answer
            try:
                engine = Engine(a.device)
            except Exception as why:  # noqa: BLE001 (the log is all that is left of the container)
                say(f"nothing draws here: {why}")
                return 1
            Worker(engine, cache_root(), socket.socket(fileno=a.worker_fd), say).run()
            return 0

        from .pool import Door

        def stopped(signum, _frame) -> None:  # `docker stop`
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, stopped)
        door = Door(a.socket, a.device, say)
        try:
            say(f"the renderer of {a.device} ({len(door.workers)} workers) listens at {a.socket}")
            quiet = time.monotonic()  # since when nobody has drawn on the device
            while door.workers and time.monotonic() - quiet < LOOK_S + QUIET_SHARE * a.idle:
                if not door.idle(a.idle) or others_draw(a.socket):
                    quiet = time.monotonic()
                if a.keeper and (share := door.frame_share()) is not None:
                    report_frames(a.keeper, a.device, share)
                time.sleep(LOOK_S)
            say(f"no camera for {a.idle:g} s, or no worker left: the renderer ends")
            return 0
        finally:
            door.close()


if __name__ == "__main__":
    sys.exit(main())
