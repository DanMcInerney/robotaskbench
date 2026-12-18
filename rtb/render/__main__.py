"""A renderer's own process, in its container: `python -m rtb.render SOCKET --device DEVICE` (start.py starts it).

It draws on DEVICE (`cpu`, or `gpu:<k>`) for every camera that connects at SOCKET (serve.py), each world's scene
loaded once (renderer.py), and ends once no camera has been connected for `IDLE_S`, its socket removed. What it says
goes to its log beside its socket, since its container is removed with it.

Its threads hand Python's lock over every `SWITCH_S`, not Python's 5 ms. A scene's thread lets the lock go at each
MuJoCo call of a picture, a dozen or more, and while a connection's thread builds a part in Python it takes the lock
back up to the switch interval later each time: twelve such calls took 0.04 ms alone, 62.3 ms beside a build at 5 ms
and 6.5 ms at 0.5 ms.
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
from .renderer import Renderer
from .serve import Door

IDLE_S = 300.0  # with no camera connected for this long, the renderer ends
LOOK_S = 1.0
SWITCH_S = 0.0005  # how soon a thread holding Python's lock hands it to one waiting (the module's text)


def report_frames(path: Path, device: str, share: float) -> None:
    """Once per second, outside the draw path. A keeper restart must never stop a renderer."""
    try:
        line = wire.connect(path, .1)
        try:
            line.send({"op": "frames", "device": device, "share": share})
        finally:
            line.close()
    except OSError:
        pass  # the keeper falls back to its measured history when reports stop


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rtb.render", description=__doc__.split("\n\n")[0])
    ap.add_argument("socket", type=Path)
    ap.add_argument("--device", required=True, help="cpu, or gpu:<k>")
    ap.add_argument("--keeper", type=Path, help="keeper socket for live frame timing")
    ap.add_argument("--idle", type=float, default=IDLE_S, help="seconds with no camera connected before it ends")
    ap.add_argument("--filament-image", help="experimental renderer image ID for camera reports")
    ap.add_argument("--workers", default="1", help="GPU worker ceiling ('auto' = memory-gated, 1 = single-process)")
    ap.add_argument("--worker-fd", type=int, default=None, help="internal: inherited SCM_RIGHTS control FD from RouterDoor")
    a = ap.parse_args(argv)
    raw_workers = str(a.workers).strip().lower()
    workers: int | None = None if raw_workers == "auto" else max(1, int(raw_workers))
    log = open(a.socket.with_suffix(".log"), "a", encoding="utf-8")

    def say(text: str) -> None:
        log.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {text}\n")
        log.flush()

    def stopped(signum, _frame) -> None:  # `docker stop`: the scenes freed on the way out
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stopped)
    sys.setswitchinterval(SWITCH_S)
    renderer: Renderer | None = None
    is_worker = a.worker_fd is not None
    if is_worker:
        ctrl = socket.socket(fileno=a.worker_fd)
        renderer = Renderer(a.device, cache_root(), say=say)
        door = Door(renderer, a.socket, say, filament_image=a.filament_image, control_sock=ctrl)
        try:
            door.control_closed.wait()
            return 0
        finally:
            door.close()
            renderer.close()
            log.close()

    if a.device != "cpu" and (workers is None or workers > 1):
        from .pool import RouterDoor

        try:
            door = RouterDoor(a.socket, a.device, say, max_workers=workers, filament_image=a.filament_image)
            desc = "memory-gated workers" if workers is None else f"up to {workers} workers"
            say(f"the sharded renderer of {a.device} ({desc}) listens at {a.socket}")
        except Exception as exc:  # noqa: BLE001 (degrade cleanly to single-process Door on worker 0 failure)
            say(f"sharded renderer startup failed ({exc}); falling back to single-process door")
            renderer = Renderer(a.device, cache_root(), say=say)
            door = Door(renderer, a.socket, say, filament_image=a.filament_image)
    else:
        renderer = Renderer(a.device, cache_root(), say=say)
        door = Door(renderer, a.socket, say, filament_image=a.filament_image)
        say(f"the renderer of {a.device} listens at {a.socket}")
    try:
        while not door.close_if_idle(a.idle):
            if a.keeper and (share := door.frame_share()) is not None:
                report_frames(a.keeper, a.device, share)
            time.sleep(LOOK_S)
        say(f"no camera for {a.idle:g} s: the renderer ends")
        return 0
    finally:
        door.close()
        if renderer is not None:
            renderer.close()
        a.socket.unlink(missing_ok=True)
        log.close()


if __name__ == "__main__":
    sys.exit(main())
