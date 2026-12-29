"""A live world for a test: `rtb.trial.live.play` in a thread of this process, and a solver's end of its task channel."""

import json
import shutil
import socket
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path

from rtb.trial.live import play


class Ask:
    """A solver on its task channel: `ask("close", task=1)` is the answer to that request."""

    def __init__(self, path: str | Path):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(20)
        self.sock.connect(str(path))
        self.lines = self.sock.makefile("rb")

    def send(self, data: bytes) -> None:
        self.sock.sendall(data)

    def heard(self) -> dict | None:
        """The next answer; None once the world has hung up."""
        line = self.lines.readline()
        return json.loads(line) if line else None

    def __call__(self, op: str, **fields) -> dict:
        self.send(json.dumps({"op": op, **fields}).encode() + b"\n")
        return self.heard()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.lines.close()
        self.sock.close()


@contextmanager
def living(plant, case, *, seed: int = 0, sides=("robot",), out_dir: Path | None = None, linger_s=0.0, **kw):
    """The world plays while this block runs: it yields each side's channel by name and the result, which fills once the
    world has ended. Leaving waits for that end: a test that is not to run to the case's limit closes, or sets `stop`."""
    ready, result, failed = threading.Event(), {}, []
    if out_dir is not None:
        out_dir.mkdir()
    folder = tempfile.mkdtemp()  # a socket's path is 108 bytes at most, which a test's own folder can pass
    tasks = {side: f"{folder}/{side}" for side in sides}

    def run() -> None:
        try:
            result.update(play(plant, case, seed, tasks=tasks, out_dir=out_dir, linger_s=linger_s, on_ready=ready.set,
                               **kw))
        except BaseException as e:  # noqa: BLE001 (raised in the test's thread)
            failed.append(e)
        ready.set()

    world = threading.Thread(target=run, daemon=True)
    world.start()
    ready.wait(60)
    try:
        if not failed:
            yield tasks, result
    finally:
        world.join(90)
        shutil.rmtree(folder)
        if failed:
            raise failed[0]
        assert not world.is_alive(), "the world plays on"
