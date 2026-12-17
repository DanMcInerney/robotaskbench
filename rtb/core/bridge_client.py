"""The client's half of the bridge (rtb/core/bridge.py): a ZeroMQ REQ socket that sends the client ops and reads the
replies. It imports nothing else of RTB. A solver's box holds no copy of it: a solver speaks on its task channel
(rtb/core/channel.py), whose relay uses this, beside the world.

    with BridgeClient(endpoint) as robot:
        robot.hello()                      # the clock starts; `several` in the reply: tasks come one at a time
        while not robot.status()["over"]:  # nor is it over between one task and the next
            task = robot.task()            # its number, `n`, and its sentence, `say`
            if task["closed"]:             # over, by its close or its limit, and the next not given yet
                time.sleep(0.2)
                continue
            ...                            # do it
            robot.done(task["n"])          # this one's close, and never another's

A request with no answer in `timeout_ms` raises `zmq.Again`. Its socket can send nothing more, so the next request goes
on a new one. Nothing is ever sent twice by itself. A request may have been taken though its answer never came, so a
close that raised is for its caller to send again, with its task's number: if it was taken, the next says so and changes
nothing.
"""

from __future__ import annotations

import json

import zmq

DEFAULT_ENDPOINT = "tcp://127.0.0.1:5555"


class BridgeClient:
    def __init__(self, endpoint: str = DEFAULT_ENDPOINT, timeout_ms: int = 2000):
        self.endpoint, self.timeout_ms = endpoint, timeout_ms
        self.sock: zmq.Socket | None = None  # made by the first request, and by the first after it was let go

    def __enter__(self) -> BridgeClient:
        return self

    def __exit__(self, *exc) -> None:
        self.disconnect()

    def ask(self, op: str, **kw) -> dict:
        """Any op, with its fields: one request, sent once."""
        if self.sock is None:
            self.sock = zmq.Context.instance().socket(zmq.REQ)
            self.sock.setsockopt(zmq.LINGER, 0)
            self.sock.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
            self.sock.connect(self.endpoint)
        try:
            self.sock.send_string(json.dumps({"op": op, **kw}))
            return json.loads(self.sock.recv_string())
        except BaseException:  # whatever stopped it: a REQ socket whose answer wasn't read can't send again
            self.disconnect()
            raise

    def disconnect(self) -> None:
        """Let the socket go, saying nothing to the robot: its solver's part goes on."""
        if self.sock is not None:
            self.sock.close()
            self.sock = None

    def hello(self) -> dict:
        return self.ask("hello")

    def observe(self, image: bool = True) -> dict:
        return self.ask("observe") if image else self.ask("observe", image=False)

    def command(self, **cmd) -> dict:
        return self.ask("command", cmd=cmd)

    def status(self) -> dict:
        return self.ask("status")

    def task(self) -> dict:
        """The task given now: its number (`n`, from 1), its sentence (`say`), when it was given, and whether it is over
        and the next not given yet (`closed`)."""
        return self.ask("task")

    def report(self, answer: str) -> dict:
        return self.ask("report", answer=answer)

    def usage(self, **spent) -> dict:
        """What this client spent (tokens_in, tokens_out, tokens_cached_in, usd, turns, tool_calls), before `close`."""
        return self.ask("usage", **spent)

    def done(self, task: int | None = None) -> dict:
        """Close the task `task`, by its number, and stay connected; with none, whichever is given as it comes. In the
        reply, `more` says another task follows, and `next_t` when. One that names any but the task given is refused,
        says which that is (`task`), and changes nothing."""
        return self.ask("close") if task is None else self.ask("close", task=task)

    def close(self) -> dict:
        """Close the task given and let the socket go, unless another task follows (the reply's `more`)."""
        out = self.done()
        if not out.get("more"):
            self.disconnect()
        return out
