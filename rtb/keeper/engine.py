"""Docker's engine, as the keeper asks it: its HTTP API over its socket, with the standard library alone.

The keeper runs in a container that has Docker's socket and no `docker` program, and asks the engine many small things each second: which containers carry its label, that one move to other
CPUs, that a trial's things be removed. A call here is one request on the socket: a list by label was answered in
0.4 to 0.7 ms on a DGX Spark (1 December 2026), where the `docker` client takes 16 to 53 ms a command
(rtb/hosts/realtime/pools.py's own figures, 30 November).

`Engine` is that door, and nothing here knows a trial: `containers`, `volumes` and `networks` by label, `inspect`,
`place` (a container's CPUs and its weight among those that share them), and `remove_*`. A refusal is an
`EngineError` with Docker's status and its own words; no answer in time is an `OSError`, as a socket's is.

The paths carry no version, so the engine answers at its own: every call here is in every version since 1.25.
"""

from __future__ import annotations

import http.client
import json
import socket
import urllib.parse

SOCKET = "/var/run/docker.sock"
CALL_S = 20.0  # one call at the most: the engine answers these in milliseconds, or is stopped


class EngineError(RuntimeError):
    """The engine refused a call: its HTTP `status` and what it said."""

    def __init__(self, status: int, said: str, call: str):
        super().__init__(f"Docker refused {call}: {status} {said}")
        self.status, self.said = status, said


class _Connection(http.client.HTTPConnection):
    """One HTTP connection to a Unix socket."""

    def __init__(self, path: str, timeout: float):
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._path)
        self.sock = sock


class Engine:
    """Docker's engine at `path` (the module's text). Each call is its own connection: the engine closes an idle one,
    and the keeper's calls are a few a second."""

    def __init__(self, path: str = SOCKET, timeout_s: float = CALL_S):
        self.path, self.timeout_s = path, timeout_s

    def call(self, method: str, path: str, body: dict | None = None, **query):
        """One call: what the engine answered, parsed where it is JSON. `EngineError` where it refused."""
        asked = {k: json.dumps(v) if isinstance(v, (dict, list)) else str(v) for k, v in query.items() if v is not None}
        url = path + ("?" + urllib.parse.urlencode(asked) if asked else "")
        data = None if body is None else json.dumps(body).encode("utf-8")
        connection = _Connection(self.path, self.timeout_s)
        try:
            connection.request(method, url, body=data, headers={"Content-Type": "application/json"} if data else {})
            answer = connection.getresponse()
            raw = answer.read()
        except http.client.HTTPException as why:  # an answer cut short, or none of HTTP's: no answer, as a refusal
            raise EngineError(502, f"{type(why).__name__}: {why}", f"{method} {path}") from why
        finally:
            connection.close()
        text = raw.decode("utf-8", "replace")
        is_json = answer.getheader("Content-Type", "").startswith("application/json")
        try:
            said = json.loads(text) if is_json and text else text
        except ValueError as why:
            raise EngineError(502, f"an answer that is not the JSON it says it is: {why}", f"{method} {path}") from why
        if answer.status >= 400:
            raise EngineError(answer.status, str(said.get("message", text) if isinstance(said, dict) else said).strip(),
                              f"{method} {path}")
        return said

    # ---------------------------------------------------------------------------------------------- what there is
    def containers(self, labels: dict[str, str | None]) -> list[dict]:
        """Every container, running or not, that carries each of `labels` (a value of None: the label, whatever its
        value), as the engine lists them: `Id`, `Names`, `State`, `Labels`."""
        return self.call("GET", "/containers/json", all="true", filters={"label": _labels(labels)})

    def volumes(self, labels: dict[str, str | None]) -> list[dict]:
        return self.call("GET", "/volumes", filters={"label": _labels(labels)}).get("Volumes") or []

    def networks(self, labels: dict[str, str | None]) -> list[dict]:
        return self.call("GET", "/networks", filters={"label": _labels(labels)})

    def inspect(self, container: str) -> dict | None:
        """A container as the engine has it, or None where there is none of that name or id."""
        try:
            return self.call("GET", f"/containers/{container}/json")
        except EngineError as refused:
            if refused.status == 404:
                return None
            raise

    def info(self) -> dict:
        return self.call("GET", "/info")

    def wrote(self, container: str, timeout_s: float) -> int | None:
        """The bytes a container has written of its own (its `SizeRw`), which the engine walks its files to count,
        `timeout_s` at the most (`TimeoutError` past it); None where there is no such container."""
        try:
            return int(Engine(self.path, timeout_s).call("GET", f"/containers/{container}/json", size="true")
                       .get("SizeRw") or 0)
        except EngineError as refused:
            if refused.status == 404:
                return None
            raise

    # ---------------------------------------------------------------------------------------------- what it changes
    def place(self, container: str, cpus: str | None = None, weight: int | None = None) -> None:
        """Move a container to `cpus` ("5-9,15", as `--cpuset-cpus` takes them), and give it `weight` among the
        containers that share its CPUs (Docker's CPU shares: 1024 is the default)."""
        body = {**({} if cpus is None else {"CpusetCpus": cpus}), **({} if weight is None else {"CpuShares": weight})}
        if body:
            self.call("POST", f"/containers/{container}/update", body)

    def remove_container(self, container: str) -> bool:
        """Remove a container, by force, with the volumes only it names; whether there was one."""
        return self._gone("DELETE", f"/containers/{container}", force="true", v="true")

    def remove_volume(self, volume: str) -> bool:
        return self._gone("DELETE", f"/volumes/{volume}", force="true")

    def remove_network(self, network: str) -> bool:
        return self._gone("DELETE", f"/networks/{network}")

    def _gone(self, method: str, path: str, **query) -> bool:
        try:
            self.call(method, path, **query)
            return True
        except EngineError as refused:
            if refused.status == 404:
                return False
            raise


def _labels(labels: dict[str, str | None]) -> list[str]:
    return [name if value is None else f"{name}={value}" for name, value in labels.items()]
