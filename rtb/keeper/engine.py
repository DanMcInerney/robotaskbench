"""Docker's engine over its socket, with the standard library alone: a listing takes under 1 ms (measured), where a
`docker` command takes 16 to 53 ms. The paths name no version: the engine answers at its own (1.25 or later).

A refusal is an `EngineError`, and no answer in time an `OSError`."""

from __future__ import annotations

import http.client
import json
import socket
import time
import urllib.parse

SOCKET = "/var/run/docker.sock"
CALL_S = 20.0  # the engine answers these in milliseconds, or is stopped


class EngineError(RuntimeError):
    """The engine refused a call: the HTTP `status`, and what it `said`."""

    def __init__(self, status: int, said: str, call: str):
        super().__init__(f"Docker refused {call}: {status} {said}")
        self.status, self.said = status, said


class _Connection(http.client.HTTPConnection):

    def __init__(self, path: str, timeout: float):
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._path)
        self.sock = sock


class Engine:
    """Docker's engine at `path`. Each call has its own connection, since the engine closes an idle one."""

    def __init__(self, path: str = SOCKET, timeout_s: float = CALL_S):
        self.path, self.timeout_s = path, timeout_s

    def call(self, method: str, path: str, body: dict | None = None, **query):
        asked = {k: json.dumps(v) if isinstance(v, (dict, list)) else str(v) for k, v in query.items() if v is not None}
        url = path + ("?" + urllib.parse.urlencode(asked) if asked else "")
        data = None if body is None else json.dumps(body).encode("utf-8")
        connection = _Connection(self.path, self.timeout_s)
        try:
            connection.request(method, url, body=data, headers={"Content-Type": "application/json"} if data else {})
            answer = connection.getresponse()
            raw = answer.read()
        except http.client.HTTPException as why:  # an answer cut short, or not HTTP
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
        """Every container, running or not, with these `labels` (None: whatever its value)."""
        return self.call("GET", "/containers/json", all="true", filters={"label": _labels(labels)})

    def volumes(self, labels: dict[str, str | None]) -> list[dict]:
        return self.call("GET", "/volumes", filters={"label": _labels(labels)}).get("Volumes") or []

    def networks(self, labels: dict[str, str | None]) -> list[dict]:
        return self.call("GET", "/networks", filters={"label": _labels(labels)})

    def inspect(self, container: str) -> dict | None:
        try:
            return self.call("GET", f"/containers/{container}/json")
        except EngineError as refused:
            if refused.status == 404:
                return None
            raise

    def info(self) -> dict:
        return self.call("GET", "/info")

    def wrote(self, container: str, timeout_s: float) -> int | None:
        """The bytes a container has written of its own (`SizeRw`), None if there is none. The engine walks its files,
        and a file removed meanwhile ends the walk in an error, so it is asked again in the time left."""
        until = time.monotonic() + timeout_s
        while (left := until - time.monotonic()) > 0:
            try:
                return int(Engine(self.path, left).call("GET", f"/containers/{container}/json", size="true")
                           .get("SizeRw") or 0)
            except EngineError as refused:
                if refused.status == 404:
                    return None
                if "no such file" not in str(refused):
                    raise
            time.sleep(0.05)
        raise TimeoutError(f"no count of {container} in {timeout_s:g} s")

    # ---------------------------------------------------------------------------------------------- what it changes
    def place(self, container: str, cpus: str | None = None, weight: int | None = None) -> None:
        """Move a container to `cpus` ("5-9,15"), and give it `weight` (`CpuShares`)."""
        body = {**({} if cpus is None else {"CpusetCpus": cpus}), **({} if weight is None else {"CpuShares": weight})}
        if body:
            self.call("POST", f"/containers/{container}/update", body)

    def remove_container(self, container: str) -> bool:
        """Remove a container by force, with its unnamed volumes; whether there was one."""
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
