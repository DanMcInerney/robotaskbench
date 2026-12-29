"""Docker as a trial uses it, for a test that starts no container."""

from __future__ import annotations

import contextlib
import json
import subprocess
import threading
import time
from pathlib import Path

from keeper_standin import KeeperHere

from rtb.core.ending import Telling, telling
from rtb.hosts import docker_cli, gpus
from rtb.hosts.realtime import AGENT_SET
from rtb.hosts.room import BootFailed
from rtb.keeper.wire import TRIAL
from rtb.trial import boxes, stack, wiring
from rtb.trial import trial as seal


def after(args: tuple, flag: str) -> str:
    return args[args.index(flag) + 1]


def world_fails_to_boot(out: Path) -> None:
    """What a world whose robot doesn't boot leaves in its folder, by its own writer."""
    with contextlib.suppress(BootFailed), telling(out):
        raise BootFailed("gap_missed")


class Daemon:
    """In `docker_cli.docker`'s place, as Docker 29.6 treats what a trial makes: `run -d` makes its container even when
    its start then fails, a name in use is refused, and a network with a container on it is not removed. What carries a
    trial's label goes when the test's keeper is asked to remove it (`removed`), and `calls` are the commands it was
    given. A command for which `fails(args)` is true fails, after making what it makes.

    Its worlds are ready at once, or on the real-time host once the trial has let its agent in. Then, `result_s` later,
    a world writes `result` and runs on, or where it `dies` is gone. The first `boots_failing` end by `BootFailed`."""

    def __init__(self, monkeypatch, out: Path, *, fails=lambda args: False, boots_failing: int = 0,
                 result: dict | None = None, result_s: float = 0.3, dies: bool = False):
        self.out, self.fails, self.boots_failing = out, fails, boots_failing
        self.result, self.result_s, self.dies = result, result_s, dies
        self.calls: list[tuple] = []
        self.kinds: dict[str, str] = {}  # each thing there is: container, network or volume
        self.networks: dict[str, set[str]] = {}  # each container's
        self.trial: dict[str, str] = {}  # whose each thing is, by its trial's label
        self.worlds: list[str] = []
        self.removed: list[str] = []
        KeeperHere.active.docker = self
        monkeypatch.setattr(docker_cli, "docker", self)
        monkeypatch.setattr(boxes, "equip", lambda box: None)
        monkeypatch.setattr(stack, "_windows", lambda: False)
        monkeypatch.setattr(gpus, "_FOUND", [])
        monkeypatch.setattr(seal, "build", lambda *names, **how: None)
        monkeypatch.setattr(seal, "prepare_camera", lambda case, seed: None)

    def __call__(self, *args, check=True, stderr=False, timeout=None) -> str:
        self.calls.append(args)
        kind = {("run", "-d"): "container", ("network", "create"): "network", ("volume", "create"): "volume"}.get(
            args[:2])
        if kind is not None:
            name = after(args, "--name") if kind == "container" else args[-1]
            if name in self.kinds:
                return self._refuse(args, 125, f'Conflict. The {kind} name "/{name}" is already in use', check)
            self.kinds[name] = kind
            labels = dict(b.split("=", 1) for a, b in zip(args, args[1:]) if a == "--label")
            self.trial[name] = labels.get(TRIAL, "")
            if kind == "container":
                self.networks[name] = {b for a, b in zip(args, args[1:]) if a == "--network"}
                self.worlds += [name] if name.startswith("rtb-world-") else []
        if self.fails(args):
            return self._refuse(args, 127, "it failed", check)
        if kind == "container":
            if name in self.worlds:
                self.start_world(name, args)
            return "f" * 64
        if args[:2] == ("network", "connect"):
            self.networks[args[-1]].add(args[-2])
        if args[0] == "logs":
            return self.log(args[1])
        if args[0] == "inspect" and "{{.State." in args[2]:
            if args[3] not in self.kinds:
                return self._refuse(args, 1, f"no such object: {args[3]}", check)
            said = args[2]
            for field, value in zip(("Running", "ExitCode", "OOMKilled"), self.state(args[3])):
                said = said.replace("{{.State.%s}}" % field, str(value).lower())
            return said
        if args[0] == "inspect":
            net = args[2].split('"')[1]
            address = f"10.{1 + net.endswith('-b')}.0.{7 if 'robot' in args[3] else 9}"
            return " ".join([address] * ("IPAddress" in args[2]) + ["02:42:0a:00:00:07"] * ("MacAddress" in args[2]))
        if args[0] == "exec" and "grep" in args[-1]:
            return f"{wiring.NET_DEVICES}/eth0/address"
        if args[0] == "exec" and args[-1] == "/etc/resolv.conf":
            return "nameserver 127.0.0.11\n# ExtServers: [1.1.1.1]\n"
        return ""

    def _refuse(self, args: tuple, code: int, why: str, check: bool) -> str:
        if check:
            raise subprocess.CalledProcessError(code, ["docker", *args], output="", stderr=why)
        return ""

    def _failed_boot(self, world: str) -> bool:
        return world in self.worlds[:self.boots_failing]

    def start_world(self, name: str, args: tuple) -> None:
        if self._failed_boot(name):
            world_fails_to_boot(self.out)
        elif after(args, "--network") == "none":  # a real-time one
            threading.Thread(target=self._world, args=(args,), daemon=True).start()
        else:
            Telling(self.out).ready({})

    def _world(self, args: tuple) -> None:
        deadline = time.monotonic() + 20
        while not (self.out / AGENT_SET).exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        Telling(self.out).ready({"tasks": dict(b.split("=", 1) for a, b in zip(args, args[1:]) if a == "--tasks")})
        if self.result is not None:
            time.sleep(self.result_s)
            (self.out / "world" / "result.json").write_text(json.dumps(self.result), encoding="utf-8")

    def state(self, name: str) -> tuple[bool, int, bool]:
        """Whether the container runs, its exit code, and whether the kernel killed a process of it for memory."""
        if self._failed_boot(name):
            return False, 2, False
        gone = self.dies and name in self.worlds and (self.out / "world" / seal.READY).exists()
        return not gone, int(gone), False

    def log(self, name: str) -> str:
        return "the world's last words"

    def runs(self) -> dict[str, tuple]:
        """The command that ran each container."""
        return {after(args, "--name"): args for args in self.calls if args[0] == "run" and "--name" in args}

    def may_remove(self, containers: list[str]) -> bool:
        return True

    def on_remove(self, only: list[str] | None) -> None:
        """Called before the keeper removes a trial's things, or `only` those with these names."""

    def keeper_removes(self, trial: str, only: list[str] | None) -> tuple[list[str], list[str]]:
        """What was removed, and what could not be, each with why."""
        self.on_remove(only)
        mine = [name for name, whose in self.trial.items() if whose == trial and (only is None or name in only)]
        containers = [name for name in mine if self.kinds[name] == "container"]
        kept = set() if not containers or self.may_remove(containers) else set(containers)
        removed, left = [], [f"{name}: did not receive an exit event" for name in kept]
        for name in sorted(set(mine) - kept, key=lambda name: self.kinds[name]):  # the containers first
            if any(name in nets for nets in self.networks.values()):
                left.append(f"{name}: network {name} has active endpoints")
                continue
            for of in (self.kinds, self.networks, self.trial):
                of.pop(name, None)
            removed.append(name)
        self.removed += removed
        return removed, left
