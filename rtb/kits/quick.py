"""Quick mode: a built-in robot in this process alone, faster than the clock, without its maker's software. It is for
trying a case out, tests and sweeps, never for a score: its reports say `direct_dev_proxy`.

An arm is its real body, servos and all, under a stand-in for its maker's program (`WithoutComputer`). A robot whose
software is most of it is its real body, driven as a robot from a folder is (`Driven`).
"""

from __future__ import annotations

import json
import math

from ..hosts.realtime.kit import Moment
from ..mujoco.robots.imported import ImportedRobot
from ..robots.traits import RobotTraits
from .base import KitAdapter


class Relay:
    """In place of a robot's computer and its program: `tick` acts on the lines sent, and answers with the joints."""

    PERIOD_S = 1 / 30

    def __init__(self, kit):
        self.kit, self.asked, self.out, self.due_s, self.sent, self.lost = kit, {}, b"", 0.0, 0, 0

    def act(self, asked: dict[str, float], t: float) -> None:
        raise NotImplementedError

    def joints(self) -> dict[str, float]:
        raise NotImplementedError

    def tick(self, t: float) -> None:
        if t >= self.due_s - 1e-9:
            self.due_s += self.PERIOD_S * max(1, math.floor((t - self.due_s) / self.PERIOD_S) + 1)
            asked, self.asked = self.asked, {}
            self.act(asked, t)
            self.answer()

    def answer(self) -> None:
        self.out += (json.dumps(self.joints()) + "\n").encode()

    def send(self, line: bytes) -> None:
        self.asked.update(json.loads(line))
        self.sent += 1

    def take(self) -> bytes:
        out, self.out = self.out, b""
        return out

    def flush(self) -> None:
        pass

    def report(self) -> dict:
        return {"sent": self.sent, "lost": self.lost}

    def close(self) -> None:
        pass


class WithoutComputer:
    """Before a robot's own `Kit`: the same body, with `Computer` in place of its computer."""

    on_wall_clock = False  # though its kit's is True
    quick = True
    Computer: type
    computer = None  # until an episode starts: off

    def __init__(self, options=None):
        super().__init__({**(options or {}), "relay": True})

    def ring_pictures(self, crossing):
        return None

    def start(self, case, seed: int) -> None:
        self.sense_body()
        self.computer = self.relay = self.Computer(self)

    def control(self, t: float) -> None:
        self.sense_body()
        if self.computer is not None:
            self.computer.tick(t)
        self.step_body(Moment(round(t / self.control_dt), round(t * 1e9)))

    def report(self) -> dict:
        return {"direct_dev_proxy": True, "kit": self.name}


class Driven(ImportedRobot):
    """A built-in robot's own body and cameras, moved and sensing by `TRAITS`. It takes RTB's own verbs."""

    quick = True
    TRAITS: dict
    Kit: type

    def __init__(self, options=None):
        self.kit = kit = self.Kit(options)
        super().__init__(RobotTraits(name=kit.name, root_body=kit.root, footprint_radius_m=kit.radius, height_m=2 * kit.half_height, **self.TRAITS),
                         kit.options)
        self.capabilities = {*kit.capabilities, "base.planar"}
        for name in ("hands", "hand_material", "feet", "foot_material", "own_contacts", "camera_mount",
                     "camera_housing", "camera_latency_s", "camera_body", "camera_frame", "camera_views", "view_poses",
                     "view_fields"):
            setattr(self, name, getattr(kit, name))

    def build(self, scene, prefix, pos, yaw):
        self.kit.build(scene, prefix, pos, yaw)

    def bind(self, model, data, prefix, rng):
        KitAdapter.bind(self.kit, model, data, prefix, rng)
        super().bind(model, data, prefix, rng)

    def report(self) -> dict:
        return {"direct_dev_proxy": True, "kit": self.name}

    @property
    def camera_name(self) -> str:
        return self.kit.camera_name

    def camera_config(self, option):
        return KitAdapter.camera_config(self.kit, option)
