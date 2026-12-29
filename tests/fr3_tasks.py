"""What the Franka FR3's tests share. Not a test file. `Script` does the arm's two missions, the workshop's kitting and
the swinging canister, through the arm's own pilot, told where everything is. It shows that the arm, its hand and the
place can do the work within the limits, not that a solver can by the cameras."""

from __future__ import annotations

import math

import numpy as np

from rtb.core.agents import Agent
from rtb.robots.franka_fr3.arm import Arm, hand_down
from rtb.robots.franka_fr3.body import JOINTS

UP = np.array([0.0, 0.0, 1.0])
LEAD_S = 0.12  # from a joint target to the arm being there


class Script(Agent):
    name, privileged, closes = "fr3-script", True, False

    def __init__(self, plant):
        self.plant = plant

    def reset(self, case, world, obs):
        self.case, self.obs, self.truth, self.until, self.seen = case, obs, None, None, []
        kit = self.plant.adapters["robot"]
        self.base, self.yaw = np.array(kit.base_pos), kit.base_yaw
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.turned = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        self.steps = self.kit_parts() if "kitting" in case.id else self.pluck()

    def next_task(self, case, world, obs):
        self.obs, self.until, self.steps = obs, None, self.press_button()

    def act(self, obs, truth=None):
        self.obs, self.truth = obs, truth
        if self.until is not None and not self.until(obs) and obs["t"] < self.gives_up:
            return []
        self.until, command = next(self.steps, (lambda _: False, None))
        self.gives_up = obs["t"] + 8.0
        return [command] if command else []

    # ---- what a step is: when it has ended, and the command it begins with
    def wait(self, seconds, command=None):
        end = self.obs["t"] + seconds
        yield (lambda obs: obs["t"] >= end), command

    def go(self, p, yaw, line=False, **frame):
        yield (lambda obs: obs["arrived"]), {"verb": "move_hand_to", "x": float(p[0]), "y": float(p[1]), "z": float(p[2]),
                                             "yaw": yaw, "line": line, **frame}

    def open(self, width=0.08):
        yield from self.wait(1.0, {"verb": "grip", "close": False, "width": width})

    def close(self, force):
        yield from self.wait(1.0, {"verb": "grip", "close": True, "force": force})

    def at(self, name):
        return np.array(self.truth.pos[name])

    def axes(self, name):
        return self.plant.data.xmat[self.plant.object_bodies[name]].reshape(3, 3).copy()

    # ---- the workshop
    def kit_parts(self):
        yield from self.wait(1.0)
        ahead = self.turned[:, 0]
        # the drawer by its handle: the fingers close along the pull, and the hand leans back 20 degrees from the cabinet
        c, s = math.cos(math.radians(-20)), math.sin(math.radians(-20))
        lean = self.turned @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1.0]])
        away, frame, handle = -lean[:, 2], {"frame": lean.tolist()}, self.at("parts_drawer/handle") + 0.006 * UP
        yield from self.go(handle + 0.12 * away, self.yaw, **frame)
        yield from self.open(0.027)  # the gap behind the handle is 33 mm
        yield from self.go(handle, self.yaw, True, **frame)
        yield from self.close(40.0)
        handle = handle - 0.09 * ahead
        yield from self.go(handle, self.yaw, True, **frame)
        yield from self.open(0.027)
        yield from self.go(handle + 0.10 * away, self.yaw, True, **frame)
        tray = self.base + self.turned @ np.array([0.24, 0.24, 0.0])
        for name, along, least in (("yellow_part", -0.03, 0), ("red_part", 0.03, 45)):
            p, x = self.at(name), self.axes(name)[:, 0]
            turn = (math.degrees(math.atan2(x[1], x[0]) - self.yaw) - least) % 90 + least  # on the faces with room for the hand
            # the yellow part lies between the cabinet and the button: the hand leans off whichever its width is over
            lean = 0.0 if name == "red_part" else math.radians(15 if turn < 45 else -15)
            face = self.yaw + math.radians(turn - 180)
            c, s, frame = math.cos(lean), math.sin(lean), hand_down(face)
            frame = {"frame": (frame @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])).tolist()}
            yield from self.go(p + 0.14 * UP, face, **frame)
            yield from self.open(0.06)
            yield from self.go(p + 0.008 * UP, face, True, **frame)
            yield from self.close(30.0)
            yield from self.go(p + 0.16 * UP, face, True, **frame)
            q = tray + self.turned @ np.array([along, 0.01, 0.0])
            yield from self.go(q + 0.16 * UP, self.yaw - math.pi / 2)
            yield from self.go(q + 0.024 * UP, self.yaw - math.pi / 2, True)
            yield from self.open()
            yield from self.go(q + 0.16 * UP, self.yaw - math.pi / 2, True)

    def press_button(self):
        yield from self.wait(0.3)
        yaw = self.yaw - math.pi / 2
        yield from self.open()
        yield from self.go(self.at("hand") + 0.14 * UP, yaw, True)
        yield from self.close(20.0)
        button = self.at("qa_button/handle")
        yield from self.go(button + 0.10 * UP, yaw)
        yield from self.go(button - 0.010 * UP, yaw, True)
        yield from self.wait(0.5)
        yield from self.go(button + 0.10 * UP, yaw, True)

    # ---- the canister on its pendulum
    def ahead(self, seconds):
        """Where the canister will be, from its last six places."""
        seen = np.array(self.seen[-6:])
        t = seen[:, 0] - self.obs["t"] - seconds
        return np.array([np.polyval(np.polyfit(t, seen[:, k], 2), 0.0) for k in (1, 2, 3)])

    def follow(self, above):
        """One tick of the hand over the canister, `above` it."""
        self.seen.append((self.obs["t"], *self.at("alloy_canister")))
        self.aim = self.ahead(LEAD_S) + above * UP
        yield from self.joints()

    def joints(self):
        q = self.ik.solve(self.aim, hand_down(self.yaw + math.radians(60)), self.q)
        assert q is not None, f"{self.aim} is out of the arm's reach"
        self.q = np.clip(q, self.q - 0.08, self.q + 0.08)
        yield (lambda obs: True), {"verb": "joints", **dict(zip(JOINTS, map(float, self.q)))}

    def pluck(self):
        yaw = self.yaw + math.radians(60)  # the hand's camera away from the rod
        yield from self.wait(3.0)
        yield from self.go(self.at("alloy_canister") + 0.15 * UP, yaw)
        self.ik, self.q = Arm(self.base, self.yaw), self.plant.adapters["robot"].joints()
        yield from self.wait(0.0)
        for _ in range(6):
            self.seen.append((self.obs["t"], *self.at("alloy_canister")))
            yield from self.wait(0.0)
        for _ in range(80):
            yield from self.follow(0.15)
        for k in range(40):
            yield from self.follow(0.15 - 0.145 * (1 - math.cos(math.pi * k / 40)) / 2)
        while self.axes("alloy_canister")[2, 2] < math.cos(math.radians(5.0)):  # until it swings through level
            yield from self.follow(0.005)
        yield (lambda obs: True), {"verb": "grip", "close": True}
        for _ in range(10):
            yield from self.follow(0.005)
        for _ in range(24):
            self.aim = self.aim + 0.005 * UP
            yield from self.joints()
        tray = self.base + self.turned @ np.array([0.26, 0.30, 0.0])
        yield from self.go(tray + 0.20 * UP, yaw)
        yield from self.go(tray + 0.044 * UP, yaw, True)
        yield from self.go(tray + 0.039 * UP, yaw, True)  # its foot pressed flat
        yield from self.open()
        yield from self.go(tray + 0.18 * UP, yaw, True)
