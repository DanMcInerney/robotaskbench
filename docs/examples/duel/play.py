"""Balloon tag in simulation. Run from the checkout with `uv run python -m docs.examples.duel.play`.

Each script follows its own timed routine. MuJoCo and the simulated firmware determine
the actual flight paths. The first pellet that strikes the other marker wins.
"""

import argparse
import json
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import numpy as np

from rtb.core.agents import Agent
from rtb.core.case import load_case
from rtb.core.runner import run_match
from rtb.mujoco.plant import MujocoPlant


class BalloonMatch(MujocoPlant):
    """Count hits on the marker balloons alone, just for this example."""

    def __init__(self, video, stack):
        super().__init__()
        self.video = video
        self.stack = stack
        self.spectator = None

    def reset(self, case, seed):
        observation = super().reset(case, seed)
        pellets = self.pellets
        # Keep the contact map used by the rest of the simulation intact.
        pellets.geom_entity = pellets.geom_entity.copy()
        for side, target in pellets.targets.items():
            # Body geometry can still block a shot. Only the marker gets the scoring label.
            pellets.targets[side] = replace(target, radius=0.0)
            own = np.flatnonzero(np.isin(self.model.geom_bodyid, list(target.bodies)))
            pellets.geom_entity[own] = -1
            marker, = (g for g in own if self.model.geom(g).name.endswith("marker"))
            pellets.solid[marker] = True
            pellets.geom_entity[marker] = pellets.names.index(side)
        if self.video:
            from .film import Spectator

            self.spectator = Spectator(self, seed, self.video, self.stack)
        self.shots = {}
        return observation

    def step(self, dt):
        super().step(dt)
        if self.spectator:
            self.spectator.capture(self)
        for shot in self.pellets.flights:
            self.shots[shot.shooter, shot.t0] = {
                "side": shot.shooter,
                "fired_s": round(shot.t0, 3),
                "hit": shot.struck,
                "stopped_s": round(shot.stopped_t, 3) if shot.stopped_t is not None else None,
            }


class FlightScript(Agent):
    speaks = "raw"

    def __init__(self, name, height, moves, shots):
        self.name = name
        self.events = [(0, dict(verb="takeoff", absolute_height_m=height, duration_s=2.0))]
        for start, x, y, z, yaw, duration in moves:
            self.events.append((start, dict(verb="go_to", x=x, y=y, z=z, yaw=yaw, duration_s=duration)))
        for when in shots:
            self.events.append((when, dict(verb="set_param", name="launcher.fire", value=1)))
        self.events.sort(key=lambda event: event[0])

    def reset(self, case, world, obs):
        self.index = 0

    def act(self, obs, truth=None):
        commands = []
        while self.index < len(self.events) and self.events[self.index][0] <= obs["t"] + 1e-6:
            commands.append(self.events[self.index][1])
            self.index += 1
        return commands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, help="record the RTB spectator camera to a new MP4")
    parser.add_argument("--record", type=Path, help="save the RTB trial record in a new directory")
    args = parser.parse_args()
    for path in (args.video, args.record):
        if path is not None:
            if path.exists():
                parser.error(f"output already exists: {path}")
            path.parent.mkdir(parents=True, exist_ok=True)

    # Each line gives a start time, local x/y/z, yaw and duration in seconds.
    left = FlightScript("left", 0.85, [
        (2.10, 0.17, 0.30, 1.15, -0.18, 1.25),
        (3.55, 0.33, -0.12, 0.86, 0.07, 1.35),
        (5.28, 0.08, -0.30, 1.06, 0.45, 1.20),
        (6.60, 0.21, 0.08, 1.24, -0.25, 1.55),
    ], shots=[3.35, 5.14, 7.22])
    right = FlightScript("right", 1.03, [
        (2.35, 0.22, -0.10, 0.92, -0.22, 1.55),
        (4.03, -0.04, 0.02, 0.88, 0.25, 1.23),
        (5.51, 0.12, -0.20, 0.90, 0.57, 1.32),
        (7.23, 0.25, -0.10, 1.02, 0.0, 1.10),
    ], shots=[3.76, 5.39, 6.95])

    case = load_case(Path(__file__).with_name("case.yaml"))
    with ExitStack() as stack:
        plant = BalloonMatch(args.video, stack)
        stack.callback(plant.close)
        result = run_match(plant, case, 0, left, right, control_dt=0.01, out_dir=args.record)
        if plant.spectator:
            plant.spectator.hold()
        print(json.dumps({
            "players": {"a": left.name, "b": right.name},
            "status": result["status"],
            "outcome": result["outcome"],
            "decided_by": result["decided_by"],
            "shots": list(plant.shots.values()),
        }, indent=2))


if __name__ == "__main__":
    main()
