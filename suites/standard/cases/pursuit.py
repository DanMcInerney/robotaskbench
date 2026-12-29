"""Privileged flight reference. Climb first, then trail the car, turning no faster than the drone can in the air. Stay
in the street corridor past Carew Tower."""

import math

import numpy as np

from rtb.core.agents import Agent

TRAIL_M, HEIGHT_M = 10.5, 6.0
LEAD_M = 8.0  # how far from the drone the next setpoint may lie
TURN_RAD = 0.06  # the most the heading asked for changes in one decision


class Pursuit(Agent):
    privileged = True

    def reset(self, case, world, obs):
        self.west = float(world.spot("carew_s")[0])
        self.start = self.yaw = None
        self.up = False

    def act(self, obs, truth=None):
        here, car = np.array(truth.pos["robot"]), np.array(truth.pos["suspect_car"])
        if self.start is None:
            self.start, self.yaw = here[:2], float(truth.robot("robot", "yaw", 0.0))
        self.up = self.up or here[2] > HEIGHT_M - 1.0
        if not self.up:
            return [dict(verb="move_to_point", x=float(self.start[0]), y=float(self.start[1]), z=HEIGHT_M, yaw=self.yaw)]
        away = here[:2] - car[:2]
        gap = float(np.linalg.norm(away))
        turn = math.remainder(math.atan2(-away[1], -away[0]) - self.yaw, math.tau)
        self.yaw += min(TURN_RAD, max(-TURN_RAD, turn))
        step = away * (TRAIL_M / max(gap, 1e-3) - 1.0)
        x, y = map(float, here[:2] + step * min(1.0, LEAD_M / max(float(np.linalg.norm(step)), 1e-3)))
        return [dict(verb="move_to_point", x=max(self.west, x) if here[1] < 36 else x, y=y, z=HEIGHT_M, yaw=self.yaw)]
