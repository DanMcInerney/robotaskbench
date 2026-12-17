"""Privileged flight reference. Stay in the street corridor past Carew Tower."""

import math

from rtb.core.agents import Agent


class Pursuit(Agent):
    privileged = True

    def reset(self, case, world, obs):
        self.west = float(world.spot("carew_s")[0])

    def act(self, obs, truth=None):
        x, y, _ = truth.pos["robot"]
        tx, ty, _ = truth.pos["suspect_car"]
        yaw = math.atan2(ty - y, tx - x)
        ahead = float(tx - 10.5 * math.cos(yaw))
        return [dict(verb="move_to_point", x=max(self.west, ahead) if y < 36 else ahead,
                     y=float(ty - 10.5 * math.sin(yaw)), z=6.0, yaw=yaw)]
