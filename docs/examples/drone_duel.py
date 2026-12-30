"""The two scripted flights in the camera tag clip. Edit either route and replay the match with rtb watch."""

from rtb.core.agents import Agent
from rtb.trial.step_locked import run_step_locked

# Seconds from takeoff, x, y, height (metres), heading (radians). Each drone turns as it flies.
ROUTES = {
    "a": [(0, 35.1, 4.5, 1.35, 0.3), (1.45, 39.2, 6.4, 1.73, 0), (2.8, 40.7, 8.2, 1.35, 1.45),
          (3.8, 39.6, 10.8, 1.6, 2.6), (5.1, 39.15, 11.7, 1.55, 3.14159)],
    "b": [(0, 39.3, 3.8, 0.77, 3.14), (1, 35.5, 6.5, 0.95, 2.6), (2.7, 34.9, 8.7, 1.6, 1.1),
          (3.9, 37.15, 11.7, 0.96, 0), (5.9, 37.15, 11.7, 0.96, 0.45)],
}


class Flight(Agent):
    name = "scripted"

    def reset(self, case, world, obs):
        self.route = ROUTES[case.side].copy()

    def act(self, obs, truth=None):
        if not self.route or obs["t"] + 1e-8 < self.route[0][0]:
            return []
        _, x, y, z, yaw = self.route.pop(0)
        return [{"verb": "move_to_point", "x": x, "y": y, "z": z, "yaw": yaw}]


if __name__ == "__main__":
    result = run_step_locked("cv-drone-duel", agent={"a": Flight(), "b": Flight()}, camera=True, out_dir="runs/duel")
    print(result["outcome"], result["decided_t"])
