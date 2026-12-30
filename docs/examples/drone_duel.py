"""The two scripted flights in the balloon duel. Edit either route and run again to save a new replay."""

from rtb.core.agents import Agent
from rtb.core.case import load_case
from rtb.core.runner import episode_dir
from rtb.record.watch import write_watch
from rtb.trial.step_locked import run_step_locked

# Seconds from takeoff, x, y, height (metres), heading (radians). Each drone turns as it flies.
ROUTES = {
    "a": [(0, 35.1, 4.5, 1.35, 0.3), (1.45, 39.2, 6.4, 1.73, 0), (2.8, 40.7, 8.2, 1.35, 1.45),
          (3.8, 39.6, 10.8, 1.6, 2.6), (5.1, 39.15, 11.7, 1.25, 3.06)],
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
    case = load_case("cv-drone-duel")
    folder = episode_dir(case, 0, "scripted")
    result = run_step_locked(case, agent={"a": Flight(), "b": Flight()}, camera=True, out_dir=folder)
    winner = result["outcome"]
    print(f"Drone {winner.upper()} wins at {result['decided_t']:.2f} s" if winner in ("a", "b") else winner)
    print(write_watch(folder))
