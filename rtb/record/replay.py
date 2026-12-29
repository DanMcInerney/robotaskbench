"""A plant put back where a trial's record has everything (`world/poses.jsonl`), to draw it again."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .. import record
from .poses import POSES
from .reader import read_log


def _matrices(quats: np.ndarray) -> np.ndarray:
    w, x, y, z = quats.T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1).reshape(-1, 3, 3)


class Replay:
    """`plant`, built from the case and seed of the trial in `run`, at any moment of its record."""

    def __init__(self, plant, run: Path):
        self.plant, self.rows = plant, read_log(record.world(run) / POSES)
        if not self.rows:
            raise ValueError(f"{run} has no {POSES} with a line in it: the record a MuJoCo trial writes")
        self.ids, m = np.array(plant.drawn_bodies(), int), plant.model
        self.times = np.array([row["t"] for row in self.rows])
        self.bodies = np.array([row["bodies"] for row in self.rows], float)
        if self.bodies.shape[1] != len(self.ids):
            raise ValueError(f"{run}'s record has {self.bodies.shape[1]} bodies and its case builds {len(self.ids)}: the code "
                             "has changed since it was recorded")
        self.movers = [plant.mover_bodies.body_ids[mv.name] for mv in plant.movers]
        self._geoms, self._sites = _matrices(m.geom_quat), _matrices(m.site_quat)

    def at(self, t: float) -> None:
        """Puts everything where the record has it at `t`, partway between two of its lines."""
        m, d = self.plant.model, self.plant.data
        k = int(np.clip(np.searchsorted(self.times, t, "right") - 1, 0, len(self.times) - 1))
        n = min(k + 1, len(self.times) - 1)
        part = float(np.clip((t - self.times[k]) / (self.times[n] - self.times[k]), 0.0, 1.0)) if n > k else 0.0
        before, after = self.bodies[k], self.bodies[n]
        d.xpos[self.ids] = (1 - part) * before[:, :3] + part * after[:, :3]
        same = np.sign(np.sum(before[:, 3:7] * after[:, 3:7], axis=1, keepdims=True) + 1e-12)  # q and -q are one turn
        turned = (1 - part) * before[:, 3:7] + part * same * after[:, 3:7]
        d.xquat[self.ids] = turned / np.linalg.norm(turned, axis=1, keepdims=True)
        for body, (x, y, yaw), (x1, y1, yaw1) in zip(self.movers, self.rows[k]["movers"], self.rows[n]["movers"]):
            yaw += part * ((yaw1 - yaw + math.pi) % math.tau - math.pi)
            d.xpos[body] = (1 - part) * x + part * x1, (1 - part) * y + part * y1, m.body_pos[body][2]
            d.xquat[body] = math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)
        turns = _matrices(d.xquat)
        d.xmat[:] = turns.reshape(-1, 9)
        for of, pos, local, xpos, xmat in ((m.geom_bodyid, m.geom_pos, self._geoms, d.geom_xpos, d.geom_xmat),
                                           (m.site_bodyid, m.site_pos, self._sites, d.site_xpos, d.site_xmat)):
            xpos[:] = d.xpos[of] + np.einsum("nij,nj->ni", turns[of], pos)
            xmat[:] = (turns[of] @ local).reshape(-1, 9)
        d.time = t
