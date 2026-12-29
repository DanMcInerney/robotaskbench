"""The furniture and machines with moving parts of a compiled scene, by name (rtb/objects/articulated.py builds them)."""

from __future__ import annotations

import mujoco

PREFIX = "articulated/"


class Articulated:
    """`joints`: each one's joints, by name, as their places in `qpos`. `bodies`: its own. `handles`: its handle's site.
    `moving`: every body of theirs that a joint moves. `geoms`: all of theirs."""

    def __init__(self, model: mujoco.MjModel):
        def parts(count: int, of):
            for i in range(count):
                if (name := of(i).name).startswith(PREFIX):
                    yield i, name.split("/", 2)[1:]

        self.joints: dict[str, dict[str, int]] = {}
        for j, (name, joint) in parts(model.njnt, model.joint):
            self.joints.setdefault(name, {})[joint] = int(model.jnt_qposadr[j])
        self.bodies = {part[0]: b for b, part in parts(model.nbody, model.body) if len(part) == 1}
        self.moving = [b for b, _ in parts(model.nbody, model.body) if model.body_jntnum[b]]
        self.handles = {part[0]: s for s, part in parts(model.nsite, model.site) if part[1:] == ["handle"]}
        self.geoms = [g for g, _ in parts(model.ngeom, model.geom)]
