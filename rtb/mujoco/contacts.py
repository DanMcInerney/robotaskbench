"""Contacts: who touches whom, from MuJoCo's contact list, mapped to entity names.

Entities are the robots, their attachments (`a/balloon`), every mover and every loose object, in that order; each geom
belongs to at most one. After each physics step `collect` adds the entity pairs touching (a pair is a set, so two robots
touching are one contact, not one per robot), whether each robot touches static geometry other than the floor (a wall,
furniture, the ceiling; another robot is not static; nor, at a station, the board and the tray its arm works on:
`worked`), and whether each loose object touches static geometry, the floor and the board included (what bears it when
no robot does: `held`). The plant clears them at the start of each `step` call, so a touch between runner ticks is not
lost.
"""

from __future__ import annotations

from typing import Iterable

import mujoco
import numpy as np

from ..actors.movers import MoverSet
from .movers import body_name


class Contacts:
    def __init__(self, model: mujoco.MjModel, robot_bodies: dict[str, set[int]], movers: MoverSet,
                 object_bodies: dict[str, int], attachments: dict[str, tuple[str, int]] | None = None,
                 worked: Iterable[int] = (), gripper_bodies: dict[str, set[int]] | None = None):
        """`attachments`: each robot's attachments (rtb/mujoco/attachments.py), by entity, with the robot's entity and
        the attachment's body. An attachment is an entity of its own after the robots; it never touches its own robot
        or that robot's other attachments (the robot's own parts), and when it meets a wall or furniture its robot
        has (`static_touch`), as when its stalk or mast does. `worked`: the static geoms a robot works on, which its
        touch of is no static touch, as the floor's is not: a station's board and tray (rtb/mujoco/stations.py).
        `gripper_bodies`: optional per-robot end-effector/jaw/finger body IDs used to restrict `held` grasps away
        from wheels/chassis."""
        attachments = attachments or {}
        mover_names = [mv.name for mv in movers]
        self.robots = list(robot_bodies)
        self.objects = list(object_bodies)
        self.names = [*self.robots, *attachments, *mover_names, *object_bodies]
        body_entity = np.full(model.nbody, -1, dtype=int)
        for i, bodies in enumerate(robot_bodies.values()):
            for b in bodies:
                body_entity[b] = i
        for i, (_, b) in enumerate(attachments.values(), start=len(self.robots)):
            body_entity[b] = i
        start = len(self.robots) + len(attachments)
        for i, name in enumerate(mover_names, start=start):
            body_entity[model.body(body_name(name)).id] = i
        for i, b in enumerate(object_bodies.values(), start=start + len(mover_names)):
            body_entity[b] = i
        self.geom_entity = body_entity[model.geom_bodyid]
        # Per-geom gripper mask (`geom_gripper_robot[g] = robot_idx` if geom belongs to a gripper/jaw/finger body)
        self.has_gripper_filter: dict[str, bool] = {}
        geom_grip = np.full(model.ngeom, -1, dtype=int)
        if gripper_bodies:
            for i, robot in enumerate(self.robots):
                gb = gripper_bodies.get(robot)
                if gb:
                    self.has_gripper_filter[robot] = True
                    for g_id in range(model.ngeom):
                        if int(model.geom_bodyid[g_id]) in gb:
                            geom_grip[g_id] = i
        self.geom_gripper_robot = geom_grip
        # whose each entity is, as an index: a robot its own, an attachment its robot's, everything else its own
        self.owner = np.arange(len(self.names))
        for i, (robot, _) in enumerate(attachments.values(), start=len(self.robots)):
            self.owner[i] = self.robots.index(robot)
        self.floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")  # -1 when the world has none
        # the static geoms whose touch is no robot's static touch: the floor, and what a station's arm works on
        self.unbumped = np.zeros(model.ngeom, dtype=bool)
        self.unbumped[[g for g in (self.floor, *worked) if g >= 0]] = True
        self.first_object = start + len(mover_names)
        self.clear()

    def clear(self) -> None:
        self.pairs: set[frozenset[str]] = set()
        self.static_touch = dict.fromkeys(self.robots, False)
        self.object_static = dict.fromkeys(self.objects, False)
        self.gripper_objects: dict[str, set[str]] = {r: set() for r in self.robots if self.has_gripper_filter.get(r)}

    def collect(self, data: mujoco.MjData) -> None:
        n = data.ncon
        if not n:
            return
        g = data.contact.geom[:n]
        g1, g2 = g[:, 0], g[:, 1]
        e1, e2 = self.geom_entity[g1], self.geom_entity[g2]
        o1 = np.where(e1 >= 0, self.owner[e1], -1)
        o2 = np.where(e2 >= 0, self.owner[e2], -1)
        both = (e1 >= 0) & (e2 >= 0) & (o1 != o2)
        for a, b in set(zip(e1[both].tolist(), e2[both].tolist())):
            self.pairs.add(frozenset((self.names[a], self.names[b])))
        if self.gripper_objects:
            gr1, gr2 = self.geom_gripper_robot[g1], self.geom_gripper_robot[g2]
            mask1 = (gr1 >= 0) & (e2 >= self.first_object)
            mask2 = (gr2 >= 0) & (e1 >= self.first_object)
            for ri, oi in zip(gr1[mask1].tolist(), e2[mask1].tolist()):
                self.gripper_objects[self.robots[ri]].add(self.names[oi])
            for ri, oi in zip(gr2[mask2].tolist(), e1[mask2].tolist()):
                self.gripper_objects[self.robots[ri]].add(self.names[oi])
        for i, robot in enumerate(self.robots):
            if not self.static_touch[robot]:
                robot_static = (((o1 == i) & (e2 < 0) & ~self.unbumped[g2])
                                | ((o2 == i) & (e1 < 0) & ~self.unbumped[g1]))
                self.static_touch[robot] = bool(robot_static.any())
        # Direct static support on loose objects + transitive propagation across stacked loose objects
        for i, name in enumerate(self.objects, start=self.first_object):
            if not self.object_static[name]:
                self.object_static[name] = bool((((e1 == i) & (e2 < 0)) | ((e2 == i) & (e1 < 0))).any())
        if len(self.objects) > 1:
            oo = (e1 >= self.first_object) & (e2 >= self.first_object) & (e1 != e2)
            if oo.any():
                adj: dict[str, set[str]] = {}
                for a, b in zip(e1[oo].tolist(), e2[oo].tolist()):
                    na, nb = self.names[a], self.names[b]
                    adj.setdefault(na, set()).add(nb)
                    adj.setdefault(nb, set()).add(na)
                changed = True
                while changed:
                    changed = False
                    for na, nbrs in adj.items():
                        if not self.object_static[na] and any(self.object_static[nb] for nb in nbrs):
                            self.object_static[na] = True
                            changed = True
