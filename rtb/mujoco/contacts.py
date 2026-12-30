"""Who touches whom, from MuJoCo's contact list, by entity: the robots, their attachments, the movers and the loose
objects, in that order. `collect` adds a physics step's pairs, whether each robot bumps static geometry, and whether
each loose object is borne by it, the floor included. The plant clears them at the start of its `step`, so a touch
between two ticks is not lost.
"""

from __future__ import annotations

from typing import Iterable

import mujoco
import numpy as np

from ..actors.movers import MoverSet
from .movers import body_name
from .robots.base import Robot


class Contacts:
    def __init__(self, model: mujoco.MjModel, robots: dict[str, Robot], movers: MoverSet, object_bodies: dict[str, int],
                 worked: Iterable[int]):
        """`worked`: static geoms whose touch is no bump, as the floor's isn't. An attachment never touches its own
        robot, and when it meets a wall its robot has."""
        attached = {f"{entity}/{name}": (i, body) for i, (entity, robot) in enumerate(robots.items())
                    for name, body in robot.attachments.items()}
        self.robots, self.objects = list(robots), list(object_bodies)
        self.names = [*self.robots, *attached, *(mv.name for mv in movers), *self.objects]
        self.first_object = len(self.names) - len(self.objects)
        bodies = [*(robot.view.bodies for robot in robots.values()), *({body} for _, body in attached.values()),
                  *({model.body(body_name(mv.name)).id} for mv in movers), *({body} for body in object_bodies.values())]
        # by geom: whose it is, and the robot whose hand it is part of; or -1
        entity, hand = np.full(model.nbody, -1), np.full(model.nbody, -1)
        for i, own in enumerate(bodies):
            entity[list(own)] = i
        hands = {name: robot.hand_bodies() for name, robot in robots.items()}
        for i, own in enumerate(hands.values()):
            hand[own] = i
        self.geom_entity, self.geom_hand = entity[model.geom_bodyid], hand[model.geom_bodyid]
        self.handed = [name for name, own in hands.items() if own]  # the robots whose hands alone hold a thing
        # whose each entity is, as an index: a robot or a thing its own, an attachment its robot's
        self.owner = np.arange(len(self.names))
        # A released part (a free body) can hit a wall without its robot bumping into it.
        for i, (owner, body) in enumerate(attached.values(), start=len(robots)):
            if model.body_parentid[body] != 0:
                self.owner[i] = owner
        # the static geoms whose touch is no robot's bump
        self.unbumped = np.zeros(model.ngeom, dtype=bool)
        floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")  # -1 when the world has none
        self.unbumped[[g for g in (floor, *worked) if g >= 0]] = True
        self.clear()

    def clear(self) -> None:
        self.pairs: set[frozenset[str]] = set()
        self.static_touch = dict.fromkeys(self.robots, False)
        self.object_static = dict.fromkeys(self.objects, False)
        self.gripper_objects: dict[str, set[str]] = {robot: set() for robot in self.handed}

    def collect(self, data: mujoco.MjData) -> None:
        if not data.ncon:
            return
        first, names = self.first_object, self.names
        g1, g2 = data.contact.geom[:data.ncon].T
        e1, e2 = self.geom_entity[g1], self.geom_entity[g2]
        o1, o2 = np.where(e1 >= 0, self.owner[e1], -1), np.where(e2 >= 0, self.owner[e2], -1)
        met = (e1 >= 0) & (e2 >= 0) & (o1 != o2)
        self.pairs |= {frozenset((names[a], names[b])) for a, b in set(zip(e1[met].tolist(), e2[met].tolist()))}
        for hand, other in ((self.geom_hand[g1], e2), (self.geom_hand[g2], e1)):
            held = (hand >= 0) & (other >= first)
            for robot, thing in zip(hand[held].tolist(), other[held].tolist()):
                self.gripper_objects[self.robots[robot]].add(names[thing])
        for i, robot in enumerate(self.robots):
            if not self.static_touch[robot]:
                self.static_touch[robot] = bool((((o1 == i) & (e2 < 0) & ~self.unbumped[g2])
                                                 | ((o2 == i) & (e1 < 0) & ~self.unbumped[g1])).any())
        # what bears a loose object, itself or through the ones it is stacked on
        borne = self.object_static
        for i, name in enumerate(self.objects, start=first):
            if not borne[name]:
                borne[name] = bool((((e1 == i) & (e2 < 0)) | ((e2 == i) & (e1 < 0))).any())
        both = (e1 >= first) & (e2 >= first) & (e1 != e2)
        stacked = [(names[a], names[b]) for a, b in set(zip(e1[both].tolist(), e2[both].tolist()))]
        while more := [b if borne[a] else a for a, b in stacked if borne[a] != borne[b]]:
            borne.update(dict.fromkeys(more, True))
