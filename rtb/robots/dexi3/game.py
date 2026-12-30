"""Balloon tag. The game clock fires a soft pellet each second while airborne. Both the extra load and
the kick act on the simulated airframe. There is no device, new flight command or aiming aid on the Pi.
The masses and speeds are game assumptions, not measurements of a product."""

import numpy as np

from rtb.mujoco.attachments import Attachment, Part, chosen
from rtb.mujoco.robots.px4 import Px4Quad

ORANGE = (1., .32, .02, 1.)
YELLOW = (1., .94, .04, 1.)
DARK = (.13, .14, .18, 1.)
PELLET = Part((0., 0., 0.), .016, 2., YELLOW)
SPEED = 15.0
BALLOON = Attachment("airframe", (0., 0., .245), (Part((0., 0., 0.), .10, 3., ORANGE),),
                     (Part((0., 0., .03), .003, 2., DARK, (0., 0., .15)),
                      Part((-.09, 0., .055), .018, 20., DARK, (.09, 0., .055))), radius=.10)


class Quad(Px4Quad):
    ATTACHMENTS = {"balloon": BALLOON, "pellet": Attachment("world", (0., 0., 0.), (PELLET,), radius=PELLET.r)}

    def __init__(self, folder, options=None):
        super().__init__(folder, options)
        self.attached = chosen(self.ATTACHMENTS, self.options.get("attach"), self.name)
        if self.attached and set(self.attached) != self.ATTACHMENTS.keys():
            raise ValueError("DEXI 3 balloon tag needs attach: [balloon, pellet]")

    def build(self, scene, prefix, pos, yaw):
        super().build(scene, prefix, pos, yaw)
        if not self.attached:
            return
        frame = scene.body(prefix + self.root)
        mount = frame.add_body(name=prefix + "blaster")
        for i, part in enumerate(BALLOON.mount):
            part.add(mount, prefix + f"mount{i}")
        balloon = frame.add_body(name=prefix + "balloon", pos=BALLOON.at)
        BALLOON.parts[0].add(balloon, prefix + "marker")
        pellet = scene.worldbody.add_body(name=prefix + "pellet", pos=(*pos[:2], 0.))
        pellet.add_freejoint()
        PELLET.add(pellet, prefix + "ball")

    def bind(self, model, data, prefix, rng):
        self.game = None
        super().bind(model, data, prefix, rng)
        if self.attached:
            self.game = Tag(self)

    def control(self, t):
        super().control(t)
        if self.game:
            self.game.step(self)


class Tag:
    def __init__(self, quad):
        m, d = quad.model, quad.data
        self.geom = m.geom(quad.prefix + "ball")
        self.joint = d.joint(m.body_jntadr[quad.attachments["pellet"]])
        self.mount = m.body(quad.prefix + "blaster").id
        self.kick = d.xfrc_applied[self.mount]
        self.flying = False
        self.step(quad)

    def step(self, quad):
        d, root = quad.data, quad.view.root
        self.kick[:] = 0
        if self.flying and self.geom.id not in d.contact.geom:
            return
        # Between shots the pellet is tucked inside the blaster with collisions off. It cannot score a tag.
        self.flying = False
        self.geom.contype[:] = self.geom.conaffinity[:] = 0
        self.joint.qpos[:3] = d.xipos[self.mount]
        self.joint.qvel[:] = 0
        if not round(d.time) or abs(d.time - round(d.time)) >= quad.control_dt / 2 or quad.view.pos()[2] < .3:
            return
        axes = d.xmat[root].reshape(3, 3)
        point = d.xpos[root] + axes @ [.135, 0., .055]
        velocity = SPEED * axes[:, 0]
        self.geom.contype[:] = self.geom.conaffinity[:] = 1
        self.joint.qpos[:3] = point
        self.joint.qvel[:3] = quad.view.lin_vel() + velocity
        # Equal and opposite impulse at the blaster, for exactly one physics step.
        self.kick[:3] = -velocity * (PELLET.mass_g / 1000 / quad.model.opt.timestep)
        self.kick[3:] = np.cross(point - d.xipos[self.mount], self.kick[:3])
        self.flying = True
