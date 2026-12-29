"""The MuJoCo side of a kit: a `Robot` that speaks its sheet's commands instead of RTB's generic verbs.

`command` checks a command against the sheet, then calls the kit's `on_<command>(args, t)`, which may refuse as the real
robot would. `tick(t)` runs the kit's own controllers at `control_dt`. `observe_state()` is what the SDK reports, in its
own names, units and frames: never the true pose, for the kit has its own estimate.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from ..mujoco.attachments import Attachment, chosen, fit
from ..render.optics import checked, served_hz
from ..mujoco.robots.base import Robot
from .sheet import Sheet

OK = {"ok": True, "reason": None}


def refuse(reason: str) -> dict:
    return {"ok": False, "reason": reason}


def rounded(values, digits: int) -> list[float]:
    return [round(float(v), digits) for v in values]


class KitAdapter(Robot):
    sheet: Sheet
    KIT_OPTIONS: frozenset[str] = frozenset()
    ATTACHMENTS: dict[str, Attachment] = {}  # by name (rtb/mujoco/attachments.py)

    @staticmethod
    def unavailable() -> str | None:
        """Why the kit can't run in this process, or None."""
        return None

    def __init__(self, options: dict | None = None):
        super().__init__(options)
        known = {"levels", "camera", *self.KIT_OPTIONS, *(("attach",) if self.ATTACHMENTS else ())}
        unknown = set(self.options) - known
        if unknown:
            raise ValueError(f"{self.sheet.id}: unknown robot options {sorted(unknown)}; known: {sorted(known)}")
        self.levels = self.sheet.allowed(self.options.get("levels"))
        self.name = self.sheet.id
        self.attached = chosen(self.ATTACHMENTS, self.options.get("attach"), self.sheet.id)
        self.capabilities = set(self.sheet.capabilities)
        if self.sheet.cameras:
            c = self.sheet.cameras[0]
            self.camera_mount = {"pos": c.pos, "pitch_deg": c.pitch_deg, "fovy": c.fovy_deg}

    def fitted(self, child: mujoco.MjSpec) -> mujoco.MjSpec:
        """The kit's spec with the case's attachments, for its `build` to attach into the scene."""
        return fit(child, self.ATTACHMENTS, self.attached)

    @property
    def camera(self):
        return self.sheet.cameras[0] if self.sheet.cameras else None

    @property
    def camera_name(self) -> str:
        return self.camera.name if self.camera is not None else super().camera_name

    @property
    def camera_latency_s(self) -> float:
        return 0.0 if self.camera is None else self.camera.latency_s

    def bind(self, model, data, prefix, rng):
        super().bind(model, data, prefix, rng)
        self._cam_body = model.body(prefix + self.camera.link).id if self.camera is not None else self.view.root
        # the further cameras: each one's body, and its camera in the model (-1: at the sheet's pos and pitch)
        self._views = [(model.body(prefix + c.link).id, model.camera(prefix + c.model_camera).id if c.model_camera
                        else -1) for c in self.sheet.cameras[1:]]

    def refuse(self, cmd: dict, capabilities: set[str]) -> str | None:
        """The sheet decides, not the plant's capabilities."""
        return self.sheet.check(cmd, self.levels)[0]

    def command(self, cmd: dict, t: float) -> dict:
        reason, args = self.sheet.check(cmd, self.levels)
        if reason:
            return refuse(reason)
        out = getattr(self, self.sheet.by_name[cmd["verb"]].handler)(args, t)
        return OK if out is None else out

    def observe(self) -> dict:
        return {"state": self.observe_state()}

    def observe_state(self) -> dict:
        return {}

    def mount(self, s: int) -> list[float]:
        """Site `s` in the robot's base frame, [x, y, yaw], as the model stands now."""
        d, root = self.data, self.view.root
        rot = d.xmat[root].reshape(3, 3)
        x, y, _ = rot.T @ (d.site_xpos[s] - d.xpos[root])
        axis = rot.T @ d.site_xmat[s].reshape(3, 3)[:, 0]
        return [round(float(x), 4), round(float(y), 4), round(math.atan2(float(axis[1]), float(axis[0])), 4)]

    def camera_config(self, option) -> dict | None:
        cam = self.camera
        if cam is None or option is False:
            return None
        option = checked({} if option in (None, True) else dict(option))
        # its place and lens are the sheet's, whatever a case asks
        kept = {k: v for k, v in option.items() if k not in ("fovy", "pitch_deg", "yaw_deg", "pos")}
        width, height = cam.size(option)
        return {**self.camera_mount, **kept, "width": width, "height": height, "hz": served_hz(option, cam),
                **({"depth_m": cam.depth_m} if cam.depth_m else {})}

    def camera_body(self) -> int:
        return self._cam_body

    def camera_views(self) -> list[dict]:
        """The further cameras as drawn: name, size and vertical field. One with `rotate` is drawn on its side."""
        out = []
        for c in self.sheet.cameras[1:]:
            w, h, fovy = c.width, c.height, c.fovy_deg
            if c.rotate % 180:
                fovy, w, h = math.degrees(2 * math.atan(math.tan(math.radians(fovy) / 2) * w / h)), h, w
            out.append({"name": c.name, "width": w, "height": h, "fovy": fovy, "rotate": c.rotate % 360})
        return out

    def view_poses(self, upright: bool = False, *, data=None) -> list[list[float]]:
        """The further cameras' world poses, one with `rotate` on its side, or `upright` as the turned picture shows."""
        from ..render.optics import camera_matrix

        d = self.data if data is None else data
        out = []
        for c, (body, lens) in zip(self.sheet.cameras[1:], self._views):
            if lens >= 0:
                pose = [*d.cam_xpos[lens].tolist(), *d.cam_xmat[lens].tolist()]
            else:
                pose = camera_matrix(d.xpos[body], d.xmat[body].reshape(3, 3), c.pos, math.radians(c.pitch_deg))
            if c.rotate % 360 and not upright:  # turned 90, the sensor's right is the picture's down
                a = math.radians(c.rotate)
                roll = np.array([[math.cos(a), math.sin(a), 0.0], [-math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
                pose = [*pose[:3], *(np.reshape(pose[3:], (3, 3)) @ roll).ravel().tolist()]
            out.append(pose)
        return out

    def view_fields(self) -> list[dict]:
        """The further cameras as the agent gets them: name, body, upright pose, and the turned field and aspect."""
        out = []
        for c, (body, lens), pose in zip(self.sheet.cameras[1:], self._views, self.view_poses(upright=True)):
            out.append({"name": c.name, "body": int(self.model.cam_bodyid[lens]) if lens >= 0 else body,
                        "pose": pose, "fovy": float(c.fovy_deg), "aspect": c.width / c.height})
        return out


def body_twist(view) -> tuple[np.ndarray, np.ndarray]:
    """A free root's linear and angular velocity, both in the body frame."""
    d = view.data
    rot = d.xmat[view.root].reshape(3, 3)
    lin_world = d.qvel[view.dadr:view.dadr + 3]
    return rot.T @ lin_world, d.qvel[view.dadr + 3:view.dadr + 6].copy()  # MuJoCo's free angular velocity is local
