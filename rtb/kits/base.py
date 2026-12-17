"""The MuJoCo side of a kit: an adapter that speaks its sheet's commands instead of RTB's generic verbs.

`KitAdapter` is a `rtb.mujoco.robots.base.Robot`: it has the body view, the footprint, falls and the camera the plant
relies on. Its commands are the product's:
- `command` checks the command against the sheet (`Sheet.check`: name, level, arguments, units, ranges), then calls
  the kit's handler `on_<command>(args, t)`; a handler may refuse, as the real robot would (busy, wrong mode);
- `tick(t)` runs the kit's own controllers at `control_dt` (50 Hz), `every_step(t)` before every physics step;
- `observe_state()` is what the SDK reports, in its own names, units and frames: `observe` returns it under `state`.

A kit owns its pose estimate: the plant never reports the true pose for a kit. Its camera, if the product has one,
comes from the sheet (`Sheet.cameras`), with how its frames reach the agent (`stamped`, `latency_s`); the case sets
only the rate, as the GPU budget allows.

Options a case may give any kit (robot.options): `levels` (the command levels allowed; default all the sheet has)
and `camera` (rate and size). A kit adds its own in `KIT_OPTIONS`. A kit that offers attachments (`ATTACHMENTS`, by
name: rtb/mujoco/attachments.py) also takes `attach`, the list of them to fit, and fits them in its `build` (`fitted`).
"""

from __future__ import annotations

import math
from dataclasses import asdict

import mujoco
import numpy as np

from ..mujoco.attachments import Attachment, chosen, fit
from ..mujoco.camera import CAMERA_DEFAULTS, checked, served_hz
from ..mujoco.robots.base import Robot
from .sheet import Sheet

OK = {"ok": True, "reason": None}


def refuse(reason: str) -> dict:
    return {"ok": False, "reason": reason}


def rounded(values, digits: int) -> list[float]:
    """Numbers for a senses line (rtb/record/senses.py): a list, each rounded."""
    return [round(float(v), digits) for v in values]


class KitAdapter(Robot):
    sheet: Sheet
    KIT_OPTIONS: frozenset[str] = frozenset()
    ATTACHMENTS: dict[str, Attachment] = {}  # what a case may fit it with (`attach`), by name

    @staticmethod
    def unavailable() -> str | None:
        """Why the kit can't run in this process, or None: what the world lane asks (rtb/hosts/realtime/lane.py). The
        real-time kits' base has the one that isn't None (rtb/hosts/realtime/kit.py)."""
        return None

    def __init__(self, options: dict | None = None):
        super().__init__(options)
        known = (
            {"levels", "camera", "jaw_material", "wheel_material"}
            | set(self.KIT_OPTIONS)
            | ({"attach"} if self.ATTACHMENTS else set())
        )
        unknown = set(self.options) - known
        if unknown:
            raise ValueError(f"{self.sheet.id}: unknown robot options {sorted(unknown)}; known: {sorted(known)}")
        for opt_key in ("jaw_material", "wheel_material"):
            if opt_key in self.options and self.options[opt_key] is not None:
                from ..core.materials import is_valid_material, valid_material_choices

                if not is_valid_material(str(self.options[opt_key])):
                    raise ValueError(
                        f"{self.sheet.id}: unknown {opt_key} {self.options[opt_key]!r}; "
                        f"choose from {valid_material_choices()}"
                    )
        self.levels = self.sheet.allowed(self.options.get("levels"))
        self.name = self.sheet.id
        self.attached = chosen(self.ATTACHMENTS, self.options.get("attach"), self.sheet.id)
        self.capabilities = set(self.sheet.capabilities)
        if self.sheet.cameras:
            c = self.sheet.cameras[0]
            self.camera_mount = {"pos": c.pos, "pitch_deg": c.pitch_deg, "fovy": c.fovy_deg}

    def fitted(self, child: mujoco.MjSpec) -> mujoco.MjSpec:
        """The kit's spec with the case's attachments added (`attach`), for its `build` to attach into the scene."""
        return fit(child, self.ATTACHMENTS, self.attached)

    @property
    def camera(self):
        return self.sheet.cameras[0] if self.sheet.cameras else None

    @property
    def camera_name(self) -> str:
        return self.camera.name if self.camera is not None else super().camera_name

    @property
    def camera_stamped(self) -> bool:
        return self.camera is not None and self.camera.stamped

    @property
    def camera_latency_s(self) -> float:
        return 0.0 if self.camera is None else self.camera.latency_s

    def bind(self, model, data, prefix, rng):
        super().bind(model, data, prefix, rng)
        self._cam_body = model.body(prefix + self.camera.link).id if self.camera is not None else self.view.root
        # the further cameras: each one's body, and the model's own camera it is (-1: at the sheet's pos and pitch)
        self._views = [(model.body(prefix + c.link).id, model.camera(prefix + c.model_camera).id if c.model_camera
                        else -1) for c in self.sheet.cameras[1:]]

    # ---------------------------------------------------------------- commands
    def refuse(self, cmd: dict, capabilities: set[str]) -> str | None:
        """The sheet decides (name, level, arguments, units, ranges), not the plant's capabilities."""
        return self.sheet.check(cmd, self.levels)[0]

    def interface(self) -> dict:
        return {**self.sheet.status(self.levels), "command_help": self.sheet.command_help(self.levels),
                "observe_help": self.sheet.observe_help()}

    def command(self, cmd: dict, t: float) -> dict:
        reason, args = self.sheet.check(cmd, self.levels)
        if reason:
            return refuse(reason)
        out = getattr(self, self.sheet.by_name[cmd["verb"]].handler)(args, t)
        return OK if out is None else out

    # ---------------------------------------------------------------- reads
    def observe(self) -> dict:
        return {"state": self.observe_state()}

    def observe_state(self) -> dict:
        return {}

    # ---------------------------------------------------------------- what the robot was given (rtb/record/senses.py)
    def senses_index(self) -> list[dict]:
        """The robot's streams for the run's record, as senses.py's text describes them: none by default."""
        return []

    def senses(self) -> dict:
        """Each stream's newest value, by name: only what the kit already holds from this step (no ray-cast, no
        render, no model call), on the episode's loop. Nothing by default."""
        return {}

    def mount(self, s: int) -> list[float]:
        """Site `s`'s place in the robot's base frame, [x, y, yaw], as the model stands now (a stream's `mount`)."""
        d, root = self.data, self.view.root
        rot = d.xmat[root].reshape(3, 3)
        x, y, _ = rot.T @ (d.site_xpos[s] - d.xpos[root])
        axis = rot.T @ d.site_xmat[s].reshape(3, 3)[:, 0]
        return [round(float(x), 4), round(float(y), 4), round(math.atan2(float(axis[1]), float(axis[0])), 4)]

    def camera_config(self, option) -> dict | None:
        """The product's own camera, if it has one; the case may set its rate, samples, quality, and optional
        sensor-degradation / depth / lens overrides (`width`, `height`, `noise_std`, `blur_radius`, `grayscale`,
        `lens`, `depth`, `seed`). Under look calibrated (`look`), the rate is the product's own (`served_hz`), and the first
        picture is drawn through the product's calibrated lens (`Camera.lens`, rtb/mujoco/lens.py)."""
        cam = self.camera
        if cam is None or option is False:
            return None
        option = checked({} if option in (None, True) else dict(option))
        kept = {
            k: option[k]
            for k in ("samples", "quality", "width", "height", "noise_std", "blur_radius", "grayscale", "lens", "depth", "seed")
            if k in option
        }
        lens = {"lens": asdict(cam.lens)} if "lens" not in kept and self.look == "calibrated" and cam.lens is not None else {}
        return {**CAMERA_DEFAULTS, "width": cam.width, "height": cam.height, **self.camera_mount, **kept,
                "hz": served_hz(option, self.look, cam), **lens}

    def camera_body(self) -> int:
        return self._cam_body

    def camera_views(self) -> list[dict]:
        """The product's further cameras (the sheet's after the first): each one's name, size and vertical field as
        drawn. One its driver turns (`rotate`) is drawn as its sensor sees it, on its side, and turned after it is
        drawn (rtb/render/camera.py): LeKiwi's wrist camera is drawn 640 x 480 with the front's lens, as LeRobot
        captures it, then turned."""
        out = []
        for c in self.sheet.cameras[1:]:
            w, h, fovy = c.width, c.height, c.fovy_deg
            if c.rotate % 180:
                fovy, w, h = math.degrees(2 * math.atan(math.tan(math.radians(fovy) / 2) * w / h)), h, w
            out.append({"name": c.name, "width": w, "height": h, "fovy": fovy, "rotate": c.rotate % 360})
        return out

    def view_poses(self, upright: bool = False, *, data=None) -> list[list[float]]:
        """The further cameras' world poses now, as `camera_matrix` gives a pose: [x, y, z, r00..r22], the rotation's
        columns right, up and backward. A model's own camera has those axes already (MuJoCo's camera frame). One its
        driver turns is posed on its side: turning its picture clockwise by `rotate` sets the picture upright. With
        `upright`, it is posed as its turned picture shows (the referee's lines of sight: `view_fields`)."""
        from ..mujoco.camera import camera_matrix

        d = self.data if data is None else data
        out = []
        for c, (body, lens) in zip(self.sheet.cameras[1:], self._views):
            if lens >= 0:
                pose = [*d.cam_xpos[lens].tolist(), *d.cam_xmat[lens].tolist()]
            else:
                pose = camera_matrix(d.xpos[body], d.xmat[body].reshape(3, 3), c.pos, math.radians(c.pitch_deg))
            if c.rotate % 360 and not upright:  # the sensor's right is the picture's down, turned 90; its up the
                a = math.radians(c.rotate)      # picture's right
                roll = np.array([[math.cos(a), math.sin(a), 0.0], [-math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
                pose = [*pose[:3], *(np.reshape(pose[3:], (3, 3)) @ roll).ravel().tolist()]
            out.append(pose)
        return out

    def view_fields(self) -> list[dict]:
        """The further cameras as the agent gets their pictures, now: each one's name, the body its lens is on, its
        pose upright as its picture is turned (`view_poses`), and the sheet's vertical field and aspect, the turned
        picture's (LeKiwi's wrist camera: 480 x 640, 64 degrees high). It is the field drawn, turned with its pose."""
        out = []
        for c, (body, lens), pose in zip(self.sheet.cameras[1:], self._views, self.view_poses(upright=True)):
            out.append({"name": c.name, "body": int(self.model.cam_bodyid[lens]) if lens >= 0 else body,
                        "pose": pose, "fovy": float(c.fovy_deg), "aspect": c.width / c.height})
        return out


def body_twist(view) -> tuple[np.ndarray, np.ndarray]:
    """(linear velocity in the body frame, angular velocity in the body frame) of a free root."""
    d = view.data
    rot = d.xmat[view.root].reshape(3, 3)
    lin_world = d.qvel[view.dadr:view.dadr + 3]
    return rot.T @ lin_world, d.qvel[view.dadr + 3:view.dadr + 6].copy()  # MuJoCo: free angular velocity is local

