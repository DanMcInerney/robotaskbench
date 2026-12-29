"""Furniture and machines with moving parts, as props of a world (`FIXTURES`). Each is a body `articulated/<name>` with
its joints, `articulated/<name>/<joint>`, which a check reads by name (`joint_state`), and a site `.../handle` where a
hand goes. rtb/mujoco/driven.py moves those with a motor. Nothing touches what is `_SEEN`."""

from __future__ import annotations

import math

import mujoco

from ..core.materials import Material, made_of
from ..places.looks import Looks, look
from ..places.schema import PropSpec

_BOX, _CYLINDER, _CAPSULE, _SPHERE = (getattr(mujoco.mjtGeom, f"mjGEOM_{k}") for k in ("BOX", "CYLINDER", "CAPSULE", "SPHERE"))
_SLIDE, _HINGE = mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtJoint.mjJNT_HINGE
_SEEN = {"contype": 0, "conaffinity": 0}
STEEL, DARK, YELLOW = (0.76, 0.79, 0.83), (0.20, 0.22, 0.26), (0.94, 0.76, 0.16)


class _Fixture:
    def __init__(self, spec: mujoco.MjSpec, prop: PropSpec, looks: Looks):
        self.spec, self.prop, self.looks, self.name = spec, prop, looks, f"articulated/{prop.name}"
        self.root = spec.worldbody.add_body(name=self.name, pos=list(prop.pos), quat=[math.cos(prop.yaw / 2), 0, 0, math.sin(prop.yaw / 2)])

    def get(self, key: str, otherwise: float) -> float:
        return float(self.prop.params.get(key, otherwise))

    def paint(self, colour, roughness: float, metallic: float, emission: float = 0.0) -> str:
        return self.looks.material(Material("plastic_matte", tuple(colour[:3]), roughness=roughness, metallic=metallic, emission=emission))

    def own(self, material: str | None, roughness: float, metallic: float) -> str:
        """The look the prop names for itself, or `material` in its colour."""
        p = self.prop
        return self.looks.material(look(p.material or material, p.color, roughness=roughness if p.roughness is None else p.roughness,
                                        metallic=metallic if p.metallic is None else p.metallic))

    def part(self, body, name: str, kind, size, pos, paint: str, *, of: str | None = None, **more) -> None:
        """`of`: what it is to a hand or to what lies on it, unless that is the prop's own material."""
        made_of(body.add_geom(name=f"{self.name}/{name}", type=kind, size=[*size, 0, 0][:3], pos=list(pos), material=paint, **more),
                of or self.prop.material or "wood")

    def bar(self, body, name: str, ends, radius: float, paint: str, *, of: str | None = None, **more) -> None:
        made_of(body.add_geom(name=f"{self.name}/{name}", type=_CAPSULE, fromto=list(ends), size=[radius, 0, 0], material=paint, **more),
                of or self.prop.material or "wood")

    def moving(self, body, name: str, pos, joint: str, kind, axis, limits, damping: float, *, friction: float = 0.0, spring: float = 0.0):
        """A body that slides or turns on `body`, never touching what it is mounted on."""
        child = body.add_body(name=f"{self.name}/{name}", pos=list(pos))
        turned = kind == _HINGE and self.spec.compiler.degree
        j = child.add_joint(name=f"{self.name}/{joint}", type=kind, axis=list(axis), limited=limits is not None, damping=damping,
                            range=[math.degrees(v) if turned else v for v in limits or (0, 0)])
        j.frictionloss, j.stiffness = friction, [spring, 0, 0]
        return child

    def handle(self, body, pos, size: float = 0.012) -> None:
        body.add_site(name=f"{self.name}/handle", pos=list(pos), size=[size] * 3)

    def apart(self, *bodies) -> None:
        for i, a in enumerate(bodies):
            for b in bodies[i + 1:]:
                self.spec.add_exclude(bodyname1=a.name, bodyname2=b.name)


def _drawer_cabinet(f: _Fixture) -> None:
    """Open at the front (+x), where its drawer slides out."""
    x, y, z = f.prop.size
    t = min(0.025, max(0.010, 0.12 * z))
    shell, front = f.own(None, 0.40, 0.14), f.paint(f.prop.params.get("drawer_color", (0.82, 0.78, 0.72)), 0.34, 0.10)
    for name, half, pos in (("base", (x, y, t), (0, 0, t / 2)), ("top", (x, y, t), (0, 0, z - t / 2)), ("back", (t, y, z), ((t - x) / 2, 0, z / 2)),
                            ("side_l", (x, t, z), (0, (y - t) / 2, z / 2)), ("side_r", (x, t, z), (0, (t - y) / 2, z / 2))):
        f.part(f.root, name, _BOX, [v / 2 for v in half], pos, shell)

    # the drawer clears the shell by 6 mm or more all round
    dx, dy = max(0.08, x - 2 * t - 0.018), max(0.08, y - 2 * t - 0.024)
    dz = min(max(0.024, z - 2 * t - 0.012), max(0.04, 0.52 * z))
    low, high = t + dz / 2 + 0.006, z - t - dz / 2 - 0.006
    drawer = f.moving(f.root, "drawer_body", (0.006, 0, (low + high) / 2 if high <= low else min(high, max(low, 0.55 * z))), "drawer", _SLIDE, (1, 0, 0),
                      (0, f.get("travel_m", max(0.18, 0.65 * x))), f.get("damping", 3.0), friction=f.get("frictionloss", 0.3))
    floor, side, up = min(0.008, 0.14 * dz), 0.006, max(0.012, 0.42 * dz)
    z0 = floor - dz / 2
    f.part(drawer, "drawer_floor", _BOX, (dx / 2, dy / 2, floor), (0, 0, z0), front, mass=0.35)
    f.part(drawer, "drawer_back", _BOX, (side, dy / 2, up), (side - dx / 2, 0, z0 + up), front, mass=0.06)
    f.part(drawer, "drawer_wall_l", _BOX, (0.48 * dx, side, up), (0, dy / 2 - side, z0 + up), front, mass=0.06)
    f.part(drawer, "drawer_wall_r", _BOX, (0.48 * dx, side, up), (0, side - dy / 2, z0 + up), front, mass=0.06)
    f.part(drawer, "drawer_front", _BOX, (0.012, dy / 2, 0.48 * dz), (dx / 2, 0, 0), front, mass=0.30)
    # 33 mm behind the bar: the widest finger here, the Franka's (25 mm), goes in from straight above
    f.part(drawer, "drawer_handle", _BOX, (0.010, min(0.12, 0.35 * dy), min(0.012, 0.25 * dz)), (dx / 2 + 0.055, 0, 0), f.paint(STEEL, 0.20, 0.88), mass=0.1, of="metal_brushed")
    f.handle(drawer, (dx / 2 + 0.055, 0, 0), 0.015)


def _lidded_bin(f: _Fixture) -> None:
    x, y, z = f.prop.size
    t, shell = 0.02, f.own(None, 0.44, 0.06)
    for name, half, pos in (("floor", (x, y, t), (0, 0, t / 2)), ("wall_f", (t, y, z), ((x - t) / 2, 0, z / 2)), ("wall_b", (t, y, z), ((t - x) / 2, 0, z / 2)),
                            ("wall_l", (x, t, z), (0, (y - t) / 2, z / 2)), ("wall_r", (x, t, z), (0, (t - y) / 2, z / 2))):
        f.part(f.root, name, _BOX, [v / 2 for v in half], pos, shell)
    f.bar(f.root, "hinge_bar", (-x / 2, -0.34 * y, z + 0.012, -x / 2, 0.34 * y, z + 0.012), 0.008, f.paint(STEEL, 0.22, 0.88), mass=0, **_SEEN)
    lid = f.moving(f.root, "lid_body", (-x / 2, 0, z + 0.002), "lid", _HINGE, (0, -1, 0), (0, 1.85), f.get("damping", 0.6), friction=f.get("frictionloss", 0.05))
    f.part(lid, "lid_plate", _BOX, (0.47 * x, 0.48 * y, 0.010), (0.51 * x, 0, 0.010), f.paint(f.prop.params.get("lid_color", (0.22, 0.46, 0.68)), 0.26, 0.08), mass=0.20)
    f.part(lid, "lid_tab", _BOX, (0.035, min(0.09, 0.35 * y), 0.012), (x + 0.02, 0, 0.010), f.paint(YELLOW, 0.24, 0.15), mass=0.04)
    f.handle(lid, (x + 0.02, 0, 0.010), 0.015)


def _hinged_door(f: _Fixture) -> None:
    thick, wide, tall = f.prop.size
    half, at = max(0.02, thick / 2), min(0.95, tall / 2)
    f.part(f.root, "post", _BOX, (0.04, 0.04, tall / 2), (0, -wide / 2 - 0.048 - half, tall / 2), f.paint((0.38, 0.32, 0.26), 0.52, 0.05))
    leaf = f.moving(f.root, "leaf", (0, -wide / 2, 0), "hinge", _HINGE, (0, 0, 1), (0, 1.65), f.get("damping", 1.2))
    f.part(leaf, "panel", _BOX, (half, wide / 2, tall / 2), (0, wide / 2, tall / 2), f.own("oak_wood", 0.40, 0.04), mass=4.0)
    f.bar(leaf, "lever_vis", (thick / 2 + 0.035, 0.78 * wide, at, thick / 2 + 0.035, 0.90 * wide, at), 0.012, f.paint(STEEL, 0.14, 0.92), mass=0, **_SEEN)
    f.handle(leaf, (thick / 2 + 0.04, 0.85 * wide, at), 0.02)
    f.apart(f.root, leaf)


def _push_button(f: _Fixture) -> None:
    x, y, z = f.prop.size
    high, cap, travel = max(0.016, 0.40 * z), 0.012, 0.032
    f.part(f.root, "base", _BOX, (x / 2, y / 2, high / 2), (0, 0, high / 2), f.paint(DARK, 0.34, 0.62))
    f.part(f.root, "bezel", _CYLINDER, (0.42 * min(x, y), 0.004), (0, 0, high + 0.003), f.paint(STEEL, 0.16, 0.92), mass=0, **_SEEN)
    button = f.moving(f.root, "cap", (0, 0, high + cap + travel), "press", _SLIDE, (0, 0, -1), (0, travel), f.get("damping", 1.5), spring=f.get("stiffness", 150.0))
    f.part(button, "plunger", _CYLINDER, (0.36 * min(x, y), cap), (0, 0, 0), f.paint(f.prop.params.get("cap_color", f.prop.color), 0.14, 0.05, 0.08), mass=0.025)
    f.handle(button, (0, 0, cap), 0.015)


def _lever_switch(f: _Fixture) -> None:
    x, y, z = f.prop.size
    high, long, colour = max(0.018, 0.42 * z), max(0.055, 1.10 * z), f.prop.params.get("lever_color", f.prop.color)
    f.part(f.root, "mount", _BOX, (x / 2, y / 2, high / 2), (0, 0, high / 2), f.paint(DARK, 0.30, 0.74))
    arm = f.moving(f.root, "arm", (0, 0, high + 0.012), "lever", _HINGE, (0, 1, 0), (-0.8, 0.8), f.get("damping", 0.5), friction=f.get("frictionloss", 0.08))
    f.bar(arm, "rod", (0, 0, 0.008, 0, 0, long), 0.010, f.paint(colour, 0.22, 0.18), mass=0.10, of="metal_brushed")
    f.part(arm, "knob_vis", _SPHERE, (0.015,), (0, 0, long + 0.004), f.paint(colour, 0.16, 0.08, 0.05), mass=0, **_SEEN)
    f.handle(arm, (0, 0, long), 0.015)


def _turntable(f: _Fixture) -> None:
    """Turns without end. What stands on it stands at the prop's height."""
    x, y, z = f.prop.size
    radius, base = max(0.06, min(x, y) / 2), 0.46 * max(0.020, z)
    high = max(0.020, z) - base
    steel, mark = f.paint(STEEL, 0.22, 0.86), f.paint(YELLOW, 0.35, 0.10)
    f.part(f.root, "base", _CYLINDER, (0.72 * radius, base / 2), (0, 0, base / 2), f.paint(DARK, 0.32, 0.78))
    platter = f.moving(f.root, "platter", (0, 0, base), "spin", _HINGE, (0, 0, 1), None, f.get("damping", 0.35))
    f.part(platter, "platter_mat", _CYLINDER, (radius, high / 2), (0, 0, high / 2), f.own("oak_wood", 0.52, 0.04), mass=f.get("platter_mass", 1.2), of="rubber_grip")
    f.part(platter, "rim_vis", _CYLINDER, (radius + 0.003, 0.36 * high), (0, 0, 0.42 * high), steel, mass=0, **_SEEN)
    for i in range(4):  # marks, for its turning to be seen
        a = i * math.pi / 2
        f.part(platter, f"tick_{i}", _BOX, (0.24 * radius, 0.004, 0.0005), (0.62 * radius * math.cos(a), 0.62 * radius * math.sin(a), high + 0.0004), steel if i else mark,
               quat=[math.cos(a / 2), 0, 0, math.sin(a / 2)], mass=0, **_SEEN)
    f.handle(platter, (0.65 * radius, 0, high))
    f.apart(f.root, platter)


def _shuttle_track(f: _Fixture) -> None:
    """A carriage on rails along x. What stands on it stands at the prop's height."""
    x, y, z = f.prop.size
    tall = max(0.022, z)
    base, travel = 0.52 * tall, f.get("travel_m", max(0.16, x - 0.18))
    high, long, wide = tall - base, f.get("carriage_len_m", min(0.22, max(0.12, x - travel))), f.get("carriage_width_m", y)
    rail, rod, stripe = f.paint(DARK, 0.34, 0.76), f.paint(STEEL, 0.16, 0.92), f.paint(YELLOW, 0.40, 0.05)
    f.part(f.root, "rail_base", _BOX, (x / 2, 0.42 * y, base / 2), (0, 0, base / 2), rail)
    for side, s in (("l", 1), ("r", -1)):
        f.bar(f.root, f"rod_{side}", (-0.48 * x, 0.36 * s * y, 0.78 * base, 0.48 * x, 0.36 * s * y, 0.78 * base), 0.004, rod, mass=0, **_SEEN)
        f.part(f.root, f"stop_{side}", _BOX, (0.008, 0.46 * y, 0.45 * tall), (s * (0.008 - x / 2), 0, 0.45 * tall), rail, mass=0, **_SEEN)
    carriage = f.moving(f.root, "carriage", (0, 0, base), "slide", _SLIDE, (1, 0, 0), (-travel / 2 - 0.01, travel / 2 + 0.01), f.get("damping", 1.5))
    f.part(carriage, "belt_deck", _BOX, (long / 2, wide / 2, high / 2), (0, 0, high / 2), f.own("esd_mat", 0.76, 0.04), mass=f.get("carriage_mass", 1.0), of="rubber_grip")
    for side, s in (("f", -1), ("b", 1)):
        f.part(carriage, f"stripe_{side}", _BOX, (0.46 * long, 0.005, 0.0006), (0, s * (wide / 2 - 0.006), high + 0.0004), stripe, mass=0, **_SEEN)
    f.handle(carriage, (0, 0, high))
    f.apart(f.root, carriage)


def _pendulum_cradle(f: _Fixture) -> None:
    """A tray that swings both ways under a gantry. Its hanger goes round behind it (+y), out of a gripper's way."""
    x, y, tall = f.prop.size
    rod, wide, back = f.get("rod_len_m", max(0.24, tall - 0.24)), f.get("cradle_size_m", 0.076), f.get("back_offset_y", max(0.14, y / 2))
    pad, lip, t, post = 0.010, f.get("rail_height_m", 0.011), 0.006, 0.018
    frame, steel, accent = f.paint(DARK, 0.34, 0.80), f.paint(STEEL, 0.20, 0.90), f.paint((0.94, 0.52, 0.10), 0.32, 0.18)
    for side, s in (("l", -1), ("r", 1)):
        f.part(f.root, f"post_{side}", _BOX, (post, post, tall / 2), (s * x / 2, back, tall / 2), frame)
        f.part(f.root, f"foot_{side}", _BOX, (0.042, 0.042, 0.006), (s * x / 2, back, 0.006), frame, mass=0, **_SEEN)
    f.part(f.root, "crossbeam", _BOX, (x / 2 + post, post, post), (0, back, tall), frame)
    f.part(f.root, "boom", _BOX, (0.022, back / 2 + 0.02, 0.018), (0, back / 2, tall), frame)
    f.part(f.root, "trolley_vis", _BOX, (0.036, 0.036, 0.022), (0, 0, tall - 0.004), accent, mass=0, **_SEEN)

    most, damping = f.get("max_angle_rad", 0.72), f.get("damping", 0.08)
    gimbal = f.moving(f.root, "gimbal_x", (0, 0, tall), "swing_x", _HINGE, (0, 1, 0), (-most, most), damping)
    f.part(gimbal, "yoke_vis", _SPHERE, (0.018,), (0, 0, 0), steel, mass=0.08, **_SEEN)
    swing = f.moving(gimbal, "rod", (0, 0, 0), "swing_y", _HINGE, (1, 0, 0), (-most, most), damping)
    behind, top, bottom = wide / 2 + f.get("c_hook_clearance_m", 0.12), -0.022, -rod - pad / 2
    f.bar(swing, "hanger_top", (0, 0, top, 0, behind, top), 0.006, steel, mass=0.04, **_SEEN)
    f.bar(swing, "hanger_spine", (0, behind, top, 0, behind, bottom), 0.006, steel, mass=0.08, of="metal_brushed")
    f.bar(swing, "hanger_bot", (0, behind, bottom, 0, 0, bottom), 0.006, steel, mass=0.04, **_SEEN)
    f.part(swing, "counterweight", _BOX, (0.018, 0.014, 0.006), (0, -0.12 * behind / 0.42, -rod - pad - 0.006), frame, mass=0.42, **_SEEN)  # the hanger's, so that it hangs level
    f.part(swing, "cradle_pad", _BOX, (wide / 2, wide / 2, pad / 2), (0, 0, bottom), f.own("rubber", 0.80, 0.04), mass=0.36, of="rubber_grip")
    for side, half, (px, py) in (("l", (t / 2, wide / 2 + t, lip / 2), (-1, 0)), ("r", (t / 2, wide / 2 + t, lip / 2), (1, 0)),
                                 ("b", (wide / 2 + t, t / 2, lip / 2), (0, 1)), ("f", (wide / 2 + t, t / 2, 0.0025), (0, -1))):
        f.part(swing, f"rail_{side}", _BOX, half, (px * (wide + t) / 2, py * (wide + t) / 2, half[2] - rod), accent, mass=0.02)
    f.handle(swing, (0, 0, -rod))
    f.apart(f.root, gimbal, swing)


def _wave_deck(f: _Fixture) -> None:
    """A ship's deck. What stands on it stands at the prop's height when the sea is flat."""
    x, y, rest = f.prop.size
    rest, t, lip, edge = max(0.085, rest), 0.014, f.get("coaming_height_m", 0.010), 0.007
    base = min(0.036, 0.32 * rest)
    dark, piston, yellow = f.paint((0.18, 0.22, 0.28), 0.38, 0.72), f.paint(STEEL, 0.14, 0.94), f.paint(YELLOW, 0.36, 0.22)
    f.part(f.root, "base", _BOX, (0.34 * x, 0.34 * y, base / 2), (0, 0, base / 2), dark)
    f.part(f.root, "piston_outer", _CYLINDER, (0.022, 0.55 * base), (0, 0, 0.85 * base), dark, mass=0, **_SEEN)
    up, pitch, roll, turning = f.get("heave_max_m", 0.065), f.get("pitch_max_rad", 0.30), f.get("roll_max_rad", 0.32), f.get("rot_damping", 0.35)
    stage = f.moving(f.root, "heave_stage", (0, 0, rest - t), "heave", _SLIDE, (0, 0, 1), (-up, up), f.get("heave_damping", 3.0))
    f.part(stage, "piston_rod", _CYLINDER, (0.014, 0.45 * (rest - t)), (0, 0, -0.45 * (rest - t)), piston, mass=0.25, **_SEEN)
    tilt = f.moving(stage, "pitch_stage", (0, 0, 0), "pitch", _HINGE, (0, 1, 0), (-pitch, pitch), turning)
    f.part(tilt, "gimbal_hub", _SPHERE, (0.018,), (0, 0, 0), piston, mass=0.15, **_SEEN)
    deck = f.moving(tilt, "deck", (0, 0, 0), "roll", _HINGE, (1, 0, 0), (-roll, roll), turning)
    f.part(deck, "deck_mat", _BOX, (x / 2, y / 2, t / 2), (0, 0, t / 2), f.own("rubber", 0.80, 0.06), mass=f.get("deck_mass", 1.2), of="rubber_grip")
    for side, half, pos in (("n", (x / 2, edge / 2), (0, (y - edge) / 2)), ("s", (x / 2, edge / 2), (0, (edge - y) / 2)),
                            ("e", (edge / 2, y / 2 - edge), ((x - edge) / 2, 0)), ("w", (edge / 2, y / 2 - edge), ((edge - x) / 2, 0))):
        f.part(deck, f"coam_{side}", _BOX, (*half, lip / 2), (*pos, t + lip / 2), yellow, mass=0.03)
    f.part(deck, "mark_h", _BOX, (0.28 * x, 0.004, 0.0005), (0, 0, t + 0.0004), yellow, mass=0, **_SEEN)
    f.part(deck, "mark_v", _BOX, (0.004, 0.28 * y, 0.0005), (0, 0, t + 0.0004), yellow, mass=0, **_SEEN)
    f.handle(deck, (0, 0, t))
    f.apart(f.root, stage, tilt, deck)


FIXTURES = {make.__name__[1:]: make for make in (_drawer_cabinet, _lidded_bin, _hinged_door, _push_button, _lever_switch, _turntable, _shuttle_track,
                                                 _pendulum_cradle, _wave_deck)}


def add_articulated_object(spec: mujoco.MjSpec, prop: PropSpec, looks: Looks | None = None) -> None:
    FIXTURES[prop.kind](_Fixture(spec, prop, looks or Looks(spec, plain=True)))
