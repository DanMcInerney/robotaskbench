"""The command vocabulary: which verbs exist, which bodies may run them, and how an agent is told about them.

A command is a dict, {"verb": "move_to_point", "x": 1.0, "y": 2.0}. Speed commands expire after `ttl_s` unless
renewed, so a silent agent stops the robot. `refuse_reason` is the one check of a command against a body's
capabilities: `Plant.refuse` applies it by default, and the episode asks the plant before the plant sees a command (a
kit checks its own commands against its datasheet instead).
"""

from __future__ import annotations

# verb -> capabilities that allow it (any one is enough)
VERBS: dict[str, tuple[str, ...]] = {
    "move_by_speed": ("base.planar", "base.flight"),  # vx, vy, [vz], yaw_rate, [ttl_s]
    "move_to_point": ("base.planar", "base.flight"),  # x, y, [z], [yaw]
    "follow_path": ("base.planar", "base.flight"),  # points: [[x, y, (z)], ...]
    "rotate": ("base.planar", "base.flight"),  # yaw
    "land": ("base.flight",),  # descend onto whatever is below and stop the motors; a motion verb takes off again
    "move_hand_to": ("arm",),  # pos: [x, y, z], [quat]
    "grip": ("gripper",),  # state: open | close
    "look": ("camera",),  # camera: name
    "look_at": ("arm",),  # x, y, z, [dist]: an arm's wrist camera pointed at a point
    "stop": (),
    "hold": (),
}
DEFAULT_TTL_S = 0.5

# What the bridge's `observe` and `command` say of themselves, to a program of the world with no box; a kit brings its own.
OBSERVE_HELP = """The robot's current state: t (s), pose [x, y, z, yaw] (m, rad, world frame), active verb, arrived, sensors.
With a camera, also its image, taken at camera.t; image=false skips the image."""
COMMAND_HELP = """Send one command. Verbs and args:
move_to_point {x, y, z?} - go to a point; observe shows arrived=true when there.
move_by_speed {vx, vy, vz?, yaw_rate, ttl_s?} - body-frame velocity (m/s, rad/s); stops after ttl_s (0.5 s
default) unless renewed.
rotate {yaw}; stop {}; hold {}.
land {} - flyers: descend onto whatever is below and stop the motors; any motion verb takes off again.
Arms: move_hand_to {x, y, z, yaw?} - the hand to a world point, fingers down; grip {close: true|false}.
A base with an arm takes both kinds, one moving at a time.
Returns ok, or a reason it was refused."""


def refuse_reason(cmd: dict, capabilities: set[str]) -> str | None:
    """Why a command is refused, or None if the body can run it."""
    if not isinstance(cmd, dict):
        return f"a command is a mapping with a 'verb', got {type(cmd).__name__}"
    verb = cmd.get("verb")
    if verb not in VERBS:
        return f"unknown verb {verb!r}"
    need = VERBS[verb]
    if need and not any(c == n or c.startswith(n + ".") for n in need for c in capabilities):
        return f"{verb} needs one of {list(need)}; this body has {sorted(capabilities)}"
    return None
