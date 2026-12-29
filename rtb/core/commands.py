"""The command vocabulary: which verbs there are, and which bodies may run them.

A command is a dict, {"verb": "move_to_point", "x": 1.0, "y": 2.0}. A speed command expires after `ttl_s` unless
renewed, so that a silent agent stops the robot.
"""

from __future__ import annotations

# verb -> capabilities, any one of which allows it
VERBS: dict[str, tuple[str, ...]] = {
    "move_by_speed": ("base.planar", "base.flight"),  # vx, vy, [vz], yaw_rate, [ttl_s]
    "move_to_point": ("base.planar", "base.flight"),  # x, y, [z], [yaw]
    "follow_path": ("base.planar", "base.flight"),  # points: [[x, y, (z)], ...]
    "rotate": ("base.planar", "base.flight"),  # yaw
    "land": ("base.flight",),  # descend onto whatever is below and stop the motors; a motion verb takes off again
    "move_hand_to": ("arm",),  # pos: [x, y, z], [quat]
    "grip": ("gripper",),  # state: open | close
    "look": ("camera",),  # camera: name
    "look_at": ("arm",),  # x, y, z, [dist]: point the wrist camera at a point
    "stop": (),
    "hold": (),
}
DEFAULT_TTL_S = 0.5


def refuse_reason(cmd: dict, capabilities: set[str]) -> str | None:
    """Why a command is refused, or None. A kit checks its own commands against its datasheet instead."""
    if not isinstance(cmd, dict):
        return f"a command is a mapping with a 'verb', got {type(cmd).__name__}"
    verb = cmd.get("verb")
    if verb not in VERBS:
        return f"unknown verb {verb!r}"
    need = VERBS[verb]
    if need and not any(c == n or c.startswith(n + ".") for n in need for c in capabilities):
        return f"{verb} needs one of {list(need)}; this body has {sorted(capabilities)}"
    return None
