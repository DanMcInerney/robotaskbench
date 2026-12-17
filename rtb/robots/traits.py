"""Composable robot trait schema (`RobotTraits`) for universal robot onboarding (Phase 4.1).

Replaces closed robot enums with composable physical & interface traits (`locomotion`, `manipulators`, `sensors`,
`mounts`, `radios`). Every existing RTB robot (7 built-in kits) and every newly imported L0/L1/L2 robot exposes the
same `RobotTraits` contract, from which capabilities, reference skills, and qualification checks are synthesized.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

LocomotionKind = Literal["none", "diff", "omni", "ackermann", "legged", "rotor", "vtol", "marine"]
SensorKind = Literal["camera", "rgbd", "lidar", "imu", "rangefinder", "bumper", "odometry", "force_torque", "gps", "optical_flow"]
BridgeKind = Literal["direct", "ros2", "lerobot", "ardupilot", "px4", "px4_sitl", "native"]
OnboardingLevel = Literal["L0", "L1", "L2", "L3"]


class LocomotionTrait(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: LocomotionKind = "none"
    max_speed_mps: float = Field(default=0.0, ge=0.0)
    max_yaw_rate_rad_s: float = Field(default=0.0, ge=0.0)
    max_climb_mps: float = Field(default=0.0, ge=0.0)
    wheelbase_m: float | None = Field(default=None, gt=0.0)
    track_m: float | None = Field(default=None, gt=0.0)
    max_steer_rad: float | None = Field(default=None, gt=0.0)
    cruise_z_m: float | None = Field(default=None, gt=0.0)
    turn_radius_m: float | None = Field(default=None, ge=0.0)
    actuators: dict[str, Any] = Field(default_factory=dict)


class ManipulatorTrait(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = "arm"
    dof: int = Field(ge=1)
    reach_m: float = Field(default=0.35, gt=0.0)
    reach_min_m: float = Field(default=0.05, ge=0.0)
    gripper_max_m: float | None = Field(default=None, ge=0.0)
    gripper_close_is_low: bool = False
    # Optional per-actuator explicit open/close control targets (for multi-finger hands with mixed close signs like G1)
    gripper_open_ctrl: dict[str, float] = Field(default_factory=dict)
    gripper_close_ctrl: dict[str, float] = Field(default_factory=dict)
    base_body: str = ""
    ee_body: str = ""
    ee_site: str = ""
    joints: list[str] = Field(default_factory=list)
    gripper_joints: list[str] = Field(default_factory=list)
    actuators: list[str] = Field(default_factory=list)
    gripper_actuators: list[str] = Field(default_factory=list)
    tendon_actuators: dict[str, list[str]] = Field(default_factory=dict)


class SensorTrait(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    kind: SensorKind
    hz: float = Field(default=20.0, gt=0.0)
    body: str = ""
    extra: dict[str, Any] = Field(default_factory=dict)


class MountTrait(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    body: str
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    max_mass_g: float = Field(default=200.0, gt=0.0)


class RadioTrait(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: str = "native"
    range_m: float = Field(default=15.0, gt=0.0)
    kbps: float = Field(default=250.0, gt=0.0)


class RobotTraits(BaseModel):
    """Composable trait declaration for any RTB robot (built-in or externally imported)."""

    model_config = ConfigDict(extra="forbid")
    name: str
    onboarding_level: OnboardingLevel = "L0"
    bridge: BridgeKind = "direct"
    root_body: str = "base_link"
    fixed_base: bool = False
    footprint_radius_m: float = Field(default=0.2, gt=0.0)
    height_m: float = Field(default=0.2, gt=0.0)
    mass_kg: float = Field(default=1.0, gt=0.0)
    timestep_s: float = Field(default=0.002, gt=0.0)
    locomotion: LocomotionTrait = Field(default_factory=LocomotionTrait)
    manipulators: list[ManipulatorTrait] = Field(default_factory=list)
    sensors: list[SensorTrait] = Field(default_factory=list)
    mounts: dict[str, MountTrait] = Field(default_factory=dict)
    radios: list[RadioTrait] = Field(default_factory=list)
    parts: list[dict[str, Any]] = Field(default_factory=list)
    model_file: str | None = None
    menagerie_model: str | None = None
    menagerie_entry: str | None = None
    spawn_z_m: float = 0.0
    keyframe: str | None = None
    default_qpos: dict[str, float] = Field(default_factory=dict)
    # Optional hardware actuator force/torque limits (N or N*m, symmetric [-lim, +lim]) applied under `physics: calibrated`
    actuator_force_limits: dict[str, float] = Field(default_factory=dict)
    # Optional contact material overrides (e.g. {"jaw": "rubber_grip", "wheel": "rubber_tire"})
    contact_materials: dict[str, str] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(default_factory=dict)

    def camera_enabled(self, options: dict) -> bool:
        """A declared camera or an explicitly requested mount, unless either switch disables it."""
        option = options.get("camera")
        sensors = options.get("sensors") or {}
        return (option is not False and sensors.get("camera") is not False
                and (option is not None or "camera" in sensors or any(s.kind in ("camera", "rgbd") for s in self.sensors)))

    def sensor_cfg(self, kind: str, options: dict | None = None) -> dict[str, Any] | None:
        """Return effective configuration dict for sensor `kind` merging `traits.sensors` and `options.sensors`,
        or None when disabled/absent."""
        s_opts = (options or {}).get("sensors")
        override = s_opts.get(kind) if isinstance(s_opts, dict) and kind in s_opts else None
        if override is False:
            return None
        declared = next((s for s in self.sensors if s.kind == kind), None)
        if declared is None and override is None:
            # Mobile imports historically include an onboard IMU unless explicitly switched off.
            return {} if kind == "imu" and self.locomotion.kind != "none" else None
        cfg: dict[str, Any] = dict(declared.extra or {}) if declared is not None else {}
        if declared is not None:
            cfg.setdefault("hz", float(declared.hz))
            cfg.setdefault("name", declared.name)
        if isinstance(override, dict):
            cfg.update(override)
        if kind == "lidar":
            cfg = {"num_rays": 360, "range_min": .12, "range_max": 10., "hz": 10., **cfg}
        return cfg

    def capabilities(self) -> set[str]:
        """Synthesize standard RTB capability tags purely from declared composable traits."""
        caps: set[str] = set()
        loc = self.locomotion.kind
        if loc in ("diff", "omni", "ackermann", "legged", "marine"):
            caps.add("base.planar")
            caps.add(f"locomotion.{loc}")
        elif loc in ("rotor", "vtol"):
            caps.add("base.flight")
            caps.add("base.planar")
            caps.add(f"locomotion.{loc}")
        if self.manipulators:
            caps.add("arm.ee")
            if len(self.manipulators) >= 2:
                caps.add("arm.bimanual")
            if any(m.gripper_max_m is not None and m.gripper_max_m > 0 for m in self.manipulators):
                caps.add("gripper.parallel")
        for s in self.sensors:
            if s.kind == "camera":
                caps.add("camera.front")
                if (s.extra or {}).get("depth"):
                    caps.add("camera.depth")
            elif s.kind == "rgbd":
                caps.add("camera.front")
                caps.add("camera.depth")
            elif s.kind == "lidar":
                caps.add("lidar.2d")
            elif s.kind == "imu":
                caps.add("sensor.imu")
            elif s.kind == "optical_flow":
                caps.add("sensor.optical_flow")
            elif s.kind == "gps":
                caps.add("sensor.gps")
            elif s.kind == "bumper":
                caps.add("sensor.bumper")
            elif s.kind == "rangefinder":
                caps.add("sensor.rangefinder")
            elif s.kind == "force_torque":
                caps.add("sensor.force_torque")
        return caps

    def supports_block(self, block: str) -> bool:
        """Whether this robot's traits satisfy the requirements of standard RTB task block `block`."""
        caps = self.capabilities()
        mobile = "base.planar" in caps or "base.flight" in caps
        if block in ("go", "dock", "cover", "follow"):
            return mobile
        if block == "find":
            return mobile or "arm.ee" in caps
        if block in ("pickup", "place"):
            return "arm.ee" in caps and "gripper.parallel" in caps
        if block == "carry":
            return mobile and "arm.ee" in caps and "gripper.parallel" in caps
        if block == "push":
            return "base.planar" in caps and self.locomotion.kind not in ("none", "rotor", "vtol", "marine")
        return False


# Trait projections for all 7 existing shipped RTB robot kits.
BUILTIN_TRAITS: dict[str, RobotTraits] = {
    "turtlebot3": RobotTraits(
        name="turtlebot3",
        onboarding_level="L3",
        bridge="native",
        root_body="base_link",
        footprint_radius_m=0.105,
        height_m=0.192,
        mass_kg=1.0,
        timestep_s=0.002,
        locomotion=LocomotionTrait(kind="diff", max_speed_mps=0.22, max_yaw_rate_rad_s=2.84, track_m=0.16),
        sensors=[
            SensorTrait(name="lidar", kind="lidar", hz=5.0, body="base_scan"),
            SensorTrait(name="imu", kind="imu", hz=100.0, body="base_link"),
            SensorTrait(name="front", kind="camera", hz=5.0, body="base_link"),
        ],
        radios=[RadioTrait(kind="wifi", range_m=25.0, kbps=5000.0)],
    ),
    "crazyflie": RobotTraits(
        name="crazyflie",
        onboarding_level="L3",
        bridge="native",
        root_body="cf2",
        footprint_radius_m=0.065,
        height_m=0.035,
        mass_kg=0.027,
        timestep_s=0.001,
        locomotion=LocomotionTrait(kind="rotor", max_speed_mps=1.5, max_yaw_rate_rad_s=3.5, max_climb_mps=1.0, cruise_z_m=0.6),
        sensors=[
            SensorTrait(name="imu", kind="imu", hz=500.0, body="cf2"),
            SensorTrait(name="multiranger", kind="rangefinder", hz=20.0, body="cf2"),
            SensorTrait(name="front", kind="camera", hz=5.0, body="cf2"),
        ],
        radios=[RadioTrait(kind="crtp", range_m=20.0, kbps=250.0)],
    ),
    "lekiwi": RobotTraits(
        name="lekiwi",
        onboarding_level="L2",
        bridge="lerobot",
        root_body="base_plate",
        footprint_radius_m=0.18,
        height_m=0.35,
        mass_kg=2.6,
        timestep_s=0.005,
        locomotion=LocomotionTrait(kind="omni", max_speed_mps=0.45, max_yaw_rate_rad_s=2.0),
        manipulators=[
            ManipulatorTrait(name="so101_arm", dof=5, reach_m=0.38, gripper_max_m=0.065, base_body="base_plate", ee_body="gripper_frame")
        ],
        sensors=[
            SensorTrait(name="front", kind="camera", hz=5.0, body="base_plate"),
            SensorTrait(name="wrist", kind="camera", hz=5.0, body="gripper_frame"),
        ],
        radios=[RadioTrait(kind="zmq", range_m=25.0, kbps=5000.0)],
    ),
    "microduck": RobotTraits(
        name="microduck",
        onboarding_level="L2",
        bridge="native",
        root_body="trunk_assembly",
        footprint_radius_m=0.12,
        height_m=0.36,
        mass_kg=1.4,
        timestep_s=0.005,
        locomotion=LocomotionTrait(kind="legged", max_speed_mps=0.30, max_yaw_rate_rad_s=1.5),
        sensors=[
            SensorTrait(name="imu", kind="imu", hz=100.0, body="trunk_assembly"),
            SensorTrait(name="front", kind="camera", hz=30.0, body="head_assembly"),
        ],
        radios=[RadioTrait(kind="wifi", range_m=25.0, kbps=5000.0)],
    ),
    "pupper": RobotTraits(
        name="pupper",
        onboarding_level="L2",
        bridge="ros2",
        root_body="base_link",
        footprint_radius_m=0.18,
        height_m=0.26,
        mass_kg=2.1,
        timestep_s=0.0005,
        locomotion=LocomotionTrait(kind="legged", max_speed_mps=0.60, max_yaw_rate_rad_s=2.0),
        sensors=[
            SensorTrait(name="imu", kind="imu", hz=200.0, body="base_link"),
            SensorTrait(name="front", kind="camera", hz=5.0, body="base_link"),
        ],
        radios=[RadioTrait(kind="ros2", range_m=25.0, kbps=5000.0)],
    ),
    "so101": RobotTraits(
        name="so101",
        onboarding_level="L2",
        bridge="lerobot",
        root_body="base",
        fixed_base=True,
        footprint_radius_m=0.12,
        height_m=0.40,
        mass_kg=0.9,
        timestep_s=0.005,
        locomotion=LocomotionTrait(kind="none"),
        manipulators=[
            ManipulatorTrait(name="arm", dof=5, reach_m=0.38, gripper_max_m=0.065, base_body="base", ee_body="gripper_frame")
        ],
        sensors=[SensorTrait(name="wrist", kind="camera", hz=5.0, body="gripper_frame")],
    ),
    "b601": RobotTraits(
        name="b601",
        onboarding_level="L2",
        bridge="lerobot",
        root_body="base_link",
        fixed_base=True,
        footprint_radius_m=0.12,
        height_m=0.45,
        mass_kg=2.2,
        timestep_s=0.002,
        locomotion=LocomotionTrait(kind="none"),
        manipulators=[
            ManipulatorTrait(name="arm", dof=6, reach_m=0.52, gripper_max_m=0.08, base_body="base_link", ee_body="link6")
        ],
        sensors=[SensorTrait(name="wrist", kind="camera", hz=5.0, body="link6")],
    ),
}


def traits_for(name_or_path: str | Path) -> RobotTraits:
    """Load `RobotTraits` for a built-in robot name, a robot package directory, or a `traits.yaml` file."""
    import yaml

    if isinstance(name_or_path, str) and name_or_path in BUILTIN_TRAITS:
        return BUILTIN_TRAITS[name_or_path]

    p = Path(name_or_path)
    if p.is_dir():
        for fname in ("traits.yaml", "package.yaml", "robot.yaml"):
            cand = p / fname
            if cand.is_file():
                raw = yaml.safe_load(cand.read_text(encoding="utf-8")) or {}
                if fname == "traits.yaml":
                    return RobotTraits.model_validate(raw)
                if "traits" in raw and isinstance(raw["traits"], dict):
                    return RobotTraits.model_validate(raw["traits"])
    elif p.is_file():
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if "traits" in raw and isinstance(raw["traits"], dict):
            return RobotTraits.model_validate(raw["traits"])
        return RobotTraits.model_validate(raw)

    # Search RTB_ROBOTS directories and shipped canonical suites (`suites/*/robots/`)
    from . import folders
    from ..core.root import REPO

    search_roots = list(folders())
    suites_dir = REPO / "suites"
    if suites_dir.is_dir():
        for sdir in sorted(suites_dir.iterdir()):
            rdir = sdir / "robots"
            if rdir.is_dir():
                search_roots.append(rdir)

    for root in search_roots:
        cand = root / str(name_or_path) / "traits.yaml"
        if cand.is_file():
            raw = yaml.safe_load(cand.read_text(encoding="utf-8")) or {}
            return RobotTraits.model_validate(raw)

    raise KeyError(f"no RobotTraits found for {name_or_path!r}")
