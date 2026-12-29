"""What a robot that is data says of itself: `traits.yaml` in its folder. What it can do follows from that."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

LocomotionKind = Literal["none", "diff", "omni", "ackermann", "legged", "rotor", "vtol", "marine"]
SensorKind = Literal["camera", "rgbd", "lidar", "imu", "rangefinder", "bumper", "force_torque", "gps", "optical_flow"]
BridgeKind = Literal["ros2", "px4_sitl"]
SENSED = {"camera": {"camera.front"}, "rgbd": {"camera.front", "camera.depth"}, "lidar": {"lidar.2d"}}  # any other kind is `sensor.<kind>`


class _Part(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LocomotionTrait(_Part):
    kind: LocomotionKind = "none"  # rtb/mujoco/robots/drives.py has a class for each
    max_speed_mps: float = Field(default=0.0, ge=0.0)
    max_yaw_rate_rad_s: float = Field(default=0.0, ge=0.0)
    max_climb_mps: float = Field(default=0.0, ge=0.0)
    cruise_z_m: float | None = Field(default=None, gt=0.0)
    # of wheels and a car. What isn't given is measured on the model
    wheel_radius_m: float | None = Field(default=None, gt=0.0)
    track_m: float | None = Field(default=None, gt=0.0)
    wheelbase_m: float | None = Field(default=None, gt=0.0)
    max_steer_rad: float | None = Field(default=None, gt=0.0)


class ManipulatorTrait(_Part):
    name: str = "arm"
    dof: int = Field(ge=1)
    reach_m: float = Field(default=0.35, gt=0.0)
    reach_min_m: float = Field(default=0.05, ge=0.0)
    gripper_max_m: float | None = Field(default=None, ge=0.0)
    gripper_close_is_low: bool = False  # its lowest order shuts it, not its highest
    ee_body: str = ""
    ee_site: str = ""  # between the fingertips
    # by name. With neither joints nor motors, those that look like an arm's and a gripper's
    joints: list[str] = Field(default_factory=list)
    gripper_joints: list[str] = Field(default_factory=list)
    actuators: list[str] = Field(default_factory=list)
    gripper_actuators: list[str] = Field(default_factory=list)


class SensorTrait(_Part):
    name: str
    kind: SensorKind  # rtb/mujoco/robots/senses.py has a class for each but the cameras
    hz: float = Field(default=20.0, gt=0.0)
    body: str = ""
    extra: dict[str, Any] = Field(default_factory=dict)


class RobotTraits(_Part):
    name: str
    product: str = ""  # what its maker calls it, as a solver is told
    notes: list[str] = Field(default_factory=list)  # where RTB's copy differs from the product, told to a solver
    bridge: BridgeKind = "ros2"  # what it is spoken to in
    root_body: str = "base_link"
    fixed_base: bool = False
    footprint_radius_m: float = Field(default=0.2, gt=0.0)
    height_m: float = Field(default=0.2, gt=0.0)
    mass_kg: float = Field(default=1.0, gt=0.0)
    timestep_s: float = Field(default=0.002, gt=0.0)
    locomotion: LocomotionTrait = Field(default_factory=LocomotionTrait)
    manipulators: list[ManipulatorTrait] = Field(default_factory=list)
    sensors: list[SensorTrait] = Field(default_factory=list)
    model_file: str | None = None  # model.xml, where it isn't one of MuJoCo Menagerie's
    menagerie_model: str | None = None
    menagerie_entry: str | None = None
    default_qpos: dict[str, float] = Field(default_factory=dict)  # its joints as it starts
    contact_materials: dict[str, str] = Field(default_factory=dict)  # of its `jaw` and `wheel` (rtb/core/materials.yaml)
    extra: dict[str, Any] = Field(default_factory=dict)

    def camera_enabled(self, options: dict) -> bool:
        """A declared camera or one the case asks for, unless either switch disables it."""
        option = options.get("camera")
        sensors = options.get("sensors") or {}
        return (option is not False and sensors.get("camera") is not False
                and (option is not None or "camera" in sensors or any(s.kind in ("camera", "rgbd") for s in self.sensors)))

    def sensor_cfg(self, kind: str, options: dict | None = None) -> dict[str, Any] | None:
        """As its traits say, with what the case's options change. None without one."""
        asked = ((options or {}).get("sensors") or {}).get(kind)
        has = next((s for s in self.sensors if s.kind == kind), None)
        if asked is False or (has is None and asked is None and (kind != "imu" or self.locomotion.kind == "none")):
            return None  # whatever moves has an IMU
        return {**({"num_rays": 360, "range_min": 0.12, "range_max": 10.0, "hz": 10.0} if kind == "lidar" else {}),
                **({"name": has.name, "hz": has.hz, "body": has.body, **has.extra} if has else {}), **(asked if isinstance(asked, dict) else {})}

    def capabilities(self) -> set[str]:
        """In rtb/core/categories.py's words."""
        kind, hands = self.locomotion.kind, self.manipulators
        can = set() if kind == "none" else {"base.planar", f"locomotion.{kind}", *(["base.flight"] if kind in ("rotor", "vtol") else [])}
        can |= {"arm.ee"} if hands else set()
        can |= {"arm.bimanual"} if len(hands) > 1 else set()
        can |= {"gripper.parallel"} if any(hand.gripper_max_m for hand in hands) else set()
        for sensor in self.sensors:
            can |= SENSED.get(sensor.kind, {f"sensor.{sensor.kind}"}) | ({"camera.depth"} if sensor.extra.get("depth") else set())
        return can


def traits_for(robot: str | Path) -> RobotTraits:
    """By the folder's path or its name."""
    import yaml

    from . import imported_robot_dir

    folder = imported_robot_dir(str(robot))
    if folder is None:
        raise KeyError(f"no robot {str(robot)!r}: a folder with a traits.yaml")
    return RobotTraits.model_validate(yaml.safe_load((folder / "traits.yaml").read_text(encoding="utf-8")))
