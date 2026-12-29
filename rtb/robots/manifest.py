"""What a robot's manifest, `robot.yaml`, holds. rtb/robots/__init__.py finds the robots, and reads one by `read`.

RTB's images are built from RTB's tree, so a package from elsewhere can't have a `firmware` or a `pinned` model."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError

from . import HERE, MANIFEST, SETTING, Refused

Name = Annotated[str, Field(min_length=1)]
Positive = Annotated[float, Field(gt=0)]


class _Part(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Link(_Part):
    level: Literal["driver", "device", "firmware"] = Field(description=(
        "How deep RTB goes behind the product's interface: it is the hardware driver (driver), the buses and chips under "
        "it (device), or the board under that (firmware)"))


class Build(_Part):
    minutes: Annotated[int, Field(gt=0)]
    gb: Positive


class Base(_Part):
    inputs: tuple[Name, ...] = Field(description="What it is built from, besides docker/<image>.Dockerfile")
    build: Build


class Computer(_Part):
    image: Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_.-]*$")]
    base: Base
    files: dict[Annotated[str, Field(pattern="^/")], str] = Field(
        {}, description="RTB's files put over the base: the place in the image, and the file in RTB's tree")


class Model(_Part):
    pinned: Name | None = Field(None, description="The package's module that has MODEL_CACHE and MODEL_FILES")
    menagerie: tuple[Name, ...] = Field((), description="MuJoCo Menagerie's models, which are in the world's base")
    mounted: bool = Field(False, description="Those models are in assets/cache alone")


class Drive(_Part):
    topic: Annotated[str, Field(pattern="^/")]
    message: Literal["Twist", "TwistStamped"]
    max: tuple[Positive, Positive] = Field(description="m/s ahead, rad/s")


class Robot(_Part):
    """A robot package's `robot.yaml`."""

    name: str = Field(pattern="^[a-z_][a-z0-9_]*$", description="Its folder's")
    link: Link
    software: tuple[Name, ...] = Field((), description=(
        "Its maker's programs and versions, as RTB runs them. A robot that names none runs RTB's stand-ins"))
    computer: Computer | None = Field(None, description="Its own computer's container (rtb/install/images.py)")
    model: Model = Model()
    firmware: Name | None = Field(None, description=(
        "The package's module whose BUILD is its microcontroller's program (rtb/kits/firmware_build.py)"))
    sdks: tuple[Name, ...] = Field((), description="Its maker's client libraries, of pyproject.toml's group `sdks`")
    drive: Drive | None = Field(None, description="How RTB's relay drives it on a ROS 2 topic (rtb/kits/drive.py)")
    _folder: Path = PrivateAttr()

    @property
    def folder(self) -> Path:
        return self._folder


def read(folder: Path) -> Robot:
    path = folder / MANIFEST
    try:
        robot = Robot.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    except ValidationError as e:
        raise Refused(f"{path}: " + "; ".join(f"{'.'.join(map(str, wrong['loc']))}: {wrong['msg']}"
                                              for wrong in e.errors())) from None
    robot._folder = folder
    if robot.name != folder.name:
        raise Refused(f"{path}: name: its folder's is {folder.name}, not {robot.name}")
    if not (folder / "kit.py").is_file():
        raise Refused(f"{path}: a robot's package has kit.py, its datasheet, emulation and pilot (rtb/kits/__init__.py)")
    for field, module in (("model.pinned", robot.model.pinned), ("firmware", robot.firmware)):
        if module is not None and not (folder / f"{module}.py").is_file():
            raise Refused(f"{path}: {field}: the package has no module {module!r}")
        if module is not None and folder.parent != HERE:
            raise Refused(f"{path}: {field}: it is built into RTB's images from RTB's tree, which a package from "
                          f"{SETTING} is not in")
    return robot
