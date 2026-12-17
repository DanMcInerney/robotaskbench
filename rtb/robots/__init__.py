"""Robot packages: a robot is a folder holding `robot.yaml`, its manifest, and `kit.py`, with whatever more code of its
own it carries. The seven RTB ships are folders of rtb/robots/;
`RTB_ROBOTS` names more folders that hold robots' folders, `os.pathsep` between them. Installing one is trusting it: its
code runs in the world.

A package's code is imported as `rtb.robots.<name>`: this package's `__path__` is every folder that holds robots', so
`rtb.robots.turtlebot3.wire` is rtb/robots/turtlebot3/wire.py, and a package from elsewhere imports RTB's shared code
by its full name (`rtb.kits.pilot`) as RTB's own do. Every robot has `kit.py` (its datasheet `SHEET`, its emulation
`Kit` and its `Pilot`: rtb/kits/__init__.py; a robot with no code of its own is not built yet) and, to be reached by a
solver, `wire.py` (`KIT_LINK`: rtb/kits/wire.py).

**What a package from elsewhere cannot have yet:** a robot's computer, its firmware and a pinned model are built into
RTB's images from RTB's tree (rtb/install/images.py), so a package of an `RTB_ROBOTS` folder that names `firmware` or a
model it pins is refused by name. So is any computer whose Dockerfile, base's inputs or files are not in RTB's tree,
where its base is named or its layer made (images.py's `base_key` and `robot_layer`), not here: a world's container
reads every manifest, and its tree holds no docker/.

**The manifest**, every field but `name` and `link` optional, and nothing else allowed:
- `name`: the robot's name, its folder's and its import name's.
- `link: {level}`: how deep RTB's realism goes behind the product's own interface: `driver` (RTB is the hardware
  driver), `device` (RTB is the buses and chips under the maker's driver) or `firmware` (and the board under the
  maker's firmware). The design's §8.2.
- `computer`: the robot's own computer, a container on its own network: `image`, RTB's name for it (lower case, and no
  other robot's or the seal's: rtb/install/images.py); `base`, what its base is built from besides
  docker/<image>.Dockerfile (`inputs`, files or folders of RTB's tree, every one hashed into the base's name;
  `from_world`, whether it copies programs from the world's base; `build`, the minutes it takes and the gigabytes it
  holds); and `files`, what the tree's layer puts in it besides the host's launcher, each place in the image from a file
  of RTB's tree (rtb/install/images.py).
- `model`: what the world's base holds of its body: `pinned`, the package's module that pins its files (`MODEL_CACHE`
  and `MODEL_FILES`, fetched from its maker into assets/cache), or `menagerie`, MuJoCo Menagerie's models it takes at
  the version uv.lock pins.
- `firmware`: the package's module whose `BUILD` is its microcontroller's program (rtb/kits/firmware_build.py).
- `sdks`: its maker's client libraries, as Python imports them (pyproject.toml's group `sdks`).
- `drive`: how the house drives a robot that takes velocities on a ROS 2 topic (rtb/kits/drive.py): `topic`,
  `message` (geometry_msgs' `Twist` or `TwistStamped`), `max` (its top speeds ahead and turning, m/s and rad/s), and
  `activate`, ros2_control's controllers it switches on first, as an owner's joystick does.

Standard library only until a manifest is read: a firmware stage's image imports a package's build module, and with it
this one, with nothing else installed.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

MANIFEST = "robot.yaml"
LEVELS = ("driver", "device", "firmware")
SETTING = "RTB_ROBOTS"
HERE = Path(__file__).resolve().parent


def folders() -> tuple[Path, ...]:
    """The folders that hold robots' folders: rtb/robots/, then each `RTB_ROBOTS` names, in its order."""
    named = (Path(p).expanduser().resolve() for p in os.environ.get(SETTING, "").split(os.pathsep) if p.strip())
    return tuple(dict.fromkeys((HERE, *named)))


__path__ = [str(f) for f in folders()]  # noqa: F811 (a package's own: where `rtb.robots.<name>` is looked for)


class Refused(ValueError):
    """A manifest RTB can't take, or two robots of one name: which file, and why."""


@dataclass(frozen=True)
class Base:
    inputs: tuple[str, ...]
    from_world: bool
    minutes: int
    gb: float


@dataclass(frozen=True)
class Computer:
    image: str
    base: Base
    files: tuple[tuple[str, str], ...]  # (its place in the image, the file of RTB's tree), in the manifest's order


@dataclass(frozen=True)
class Drive:
    topic: str
    message: str  # Twist or TwistStamped
    max: tuple[float, float]  # m/s, rad/s
    activate: tuple[str, ...]


MESSAGES = ("Twist", "TwistStamped")


@dataclass(frozen=True)
class Robot:
    name: str
    folder: Path
    level: str
    computer: Computer | None
    pinned: str | None  # `rtb.robots.<name>.<module>`, which pins the model's files
    menagerie: tuple[str, ...]
    firmware: str | None  # `rtb.robots.<name>.<module>`, whose BUILD is the firmware's build
    sdks: tuple[str, ...]
    drive: Drive | None


@lru_cache(maxsize=None)
def found() -> dict[str, Path]:
    """Every robot's folder, by name, in name order. Two of one name are refused, whichever folders hold them."""
    out: dict[str, Path] = {}
    for holder in folders():
        for folder in sorted(p for p in holder.iterdir() if (p / MANIFEST).is_file()) if holder.is_dir() else ():
            if folder.name in out:
                raise Refused(f"two robots named {folder.name!r}: {out[folder.name]} and {folder}")
            out[folder.name] = folder
    return dict(sorted(out.items()))


def names() -> tuple[str, ...]:
    return tuple(found())


def every() -> tuple[Robot, ...]:
    return tuple(robot(n) for n in found())


@lru_cache(maxsize=None)
def digest(name: str) -> str:
    """The robot `name`'s package by content: a hash of every file of its folder, each by its path in it, as a trial's
    record names it (rtb/record's `trial.json`) beside RTB's own tree. Python's compiled files are not its own."""
    import hashlib

    folder, h = robot(name).folder, hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        h.update(path.relative_to(folder).as_posix().encode("utf-8") + b"\0")
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()[:16]


@lru_cache(maxsize=None)
def robot(name: str) -> Robot:
    """The robot `name`'s manifest, read and checked."""
    folder = found().get(name)
    if folder is None:
        raise Refused(f"no robot {name!r}: RTB has {', '.join(found()) or 'none'} (rtb/robots/, and {SETTING})")
    return _read(folder)


def _read(folder: Path) -> Robot:
    import yaml

    path = folder / MANIFEST
    body = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    def refuse(why: str) -> Refused:
        return Refused(f"{path}: {why}")

    def table(value, where: str, allowed: set[str], needed: set[str] = frozenset()) -> dict:
        if not isinstance(value, dict):
            raise refuse(f"{where} is a mapping")
        if set(value) - allowed:
            raise refuse(f"{where} has no field {', '.join(sorted(set(value) - allowed))}")
        if needed - set(value):
            raise refuse(f"{where} needs {', '.join(sorted(needed - set(value)))}")
        return value

    def words(value, where: str) -> tuple[str, ...]:
        if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
            raise refuse(f"{where} is a list of names")
        return tuple(value)

    def module(value, where: str) -> str:
        if not isinstance(value, str) or not value.isidentifier() or not (folder / f"{value}.py").is_file():
            raise refuse(f"{where} names a module of the package's own, {value!r} is none")
        if folder.parent != HERE:
            raise refuse(f"{where} is built into RTB's images from RTB's tree, which a package from {SETTING} is not "
                         "in: it cannot have one yet")
        return f"rtb.robots.{folder.name}.{value}"

    def number(value, where: str, kind: type = float) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float) if kind is float else int) or value <= 0:
            raise refuse(f"{where} is a {'whole ' if kind is int else ''}number over 0, not {value!r}")
        return kind(value)

    table(body, "the manifest", {"name", "link", "computer", "model", "firmware", "sdks", "drive"}, {"name", "link"})
    if body["name"] != folder.name or not folder.name.isidentifier() or folder.name != folder.name.lower():
        raise refuse(f"its name is its folder's, a lower-case Python name: {body['name']!r} in {folder.name}/")
    if not (folder / "kit.py").is_file():
        raise refuse(f"a robot's package has kit.py, its datasheet, emulation and pilot (rtb/kits/__init__.py), and "
                     f"{folder} has none: a robot with no code of its own is not built yet")
    level = table(body["link"], "link", {"level"}, {"level"})["level"]
    if level not in LEVELS:
        raise refuse(f"link's level is one of {', '.join(LEVELS)}, not {level!r}")
    computer = None
    if "computer" in body:
        c = table(body["computer"], "computer", {"image", "base", "files"}, {"image", "base"})
        b = table(c["base"], "computer's base", {"inputs", "from_world", "build"}, {"inputs", "build"})
        build = table(b["build"], "the base's build", {"minutes", "gb"}, {"minutes", "gb"})
        if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", str(c["image"])):
            raise refuse(f"computer's image is a name Docker takes, in lower case: {c['image']!r}")
        given = c.get("files", {})
        files = table(given, "computer's files", set(given) if isinstance(given, dict) else set())
        if not all(isinstance(v, str) and k.startswith("/") for k, v in files.items()):
            raise refuse("computer's files map a place in the image (from /) to a file of RTB's tree")
        if not isinstance(b.get("from_world", False), bool):
            raise refuse(f"the base's from_world is true or false, not {b['from_world']!r}")
        computer = Computer(image=str(c["image"]), files=tuple(files.items()),
                            base=Base(inputs=words(b["inputs"], "the base's inputs"),
                                      from_world=b.get("from_world", False),
                                      minutes=number(build["minutes"], "the base's build's minutes", int),
                                      gb=number(build["gb"], "the base's build's gb")))
    model = table(body.get("model", {}), "model", {"pinned", "menagerie"})
    drive = None
    if "drive" in body:
        d = table(body["drive"], "drive", {"topic", "message", "max", "activate"}, {"topic", "message", "max"})
        top = d["max"]
        if not (isinstance(top, list) and len(top) == 2 and all(isinstance(v, (int, float)) and v > 0 for v in top)):
            raise refuse("drive's max is its top speeds ahead and turning, two numbers over 0: [m/s, rad/s]")
        if d["message"] not in MESSAGES or not str(d["topic"]).startswith("/"):
            raise refuse(f"drive's topic is a ROS 2 name from /, and its message one of {', '.join(MESSAGES)}")
        drive = Drive(topic=d["topic"], message=d["message"], max=(float(top[0]), float(top[1])),
                      activate=words(d["activate"], "drive's activate") if "activate" in d else ())
    return Robot(name=folder.name, folder=folder, level=level, computer=computer,
                 pinned=module(model["pinned"], "model's pinned") if "pinned" in model else None,
                 menagerie=words(model["menagerie"], "model's menagerie") if "menagerie" in model else (),
                 firmware=module(body["firmware"], "firmware") if "firmware" in body else None,
                 sdks=words(body["sdks"], "sdks") if "sdks" in body else (), drive=drive)
