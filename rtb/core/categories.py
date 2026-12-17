"""What a robot needs to attempt each case category, and what each robot has.

A case names one category per part of its task (`Case.category`, rtb/core/case.py). A robot can attempt a category
when it has every capability of one of the category's sets in `RULES`, and the shipped benchmark (cases/shipped.yaml)
lists only pairs whose robot can attempt each part of its case: tests/test_cases.py checks every shipped pair and both
modes (the robot tools, and sealed on the product's own link). A robot that cannot attempt a category is N/A for it,
never a zero (`pairs.na_result`).

The robots are the kits (rtb/kits/) and the fake plant's `point`, a test body that is no product. The capabilities
are derived, never listed here:
- what the body declares: a kit's datasheet (`Sheet.capabilities`); the fake plant's point is `base.planar`, as the
  fake plant declares;
- `camera`: the episode's robot has a camera there, as the plant decides it (`has_camera`);
- `floor`: the body is low enough to clean a floor: its full height (twice its `half_height`) is within the `covered`
  check's default `max_z` (`CLEAN_MAX_Z`). Cover is attempted on the floor by a low planar base, or from the air by any
  flyer (the `covered` check's `min_z` band).

A Pickup, which lifts a thing and holds it, needs an arm and a gripper, as a Place does, which puts a thing down in a
station's tray; a Carry, which brings a thing to another room, a base besides. A Find is done by a base with a camera,
which drives to the thing, or by an arm with one, which points it at the thing from where it is bolted (a station's
Find: rtb/core/abilities.py says where each robot works, and which blocks are done there).

A rule's `base` is any base, `base.planar` or `base.flight`, as a verb's needs are read (rtb/core/commands.py).

Nothing here imports an engine until it is asked about a robot: what a body declares and how tall it is come from
its own module, which is an engine's (a kit's).
"""

from __future__ import annotations

from functools import lru_cache

from .case import Case, Category
from .checks import CLEAN_MAX_Z

POINT = "point"  # the fake plant's robot, for fast contract tests: no product, and no MuJoCo body

# category -> the capability sets that each suffice
RULES: dict[Category, tuple[frozenset[str], ...]] = {
    "go": (frozenset({"base"}),),
    "dock": (frozenset({"base"}),),
    "find": (frozenset({"base", "camera"}), frozenset({"arm", "camera"})),  # an arm bolted down points its camera
    "follow": (frozenset({"base", "camera"}),),
    "inspect": (frozenset({"base", "camera"}),),
    "cover": (frozenset({"base.planar", "floor"}), frozenset({"base.flight"})),  # a drone surveys from the air
    "carry": (frozenset({"base", "arm", "gripper"}),),  # a Pickup, and the way to another room
    "pickup": (frozenset({"arm", "gripper"}),),
    "place": (frozenset({"arm", "gripper"}),),  # a station's: into its tray
    "push": (frozenset({"base.planar", "camera"}),),  # it must see what it pushes
}
DERIVED = ("camera", "floor")  # what `capabilities` adds to what a body declares


def robots() -> tuple[str, ...]:
    """Every robot a case may name: the kits, then the fake plant's point."""
    from ..kits import KITS

    return (*KITS, POINT)


def _imported_robot_dir(robot: str, *, external_only: bool = False):
    """Resolve the package once, optionally returning only packages a peer must receive.

    A bundled name identifies a robot in a station. Replacing it with a temporary
    directory changes that identity even when the package bytes match.
    """
    from pathlib import Path
    from ..robots import HERE, folders

    p = Path(robot)
    if p.is_dir() and (p / "traits.yaml").is_file():
        return p.resolve()
    if p.is_file() and p.name == "traits.yaml":
        return p.parent.resolve()
    for root in folders():
        cand = root / robot
        if cand.is_dir() and (cand / "traits.yaml").is_file():
            if external_only and root == HERE and robot == cand.name:
                return None
            return cand.resolve()
    from .root import REPO

    suites_root = REPO / "suites"
    if suites_root.is_dir():
        for suite_dir in sorted(suites_root.iterdir()):
            cand = suite_dir / "robots" / robot
            if cand.is_dir() and (cand / "traits.yaml").is_file():
                if external_only and robot == cand.name:
                    return None
                return cand.resolve()
    return None


def imported_traits(robot: str):
    pkg = _imported_robot_dir(robot)
    if pkg is None:
        return None
    from ..robots.traits import traits_for

    return traits_for(pkg)


def is_imported_robot(robot: str) -> bool:
    return _imported_robot_dir(robot) is not None


def has_body(robot: str, engine: str) -> bool:
    """Whether `engine` can build the robot: MuJoCo every kit and imported robot package, the fake plant only its
    point."""
    from ..kits import is_kit

    if engine == "fake":
        return robot == POINT
    if engine == "mujoco":
        return is_kit(robot) or is_imported_robot(robot)
    raise ValueError(f"no engine {engine!r}")


def _kit_class(robot: str):
    """The kit's MuJoCo class, not built; None for the point, which has no body."""
    from ..kits import is_kit, kit_module

    return kit_module(robot).Kit if is_kit(robot) else None


def declared(robot: str) -> frozenset[str]:
    """What the body declares: its kit's datasheet, an imported package's `traits.yaml`, or `base.planar` for point."""
    from ..kits import sheet_for

    sheet = sheet_for(robot)
    if sheet is not None:
        return frozenset(sheet.capabilities)
    traits = imported_traits(robot)
    if traits is not None:
        return frozenset(traits.capabilities())
    if robot != POINT:
        raise ValueError(f"no robot {robot!r}; robots: {', '.join(robots())} (or an imported robot package dir)")
    return frozenset({"base.planar"})


def low_enough_to_clean(robot: str) -> bool:
    """Whether the body is low enough to clean a floor: twice its `half_height` within `covered`'s default max_z. The
    point has no MuJoCo body, so no height here, and is not."""
    cls = _kit_class(robot)
    if cls is not None:
        return 2 * cls.half_height <= CLEAN_MAX_Z + 1e-9
    traits = imported_traits(robot)
    return traits is not None and float(traits.height_m) <= CLEAN_MAX_Z + 1e-9


def footprint_radius(robot: str) -> float | None:
    """The body's footprint radius, as movers measure their gap to it (its kit class's `radius`); None for the
    point."""
    cls = _kit_class(robot)
    if cls is not None:
        return float(cls.radius)
    traits = imported_traits(robot)
    return None if traits is None else float(traits.footprint_radius_m)


@lru_cache(maxsize=None)
def widest_base() -> float:
    """The widest footprint radius of the robots with a base. A case composed for one robot is composed for all of
    them, so what the scene rule keeps clear of a robot, it keeps clear of this one (`scene.plan`)."""
    return max(radius for r in robots() if has(declared(r), "base") and (radius := footprint_radius(r)) is not None)


def has_camera(case: Case, sealed: bool = False) -> bool:
    """Whether the episode's robot has a camera, as the plant decides it (`camera.front`): a kit has the camera its
    sheet lists unless the case turns it off; any other body has one when the case's robot options ask for it ({} is a
    camera with default settings). `sealed`: the agent sees only through the product's links, so a kit whose links do
    not carry its camera (`kits.wire.carries_camera`: the Crazyflie's where the case turns its camera stream off) has
    none there."""
    from ..kits import sheet_for  # a kit's module is imported only for a robot that is one

    option, sheet = case.robot.options.get("camera"), sheet_for(case.robot.name)
    if sheet is not None:
        if sealed:
            from ..kits.wire import carries_camera

            if not carries_camera(case.robot.name, case.robot.options):
                return False
        return bool(sheet.cameras) and option is not False
    traits = imported_traits(case.robot.name)
    if traits is not None:
        return traits.camera_enabled(case.robot.options)
    return option not in (None, False)


def own_camera_hz(robot: str) -> float | None:
    """The new pictures a second a kit's camera is shown at in every case (its sheet's first camera's `hz`, the
    Microduck's 30); None for a robot that takes the case's rate."""
    from ..kits import sheet_for

    sheet = sheet_for(robot)
    return sheet.cameras[0].hz if sheet is not None and sheet.cameras else None


def capabilities(case: Case, sealed: bool = False) -> frozenset[str]:
    """What the episode's robot has: what its body declares, `camera` if it has one there, and `floor` if it is low
    enough to clean."""
    robot = case.robot.name
    return (declared(robot) | ({"camera"} if has_camera(case, sealed) else set())
            | ({"floor"} if low_enough_to_clean(robot) else set()))


def own_capabilities(robot: str, sealed: bool = False) -> frozenset[str]:
    """What the robot has in a case that leaves its camera as its body has it (`capabilities` of such a case): what
    its body declares, the camera its sheet lists (sealed: where its link carries it), and `floor` if it is low
    enough to clean. The fake plant's point has no camera unless a case asks for one."""
    from ..kits import sheet_for

    sheet = sheet_for(robot)
    if sheet is not None:
        camera = bool(sheet.cameras)
    else:
        traits = imported_traits(robot)
        camera = traits.camera_enabled({}) if traits is not None else False
    if camera and sealed and sheet is not None:
        from ..kits.wire import carries_camera

        camera = carries_camera(robot, {})
    return declared(robot) | ({"camera"} if camera else set()) | ({"floor"} if low_enough_to_clean(robot) else set())


def vocabulary() -> frozenset[str]:
    """Every capability a robot can have: what any body declares, and the derived ones."""
    return frozenset().union(*(declared(r) for r in robots())) | set(DERIVED)


def has(caps: frozenset[str], need: str) -> bool:
    """Whether the capabilities hold `need` or one under it (`base` is held by `base.planar`)."""
    return any(c == need or c.startswith(need + ".") for c in caps)


def can_attempt(category: Category, caps: frozenset[str]) -> bool:
    """Whether a robot with these capabilities has all of one of the category's sets."""
    return any(all(has(caps, need) for need in needs) for needs in RULES[category])


def cannot_attempt(case: Case, sealed: bool = False) -> list[str]:
    """The parts of the case the episode's robot cannot attempt, each with what it lacks; empty when it can attempt
    them all."""
    caps = capabilities(case, sealed)
    return [f"part {i + 1} ({c}) needs {' or '.join(' + '.join(sorted(s)) for s in RULES[c])}; {case.robot.name} has "
            f"{', '.join(sorted(caps))}" for i, c in enumerate(case.category) if not can_attempt(c, caps)]
