"""What a robot needs to attempt each category of task, and what each robot has.

A robot can attempt a category when it has every capability of one of its sets in `RULES`; one that can't is N/A for it,
never a zero. `base` is any base. What a robot has is what its body declares, plus
- `camera`: it has one in this case;
- `floor`: it is low enough to clean one, within the `covered` check's default `max_z`.
"""

from __future__ import annotations

from functools import lru_cache

from ..robots import KITS, imported_traits, is_imported_robot, is_kit, kit_module, sheet_for
from .case import Case, Category
from .checks import CLEAN_MAX_Z

POINT = "point"  # the fake engine's test body, no product

# each set suffices
RULES: dict[Category, tuple[frozenset[str], ...]] = {
    "go": (frozenset({"base"}),),
    "dock": (frozenset({"base"}),),
    "find": (frozenset({"base", "camera"}), frozenset({"arm", "camera"})),  # an arm bolted down points its camera
    "follow": (frozenset({"base", "camera"}),),
    "inspect": (frozenset({"base", "camera"}),),
    "cover": (frozenset({"base.planar", "floor"}), frozenset({"base.flight"})),  # a drone surveys from the air
    "carry": (frozenset({"base", "arm", "gripper"}),),  # a base for the way to another room
    "pickup": (frozenset({"arm", "gripper"}),),
    "place": (frozenset({"arm", "gripper"}),),
    "push": (frozenset({"base.planar", "camera"}),),  # it must see what it pushes
}
DERIVED = ("camera", "floor")  # what `capabilities` adds


def robots() -> tuple[str, ...]:
    return (*KITS, POINT)


def has_body(robot: str, engine: str) -> bool:
    if engine == "fake":
        return robot == POINT
    if engine == "mujoco":
        return is_kit(robot) or is_imported_robot(robot)
    raise ValueError(f"no engine {engine!r}")


def _kit_class(robot: str):
    """The kit's MuJoCo class; None for a robot with no kit."""
    return kit_module(robot).Kit if is_kit(robot) else None


def declared(robot: str) -> frozenset[str]:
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
    cls = _kit_class(robot)
    if cls is not None:
        return 2 * cls.half_height <= CLEAN_MAX_Z + 1e-9
    traits = imported_traits(robot)
    return traits is not None and float(traits.height_m) <= CLEAN_MAX_Z + 1e-9


def footprint_radius(robot: str) -> float | None:
    """The body's radius on the floor, from which movers measure their gap to it; None for the point."""
    cls = _kit_class(robot)
    if cls is not None:
        return float(cls.radius)
    traits = imported_traits(robot)
    return None if traits is None else float(traits.footprint_radius_m)


@lru_cache(maxsize=None)
def widest_base() -> float:
    """The largest footprint radius of a robot with a base: a case composed for one robot must be clear for them all."""
    return max(radius for r in robots() if has(declared(r), "base") and (radius := footprint_radius(r)) is not None)


def has_camera(case: Case) -> bool:
    """Whether the episode's robot has a camera: a kit has its sheet's unless the case turns it off; the point has one
    only if the case asks ({} asks for the default)."""
    option, sheet = case.robot.options.get("camera"), sheet_for(case.robot.name)
    if sheet is not None:
        return bool(sheet.cameras) and option is not False
    traits = imported_traits(case.robot.name)
    if traits is not None:
        return traits.camera_enabled(case.robot.options)
    return option not in (None, False)


def capabilities(case: Case) -> frozenset[str]:
    robot = case.robot.name
    return (declared(robot) | ({"camera"} if has_camera(case) else set())
            | ({"floor"} if low_enough_to_clean(robot) else set()))


def own_capabilities(robot: str) -> frozenset[str]:
    """`capabilities` in a case that leaves the robot's camera as its body has it."""
    sheet = sheet_for(robot)
    if sheet is not None:
        camera = bool(sheet.cameras)
    else:
        traits = imported_traits(robot)
        camera = traits.camera_enabled({}) if traits is not None else False
    return declared(robot) | ({"camera"} if camera else set()) | ({"floor"} if low_enough_to_clean(robot) else set())


def vocabulary() -> frozenset[str]:
    return frozenset().union(*(declared(r) for r in robots())) | set(DERIVED)


def has(caps: frozenset[str], need: str) -> bool:
    """Whether the capabilities hold `need` or one under it (`base.planar` is a `base`)."""
    return any(c == need or c.startswith(need + ".") for c in caps)


def can_attempt(category: Category, caps: frozenset[str]) -> bool:
    return any(all(has(caps, need) for need in needs) for needs in RULES[category])
