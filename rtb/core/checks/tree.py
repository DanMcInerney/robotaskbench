"""A check tree compiled from its case file, and what it names."""

from __future__ import annotations

from collections.abc import Iterator

from ..world import WorldMap
from .leaves import (Check, _After, _Aligned, _All, _Any, _AtRest, _Count, _JointState, _MotorsStopped,
                     _Not, _Parked, _Upright)
from .reach import _Contact, _Held, _Inside, _Near, _OnTop, _Relative
from .temporal import _Always, _Ever, _HeldFor, _Then
from .trackers import _Answered, _Covered, _Follows, _InView


def first_then(check: Check) -> _Then | None:
    """By which the referee counts the parts."""
    return next((part for part, _ in check.nodes() if isinstance(part, _Then)), None)


def judged_regions(check: Check) -> list[dict]:
    """Each region a compiled check judges an entity inside, where it judges it. `kept_out`: the check wants it out."""
    return [{"entity": c.entity, "region": c.name, "min": [float(v) for v in c.region.min[:2]],
             "max": [float(v) for v in c.region.max[:2]], "z": None if c.z is None else list(c.z),
             "kept_out": not wanted}
            for c, wanted in check.nodes() if isinstance(c, _Inside)]


def _last_hold(tree: dict) -> tuple[dict, float]:
    """A check without its last step's hold, and the seconds of that."""
    (op, arg), = tree.items()
    if op == "held_for":
        return arg["check"], float(arg["seconds"])
    if op == "then":
        last, hold_s = _last_hold(arg[-1])
        return {op: [*arg[:-1], last]}, hold_s
    if op in ("always", "ever"):
        inner, hold_s = _last_hold(arg)
        return {op: inner}, hold_s
    parts = arg if op in ("all", "any") else arg.get("checks") if op == "count" else None
    if parts is None:
        return tree, 0.0
    bare = [_last_hold(part) for part in parts]
    trees = [part for part, _ in bare]
    return {op: {**arg, "checks": trees} if op == "count" else trees}, max((hold_s for _, hold_s in bare), default=0.0)


def claim_basis(tree: dict) -> dict:
    """What must hold while a claim is judged: the success check without its last step's hold, which may run on."""
    return _last_hold(tree)[0]


def claim_hold_s(tree: dict) -> float:
    return _last_hold(tree)[1]


def required_wait_s(check: Check, start_s: float) -> float:
    """The least time the goal's timers take. A wait on only one of the ways to the goal doesn't count."""
    if isinstance(check, _After):
        return max(0.0, check.seconds - start_s)
    if isinstance(check, _HeldFor):
        return required_wait_s(check.part, start_s) + check.seconds
    if isinstance(check, _Ever):
        return required_wait_s(check.part, start_s)
    if isinstance(check, _Then):
        t = start_s
        for part in check.parts:
            t += required_wait_s(part, t)
        return t - start_s
    if isinstance(check, _All):
        return max((required_wait_s(p, start_s) for p in check.parts), default=0.0)
    if isinstance(check, _Any):
        return min((required_wait_s(p, start_s) for p in check.parts), default=0.0)
    if isinstance(check, _Count) and 0 < check.at_least <= len(check.parts):
        return sorted(required_wait_s(p, start_s) for p in check.parts)[check.at_least - 1]
    return 0.0


LEAVES = {leaf.op: leaf for leaf in (_After, _Aligned, _AtRest, _MotorsStopped, _Parked, _Upright, _JointState, _Inside, _Near,
                                     _Relative, _Contact, _Held, _OnTop, _Covered, _InView, _Follows, _Answered)}
TRACKER_GROUPS = ("coverage", "sight", "follow", "touch")  # the answer's tracker the referee updates itself


def compile_check(tree: dict, world: WorldMap, ctx: dict | None = None, arm_last: bool = True) -> Check:
    """`ctx`: the trackers that one referee's checks share. `arm_last`: a `then` asks its last part, too, to have been
    false since the one before it."""
    if not isinstance(tree, dict) or len(tree) != 1:
        raise ValueError(f"a check is a one-key mapping, got {tree!r}")

    def part(tree: dict) -> Check:
        return compile_check(tree, world, ctx, arm_last)

    (op, arg), = tree.items()
    if op in LEAVES:
        return LEAVES[op](world, ctx=ctx, **arg)
    if op in ("all", "any", "then"):
        if not isinstance(arg, list):
            raise ValueError(f"{op} takes a list of checks, got {arg!r}")
        parts = [part(t) for t in arg]
        return _Then(parts, arm_last) if op == "then" else _All(parts) if op == "all" else _Any(parts)
    if op in _ROUND_ONE:
        return _ROUND_ONE[op](part(arg))
    if op == "held_for":
        return _HeldFor(part(arg["check"]), arg["seconds"])
    if op == "each":
        return _All([part(t) for t in _per_entity(op, arg, ctx)] or [_Any([])])  # with none, it never holds
    if op == "count":
        if not isinstance(arg, dict) or "at_least" not in arg:
            raise ValueError(f"count takes `at_least`, and `checks` or what `each` takes; got {arg!r}")
        rest = {k: v for k, v in arg.items() if k != "at_least"}
        return _Count([part(t) for t in (arg["checks"] if "checks" in arg else _per_entity(op, rest, ctx))],
                      int(arg["at_least"]))
    valid = sorted({*LEAVES, *_ROUND_ONE, "all", "any", "then", "held_for", "each", "count"})
    raise ValueError(f"unknown check {op!r}; choices: {', '.join(valid)}")


_ROUND_ONE = {"not": _Not, "ever": _Ever, "always": _Always, "never": lambda part: _Always(part, turns=True)}


def compile_claim_basis(tree: dict, world: WorldMap, ctx: dict | None = None) -> Check:
    """Without `arm_last`: the success check itself still keeps the order."""
    return compile_check(claim_basis(tree), world, ctx, arm_last=False)


def _per_entity(op: str, arg: dict, ctx: dict | None) -> list[dict]:
    """The check once per matching entity, "$" standing for its name."""
    given = set(arg) & {"tag", "not_tag", "entities"}
    if len(given) != 1 or "check" not in arg or ("entities" in arg and not isinstance(arg["entities"], list)):
        raise ValueError(f"{op} takes one of tag, not_tag or entities (a list), and check; got {sorted(arg)}")
    objects = None if ctx is None else ctx.get("objects")
    names = arg["entities"] if "entities" in arg else ["$"] if objects is None else _tagged(arg, objects)
    return [_substitute(arg["check"], n) for n in names]


def _tagged(arg: dict, objects: dict[str, set]) -> list[str]:
    if "tag" in arg:
        return [n for n, tags in objects.items() if arg["tag"] in tags]
    return [n for n, tags in objects.items() if arg["not_tag"] not in tags]


def _substitute(tree, name: str):
    if isinstance(tree, dict):
        return {k: _substitute(v, name) for k, v in tree.items()}
    if isinstance(tree, list):
        return [_substitute(v, name) for v in tree]
    return name if tree == "$" else tree


def nodes(tree, wanted: bool = True) -> Iterator[tuple[str, dict | list, bool]]:
    """Each operator of a check as its case file writes it, outermost first, with its argument and whether it is wanted
    to hold: a `not` or a `never` round it turns that over."""
    if isinstance(tree, list):
        for part in tree:
            yield from nodes(part, wanted)
    elif isinstance(tree, dict):
        for op, arg in tree.items():
            yield op, arg, wanted
            if op not in LEAVES:
                yield from nodes(arg, wanted != (op in ("not", "never")))


def _leaves(tree) -> Iterator[tuple[str, dict, bool]]:
    return ((op, arg, wanted) for op, arg, wanted in nodes(tree) if op in LEAVES and isinstance(arg, dict))


def entities_in(tree, leaf: str | None = None, field: str | None = None) -> list[str]:
    """The entity names a check tree uses, or only those of one kind of `leaf`, or of its `field`."""
    return [arg[key] for op, arg, _ in _leaves(tree) if leaf in (None, op) for key in LEAVES[op].names
            if field in (None, key) and isinstance(arg.get(key), str) and arg[key] != "$"]


def leaf_args(tree, leaf: str) -> list[dict]:
    return [arg for op, arg, _ in nodes(tree) if op == leaf and isinstance(arg, dict)]


def wanted(tree) -> list[tuple[str, dict]]:
    """The leaves a goal asks for, each with its operator, but not what it forbids."""
    return [(op, arg) for op, arg, want in _leaves(tree) if want]


def named_objects(tree, objects: dict[str, set]) -> set[str]:
    """The objects (name -> tags) a check tree names or selects by a tag."""
    found = set(entities_in(tree))
    for op, arg, _ in nodes(tree):
        if op in ("each", "count") and isinstance(arg, dict):
            found |= set(arg.get("entities") or ())
            if "tag" in arg or "not_tag" in arg:
                found |= set(_tagged(arg, objects))
    return found & set(objects)


def uses_answer(tree) -> bool:
    return any(op == "answered" for op, _, _ in nodes(tree))


def regions_in(tree) -> list[str]:
    return [arg["region"] for _, arg, _ in _leaves(tree) if isinstance(arg.get("region"), str)]
