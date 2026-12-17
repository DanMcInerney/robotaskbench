"""A check tree: its compilation from the case file, the claim basis of a success check, and what a tree names."""

from __future__ import annotations

from ..world import WorldMap
from .leaves import (Check, _After, _Aligned, _All, _Any, _AtRest, _Count, _Fired, _Hit, _JointState, _Loaded,
                     _MotorsStopped, _Not, _OnPad, _Parked, _Upright)
from .reach import _Contact, _Held, _Inside, _Near, _OnTop, _Relative, _Separation
from .temporal import _Always, _Ever, _Fallback, _HeldFor, _If, _Never, _On, _Then
from .trackers import _Answered, _Covered, _Follows, _InView


def first_then(check: Check) -> _Then | None:
    """The first `then` in a compiled check, looking through its combinators (the referee counts the parts by it)."""
    if isinstance(check, _Then):
        return check
    for part in getattr(check, "parts", None) or ([check.part] if hasattr(check, "part") else []):
        found = first_then(part)
        if found is not None:
            return found
    return None


def judged_regions(check: Check, kept_out: bool = False) -> list[dict]:
    """Each region a compiled check judges an entity inside, where it judges it (an `inside` with `with_offset` moved
    by the robot's start offset): {"entity", "region": its name, "min": [x, y], "max": [x, y], "z": [lo, hi] or None,
    "kept_out": whether the check wants the entity out of it (under a `not` or a `never`, an odd number of them)},
    looking through its combinators."""
    if isinstance(check, _Inside):
        r = check.region
        return [{"entity": check.entity, "region": check.name, "min": [float(v) for v in r.min[:2]],
                 "max": [float(v) for v in r.max[:2]], "z": None if check.z is None else list(check.z),
                 "kept_out": kept_out}]
    flip = isinstance(check, (_Not, _Never))
    return [found for part in getattr(check, "parts", None) or ([check.part] if hasattr(check, "part") else [])
            for found in judged_regions(part, kept_out != flip)]


def claim_basis(tree: dict) -> dict:
    """What must hold while an agent's claim is judged: the success check with the hold of its last step taken off,
    so that hold may run on into the claim window."""
    (op, arg), = tree.items()
    if op == "held_for":
        return arg["check"]
    if op == "then":
        return {"then": [*arg[:-1], claim_basis(arg[-1])]}
    if op in ("all", "any", "fallback"):
        return {op: [claim_basis(t) for t in arg]}
    if op == "count" and isinstance(arg, dict) and "checks" in arg:
        return {"count": {**arg, "checks": [claim_basis(t) for t in arg["checks"]]}}
    if op == "if" and isinstance(arg, dict):
        upd = {**arg, "then": claim_basis(arg["then"])}
        if arg.get("else") is not None:
            upd["else"] = claim_basis(arg["else"])
        return {"if": upd}
    if op == "on" and isinstance(arg, dict):
        return {"on": {**arg, "do": claim_basis(arg["do"])}}
    if op in ("always", "ever"):
        return {op: claim_basis(arg)}
    return tree


def required_wait_s(check: Check, start_s: float) -> float:
    """Lower bound on the time required by the goal's timers, ignoring travel.

    Use the compiled checks so entity selectors and explicit lists agree. An
    optional wait on one route to a goal doesn't make the task fixed-duration.
    """
    if isinstance(check, _After):
        return max(0.0, check.seconds - start_s)
    if isinstance(check, _HeldFor):
        return required_wait_s(check.part, start_s) + check.seconds
    if isinstance(check, _Ever):
        return required_wait_s(check.part, start_s)
    if isinstance(check, _Then) or (isinstance(check, _On) and check.must_trigger):
        t = start_s
        for part in check.parts:
            t += required_wait_s(part, t)
        return t - start_s
    if isinstance(check, _All):
        return max((required_wait_s(p, start_s) for p in check.parts), default=0.0)
    if isinstance(check, (_Any, _Fallback)):
        return min((required_wait_s(p, start_s) for p in check.parts), default=0.0)
    if isinstance(check, _Count) and 0 < check.at_least <= len(check.parts):
        return sorted(required_wait_s(p, start_s) for p in check.parts)[check.at_least - 1]
    if isinstance(check, _If) and check.else_part is not None:
        return min(required_wait_s(check.then_part, start_s), required_wait_s(check.else_part, start_s))
    return 0.0


def claim_hold_s(tree: dict) -> float:
    """The longest hold `claim_basis` takes off: how long the success check may lag its basis."""
    (op, arg), = tree.items()
    if op == "held_for":
        return float(arg["seconds"])
    if op == "then":
        return claim_hold_s(arg[-1])
    if op in ("all", "any", "fallback"):
        return max((claim_hold_s(t) for t in arg), default=0.0)
    if op == "count" and isinstance(arg, dict) and "checks" in arg:
        return max((claim_hold_s(t) for t in arg["checks"]), default=0.0)
    if op == "if" and isinstance(arg, dict):
        return max(claim_hold_s(arg["then"]), claim_hold_s(arg["else"]) if arg.get("else") is not None else 0.0)
    if op == "on" and isinstance(arg, dict):
        return claim_hold_s(arg["do"])
    if op in ("always", "ever"):
        return claim_hold_s(arg)
    return 0.0


def compile_claim_basis(tree: dict, world: WorldMap, ctx: dict | None = None) -> Check:
    """`claim_basis(tree)` compiled. Its `then`s do not ask their last part to become true after the part before:
    the success check itself still keeps the order, and the verdict needs it too."""
    return _compile(claim_basis(tree), world, ctx, arm_last=False)


_LEAVES = {"after": _After, "aligned": _Aligned, "at_rest": _AtRest, "motors_stopped": _MotorsStopped,
           "parked": _Parked, "hit": _Hit, "loaded": _Loaded, "on_pad": _OnPad, "fired": _Fired,
           "upright": _Upright, "joint_state": _JointState}
# leaves that keep state in a tracker the referee updates every tick, in ctx[group][key] (the five that reach for a
# place or a thing read what the robot has touched)
_TRACKED = {"inside": _Inside, "near": _Near, "separation": _Separation, "relative": _Relative,
            "contact": _Contact, "held": _Held, "on_top": _OnTop, "covered": _Covered,
            "in_view": _InView, "follows": _Follows, "answered": _Answered}
TRACKER_GROUPS = ("coverage", "sight", "follow", "touch")  # the answer's tracker (ctx["answer"]) the referee updates itself


def compile_check(tree: dict, world: WorldMap, ctx: dict | None = None) -> Check:
    """`ctx` is shared state across one referee's checks (the trackers, by group: TRACKER_GROUPS)."""
    return _compile(tree, world, ctx, arm_last=True)


def _compile(tree: dict, world: WorldMap, ctx: dict | None, arm_last: bool) -> Check:
    """`compile_check`, each `then` in it with `arm_last` (`_Then`)."""
    if not isinstance(tree, dict) or len(tree) != 1:
        raise ValueError(f"a check is a one-key mapping, got {tree!r}")
    (op, arg), = tree.items()
    if op in _LEAVES:
        return _LEAVES[op](world, **arg)
    if op in _TRACKED:
        return _TRACKED[op](world, ctx=ctx, **arg)
    if op in ("all", "any", "then"):
        if not isinstance(arg, list):
            raise ValueError(f"{op} takes a list of checks, got {arg!r}")
        parts = [_compile(t, world, ctx, arm_last) for t in arg]
        return _Then(parts, arm_last) if op == "then" else {"all": _All, "any": _Any}[op](parts)
    if op == "not":
        return _Not(_compile(arg, world, ctx, arm_last))
    if op == "ever":
        return _Ever(_compile(arg, world, ctx, arm_last))
    if op == "never":
        return _Never(_compile(arg, world, ctx, arm_last))
    if op == "always":
        return _Always(_compile(arg, world, ctx, arm_last))
    if op == "held_for":
        return _HeldFor(_compile(arg["check"], world, ctx, arm_last), arg["seconds"])
    if op in ("every", "some", "each"):
        return _each(op, arg, world, ctx, arm_last)
    if op == "count":
        return _count(arg, world, ctx, arm_last)
    if op == "if":
        if not isinstance(arg, dict) or "cond" not in arg or "then" not in arg:
            raise ValueError(f"if requires `cond` and `then` (optional `else`, `latch`); got {arg!r}")
        extra = set(arg) - {"cond", "then", "else", "latch"}
        if extra:
            raise ValueError(f"if: unknown key(s) {sorted(extra)}")
        return _If(
            _compile(arg["cond"], world, ctx, arm_last),
            _compile(arg["then"], world, ctx, arm_last),
            _compile(arg["else"], world, ctx, arm_last) if arg.get("else") is not None else None,
            latch=bool(arg.get("latch", True)),
        )
    if op == "fallback":
        if not isinstance(arg, list):
            raise ValueError(f"fallback takes a list of checks, got {arg!r}")
        return _Fallback([_compile(t, world, ctx, arm_last) for t in arg])
    if op == "on":
        if not isinstance(arg, dict) or "event" not in arg or "do" not in arg:
            raise ValueError(f"on requires `event` and `do` (optional `must_trigger`); got {arg!r}")
        extra = set(arg) - {"event", "do", "must_trigger"}
        if extra:
            raise ValueError(f"on: unknown key(s) {sorted(extra)}")
        return _On(
            _compile(arg["event"], world, ctx, arm_last),
            _compile(arg["do"], world, ctx, arm_last),
            must_trigger=bool(arg.get("must_trigger", False)),
        )
    valid = sorted(set(_LEAVES) | set(_TRACKED) | {
        "all", "any", "not", "then", "held_for", "ever", "never", "always",
        "every", "some", "each", "count", "if", "fallback", "on",
    })
    raise ValueError(f"unknown check {op!r}; choices: {', '.join(valid)}")


def _each(op: str, arg: dict, world: WorldMap, ctx: dict | None, arm_last: bool) -> Check:
    """`every`/`some`/`each: {tag | not_tag | entities, check}`: the check once per matching entity, with "$"
    standing for its name; all of them (`every`/`each`), or any (`some`)."""
    if "entities" in arg:
        if set(arg) != {"entities", "check"} or not isinstance(arg["entities"], list):
            raise ValueError(f"{op} with entities takes entities (list) and check; got {sorted(arg)}")
        names = list(arg["entities"])
    else:
        if set(arg) not in ({"tag", "check"}, {"not_tag", "check"}):
            raise ValueError(f"{op} takes tag, not_tag, or entities, and check; got {sorted(arg)}")
        objects = None if ctx is None else ctx.get("objects")
        names = ["$"] if objects is None else _tagged(arg, objects)
    parts = [_compile(_substitute(arg["check"], n), world, ctx, arm_last) for n in names]
    if not parts:
        return _Any([])  # empty tag/entity match must never evaluate vacuously True
    return _Any(parts) if op == "some" else _All(parts)


def _count(arg: dict, world: WorldMap, ctx: dict | None, arm_last: bool) -> Check:
    """`count: {at_least: k, checks: [...]}` or `{at_least: k, tag|not_tag|entities: ..., check: {...}}`."""
    if not isinstance(arg, dict) or "at_least" not in arg:
        raise ValueError(f"count requires `at_least` and either `checks` or (`tag`/`not_tag`/`entities` + `check`); got {arg!r}")
    at_least = int(arg["at_least"])
    if "checks" in arg:
        parts = [_compile(t, world, ctx, arm_last) for t in arg["checks"]]
    elif "entities" in arg:
        parts = [_compile(_substitute(arg["check"], n), world, ctx, arm_last) for n in arg["entities"]]
    else:
        objects = None if ctx is None else ctx.get("objects")
        names = ["$"] if objects is None else _tagged(arg, objects)
        parts = [_compile(_substitute(arg["check"], n), world, ctx, arm_last) for n in names]
    return _Count(parts, at_least)


def _tagged(arg: dict, objects: dict[str, set]) -> list[str]:
    """The objects (name -> tags) an `every` / `some` selects: those with its `tag`, or without its `not_tag`."""
    if "tag" in arg:
        return [n for n, tags in objects.items() if arg["tag"] in tags]
    return [n for n, tags in objects.items() if arg["not_tag"] not in tags]


def _substitute(tree, name: str):
    if isinstance(tree, dict):
        return {k: _substitute(v, name) for k, v in tree.items()}
    if isinstance(tree, list):
        return [_substitute(v, name) for v in tree]
    return name if tree == "$" else tree


_ENTITY_KEYS = {"inside": ("entity",), "near": ("a", "b"), "separation": ("a", "b"), "relative": ("a", "b"),
                "contact": ("a", "b"), "held": ("by", "entity"), "at_rest": ("entity",), "motors_stopped": ("entity",),
                "parked": ("entity",), "upright": ("entity",), "aligned": ("entity", "with_entity"),
                "joint_state": ("entity",), "on_top": ("entity", "base"), "covered": ("entity",),
                "in_view": ("entity", "by", "observer"), "follows": ("a", "b"), "hit": ("shooter", "target"), "loaded": ("entity",),
                "on_pad": ("entity",), "fired": ("entity",)}


def entities_in(tree, leaf: str | None = None, field: str | None = None) -> list[str]:
    """The entity names a check tree uses, or only those of one kind of `leaf`, and of it only its `field` (a "$"
    standing for an object's name is not one)."""
    found = []
    if isinstance(tree, dict):
        for k, v in tree.items():
            if k in _ENTITY_KEYS and isinstance(v, dict):
                if leaf in (None, k):
                    found += [v[key] for key in _ENTITY_KEYS[k] if field in (None, key)
                              and isinstance(v.get(key), str) and v[key] != "$"]
            else:
                found += entities_in(v, leaf, field)
    elif isinstance(tree, list):
        for v in tree:
            found += entities_in(v, leaf, field)
    return found


def leaf_args(tree, leaf: str) -> list[dict]:
    """The arguments of every `leaf` in a check tree, in order."""
    found = []
    if isinstance(tree, dict):
        for k, v in tree.items():
            if k == leaf and isinstance(v, dict):
                found.append(v)
            else:
                found += leaf_args(v, leaf)
    elif isinstance(tree, list):
        for v in tree:
            found += leaf_args(v, leaf)
    return found


def named_objects(tree, objects: dict[str, set]) -> set[str]:
    """The objects (name -> tags) a check tree names: in an entity field, or selected by an `every` or `some` through
    its tag or not_tag. What the goal does not name, the robot has no business moving (the result's collateral)."""
    return (set(entities_in(tree)) & set(objects)) | _selected(tree, objects)


def _selected(tree, objects: dict[str, set]) -> set[str]:
    found: set[str] = set()
    if isinstance(tree, dict):
        for k, v in tree.items():
            if k in ("every", "some", "each", "count") and isinstance(v, dict):
                if "tag" in v or "not_tag" in v:
                    found |= set(_tagged(v, objects))
                if "entities" in v and isinstance(v["entities"], list):
                    found |= set(v["entities"]) & set(objects)
            found |= _selected(v, objects)
    elif isinstance(tree, list):
        for v in tree:
            found |= _selected(v, objects)
    return found


def uses_answer(tree) -> bool:
    """Whether a check tree has `answered` in it."""
    if isinstance(tree, dict):
        return "answered" in tree or any(uses_answer(v) for v in tree.values())
    return isinstance(tree, list) and any(uses_answer(v) for v in tree)


def regions_in(tree) -> list[str]:
    """The region names a check tree uses."""
    found = []
    if isinstance(tree, dict):
        for k, v in tree.items():
            if k == "region" and isinstance(v, str):
                found.append(v)
            else:
                found += regions_in(v)
    elif isinstance(tree, list):
        for v in tree:
            found += regions_in(v)
    return found
