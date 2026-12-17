"""Composable Mission Graph for RoboTaskBench.

A Mission Graph expresses arbitrary robot missions over RTB's check language (rtb/core/checks/):
- ``then``: sequential stages (ordered, optionally revealed step by step)
- ``all`` / ``any``: parallel conjunctive / disjunctive goals
- ``if``: conditional branching (``{cond, then, else?, latch?}``)
- ``fallback``: ordered fallback list (``[primary, secondary, ...]``)
- ``on``: reactive event trigger (``{event, do, must_trigger?}``)
- ``stage``: named stage with optional ``assigned_to`` entity (multi-robot handoffs), ``say``, ``hold_s``, and ``check``
- ``always`` / ``never``: global invariants conjoined across the entire mission

Classic 1-line chain syntax (``world@spot: go:study, pickup:red_cup, place:red_cup>kitchen``) parses directly into a
``MissionGraph`` via ``MissionGraph.from_chain(...)``. Every ``MissionGraph`` compiles to a standard RTB check tree
(``compile_check_tree()``) that executes with full continuous STL margins (rtb/core/checks/stl.py) in ``Referee``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from .world import WorldMap

_WRAPPER_KEYS = frozenset({"goal", "root", "always", "never", "invariants", "stages"})


@dataclass(frozen=True)
class StageSpec:
    """One named stage extracted from a Mission Graph."""

    name: str
    check: dict[str, Any]
    assigned_to: str = "robot"
    say: str = ""
    hold_s: float | None = None
    category: str | None = None


def _as_list(val: Any) -> list[dict[str, Any]]:
    if val is None:
        return []
    if isinstance(val, list):
        return [copy.deepcopy(v) for v in val]
    if isinstance(val, dict):
        return [copy.deepcopy(val)]
    raise ValueError(f"mission invariant must be a check mapping or list of checks; got {val!r}")


def _is_stage_node(node: Any) -> bool:
    return isinstance(node, dict) and "stage" in node and ("check" in node or "goal" in node)


def _compile_node(node: Any) -> dict[str, Any]:
    """Compile a Mission Graph node into an RTB check-tree mapping."""
    if not isinstance(node, dict):
        raise ValueError(f"mission node must be a mapping; got {node!r}")
    if _is_stage_node(node):
        inner = _compile_node(node["check"] if "check" in node else node["goal"])
        hold_s = node.get("hold_s")
        if hold_s is not None and float(hold_s) > 0:
            return {"held_for": {"seconds": float(hold_s), "check": inner}}
        return inner
    if len(node) != 1:
        raise ValueError(f"mission node must be a one-key operator/leaf mapping or a stage node; got {sorted(node)}")
    (op, arg), = node.items()
    if op in ("then", "all", "any", "fallback"):
        if not isinstance(arg, list) or not arg:
            raise ValueError(f"mission `{op}` requires a non-empty list of nodes; got {arg!r}")
        return {op: [_compile_node(child) for child in arg]}
    if op == "if":
        if not isinstance(arg, dict) or "cond" not in arg or "then" not in arg:
            raise ValueError(f"mission `if` requires `cond` and `then`; got {arg!r}")
        out: dict[str, Any] = {
            "cond": _compile_node(arg["cond"]),
            "then": _compile_node(arg["then"]),
        }
        if arg.get("else") is not None:
            out["else"] = _compile_node(arg["else"])
        if "latch" in arg:
            out["latch"] = bool(arg["latch"])
        return {"if": out}
    if op == "on":
        if not isinstance(arg, dict) or "event" not in arg or "do" not in arg:
            raise ValueError(f"mission `on` requires `event` and `do`; got {arg!r}")
        out = {
            "event": _compile_node(arg["event"]),
            "do": _compile_node(arg["do"]),
        }
        if "must_trigger" in arg:
            out["must_trigger"] = bool(arg["must_trigger"])
        return {"on": out}
    if op in ("not", "ever", "never", "always"):
        return {op: _compile_node(arg)}
    if op == "held_for":
        if not isinstance(arg, dict) or "check" not in arg or "seconds" not in arg:
            raise ValueError(f"mission `held_for` requires `seconds` and `check`; got {arg!r}")
        return {"held_for": {"seconds": float(arg["seconds"]), "check": _compile_node(arg["check"])}}
    if op in ("every", "some", "each"):
        if not isinstance(arg, dict) or "check" not in arg:
            raise ValueError(f"mission `{op}` requires `check`; got {arg!r}")
        return {op: {**arg, "check": _compile_node(arg["check"])}}
    if op == "count":
        if not isinstance(arg, dict) or "at_least" not in arg:
            raise ValueError(f"mission `count` requires `at_least`; got {arg!r}")
        copied = dict(arg)
        if "checks" in copied:
            copied["checks"] = [_compile_node(c) for c in copied["checks"]]
        elif "check" in copied:
            copied["check"] = _compile_node(copied["check"])
        return {"count": copied}
    # Standard check leaf (inside, near, held, upright, separation, joint_state, ...)
    return copy.deepcopy(node)


def _collect_stages(node: Any, out: list[StageSpec]) -> None:
    if not isinstance(node, dict):
        return
    if _is_stage_node(node):
        inner = node["check"] if "check" in node else node["goal"]
        out.append(StageSpec(
            name=str(node["stage"]),
            check=_compile_node(inner),
            assigned_to=str(node.get("assigned_to", "robot")),
            say=str(node.get("say", "")),
            hold_s=None if node.get("hold_s") is None else float(node["hold_s"]),
            category=None if node.get("category") is None else str(node["category"]),
        ))
        _collect_stages(inner, out)
        return
    if len(node) != 1:
        return
    (op, arg), = node.items()
    if op in ("then", "all", "any", "fallback") and isinstance(arg, list):
        for child in arg:
            _collect_stages(child, out)
    elif op == "if" and isinstance(arg, dict):
        for k in ("cond", "then", "else"):
            if arg.get(k) is not None:
                _collect_stages(arg[k], out)
    elif op == "on" and isinstance(arg, dict):
        for k in ("event", "do"):
            if arg.get(k) is not None:
                _collect_stages(arg[k], out)
    elif op in ("not", "ever", "never", "always"):
        _collect_stages(arg, out)
    elif op == "held_for" and isinstance(arg, dict):
        _collect_stages(arg.get("check"), out)


@dataclass(frozen=True)
class MissionGraph:
    """Structured composable mission specification with optional global invariants."""

    root: dict[str, Any]
    always: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    never: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    @classmethod
    def from_dict(cls, spec: dict[str, Any]) -> "MissionGraph":
        """Parse a mission mapping (either a bare operator/stage/leaf node or a wrapper with `goal`, `always`,
        `never`, `invariants`, or `stages`)."""
        if not isinstance(spec, dict) or not spec:
            raise ValueError(f"mission must be a non-empty mapping; got {spec!r}")
        keys = set(spec)
        if _is_stage_node(spec) or (len(spec) == 1 and not (keys & {"goal", "root", "invariants", "stages"})):
            return cls(root=copy.deepcopy(spec))
        unknown = keys - _WRAPPER_KEYS
        if unknown:
            raise ValueError(f"mission wrapper has unknown key(s) {sorted(unknown)}; valid keys: "
                             f"{sorted(_WRAPPER_KEYS)}")
        if "goal" in spec:
            root = copy.deepcopy(spec["goal"])
        elif "root" in spec:
            root = copy.deepcopy(spec["root"])
        elif "stages" in spec:
            stages = spec["stages"]
            if not isinstance(stages, list) or not stages:
                raise ValueError("mission `stages` must be a non-empty list")
            root = stages[0] if len(stages) == 1 else {"then": copy.deepcopy(stages)}
        else:
            raise ValueError("mission wrapper must specify `goal`, `root`, or `stages`")
        inv = spec.get("invariants") or {}
        if not isinstance(inv, dict):
            raise ValueError(f"mission `invariants` must be a mapping with `always`/`never`; got {inv!r}")
        always = _as_list(spec.get("always")) + _as_list(inv.get("always"))
        never = _as_list(spec.get("never")) + _as_list(inv.get("never"))
        return cls(root=root, always=tuple(always), never=tuple(never))

    @classmethod
    def from_chain(cls, chain_text: str, world: WorldMap | None = None) -> "MissionGraph":
        """Parse a 1-line RTB chain string (floor or station) into a `MissionGraph` with named stages."""
        from .case import load_case

        case = load_case(chain_text, world=world)
        legs = case.legs()
        stage_nodes = [
            {
                "stage": f"task_{i + 1}_{leg.category[0]}",
                "assigned_to": leg.robot.entity,
                "category": leg.category[0],
                "say": leg.say,
                "check": copy.deepcopy(leg.success),
            }
            for i, leg in enumerate(legs)
        ]
        root = stage_nodes[0] if len(stage_nodes) == 1 else {"then": stage_nodes}
        return cls(root=root)

    def compile_check_tree(self) -> dict[str, Any]:
        """Compile this MissionGraph into an RTB check-tree dict accepted by `compile_check`."""
        core = _compile_node(self.root)
        if not self.always and not self.never:
            return core
        parts = [core]
        for inv in self.always:
            parts.append({"always": _compile_node(inv)})
        for bad in self.never:
            parts.append({"never": _compile_node(bad)})
        return {"all": parts}

    def stages(self) -> list[StageSpec]:
        """Return every declared `stage` node in depth-first order."""
        out: list[StageSpec] = []
        _collect_stages(self.root, out)
        return out

    def assignees(self) -> set[str]:
        """Entity IDs assigned across stages (defaults to `{'robot'}` if no stage specifies one)."""
        found = {st.assigned_to for st in self.stages()}
        return found or {"robot"}

    def with_always(self, *checks: dict[str, Any]) -> "MissionGraph":
        return MissionGraph(self.root, always=(*self.always, *(copy.deepcopy(c) for c in checks)), never=self.never)

    def with_never(self, *checks: dict[str, Any]) -> "MissionGraph":
        return MissionGraph(self.root, always=self.always, never=(*self.never, *(copy.deepcopy(c) for c in checks)))

    def to_dict(self) -> dict[str, Any]:
        if not self.always and not self.never:
            return copy.deepcopy(self.root)
        out: dict[str, Any] = {"goal": copy.deepcopy(self.root)}
        if self.always:
            out["always"] = [copy.deepcopy(c) for c in self.always]
        if self.never:
            out["never"] = [copy.deepcopy(c) for c in self.never]
        return out

    # ---- Fluent constructors for 1:1 Python authoring ----

    @staticmethod
    def stage(name: str, check: dict[str, Any], *, assigned_to: str = "robot", say: str = "",
              hold_s: float | None = None, category: str | None = None) -> dict[str, Any]:
        node: dict[str, Any] = {"stage": name, "assigned_to": assigned_to, "check": copy.deepcopy(check)}
        if say:
            node["say"] = say
        if hold_s is not None:
            node["hold_s"] = float(hold_s)
        if category is not None:
            node["category"] = category
        return node

    @classmethod
    def then(cls, *nodes: dict[str, Any] | "MissionGraph") -> "MissionGraph":
        return cls(root={"then": [_unwrap(n) for n in nodes]})

    @classmethod
    def all(cls, *nodes: dict[str, Any] | "MissionGraph") -> "MissionGraph":
        return cls(root={"all": [_unwrap(n) for n in nodes]})

    @classmethod
    def any(cls, *nodes: dict[str, Any] | "MissionGraph") -> "MissionGraph":
        return cls(root={"any": [_unwrap(n) for n in nodes]})

    @classmethod
    def when(cls, cond: dict[str, Any] | "MissionGraph", then_node: dict[str, Any] | "MissionGraph",
             else_node: dict[str, Any] | "MissionGraph" | None = None, *, latch: bool = True) -> "MissionGraph":
        body: dict[str, Any] = {"cond": _unwrap(cond), "then": _unwrap(then_node), "latch": latch}
        if else_node is not None:
            body["else"] = _unwrap(else_node)
        return cls(root={"if": body})

    @classmethod
    def fallback(cls, *nodes: dict[str, Any] | "MissionGraph") -> "MissionGraph":
        return cls(root={"fallback": [_unwrap(n) for n in nodes]})

    @classmethod
    def on(cls, event: dict[str, Any] | "MissionGraph", do: dict[str, Any] | "MissionGraph",
           *, must_trigger: bool = False) -> "MissionGraph":
        return cls(root={"on": {"event": _unwrap(event), "do": _unwrap(do), "must_trigger": must_trigger}})


def _unwrap(node: dict[str, Any] | MissionGraph) -> dict[str, Any]:
    if isinstance(node, MissionGraph):
        return node.compile_check_tree()
    return copy.deepcopy(node)
