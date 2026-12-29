"""Checks: small trees in a case file, evaluated each tick against the referee's view of the world (`State`).
docs/authoring.md lists the operators.

A rule for the whole episode is a `never` in the success check. A delivery is `held_for: {seconds: 2, check: {all:
[inside, at_rest, not contact with the robot]}}`: in place, still and let go. A stab counts only from a held knife:
`all: [held: {by: a, entity: knife}, contact: {a: knife, b: b/balloon}]`. Each check also has a degree, `progress(s)`,
from which the graded score is made."""

from __future__ import annotations

from .leaves import (SHORT_OF_DONE, Check, _After, _Aligned, _All, _Any, _AtRest, _Count, _JointState,  # noqa: F401
                     _MotorsStopped, _Not, _Parked, _Upright)
from .reach import EPS_M, _Contact, _Held, _Inside, _Near, _OnTop, _Relative, holds  # noqa: F401
from .state import State  # noqa: F401
from .stl import STLTracker, leaf_margins  # noqa: F401
from .temporal import _Always, _Ever, _HeldFor, _Then  # noqa: F401
from .trackers import (CLEAN_MAX_Z, AnswerTracker, CoverageTracker, FollowTracker,  # noqa: F401
                       SightTracker, TouchTracker, _Answered, _Covered, _Follows, _InView, carriers, in_field, normal_answer,
                       seen, sight_points, touch_for)
from .tree import (LEAVES, TRACKER_GROUPS, _substitute, claim_basis, claim_hold_s, compile_check,  # noqa: F401
                   compile_claim_basis, entities_in, first_then, leaf_args, named_objects, nodes, regions_in,
                   uses_answer, wanted)
