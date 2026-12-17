"""Checks over privileged simulator state: the check language, and the names a check tree uses.

A check is a small tree in the case file, for example:

    success:
      all:
        - inside: {entity: robot, region: kitchen}
        - held_for: {seconds: 2, check: {inside: {entity: robot, region: kitchen}}}

Leaves: inside, near, contact, held, after, at_rest, motors_stopped, parked, hit, loaded, fired, on_top, covered,
in_view, follows, answered.
Combinators: all, any, not, held_for, then, ever, never, every, some. Engines supply a `State` each tick; nothing here
knows which engine produced it.

`ever: <check>` latches: true from the first tick its check holds. `not: {ever: ...}` is a rule kept all episode
("never on the road outside the crosswalk").

`never: <check>` holds until the check first holds, and never again: a rule the whole episode must keep ("keep the arm
still while someone is at the counter"). Put it in the success check, which is evaluated every tick until it holds.
(It is `not: {ever: <check>}`.)

`inside: {entity, region, z: [lo, hi]}`: `z` (optional) also bounds the height of the entity's position, so a drone
that has landed (low) can be told from one hovering over the same floor (with `at_rest`: down on it and still).

`motors_stopped: {entity: robot}` is true while that robot's motors are off (any robot's entity: `robot` is the
solver's), by its own state (a kit's state machine): a drone hovering a hand's breadth above the
floor, still, is not landed. Only a flying robot reports it; for any other body it is false.

`parked: {entity: robot, speed: 0.1}` is `at_rest` for a robot that has stopped for good: it moves slower than `speed`,
has not fallen, and, if it flies, has landed with its motors off. A ground robot is parked when it is still and upright.
A case ends a Dock by it: `held_for 2 all[inside mat, parked]`.

`hit: {shooter: a, target: b}` is true in a tick in which a pellet the robot `shooter` fired stopped on `target` (any
entity: the other drone of a match, a person), by the shooter's truth fact `struck` (rtb/mujoco/pellets.py): a pellet
reaching the target's hit sphere, its footprint radius about its body's origin, is a hit. It holds for that tick
alone, so a goal takes it in an `ever` ("hit the other drone": `ever: {hit: {shooter: a, target: b}}`).

`loaded: {entity: a}` is true while the robot's launcher holds a BB (its fact `rounds`), and `fired: {entity: a}` once a
BB has left its barrel this episode (its fact `shots`; a dry trip is none): the hunt's stages (a match side's `stages`,
rtb/core/case.py), with a supply pad's service between them (rtb/mujoco/supply.py).

`then: [check, ...]` is true once its checks have become true one after another, in order, and from then on while
the last one holds. Until then only the current check is evaluated. Each later check counts only once it has been
false at some tick after the one before it held, so a task finished before the one meant to come first does not count
(a coverage check stays true once met, so cleaning the second rug first fails for good; cleaning part of it first does
not). So `then: [a, b, c]` is a task in ordered parts ("go to the kitchen, then the study").

`covered: {entity, region, fraction, width_m: 0.3, cell_m: 0.05, max_z: 0.3, min_z: -inf}` is true once the entity,
at a height within min_z and max_z (the default is low enough to clean: centre under 0.3 m), has passed over `fraction`
of the region's cells, counting every cell whose centre lies within width_m / 2 of its centre. Coverage builds up
every tick in the referee, whichever checks are being evaluated, and every check naming the same entity, region, width
and heights shares one tracker. A case for bodies of two kinds takes an `any` of a floor pass and an aerial one
(`width_m: 0.6, min_z: 0.5, max_z: 2.0`): a robot counts only on the pass its own height fits.

`in_view: {entity, max_m: 3, grace_s: 0, camera}` is true while any of the robot's cameras sees a mover or an object:
any of its three points (`sight_points`: the bottom, middle and top of its vertical extent) inside that camera's field
of view, within max_m of its lens, with a clear line from the lens to it. A product's cameras are all the agent's
eyes, so LeKiwi's wrist camera counts as its front one does; `camera` (optional) names the one that must see it
(`front`, `wrist`, the K1's `head`), and a name the robot has no camera for is an error. `grace_s` keeps it true that
long after the entity was last seen. The engine supplies the cameras and the lines (the truth's `cameras` and `sight`
extras, for the entities the referee asks it to look for: rtb/mujoco/sight.py); without them it is false. When the
entity was last seen is kept every tick in the referee, as coverage is.

`follows: {a, b, band: [lo, hi], share, min_s, lost_s}` is true once `b` has moved (faster than 0.15 m/s) for min_s
seconds, `a` was within the band of it (the surface gap, as `near` measures it) and not ahead of it (at most 0.3 m
along b's way: behind or beside, as a follower is, not leading it) for at least `share` of those seconds, and was never
out of the band for more than lost_s of them in a row (a run ends when the gap is back in the band). The seconds are counted every tick in the referee, and the result reports them.

`answered: {}` is true once the agent has answered the case's question (`report`, an Inspect case: "Which room is
the dog in?") and its answer was right at the moment it gave it: the case's `answer` lists each answer the agent may
give with the check over the truth that makes it right ("kitchen": `inside: {entity: pup, region: kitchen}`), and the
referee evaluates every one of those checks every tick, so the answer is judged by the world as it was at the last tick
before the report. Only the first answer counts; a wrong one leaves `answered` false for good. It stays true once
true, so an answer can be the first part of a `then`.

`held: {by, entity}` is true while the robot `by` touches the object `entity` and nothing static bears it (the
engine's fact, the floor included): the robot alone holds it. A thing in its stand, on the floor, flying after it was
let go, or fallen onto something is not held. A knife's stab counts only from a held knife: `all: [held: {by: a,
entity: knife}, contact: {a: knife, b: b/balloon}]`.

A delivery ("put the cube in the tray") is `held_for: {seconds: 2, check: {all: [inside, at_rest, not contact with
the robot]}}`: in place, still, let go. A stack is the same with `on_top: {entity, base, height}` in place of inside.

Every check also has a degree, `progress(s)` in [0, 1] or None (left out), which the referee reads for the graded score: the distance and object patterns of the leaves that reach for a place or a thing, the
fraction of coverage and following, the parts done of a `then`, the mean of an `all` and the best of an `any`. A leaf
that does not hold shows `SHORT_OF_DONE` at most: its degree is full only where its verdict is true. `held`'s degree
has two steps, coming up to the object and then taking its weight, so touching one that rests on its support is half.

The package: `state.py` (`State`), `leaves.py` (`Check`, the leaves a tick alone decides, and all, any, not), `reach.py`
(inside, near, contact and on_top, with the patterns of their progress), `trackers.py` (the checks that count over the
episode, with their trackers), `temporal.py` (then, held_for, ever, never) and `tree.py` (compiling a tree, the claim
basis, and what a tree names). This file re-exports every name.
"""

from __future__ import annotations

from .leaves import (SHORT_OF_DONE, Check, _After, _Aligned, _All, _Any, _AtRest, _Count, _Fired, _Hit,  # noqa: F401
                     _JointState, _Loaded, _MotorsStopped, _Not, _OnPad, _Parked, _Upright)
from .reach import EPS_M, _Contact, _Held, _Inside, _Near, _OnTop, _Relative, _Separation, holds  # noqa: F401
from .state import State  # noqa: F401
from .stl import STLTracker, describe_leaf, leaf_margins  # noqa: F401
from .temporal import _Always, _Ever, _Fallback, _HeldFor, _If, _Never, _On, _Then  # noqa: F401
from .trackers import (CLEAN_MAX_Z, AnswerTracker, CoverageTracker, FollowTracker,  # noqa: F401
                       SightTracker, TouchTracker, _Answered, _Covered, _Follows, _InView, carriers, in_field, normal_answer,
                       seen, sight_points, touch_for)
from .tree import (_ENTITY_KEYS, _LEAVES, _TRACKED, TRACKER_GROUPS, _each, _substitute, claim_basis,  # noqa: F401
                   claim_hold_s, compile_check, compile_claim_basis, entities_in, first_then, leaf_args, named_objects,
                   regions_in, uses_answer)
