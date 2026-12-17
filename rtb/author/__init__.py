"""Privileged authoring SDK for RoboTaskBench (`rtb.author`).

Authors and coding agents use `rtb.author` to write ~10-line task-owned references (`AuthorReference`, `skills`),
render Blender-free previews (`see`), and run automated fast-clock soundness proofs (`prove` -> `proof.json`).
Solvers never have access to `rtb.author`.
"""

from .audit_scene import audit_scene
from .prove import prove
from .see import see
from .skills import AuthorReference, AuthorScene, Skill, skills

__all__ = [
    "AuthorReference",
    "AuthorScene",
    "Skill",
    "audit_scene",
    "prove",
    "see",
    "skills",
]
