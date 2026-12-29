"""The authoring SDK: a task's own reference, picture, audit and proof. It is privileged: solvers never have it."""

from .audit import audit_scene
from .prove import prove
from .see import see
from .skills import AuthorReference, skills

__all__ = [
    "AuthorReference",
    "audit_scene",
    "prove",
    "see",
    "skills",
]
