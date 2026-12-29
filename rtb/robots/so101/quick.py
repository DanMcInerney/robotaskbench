"""The SO-101 with no computer (rtb/kits/quick.py)."""

from __future__ import annotations

from rtb.kits.so101_quick import Follower
from rtb.kits.quick import WithoutComputer

from . import kit


class Quick(WithoutComputer, kit.Kit):
    Computer = Follower
