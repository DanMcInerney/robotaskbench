"""The people and animals of a trial as its cameras see them: characters of the library (rtb/places/people.py) in the
capsules' place, each in one still pose at a time, chosen by how far it has walked, so no mesh deforms."""

from __future__ import annotations

import functools
import hashlib
import json
import math

import mujoco
import numpy as np

from ..places.people import library_info, people_visual


def choose(movers: list[dict], characters: dict) -> dict[str, str]:
    """mover name -> character: a mover's own choice first, then by a hash of the name, or the next that is free."""
    pools: dict[str, list[str]] = {}
    for c, i in sorted(characters.items()):
        pools.setdefault(i["kind"], []).append(c)
    out, used = {}, {}
    for m in movers:
        if m.get("character") in characters:
            out[m["name"]] = m["character"]
            used.setdefault(characters[m["character"]]["kind"], set()).add(m["character"])
    for m in sorted(movers, key=lambda m: m["name"]):
        pool = pools.get(m["kind"])
        if m["name"] in out or not pool:
            continue
        start = int(hashlib.md5(m["name"].encode()).hexdigest()[:8], 16) % len(pool)
        order = pool[start:] + pool[:start]
        taken = used.setdefault(m["kind"], set())
        pick = next((c for c in order if c not in taken), order[0])
        taken.add(pick)
        if len(taken) == len(pool):  # all in use: start another round
            taken.clear()
        out[m["name"]] = pick
    return out


class Walker:
    """Which pose a mover's character shows: the walk's for the distance it has walked, or the idle one, the last, once
    it has stood still IDLE_AFTER_S."""

    IDLE_AFTER_S = 0.3
    MOVING_MPS = 0.05  # slower than this is standing still
    JUMP_M = 1.5  # a step longer than this is a teleport, not walking

    def __init__(self, character: dict):
        self.n, self.stride = len(character["poses"]), float(character["stride_m"])
        self.distance, self.last_xy, self.last_t, self.moved_t = 0.0, None, None, -math.inf

    def update(self, x: float, y: float, t: float) -> int:
        if self.last_t is not None and t < self.last_t:  # time went back: a new episode
            self.last_xy, self.moved_t = None, -math.inf
        if self.last_xy is not None:
            step = math.hypot(x - self.last_xy[0], y - self.last_xy[1])
            if step < self.JUMP_M:
                self.distance += step
                if step > max(self.MOVING_MPS * (t - self.last_t), 1e-4):
                    self.moved_t = t
        self.last_xy, self.last_t = (x, y), t
        if t - self.moved_t > self.IDLE_AFTER_S:
            return self.n
        return int(self.distance / self.stride * self.n) % self.n


@functools.lru_cache(maxsize=8)
def meshes(character: str) -> list[list[tuple[dict, dict]]]:
    """A character's poses, the walk's then the idle: for each its (material, mesh) pairs, a mesh's vertices `V`,
    normals `N` and texture coordinates `UV` at one index, and its faces `F`."""
    who, folder = library_info()["characters"][character], people_visual()
    info = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    poses = {name: [] for name in [*who["poses"], who["idle"]]}
    with np.load(folder / "model.npz") as z:
        V, N, UV, F, FC = (z[k] for k in ("V", "N", "UV", "F", "FC"))
        for group, material, v0, nv, c0, nc, f0, nf in z["M"]:
            if (pose := info["groups"][group]) not in poses:
                continue
            # each corner has its own normal and coordinates, and MuJoCo keeps them by vertex, so a pair of them is a
            # vertex
            pairs, faces = np.unique(F[f0:f0 + nf].astype(np.int64).ravel() * nc + FC[f0:f0 + nf].ravel(), return_inverse=True)
            v, c = np.divmod(pairs, nc)
            look = dict(info["materials"][material])
            if look.get("image"):
                look["image"] = folder / "tex" / look["image"]
            poses[pose].append((look, {"V": V[v0:v0 + nv][v], "N": N[c0:c0 + nc][c], "UV": UV[c0:c0 + nc][c],
                                       "F": faces.reshape(-1, 3)}))
    return list(poses.values())


def cast(model: mujoco.MjModel) -> dict[int, str]:
    from .movers import body_name, looks

    if not (folk := looks(model)):
        return {}
    picks = choose(folk, library_info()["characters"])
    return {int(model.body(body_name(name)).id): character for name, character in picks.items()}
