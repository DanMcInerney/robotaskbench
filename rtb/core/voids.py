"""What voids a run: a fault of the machine's or of RTB's own, never the solver's. The run is not scored, and is run
again.

`voids_of` is the one judge of it, for every reader of a result. In order, the first deciding:
1. the seal's own void, or what never let the run start;
2. the real-time host's gate;
3. `world_lag`: a wall-clock run with no gate fell further behind than its line;
4. the camera's: `camera_late`, only on the wall clock, then `camera_failed`, on any.
In fast mode the world waits for nothing, so nothing lags. A match is void when either side is.
"""

from __future__ import annotations

from .clock import LAG_FLAG_S

# The share of a second's pictures that a camera must draw, rounded down. Measured: a healthy one draws all 5 a second,
# and one with a sick renderer 2 to 4. The CPU's renderer takes 100 to 190 ms for one.
CAMERA_SHARE = 0.8


def camera_minimum(hz: float) -> int:
    """How many pictures a camera owes in a whole second."""
    return int(CAMERA_SHARE * hz)


def camera_late(camera: dict) -> dict | None:
    """The first whole second in which the camera drew fewer pictures than it owes. `camera["seconds"]` has rows of
    [second, asked, drawn, slowest ms, ...]; a second with no row had none drawn, and the last isn't whole. From the
    second a camera stopped in, it is `camera_failed`'s."""
    if not camera.get("seconds") or not camera.get("hz"):
        return None
    hz, by = camera["hz"], {row[0]: row for row in camera["seconds"]}
    need, end = camera_minimum(hz), max(by)
    if camera.get("error") and camera.get("error_t") is not None:
        end = min(end, int(camera["error_t"]))
    for k in range(end):
        _, asked, drawn, slowest, *_ = by.get(k, (k, 0, 0, 0.0))
        if drawn < need:
            return {"failure": "camera_late", "t_s": float(k), "why": (
                f"the robot's camera drew {drawn} of the {hz:g} pictures a second its case asks in the second from t {k} s "
                f"({asked} asked of it, the slowest {slowest:g} ms after it was asked; fewer than {need} voids): the "
                "machine's renderer fell behind, so run it again with fewer cameras drawing at once")}
    return None


def camera_failed(plant: dict) -> dict | None:
    """The camera's renderer stopped, or its pictures didn't reach the robot's own feed. Never the solver's doing: the
    robot's container has the camera's volume read-only."""
    camera, pictures = plant.get("camera") or {}, plant.get("pictures") or {}
    if camera.get("error"):
        at = camera.get("error_t")
        return {"failure": "camera_failed", **({} if at is None else {"t_s": at}),
                "why": f"the robot's camera stopped{'' if at is None else f' at {at:g} s'}: {camera['error']}"}
    if pictures.get("failed"):
        return {"failure": "camera_failed",
                "why": f"{pictures['failed']} of the robot's camera's pictures didn't reach its feed: {pictures['error']}"}
    return None


def camera_voids(plant: dict, *, wall: bool = True) -> list[dict]:
    """What the camera voids a run by. `wall`: the run is on the wall's clock."""
    late = camera_late(plant.get("camera") or {}) if wall else None
    return [v for v in (late, camera_failed(plant)) if v]


def voids_of(result: dict) -> list[dict]:
    if "sides" in result:
        own = result.get("void") or match_void(result["sides"]).get("void")
        return [own] if own else []
    plant, clock = result.get("plant") or {}, result.get("clock") or {}
    if isinstance(clock, str):  # a fleet worker may report only the mode
        clock = {"mode": clock}
    gate = plant.get("gate")
    found = [v for v in (result.get("void"), (gate or {}).get("void")) if v]
    wall = gate is not None or clock.get("mode") != "fast"
    stored = (result.get("void") or {}).get("failure") == "world_lag"  # classify.py's, for who reads the file
    if gate is None and wall and clock.get("lag_flagged") and not stored:
        at, line = clock.get("max_lag_t"), clock.get("lag_line_s", LAG_FLAG_S)  # a part of a result has no line
        found.append({"failure": "world_lag", **({} if at is None else {"t_s": at}),
                      "why": f"real-time lag passed {line:g} s"})
    return found + camera_voids(plant, wall=wall)


def no_verdict(why: str) -> dict:
    """The result of a trial that ended with no verdict: void, since only a verdict can be the solver's."""
    return {"void": {"failure": "no_verdict", "why": why}}


def void_of(result: dict | None) -> dict | None:
    return next(iter(voids_of(result or {})), None)


def match_void(sides: dict[str, dict]) -> dict:
    """A match's void: either side's voids it all, since neither may gain from the other's lag, and a late world is both
    sides'. It is the first side's, naming every side that is void."""
    voids = {entity: found for entity, result in sides.items() if (found := void_of(result))}
    if not voids:
        return {}
    entity, first = next(iter(voids.items()))
    return {"void": {**first, "why": f"side {entity}: {first['why']}", "sides": sorted(voids)}}
