"""What voids a run: the one place that says it. A void is the machine's doing, or RTB's own, never the solver's: the
run is not scored and is run again (`RunVoid` and `until_counted` in rtb/core/runner.py, a run of a bench file, the
world lane).

`voids_of(result)` is every void of a result, `{"failure", "t_s"?, "why"}` each, the first deciding. Whoever asks
whether a run counts asks it here, of the result itself, so no reader has a rule of its own: the runner's `refuse_void`;
a trial's record, a lone trial's, a match's or a test bed's (rtb/trial/classify.py), which a run's report reads; the run's page (rtb/record/watch.py); and the
real-time kit, for what its run tells the machine's keeper. In order:

1. **The seal's** (`void`, rtb/trial/trial.py), or what never let the run start (`boot_failed`, `no_room`, `host_lost`).
2. **The real-time host's gate's** (`plant.gate.void`, rtb/hosts/realtime/gate.py): its world, its robot, its machine.
3. **`world_lag`**, on a wall-clock run with no gate: the world's real-time lag passed its line, its robot's own (a
   lone Crazyflie's 0.15 s) or 1 s (rtb/core/clock.py's `lag_flagged`, the line in `lag_line_s`). Where there is a gate
   its own limits judge the world's lag, and this does not.
4. **The camera's** (`camera_voids`), on every host: `camera_late`, then `camera_failed`.

**The clock.** 3 and `camera_late` hold on the wall's clock alone: an agent's episode (over the bridge it is always in
real time), and any run on the real-time host, which keeps the wall's time whatever the episode's clock says, as its
gate in the result shows. On `clock: fast` the world runs as fast as it can and waits for no picture, so nothing lags
there and a camera is owed no rate. `camera_failed` holds on every clock: a renderer that stopped is RTB's failure
however fast the world runs. A result that says no clock (a part of one) is judged as a wall-clock run's.

**A match's record** (its `sides`) is void by its own `void`: the seal's, or `match_void`'s of its two sides, which the
world writes into it. One without is judged by its sides here, the same way. Its own clock is never judged beside
theirs: each side's result carries that clock, with its gate where its host has one.
"""

from __future__ import annotations

from .clock import LAG_FLAG_S

# Of the pictures a second its run asks of a camera, the share it must draw in every whole second, rounded down: 4 of
# 5, 24 of the Microduck's 30. A healthy camera draws them all: in every record with its pictures kept on a DGX Spark, 903 whole seconds of 8 real-time LeKiwi runs at 5 a
# second had 5 each, the slowest picture drawn in 91 ms, as had 398 seconds of 14 Crazyflie runs (4 more at 2 a second
# had 2 in each of 1,320); the one run whose camera was sick (3 fresh OpenGL contexts, 8.5 s lost) drew 2 to 4 a second
# from its first second on. The requests keep the rate whatever the physics step (rtb/core/schedule.py's `Slots`), so
# the share is the drawing's alone: a picture may take up to a period and a quarter. The CPU's renderer draws a house
# picture in 100 to 190 ms, inside 5 a second's 200.
CAMERA_SHARE = 0.8


def camera_minimum(hz: float) -> int:
    """Frames owed in a whole second, both during play and when reading a saved result."""
    return int(CAMERA_SHARE * hz)


def camera_late(camera: dict) -> dict | None:
    """`camera_late`: at the first whole second of the episode in which the camera drew fewer pictures than
    CAMERA_SHARE of the rate asked of it, rounded down; or None. The case (under look calibrated, the product) promises the
    solver that rate and the machine's renderer fell behind it, whether it is slow or busy with other trials' pictures.
    `camera` is the camera's report: rtb/render/camera.py's, with `hz`, the rate asked (rtb/mujoco/eye.py). Its
    `seconds` are the episode's, by each picture's own time: `[second, asked for and taken, drawn, the slowest ms,
    requests refused while it drew]`. Every second before the last that had a request is whole, one with no line among
    them (nothing drawn). A camera that stopped is judged up to the second of the picture it stopped on (`error_t`):
    from there the run is void by its stop, `camera_failed`, and the two never name one second twice."""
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
    """`camera_failed`: RTB's failure at the robot's camera, from the plant's report, naming the camera: its renderer
    stopped by an error (rtb/render/camera.py's `error`, at the time of the picture it was drawing: its renderer's
    scene stalled or dropped among them, a shared fate, rtb/render/renderer.py), or pictures
    that didn't reach the robot's own camera feed (a kit's `pictures`: the kits' ring, rtb/kits/picture_ring.py). The
    solver saw only a picture that froze or never came, the machine's doing, and never the solver's own: the ring is in the camera's volume, which the robot's container has
    read-only (rtb/hosts/realtime's `CAMERA`), so no program or login there can make a write of it fail. None for a
    camera that never failed, or no camera."""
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
    """What the robot's camera voids a run by, from the plant's report: its rate (`camera_late`, only on the `wall`'s
    clock), then its failure (`camera_failed`, on any), each from its own second."""
    late = camera_late(plant.get("camera") or {}) if wall else None
    return [v for v in (late, camera_failed(plant)) if v]


def voids_of(result: dict) -> list[dict]:
    """Every void a run's result carries, the first deciding (the module's text)."""
    if "sides" in result:
        own = result.get("void") or match_void(result["sides"]).get("void")
        return [own] if own else []
    plant, clock = result.get("plant") or {}, result.get("clock") or {}
    if isinstance(clock, str):  # A fleet worker may report only the mode.
        clock = {"mode": clock}
    gate = plant.get("gate")
    found = [v for v in (result.get("void"), (gate or {}).get("void")) if v]
    wall = gate is not None or clock.get("mode") != "fast"
    stored = (result.get("void") or {}).get("failure") == "world_lag"  # classify.py's, for who reads the file
    if gate is None and wall and clock.get("lag_flagged") and not stored:
        at, line = clock.get("max_lag_t"), clock.get("lag_line_s", LAG_FLAG_S)  # a part of a result: the default line
        found.append({"failure": "world_lag", **({} if at is None else {"t_s": at}),
                      "why": f"real-time lag passed {line:g} s"})
    return found + camera_voids(plant, wall=wall)


def void_of(result: dict | None) -> dict | None:
    """The void that decides a run, from its result; None for a run that counts, or that has no result."""
    return next(iter(voids_of(result or {})), None)


def match_void(sides: dict[str, dict]) -> dict:
    """A match's void, for its record (rtb/core/episode.py's `Episode.result`), from its sides' results: a void on
    either side voids the whole match, since neither agent may gain from the other's lag (versus plan, A4). So does a
    late world, which is both robots' world, and which each side's gate sees in its own lag, or with no gate each
    side's clock: it is charged to neither, and the match is void (the world's lag cannot be
    told apart by robot, though each kit's own control in the world's step is timed on its own,
    rtb/hosts/realtime/client.py's `control`). `{"void": the first side's void, naming every side void}`, or nothing."""
    voids = {entity: found for entity, result in sides.items() if (found := void_of(result))}
    if not voids:
        return {}
    entity, first = next(iter(voids.items()))
    return {"void": {**first, "why": f"side {entity}: {first['why']}", "sides": sorted(voids)}}
