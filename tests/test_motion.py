"""The result's `motion` block (rtb/core/motion.py): how much of a task the body moved and how much it stood, from
the truth alone. On pose logs made here with known moves and stands, against reference stillness analysis of `poses.jsonl`
(rule copied below), and in the results of episodes on the fake plant: each task's own span,
no verdict or score changed by it, and a record without it read as before.
"""

import bisect
import math
from pathlib import Path

import pytest

from rtb.core.agents import DoNothing, Reference
from rtb.core.case import load_case
from rtb.core.motion import MOVE_M, STAND_S, STEP_S, Track, measure
from rtb.core.runner import run_episode
from rtb.fake.plant import KinematicPlant
from rtb.testing.baselines import summarize

FIX = Path(__file__).parent / "fixtures"
TICK = 0.05
KEYS = {"span_s", "first_move_s", "moved_s", "stood_s", "stood_share", "stands", "longest_stand_s", "path_m",
        "mean_speed_moving_mps"}


def _track(legs, start=(0.0, 0.0, 0.0, 0.0)) -> Track:
    """A pose at every tick, as an episode keeps them: `legs` in turn, each (seconds, vx, vy, vz, yaw rate)."""
    track, t, pose = Track(), 0.0, list(start)
    for seconds, *rates in legs:
        for _ in range(round(seconds / TICK)):
            t = round(t + TICK, 9)
            pose = [p + r * TICK for p, r in zip(pose, rates)]
            track.add(t, pose[:3], pose[3])
    return track


def _still(track: Track, end: float) -> dict:
    """Reference stillness detector on the same poses, from 0 to `end`."""
    ts, poses = track.t, track.pose

    def at(t):
        return poses[min(len(poses) - 1, max(0, bisect.bisect_left(ts, t)))]

    def moving(t):
        a, b = at(t - 0.5), at(t + 0.5)
        turn = abs((b[3] - a[3] + math.pi) % (2 * math.pi) - math.pi)
        return math.dist(a[:3], b[:3]) > 0.03 or turn > math.radians(3.0)

    flags = [moving(k * 0.25) for k in range(int(end / 0.25))]
    if True not in flags:
        return {"first": None, "moved": 0.0, "stood": 0.0, "stands": []}
    first = flags.index(True)
    runs, k = [], first
    while k < len(flags):
        j = k
        while j < len(flags) and flags[j] == flags[k]:
            j += 1
        runs.append((flags[k], k, j))
        k = j
    return {"first": first * 0.25, "moved": sum(flags[first:]) * 0.25,
            "stood": (len(flags) - first - sum(flags[first:])) * 0.25,
            "stands": [(j - i) * 0.25 for m, i, j in runs if not m and (j - i) * 0.25 >= 2.0]}


# A wait of 3 s, a drive of 4 s at 0.5 m/s, a stand of 5 s, a turn in place of 2 s at 45 degrees a second, a stand of
# 1 s (too short to count as one), a drive of 2 s, and a stand of 3 s to the end.
DAY = [(3, 0, 0, 0, 0), (4, 0.5, 0, 0, 0), (5, 0, 0, 0, 0), (2, 0, 0, 0, math.radians(45)), (1, 0, 0, 0, 0),
       (2, 0, 0.5, 0, 0), (3, 0, 0, 0, 0)]


def test_a_pose_log_with_known_moves_and_stands_is_measured_as_they_were():
    m = measure(_track(DAY), 0.0, 20.0)
    assert set(m) == KEYS and m["span_s"] == 20.0
    # a moment moves if the second about it holds a move, so a move reads from the moment before it began to the
    # moment after it ended, three quarters of a second longer: the first, from 3 s to 7 s, is read from 2.75 s
    assert m["first_move_s"] == 2.75
    assert m["moved_s"] == (4 + 0.75) + (2 + 0.75) + (2 + 0.75)
    assert m["moved_s"] + m["stood_s"] == 20.0 - m["first_move_s"]
    assert m["stood_share"] == pytest.approx(m["stood_s"] / (m["moved_s"] + m["stood_s"]), abs=1e-4)
    # the stands of 5 s and of 3 s count; the stand of 1 s between the turn and the drive is under 2 s, and is no stand
    # and a stand reads three quarters of a second shorter
    assert m["stands"] == 2 and m["longest_stand_s"] == 5 - 0.75
    # the drives' 2 m and 1 m; the turn in place goes nowhere
    assert m["path_m"] == pytest.approx(3.0, abs=0.01)
    assert m["mean_speed_moving_mps"] == pytest.approx(m["path_m"] / m["moved_s"], abs=1e-4)


@pytest.mark.parametrize("end", [20.0, 12.3, 7.0])
def test_it_agrees_with_ctrls_reading_of_the_same_poses(end):
    track = _track(DAY)
    m, theirs = measure(track, 0.0, end), _still(track, end)
    assert (m["first_move_s"], m["moved_s"], m["stood_s"]) == (theirs["first"], theirs["moved"], theirs["stood"])
    assert m["stands"] == len(theirs["stands"])
    # the longest stand is theirs where one counted; where none did they say 0, and this says how long, under 2 s
    assert m["longest_stand_s"] == max(theirs["stands"]) if theirs["stands"] else m["longest_stand_s"] < STAND_S


def test_a_span_is_the_tasks_own_and_its_first_moments_look_back_into_the_task_before():
    track = _track(DAY)
    # given at 8 s, an agent's second task: the body had stood a second, stands 4 s more, and its first move is the turn
    later = measure(track, 8.0, 20.0)
    assert later["span_s"] == 12.0 and later["first_move_s"] == pytest.approx(4.0, abs=STEP_S)
    assert later["stands"] == 1  # the 3 s at the end: the 4 s before its first move is its wait, not a stand
    assert later["path_m"] == pytest.approx(1.0, abs=0.01)
    # given at 7 s, the tick the drive ended: the second about that moment holds the drive's last half second
    assert measure(track, 7.0, 20.0)["first_move_s"] == 0.0
    # given while it stood, and over before it moved
    idle = measure(track, 8.0, 11.0)
    assert idle == {"span_s": 3.0, "first_move_s": None, "moved_s": 0.0, "stood_s": 0.0, "stood_share": 0.0,
                    "stands": 0, "longest_stand_s": 0.0, "path_m": 0.0, "mean_speed_moving_mps": None}


def test_a_flyer_moves_in_three_dimensions_and_stands_while_it_hovers_in_place_or_has_landed():
    # on the floor 2 s, a climb of 3 s at 0.3 m/s, a hover of 4 s, a flight of 5 s, a hover of 3 s, a descent of 3 s,
    # landed 4 s
    flight = [(2, 0, 0, 0, 0), (3, 0, 0, 0.3, 0), (4, 0, 0, 0, 0), (5, 0.4, 0, 0, 0), (3, 0, 0, 0, 0),
              (3, 0, 0, -0.3, 0), (4, 0, 0, 0, 0)]
    m = measure(_track(flight), 0.0, 24.0)
    assert m["first_move_s"] == 1.75  # the take-off is its first move: straight up
    # the two hovers and the time landed, which is the longest: it runs to the span's end, with no move after it
    assert m["stands"] == 3 and m["longest_stand_s"] == 4 - 0.5
    assert m["path_m"] == pytest.approx(0.9 + 2.0 + 0.9, abs=0.01)
    # a hover that wanders under MOVE_M in any second stands: 2 cm a second, back and forth
    drift = _track([(1, 0.02, 0, 0, 0), (1, -0.02, 0, 0, 0)] * 5, start=(0, 0, 0.6, 0))
    assert MOVE_M > 0.02 and measure(drift, 0.0, 10.0)["first_move_s"] is None


def test_a_body_with_no_heading_reported_is_read_by_where_it_is_alone_and_no_poses_give_no_block():
    track = Track()
    for k in range(1, 101):
        track.add(k * TICK, (0.0, 0.0, 0.0), None)
    assert measure(track, 0.0, 5.0)["first_move_s"] is None
    assert measure(Track(), 0.0, 5.0) is None


def test_each_tasks_result_has_its_own_span_and_the_whole_stay_has_one():
    case = load_case(FIX / "f02.yaml")
    r = run_episode(KinematicPlant(), case, 0, Reference())
    first, second = r["tasks"]
    for task in (first, second):
        m = task["motion"]
        assert set(m) == KEYS and m["span_s"] == task["time_s"]  # from when it was given to when its check first held
        assert m["first_move_s"] is not None and m["moved_s"] > 0 and m["path_m"] > 0
        assert m["first_move_s"] + m["moved_s"] + m["stood_s"] == pytest.approx(m["span_s"], abs=STEP_S)
        assert m["stands"] == 0 and m["longest_stand_s"] < STAND_S  # the reference stands only for its check's second
    assert second["motion"]["first_move_s"] <= STEP_S  # given the next, it sets off at once
    whole = r["motion"]
    assert whole["span_s"] == r["time_to_success_s"]
    # the tasks' ways together, give or take the moment in which the second was given
    assert whole["path_m"] == pytest.approx(first["motion"]["path_m"] + second["motion"]["path_m"], abs=0.5)
    # the fake plant's speed: what it goes while moving, over the moments it moved
    assert whole["mean_speed_moving_mps"] == pytest.approx(KinematicPlant().max_speed, rel=0.25)


def test_a_case_of_one_task_has_it_and_a_body_that_never_moves_is_measured_to_the_tasks_end():
    one = load_case(FIX / "f01.yaml")
    r = run_episode(KinematicPlant(), one, 0, Reference())
    assert "tasks" not in r and set(r["motion"]) == KEYS and r["motion"]["span_s"] == r["time_to_success_s"]
    idle = run_episode(KinematicPlant(), one, 0, DoNothing())
    assert not idle["success"] and idle["motion"]["span_s"] == idle["sim_time_s"]
    assert idle["motion"]["first_move_s"] is None and idle["motion"]["moved_s"] == idle["motion"]["path_m"] == 0.0
    chain = run_episode(KinematicPlant(), load_case(FIX / "f02.yaml"), 0, DoNothing())
    assert len(chain["tasks"]) == 2 and all(t["motion"]["first_move_s"] is None for t in chain["tasks"])
    assert [t["motion"]["span_s"] for t in chain["tasks"]] == [40, 1.05]


def test_it_is_a_measurement_alone_and_a_record_without_it_reads_as_before():
    """The verdict and the score are what they were with no block (the figures tests/test_tasks.py holds them to), and
    what reads a result reads one that was written before the block was."""
    case = load_case(FIX / "f02.yaml")
    r = run_episode(KinematicPlant(), case, 0, Reference())
    assert r["success"] and r["score"] == {"value": 0.9768, "progress": 1.0, "parts_done": 2, "of": 2, "stopped_at": None}
    old = {**{k: v for k, v in r.items() if k != "motion"},
           "tasks": [{k: v for k, v in t.items() if k != "motion"} for t in r["tasks"]]}
    assert summarize(old) == summarize(r)


def test_a_failure_in_the_measurement_costs_the_block_and_never_the_result(monkeypatch, capsys):
    from rtb.core import side

    def broken(*_):
        raise ZeroDivisionError("a pose it cannot read")

    monkeypatch.setattr(side, "measure", broken)  # a side measures its motion
    case = load_case(FIX / "f02.yaml")
    r = run_episode(KinematicPlant(), case, 0, Reference())
    assert r["success"] and r["score"]["parts_done"] == 2 and r["motion"] is None
    assert [t["motion"] for t in r["tasks"]] == [None, None] and "no motion block" in capsys.readouterr().err
