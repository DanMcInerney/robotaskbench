"""The staleness sweep's reading of its rows (rtb/testing/staleness.py), on rows made up to plant each case: which runs are kept,
dropped or the unstalled arm's, which rules a kept run breaks, the table's cells and the proposal that follows, and the files
that let a sweep resume. The run itself, in a stack, is `rtb dev staleness`'s pilot round; the fault's own tests are
test_realtime_gate.py's and the robots' busy-physics tests.
"""

from __future__ import annotations

import pytest

from rtb.testing import staleness as st

pytestmark = pytest.mark.host

CENTRE = (5.0, 2.0)
SPREAD_M = 0.02  # the unstalled arm below, by its ends: four runs 2 cm from (5, 2) in the four directions


def run(ms=0.0, per_min=3.0, round=1, t=40.0, end=(*CENTRE, 0.0), problems=(), made=None, void=None, scored=(), late=(),
        camera=None, robot="lekiwi"):
    """A row as `run_once` makes it. A stalled run made a hold unless `made` says none."""
    holds = [[3.0, ms + 1.0]] if made is None and ms else made or []
    return {"case": "h1-go", "robot": robot, "seed": 0, "round": round, "ms": ms, "per_min": per_min if ms else 0.0,
            "success": not any(p.startswith("success") for p in problems), "time_to_success_s": t, "score": 1.0,
            "problems": list(problems), "end": list(end), "made": holds, "gate": {"void": None, "worst": {}},
            "loose": {"void": void, "scored": [{"failure": name, "t_s": 12.0, "why": "planted", "seconds": 3} for name in scored]}, "camera_void": camera, "late": [list(x) for x in late],
            "lag_ms": ms + 3.0 if holds else None, "wall_s": 80.0}


def test_a_sweep_that_names_no_robot_is_of_every_real_time_one_with_a_baseline_to_judge_it_by():
    """By the kits and the committed baselines, never a list kept by hand (the B601 was missing from one)."""
    assert st.swept("h1-go", 0) == ["lekiwi", "microduck", "pupper", "turtlebot3"]  # the B601 drives nowhere
    assert st.swept("h1-pickup-b", 0) == ["b601"]
    with pytest.raises(ValueError, match="no robot on the real-time host has a baseline of h1-go on seed 99"):
        st.sweep(seed=99)
    with pytest.raises(ValueError, match="crazyflie is not on the real-time host"):
        st.sweep(["crazyflie"])


def unstalled() -> list[dict]:
    return [run(round=n + 1, end=(CENTRE[0] + dx, CENTRE[1] + dy, 0.0), t=40.0 + n / 10)
            for n, (dx, dy) in enumerate([(0.02, 0), (-0.02, 0), (0, 0.02), (0, -0.02)])]


def cell(ms: float, n: int = 4, **each) -> list[dict]:
    return [run(ms, round=r + 1, **each) for r in range(n)]


def read(row: dict) -> str:
    """A run's kind as the progress line writes it."""
    return str(st.kind(row))


def test_a_run_is_kept_dropped_by_the_machines_reason_or_the_unstalled_arms() -> None:
    assert read(run(100)) == "kept"
    assert read(run(0)) == "unstalled" and read(run(100, made=[])) == "unstalled"  # no hold made: it ran unstalled
    starved = {"failure": "loop_slow", "why": "the loop slowed, with the host starved: the world waited 60 ms in a second"}
    assert read(run(100, void=starved)) == "dropped: host_starved"
    assert st.kind(run(100, void=starved)) == st.Dropped("host_starved")  # the reason is the kind's, not cut from its text
    assert read(run(100, void={"failure": "clock_stepped", "why": "x"})) == "dropped: clock_stepped"
    assert read(run(100, camera="camera_failed")) == "dropped: camera_failed"
    assert read(run(0, void={"failure": "devices_failed", "why": "x"})) == "dropped: devices_failed"  # the unstalled arm too
    assert read(run(100, late=[(10.0, 90.0, True)])) == "kept"  # a second with a stall in it
    assert read(run(100, late=[(10.0, 90.0, False)])) == "dropped: late_unexplained"  # one with none: the machine's
    assert read(run(100, late=[(10.0, 60.0, False)])) == "kept"  # late, but under what the gate would void today
    # a symptom of the robot's own, on a robot no solver logs in to, is not the machine's: the run is kept, and breaks a rule
    own = {"failure": "loop_slow", "why": "the loop slowed, on a robot no solver can log in to"}
    assert read(run(400, void=own)) == "kept"
    mid, last = {"failure": "loop_slow", "t_s": 12.0}, {"failure": "loop_slow", "t_s": 31.117}
    assert st.whole_seconds([mid, last], 31.3) == ([mid], [last])  # the second the run ended in is not one of its seconds
    assert st.whole_seconds([last], 32.2) == ([last], [])
    arm = st.arm_of(unstalled())
    assert st.fails(run(400, void=own), arm) == ["loop_slow"] and st.fails(run(400, scored=["died"]), arm) == ["died"]


def test_the_table_has_a_cell_an_x_and_a_pass_above_a_failed_x_is_no_pass() -> None:
    late_band = ["h1-go/lekiwi seed 0: time to success 47.0 s, baseline 40.0 s (allowed ±1 s: its band)"]
    half_out = (CENTRE[0] + 0.015, CENTRE[1], 0.0)  # inside the unstalled spread, outside half of it
    rows = [
        *unstalled(),
        run(0, round=5, made=[]),  # the same arm: a stalled run's, with no hold made, joins it
        *cell(50, 3), run(50, round=4, end=half_out),
        *cell(100), run(100, round=5, void={"failure": "clock_stepped", "why": "x"}),
        run(100, round=6, late=[(8.0, 120.0, False)]),
        *cell(150, 3), run(150, round=4, t=47.0, problems=late_band),
        *cell(250),
    ]
    [group] = st.summarize(rows)
    arm = group["unstalled"]
    assert arm["n"] == 5 and arm["spread_m"] == pytest.approx(SPREAD_M) and arm["t_median"] == pytest.approx(40.1)
    by = {c["ms"]: c for c in group["cells"]}
    assert (by[50]["kept"], by[50]["passes"], by[50]["passes_half"]) == (4, 4, 3)
    assert by[100]["kept"] == 4 and by[100]["dropped"] == {"clock_stepped": 1, "late_unexplained": 1}  # in no n
    assert (by[150]["kept"], by[150]["passes"], by[150]["fails"]) == (4, 3, {"time band": 1})
    assert by[150]["shift_max"] == pytest.approx(47.0 - 40.1) and by[150]["in_band"] == 3
    assert (by[250]["kept"], by[250]["passes"]) == (4, 4) and by[250]["bound"] == pytest.approx(1 - 0.05 ** (1 / 4))
    assert by[150]["bound"] is None  # a cell with a failure has no bound on all-pass
    p = group["proposals"]["3.0"]
    assert (p["x_pass"], p["lag_ms"], p["n"]) == (100.0, 50.0, 4)  # 250 passes, but 150 does not: only the prefix counts
    assert p["bound"] == pytest.approx(0.5271, abs=1e-4) and "150" in p["why"]
    assert (p["x_pass_half"], p["under_half"]) == (None, True) and "1 of 4" in p["why_half"]  # the half reading fails at 50
    text = st.render_md({"at": "now", "commit": "abc", "groups": [group]})
    assert "| 150 | 3 | 4 |" in text and "`x_pass` 100 ms, so `lag_ms` 50" in text and "1 clock_stepped" in text


def test_the_bound_is_the_95_percent_limit_when_all_pass_and_a_proposal_needs_enough_runs() -> None:
    assert st.bound(1) == pytest.approx(0.95) and st.bound(20) == pytest.approx(0.139, abs=1e-3)
    few = {"ms": 50.0, "kept": st.MIN_RUNS - 1, "passes": st.MIN_RUNS - 1, "passes_half": st.MIN_RUNS - 1}
    p = st.proposal([few])
    assert p["x_pass"] is None and p["under"] is False and "needed" in p["why"]
    enough = {"ms": 50.0, "kept": st.MIN_RUNS, "passes": st.MIN_RUNS, "passes_half": st.MIN_RUNS}
    assert st.proposal([enough, {**few, "ms": 100.0}])["x_pass"] == 50.0  # a thin cell above stops the climb, not the cell below
    failing = {**enough, "passes": st.MIN_RUNS - 1}
    assert st.proposal([failing])["under"] is True  # the smallest X fails: the limit is under it


def test_a_job_with_a_row_is_not_run_again_and_one_that_could_not_run_is(tmp_path) -> None:
    jobs = st.jobs_of(1, "cases/h1-go.yaml", "h1-go", ["lekiwi", "pupper"], 0, (50.0, 100.0), 3.0)
    assert len(jobs) == 6 and [j.ms for j in jobs[:2]] == [0.0, 0.0]  # each round: both robots' unstalled run, then an X's
    assert {j.per_min for j in jobs if j.ms == 0} == {0.0}
    assert st.pending(jobs, tmp_path) == jobs
    st.keep(tmp_path, jobs[0], {"error": "RuntimeError: no room"}, "abc")
    assert st.pending(jobs, tmp_path) == jobs  # an error is run again
    st.keep(tmp_path, jobs[0], {k: v for k, v in run().items() if k not in ("case", "robot", "seed", "round", "ms", "per_min")}, "abc")
    st.keep(tmp_path, jobs[3], {k: v for k, v in run(50).items() if k not in ("case", "robot", "seed", "round", "ms", "per_min")}, "abc")
    assert st.pending(jobs, tmp_path) == [j for i, j in enumerate(jobs) if i not in (0, 3)]
    rows, errors = st.read_all(tmp_path)
    assert sorted((r["robot"], r["ms"], r["per_min"]) for r in rows) == [("lekiwi", 0.0, 0.0), ("pupper", 50.0, 3.0)] and errors == []


@pytest.mark.parametrize("controls", [
    [], unstalled()[:2],
    [*unstalled()[:3], run(round=4, problems=["success False, baseline True"])],
    [*unstalled()[:3], run(round=4, scored=["loop_slow"])],
    [*unstalled()[:3], run(round=4, void={"failure": "answer_missed", "why": "late answer"})],
])
def test_no_lag_recommendation_without_a_reliable_control(controls):
    [group] = st.summarize([*controls, *cell(150)])
    p = group["proposals"]["3.0"]
    assert p["lag_ms"] is None and p["lag_ms_half"] is None
    assert "unstalled" in p["why"] and not p["under"]
    assert group["cells"][0]["bound"] is None


def test_a_missing_lag_sample_cannot_certify_an_injected_stall():
    [group] = st.summarize([*unstalled(), *[{**r, "lag_ms": None} for r in cell(150)]])
    assert group["proposals"]["3.0"]["lag_ms"] is None
    assert group["cells"][0]["passes"] == 0


def test_sweep_wont_pool_incompatible_or_legacy_results(tmp_path, monkeypatch):
    out = tmp_path / "sample"
    out.mkdir()
    [job, _] = st.jobs_of(1, "cases/h1-go.yaml", "h1-go", ["lekiwi"], 0, (50.0,), 3.0)
    st.keep(out, job, run(), "abc")
    monkeypatch.setattr(st.provenance, "stamp", lambda: {"tree_fingerprint": "other"})
    with pytest.raises(ValueError, match="fresh --name"):
        st.sweep(["lekiwi"], name="sample", out_root=tmp_path)
    assert st.pending([job], out) == []


def test_unexplained_lag_is_compared_to_the_recorded_robot_limit():
    row = run(100, late=[(8.0, 60.0, False)])
    assert st.kind({**row, "limit_ms": 50}) == st.Dropped("late_unexplained")
    assert st.kind({**row, "limit_ms": 60}) == st.Kept()


def test_fixed_base_pose_cannot_calibrate_an_arm():
    rows = [{**r, "robot": "b601", "end": [0.48, 10.525, 0.0]} for r in [*unstalled(), *cell(150)]]
    [group] = st.summarize(rows)
    assert group["cells"][0]["success"] == 4
    assert group["cells"][0]["bound"] is None
    assert group["proposals"]["3.0"]["lag_ms"] is None
    assert "fixed base" in group["proposals"]["3.0"]["why"]


def test_chain_leg_timing_is_not_reported_as_a_safety_incident():
    late_part = "d2-find-place/b601 seed 0: task 2 (place) 14 s, baseline 12 s (allowed ±1 s: its band)"
    [group] = st.summarize([*unstalled(), *cell(50, problems=[late_part])])
    assert group["cells"][0]["fails"] == {"time band": 4}
    assert group["cells"][0]["safety_ok"] == 4


def test_the_table_distinguishes_actual_gate_voids_from_diagnostic_passes():
    rows = [{**r, "gate": {"void": {"failure": "world_late"}}} for r in cell(150)]
    [group] = st.summarize([*unstalled(), *rows])
    assert group["cells"][0]["passes"] == 4
    assert group["cells"][0]["gate_voids"] == {"world_late": 4}
    assert "4 world_late" in st.render_md({"at": "now", "commit": "abc", "groups": [group]})
