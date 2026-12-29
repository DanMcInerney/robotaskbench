"""`rtb play` (rtb/bench/playing.py): another program gives it trials, a JSON object a line, and hears of each. Stood in
for: a trial's play (it makes a record at once, or waits to be stopped), what the machine checks of its own setup, and
the keeper's machine (tests/conftest.py's `keeper_here`)."""

import json
import os
import threading
from pathlib import Path

import pytest

from rtb.bench import playing
from rtb.box.signals import SignalKind, SolverSignal
from rtb.core import stopping
from rtb.keeper import client as keeper
from rtb.trial import play as P

W01, SHORT = "tests/fixtures/w01.yaml", {"name": "one", "robots": ["turtlebot3"], "solver": "house"}


class Player:
    """`rtb play` at the other end of two pipes."""

    def __init__(self):
        there, self.out = os.pipe()
        self.inn, back = os.pipe()
        self.to, self.words = os.fdopen(self.out, "w"), os.fdopen(self.inn)
        self.thread = threading.Thread(target=self._serve, args=(os.fdopen(there), os.fdopen(back, "w")), daemon=True)
        self.thread.start()

    def _serve(self, heard, said):
        self.code = playing.serve(heard, said)
        said.close()

    def say(self, id_: str, **word) -> None:
        print(json.dumps({"id": id_, **word}), file=self.to, flush=True)

    def give(self, id_: str, folder: Path, *, seed: int = 0, limit_s: float | None = None, **bench) -> None:
        trial = {"case": W01, "seeds": [seed]}
        self.say(id_, folder=str(folder / id_), bench={**SHORT, "trials": [trial], "conditions": {"limit_s": limit_s}, **bench})

    def hear(self) -> tuple[str, str, object]:
        word = json.loads(self.words.readline())
        return word.pop("id"), *word.popitem()

    def end(self) -> int:
        self.to.close()
        self.thread.join(20)
        assert not self.thread.is_alive()
        return self.code


@pytest.fixture
def player(monkeypatch, keeper_here):
    from rtb.install import doctor
    from rtb.render import health
    from rtb.trial import trial as T

    monkeypatch.setattr(health, "gpu_state", lambda smi=0: None)
    monkeypatch.setattr(doctor, "built_images", lambda: set())
    monkeypatch.setattr(doctor, "ready", lambda built, robots: {robot: ["its model"] * (robot == "lekiwi") for robot in robots})
    monkeypatch.setattr(T, "build", lambda *a, **k: None)
    monkeypatch.setattr(playing, "LOOK_S", 0.1)
    monkeypatch.setattr(P, "play", play)
    return Player()


def play(case, seed, players, out_dir, *, robot=None, run=None, **limits):
    """By its seed: 7 waits to be stopped, 8 is refused calls, 9 breaks, and any other is won."""
    if seed == 9:
        raise RuntimeError("the world's file is gone")
    while seed == 7:
        stopping.sleep(0.02)
    if seed == 8:
        for kind in (SignalKind.TRANSIENT_NETWORK, SignalKind.RATE_LIMIT):
            playing.box_mod._ON_SIGNAL.get()(SolverSignal(kind, source="stderr", detail="too many"))
    record = {"case": Path(str(case)).stem, "robot": robot, "seed": seed, "valid": True, "problems": [], "notes": [],
              "metrics": {}, "result": {"success": True}}
    out_dir.mkdir(parents=True)
    P.write_record(record, out_dir)
    return record


def test_a_trial_starts_when_it_fits_and_whoever_gave_it_says_go(player, monkeypatch, tmp_path):
    monkeypatch.setenv(keeper.MOST, "1")  # room for one at a time
    player.give("short", tmp_path, limit_s=10)
    assert player.hear() == ("short", "fits", True)
    player.give("longer", tmp_path, limit_s=20)
    player.give("longest", tmp_path, limit_s=30)
    player.say("short", go=True)
    assert player.hear()[:2] == ("short", "ended")
    assert json.loads((tmp_path / "short" / "result.json").read_text())["result"]["success"]
    assert player.hear() == ("longest", "fits", True), "the longest first, and no other while it has the room"
    player.say("longest", stop=True)  # another machine has it
    assert player.hear() == ("longer", "fits", True)
    assert not (tmp_path / "longest").exists()
    assert player.end() == 0 and not (tmp_path / "longer").exists()


def test_what_a_machine_cannot_play_is_said_with_why_and_stops_no_other(player, tmp_path):
    player.give("lekiwi", tmp_path, robots=["lekiwi"])
    player.give("two", tmp_path, robots=["turtlebot3", "lekiwi"])
    player.give("wrong", tmp_path, trials=[{"case": "no-such-case", "seeds": [0]}])
    player.give("breaks", tmp_path, seed=9)
    said = {id_: (word, what) for id_, word, what in (player.hear() for _ in range(4))}
    assert "lekiwi lacks its model" in said["lekiwi"][1] and "2 trials, not one" in said["two"][1]
    assert said["wrong"][0] == "never" and "no-such-case" in said["wrong"][1]
    assert said["breaks"] == ("fits", True)
    player.say("breaks", go=True)
    id_, word, record = player.hear()
    assert (id_, word, record["valid"]) == ("breaks", "ended", False) and "the world's file is gone" in record["problems"][0]
    assert player.end() == 0


def test_a_refused_model_call_is_told_as_it_happens(player, tmp_path):
    player.give("asks", tmp_path, seed=8)
    player.hear()
    player.say("asks", go=True)
    assert player.hear() == ("asks", "refused", "rate_limit: too many")
    assert player.hear()[1] == "ended" and player.end() == 0


def test_every_trial_is_stopped_once_nobody_gives_any_more(player, tmp_path):
    player.give("plays", tmp_path, seed=7)
    player.give("waits", tmp_path)
    assert {player.hear()[:2] for _ in range(2)} == {("plays", "fits"), ("waits", "fits")}
    player.say("plays", go=True)
    player.to.close()
    id_, word, record = player.hear()
    assert (id_, word, record["stopped_by"]) == ("plays", "ended", "operator")
    player.thread.join(20)
    assert player.code == 0 and not (tmp_path / "waits").exists()
