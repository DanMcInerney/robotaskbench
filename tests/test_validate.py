"""`rtb dev validate` (rtb/validate): the committed fidelity tables hold for this tree, and a worse model, a stale table
and a changed source are each told. Measured on the committed extract, so nothing is downloaded."""

from __future__ import annotations

import hashlib
from dataclasses import replace

import pytest

from rtb.__main__ import main
from rtb.kits import sts3215_law
from rtb.validate import sources, table


def _validate(capsys, *args: str) -> tuple[int, str]:
    code = main(["dev", "validate", *args])
    return code, capsys.readouterr().out


def test_whole_episodes_of_real_arms_hold_against_the_transfer_tables(capsys):
    code, out = _validate(capsys, "--kit", "so101", "--kit", "aloha")
    assert code == 0 and "every one of 8 rows holds" in out and "every one of 3 rows holds" in out, out
    assert all(r.recordings == r.windows == 20 for r in table.read("so101"))
    assert all(r.recordings == r.windows == 10 for r in table.read("aloha"))
    assert {r.source for r in table.read("servos")} == {"bam-xl330", "bam-sts3215"}


def test_a_model_made_worse_fails_the_check(capsys, monkeypatch):
    monkeypatch.setattr(sts3215_law, "MAX_SPEED", sts3215_law.MAX_SPEED * 0.1)
    code, out = _validate(capsys, "--kit", "so101")
    assert code == 1 and "worse by" in out and "rows fail against validate/so101.csv" in out, out


def test_the_check_tells_a_worse_model_from_a_stale_table(capsys, monkeypatch, tmp_path):
    """The committed table doctored five ways: 10 % worse now fails and 4 % holds, 10 % better holds and is said, and
    a held figure that moved, a row it lacks and a row no longer measured each fail as a stale table."""
    doctor = {"five-joint RMSE": lambda r: replace(r, rtb=r.rtb / 1.1),
              "jaw RMSE": lambda r: replace(r, rtb=r.rtb / 1.04),
              "velocity RMSE (100 ms)": lambda r: replace(r, rtb=r.rtb * 1.1),
              "elbow_flex RMSE": lambda r: replace(r, hold=r.hold * 1.01),
              "wrist_roll RMSE": lambda r: replace(r, quantity="gone RMSE")}
    doctored = [doctor.get(r.quantity, lambda r: r)(r) for r in table.read("so101")]
    monkeypatch.setattr(table, "FOLDER", tmp_path)
    table.write("so101", doctored)
    code, out = _validate(capsys, "--kit", "so101")
    assert code == 1, out
    fails = [line for line in out.splitlines() if "FAILS" in line]
    said = [line for line in out.splitlines() if "better:" in line]
    assert len(fails) == 4, fails
    assert any("five-joint RMSE" in f and "worse by 10.0%" in f for f in fails), fails
    assert any("elbow_flex RMSE" in f and "the recordings or the windows changed" in f for f in fails), fails
    assert any("wrist_roll RMSE" in f and "has no such row" in f for f in fails), fails
    assert any("gone RMSE" in f and "committed, but not measured now" in f for f in fails), fails
    assert len(said) == 1 and "velocity RMSE" in said[0], said
    assert not any("jaw RMSE" in line for line in fails + said)


def test_a_fetch_keeps_only_what_matches_its_pin(tmp_path, monkeypatch):
    """Nothing is left of a download that does not. A file changed afterwards is no longer the source."""
    body = b"a bench log"
    (tmp_path / "theirs").write_bytes(body)
    monkeypatch.setenv("RTB_CACHE", str(tmp_path / "cache"))
    source = replace(sources.BAM_XL330, url=(tmp_path / "theirs").as_uri(), size=len(body),
                     pin=hashlib.sha256(body).hexdigest())
    for wrong, why in ((replace(source, pin="0" * 64), "not the pinned"), (replace(source, size=3), "bytes pinned")):
        with pytest.raises(RuntimeError, match=why):
            sources.fetch(wrong)
        with pytest.raises(sources.Missing):
            sources.need(wrong)
    assert [p.name for p in tmp_path.rglob("*") if p.is_file()] == ["theirs"]
    where = sources.fetch(source)
    assert where == sources.need(source) == tmp_path / "cache" / "validate" / "xl330_raw.zip"
    assert where.read_bytes() == body
    where.write_bytes(body + b" ")
    with pytest.raises(sources.Missing):
        sources.need(source)
