"""`rtb dev validate` (rtb/validate): the committed fidelity tables hold for this tree, a plant made worse fails them, the
check tells a worse model from a stale table, a flight's traps are read as the package says, and a fetch keeps only
what its source names and only when it matches the pin.

The tables are measured here on the committed extracts (SO-101 and three stretches of
NanoBench's flights, three windows each), so nothing is downloaded; a fetch is served from this process.
"""

from __future__ import annotations

import hashlib
import http.server
import io
import tarfile
import threading
from dataclasses import replace

import numpy as np
import pytest

from rtb.__main__ import main
from rtb.robots.crazyflie import plant as crazyflie_plant
from rtb.validate import crazyflie, sources, table


def _validate(capsys, *args: str) -> tuple[int, str]:
    code = main(["dev", "validate", *args])
    return code, capsys.readouterr().out


def test_whole_so101_episodes_hold_against_the_transfer_table(capsys):
    code, out = _validate(capsys, "--kit", "so101")
    assert code == 0 and "every one of 8 rows holds" in out, out
    assert all(r.recordings == r.windows == 20 for r in table.read("so101"))


def test_the_committed_tables_hold_for_this_tree(capsys):
    """The Crazyflie's extract measured now against validate/crazyflie.csv: every row holds. The table carries the
    rows over every flight beside the extract's, and validate/servos.csv those of BAM's two servos."""
    code, out = _validate(capsys, "--kit", "crazyflie")
    assert code == 0, out
    assert "every one of" in out and "FAILS" not in out
    committed = table.read("crazyflie")
    assert {r.set for r in committed} == {"all", "extract"}
    assert {r.source for r in table.read("servos")} == {"bam-xl330", "bam-sts3215"}


@pytest.mark.parametrize("change", ["thrust 10 % over", "motors' lag doubled"])
def test_a_plant_made_worse_fails_the_check(capsys, monkeypatch, change):
    """The plant's thrust curve or its motors' time constant changed: the extract's rows get worse than the committed
    ones by more than the margin, and `rtb dev validate` says which and exits 1."""
    if change.startswith("thrust"):
        monkeypatch.setattr(crazyflie_plant, "VMOTOR2THRUST", tuple(c * 1.1 for c in crazyflie_plant.VMOTOR2THRUST))
    else:
        monkeypatch.setattr(crazyflie_plant, "MOTOR_TAU_S", crazyflie_plant.MOTOR_TAU_S * 2.0)
    code, out = _validate(capsys, "--kit", "crazyflie")
    assert code == 1, out
    assert "worse by" in out and "rows fail against validate/crazyflie.csv" in out


def test_the_check_tells_a_worse_model_from_a_stale_table(capsys, monkeypatch, tmp_path):
    """Against a committed table doctored five ways: a row whose committed error is lower than the model's now by
    10 % fails as worse; one lower by 4 % holds; one higher by 10 % holds and is said to be better; a held figure that
    moved fails as a stale table, as do a row the table lacks and a committed row no longer measured."""
    rows = table.read("crazyflie")
    doctor = {("position", 0.1): lambda r: replace(r, rtb=r.rtb / 1.1),
              ("velocity", 0.2): lambda r: replace(r, rtb=r.rtb / 1.04),
              ("velocity", 0.1): lambda r: replace(r, rtb=r.rtb * 1.1),
              ("attitude", 0.1): lambda r: replace(r, hold=r.hold * 1.01)}
    doctored = [doctor.get((r.quantity, r.horizon_s), lambda r: r)(r) if r.set == "extract" else r for r in rows
                if not (r.set == "extract" and (r.quantity, r.horizon_s) == ("body rate", 0.1))]
    doctored.append(replace(next(r for r in rows if r.set == "extract" and r.horizon_s == 2.0), horizon_s=3.0))
    monkeypatch.setattr(table, "FOLDER", tmp_path)
    table.write("crazyflie", doctored)
    code, out = _validate(capsys, "--kit", "crazyflie")
    assert code == 1, out
    fails = [line for line in out.splitlines() if "FAILS" in line]
    said = [line for line in out.splitlines() if "better:" in line]
    assert len(fails) == 4, fails
    assert any("position at 0.1 s (extract)" in f and "worse by 10.0%" in f for f in fails), fails
    assert any("attitude at 0.1 s (extract)" in f and "the recordings or the windows changed" in f for f in fails)
    assert any("body rate at 0.1 s (extract)" in f and "has no such row" in f for f in fails), fails
    assert any("at 3 s (extract): committed, but not measured now" in f for f in fails), fails
    assert len(said) == 1 and "velocity at 0.1 s (extract)" in said[0], said
    assert not any("velocity at 0.2 s" in line for line in fails + said)


def _flight_csv(rows: list[int], pwm, vbat) -> bytes:
    """A NanoBench flight's columns at the samples `rows` of a 100 Hz base (the others skipped), hovering at 1 m."""
    out = [",".join(crazyflie.COLUMNS)]
    for k in rows:
        cells = [1000.0 + 0.01 * k, 0.001 * k, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0,
                 *pwm[k], vbat[k]]
        out.append(",".join(f"{x:.6f}" for x in cells))
    return ("\n".join(out) + "\n").encode()


def test_a_flights_skipped_rows_and_extrapolated_tail_are_read_as_the_package_says(tmp_path):
    """A built flight with a break of 30 ms in Vicon's rows (filled in a straight line), one of 60 ms (unusable), and
    the PWM carried on one straight line past the log's end and out of range (unusable, and counted); the same
    bytes under a second name are one flight."""
    n = 1000
    k = np.arange(n)
    pwm = np.stack([40000.0 + 2000.0 * np.sin(2.0 * np.pi * k / 37.0 + p) for p in range(4)], axis=1)
    pwm[900:] = pwm[899] + 1000.0 * (k[900:, None] - 899)  # the source's line past the log's last sample
    vbat = 3.9 - 0.0002 * k
    rows = [i for i in range(n) if i not in (100, 101) and not 200 <= i <= 204]
    body = _flight_csv(rows, pwm, vbat)
    (tmp_path / "B2_circle_fast_rep1.csv").write_bytes(body)
    (tmp_path / "B2_circle_fast_rep9.csv").write_bytes(body)
    paths = crazyflie.flights(tmp_path)
    assert [p.name for p in paths] == ["B2_circle_fast_rep1.csv"]
    f = crazyflie.load(paths[0])
    assert len(f) == n
    assert f.ok[100:102].all() and np.allclose(f.pos[100:102, 0], [0.100, 0.101])
    assert not f.ok[200:205].any() and f.ok[199] and f.ok[205]
    assert f.ok[300:899].all() and not f.ok[899:].any()
    assert f.out_of_range == int((pwm[900:] > crazyflie.PWM_FULL).any(axis=1).sum()) > 0
    assert f.duty.max() <= 1.0
    # a window needs WARM_S before and 2 s after, all usable and in the air: none over the 60 ms break or the tail
    assert crazyflie.starts(f) == [350, 450, 550, 650]


class _Serve(http.server.BaseHTTPRequestHandler):
    body = b""

    def do_GET(self):  # noqa: N802
        self.send_response(200)
        self.send_header("Content-Length", str(len(self.body)))
        self.end_headers()
        self.wfile.write(self.body)

    def log_message(self, *args):
        pass


@pytest.fixture
def served():
    """One body served at http://127.0.0.1:<port>/ from this process: (set the body, the URL)."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Serve)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        yield lambda body: setattr(_Serve, "body", body), f"http://127.0.0.1:{server.server_address[1]}/x"
    finally:
        server.shutdown()
        server.server_close()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_a_fetch_keeps_only_what_its_source_names_and_only_when_it_matches_the_pin(tmp_path, monkeypatch, served):
    """NanoBench's source over a built archive: only the flights' CSVs and the licence are kept, under their base
    names, never another folder's file, a nested one, a link or a path out of the folder; SOURCE.json marks it whole.
    A file changed afterwards is no longer the source; a pin that does not match keeps nothing; a download kept whole
    (BAM's) is checked by its own sha256."""
    set_body, url = served
    top = f"nanobench-{sources.NANOBENCH_COMMIT}"
    kept = {"B3_figure8_fast_rep1.csv": b"t,px\n0,1\n", "LICENSE": b"BSD-3-Clause\n"}
    members = {f"{top}/datasets/dataset/B3_figure8_fast_rep1.csv": kept["B3_figure8_fast_rep1.csv"],
               f"{top}/LICENSE": kept["LICENSE"], f"{top}/benchmarks/task3/B9.csv": b"other folder\n",
               f"{top}/datasets/dataset/nested/C.csv": b"nested\n",
               f"{top}/datasets/dataset/../../escape.csv": b"out\n", f"{top}/datasets/dataset/.hidden.csv": b"hidden\n"}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        link = tarfile.TarInfo(f"{top}/datasets/dataset/link.csv")
        link.type, link.linkname = tarfile.SYMTYPE, "/etc/hostname"
        tar.addfile(link)
    set_body(buf.getvalue())
    pin = _sha("".join(f"{_sha(kept[name])}  {name}\n" for name in sorted(kept)).encode())
    source = replace(sources.NANOBENCH, url=url, size=len(buf.getvalue()), pin=pin)
    monkeypatch.setenv("RTB_CACHE", str(tmp_path / "cache"))
    where = sources.fetch(source)
    assert where == tmp_path / "cache" / "validate" / "nanobench"
    assert sorted(p.name for p in where.iterdir()) == ["B3_figure8_fast_rep1.csv", "LICENSE", "SOURCE.json"]
    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*") if p.is_file()) == [
        f"cache/validate/nanobench/{name}" for name in ("B3_figure8_fast_rep1.csv", "LICENSE", "SOURCE.json")]
    assert sources.need(source) == where
    with open(where / "LICENSE", "ab") as f:
        f.write(b" ")
    with pytest.raises(sources.Missing):
        sources.need(source)

    monkeypatch.setenv("RTB_CACHE", str(tmp_path / "other"))
    with pytest.raises(RuntimeError, match="not the pinned"):
        sources.fetch(replace(source, pin="0" * 64))
    assert [p for p in (tmp_path / "other").rglob("*") if p.is_file()] == []

    zipped = b"PK\x05\x06" + bytes(18)  # an empty zip archive
    set_body(zipped)
    bam = replace(sources.BAM_XL330, url=url, size=len(zipped), pin=_sha(zipped))
    assert sources.fetch(bam).read_bytes() == zipped
    with pytest.raises(RuntimeError, match="not the pinned"):
        sources.fetch(replace(bam, file="other.zip", pin=_sha(b"something else")))
    assert sorted(p.name for p in (tmp_path / "other" / "validate" / "bam").iterdir()) == ["xl330_raw.zip"]
