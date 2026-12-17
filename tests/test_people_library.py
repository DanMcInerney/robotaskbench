"""The people's library (rtb/blender/people.py) as `build_library` publishes it, without Blender: the bake (Blender's
script) and the download are stood in for, the files and the order they are put in place are the module's own.
"""

import json

import pytest

from rtb.blender import people
from rtb.core import cachefile


def test_a_bake_stopped_as_its_library_is_published_leaves_the_library_with_its_info(tmp_path, monkeypatch):
    """The .blend is what says the library is built (`build_library` returns it as it is), so a process stopped just
    after putting it in place must already have put its info beside it: else every camera's people (`library_info`)
    fail until a `--force`."""
    monkeypatch.setattr(people, "people_dir", lambda *parts: tmp_path.joinpath(*parts))
    monkeypatch.setattr(people, "fetch", lambda log=print: tmp_path / "rocketbox")

    def bake(script, payload, **_):  # Blender's bake, as bl_people_bake.py ends: the .blend at `out`, its info printed
        (tmp_path / "logs").mkdir(exist_ok=True)
        with open(payload["out"], "wb") as f:
            f.write(b"BLENDER")
        return {"characters": {"woman_casual": {"stride_m": 1.4}}}

    monkeypatch.setattr(people, "run_script", bake)
    publish = cachefile.publish

    def stopped(tmp, dest):  # the process is stopped (Ctrl-C) right after the .blend is in place
        publish(tmp, dest)
        if dest.suffix == ".blend":
            raise KeyboardInterrupt

    monkeypatch.setattr(cachefile, "publish", stopped)
    with pytest.raises(KeyboardInterrupt):
        people.build_library(log=lambda _: None)
    monkeypatch.setattr(cachefile, "publish", publish)
    out = people.build_library(log=lambda _: None)
    assert out.read_bytes() == b"BLENDER"
    assert people.library_info(out)["characters"] == {"woman_casual": {"stride_m": 1.4}}
    assert json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))["source"] == people.SOURCE


def test_a_new_library_leaves_another_checkouts_recent_one_its_information_and_a_half_made_one(tmp_path, monkeypatch):
    """The machine's checkouts share the folder, and one on another branch has characters of its own. A bake here may
    delete its library only once it is OLD_S old, never the file it is baking into or its library's information, with
    which its exported people are read (`library_info`): until 30 November 2026 a bake deleted all three."""
    import os

    monkeypatch.setattr(people, "people_dir", lambda *parts: tmp_path.joinpath(*parts))
    monkeypatch.setattr(people, "fetch", lambda log=print: tmp_path / "rocketbox")

    def bake(script, payload, **_):
        with open(payload["out"], "wb") as f:
            f.write(b"BLENDER")
        return {"characters": {}}

    monkeypatch.setattr(people, "run_script", bake)
    recent = ["people-0000000001.blend", "people-0000000001.json", "people-0000000003.4242.tmp.blend"]
    old = ["people-0000000002.blend", "people-0000000002.json", "people-0000000004.4243.tmp.blend"]
    for name in recent + old:
        (tmp_path / name).write_bytes(b"another checkout's")
    long_ago = (tmp_path / recent[0]).stat().st_mtime - 2 * people.OLD_S
    for name in old:
        os.utime(tmp_path / name, (long_ago, long_ago))
    out = people.build_library(log=lambda _: None)
    assert out.read_bytes() == b"BLENDER"
    left = {p.name for p in tmp_path.iterdir()}
    assert left == {out.name, out.with_suffix(".json").name, *recent, *old[1:]}, left
