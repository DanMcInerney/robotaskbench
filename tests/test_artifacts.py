"""What a run fetches that is neither code nor an image (rtb/install/artifacts.py): a folder packed for publishing
and fetched again, from a folder and from an address, with nothing here but temporary folders and a file server on
this machine's loopback.

- A folder packs to the same bytes whenever and wherever it is packed, so its pin is its content's.
- A fetched folder is the packed one, whole, a program still a program; one whose archive is not the pinned bytes is
  refused before anything is unpacked, and leaves nothing behind.
- What can't be fetched is built only where nothing is configured to fetch from, or when the caller asks; a machine
  set up to fetch is told what is missing and the command, and builds nothing unasked.
"""

from __future__ import annotations

import functools
import os
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from rtb.install import artifacts, images

pytestmark = pytest.mark.contract


def folder(root: Path) -> Path:
    """A firmware build's folder in small: a program, a table, a file in a folder, and what its build left behind."""
    (root / "tables").mkdir(parents=True)
    (root / "program").write_bytes(bytes(range(256)) * 64)
    (root / "program").chmod(0o755)
    (root / "toc.json").write_text('{"params": 3}', encoding="utf-8")
    (root / "tables" / "log.json").write_text("[]", encoding="utf-8")
    (root / "build.lock").write_text("", encoding="utf-8")
    return root


def artifact(at: Path, built: list | None = None, arch: str | None = None) -> artifacts.Artifact:
    return artifacts.Artifact("firmware/abc123", at, lambda: (at / "program").is_file(), "its Dockerfile's stage",
                              lambda: built.append(at) if built is not None else None, arch)


@pytest.fixture
def published(tmp_path, monkeypatch):
    """A packed folder in `out`, and its pin as rtb/install/published.json would hold it."""
    source = artifact(folder(tmp_path / "built"))
    pin = artifacts.pack(source, tmp_path / "out")
    monkeypatch.setattr(artifacts, "published", lambda: {"images": {}, "artifacts": {source.key: pin}})
    monkeypatch.delenv("RTB_BUILD", raising=False)
    return tmp_path / "out", pin


def test_a_folder_packs_to_the_same_bytes_whenever_it_is_packed(tmp_path, published):
    out, pin = published
    os.utime(tmp_path / "built" / "program", (1_000_000_000, 1_000_000_000))  # another day, another machine's clock
    again = artifacts.pack(artifact(tmp_path / "built"), tmp_path / "again")
    assert again == pin and (tmp_path / "again" / pin["file"]).read_bytes() == (out / pin["file"]).read_bytes()
    assert pin["file"] == "firmware-abc123.tar.gz" and pin["bytes"] == (out / pin["file"]).stat().st_size
    assert pin["unpacked_bytes"] == 256 * 64 + len('{"params": 3}') + 2, "what its build left behind is not packed"
    assert artifact(tmp_path, arch="arm64").key == "firmware/abc123@arm64"  # one architecture's alone, named so


def test_a_packed_folder_is_fetched_whole_from_a_folder_and_from_an_address(tmp_path, published, monkeypatch):
    out, pin = published
    said: list[str] = []
    monkeypatch.setenv("RTB_ARTIFACTS", str(out))
    here = artifact(tmp_path / "cache" / "firmware" / "abc123")
    assert artifacts.get(here, say=said.append) == here.folder and here.there()
    assert sorted(p.relative_to(here.folder).as_posix() for p in here.folder.rglob("*")) == [
        "program", "tables", "tables/log.json", "toc.json"]
    assert (here.folder / "program").read_bytes() == (tmp_path / "built" / "program").read_bytes()
    assert os.access(here.folder / "program", os.X_OK) and not os.access(here.folder / "toc.json", os.X_OK)
    assert [p.name for p in here.folder.parent.iterdir()] == ["abc123"], "the archive and the unpacking are gone"
    assert len(said) == 1 and "fetching firmware/abc123" in said[0]
    artifacts.get(here, say=said.append)  # there: nothing is fetched again
    assert len(said) == 1

    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(SimpleHTTPRequestHandler, directory=str(out)))
    serving = threading.Thread(target=server.serve_forever, daemon=True)
    serving.start()
    try:
        monkeypatch.setenv("RTB_ARTIFACTS", f"http://127.0.0.1:{server.server_address[1]}/")
        there = artifact(tmp_path / "other" / "firmware" / "abc123")
        artifacts.get(there)
        assert (there.folder / "tables" / "log.json").read_text(encoding="utf-8") == "[]"
    finally:
        server.shutdown()
        serving.join()


def test_an_archive_that_is_not_the_pinned_bytes_is_refused_and_nothing_is_unpacked(tmp_path, published, monkeypatch):
    out, pin = published
    archive = out / pin["file"]
    data = bytearray(archive.read_bytes())
    data[len(data) // 2] ^= 1  # one bit of it
    archive.write_bytes(data)
    monkeypatch.setenv("RTB_ARTIFACTS", str(out))
    here = artifact(tmp_path / "cache" / "firmware" / "abc123")
    with pytest.raises(RuntimeError, match=f"pins {pin['bytes']} bytes and {pin['sha256']}: nothing was unpacked"):
        artifacts.get(here)
    assert not here.folder.exists() and list(here.folder.parent.iterdir()) == []


def test_what_cannot_be_fetched_is_built_only_where_nothing_is_configured_or_when_asked(tmp_path, published, monkeypatch):
    out, _ = published
    other = artifacts.Artifact("firmware/def456", tmp_path / "cache" / "def456", lambda: False, "its Dockerfile's stage",
                               lambda: built.append("def456"))  # this tree's key, which nobody published
    built: list[str] = []
    monkeypatch.setenv("RTB_ARTIFACTS", str(out))
    with pytest.raises(images.Missing, match=r"firmware/def456 is not on this machine.*`rtb setup --build`"):
        artifacts.get(other)
    assert built == []
    artifacts.get(other, build=True)  # `rtb setup --build`
    monkeypatch.setenv("RTB_BUILD", "1")
    artifacts.get(other)
    monkeypatch.delenv("RTB_BUILD")
    monkeypatch.delenv("RTB_ARTIFACTS")
    artifacts.get(other)  # nothing configured to fetch from: built here, as it always was
    assert built == ["def456"] * 3
    with pytest.raises(images.Missing, match="not on this machine to pack"):
        artifacts.pack(other, tmp_path / "out2")
