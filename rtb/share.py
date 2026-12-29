"""`.rtb`: a bench or case file and every file of its author's that it names, in one zip. RTB's own cases, worlds and robots are
not in it; `bundle.json` says of which RTB it was made.

A bench can also be named where it lies on the web: `gh:owner/repo@rev[:path]`, `hf:owner/repo@rev[:path]` or an
`https://` address. It is fetched once, so the revision is required.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from .core import yamlfile
from .core.case_arg import CaseArg, in_image
from .core.compose import is_chain
from .core.pairs import file_of
from .core.paths import cache_dir
from .core.provenance import tree_fingerprint
from .core.world import REPO
from .exits import Refused

SITES = {"gh": "https://raw.githubusercontent.com/{repo}/{rev}/{path}", "hf": "https://huggingface.co/{repo}/resolve/{rev}/{path}"}


def _add(archive: zipfile.ZipFile, name: str, data: bytes) -> None:
    archive.writestr(zipfile.ZipInfo(name), data, zipfile.ZIP_DEFLATED)  # no date: the same files make the same bundle


def export_bundle(bench_file: str | Path, out: str | Path) -> dict[str, Any]:
    from .bench import bench as B

    source = Path(os.path.abspath(bench_file))
    loaded = B.load(source)
    B.plan(loaded)  # refuses what can't be played here
    files, body = {source}, yamlfile.load(source)

    def take(case: CaseArg) -> None:
        files.update(case.package()[1].values(), (p for p in proofs(case.source) if p.is_file()))

    if "trials" not in body:  # a case on its own
        take(CaseArg.of(source))
    for entry in (body, *body["trials"]) if "trials" in body else ():
        for robot in entry.get("robots") or ():
            if (package := source.parent / robot / "traits.yaml").is_file():
                files.add(Path(os.path.normpath(package.parent)))
        named = entry.get("case") or entry.get("match")
        if not named or is_chain(named):
            continue
        absolute, listed = Path(named).is_absolute(), file_of(named)
        file = listed or REPO / named
        if not absolute and in_image(file) and file.is_file():
            continue  # RTB's own
        if absolute or listed:
            raise Refused(f"{source.name}: name {named} by its file from the bench file's folder, ./like/this")
        take(CaseArg.of(Path(named), base=source.parent))
    root = Path(os.path.commonpath([f.parent for f in files]))
    inside = {f.relative_to(root).as_posix(): f for top in sorted(files) for f in (sorted(top.rglob("*")) if top.is_dir() else [top])
              if f.is_file() and "__pycache__" not in f.parts}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w") as archive:
        _add(archive, "bundle.json", json.dumps({"bench": source.relative_to(root).as_posix(), "rtb_tree": tree_fingerprint()}).encode())
        for name, file in inside.items():
            _add(archive, name, file.read_bytes())
    return {"ok": True, "bundle": str(out), "name": loaded.name, "size_bytes": out.stat().st_size,
            "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "files": sorted(inside)}


def proofs(case: Path) -> tuple[Path, Path]:
    return case.with_suffix(".proof.json"), case.parent / "proof.json"


def unpack_bundle(bundle: str | Path) -> Path:
    """The bench file of a bundle, unpacked in RTB's cache under the bundle's hash."""
    bundle = Path(bundle)
    try:
        home = cache_dir("bundles") / hashlib.sha256(bundle.read_bytes()).hexdigest()[:16]
        with zipfile.ZipFile(bundle) as archive:
            bench = json.loads(archive.read("bundle.json"))["bench"]
            if not home.is_dir():
                home.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=home.parent) as part:
                    archive.extractall(whole := Path(part) / "whole")
                    whole.rename(home)
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as e:
        raise Refused(f"{bundle} is no whole .rtb bundle: {e}") from None
    return home / bench


def is_shared(name: object) -> bool:
    return str(name).startswith(("gh:", "hf:", "https://", "http://")) or str(name).lower().endswith(".rtb")


def address(name: str) -> str:
    site, _, rest = name.partition(":")
    if site not in SITES:
        return name
    named = re.fullmatch(r"([^@:]+/[^@:]+)@([^:]+)(?::/*(.+))?", rest)
    if named is None:
        raise Refused(f"{name}: say which repository, revision and file, as {site}:owner/repo@revision:bench.yaml", code="unpinned_ref")
    return SITES[site].format(repo=named[1], rev=named[2], path=named[3] or "bench.yaml")


def fetched(name: str) -> Path:
    path = Path(name)
    if "://" in name or name.startswith(tuple(f"{site}:" for site in SITES)):
        url = address(name)
        path = cache_dir("refs") / hashlib.sha256(url.encode()).hexdigest()[:16] / (Path(url.partition("?")[0]).name or "bench.yaml")
        if not path.is_file():
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "RoboTaskBench"}), timeout=30) as answer:
                    data = answer.read()
            except OSError as e:
                raise Refused(f"{url} doesn't answer: {e}", code="fetch_failed") from None
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    return unpack_bundle(path) if path.suffix.lower() == ".rtb" else path
