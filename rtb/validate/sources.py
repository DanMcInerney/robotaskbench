"""Where `rtb dev validate`'s recordings come from, pinned by what they hold, and how `rtb dev validate --fetch` gets them.

The recordings go under the cache (`RTB_CACHE`, default `~/.cache/rtb`), in `validate/<folder>/`; never under
`assets/cache`, which the world image copies whole. A source is pinned by its contents, not by its download: GitHub
makes a commit's archive afresh on each request, and its bytes may differ while the files in it do not. An archive's
pin is the sha256 of the text made of one line "<sha256>  <name>\\n" for each file kept, sorted by name; a download
kept whole (BAM's zip archives, read as they are) is pinned by its own sha256.

The fetch streams the download to a file of its own in the cache, keeps only the files the source names, under their
base names (never a path from the archive, and nothing is extracted whole), checks them against the pin, and only then
moves them into place, an archive's with `SOURCE.json` written last: a folder without it is not a source. Each use
checks the pin again (about a second for NanoBench's 280 MB).

Whether an extract of a source may be committed (validate/extract/) is its licence's, as read on 29 November 2026.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tarfile
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..core.paths import cache_root
from ..core import cachefile

AGENT = {"User-Agent": "rtb-validate"}
CHUNK = 1 << 20
SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")  # a kept file's name: no folder, no dot first
MARK = "SOURCE.json"
NANOBENCH_COMMIT = "934a1ab92c458cad99c9278a5cb63bf68af6e56c"


class Missing(RuntimeError):
    """A source's recordings are not in the cache, or no longer match their pin."""


@dataclass(frozen=True)
class Source:
    name: str  # as the tables' `source` column names it
    folder: str  # under the cache's validate/
    url: str
    size: int  # bytes of the download on 29 November 2026 (an archive's may change; its contents may not)
    pin: str  # the module's text
    licence: str
    cite: str
    commit: bool  # whether its licence lets an extract of it be committed, with the licence beside it
    keep: tuple[str, ...] = ()  # an archive's: patterns of the member names kept, the group the name to keep it under
    file: str = ""  # a download kept whole: its name in the folder


NANOBENCH = Source(
    "nanobench", "nanobench", f"https://codeload.github.com/syediu/nanobench/tar.gz/{NANOBENCH_COMMIT}", 139_857_671,
    "9ae6693e4ce6599ce1a89a444e8f5df025e3ef095f8cec2112b322ccb6bf87dd",
    "BSD-3-Clause, Copyright (c) 2026, Syed Izzat Ullah and Jose Baca",
    "Ullah and Baca, NanoBench: A Multi-Task Benchmark Dataset for Nano-Quadrotor System Identification, Control, and "
    f"State Estimation, arXiv 2603.09908 (2026); https://github.com/syediu/nanobench at {NANOBENCH_COMMIT[:7]}",
    True, (rf"nanobench-{NANOBENCH_COMMIT}/datasets/dataset/([^/]+\.csv)", rf"nanobench-{NANOBENCH_COMMIT}/(LICENSE)"))
_BAM_CITE = ("Duclusaud, Passault, Padois and Ly, Extended Friction Models for the Physics Simulation of Servo "
             "Actuators, ICRA 2025; logs linked from https://bam.readthedocs.io, bucket Gregwar/bam_data")
_BAM_URL = "https://huggingface.co/buckets/Gregwar/bam_data/resolve/{}?download=true"
BAM_XL330 = Source("bam-xl330", "bam", _BAM_URL.format("xl330_raw.zip"), 7_076_946,
                   "d308d126585235264cd4045b4702e35992fe36a9bb6b4a280987ba6ae5f09546",
                   "none stated (BAM's code is Apache-2.0; its logs carry no licence)", _BAM_CITE, False,
                   file="xl330_raw.zip")
BAM_STS3215 = Source("bam-sts3215", "bam", _BAM_URL.format("feetech_sts3215_raw.zip"), 5_097_654,
                     "1410a376d2b9bf3ce708e412c1816efbf269a5b1c01695c00c005bb4a0937bde",
                     "none stated (BAM's code is Apache-2.0; its logs carry no licence)", _BAM_CITE, False,
                     file="feetech_sts3215_raw.zip")
SOURCES = (NANOBENCH, BAM_XL330, BAM_STS3215)


def folder_of(source: Source) -> Path:
    return cache_root() / "validate" / source.folder


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def digest(folder: Path) -> str:
    """The pin of the files in `folder` (the module's text): every file in it but SOURCE.json."""
    lines = [f"{_sha(p)}  {p.name}\n" for p in sorted(folder.iterdir(), key=lambda p: p.name)
             if p.is_file() and p.name != MARK]
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def there(source: Source) -> bool:
    """Whether the source is in the cache and matches its pin."""
    where = folder_of(source)
    if source.keep:
        return (where / MARK).is_file() and digest(where) == source.pin
    return (where / source.file).is_file() and _sha(where / source.file) == source.pin


def need(source: Source) -> Path:
    """The source's recordings in the cache (an archive's folder, or the file kept whole), checked; Missing if they
    are not there or do not match the pin."""
    if not there(source):
        raise Missing(f"{source.name}'s recordings are not in {folder_of(source)}, or do not match their pin: "
                      "`rtb dev validate --fetch` downloads them")
    return folder_of(source) if source.keep else folder_of(source) / source.file


def _download(source: Source, dest: Path, progress=None) -> None:
    """The source's download, streamed to `dest`; stopped past twice the size it had when pinned."""
    got = 0
    with urllib.request.urlopen(urllib.request.Request(source.url, headers=AGENT), timeout=60) as r, \
            open(dest, "wb") as f:
        while chunk := r.read(CHUNK):
            got += len(chunk)
            if got > 2 * source.size:
                raise RuntimeError(f"{source.url}: over {2 * source.size:,} bytes, twice the {source.size:,} pinned: "
                                   "stopped")
            f.write(chunk)
            if progress:
                progress(source, got)


def unpack(source: Source, archive: Path, into: Path) -> int:
    """The files `source` keeps from its archive (gzip'd tar), each written into `into` under its base name; how
    many."""
    n = 0
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            for pattern in source.keep:
                hit = re.fullmatch(pattern, member.name)
                if hit and SAFE.fullmatch(hit.group(1)):
                    (into / hit.group(1)).write_bytes(tar.extractfile(member).read())
                    n += 1
                    break
    return n


def fetch(source: Source, progress=None) -> Path:
    """The source in the cache: downloaded, the files it keeps checked against the pin, then moved into place; left as
    it is if it is there already."""
    if there(source):
        return need(source)
    where = folder_of(source)
    where.parent.mkdir(parents=True, exist_ok=True)
    part = cachefile.temp_for(where.parent / f"{source.name}.download")
    stage = cachefile.temp_for(where, ".stage")
    try:
        _download(source, part, progress)
        if not source.keep:
            got = _sha(part)
            if got != source.pin:
                raise RuntimeError(f"{source.url}: sha256 {got}, not the pinned {source.pin}: not kept")
            where.mkdir(exist_ok=True)
            cachefile.publish(part, where / source.file)
            return need(source)
        stage.mkdir()
        kept = unpack(source, part, stage)
        got = digest(stage)
        if got != source.pin:
            raise RuntimeError(f"{source.url}: the {kept} files kept from it have the digest {got}, not the pinned "
                               f"{source.pin}: not kept")
        (stage / MARK).write_text(json.dumps({
            "source": source.name, "url": source.url, "pin": source.pin, "files": kept, "licence": source.licence,
            "cite": source.cite, "fetched": datetime.now(timezone.utc).date().isoformat()}, indent=1) + "\n",
            encoding="utf-8")
        if where.exists():  # an earlier fetch's that no longer matches, or one that stopped half way
            shutil.rmtree(where)
        stage.rename(where)
        return need(source)
    finally:
        part.unlink(missing_ok=True)
        if stage.exists():
            shutil.rmtree(stage)
