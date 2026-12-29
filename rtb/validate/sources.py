"""Where the recordings come from, each pinned by its sha256. `--fetch` puts them in the cache's `validate/`, never
under `assets/cache`, which the world image copies whole. Each source's licence says whether an extract may be
committed."""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from ..core.paths import cache_root
from ..core import cachefile

AGENT = {"User-Agent": "rtb-validate"}
CHUNK = 1 << 20


class Missing(RuntimeError):
    """A source's recordings are not in the cache, or don't match their pin."""


@dataclass(frozen=True)
class Source:
    name: str  # as the tables' `source` column names it
    url: str
    size: int  # bytes
    pin: str  # sha256
    licence: str
    file: str  # its name in the cache


# Duclusaud, Passault, Padois and Ly, ICRA 2025; the logs are linked from https://bam.readthedocs.io.
_BAM_URL = "https://huggingface.co/buckets/Gregwar/bam_data/resolve/{}?download=true"
BAM_XL330 = Source("bam-xl330", _BAM_URL.format("xl330_raw.zip"), 7_076_946,
                   "d308d126585235264cd4045b4702e35992fe36a9bb6b4a280987ba6ae5f09546",
                   "none stated (BAM's code is Apache-2.0; its logs carry no licence)",
                   "xl330_raw.zip")
BAM_STS3215 = Source("bam-sts3215", _BAM_URL.format("feetech_sts3215_raw.zip"), 5_097_654,
                     "1410a376d2b9bf3ce708e412c1816efbf269a5b1c01695c00c005bb4a0937bde",
                     "none stated (BAM's code is Apache-2.0; its logs carry no licence)",
                     "feetech_sts3215_raw.zip")


def path_of(source: Source) -> Path:
    return cache_root() / "validate" / source.file


def _sha(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def there(source: Source) -> bool:
    return path_of(source).is_file() and _sha(path_of(source)) == source.pin


def need(source: Source) -> Path:
    if not there(source):
        raise Missing(f"{source.name}'s recordings are not at {path_of(source)}, or do not match their pin: "
                      "`rtb dev validate --fetch` downloads them")
    return path_of(source)


def fetch(source: Source) -> Path:
    """Checked against its pin before it is moved into place."""
    if there(source):
        return path_of(source)
    where = path_of(source)
    where.parent.mkdir(parents=True, exist_ok=True)
    part = cachefile.temp_for(where)
    try:
        got = 0
        with urllib.request.urlopen(urllib.request.Request(source.url, headers=AGENT), timeout=60) as r, \
                open(part, "wb") as f:
            while chunk := r.read(CHUNK):
                got += len(chunk)
                if got > source.size:
                    raise RuntimeError(f"{source.url}: over the {source.size:,} bytes pinned: stopped")
                f.write(chunk)
        if (sha := _sha(part)) != source.pin:
            raise RuntimeError(f"{source.url}: sha256 {sha}, not the pinned {source.pin}: not kept")
        cachefile.publish(part, where)
        return where
    finally:
        part.unlink(missing_ok=True)
