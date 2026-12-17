"""Pinned remote reference resolution (`gh:owner/repo@rev[:path]`, `hf:owner/repo@rev[:path]`, `https://...`, `.rtb`).

Downloads are cached content-addressed under `$RTB_CACHE/refs/`. Unpinned `gh:`/`hf:` refs without `@rev` are refused
to ensure reproducible benchmarks.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..exits import Refused
from .bundle import unpack_bundle

REMOTE_SCHEMES = ("gh:", "hf:", "https://", "http://")


@dataclass(frozen=True)
class ParsedRef:
    scheme: str
    url: str
    filename: str
    pinned_rev: str | None = None


def is_remote_ref(arg: str | Path) -> bool:
    return isinstance(arg, str) and arg.startswith(REMOTE_SCHEMES)


def is_bundle_path(arg: str | Path) -> bool:
    s = str(arg).strip()
    return s.lower().endswith(".rtb")


def parse_remote_ref(ref: str) -> ParsedRef:
    """Parse a pinned remote ref (`gh:`, `hf:`, `https://`, `http://`) into its fetch URL and filename."""
    if ref.startswith("gh:"):
        body = ref[3:]
        repo_rev, _, subpath = body.partition(":")
        subpath = subpath.lstrip("/") or "bench.yaml"
        if "@" not in repo_rev:
            raise Refused(f"remote ref {ref!r} must pin a revision (`gh:owner/repo@rev[:path]`)",
                          code="unpinned_ref")
        repo, _, rev = repo_rev.partition("@")
        if "/" not in repo or not rev:
            raise Refused(f"malformed GitHub ref {ref!r}; expected `gh:owner/repo@rev[:path]`",
                          code="bad_ref")
        url = f"https://raw.githubusercontent.com/{repo}/{rev}/{subpath}"
        return ParsedRef(scheme="gh", url=url, filename=Path(subpath).name, pinned_rev=rev)

    if ref.startswith("hf:"):
        body = ref[3:]
        repo_rev, _, subpath = body.partition(":")
        subpath = subpath.lstrip("/") or "bench.yaml"
        if "@" not in repo_rev:
            raise Refused(f"remote ref {ref!r} must pin a revision (`hf:owner/repo@rev[:path]`)",
                          code="unpinned_ref")
        repo, _, rev = repo_rev.partition("@")
        if "/" not in repo or not rev:
            raise Refused(f"malformed Hugging Face ref {ref!r}; expected `hf:owner/repo@rev[:path]`",
                          code="bad_ref")
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{subpath}"
        return ParsedRef(scheme="hf", url=url, filename=Path(subpath).name, pinned_rev=rev)

    if ref.startswith(("https://", "http://")):
        clean = ref.split("?", 1)[0].split("#", 1)[0]
        name = Path(clean).name or "bench.yaml"
        return ParsedRef(scheme=ref.split("://", 1)[0], url=ref, filename=name, pinned_rev=None)

    raise Refused(f"unsupported remote ref {ref!r}")


def _default_refs_cache() -> Path:
    base = Path(os.environ.get("RTB_CACHE") or (Path.home() / ".cache" / "rtb"))
    return base / "refs"


def _http_fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "RoboTaskBench"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.read()
    except OSError as e:
        raise Refused(f"failed to fetch {url}: {e}", code="fetch_failed") from None


def resolve_bench_source(
    source: str | Path,
    *,
    cache_dir: Path | None = None,
    fetcher: Callable[[str], bytes] | None = None,
) -> Path:
    """Resolve a local bench file, local `.rtb` bundle, or pinned remote ref (`gh:`, `hf:`, `https://`) into a local
    `bench.yaml` Path ready for `bench.load()`."""
    if is_remote_ref(source):
        parsed = parse_remote_ref(str(source))
        key = hashlib.sha256(parsed.url.encode("utf-8")).hexdigest()[:16]
        refs_root = (cache_dir / "refs") if cache_dir is not None else _default_refs_cache()
        dest = refs_root / key / parsed.filename
        if not dest.is_file():
            data = (fetcher or _http_fetch)(parsed.url)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        if is_bundle_path(dest):
            bcache = (cache_dir / "bundles") if cache_dir is not None else None
            return unpack_bundle(dest, cache_dir=bcache)
        return dest

    p = Path(source)
    if is_bundle_path(p):
        bcache = (cache_dir / "bundles") if cache_dir is not None else None
        return unpack_bundle(p, cache_dir=bcache)
    return p
