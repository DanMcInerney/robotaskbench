"""Portable sharing for RoboTaskBench: `.rtb` bundles, `bench.lock` freeze, and pinned remote refs (`gh:`, `hf:`, `https://`)."""

from .bundle import export_bundle, unpack_bundle
from .freeze import freeze_bench, verify_lock
from .refs import ParsedRef, is_bundle_path, is_remote_ref, parse_remote_ref, resolve_bench_source

__all__ = [
    "ParsedRef",
    "export_bundle",
    "freeze_bench",
    "is_bundle_path",
    "is_remote_ref",
    "parse_remote_ref",
    "resolve_bench_source",
    "unpack_bundle",
    "verify_lock",
]
