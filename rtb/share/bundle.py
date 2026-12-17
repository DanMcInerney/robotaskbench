"""Portable `.rtb` bundle export and verified unpack (`.tar.zst` when `zstd` is available, `.tar.gz` fallback).

A `.rtb` archive contains:
- `bundle.json`: bench metadata, RTB tree, and SHA-256 checksums for every bundled file.
- `bench.yaml`: self-contained bench file with external case/world/reference paths rewritten into `content/...`.
- `content/...`: every referenced external case YAML, custom world YAML, sibling `proof.json`, and reference script.

Unpacking verifies every file's SHA-256 hash against `bundle.json` and extracts into `$RTB_CACHE/bundles/<sha256[:16]>/`.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from ..core import compose, yamlfile
from ..core.pairs import file_of
from ..core.provenance import tree_fingerprint
from ..core.world import REPO, WORLDS_DIR
from ..exits import Refused

ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
GZIP_MAGIC = b"\x1f\x8b"
_SIDECAR_SUFFIXES = {
    "module": {".py"},
    "texture_file": {".png", ".jpg", ".jpeg", ".webp"},
    "hdri": {".hdr", ".exr"},
    "asset": {".glb", ".gltf", ".obj", ".stl"},
    "mesh_package": {".glb", ".gltf", ".obj", ".stl"},
}


def _default_cache_dir() -> Path:
    base = Path(os.environ.get("RTB_CACHE") or (Path.home() / ".cache" / "rtb"))
    return base / "bundles"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _resolve_external_file(ref: str, base_dir: Path | None) -> Path | None:
    """Return the local Path if `ref` points to an external file (not a chain string or built-in case id)."""
    if not isinstance(ref, str) or compose.is_chain(ref):
        return None
    if file_of(ref) is not None:
        return None
    cand = Path(ref)
    if not cand.is_absolute() and base_dir is not None:
        rel = (base_dir / cand).resolve()
        if rel.is_file():
            return rel
    if cand.is_file():
        return cand.resolve()
    repo_cand = (REPO / cand).resolve()
    if repo_cand.is_file():
        return repo_cand
    return None


def _bundle_sidecar(entry: dict, field: str, base: Path, target: str, staged: dict[str, bytes]) -> None:
    """Copy a declared local input, keeping catalog IDs intact and each file under its owning YAML's folder."""
    value = entry.get(field)
    if not isinstance(value, str) or not value:
        return
    ref = Path(value)
    path = base / ref
    if ".." in ref.parts or not _is_inside(path, base) or path.resolve() == base.resolve():
        raise Refused(f"dependency {value!r} escapes its package or names the entire package")
    if not path.exists():
        if "/" in value or field in ("module", "texture_file") or ref.suffix.lower() in _SIDECAR_SUFFIXES[field]:
            raise Refused(f"missing dependency {value!r}")
        return  # e.g. a Poly Haven model name

    # Namespace each dependency to keep equal filenames from separate cases distinct.
    rel = Path("refs" if field == "module" else "assets") / str(len(staged)) / path.name
    if path.is_dir():
        # An imported object package has a fixed set of model files. Never collect a directory recursively.
        files = [path / name for name in ("mesh.obj", "mesh.glb", "mesh.gltf", "model.xml", "object.yaml")
                 if (path / name).is_file()]
        if field not in ("mesh_package", "asset") or not any(f.name != "object.yaml" for f in files):
            raise Refused(f"dependency {value!r} is not an imported object package")
        for f in files:
            if not _is_inside(f, path):
                raise Refused(f"dependency {f.name!r} escapes its object package")
            staged[f"{target}/{rel}/{f.name}"] = f.read_bytes()
    else:
        if not path.is_file() or path.suffix.lower() not in _SIDECAR_SUFFIXES[field]:
            raise Refused(f"dependency {value!r} is not a supported {field} file")
        staged[f"{target}/{rel}"] = path.read_bytes()
    entry[field] = rel.as_posix()


def _bundle_world_if_external(case_data: dict[str, Any], case_path: Path, staged: dict[str, bytes]) -> None:
    """If a case references an external world YAML file (not a built-in world name), bundle it and rewrite path."""
    w = case_data.get("world")
    if not isinstance(w, str):
        return
    wpath = Path(w)
    if ".." in wpath.parts:
        raise Refused(f"world dependency {w!r} uses parent traversal")
    if (WORLDS_DIR / f"{w}.yaml").is_file():
        return
    if not wpath.is_absolute():
        cand = case_path.parent / wpath
        if cand.is_file():
            if not _is_inside(cand, case_path.parent):
                raise Refused(f"world dependency {w!r} escapes its package")
            wpath = cand
        elif (REPO / wpath).is_file() and _is_inside(REPO / wpath, REPO):
            wpath = REPO / wpath
        else:
            raise Refused(f"missing world dependency {w!r}")
    if not wpath.is_file():
        return
    if not _is_inside(wpath, wpath.parent):
        raise Refused(f"world dependency {w!r} escapes its package")
    world = yamlfile.load(wpath)
    place = world.get("place") or {}
    before = len(staged)
    _bundle_sidecar(place, "hdri", wpath.parent, "content/worlds", staged)
    for prop in place.get("props") or []:
        for field in ("texture_file", "mesh_package", "asset"):
            _bundle_sidecar(prop, field, wpath.parent, "content/worlds", staged)
    data = wpath.read_bytes() if len(staged) == before else yaml.safe_dump(world, sort_keys=False).encode()
    dest = f"content/worlds/{wpath.name}"
    idx = 1
    while dest in staged and staged[dest] != data:
        dest = f"content/worlds/{wpath.stem}_{idx}{wpath.suffix}"
        idx += 1
    staged[dest] = data
    case_data["world"] = Path(dest).relative_to("content").as_posix()


def _bundle_case_sidecars(case: dict, base: Path, staged: dict[str, bytes]) -> None:
    for obj in case.get("objects") or []:
        for field in ("asset", "mesh_package"):
            _bundle_sidecar(obj, field, base, "content", staged)
    for task in (case, *(case.get("tasks") or [])):
        ref = task.get("reference") if isinstance(task, dict) else None
        if isinstance(ref, dict) and ref.get("kind") == "python":
            _bundle_sidecar(ref, "module", base, "content", staged)
    if isinstance(case.get("arena"), dict):
        _bundle_sidecar(case["arena"], "module", base, "content", staged)


def _bundle_robot_dir(robot_ref: str, base_dir: Path | None, staged: dict[str, bytes], bundled_robots: dict[Path, str]) -> str | None:
    """If `robot_ref` points to an imported robot package folder (`traits.yaml`), bundle all files under `content/robots/`."""
    if not isinstance(robot_ref, str):
        return None
    cand = Path(robot_ref)
    if ".." in cand.parts:
        raise Refused(f"robot dependency {robot_ref!r} uses parent traversal")
    if not cand.is_absolute() and base_dir is not None:
        rel = (base_dir / cand).resolve()
        if (rel / "traits.yaml").is_file():
            if not _is_inside(rel, base_dir) or rel == base_dir.resolve():
                raise Refused(f"robot dependency {robot_ref!r} escapes its package or names the entire package")
            cand = rel
    if not (cand.is_dir() and (cand / "traits.yaml").is_file()):
        from ..core.categories import _imported_robot_dir

        resolved = _imported_robot_dir(robot_ref)
        if resolved is None:
            return None
        cand = resolved
    pkg_dir = cand.resolve()
    if pkg_dir not in bundled_robots:
        slug = pkg_dir.name
        dest_root = f"content/robots/{slug}"
        idx = 1
        while any(k.startswith(dest_root + "/") for k in staged):
            dest_root = f"content/robots/{slug}_{idx}"
            idx += 1
        for f in sorted(pkg_dir.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                if not _is_inside(f, pkg_dir):
                    raise Refused(f"dependency {f.name!r} escapes its robot package")
                rel_f = f.relative_to(pkg_dir).as_posix()
                staged[f"{dest_root}/{rel_f}"] = f.read_bytes()
        bundled_robots[pkg_dir] = dest_root
    return bundled_robots[pkg_dir]


def _bundle_robots_in_case(
    case_data: dict[str, Any],
    case_path: Path,
    staged: dict[str, bytes],
    bundled_robots: dict[Path, str],
) -> None:
    def _rewrite(entry: Any) -> None:
        if isinstance(entry, dict) and isinstance(entry.get("name"), str):
            dest_root = _bundle_robot_dir(entry["name"], case_path.parent, staged, bundled_robots)
            if dest_root is not None:
                entry["name"] = Path(dest_root).relative_to("content").as_posix()

    _rewrite(case_data.get("robot"))
    if isinstance(case_data.get("robots"), list):
        for r in case_data["robots"]:
            _rewrite(r)


def _pack_tar(files: dict[str, bytes]) -> bytes:
    """Create a deterministic tar byte stream (sorted paths, zeroed mtime/uid/gid)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for rel in sorted(files):
            payload = files[rel]
            info = tarfile.TarInfo(name=rel)
            info.size = len(payload)
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


def _compress_archive(tar_bytes: bytes) -> tuple[bytes, str]:
    """Compress tar bytes with zstd if available, else gzip."""
    zstd_bin = shutil.which("zstd")
    if zstd_bin:
        proc = subprocess.run([zstd_bin, "-q", "-3", "-c"], input=tar_bytes, capture_output=True)
        if proc.returncode == 0 and proc.stdout.startswith(ZSTD_MAGIC):
            return proc.stdout, "zstd"
    import gzip

    return gzip.compress(tar_bytes, compresslevel=6, mtime=0), "gzip"


def _decompress_archive(raw: bytes) -> bytes:
    """Decompress `.rtb` bytes auto-detecting zstd, gzip, or uncompressed tar."""
    if raw.startswith(ZSTD_MAGIC):
        zstd_bin = shutil.which("zstd")
        if not zstd_bin:
            raise Refused("cannot unpack zstd-compressed .rtb bundle: `zstd` binary not found in PATH")
        proc = subprocess.run([zstd_bin, "-d", "-q", "-c"], input=raw, capture_output=True)
        if proc.returncode != 0:
            raise Refused(f"failed to decompress .rtb bundle: {proc.stderr.decode('utf-8', errors='replace').strip()}")
        return proc.stdout
    if raw.startswith(GZIP_MAGIC):
        import gzip

        return gzip.decompress(raw)
    return raw


def export_bundle(
    bench_or_path: str | Path | dict[str, Any],
    out_path: str | Path,
    *,
    offline: bool = False,
) -> dict[str, Any]:
    """Export a bench YAML (or bench dict) and all referenced external cases/worlds/proofs into a `.rtb` bundle."""
    from ..bench import bench as B

    base_dir: Path | None = None
    if isinstance(bench_or_path, (str, Path)):
        src = Path(bench_or_path).resolve()
        loaded = B.load(src)
        raw_bench = copy.deepcopy(yamlfile.load(src))
        base_dir = src.parent
    elif isinstance(bench_or_path, dict):
        loaded = B.of(bench_or_path)
        raw_bench = copy.deepcopy(bench_or_path)
    else:
        loaded = bench_or_path
        raw_bench = loaded.model_dump(mode="json", exclude_none=True)
        base_dir = Path(loaded.path).resolve().parent if loaded.path else None

    # Validate bench trials before exporting
    B.plan(loaded)

    staged: dict[str, bytes] = {}
    bundled_cases: dict[Path, str] = {}
    bundled_robots: dict[Path, str] = {}

    if isinstance(raw_bench.get("robots"), list):
        new_robots = []
        for r in raw_bench["robots"]:
            dest_root = _bundle_robot_dir(r, base_dir, staged, bundled_robots) if isinstance(r, str) else None
            new_robots.append(f"./{dest_root}" if dest_root else r)
        raw_bench["robots"] = new_robots

    trials = raw_bench.get("trials") or []
    for entry in trials:
        if not isinstance(entry, dict):
            continue
        if isinstance(entry.get("robots"), list):
            new_er = []
            for r in entry["robots"]:
                dest_root = _bundle_robot_dir(r, base_dir, staged, bundled_robots) if isinstance(r, str) else None
                new_er.append(f"./{dest_root}" if dest_root else r)
            entry["robots"] = new_er
        for key in ("case", "match"):
            val = entry.get(key)
            if not isinstance(val, str):
                continue
            ext = _resolve_external_file(val, base_dir)
            if ext is None:
                continue
            if ext not in bundled_cases:
                case_raw = yamlfile.load(ext)
                if isinstance(case_raw, dict):
                    case_copy = copy.deepcopy(case_raw)
                    _bundle_world_if_external(case_copy, ext, staged)
                    _bundle_case_sidecars(case_copy, ext.parent, staged)
                    _bundle_robots_in_case(case_copy, ext, staged, bundled_robots)
                    case_bytes = yaml.safe_dump(case_copy, sort_keys=False).encode("utf-8")
                else:
                    case_bytes = ext.read_bytes()
                # CaseArg stages only dependencies under the case's parent. Keep worlds, robots
                # and references within that boundary when a bundle is unpacked.
                dest = f"content/{ext.name}"
                idx = 1
                while dest in staged and staged[dest] != case_bytes:
                    dest = f"content/{ext.stem}_{idx}{ext.suffix}"
                    idx += 1
                staged[dest] = case_bytes
                bundled_cases[ext] = dest
                # Also bundle matching sibling proof.json if present
                for proof_cand in (ext.with_suffix(".proof.json"), ext.parent / "proof.json"):
                    if proof_cand.is_file():
                        if not _is_inside(proof_cand, ext.parent):
                            raise Refused(f"dependency {proof_cand.name!r} escapes its case package")
                        proof_dest = Path(dest).with_suffix(".proof.json").as_posix()
                        staged[proof_dest] = proof_cand.read_bytes()
                        break
            entry[key] = f"./{bundled_cases[ext]}"

    bench_bytes = yaml.safe_dump(raw_bench, sort_keys=False).encode("utf-8")
    staged["bench.yaml"] = bench_bytes

    manifest = {
        "name": loaded.name,
        "bench_hash": loaded.hash,
        "rtb_tree": tree_fingerprint(),
        "offline": bool(offline),
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": {rel: _sha256_bytes(data) for rel, data in sorted(staged.items())},
    }
    staged["bundle.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")

    tar_bytes = _pack_tar(staged)
    archive_bytes, compression = _compress_archive(tar_bytes)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(archive_bytes)

    return {
        "ok": True,
        "bundle": str(out),
        "name": loaded.name,
        "bench_hash": loaded.hash,
        "sha256": _sha256_bytes(archive_bytes),
        "compression": compression,
        "size_bytes": len(archive_bytes),
        "files": sorted(staged),
    }


def unpack_bundle(rtb_path: str | Path, *, cache_dir: Path | None = None) -> Path:
    """Verify and unpack a `.rtb` archive into a content-addressed cache directory, returning `bench.yaml`."""
    src = Path(rtb_path)
    if not src.is_file():
        raise Refused(f"no .rtb bundle file at {src}")

    raw = src.read_bytes()
    digest = _sha256_bytes(raw)[:16]
    root = (cache_dir or _default_cache_dir()) / digest
    bench_path = root / "bench.yaml"
    manifest_path = root / "bundle.json"

    # Reuse already verified cache if intact
    if bench_path.is_file() and manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if all(
                (root / rel).is_file() and _sha256_file(root / rel) == expected
                for rel, expected in (manifest.get("files") or {}).items()
            ):
                return bench_path
        except (OSError, json.JSONDecodeError):
            pass

    tar_bytes = _decompress_archive(raw)
    tmp_root = root.parent / f".tmp-{digest}-{os.getpid()}"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    try:
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                target = (tmp_root / member.name).resolve()
                if not _is_inside(target, tmp_root):
                    raise Refused(f".rtb bundle contains unsafe path {member.name!r}")
                target.parent.mkdir(parents=True, exist_ok=True)
                extracted = tf.extractfile(member)
                if extracted is not None:
                    target.write_bytes(extracted.read())

        mfile = tmp_root / "bundle.json"
        if not mfile.is_file():
            raise Refused(f".rtb bundle {src} is missing bundle.json manifest")
        manifest = json.loads(mfile.read_text(encoding="utf-8"))
        files = manifest.get("files")
        if not isinstance(files, dict) or "bench.yaml" not in files:
            raise Refused(f".rtb bundle {src}: malformed bundle.json (missing bench.yaml entry)")
        for rel, expected in files.items():
            fpath = (tmp_root / rel).resolve()
            if not _is_inside(fpath, tmp_root) or not fpath.is_file():
                raise Refused(f".rtb bundle {src}: missing bundled file {rel!r}")
            actual = _sha256_file(fpath)
            if actual != expected:
                raise Refused(f".rtb bundle {src}: checksum mismatch for {rel!r} (expected {expected[:12]}, got {actual[:12]})")

        if root.exists():
            shutil.rmtree(root)
        tmp_root.rename(root)
        return root / "bench.yaml"
    except Exception:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)
        raise
