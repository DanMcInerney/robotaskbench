"""Interactive Studio server & Rerun `.rrd` / Foxglove `.mcap` exporters (`rtb studio`).

- `export_rerun(trial_dir, out_rrd)`: packs poses, contact force vectors, STL margin waveforms, decoded wire
  traffic, and solver transcript into a Rerun `.rrd` recording.
- `export_mcap(trial_dir, out_mcap)`: writes Foxglove `.mcap` via `mcap.write_mcap` (falling back to structured
  JSON only when `NoMcap` reports missing poses/senses).
- `build_studio_html(bundle, compare_bundle=None)`: fills `studio_page.html` (zero CDN, HTML-escaped title).
- `StudioServer`: localhost `ThreadingHTTPServer` with explicit `StudioPhase(IDLE, SERVING, CLOSED)` lifecycle.
"""

from __future__ import annotations

import enum
import gzip
import html
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ..exits import Refused
from ..moves import no_move
from .autopsy import autopsy
from .capture import read_physics_dump
from .mcap import NoMcap, write_mcap
from .reader import TrialRecord, read_jsonl

_PAGE_TEMPLATE = (Path(__file__).resolve().parent / "studio_page.html").read_text(encoding="utf-8")


class StudioPhase(enum.Enum):
    IDLE = "idle"
    SERVING = "serving"
    CLOSED = "closed"


_STUDIO_NEXT: dict[StudioPhase, frozenset[StudioPhase]] = {
    StudioPhase.IDLE: frozenset({StudioPhase.SERVING, StudioPhase.CLOSED}),
    StudioPhase.SERVING: frozenset({StudioPhase.CLOSED}),
    StudioPhase.CLOSED: frozenset(),
}


def _extract_scene_summary(world_dir: Path) -> dict[str, Any]:
    """Extract lightweight 3D regions, goal markers, and architectural boxes from `scene.json` for 3D Studio."""
    scene_file = world_dir / "scene.json"
    if not scene_file.is_file():
        return {}
    try:
        raw = json.loads(scene_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    out: dict[str, Any] = {}
    goals = set(raw.get("goal_regions") or [])
    if goals:
        out["goal_regions"] = sorted(str(g) for g in goals)

    regs: dict[str, dict[str, Any]] = {}
    world = raw.get("world") if isinstance(raw.get("world"), dict) else raw
    if isinstance(world.get("regions"), dict):
        for k, v in list(world["regions"].items())[:40]:
            if isinstance(v, dict) and "min" in v and "max" in v:
                regs[k] = {
                    "min": [round(float(x), 3) for x in v["min"][:2]],
                    "max": [round(float(x), 3) for x in v["max"][:2]],
                    "goal": k in goals,
                }
    if not regs:
        wname = (raw.get("case") or {}).get("world") if isinstance(raw.get("case"), dict) else None
        if isinstance(wname, str) and wname:
            try:
                from ..core.world import WorldMap

                w = WorldMap.load(wname)
                for k, reg in list(getattr(w, "regions", {}).items())[:40]:
                    if hasattr(reg, "min") and hasattr(reg, "max"):
                        regs[k] = {
                            "min": [round(float(reg.min[0]), 3), round(float(reg.min[1]), 3)],
                            "max": [round(float(reg.max[0]), 3), round(float(reg.max[1]), 3)],
                            "goal": k in goals,
                        }
            except Exception:
                pass
    if regs:
        out["regions"] = regs

    if isinstance(world.get("spots"), dict):
        out["spots"] = {
            k: [round(float(x), 3) for x in v[:3]]
            for k, v in list(world["spots"].items())[:30]
            if isinstance(v, list)
        }

    plan = raw.get("plan")
    if isinstance(plan, dict) and isinstance(plan.get("boxes"), list):
        colours = plan.get("colours") or []
        scored_boxes: list[tuple[float, dict[str, Any]]] = []
        for b in plan["boxes"]:
            if not (isinstance(b, list) and len(b) >= 7):
                continue
            cx, cy, hx, hy, yaw, zlo, zhi = [float(x) for x in b[:7]]
            h = max(0.02, zhi - zlo)
            vol = (2 * hx) * (2 * hy) * h
            ci = int(b[7]) if len(b) > 7 else 0
            col = colours[ci] if 0 <= ci < len(colours) else "#64748b"
            scored_boxes.append((
                vol,
                {
                    "c": [round(cx, 3), round(cy, 3)],
                    "h": [round(hx, 3), round(hy, 3)],
                    "yaw": round(yaw, 4),
                    "z": [round(zlo, 3), round(zhi, 3)],
                    "col": col,
                },
            ))
        scored_boxes.sort(key=lambda pair: pair[0], reverse=True)
        if scored_boxes:
            out["boxes"] = [item for _, item in scored_boxes[:220]]
    elif isinstance(raw.get("geoms"), list):
        boxes = []
        for g in raw["geoms"][:120]:
            if isinstance(g, dict) and "pos" in g and "size" in g:
                p, sz = g["pos"], g["size"]
                boxes.append({
                    "c": [round(float(p[0]), 3), round(float(p[1]), 3)],
                    "h": [round(float(sz[0]), 3), round(float(sz[1]), 3)],
                    "yaw": 0.0,
                    "z": [round(float(p[2]) - float(sz[2]), 3), round(float(p[2]) + float(sz[2]), 3)],
                    "col": "#64748b",
                })
        if boxes:
            out["boxes"] = boxes
    return out


def _sample(rows: list[dict], limit: int) -> list[dict]:
    """Keep both ends and task, predicate and contact transitions, then sample the rest uniformly."""
    if len(rows) <= limit:
        return rows
    changes = {0, len(rows) - 1}
    last = None
    for i, row in enumerate(rows):
        rho = row.get("rho")
        contacts = frozenset((c.get("g1"), c.get("g2")) for c in row.get("contacts") or () if isinstance(c, dict))
        state = (row.get("task"), rho >= 0 if isinstance(rho, (float, int)) else None, contacts)
        if i and state != last:
            changes.update((i - 1, i))
        last = state
    if len(changes) >= limit:
        indices = sorted(changes)
        return [rows[indices[i * (len(indices) - 1) // (limit - 1)]] for i in range(limit)]
    rest = [i for i in range(len(rows)) if i not in changes]
    count = limit - len(changes)
    changes.update(rest[(2 * i + 1) * len(rest) // (2 * count)] for i in range(count))
    return [rows[i] for i in sorted(changes)]


def collect_studio_bundle(trial_dir: str | Path) -> dict[str, Any]:
    """Gather synchronized autopsy, partial score breakdown, 3D scene summary, STL margins, contacts, wire & trace."""
    root = Path(trial_dir).resolve()
    if not root.is_dir():
        raise Refused(f"no trial folder at {root}")
    rec = TrialRecord.load(root)
    world_dir = rec.world_dir()
    rep = autopsy(root)
    preds = _sample(read_jsonl(world_dir / "predicates.jsonl"), 1000)
    wire = _sample(read_jsonl(world_dir / "wire.jsonl"), 1000)
    trace = _sample(read_jsonl(world_dir / "trace.jsonl"), 1000)
    transcript = _sample(read_jsonl(root / "solver" / "transcript.jsonl"), 500)
    phys_frames = read_physics_dump(world_dir / "physics.bin") if (world_dir / "physics.bin").is_file() else []
    return {
        "schema": "rtb-studio-3d",
        "trial": str(root),
        "autopsy": rep,
        "partial": rep.get("partial"),  # the autopsy's: of a chain, the task it stopped at
        "scene": _extract_scene_summary(world_dir),
        "predicates": preds,
        "wire": wire,
        "trace": trace,
        "physics": _sample(phys_frames, 500),
        "transcript": transcript,
    }


def export_rerun(trial_dir: str | Path, out_rrd: str | Path) -> dict[str, Any]:
    """Export a trial to a Rerun `.rrd` recording (uses `rerun` SDK if installed, else compressed RRD JSON stream)."""
    bundle = collect_studio_bundle(trial_dir)
    out = Path(out_rrd).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        import rerun as rr  # type: ignore[import-not-found]

        rec = rr.RecordingStream("rtb_studio")
        rec.save(str(out))
        for row in bundle["predicates"]:
            rec.set_time_seconds("sim_time", float(row.get("t", 0.0)))
            rec.log("stl/rho", rr.Scalar(float(row.get("rho", 0.0))))
        for fr in bundle["physics"]:
            rec.set_time_seconds("sim_time", float(fr.get("t", 0.0)))
            pts = [c["pos"] for c in (fr.get("contacts") or []) if "pos" in c]
            if pts:
                rec.log("world/contacts", rr.Points3D(pts))
        mode = "rerun_native"
    except ImportError:
        payload = {
            "format": "rtb-rerun-timeline",
            "app_id": "rtb_studio",
            "streams": {
                "stl/rho": [{"t": r.get("t"), "rho": r.get("rho"), "leaves": r.get("leaves")} for r in bundle["predicates"]],
                "world/contacts": [
                    {"t": fr.get("t"), "contacts": fr.get("contacts", [])}
                    for fr in bundle["physics"]
                ],
                "partial": bundle.get("partial"),
                "wire/packets": bundle["wire"],
                "solver/transcript": bundle["transcript"],
                "autopsy": bundle["autopsy"],
            },
        }
        out.write_bytes(gzip.compress(json.dumps(payload, separators=(",", ":")).encode("utf-8"), compresslevel=4))
        mode = "rerun_timeline_bundle"

    return {"path": str(out), "mode": mode, "bytes": out.stat().st_size}


def export_mcap(trial_dir: str | Path, out_mcap: str | Path) -> dict[str, Any]:
    """Export a trial to Foxglove `.mcap` via `mcap.write_mcap` (fallback JSON only when poses & senses are absent)."""
    out = Path(out_mcap).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        written = write_mcap(Path(trial_dir), out=out)
        return {"path": str(written), "mode": "mcap_native", "bytes": written.stat().st_size}
    except NoMcap:
        bundle = collect_studio_bundle(trial_dir)
        out.write_text(json.dumps({"format": "rtb-mcap-fallback", **bundle}, indent=2) + "\n", encoding="utf-8")
        return {"path": str(out), "mode": "mcap_fallback", "bytes": out.stat().st_size}


def build_studio_html(bundle: dict[str, Any], *, compare_bundle: dict[str, Any] | None = None) -> str:
    """Build a self-contained interactive 3D Orbit HTML5 Studio viewer (zero CDN)."""
    data_json = json.dumps(bundle).replace("</", "<\\/")
    cmp_json = json.dumps(compare_bundle).replace("</", "<\\/") if compare_bundle is not None else "null"
    raw_title = f"RTB Studio 3D — {Path(bundle['trial']).name}" + (
        f" vs {Path(compare_bundle['trial']).name}" if compare_bundle is not None else ""
    )
    return (
        _PAGE_TEMPLATE
        .replace("__TITLE__", html.escape(raw_title))
        .replace("__DATA_JSON__", data_json)
        .replace("__COMPARE_JSON__", cmp_json)
    )


class StudioServer:
    """Thin localhost HTTP server streaming interactive RTB Studio HTML + JSON APIs with explicit lifecycle."""

    def __init__(self, trial_dir: str | Path, *, compare_dir: str | Path | None = None, host: str = "127.0.0.1", port: int = 0):
        self.trial_dir = Path(trial_dir).resolve()
        self.compare_dir = Path(compare_dir).resolve() if compare_dir else None
        self.host = host
        self._phase = StudioPhase.IDLE
        self._lock = threading.Lock()
        self._bundle = collect_studio_bundle(self.trial_dir)
        self._compare_bundle = collect_studio_bundle(self.compare_dir) if self.compare_dir else None
        self._html_bytes = build_studio_html(self._bundle, compare_bundle=self._compare_bundle).encode("utf-8")
        self._bundle_bytes = json.dumps(self._bundle).encode("utf-8")
        self._autopsy_bytes = json.dumps(self._bundle["autopsy"]).encode("utf-8")

        server_ref = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                pass

            def do_GET(self):  # noqa: N802
                if self.path.startswith("/api/bundle.json"):
                    body = server_ref._bundle_bytes
                    ctype = "application/json"
                elif self.path.startswith("/api/autopsy.json"):
                    body = server_ref._autopsy_bytes
                    ctype = "application/json"
                else:
                    body = server_ref._html_bytes
                    ctype = "text/html; charset=utf-8"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._httpd = ThreadingHTTPServer((host, port), _Handler)
        self.port = int(self._httpd.server_address[1])
        self.url = f"http://{host}:{self.port}/"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def phase(self) -> StudioPhase:
        return self._phase

    def _to(self, new: StudioPhase) -> None:
        if new not in _STUDIO_NEXT[self._phase]:
            raise no_move("StudioServer", self._phase, new)
        self._phase = new

    def start(self) -> str:
        with self._lock:
            self._to(StudioPhase.SERVING)
            self._thread.start()
        return self.url

    def close(self) -> None:
        with self._lock:
            if self._phase is StudioPhase.CLOSED:
                return
            was_serving = self._phase is StudioPhase.SERVING
            self._to(StudioPhase.CLOSED)
        if was_serving:
            self._httpd.shutdown()
            self._thread.join(timeout=5.0)
        self._httpd.server_close()

    def __enter__(self) -> StudioServer:
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
