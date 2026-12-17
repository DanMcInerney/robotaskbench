"""Shareable Benchmark Cards + Interactive SVG Capability Radar (`rtb card`, Phases 6.3 & 8.5).

Generates a GitHub-ready `README.md` benchmark card AND optional standalone interactive HTML card (`--html`)
with an inline SVG capability radar when the source supplies at least three measured dimensions.
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

import yaml

from ..exits import Refused
from .reader import TrialRecord


def _radar_svg(axes: list[tuple[str, float]], *, size: int = 280) -> str:
    """Render a zero-dependency crisp inline SVG radar chart for `[(label, value_0_to_1), ...]`."""
    cx = cy = size * 0.5
    r_max = size * 0.34
    n = max(3, len(axes))
    rings = ""
    for frac in (0.25, 0.5, 0.75, 1.0):
        pts = " ".join(
            f"{cx + r_max * frac * math.cos(i * math.tau / n - math.pi / 2):.1f},"
            f"{cy + r_max * frac * math.sin(i * math.tau / n - math.pi / 2):.1f}"
            for i in range(n)
        )
        rings += f'<polygon points="{pts}" fill="none" stroke="#2a3950" stroke-width="1"/>'
    spokes = ""
    labels = ""
    poly_pts = []
    for i, (lbl, val) in enumerate(axes):
        ang = i * math.tau / n - math.pi / 2
        v = max(0.0, min(1.0, float(val)))
        x_end, y_end = cx + r_max * math.cos(ang), cy + r_max * math.sin(ang)
        spokes += f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x_end:.1f}" y2="{y_end:.1f}" stroke="#2a3950" stroke-width="1"/>'
        lx, ly = cx + (r_max + 22) * math.cos(ang), cy + (r_max + 22) * math.sin(ang)
        labels += f'<text x="{lx:.1f}" y="{ly:.1f}" fill="#cbd5e1" font-size="11" text-anchor="middle" dominant-baseline="middle">{lbl}</text>'
        poly_pts.append(f"{cx + r_max * v * math.cos(ang):.1f},{cy + r_max * v * math.sin(ang):.1f}")
    poly = f'<polygon points="{" ".join(poly_pts)}" fill="rgba(56,189,248,0.28)" stroke="#38bdf8" stroke-width="2.2"/>'
    return f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" xmlns="http://www.w3.org/2000/svg">{rings}{spokes}{poly}{labels}</svg>'


def generate_card(
    source: str | Path,
    out_md: str | Path,
    *,
    title: str | None = None,
    preview_png: str | Path | None = None,
    out_html: str | Path | None = None,
    stress_json: str | Path | None = None,
) -> dict[str, Any]:
    """Generate a shareable markdown benchmark card (and optional interactive SVG radar HTML card)."""
    src = Path(source).resolve()
    out = Path(out_md).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}
    card_title = title or src.stem
    radar_vals: dict[str, float] = {}

    if src.is_dir():
        if (src / "tournament.json").is_file():
            data = json.loads((src / "tournament.json").read_text(encoding="utf-8"))
            card_title = title or f"Tournament — {data.get('name', src.name)}"
            meta = {"kind": "tournament", "matches": len(data.get("matches") or []), "solvers": len(data.get("leaderboard") or [])}
            lb = data.get("leaderboard") or []
            for entry in lb:
                rows.append({
                    "subject": entry.get("solver"),
                    "metric_a": f"mu={entry.get('mu')}",
                    "metric_b": f"sigma={entry.get('sigma')}",
                    "metric_c": f"ordinal={entry.get('ordinal')}",
                    "verdict": f"W={entry.get('wins', 0)}",
                })
        elif (src / "report.json").is_file():
            data = json.loads((src / "report.json").read_text(encoding="utf-8"))
            bench_val = data.get("bench")
            bench_name = bench_val.get("name") if isinstance(bench_val, dict) else bench_val
            card_title = title or f"Benchmark Run — {bench_name or src.name}"
            trials = data.get("trials") or []
            def verdict(t: dict) -> str:
                if t.get("outcome") == "n/a":
                    return "N/A"
                if t.get("outcome") not in (None, "passed", "failed") or not isinstance(t.get("success"), bool):
                    return "NOT JUDGED"
                return "PASS" if t["success"] else "FAIL"

            judged = [t for t in trials if verdict(t) in ("PASS", "FAIL")]
            passed = sum(t["success"] for t in judged)
            scores = [float(t["score"]) for t in judged if t.get("score") is not None]
            meta = {
                "kind": "run",
                "trials": len(trials),
                "passed": passed,
                "judged": len(judged),
                "pass_rate_pct": round(100.0 * passed / len(judged), 1) if judged else None,
                "mean_score": round(sum(scores) / len(scores), 4) if scores else None,
                "unsealed": bool(data.get("unsealed")),
                "rtb_tree": (data.get("rtb") or {}).get("tree", ""),
            }
            if judged:
                radar_vals["Pass Rate"] = passed / len(judged)
            if scores:
                radar_vals["Mean Score"] = meta["mean_score"]
            for t in trials:
                sim_t = t.get("sim_time_s") if t.get("sim_time_s") is not None else t.get("time_s", "-")
                rows.append({
                    "subject": f"{t.get('case', '-')} / {t.get('robot', '-')}",
                    "metric_a": f"seed={t.get('seed', 0)}",
                    "metric_b": f"score={t['score']}" if verdict(t) in ("PASS", "FAIL") and t.get("score") is not None else "—",
                    "metric_c": f"t={sim_t}s",
                    "verdict": verdict(t),
                })
        elif (src / "result.json").is_file() or (src / "world" / "result.json").is_file():
            rec = TrialRecord.load(src)
            res = rec.world_result
            card_title = title or f"Trial — {src.name}"
            outcome = rec.judged
            ok, value = outcome if outcome is not None else (None, None)
            sc = res.get("score") or {}
            pt = rec.partial
            peak = pt.get("peak_progress")
            meta = {"kind": "trial", "trials": 1, "judged": int(ok is not None), "passed": int(bool(ok)),
                    "pass_rate_pct": None if ok is None else 100.0 if ok else 0.0,
                    "unsealed": bool(res.get("unsealed") or (rec.wrapper or {}).get("unsealed"))}
            if ok is not None:
                radar_vals["Pass Rate"] = float(ok)
                if value is not None:
                    radar_vals["Score"] = value
                if peak is not None:
                    radar_vals["Peak Progress"] = float(peak)
                elif isinstance(sc, dict) and sc.get("progress") is not None:
                    radar_vals["Progress"] = float(sc["progress"])
                if rec.safety.get("factor") is not None:
                    radar_vals["Safety"] = float(rec.safety["factor"])
            rows.append({
                "subject": str(rec.case_id or src.name),
                "metric_a": f"robot={rec.robot_name or '-'}",
                "metric_b": f"score={value} (peak={pt.get('peak_progress', '-')})" if value is not None else "—",
                "metric_c": f"t={res.get('sim_time_s') or res.get('time_s', '-')}s",
                "verdict": "NOT JUDGED" if ok is None else "PASS" if ok else "FAIL",
            })
        else:
            raise Refused(f"directory {src} has no report.json, tournament.json, or result.json")
    elif src.is_file() and src.suffix.lower() in (".yaml", ".yml"):
        data = yaml.safe_load(src.read_text(encoding="utf-8")) or {}
        card_title = title or f"Benchmark — {data.get('name', src.stem)}"
        robots = data.get("robots") or []
        trials = data.get("trials") or []
        meta = {"kind": "bench", "robots": robots, "trial_specs": len(trials)}
        for tr in trials:
            rows.append({
                "subject": str(tr.get("case", "-")),
                "metric_a": f"robots={','.join(tr.get('robots') or robots)}",
                "metric_b": f"seeds={tr.get('seeds', [0])}",
                "metric_c": "-",
                "verdict": "SPEC",
            })
    else:
        raise Refused(f"cannot generate card from {src}")

    if stress_json is not None and Path(stress_json).is_file():
        sdata = json.loads(Path(stress_json).read_text(encoding="utf-8"))
        if sdata.get("world_model_resilience_index") is not None:
            meta["world_model_resilience_index"] = sdata["world_model_resilience_index"]
            meta["overall_augc"] = sdata.get("overall_augc")
            radar_vals["Resilience"] = float(meta["world_model_resilience_index"]) / 100.0

    lines = [f"# {card_title}", ""]
    badges = [f"`kind: {meta.get('kind', 'rtb')}`"]
    if meta.get("pass_rate_pct") is not None:
        badges.append(f"`pass_rate: {meta['pass_rate_pct']}% ({meta['passed']}/{meta['judged']})`")
    if "judged" in meta and meta["judged"] < meta["trials"]:
        badges.append(f"`judged: {meta['judged']}/{meta['trials']}`")
    if "world_model_resilience_index" in meta:
        badges.append(f"`WM-Resilience: {meta['world_model_resilience_index']}/100 (AUGC={meta['overall_augc']})`")
    if meta.get("unsealed"):
        badges.append("`unsealed: true`")
    if meta.get("rtb_tree"):
        badges.append(f"`tree: {str(meta['rtb_tree'])[:12]}`")
    lines.append(" · ".join(badges))
    lines.append("")

    if preview_png is not None and Path(preview_png).is_file():
        lines.append(f"![Benchmark Preview]({Path(preview_png).name})")
        lines.append("")

    lines.extend([
        "| Subject | Detail | Score / Rating | Time / Metric | Status |",
        "| --- | --- | --- | --- | --- |",
    ])
    for r in rows:
        lines.append(f"| `{r['subject']}` | {r['metric_a']} | {r['metric_b']} | {r['metric_c']} | **{r['verdict']}** |")
    if meta["kind"] == "bench":
        lines.extend(["", "## Run this benchmark", "", "```bash", f"rtb run {src.name} --solver house", "```"])
    lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")

    html_written: str | None = None
    if out_html is not None:
        hp = Path(out_html).resolve()
        hp.parent.mkdir(parents=True, exist_ok=True)
        svg = _radar_svg(list(radar_vals.items())) if len(radar_vals) >= 3 else ""
        table_rows = "".join(
            f"<tr><td><code>{html.escape(str(r['subject']))}</code></td>"
            f"<td>{html.escape(str(r['metric_a']))}</td>"
            f"<td>{html.escape(str(r['metric_b']))}</td>"
            f"<td>{html.escape(str(r['metric_c']))}</td>"
            f"<td><strong>{html.escape(str(r['verdict']))}</strong></td></tr>"
            for r in rows
        )
        badge_html = "".join(f'<span class="pill">{html.escape(b.strip("`"))}</span>' for b in badges)
        safe_title = html.escape(card_title)
        hp.write_text(
            f"""<!doctype html><html lang="en"><head><meta charset="utf-8"/><title>{safe_title}</title>
<style>
  body {{ font-family: system-ui, sans-serif; background: #0b0f17; color: #e8eef7; margin: 0; padding: 28px; }}
  .wrap {{ max-width: 960px; margin: 0 auto; }}
  .hero {{ display: flex; justify-content: space-between; align-items: center; gap: 24px; background: #141c29; border: 1px solid #243247; border-radius: 14px; padding: 22px; margin-bottom: 20px; }}
  .pill {{ display: inline-block; background: #1c2a42; color: #93c5fd; padding: 4px 10px; border-radius: 999px; font-size: 12px; margin: 4px 6px 0 0; }}
  table {{ width: 100%; border-collapse: collapse; background: #141c29; border: 1px solid #243247; border-radius: 10px; overflow: hidden; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid #212e42; text-align: left; font-size: 13px; }}
  th {{ background: #182233; color: #9fc0e8; text-transform: uppercase; font-size: 11px; }}
</style></head><body><div class="wrap">
<div class="hero"><div><h1 style="margin:0 0 8px 0">{safe_title}</h1><div>{badge_html}</div></div><div>{svg}</div></div>
<table><thead><tr><th>Subject</th><th>Detail</th><th>Score / Rating</th><th>Time</th><th>Status</th></tr></thead><tbody>{table_rows}</tbody></table>
</div></body></html>
""",
            encoding="utf-8",
        )
        html_written = str(hp)

    return {"card": str(out), "html": html_written, "title": card_title, "meta": meta, "rows": len(rows)}
