"""What a coding agent said and did, from its transcript: the event streams of `codex exec --json` and Claude Code's
`--output-format stream-json`. It is the solver's own account: nothing judges a trial by it."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..core import untrusted


def _events(line: dict[str, Any]) -> Iterator[tuple[str, Any]]:
    """One transcript line's `("said", text)` and `("ran", whether it failed)` events."""
    item = line.get("item")
    if line.get("type") == "item.completed" and isinstance(item, dict):
        if item.get("type") == "agent_message":
            yield "said", item.get("text") or ""
        elif item.get("type") == "command_execution":
            yield "ran", item.get("exit_code") not in (0, None)
    message = line.get("message")
    if line.get("type") in ("assistant", "user") and isinstance(message, dict):
        content = message.get("content")
        for part in content if isinstance(content, list) else ():
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text" and line["type"] == "assistant":
                yield "said", part.get("text") or ""
            elif part.get("type") == "tool_result":
                yield "ran", bool(part.get("is_error"))


def account(solver_dir: Path) -> dict[str, Any] | None:
    """`{"said": [{"t", "text"}], "commands", "failed_commands"}`, `t` in seconds from the solver's start."""
    path = solver_dir / "transcript.jsonl"
    if not path.is_file():
        return None
    stamps = solver_dir / "transcript.times"
    times = stamps.read_text(encoding="utf-8").split() if stamps.is_file() else []
    said: list[dict[str, Any]] = []
    ran: list[bool] = []
    for i, text in enumerate(path.read_text(encoding="utf-8", errors="replace").split("\n")):
        try:
            line = untrusted.loads(text)
        except ValueError:
            continue
        for kind, value in _events(line) if isinstance(line, dict) else ():
            if kind == "ran":
                ran.append(value)
            elif value.strip():
                said.append({"t": float(times[i]) if i < len(times) else None, "text": " ".join(value.split())})
    return {"said": said, "commands": len(ran), "failed_commands": sum(ran)} if said or ran else None
