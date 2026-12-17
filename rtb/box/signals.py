"""Zero-MITM live and post-trial upstream error/rate-limit signal detection (`rtb/box/signals.py`).

Inspects solver stdout/stderr lines (Codex JSONL, Claude Code stream-json, OpenAI/Anthropic/Gemini/LiteLLM/vLLM
errors, `policy_client.py` events) and explicit `rtb-task signal` telemetry to detect HTTP 429 rate limits,
529/503 overloads, long-horizon quota walls, auth failures, and positive turn-liveness signals — without ever
breaking TLS or inspecting encrypted traffic inside `tinyproxy`.

Every line scan is strictly bounded (`MAX_SCAN_CHARS`) so adversarial or multi-megabyte solver output cannot stall
the live reader thread or trigger ReDoS.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum

MAX_SCAN_CHARS = 4096  # bounded prefix per line for O(1) live inspection


class SignalKind(StrEnum):
    """Typed upstream/solver telemetry signals driving `AdaptiveLimiter` and trial classification."""

    RATE_LIMIT = "rate_limit"  # transient HTTP 429 / RPM / TPM / concurrency throttle
    OVERLOADED = "overloaded"  # transient HTTP 529 / 503 / 502 / 504 server overload
    QUOTA_EXHAUSTED = "quota_exhausted"  # long-horizon or billing/spend cap (e.g., 5h Codex cap, monthly spend cap)
    AUTH_ERROR = "auth_error"  # 401 / invalid API key / OAuth refresh_token_reused
    TRANSIENT_NETWORK = "transient_network"  # transient connection reset / TLS timeout
    TURN_HEALTHY = "turn_healthy"  # positive liveness: completed LLM turn or healthy policy step


CONGESTION_KINDS = frozenset({SignalKind.RATE_LIMIT, SignalKind.OVERLOADED, SignalKind.TRANSIENT_NETWORK})
FATAL_KINDS = frozenset({SignalKind.QUOTA_EXHAUSTED, SignalKind.AUTH_ERROR})
UPSTREAM_ERROR_KINDS = CONGESTION_KINDS | FATAL_KINDS


@dataclass(frozen=True)
class SolverSignal:
    """One structured signal observed during a solver's run."""

    kind: SignalKind
    retry_after_s: float | None = None
    provider: str | None = None
    detail: str = ""
    fatal: bool = False
    source: str = "stream"
    t_s: float = 0.0

    def as_dict(self) -> dict:
        d = asdict(self)
        d["kind"] = str(self.kind)
        return d

    @classmethod
    def from_dict(cls, data: dict) -> SolverSignal:
        return cls(
            kind=SignalKind(data["kind"]),
            retry_after_s=float(data["retry_after_s"]) if data.get("retry_after_s") is not None else None,
            provider=str(data["provider"]) if data.get("provider") else None,
            detail=str(data.get("detail") or "")[:300],
            fatal=bool(data.get("fatal", False)),
            source=str(data.get("source") or "stream"),
            t_s=float(data.get("t_s") or 0.0),
        )


# --------------------------------------------------------------------------------------------- duration parsing

_RE_RETRY_HMS = re.compile(
    r"(?:retry[-_\s]?after|try again (?:in|after)|retry in|resets? in|wait|cooldown(?: of)?)"
    r"[\s:=]+"
    r"(?:"
    r"(?:(\d+(?:\.\d+)?)\s*h(?:ours?|rs?)?\b\s*(?:and\s*)?(?:(\d+(?:\.\d+)?)\s*m(?:in(?:ute)?s?)?\b)?\s*(?:(\d+(?:\.\d+)?)\s*(ms|milliseconds?|s(?:ec(?:ond)?s?)?)\b)?)"
    r"|(?:(\d+(?:\.\d+)?)\s*m(?:in(?:ute)?s?)?\b\s*(?:(\d+(?:\.\d+)?)\s*(ms|milliseconds?|s(?:ec(?:ond)?s?)?)\b)?)"
    r"|(?:(\d+(?:\.\d+)?)\s*(ms|milliseconds?|s(?:ec(?:ond)?s?)?)\b)"
    r")",
    re.IGNORECASE,
)
_RE_RETRY_HEADER = re.compile(r"\bretry[-_]after[\"'\s:=]+(\d+(?:\.\d+)?)\b(?!\s*(?:h|m|s))", re.IGNORECASE)
_RE_BARE_RESET_HM = re.compile(r"\b(\d+)\s*h(?:ours?|rs?)\s*(?:and\s*)?(\d+)\s*m(?:in(?:ute)?s?)?\b", re.IGNORECASE)


def parse_retry_after(text: str) -> float | None:
    """Extract a wait duration in seconds from HTTP headers or provider rate-limit error prose."""
    sample = text[:MAX_SCAN_CHARS]
    if m := _RE_RETRY_HEADER.search(sample):
        return float(m.group(1))
    for m in _RE_RETRY_HMS.finditer(sample):
        g = m.groups()
        total = 0.0
        # Branch 1: hours [+ mins] [+ secs]
        if g[0] is not None:
            total += float(g[0]) * 3600.0
            if g[1] is not None:
                total += float(g[1]) * 60.0
            if g[2] is not None:
                val = float(g[2])
                total += val / 1000.0 if (g[3] and g[3].lower().startswith("ms")) else val
        # Branch 2: mins [+ secs]
        elif g[4] is not None:
            total += float(g[4]) * 60.0
            if g[5] is not None:
                val = float(g[5])
                total += val / 1000.0 if (g[6] and g[6].lower().startswith("ms")) else val
        # Branch 3: secs / ms
        elif g[7] is not None:
            val = float(g[7])
            total += val / 1000.0 if (g[8] and g[8].lower().startswith("ms")) else val
        if total > 0.0:
            return round(total, 3)
    if m := _RE_BARE_RESET_HM.search(sample):
        return float(int(m.group(1)) * 3600 + int(m.group(2)) * 60)
    return None


# --------------------------------------------------------------------------------------------- provider inference

_PROVIDERS = (
    ("openai", ("openai", "codex_api", "chatgpt.com", "api.openai.com")),
    ("anthropic", ("anthropic", "claude", "api.anthropic.com")),
    ("google", ("generativelanguage.googleapis.com", "aiplatform.googleapis.com", "resource_exhausted", "gemini")),
    ("openrouter", ("openrouter.ai", "openrouter")),
)


def _infer_provider(text_low: str) -> str | None:
    for name, needles in _PROVIDERS:
        if any(n in text_low for n in needles):
            return name
    return None


# --------------------------------------------------------------------------------------------- pattern matchers

_RE_QUOTA_FATAL = re.compile(
    r"\b(?:insufficient_quota|enforced_spend_limit_reached|billing_hard_limit_reached|"
    r"credit balance is too low|exceeded your current quota|usage limit reached|"
    r"monthly spend cap|workspace spend limit)\b",
    re.IGNORECASE,
)
_RE_AUTH_ERROR = re.compile(
    r"\b(?:invalid_api_key|authentication_error|refresh_token_reused|"
    r"invalid_grant|401 unauthorized|http(?:\s+status)?\s+401)\b",
    re.IGNORECASE,
)
_RE_RATE_LIMIT = re.compile(
    r"(?:\b(?:rate_limit_exceeded|rate_limit_error|too many requests|resource_exhausted|"
    r"exceeded retry limit[^.\n]*429|http(?:\s+status)?[:=\s]+429|status(?:\s+code)?[:=\s]+429|"
    r"error[:=\s]+429|429 too many requests|tokens per min|requests per min|"
    r"throttlingexception|slow down and try again)\b)",
    re.IGNORECASE,
)
_RE_OVERLOADED = re.compile(
    r"(?:\b(?:overloaded_error|model_overloaded|api is temporarily overloaded|"
    r"http(?:\s+status)?[:=\s]+(?:502|503|504|529)|status(?:\s+code)?[:=\s]+(?:502|503|504|529)|"
    r"529 overloaded|503 service unavailable|502 bad gateway|504 gateway timeout|"
    r"exceeded retry limit[^.\n]*(?:500|502|503|504|529))\b)",
    re.IGNORECASE,
)
_RE_TRANSIENT_NET = re.compile(
    r"\b(?:upstream connect error|connection reset by peer|econnreset|tls handshake timeout|"
    r"remote end closed connection|apiconnectionerror)\b",
    re.IGNORECASE,
)

# Long-horizon threshold: a rate limit that resets more than 10 minutes out is a quota wall, not a burst
LONG_QUOTA_THRESHOLD_S = 600.0


def _classify_error_text(text: str, *, source: str, t_s: float = 0.0, provider: str | None = None) -> SolverSignal | None:
    sample = text[:MAX_SCAN_CHARS]
    low = sample.lower()
    prov = provider or _infer_provider(low)
    retry_after = parse_retry_after(sample)
    detail = " ".join(sample.split())[:240]

    if _RE_QUOTA_FATAL.search(sample):
        return SolverSignal(SignalKind.QUOTA_EXHAUSTED, retry_after_s=retry_after, provider=prov, detail=detail,
                            fatal=True, source=source, t_s=t_s)
    if _RE_AUTH_ERROR.search(sample):
        # OAuth refresh_token_reused may be recoverable via re-lend/refresh, while invalid_api_key is fatal
        is_refresh_race = "refresh_token_reused" in low or "token_expired" in low
        return SolverSignal(SignalKind.AUTH_ERROR, retry_after_s=retry_after, provider=prov, detail=detail,
                            fatal=not is_refresh_race, source=source, t_s=t_s)
    if _RE_RATE_LIMIT.search(sample):
        if retry_after is not None and retry_after >= LONG_QUOTA_THRESHOLD_S:
            return SolverSignal(SignalKind.QUOTA_EXHAUSTED, retry_after_s=retry_after, provider=prov, detail=detail,
                                fatal=True, source=source, t_s=t_s)
        return SolverSignal(SignalKind.RATE_LIMIT, retry_after_s=retry_after, provider=prov, detail=detail,
                            fatal=False, source=source, t_s=t_s)
    if _RE_OVERLOADED.search(sample):
        return SolverSignal(SignalKind.OVERLOADED, retry_after_s=retry_after, provider=prov, detail=detail,
                            fatal=False, source=source, t_s=t_s)
    if _RE_TRANSIENT_NET.search(sample):
        return SolverSignal(SignalKind.TRANSIENT_NETWORK, retry_after_s=retry_after, provider=prov, detail=detail,
                            fatal=False, source=source, t_s=t_s)
    return None


def _inspect_json_event(obj: dict, *, source: str, t_s: float = 0.0) -> SolverSignal | None:
    # 0. Explicit `rtb-task signal` echo (`{"ok": true, "signal": {...}}`)
    if obj.get("ok") is True and isinstance(obj.get("signal"), dict) and obj["signal"].get("kind"):
        try:
            sig = SolverSignal.from_dict(obj["signal"])
            return SolverSignal(
                kind=sig.kind,
                retry_after_s=sig.retry_after_s,
                provider=sig.provider,
                detail=sig.detail,
                fatal=sig.fatal,
                source="task_channel",
                t_s=t_s or sig.t_s,
            )
        except (ValueError, KeyError):
            pass

    etype = str(obj.get("type") or "")
    event = str(obj.get("event") or "")

    # 1. Policy client structured throttle / error / reply events (`rtb/box/policy_client.py`)
    if event == "policy_throttle":
        return SolverSignal(
            SignalKind.RATE_LIMIT if int(obj.get("status") or 429) == 429 else SignalKind.OVERLOADED,
            retry_after_s=float(obj["retry_after_s"]) if obj.get("retry_after_s") is not None else None,
            provider=str(obj.get("provider") or "policy"),
            detail=str(obj.get("error") or "policy server throttled")[:240],
            fatal=False,
            source=source,
            t_s=t_s,
        )
    if event == "policy_error":
        sig = _classify_error_text(str(obj.get("error") or ""), source=source, t_s=t_s, provider="policy")
        if sig is not None:
            return sig
    if event == "reply" and isinstance(obj.get("reply"), dict):
        return SolverSignal(SignalKind.TURN_HEALTHY, provider="policy", source=source, t_s=t_s)

    # 2. Codex JSONL events (`codex exec --json`)
    if etype == "turn.completed":
        return SolverSignal(SignalKind.TURN_HEALTHY, provider="openai", source=source, t_s=t_s)
    if etype in ("error", "turn.failed", "response.failed"):
        err = obj.get("error")
        msg = obj.get("message") or ""
        if isinstance(err, dict):
            code = str(err.get("code") or err.get("type") or "")
            msg = f"{code}: {err.get('message') or msg}"
        elif isinstance(err, str):
            msg = f"{err}: {msg}"
        return _classify_error_text(str(msg), source=source, t_s=t_s)

    # 3. Claude Code stream-json (`claude -p --output-format stream-json`)
    if etype == "result":
        if obj.get("is_error"):
            err_text = str(obj.get("result") or obj.get("error") or "")
            return _classify_error_text(err_text, source=source, t_s=t_s, provider="anthropic")
        return SolverSignal(SignalKind.TURN_HEALTHY, provider="anthropic", source=source, t_s=t_s)
    if etype == "assistant" and not obj.get("error"):
        return SolverSignal(SignalKind.TURN_HEALTHY, provider="anthropic", source=source, t_s=t_s)
    if etype == "rate_limit_event":
        info = obj.get("rate_limit_info") or obj
        status = str(info.get("status") or "").lower()
        if status in ("rejected", "rate_limited", "throttled"):
            return SolverSignal(
                SignalKind.RATE_LIMIT,
                retry_after_s=parse_retry_after(json.dumps(info)),
                provider="anthropic",
                detail=str(info)[:240],
                source=source,
                t_s=t_s,
            )

    # 4. Generic OpenAI / Anthropic / Gemini / LiteLLM error envelope `{"error": {...}}`
    if isinstance(obj.get("error"), dict):
        err = obj["error"]
        combined = " ".join(str(err.get(k) or "") for k in ("type", "code", "status", "message"))
        return _classify_error_text(combined, source=source, t_s=t_s)

    return None


def inspect_line(line: str, *, source: str = "stdout", t_s: float = 0.0) -> SolverSignal | None:
    """Inspect a single live stdout or stderr line and return a typed `SolverSignal` if matched.

    Carefully avoids false positives on normal stdout prose/code by requiring structured JSON error envelopes on
    stdout, while scanning both structured JSON and HTTP/CLI error patterns on stderr (and error lines).
    """
    if not line:
        return None
    stripped = line[:MAX_SCAN_CHARS].strip()
    if not stripped:
        return None
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            return _inspect_json_event(obj, source=source, t_s=t_s)
    # On stderr (or explicit CLI ERROR lines on stdout), apply HTTP/provider regex classification
    if source == "stderr" or stripped.startswith(("ERROR", "Error:", "error:", "HTTP ", "HTTPError", "RateLimitError")):
        return _classify_error_text(stripped, source=source, t_s=t_s)
    return None


def scan_text(text: str | None, *, source: str = "stderr") -> list[SolverSignal]:
    """Scan saved transcript or stderr text into a bounded list of `SolverSignal`s (for post-trial classification)."""
    if not text:
        return []
    found: list[SolverSignal] = []
    for raw in text.split("\n"):
        sig = inspect_line(raw, source=source)
        if sig is not None and sig.kind in UPSTREAM_ERROR_KINDS:
            found.append(sig)
            if len(found) >= 64:
                break
    return found


def summarize_upstream(
    signals: Sequence[SolverSignal],
    *,
    transcript: str | None = None,
    stderr: str | None = None,
    exit_code: int | None = None,
    stopped: str | None = None,
) -> dict | None:
    """Summarize upstream error telemetry for a finished trial.

    Returns `None` if no upstream error signals were observed, else a structured dict distinguishing:
    - `recovered`: True if the solver exited 0 and was not stopped by allowance (it handled the 429 internally)
    - `kind`: highest-severity upstream error observed (`quota_exhausted` > `auth_error` > `rate_limit` > `overloaded` > `transient_network`)
    - `fatal`: True for hard quota/billing/auth walls
    - `max_retry_after_s`, `provider`, `count`, `detail`
    """
    errors = [s for s in signals if s.kind in UPSTREAM_ERROR_KINDS]
    if not errors:
        errors = scan_text(transcript, source="stdout") + scan_text(stderr, source="stderr")
    if not errors:
        return None

    severity = {
        SignalKind.QUOTA_EXHAUSTED: 0,
        SignalKind.AUTH_ERROR: 1,
        SignalKind.RATE_LIMIT: 2,
        SignalKind.OVERLOADED: 3,
        SignalKind.TRANSIENT_NETWORK: 4,
    }
    worst = min(errors, key=lambda s: (0 if s.fatal else 1, severity.get(s.kind, 9)))
    retry_afters = [s.retry_after_s for s in errors if s.retry_after_s is not None]
    providers = [s.provider for s in errors if s.provider]
    # Unrecovered if solver exited non-zero, or hit wall-clock allowance while blocked on upstream errors
    unrecovered = (exit_code is not None and exit_code != 0) or (stopped == "allowance")
    return {
        "kind": str(worst.kind),
        "fatal": any(s.fatal for s in errors),
        "unrecovered": unrecovered,
        "count": len(errors),
        "max_retry_after_s": max(retry_afters) if retry_afters else None,
        "provider": providers[-1] if providers else None,
        "detail": worst.detail,
        "sources": sorted({s.source for s in errors}),
    }
