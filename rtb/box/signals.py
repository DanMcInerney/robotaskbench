"""Signs in a solver's output that its model's provider refuses it: rate limits, overloads, spent quotas, refused
logins. They come from Codex's and Claude Code's events, API errors and `rtb-task signal`, never from inside TLS."""

from __future__ import annotations

import json
import re
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from enum import StrEnum

MAX_SCAN_CHARS = 4096  # of each line: a huge one must not stall the reader's thread
MAX_SIGNALS = 1000  # kept of a run
LONG_QUOTA_THRESHOLD_S = 600.0  # a rate limit that resets later than this is a quota, not a burst


class SignalKind(StrEnum):
    """The gravest first. The first two end a run, to be resumed. For the others it plays fewer trials at once
    (rtb/bench/rate.py)."""

    QUOTA_EXHAUSTED = "quota_exhausted"  # hours until a reset, or a spend cap
    AUTH_ERROR = "auth_error"  # 401, an invalid key, a refresh token used twice
    RATE_LIMIT = "rate_limit"  # HTTP 429, too many requests or tokens
    OVERLOADED = "overloaded"  # HTTP 502, 503, 504, 529
    TRANSIENT_NETWORK = "transient_network"


FATAL_KINDS = frozenset({SignalKind.QUOTA_EXHAUSTED, SignalKind.AUTH_ERROR})
CONGESTION_KINDS = frozenset(SignalKind) - FATAL_KINDS

# What an error's words tell, the first that matches
_STATUS = r"(?:http(?:\s+status)?|status(?:\s+code)?|error)[:=\s]+"
_SAID = [(re.compile(rf"\b(?:{words})\b", re.IGNORECASE), kind) for words, kind in (
    (rf"insufficient_quota|enforced_spend_limit_reached|billing_hard_limit_reached|credit balance is too low|"
     rf"exceeded your current quota|usage limit reached|monthly spend cap|workspace spend limit|{_STATUS}402|"
     r"insufficient credits|payment required|"
     r"you['\u2019]ve hit your [^.\n]{0,60}?(?:limit|budget)", SignalKind.QUOTA_EXHAUSTED),
    (r"invalid_api_key|authentication_error|refresh_token_reused|invalid_grant|401 unauthorized|"
     r"http(?:\s+status)?\s+401", SignalKind.AUTH_ERROR),
    (rf"rate_limit_(?:exceeded|error)|too many requests|resource_exhausted|(?:tokens|requests) per min|{_STATUS}429",
     SignalKind.RATE_LIMIT),
    (rf"overloaded_error|model_overloaded|temporarily overloaded|529 overloaded|503 service unavailable|"
     rf"502 bad gateway|504 gateway timeout|{_STATUS}(?:502|503|504|529)|exceeded retry limit[^.\n]*50\d",
     SignalKind.OVERLOADED),
    (r"upstream connect error|connection reset by peer|econnreset|tls handshake timeout|remote end closed connection|"
     r"apiconnectionerror", SignalKind.TRANSIENT_NETWORK))]
_PROVIDERS = [(re.compile(words, re.IGNORECASE), name) for words, name in (
    (r"openai|codex_api|chatgpt\.com", "openai"), (r"anthropic|claude", "anthropic"),
    (r"googleapis\.com|resource_exhausted|gemini", "google"), (r"openrouter", "openrouter"))]

_WAIT = re.compile(r"(?:retry[-_\s]?after|try again (?:in|after)|retry in|resets? in)[\"'\s:=]+(?=\d)", re.IGNORECASE)
_SPAN = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|milliseconds?|[dhms]|days?|hours?|hrs?|min(?:ute)?s?|sec(?:ond)?s?)?\b"
                   r"[\s,]*(?:and\s+)?", re.IGNORECASE)
_UNIT_S = {"d": 86400.0, "h": 3600.0, "m": 60.0, "s": 1.0}


@dataclass(frozen=True)
class SolverSignal:
    kind: SignalKind
    retry_after_s: float | None = None
    provider: str | None = None
    detail: str = ""
    fatal: bool = False
    source: str = "stream"
    t_s: float = 0.0

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> SolverSignal:
        """One that a solver told by `rtb-task signal`, as the world kept or answered it."""
        wait = data.get("retry_after_s")
        return cls(SignalKind(data["kind"]), None if wait is None else float(wait), data.get("provider") or None,
                   str(data.get("detail") or "")[:300], bool(data.get("fatal")), "task_channel",
                   float(data.get("t_s") or 0.0))


def parse_retry_after(text: str) -> float | None:
    """How long to wait (s), from an HTTP header or an error's words: a bare number of seconds, or the sum of its
    parts, as in `4h 12m`."""
    if (asked := _WAIT.search(text)) is None:
        return None
    total, at = 0.0, asked.end()
    while (part := _SPAN.match(text, at)) and (part[2] or not total):
        unit = (part[2] or "s").lower()
        total += float(part[1]) * (0.001 if unit.startswith(("ms", "milli")) else _UNIT_S[unit[0]])
        at = part.end()
    return round(total, 3) or None


def _told(text: str, provider: str | None = None) -> SolverSignal | None:
    """What an error's words tell of the provider."""
    kind = next((kind for said, kind in _SAID if said.search(text)), None)
    if kind is None:
        return None
    wait = parse_retry_after(text)
    if kind is SignalKind.RATE_LIMIT and wait is not None and wait >= LONG_QUOTA_THRESHOLD_S:
        kind = SignalKind.QUOTA_EXHAUSTED
    provider = provider or next((name for named, name in _PROVIDERS if named.search(text)), None)
    return SolverSignal(kind, wait, provider, " ".join(text.split())[:240], kind in FATAL_KINDS)


def _told_by_event(event: dict) -> SolverSignal | None:
    """What a JSON event tells, of `codex exec --json`, `claude -p --output-format stream-json` or an HTTP API."""
    error, provider = event.get("error"), None
    if api := isinstance(error, dict):
        error = " ".join(str(error.get(key) or "") for key in ("type", "code", "status", "message"))
    match event.get("type"):
        case "error" | "turn.failed" | "response.failed":
            error = f"{error or ''} {event.get('message') or ''}"
        case "result" if event.get("is_error"):
            error, provider = event.get("result") or error, "anthropic"
        case "system" if event.get("subtype") == "api_retry" and event.get("error_status") not in (401, 403):
            # Claude Code calls again by itself, so a login it still retries is not a refused one
            wait_s = (event.get("retry_delay_ms") or 0) / 1000
            error, provider = f"HTTP {event.get('error_status')} {error}, retry in {wait_s} s", "anthropic"
        case "rate_limit_event" if (info := event.get("rate_limit_info") or {}).get("status") == "rejected":
            error, provider = f"HTTP 429 {json.dumps(info)}", "anthropic"
        case _ if not api:
            return None
    return _told(str(error or ""), provider)


def inspect_line(line: str, *, source: str = "stdout", t_s: float = 0.0) -> SolverSignal | None:
    """What a line says of the provider, if anything. On stdout only a JSON event or a line that starts as an error
    counts: a solver's own prose may speak of rate limits."""
    line = line[:MAX_SCAN_CHARS].strip()
    if line.startswith("rtb-task: "):  # RTB's own command, whose channel closes as the trial ends
        return None
    if line.startswith("{"):
        try:
            event = json.loads(line)
        except ValueError:
            event = None
        if event is not None:
            if event.get("ok") is True and isinstance(told := event.get("signal"), dict):  # `rtb-task signal`'s answer
                return replace(SolverSignal.from_dict(told), t_s=t_s)
            told = _told_by_event(event)
            return told and replace(told, source=source, t_s=t_s)
    if source == "stderr" or line.startswith(("ERROR", "Error:", "error:", "HTTP ", "HTTPError", "RateLimitError")):
        told = _told(line)
        return told and replace(told, source=source, t_s=t_s)
    return None


def _waited(signals: Sequence[SolverSignal], lines: Sequence[float], ended: float) -> float:
    """How long the solver waited for its provider (s): from each refusal to the next line it printed, or its end."""
    waited = until = 0.0
    for t in sorted(signal.t_s for signal in signals):
        after = lines[at] if (at := bisect_right(lines, t)) < len(lines) else max(t, ended)
        waited, until = waited + max(0.0, after - max(t, until)), max(after, until)
    return round(waited, 1)


def summarize_upstream(signals: Sequence[SolverSignal], lines: Sequence[float] | None = None,
                       ended: float = 0.0) -> dict | None:
    """What a finished trial's output says of the provider: the worst it reported (`kind`), whether that is final
    (`fatal`), and how long the solver waited for it, by when it printed its `lines` and `ended`."""
    if not signals:
        return None
    worst = min(signals, key=lambda s: (not s.fatal, list(SignalKind).index(s.kind)))
    return {
        "kind": str(worst.kind),
        "fatal": worst.fatal,
        "count": len(signals),
        "waited_s": None if lines is None else _waited(signals, lines, ended),
        "provider": next((s.provider for s in reversed(signals) if s.provider), None),
        "detail": worst.detail,
        "sources": sorted({s.source for s in signals}),
    }
