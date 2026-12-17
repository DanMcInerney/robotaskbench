"""Unit tests for zero-MITM upstream rate-limit/quota/overload signal detection (`rtb/box/signals.py`)."""

from __future__ import annotations

import json

import pytest

from rtb.box.signals import SignalKind, inspect_line, parse_retry_after, summarize_upstream


def test_parse_retry_after_extracts_headers_seconds_ms_and_hours():
    assert parse_retry_after("Retry-After: 36") == 36.0
    assert parse_retry_after("You've exceeded the rate limit, please slow down and try again after 60.616 seconds.") == pytest.approx(60.616)
    assert parse_retry_after("Please retry in 1500ms") == pytest.approx(1.5)
    assert parse_retry_after("Usage limit reached, resets in 4h 12m") == pytest.approx(4 * 3600 + 12 * 60)
    assert parse_retry_after("No duration mentioned here") is None


def test_codex_429_stderr_and_json_events():
    stderr_line = (
        'ERROR codex_api::endpoint::responses: error=http 429 Too Many Requests: '
        'Some({"error": {"message": "You\'ve exceeded the rate limit, try again after 42.5 seconds.", "code": "rate_limit_exceeded"}})'
    )
    sig = inspect_line(stderr_line, source="stderr")
    assert sig is not None
    assert sig.kind is SignalKind.RATE_LIMIT
    assert sig.provider == "openai"
    assert sig.retry_after_s == pytest.approx(42.5)
    assert sig.fatal is False

    turn_ok = inspect_line(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 100}}), source="stdout")
    assert turn_ok is not None and turn_ok.kind is SignalKind.TURN_HEALTHY


def test_claude_stream_json_rate_limit_and_quota_events():
    rl_event = json.dumps({
        "type": "error",
        "error": {"type": "rate_limit_error", "message": "Rate limit exceeded, retry-after: 18"},
    })
    sig = inspect_line(rl_event, source="stdout")
    assert sig is not None
    assert sig.kind is SignalKind.RATE_LIMIT
    assert sig.retry_after_s == 18.0
    assert sig.fatal is False

    spend_cap = json.dumps({
        "type": "error",
        "error": {"type": "rate_limit_error", "code": "enforced_spend_limit_reached", "message": "Workspace spend limit reached"},
    })
    sig_cap = inspect_line(spend_cap, source="stdout")
    assert sig_cap is not None
    assert sig_cap.kind is SignalKind.QUOTA_EXHAUSTED
    assert sig_cap.fatal is True


def test_long_horizon_429_promoted_to_fatal_quota_exhausted():
    line = "ERROR: HTTP 429 Too Many Requests: usage limit reached, resets in 4h 30m"
    sig = inspect_line(line, source="stderr")
    assert sig is not None
    assert sig.kind is SignalKind.QUOTA_EXHAUSTED
    assert sig.fatal is True
    assert sig.retry_after_s == pytest.approx(4.5 * 3600)


def test_stdout_prose_does_not_false_positive():
    # Agent printing Python code or prose mentioning "429" on stdout must NOT trigger a throttle signal
    assert inspect_line("Checking if HTTP 429 handling works in my robot script", source="stdout") is None
    assert inspect_line("def handle_rate_limit(): return 429", source="stdout") is None


def test_summarize_upstream_distinguishes_recovered_vs_unrecovered():
    sig = inspect_line("ERROR: exceeded retry limit, last status: 429 Too Many Requests", source="stderr")
    assert sig is not None

    recovered = summarize_upstream([sig], exit_code=0, stopped=None)
    assert recovered is not None and recovered["unrecovered"] is False

    failed = summarize_upstream([sig], exit_code=1, stopped=None)
    assert failed is not None and failed["unrecovered"] is True and failed["kind"] == "rate_limit"

    timed_out = summarize_upstream([sig], exit_code=None, stopped="allowance")
    assert timed_out is not None and timed_out["unrecovered"] is True
