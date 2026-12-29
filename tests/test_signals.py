"""What RTB hears of a provider's rate limits, spent quotas and overloads in what a solver prints
(rtb/box/signals.py)."""

from __future__ import annotations

import json

import pytest

from rtb.box.signals import SignalKind, SolverSignal, inspect_line, parse_retry_after, summarize_upstream

LIMITED, SPENT, BUSY = SignalKind.RATE_LIMIT, SignalKind.QUOTA_EXHAUSTED, SignalKind.OVERLOADED


@pytest.mark.parametrize("said, seconds", [
    ("Retry-After: 36", 36.0),
    ("retry-after: 36 429", 36.0),  # the number after it is something else
    ("You've exceeded the rate limit, please slow down and try again after 60.616 seconds.", 60.616),
    ("Please retry in 1500ms", 1.5),
    ("Usage limit reached, resets in 4h 12m", 4 * 3600 + 12 * 60),
    ("or try again in 3 days 4 hours and 12 minutes.", (3 * 24 + 4) * 3600 + 12 * 60),
    ("No duration mentioned here", None)])
def test_the_wait_a_provider_asks_for_is_read_from_its_words(said, seconds):
    assert parse_retry_after(said) == (None if seconds is None else pytest.approx(seconds))


def retry(status, wait_ms, error) -> dict:
    """Claude Code's word of a call it retries: code.claude.com/docs/en/headless (`system/api_retry`)."""
    return {"type": "system", "subtype": "api_retry", "attempt": 1, "max_retries": 10, "retry_delay_ms": wait_ms,
            "error_status": status, "error": error}


def failed(message: str, **error) -> dict:
    return {"type": "error", "error": {"type": "rate_limit_error", "message": message, **error}}


def result(said: str) -> dict:
    """Claude Code's last event of a run that a limit ended: code.claude.com/docs/en/errors."""
    return {"type": "result", "subtype": "success", "is_error": True, "result": said}


@pytest.mark.parametrize("line, source, heard", [  # heard: its kind, the wait, and whether it is fatal; or nothing
    ('ERROR codex_api::endpoint::responses: error=http 429 Too Many Requests: Some({"error": {"message": "You\'ve '
     'exceeded the rate limit, try again after 42.5 seconds.", "code": "rate_limit_exceeded"}})', "stderr",
     (LIMITED, 42.5, False)),
    ("ERROR: HTTP 429 Too Many Requests: usage limit reached, resets in 4h 30m", "stderr", (SPENT, 4.5 * 3600, True)),
    ('ERROR: some/model: HTTP 402: {"error":{"message":"Insufficient credits. Add more using https://openrouter.ai/'
     'settings/credits","code":402}}', "stderr", (SPENT, None, True)),
    ({"error": {"message": "Insufficient credits", "code": 402}}, "stdout", (SPENT, None, True)),
    (failed("Rate limit exceeded, retry-after: 18"), "stdout", (LIMITED, 18.0, False)),
    (failed("Workspace spend limit reached", code="enforced_spend_limit_reached"), "stdout", (SPENT, None, True)),
    (retry(429, 1500, "rate_limit"), "stdout", (LIMITED, 1.5, False)),
    (retry(529, 32000, "overloaded"), "stdout", (BUSY, 32.0, False)),
    (retry(401, 500, "authentication_failed"), "stdout", None),  # it still retries: no refusal for good
    (retry(None, 500, "unknown"), "stdout", None),
    (result("You've hit your session limit · resets 3:45pm"), "stdout", (SPENT, None, True)),
    (result("You've hit your org's monthly spend limit"), "stdout", (SPENT, None, True)),
    ({"type": "turn.completed", "usage": {"input_tokens": 100}}, "stdout", None),
    ("Checking if HTTP 429 handling works in my robot script", "stdout", None),  # an agent's own words, or its code
    ("def handle_rate_limit(): return 429", "stdout", None),
    ("rtb-task: no answer on /run/rtb/tasks: [Errno 104] Connection reset by peer", "stderr", None)])
def test_a_solvers_output_tells_of_its_providers_limits_and_nothing_else(line, source, heard):
    signal = inspect_line(line if isinstance(line, str) else json.dumps(line), source=source)
    if heard is None:
        assert signal is None
    else:
        assert (signal.kind, signal.retry_after_s, signal.fatal) == heard
        assert "codex" not in str(line) or signal.provider == "openai"


def test_a_line_of_rtb_task_signal_is_heard_as_the_solvers_own_word():
    told = {"kind": "rate_limit", "retry_after_s": 12.0, "provider": None, "detail": "busy", "fatal": False,
            "requested_fatal": True, "source": "task_channel", "t_s": 3.0}
    sig = inspect_line(json.dumps({"ok": True, "signal": told}), t_s=1.5)
    assert (sig.kind, sig.retry_after_s, sig.source, sig.fatal) == (LIMITED, 12.0, "task_channel", False)


def test_the_gravest_that_a_provider_said_is_what_a_trial_is_marked_with():
    told = [inspect_line(f"ERROR: {said}", source="stderr") for said in ("HTTP 529", "HTTP 429", "HTTP 503")]
    said = summarize_upstream(told)
    assert (said["kind"], said["fatal"], said["count"]) == ("rate_limit", False, 3)
    assert summarize_upstream([*told, inspect_line("ERROR: 401 unauthorized", source="stderr")])["fatal"]
    assert summarize_upstream([]) is None


@pytest.mark.parametrize("refused, lines, waited", [
    ([5.0], [1.0, 5.0, 17.5, 40.0], 12.5),  # to the next line it printed
    ([5.0, 6.0, 9.0], [1.0, 5.0, 6.0, 9.0, 20.0], 15.0), ([5.0, 5.0, 6.0], [1.0, 20.0], 15.0),  # one wait, told thrice
    ([5.0, 30.0], [5.0, 8.0, 30.0], 33.0), ([5.0], [], 55.0)])  # to its end
def test_how_long_a_solver_waited_is_told_by_what_it_printed_next(refused, lines, waited):
    said = [SolverSignal(LIMITED, t_s=t) for t in refused]
    assert summarize_upstream(said, lines, 60.0)["waited_s"] == waited
