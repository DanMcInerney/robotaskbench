"""Shared HTTP JSON POST client with Retry-After parsing and exponential backoff.

Engine-free (stdlib only). Used by host-side policy/VLA/fleet HTTP clients (`rtb/integrations/vla.py`,
`rtb/trial/step_locked.py`, `rtb/bench/http_worker.py`).
"""

from __future__ import annotations

import email.utils
import json
import time
import urllib.error
import urllib.request
from typing import Any

RETRYABLE_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504, 529})


def parse_retry_after_s(headers: Any, *, cap_s: float = 60.0) -> float | None:
    """Parse HTTP `Retry-After` (delta-seconds or RFC 7231 HTTP-date) into clamped non-negative seconds."""
    if headers is None or not hasattr(headers, "get"):
        return None
    val = headers.get("Retry-After") or headers.get("retry-after")
    if not val:
        return None
    text = str(val).strip()
    try:
        return max(0.0, min(cap_s, float(text)))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(text)
        if dt is not None:
            return max(0.0, min(cap_s, dt.timestamp() - time.time()))
    except (TypeError, ValueError, OverflowError):
        pass
    return None


def post_json_with_retry(
    url: str,
    payload: dict[str, Any],
    *,
    timeout_s: float = 15.0,
    max_retries: int = 4,
    base_backoff_s: float = 0.3,
    max_backoff_s: float = 15.0,
    headers: dict[str, str] | None = None,
) -> Any:
    """POST JSON `payload` to `url` with Retry-After and capped exponential backoff on transient failures."""
    data = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    last_err: Exception | None = None
    for attempt in range(max(1, max_retries + 1)):
        req = urllib.request.Request(url, data=data, headers=req_headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code not in RETRYABLE_HTTP_CODES or attempt >= max_retries:
                raise
            ra = parse_retry_after_s(exc.headers, cap_s=max_backoff_s)
            delay = ra if ra is not None else min(max_backoff_s, base_backoff_s * (2.0 ** attempt))
            time.sleep(min(max_backoff_s, max(0.05, delay)))
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt >= max_retries:
                raise
            delay = min(max_backoff_s, base_backoff_s * (2.0 ** attempt))
            time.sleep(max(0.05, delay))
    assert last_err is not None
    raise last_err
