#!/usr/bin/env python3
"""Minimal HTTP/JSON policy client injected into `--solver policy://HOST:PORT` boxes.

Runs inside the fenced solver box with `internet: false` and `reach: [host:PORT]` (so the box can reach ONLY the
robot and the single policy server through RTB's proxy).

Protocol:
  POST $POLICY_URL  (JSON body: {"prompt": str, "status": dict, "robot_host": str, "step": int})
  <- JSON reply:
     {"close": true}                      # closes the current task via `rtb-task close`
     {"report": "answer"}                 # reports an inspection answer via `rtb-task report`
     {"usage": {"usd": ..., ...}}         # reports token/cost usage via `rtb-task usage`
     {"sleep_s": 0.2}                     # optional pause before next poll (default 0.2 s)
     {"done": true}                       # exit loop cleanly
"""

from __future__ import annotations

import email.utils
import json
import os
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request

RETRYABLE_STATUS = frozenset({429, 502, 503, 504})
MAX_ATTEMPTS = 6
MAX_RETRY_WAIT_S = 60.0


def _rtb_task(*args: str) -> dict:
    done = subprocess.run(["rtb-task", *args], capture_output=True, text=True)
    try:
        return json.loads(done.stdout)
    except ValueError:
        return {"ok": False, "raw": done.stdout, "stderr": done.stderr, "returncode": done.returncode}


def _parse_retry_after(headers) -> float | None:
    if headers is None:
        return None
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if not raw:
        return None
    text = str(raw).strip()
    try:
        val = float(text)
        return max(0.0, min(MAX_RETRY_WAIT_S, val))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(text)
        if dt is not None:
            return max(0.0, min(MAX_RETRY_WAIT_S, dt.timestamp() - time.time()))
    except (TypeError, ValueError, OverflowError):
        pass
    return None


def _backoff(attempt: int, retry_after: float | None = None) -> float:
    if retry_after is not None:
        return max(0.05, min(MAX_RETRY_WAIT_S, retry_after * random.uniform(1.0, 1.15)))
    cap = min(30.0, 0.5 * (2 ** max(0, attempt - 1)))
    return max(0.05, random.uniform(0.5 * cap, cap))


def _post(url: str, payload: dict, timeout_s: float = 30.0, *, step: int = 0) -> dict:
    body = json.dumps(payload).encode("utf-8")
    last_exc: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            last_exc = exc
            code = getattr(exc, "code", 0)
            if code not in RETRYABLE_STATUS or attempt == MAX_ATTEMPTS:
                if code in RETRYABLE_STATUS:
                    kind = "rate_limit" if code == 429 else "overloaded"
                    ra = _parse_retry_after(exc.headers)
                    args = ["signal", kind, "provider=policy", f"detail=HTTP {code}"]
                    if ra is not None:
                        args.append(f"retry_after={ra:.2f}")
                    _rtb_task(*args)
                raise
            ra = _parse_retry_after(exc.headers)
            wait = _backoff(attempt, ra)
            kind = "rate_limit" if code == 429 else "overloaded"
            print(json.dumps({
                "step": step, "event": "policy_throttle", "status": code,
                "attempt": attempt, "retry_after_s": round(wait, 3), "error": str(exc),
            }), flush=True)
            _rtb_task("signal", kind, f"retry_after={wait:.2f}", "provider=policy", f"detail=HTTP {code}")
            if _rtb_task("status").get("over"):
                return {"done": True}
            time.sleep(wait)
        except (OSError, urllib.error.URLError, TimeoutError) as exc:
            last_exc = exc
            if attempt == MAX_ATTEMPTS:
                raise
            wait = _backoff(attempt)
            print(json.dumps({
                "step": step, "event": "policy_retry", "attempt": attempt,
                "wait_s": round(wait, 3), "error": str(exc),
            }), flush=True)
            if _rtb_task("status").get("over"):
                return {"done": True}
            time.sleep(wait)
    assert last_exc is not None
    raise last_exc


def _read_robot_state(robot_host: str) -> dict | None:
    """Best-effort read of the robot's LAN HTTP `/state` endpoint when exposed (zero failure on non-HTTP robots)."""
    if not robot_host:
        return None
    port = os.environ.get("ROBOT_HTTP_PORT", "8080")
    try:
        with urllib.request.urlopen(f"http://{robot_host}:{port}/state", timeout=0.4) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else None
    except Exception:
        return None


def _dispatch_wire_action(robot_host: str, action: dict) -> bool:
    """Forward a policy action dict (`verb`: `move_by_speed`, `drive_ackermann`, `set_joints`, `grip`, `land`, `stop`)
    to the robot over its LAN wire (HTTP REST `:8080`, MAVLink2 UDP `:14550`, or LeRobot ZMQ `:5555`)."""
    if not robot_host or not isinstance(action, dict):
        return False
    proto = os.environ.get("ROBOT_WIRE_PROTOCOL", "").lower()
    verb = str(action.get("verb", ""))
    # 1. Explicit or probed HTTP REST wire
    if proto in ("", "http"):
        port = os.environ.get("ROBOT_HTTP_PORT", "8080")
        route_map = {
            "move_by_speed": "/cmd_vel",
            "drive_ackermann": "/ackermann",
            "set_joints": "/joints",
            "grip": "/gripper",
            "land": "/land",
            "stop": "/stop",
        }
        path = route_map.get(verb)
        if path:
            try:
                req = urllib.request.Request(
                    f"http://{robot_host}:{port}{path}",
                    data=json.dumps(action).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=0.6):
                    return True
            except Exception:
                if proto == "http":
                    return False
    # 2. LeRobot ZMQ wire (:5555)
    if proto == "lerobot" or any(k.endswith(".pos") or k.endswith(".vel") for k in action):
        try:
            import zmq  # type: ignore[import-not-found]

            ctx = zmq.Context.instance()
            s = ctx.socket(zmq.PUSH)
            s.setsockopt(zmq.LINGER, 100)
            s.connect(f"tcp://{robot_host}:{os.environ.get('ROBOT_ZMQ_CMD_PORT', '5555')}")
            s.send_string(json.dumps(action))
            s.close()
            return True
        except Exception:
            return False
    return False


def main() -> int:
    url = os.environ.get("POLICY_URL", "")
    if not url:
        print(json.dumps({"error": "POLICY_URL not set"}), flush=True)
        return 2
    prompt = sys.stdin.read()
    robot_host = os.environ.get("ROBOT_HOST", "")
    step = 0
    task_number = None
    waiting_for_next = False
    while True:
        status = _rtb_task("status")
        if status.get("ok") is False:
            print(json.dumps({"step": step, "event": "status_error", "status": status}), flush=True)
            return 1
        if status.get("over"):
            print(json.dumps({"step": step, "event": "over", "status": status}), flush=True)
            return 0
        task = status.get("task") or {}
        number = task.get("n")
        if task.get("closed") or (waiting_for_next and number in (None, task_number)):
            # The world keeps moving during judging. Status releases the next numbered task.
            time.sleep(0.05)
            continue
        if number is not None and number != task_number:
            if number != 1:
                prompt = task["say"]
            task_number = number
            waiting_for_next = False
        obs = _read_robot_state(robot_host)
        payload = {"prompt": prompt, "status": status, "robot_host": robot_host, "step": step}
        if obs is not None:
            payload["observation"] = obs
        try:
            reply = _post(url, payload, step=step)
        except (OSError, urllib.error.URLError, ValueError) as exc:
            print(json.dumps({"step": step, "event": "policy_error", "error": str(exc)}), flush=True)
            return 1
        print(json.dumps({"step": step, "event": "reply", "reply": reply}), flush=True)
        act = reply.get("action") or reply.get("command")
        if isinstance(act, dict):
            _dispatch_wire_action(robot_host, act)
        elif isinstance(reply.get("actions"), list):
            for a_item in reply["actions"]:
                if isinstance(a_item, dict):
                    _dispatch_wire_action(robot_host, a_item)
        if usage := reply.get("usage"):
            if isinstance(usage, dict):
                _rtb_task("usage", *(f"{k}={v}" for k, v in usage.items() if v is not None))
        if (answer := reply.get("report")) is not None:
            _rtb_task("report", str(answer))
        if reply.get("close"):
            closed = _rtb_task("close", str(task_number)) if task_number is not None else _rtb_task("close")
            print(json.dumps({"step": step, "event": "closed", "result": closed}), flush=True)
            if closed.get("more"):
                waiting_for_next = True
            elif not closed.get("ok"):
                if closed.get("task") is None or closed["task"] == task_number:
                    return 1
            else:
                return 0
        elif reply.get("done"):
            return 0
        step += 1
        time.sleep(max(0.02, float(reply.get("sleep_s", 0.2))))


if __name__ == "__main__":
    sys.exit(main())
