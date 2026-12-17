#!/usr/bin/env python3
"""rtb-task: the task channel, for a shell.

    rtb-task status              the time, the limit, whether your part is over, and the task given
    rtb-task task                the task given now: its number, its sentence, whether it is over
    rtb-task close [N]           you are done with task N (with no N, with the one given now)
    rtb-task radio [TEXT]        broadcast to peers or read received messages, when the task provides a radio
    rtb-task report ANSWER       your answer to a task that asks a question
    rtb-task usage usd=0.12 tokens_in=9000 ...
                                 what you have spent so far: tokens_in, tokens_out, tokens_cached_in, usd, turns,
                                 tool_calls; the last one sent counts
    rtb-task signal KIND [retry_after=N] [provider=NAME] [detail=TEXT]
                                 report upstream throttle/quota telemetry (rate_limit, overloaded, quota_exhausted,
                                 auth_error, transient_network, turn_healthy) so RTB adapts fleet concurrency
    rtb-task '{"op": "status"}'  any request, as its JSON

It prints the answer, one JSON object, and exits 0; 1 when the request was refused (`"ok": false`); 2 when there was
no answer. The channel is the Unix socket at $RTB_TASKS: a program may speak to it itself, one JSON object a line each
way.
"""
import json
import os
import socket
import sys

ANSWER_S = 10.0
COUNTS = ("tokens_in", "tokens_out", "tokens_cached_in", "turns", "tool_calls")


def request(argv):
    if len(argv) == 1 and argv[0].lstrip().startswith("{"):
        return json.loads(argv[0])
    op, rest = argv[0], argv[1:]
    if op == "radio":
        return {"op": op, **({"text": " ".join(rest)} if rest else {})}
    if op in ("status", "task") and not rest:
        return {"op": op}
    if op == "close" and len(rest) <= 1:
        return {"op": "close", **({"task": int(rest[0])} if rest else {})}
    if op == "report" and rest:
        return {"op": "report", "answer": " ".join(rest)}
    if op == "usage" and rest:
        spent = {}
        for item in rest:
            name, eq, value = item.partition("=")
            if not eq:
                raise ValueError("usage takes NAME=NUMBER, got %r" % item)
            spent[name] = int(value) if name in COUNTS else float(value)
        return {"op": "usage", **spent}
    if op == "signal" and rest:
        msg = {"op": "signal", "kind": rest[0]}
        for item in rest[1:]:
            name, eq, value = item.partition("=")
            if not eq:
                raise ValueError("signal options take NAME=VALUE, got %r" % item)
            if name in ("retry_after", "retry_after_s"):
                msg["retry_after_s"] = float(value)
            elif name == "fatal":
                msg["fatal"] = value.strip().lower() in ("1", "true", "yes")
            else:
                msg[name] = value
        return msg
    raise ValueError("no such request: %s" % " ".join(argv))


def ask(msg, path):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(ANSWER_S)
        sock.connect(path)
        sock.sendall(json.dumps(msg).encode("utf-8") + b"\n")
        got = b""
        while not got.endswith(b"\n"):
            more = sock.recv(65536)
            if not more:
                break
            got += more
    return json.loads(got)


def main(argv):
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__.strip())
        return 0 if argv else 2
    try:
        msg = request(argv)
    except ValueError as why:
        print("rtb-task: %s" % why, file=sys.stderr)
        return 2
    path = os.environ.get("RTB_TASKS")
    if not path:
        print("rtb-task: RTB_TASKS is not set: this is no trial's computer", file=sys.stderr)
        return 2
    try:
        answer = ask(msg, path)
    except (OSError, ValueError) as why:
        print("rtb-task: no answer on %s: %s" % (path, why), file=sys.stderr)
        return 2
    print(json.dumps(answer))
    return 1 if isinstance(answer, dict) and answer.get("ok") is False else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
