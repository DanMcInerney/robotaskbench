#!/bin/sh
# Keep the agent's stream intact on stdout and emit rtb-final-usage live, so a background child holding stdout open
# or a stop at the trial's end never drops measured usage. Codex prints its count only when a turn ends, which for a
# solver stopped at the limit is never: its session file has the count after each call of the model.
status=$(mktemp) && said=$(mktemp) || exit 1
trap 'rm -f "$status" "$said"' EXIT
# Codex gives up on a provider that goes on refusing its calls (429, 5xx): its session is resumed, for as long as the
# trial lasts. A spent plan or a refused login ends it. Its login brings none of its owner's account: no apps, no plugins.
REFUSED='"turn[.]failed".*(status:? (429|5[0-9][0-9])|stream disconnected|high demand|at capacity)'
set -- -
{ while { codex exec --json --skip-git-repo-check --dangerously-bypass-approvals-and-sandbox \
              -c features.apps=false -c features.plugins=false -m "${MODEL:-gpt-6.2-sol}" -c "model_reasoning_effort=\"${EFFORT:-xhigh}\"" "$@"
          echo $? > "$status"; } | tee "$said"; tail -n 1 "$said" | grep -qE "$REFUSED"; do
    sleep 5
    set -- resume "$(sed -n 's/.*"thread_id":"\([^"]*\)".*/\1/p' "$said" | head -n 1)" "Go on."
  done; } | python3 -c '
import glob
import json
import os
import sys

SESSIONS = os.path.join(os.environ.get("CODEX_HOME") or os.path.expanduser("~/.codex"), "sessions/*/*/*/*.jsonl")
TOOLS = ("command_execution", "file_change", "mcp_tool_call", "web_search")  # an item of these kinds is a tool call
sys.stdin.reconfigure(errors="replace")
turns, tools, last, emitted_tools = 0, 0, None, -1
session, unread = None, b""


def so_far():
    """The count in the session file, if it has a new one."""
    global session, unread
    if session is None:
        found = glob.glob(SESSIONS)
        if not found:
            return None
        session = open(max(found, key=os.path.getmtime), "rb")
    *lines, unread = (unread + session.read()).split(b"\n")
    for line in reversed(lines):
        if b"total_token_usage" in line:
            try:
                return json.loads(line)["payload"]["info"]["total_token_usage"]
            except (ValueError, KeyError, TypeError):
                continue
    return None


def emit():
    spent = {"turns": turns, "tool_calls": tools, "tokens_in": last.get("input_tokens"),
             "tokens_cached_in": last.get("cached_input_tokens"), "tokens_out": last.get("output_tokens")}
    print("\nrtb-final-usage " + json.dumps(spent), file=sys.stderr, flush=True)


for line in sys.stdin:
    sys.stdout.write(line)
    sys.stdout.flush()
    try:
        event = json.loads(line)
    except (ValueError, RecursionError):
        continue
    if not isinstance(event, dict):
        continue
    if event.get("type") == "turn.completed":
        turns, last = turns + 1, event["usage"] if isinstance(event.get("usage"), dict) else {}
        emit()
        emitted_tools = tools
    elif event.get("type") == "item.completed" and isinstance(event.get("item"), dict) and event["item"].get("type") in TOOLS:
        tools += 1
        if (count := so_far()) is not None:
            last = count
            emit()
            emitted_tools = tools
if last is not None and tools != emitted_tools:
    emit()
'
rc=$(cat "$status")
exit "${rc:-1}"
