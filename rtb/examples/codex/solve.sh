#!/bin/sh
# Keep the agent's stream intact on stdout and emit rtb-final-usage live as turns finish,
# so a background child holding stdout open or a post-trial stop never drops measured usage.
status=$(mktemp) || exit 1
trap 'rm -f "$status"' EXIT
{ codex exec --json --skip-git-repo-check --dangerously-bypass-approvals-and-sandbox \
      -m "${MODEL:-gpt-6.2-sol}" -c "model_reasoning_effort=\"${EFFORT:-xhigh}\"" -
  echo $? > "$status"; } | python3 -c '
import json
import sys

TOOLS = ("command_execution", "file_change", "mcp_tool_call", "web_search")  # an item of these kinds is a tool call
sys.stdin.reconfigure(errors="replace")
turns, tools, last, emitted_tools = 0, 0, None, -1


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
if last is not None and tools != emitted_tools:
    emit()
'
rc=$(cat "$status")
exit "${rc:-1}"
