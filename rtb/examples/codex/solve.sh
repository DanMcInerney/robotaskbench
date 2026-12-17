#!/bin/sh
# Keep the agent's stream intact on stdout. Its final usage can arrive after the world has exited.
events=$(mktemp) && status=$(mktemp) || exit 1
trap 'rm -f "$events" "$status"' EXIT
{ codex exec --json --skip-git-repo-check --dangerously-bypass-approvals-and-sandbox \
      -m "${MODEL:-gpt-6.2-sol}" -c "model_reasoning_effort=\"${EFFORT:-xhigh}\"" -
  echo $? > "$status"; } | tee "$events"
python3 - "$events" <<'PY'
import json
import sys

TOOLS = ("command_execution", "file_change", "mcp_tool_call", "web_search")  # an item of these kinds is a tool's call
turns, tools, last = 0, 0, None
for line in open(sys.argv[1], errors="replace"):
    try:
        event = json.loads(line)
    except (ValueError, RecursionError):
        continue
    if not isinstance(event, dict):
        continue
    if event.get("type") == "turn.completed":
        turns, last = turns + 1, event["usage"] if isinstance(event.get("usage"), dict) else {}
    elif event.get("type") == "item.completed" and isinstance(event.get("item"), dict) and event["item"].get("type") in TOOLS:
        tools += 1
if last is not None:
    spent = {"turns": turns, "tool_calls": tools, "tokens_in": last.get("input_tokens"),
             "tokens_cached_in": last.get("cached_input_tokens"), "tokens_out": last.get("output_tokens")}
    print("\nrtb-final-usage " + json.dumps(spent), file=sys.stderr)
PY
exit "$(cat "$status")"
