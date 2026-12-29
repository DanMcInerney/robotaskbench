#!/bin/sh
# Keep the agent's stream intact on stdout and emit rtb-final-usage live, so a stop at the trial's end never drops
# measured usage.
# The empty file that `agy login` leaves beside a login: without it, agy asks to sign in.
touch "$HOME/.gemini/antigravity-cli/antigravity-oauth-token-unified-session"
status=$(mktemp) || exit 1
trap 'rm -f "$status"' EXIT
{ agy -p="$(cat)" --model "${MODEL:-gemini-4-neon-xhigh}" --dangerously-skip-permissions --new-project \
      --output-format stream-json --print-timeout 0 < /dev/null
  echo $? > "$status"; } | python3 -c '
import json
import sys

sys.stdin.reconfigure(errors="replace")
spent = dict.fromkeys(("turns", "tool_calls", "tokens_in", "tokens_cached_in", "tokens_out"), 0)
for line in sys.stdin:
    sys.stdout.write(line)
    sys.stdout.flush()
    try:
        step = json.loads(line).get("step_update") or {}
    except (ValueError, RecursionError, AttributeError):
        continue
    if step.get("state") != "DONE":
        continue
    spent["tool_calls"] += step.get("step_type") == "tool"
    if used := step.get("usage"):  # one call of the model. What it read from its cache is counted apart
        spent["turns"] += 1
        spent["tokens_in"] += used["input_tokens"] + used["cache_read_tokens"]
        spent["tokens_cached_in"] += used["cache_read_tokens"]
        spent["tokens_out"] += used["output_tokens"]
        print("\nrtb-final-usage " + json.dumps(spent), file=sys.stderr, flush=True)
'
rc=$(cat "$status")
exit "${rc:-1}"
