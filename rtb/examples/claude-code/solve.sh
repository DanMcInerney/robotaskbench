#!/bin/sh
# Keep the agent's stream intact on stdout. Its final usage can arrive after the world has exited.
events=$(mktemp) && status=$(mktemp) || exit 1
trap 'rm -f "$events" "$status"' EXIT
set --
if [ -n "$EFFORT" ]; then set -- --effort "$EFFORT"; fi
{ claude -p "$@" --dangerously-skip-permissions --model "${MODEL:-haiku}" --max-budget-usd "${MAX_USD:-1}" \
    --output-format stream-json --verbose
  echo $? > "$status"; } | tee "$events"
python3 - "$events" <<'PY'
import json
import sys

# A monitor can resume the session. Each result covers one group of turns, while dollars
# (and modelUsage, which we don't add) cover the session to date.
seen, costs = set(), {}
spent = dict.fromkeys(("turns", "tokens_in", "tokens_cached_in", "tokens_out"), 0)


def add(key, value):
    if type(value) is not int or value < 0:
        spent[key] = None
    elif spent[key] is not None:
        spent[key] += value


for line in open(sys.argv[1], errors="replace"):
    try:
        event = json.loads(line)
    except (ValueError, RecursionError):
        continue
    if not isinstance(event, dict) or event.get("type") != "result":
        continue
    uid = event.get("uuid")
    if isinstance(uid, str) and uid:
        if uid in seen:
            continue
        seen.add(uid)
    session = event.get("session_id")
    costs[session if isinstance(session, str) else None] = event.get("total_cost_usd")
    usage = event["usage"] if isinstance(event.get("usage"), dict) else {}
    add("turns", event.get("num_turns"))
    add("tokens_in", usage.get("input_tokens"))
    add("tokens_in", usage.get("cache_creation_input_tokens", 0))
    add("tokens_in", usage.get("cache_read_input_tokens", 0))
    add("tokens_cached_in", usage.get("cache_read_input_tokens"))
    add("tokens_out", usage.get("output_tokens"))

if costs:
    if all(type(v) in (int, float) and v >= 0 for v in costs.values()):
        spent["usd"] = sum(costs.values())
    print("\nrtb-final-usage " + json.dumps(spent), file=sys.stderr)
PY
exit "$(cat "$status")"
