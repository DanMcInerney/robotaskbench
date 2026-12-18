#!/bin/sh
# Keep the agent's stream intact on stdout and emit rtb-final-usage live as receipts arrive,
# so a background child holding stdout open or a post-trial stop never drops measured usage.
status=$(mktemp) || exit 1
trap 'rm -f "$status"' EXIT
set --
if [ -n "$EFFORT" ]; then set -- --effort "$EFFORT"; fi
{ claude -p "$@" --dangerously-skip-permissions --model "${MODEL:-haiku}" --max-budget-usd "${MAX_USD:-1}" \
    --output-format stream-json --verbose
  echo $? > "$status"; } | python3 -c '
import json
import sys

# A monitor can resume the session. Each result covers one group of turns, while dollars
# (and modelUsage, which we do not add) cover the session to date.
sys.stdin.reconfigure(errors="replace")
seen, costs = set(), {}
spent = dict.fromkeys(("turns", "tokens_in", "tokens_cached_in", "tokens_out"), 0)


def add(key, value):
    if type(value) is not int or value < 0:
        spent[key] = None
    elif spent[key] is not None:
        spent[key] += value


for line in sys.stdin:
    sys.stdout.write(line)
    sys.stdout.flush()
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
    out = dict(spent)
    if all(type(v) in (int, float) and v >= 0 for v in costs.values()):
        out["usd"] = sum(costs.values())
    print("\nrtb-final-usage " + json.dumps(out), file=sys.stderr, flush=True)
'
rc=$(cat "$status")
exit "${rc:-1}"
