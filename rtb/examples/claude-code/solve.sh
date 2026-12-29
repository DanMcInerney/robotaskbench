#!/bin/sh
# Keep the agent's stream intact on stdout and emit rtb-final-usage live, so a background child holding stdout open
# never drops measured usage. The whole count and the dollars come as a group of turns ends, which for a solver stopped
# at the limit is never: what it had read by then is told as it goes, and what it wrote and cost stay unknown.
# A refused call (429, 529) is made again for as long as the trial lasts, where 10 tries are Claude Code's own limit. A
# plan whose limit is more than a minute from its reset ends it.
# Its login brings none of its owner's account: no connectors (mail, calendar, files) and no skills kept there.
export CLAUDE_CODE_RETRY_WATCHDOG=1 CLAUDE_CODE_RETRY_WATCHDOG_MAX_USAGE_LIMIT_WAIT_MS=60000
status=$(mktemp) || exit 1
trap 'rm -f "$status"' EXIT
set --
if [ -n "$EFFORT" ]; then set -- --effort "$EFFORT"; fi
if [ -n "$MAX_USD" ]; then set -- "$@" --max-budget-usd "$MAX_USD"; fi
{ claude -p "$@" --dangerously-skip-permissions --model "${MODEL:-haiku}" \
    --settings '{"disableClaudeAiConnectors": true, "syncClaudeAiSkills": false}' --output-format stream-json --verbose
  echo $? > "$status"; } | python3 -c '
import json
import sys

# A monitor can resume the session. Each result covers one group of turns, while dollars
# (and modelUsage, which we do not add) cover the session to date.
sys.stdin.reconfigure(errors="replace")
seen, costs, unended = set(), {}, {}  # unended: the usage of each message since the last result, by its id
spent = dict.fromkeys(("turns", "tokens_in", "tokens_cached_in", "tokens_out"), 0)


def add(key, value):
    if type(value) is not int or value < 0:
        spent[key] = None
    elif spent[key] is not None:
        spent[key] += value


def tell(out):
    print("\nrtb-final-usage " + json.dumps(out), file=sys.stderr, flush=True)


def read_so_far(*kinds):
    counts = [spent["tokens_in" if len(kinds) > 1 else "tokens_cached_in"]]
    counts += [usage.get(kind, 0) for usage in unended.values() for kind in kinds]
    return sum(counts) if all(type(n) is int and n >= 0 for n in counts) else None


for line in sys.stdin:
    sys.stdout.write(line)
    sys.stdout.flush()
    try:
        event = json.loads(line)
    except (ValueError, RecursionError):
        continue
    if not isinstance(event, dict):
        continue
    if event.get("type") == "assistant" and isinstance(event.get("message"), dict):
        message = event["message"]
        if isinstance(message.get("id"), str) and isinstance(message.get("usage"), dict):
            unended[message["id"]] = message["usage"]  # one event for each block of a message, each with its usage
            tell({"tokens_in": read_so_far("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"),
                  "tokens_cached_in": read_so_far("cache_read_input_tokens")})
    if event.get("type") != "result":
        continue
    unended.clear()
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
    tell(out)
'
rc=$(cat "$status")
exit "${rc:-1}"
