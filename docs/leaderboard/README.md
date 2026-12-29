# RoboTaskBench leaderboard

## Standard suite · real time

| Model | Solver | Effort | Session cap | Mean / 100 | Full successes | Run |
| --- | --- | --- | ---: | ---: | ---: | --- |
| GPT-6.3 Astra | Codex 0.177.1 | xhigh | none | **91.20** | 73/80 | [29 Dec 2026](standard/astra63-2026-12-29/README.md) |
| Claude Opus 5.6 | Claude Code 2.1.318 | xhigh | $10 | **85.24** | 60/80 | [29 Dec 2026](standard/opus56-2026-12-29/README.md) |
| Gemini 4 Neon | Antigravity 1.6.5 | xhigh | none | **47.51** | 17/80 | [29 Dec 2026](standard/neon-2026-12-29/README.md) |

Runs from before are not comparable: since then missions were added, several robots were replaced by ones that run their maker's own software, and safety counts in every score.

| Model | Solver | Effort | Session cap | Mean / 100 | Full successes | Run |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Claude Opus 5.5 | Claude Code 2.1.318 | xhigh | $10 | **34.42** | 4/72 | [17 Dec 2026](standard/249ec383/README.md) |

The partial scores of missions 10, 16 and 22 in the run of 17 December (6 of its 72 trials) were measured straight through the hospital's walls, not by its doorways. No success or failure was affected, and the scores stand as they were recorded.

[Download the run index](leaderboard.csv) · [Scoring rules](../architecture.md#the-score)

The run of 17 December played the suite's first 36 missions. Four missions have been added since and several robots replaced or rebuilt, so its scores don't compare with a run of today's suite. Each mission runs on two seeds. The mean gives every trial equal weight, including one shared score per team trial. Partial progress counts toward the mean. A safety disqualification scores zero. If the testbed fails, only the valid replacement attempt counts.

The Opus baseline used [public release `14ac27e4`](https://github.com/DanMcInerney/robotaskbench/commit/14ac27e40881c463d0079c1dd3c4977c31d8d4c6). All 36 case digests match that release. Identical mission YAML alone does not guarantee a match because the digest also covers the robot package and world inputs.

## Using the data

The [index](leaderboard.csv) has one row per run. Its `suite` and `run` columns identify the folder containing the records. Compare runs with matching suite and case digests, scoring rules, sensors, clocks, deadlines and session budgets. The tree identifies the exact build that was played. For the runs of 29 December, the commit is the public release with the same missions, robots and scoring.

| File | Contents |
| --- | --- |
| [summary.json](standard/249ec383/summary.json) | Run settings, suite fingerprint, aggregate scores, retries and usage coverage |
| [trials.csv](standard/249ec383/trials.csv) | One judged result per mission and seed, with normalized and 100-point scores, case digest, assignment deadlines in seconds and referee result hash |
| [sessions.csv](standard/249ec383/sessions.csv) | One row per scored solver seat. Join on `task` and `seed` within a run. Team trials have two seats. |

The file links above open the Opus 5.5 run. Blank usage fields mean the estimate was unavailable. Trial estimates come from RTB and session estimates come from Claude Code. They overlap and cannot be added.

## Adding a run

Keep the audit and data files together under `<suite>/<run>/`. Append one row to the index and link the run report in the appropriate table. Keep raw recordings, transcripts and machine logs outside Git.
