# RoboTaskBench leaderboard

## Standard suite · real time

| Model | Solver | Effort | Session cap | Mean / 100 | Full successes | Run |
| --- | --- | --- | ---: | ---: | ---: | --- |
| GPT-6.3 Astra | Codex 0.177.1 | xhigh | none | **91.20** | 73/80 | [29 Dec 2026](standard/astra63-2026-12-29/README.md) |
| Claude Opus 5.6 | Claude Code 2.1.318 | xhigh | $10 | **85.24** | 60/80 | [29 Dec 2026](standard/opus56-2026-12-29/README.md) |
| Gemini 4 Neon | Antigravity 1.6.5 | xhigh | none | **47.51** | 17/80 | [29 Dec 2026](standard/neon-2026-12-29/README.md) |

Each run covers 40 missions on seeds 0 and 1. The four team missions use two solver sessions per trial, giving 88 sessions and 80 equally weighted scores. Each team earns one shared score. The mean includes partial credit and safety penalties. A disqualification earns zero. If RTB voids an attempt, only a valid replacement counts.

[Download the run index](leaderboard.csv) · [Scoring rules](../architecture.md#the-score)

## Earlier suite

The 17 December run covered 36 missions. Four missions were added, several robots changed and safety penalties now affect every score. Keep this run separate from the 80-trial results.

| Model | Solver | Effort | Session cap | Mean / 100 | Full successes | Run |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Claude Opus 5.5 | Claude Code 2.1.318 | xhigh | $10 | **34.42** | 4/72 | [17 Dec 2026](standard/249ec383/README.md) |

The partial scores of missions 10, 16 and 22 in the run of 17 December (6 of its 72 trials) were measured straight through the hospital's walls, not by its doorways. No success or failure was affected, and the scores stand as they were recorded.

The Opus 5.5 baseline used [public release `14ac27e4`](https://github.com/DanMcInerney/robotaskbench/commit/14ac27e40881c463d0079c1dd3c4977c31d8d4c6). All 36 case digests match that release. Identical mission YAML alone does not guarantee a match because the digest also covers the robot package and world inputs.

## Using the data

The [index](leaderboard.csv) has one row per run. Follow `<suite>/<run>/` to its files. For 29 December, `commit` points to the public release with the same missions, robots and scoring. The tree identifies the build used for the run. Check clocks, deadlines, sensor configurations, case digests, scoring rules and session budgets before comparing results.

For the **29 December** runs, [summary.json](standard/astra63-2026-12-29/summary.json) gives the aggregate, void attempts and timing. [trials.csv](standard/astra63-2026-12-29/trials.csv) has one row per mission and seed. Multiply `score` by 100 for points. Use `success` to count completions. A low score can reflect a safety penalty on a completed task. The files also record attempts, provider refusals and the case digest used by the runner.

The **17 December** [summary](standard/249ec383/summary.json) and [trials](standard/249ec383/trials.csv) use an earlier format that includes `score_100`, assignment deadlines and referee result hashes. Join [sessions.csv](standard/249ec383/sessions.csv) on `task` and `seed`. Trial and session cost estimates overlap. Blank fields mean no estimate was available.

## Adding a run

Keep the audit and data files together under `<suite>/<run>/`. Append one row to the index and link the run report in the appropriate table. Keep raw recordings, transcripts and machine logs outside Git.
