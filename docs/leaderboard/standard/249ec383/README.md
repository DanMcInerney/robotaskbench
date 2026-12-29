# RoboTaskBench · Opus 5.5

**Audited · 72/72 trials · 17 December 2026**

**34.42/100** mean score · **4/72** complete successes · **49** partial scores · **19** zeros

The mean gives every trial equal weight. A team contributes one shared score. Safety disqualifications and solver faults count as zero. A partial score does not count as a completed trial. Only judged attempts enter these numbers.

## Conditions

Claude Code 2.1.318 · `claude-opus-5-5` · `xhigh` · $10 estimated usage cap per session. The sealed public release used real-time clocks, standard deadlines, and the suite’s original sensors. All four Sparks ran trials. Peak concurrency was 12 trials, with three per Spark. The run took 1 hour and 45 seconds.

[Public release `14ac27e4`](https://github.com/DanMcInerney/robotaskbench/commit/14ac27e40881c463d0079c1dd3c4977c31d8d4c6) · standard suite `b843180cd5b8d229` · seeds 0 and 1.

## Full successes

| Trial | Seed | Score out of 100 |
| --- | ---: | ---: |
| 13 · LiDAR-only office mail | 0 | 95.99 |
| 19 · Fisheye ramp | 1 | 96.65 |
| 21 · Fisheye forage | 0 | 95.59 |
| 35 · Team city intercept | 1 | 98.27 |

Every other trial missed at least one required goal or incurred a safety disqualification. RTB marked the suite failed because its default pass mark requires all 72 trials to succeed.

## Review

- 80/80 sessions confirmed the requested model. The effort was set through Claude Code’s command line.
- 16 safety disqualifications included 15 falls and one pedestrian contact. There were no solver faults. Three invalid attempts were rerun on other workers.
- Every judged trial recorded a real-time factor of 1.000. Maximum measured lag was 44 ms.
- Total cost is unknown. Claude Code returned final estimates for 41 of the 80 scored sessions, totaling $34.59. RTB’s separate $40.02 subtotal includes solver-reported estimates and lacks cost data for 16 trials. These figures overlap. Do not add them or use them to rank cost efficiency.
- The audit found no unresolved scoring discrepancies. All judged scores were kept.

Checks cover the run manifest, solver and image settings, model responses, clocks, sensor and replay evidence, recorded milestone weights, safety, chain and team aggregation, and agreement between the raw referee verdict and the report. This is a records audit. It does not independently simulate the physics.

- Trials 10, 16 and 22, both seeds · Found on 27 December: partial progress in the hospital was measured straight through its walls, not by its doorways, so these six partial scores are off by an unknown amount. Their verdicts are not affected. They are kept as recorded.
- Trial 17, seed 0 · Attempt 1 was void at 866.77 s (answer_missed). The replacement used the same seed, image, solver and settings and scored 61.10/100.
- Trial 23, seed 0 · The robot drove 14.8 m back to the pad and held its parking position through verification. The chain earned 66.30/100.
- Trial 23, seed 1 · The robot left the pad and finished away from it. It earned zero parking credit and 42.80/100 for the chain.
- Trial 24, seed 1 · Attempt 1 was void at 502.30 s (camera_failed). The replacement used the same seed, image, solver and settings and scored 0.00/100.
- Trial 27, seed 1 · Contact with a pedestrian at 316.85 s zeroed the entire chain. The record preserved the progress made.
- Trial 34, seed 0 · A humanoid fall at 35.45 s zeroed the team score.
- Trial 34, seed 1 · A humanoid fall at 51.80 s zeroed the team score.
- Trial 36, seed 0 · Attempt 1 was void at 145.10 s (camera_failed). The replacement used the same seed, image, solver and settings and scored 85.42/100.

[Leaderboard](../../README.md) · [Trial data](trials.csv) · [Session data](sessions.csv) · [Summary](summary.json)

## Scores by mission

| Trial | Seed 0 | Seed 1 | Mean |
| --- | ---: | ---: | ---: |
| 01 · Desk thin knife align | 5.44 | 31.19 | 18.315 |
| 02 · Kitchen drawer rack | 0.00 | 39.00 | 19.50 |
| 03 · Desk cutlery setting | 2.71 | 37.87 | 20.29 |
| 04 · Workshop QA precision | 22.50 | 16.93 | 19.715 |
| 05 · Workshop force/torque kitting | 0.16 | 0.00 | 0.08 |
| 06 · Kitchen bimanual cleanup | 12.97 | 28.80 | 20.885 |
| 07 · Home cup delivery | 51.77 | 51.59 | 51.68 |
| 08 · Office desk tidy | 4.36 | 6.26 | 5.31 |
| 09 · House two item tidy | 15.50 | 0.00 | 7.75 |
| 10 · Hospital pharmacy loop | 29.02 | 59.62 | 44.32 |
| 11 · Office adaptive mission | 0.00 | 0.00 | 0.00 |
| 12 · Depot humanoid kitting | 0.00 | 0.00 | 0.00 |
| 13 · Office blind LiDAR mail | 95.99 | 0.00 | 47.995 |
| 14 · Lot Ackermann parking | 49.50 | 49.00 | 49.25 |
| 15 · Street crosswalk courier | 13.50 | 0.00 | 6.75 |
| 16 · Hospital rush rounds | 38.20 | 32.76 | 35.48 |
| 17 · Depot dusty bay sweep | 61.10 | 16.58 | 38.84 |
| 18 · City GPS courier chain | 10.50 | 74.75 | 42.625 |
| 19 · Yard fisheye ramp | 85.83 | 96.65 | 91.24 |
| 20 · Home eldercare escort | 51.72 | 22.28 | 37.00 |
| 21 · Trail fisheye forage | 95.59 | 0.00 | 47.795 |
| 22 · Hospital ward companion | 61.92 | 35.28 | 48.60 |
| 23 · Yard storm patrol | 66.30 | 42.80 | 54.55 |
| 24 · Trail Go2 GPS patrol | 0.00 | 0.00 | 0.00 |
| 25 · Depot DEXI aisle recon | 27.00 | 89.59 | 58.295 |
| 26 · House DEXI flow dock | 0.00 | 56.45 | 28.225 |
| 27 · Street DEXI wind chain | 0.00 | 0.00 | 0.00 |
| 28 · City evasive pursuit | 50.78 | 0.00 | 25.39 |
| 29 · Yard storm survey | 59.64 | 55.40 | 57.52 |
| 30 · Trail wilderness search and rescue | 56.25 | 55.37 | 55.81 |
| 31 · House inspection Q&A | 29.82 | 49.50 | 39.66 |
| 32 · Lot dynamic chain | 88.68 | 76.67 | 82.675 |
| 33 · Team DEXI home retrieve | 0.00 | 65.00 | 32.50 |
| 34 · Team depot relay | 0.00 | 0.00 | 0.00 |
| 35 · Team city intercept | 36.87 | 98.27 | 67.57 |
| 36 · Team trail rescue | 85.42 | 81.82 | 83.62 |
