# RoboTaskBench · Claude Opus 5.6

**80/80 trials · 29 December 2026**

**85.24/100** mean score · **60/80** complete successes · **19** partial scores · **1** zeros

## Conditions

Claude Code 2.1.318 · `claude-opus-5-6` · `xhigh` · $10 estimated usage cap per session. Real clock, standard deadlines, one solver container per robot. BenchRunner played it on one Spark, up to 11 trials at once, in 80 minutes.

[Public release `3a0af59f`](https://github.com/DanMcInerney/robotaskbench/commit/3a0af59f26fbcc5b1223ed5261aa22126522591f) holds the same missions, robots and scoring · tree `72239a3dd442c47a930e` · seeds 0 and 1.

## Checks

- Every score was worked out again from its parts and agrees with RTB's rules.
- The agents' commands were searched for attempts to reach the simulator, RTB's code or the answers. There were none.
- All 5230 model responses came from `claude-opus-5-6`. Claude Code puts the run at $100.39; no session reached its cap.
- 3 attempts were thrown out because the testbed ran late, and played again:
  - task-09-house-two-item-tidy-s0: camera_late
  - task-10-hospital-pharmacy-loop-s1: world_late
  - task-10-hospital-pharmacy-loop-s1: camera_late

[Leaderboard](../../README.md) · [Trial data](trials.csv) · [Summary](summary.json)

## Scores by mission

✓ marks a complete success.

| Mission | Robot | Seed 0 | Seed 1 |
| --- | --- | ---: | ---: |
| 01 · desk thin knife align | so101 | 96.61 ✓ | 97.00 ✓ |
| 02 · kitchen drawer rack | so101 | 47.53 | 76.02 |
| 03 · desk cutlery setting | b601 | 97.66 ✓ | 32.87 |
| 04 · workshop qa precision | b601 | 96.20 ✓ | 96.56 ✓ |
| 05 · workshop ft kitting | franka_fr3 | 82.18 | 81.50 |
| 06 · kitchen bimanual cleanup | aloha | 73.80 | 96.04 ✓ |
| 07 · home cup delivery | lekiwi | 96.39 ✓ | 96.81 ✓ |
| 08 · office desk tidy | lekiwi | 95.00 ✓ | 0.00 |
| 09 · house two item tidy | stretch3 | 79.86 | 58.29 |
| 10 · hospital pharmacy loop | stretch3 | 96.17 ✓ | 95.89 ✓ |
| 11 · office adaptive mission | unitree_g1 | 15.32 | 15.95 |
| 12 · depot humanoid kitting | unitree_g1 | 24.85 | 49.46 |
| 13 · office blind lidar mail | turtlebot3 | 96.64 ✓ | 95.71 ✓ |
| 14 · lot ackermann parking | hunter_se | 97.40 ✓ | 97.72 ✓ |
| 15 · street crosswalk courier | hunter_se | 96.60 ✓ | 96.39 ✓ |
| 16 · hospital rush rounds | turtlebot3 | 94.75 | 96.18 ✓ |
| 17 · depot dusty bay sweep | turtlebot3 | 96.26 ✓ | 95.86 ✓ |
| 18 · city gps courier chain | hunter_se | 96.38 ✓ | 95.95 ✓ |
| 19 · yard ramp climb | unitree_go2 | 98.18 ✓ | 98.20 ✓ |
| 20 · home eldercare escort | microduck | 95.81 ✓ | 77.23 |
| 21 · trail beacon search | unitree_go2 | 97.78 ✓ | 98.13 ✓ |
| 22 · hospital ward companion | microduck | 95.67 ✓ | 95.94 ✓ |
| 23 · yard storm patrol | unitree_go2 | 98.19 ✓ | 98.15 ✓ |
| 24 · trail canopy patrol | unitree_go2 | 97.72 ✓ | 97.78 ✓ |
| 25 · depot dexi aisle recon | dexi3 | 97.13 ✓ | 96.47 ✓ |
| 26 · house dexi flow dock | dexi3 | 98.31 ✓ | 98.30 ✓ |
| 27 · street dexi wind chain | dexi3 | 81.19 ✓ | 96.61 ✓ |
| 28 · city evasive pursuit | holybro_x500 | 54.00 | 95.44 ✓ |
| 29 · yard storm survey | holybro_x500 | 97.39 ✓ | 96.83 ✓ |
| 30 · trail wilderness sar | holybro_x500 | 96.68 ✓ | 96.88 ✓ |
| 31 · house inspect qa | lekiwi | 97.70 ✓ | 98.17 ✓ |
| 32 · lot dynamic chain | hunter_se | 88.06 ✓ | 96.55 ✓ |
| 33 · team dexi home retrieve | dexi3 + lekiwi | 64.37 | 96.72 ✓ |
| 34 · team depot relay | unitree_g1 + turtlebot3 | 33.35 | 14.43 |
| 35 · team city intercept | holybro_x500 + hunter_se | 87.16 ✓ | 97.99 ✓ |
| 36 · team trail rescue | holybro_x500 + unitree_go2 | 97.83 ✓ | 98.46 ✓ |
| 37 · turntable mug intercept | so101 | 95.22 ✓ | 95.19 ✓ |
| 38 · conveyor shuttle sort | b601 | 96.46 ✓ | 96.36 ✓ |
| 39 · pendulum 3d pluck | franka_fr3 | 95.71 ✓ | 95.96 ✓ |
| 40 · wave deck 3d transfer | aloha | 96.27 ✓ | 69.07 |
