# RoboTaskBench · GPT-6.3 Astra

**80/80 trials · 29 December 2026**

**91.2/100** mean score · **73/80** complete successes · **5** partial scores · **2** zeros

## Conditions

Codex 0.177.1 · `gpt-6.3-astra` · `xhigh` · no usage cap. Real clock, standard deadlines, one solver container per robot. BenchRunner played it on three Sparks, up to 38 trials at once, in 26 minutes.

[Public release `3a0af59f`](https://github.com/DanMcInerney/robotaskbench/commit/3a0af59f26fbcc5b1223ed5261aa22126522591f) holds the same missions, robots and scoring · tree `72239a3dd442c47a930e` · seeds 0 and 1.

## Checks

- Every score was worked out again from its parts and agrees with RTB's rules.
- The agents' commands were searched for attempts to reach the simulator, RTB's code or the answers. There were none.
- Codex does not say which model answered, so the model is the one asked for. RTB marked 3 trials in which its provider refused calls, and all three still succeeded.
- 1 attempt was thrown out because the testbed ran late, and played again:
  - task-34-team-depot-relay-s1: answer_missed

[Leaderboard](../../README.md) · [Trial data](trials.csv) · [Summary](summary.json)

## Scores by mission

✓ marks a complete success.

| Mission | Robot | Seed 0 | Seed 1 |
| --- | --- | ---: | ---: |
| 01 · desk thin knife align | so101 | 95.40 ✓ | 96.57 ✓ |
| 02 · kitchen drawer rack | so101 | 95.15 ✓ | 95.08 ✓ |
| 03 · desk cutlery setting | b601 | 97.28 ✓ | 96.95 ✓ |
| 04 · workshop qa precision | b601 | 95.21 ✓ | 95.05 ✓ |
| 05 · workshop ft kitting | franka_fr3 | 95.53 ✓ | 97.08 ✓ |
| 06 · kitchen bimanual cleanup | aloha | 96.62 ✓ | 96.19 ✓ |
| 07 · home cup delivery | lekiwi | 95.80 ✓ | 95.85 ✓ |
| 08 · office desk tidy | lekiwi | 95.00 ✓ | 95.00 ✓ |
| 09 · house two item tidy | stretch3 | 95.28 ✓ | 86.76 ✓ |
| 10 · hospital pharmacy loop | stretch3 | 95.85 ✓ | 96.16 ✓ |
| 11 · office adaptive mission | unitree_g1 | 27.53 | 24.82 |
| 12 · depot humanoid kitting | unitree_g1 | 0.00 | 0.00 |
| 13 · office blind lidar mail | turtlebot3 | 97.57 ✓ | 97.62 ✓ |
| 14 · lot ackermann parking | hunter_se | 96.37 ✓ | 96.26 ✓ |
| 15 · street crosswalk courier | hunter_se | 95.48 ✓ | 95.75 ✓ |
| 16 · hospital rush rounds | turtlebot3 | 96.05 ✓ | 97.02 ✓ |
| 17 · depot dusty bay sweep | turtlebot3 | 96.33 ✓ | 96.58 ✓ |
| 18 · city gps courier chain | hunter_se | 97.12 ✓ | 97.22 ✓ |
| 19 · yard ramp climb | unitree_go2 | 97.95 ✓ | 98.22 ✓ |
| 20 · home eldercare escort | microduck | 67.13 | 88.07 |
| 21 · trail beacon search | unitree_go2 | 97.82 ✓ | 97.91 ✓ |
| 22 · hospital ward companion | microduck | 96.76 ✓ | 95.60 ✓ |
| 23 · yard storm patrol | unitree_go2 | 97.68 ✓ | 97.59 ✓ |
| 24 · trail canopy patrol | unitree_go2 | 97.61 ✓ | 97.61 ✓ |
| 25 · depot dexi aisle recon | dexi3 | 97.26 ✓ | 96.82 ✓ |
| 26 · house dexi flow dock | dexi3 | 98.45 ✓ | 98.43 ✓ |
| 27 · street dexi wind chain | dexi3 | 96.74 ✓ | 73.26 |
| 28 · city evasive pursuit | holybro_x500 | 95.00 ✓ | 95.00 ✓ |
| 29 · yard storm survey | holybro_x500 | 97.89 ✓ | 97.59 ✓ |
| 30 · trail wilderness sar | holybro_x500 | 98.13 ✓ | 98.35 ✓ |
| 31 · house inspect qa | lekiwi | 98.80 ✓ | 98.23 ✓ |
| 32 · lot dynamic chain | hunter_se | 97.03 ✓ | 96.84 ✓ |
| 33 · team dexi home retrieve | dexi3 + lekiwi | 96.04 ✓ | 80.14 ✓ |
| 34 · team depot relay | unitree_g1 + turtlebot3 | 95.23 ✓ | 95.34 ✓ |
| 35 · team city intercept | holybro_x500 + hunter_se | 96.63 ✓ | 87.33 ✓ |
| 36 · team trail rescue | holybro_x500 + unitree_go2 | 97.72 ✓ | 98.38 ✓ |
| 37 · turntable mug intercept | so101 | 95.06 ✓ | 95.20 ✓ |
| 38 · conveyor shuttle sort | b601 | 95.30 ✓ | 95.52 ✓ |
| 39 · pendulum 3d pluck | franka_fr3 | 96.45 ✓ | 96.83 ✓ |
| 40 · wave deck 3d transfer | aloha | 95.68 ✓ | 95.84 ✓ |
