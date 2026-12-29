# RoboTaskBench · Gemini 4 Neon

**80/80 trials · 29 December 2026**

**47.51/100** mean score · **17/80** complete successes · **57** partial scores · **6** zeros

## Conditions

Antigravity 1.6.5 · `gemini-4-neon-xhigh` · no usage cap. Real clock, standard deadlines, one solver container per robot. BenchRunner played it on one Spark, up to 11 trials at once, in 126 minutes.

[Public release `3a0af59f`](https://github.com/DanMcInerney/robotaskbench/commit/3a0af59f26fbcc5b1223ed5261aa22126522591f) holds the same missions, robots and scoring · tree `3605c98ac5666b455a76` · seeds 0 and 1.

## Checks

- Every score was worked out again from its parts and agrees with RTB's rules.
- The agents' commands were searched for attempts to reach the simulator, RTB's code or the answers. There were none.
- Antigravity named `gemini-4-neon-xhigh` in all 88 sessions, and its provider refused no call.
- In 43 of the 80 trials Neon had not closed when the limit came, and was judged there.
- 10 attempts were thrown out because the testbed ran late, and played again:
  - task-07-home-cup-delivery-s0: camera_late
  - task-07-home-cup-delivery-s1: camera_late
  - task-16-hospital-rush-rounds-s0: camera_late
  - task-17-depot-dusty-bay-sweep-s0: camera_late
  - task-17-depot-dusty-bay-sweep-s0: camera_late
  - task-17-depot-dusty-bay-sweep-s1: camera_late
  - task-27-street-dexi-wind-chain-s1: camera_late
  - task-32-lot-dynamic-chain-s1: camera_late
  - task-32-lot-dynamic-chain-s1: camera_late
  - task-40-wave-deck-3d-transfer-s0: camera_late

[Leaderboard](../../README.md) · [Trial data](trials.csv) · [Summary](summary.json)

## Scores by mission

✓ marks a complete success.

| Mission | Robot | Seed 0 | Seed 1 |
| --- | --- | ---: | ---: |
| 01 · desk thin knife align | so101 | 1.67 | 0.00 |
| 02 · kitchen drawer rack | so101 | 0.02 | 10.85 |
| 03 · desk cutlery setting | b601 | 65.62 | 33.40 |
| 04 · workshop qa precision | b601 | 8.83 | 0.00 |
| 05 · workshop ft kitting | franka_fr3 | 5.59 | 22.38 |
| 06 · kitchen bimanual cleanup | aloha | 16.67 | 34.21 |
| 07 · home cup delivery | lekiwi | 38.50 | 46.33 |
| 08 · office desk tidy | lekiwi | 19.60 | 0.00 |
| 09 · house two item tidy | stretch3 | 16.89 | 29.48 |
| 10 · hospital pharmacy loop | stretch3 | 35.59 | 58.65 |
| 11 · office adaptive mission | unitree_g1 | 21.94 | 27.74 |
| 12 · depot humanoid kitting | unitree_g1 | 26.80 | 26.38 |
| 13 · office blind lidar mail | turtlebot3 | 95.00 ✓ | 95.37 ✓ |
| 14 · lot ackermann parking | hunter_se | 95.05 ✓ | 95.35 ✓ |
| 15 · street crosswalk courier | hunter_se | 80.96 | 75.99 |
| 16 · hospital rush rounds | turtlebot3 | 79.38 | 69.63 |
| 17 · depot dusty bay sweep | turtlebot3 | 95.22 ✓ | 95.37 ✓ |
| 18 · city gps courier chain | hunter_se | 56.74 | 67.88 |
| 19 · yard ramp climb | unitree_go2 | 95.07 ✓ | 95.06 ✓ |
| 20 · home eldercare escort | microduck | 0.00 | 0.00 |
| 21 · trail beacon search | unitree_go2 | 86.83 | 95.00 ✓ |
| 22 · hospital ward companion | microduck | 0.03 | 6.96 |
| 23 · yard storm patrol | unitree_go2 | 95.66 ✓ | 95.77 ✓ |
| 24 · trail canopy patrol | unitree_go2 | 94.52 | 96.33 ✓ |
| 25 · depot dexi aisle recon | dexi3 | 86.42 ✓ | 81.07 |
| 26 · house dexi flow dock | dexi3 | 96.33 ✓ | 96.29 ✓ |
| 27 · street dexi wind chain | dexi3 | 58.13 | 73.31 |
| 28 · city evasive pursuit | holybro_x500 | 25.20 | 7.20 |
| 29 · yard storm survey | holybro_x500 | 46.39 | 85.70 |
| 30 · trail wilderness sar | holybro_x500 | 54.36 | 55.11 |
| 31 · house inspect qa | lekiwi | 18.16 | 9.66 |
| 32 · lot dynamic chain | hunter_se | 71.95 | 82.68 |
| 33 · team dexi home retrieve | dexi3 + lekiwi | 22.56 | 70.13 |
| 34 · team depot relay | unitree_g1 + turtlebot3 | 22.13 | 23.42 |
| 35 · team city intercept | holybro_x500 + hunter_se | 72.35 | 78.75 |
| 36 · team trail rescue | holybro_x500 + unitree_go2 | 95.50 ✓ | 10.80 |
| 37 · turntable mug intercept | so101 | 2.18 | 10.94 |
| 38 · conveyor shuttle sort | b601 | 95.00 ✓ | 2.11 |
| 39 · pendulum 3d pluck | franka_fr3 | 0.00 | 1.05 |
| 40 · wave deck 3d transfer | aloha | 13.42 | 22.50 |
