# How closely does the SO-101 follow a real arm?

Run this comparison from a checkout with the SO-101 model cached.

```bash
uv run rtb dev validate --kit so101
```

RTB replays the commands from 20 complete teleoperated episodes, starting each run at the first recorded pose with zero velocity. It sends the commands at 30 Hz and compares the simulated joints with the measured encoders. There are no later corrections to the arm state, fitted offsets or time shifts.

## Independent checks and missing data

The motor parameters were fixed before selecting the validation split of [SO-101 Tic-Tac-Toe](https://huggingface.co/datasets/cagataydev/so101-tic-tac-toe/tree/b9a751f9641e42294fb57222bbf8f25c8fa3250f). The [licensed extract](../validate/extract/so101/README.md) contains 5,160 hardware frames. The table summarizes the root mean square error for each complete episode. Smaller values mean closer agreement.

| Measurement | Median | 90th percentile |
| --- | ---: | ---: |
| Five arm joints together | 1.061° | 1.318° |
| Velocity over 100 ms | 3.328°/s | 3.936°/s |
| Jaw opening, percentage points of travel | 1.757 | 2.155 |

Shoulder lift had the largest median joint error at 1.86°. The [full results](../validate/so101.csv) include each joint and a baseline that holds the initial pose.

The simulation uses a bare arm at nominal voltage. The recordings lack synchronized voltage, per-device calibration, external forces, payload mass and contact geometry. These measurements tell you how closely the arm follows commands. Tests of loaded grasps, contact forces and other robots need separate evidence.
