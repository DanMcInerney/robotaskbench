"""Recordings of a robot's link and RTB's wire checked against them.

- `recording.py`: the file, JSON lines of timed packets;
- `record.py`: `rtb dev record`, which makes one;
- `check.py`: `rtb dev conform`, which replays one to RTB's wire and compares what comes back;
- one module per robot, with how its link is recorded, replayed and compared: `rtb/robots/lekiwi/kit.py`,
  `rtb/robots/crazyflie/kit.py` (with `crtp_hook.py`, loaded in cflib's process);
- `scripts/`: each robot's interface script, which imports only the maker's SDK, run unchanged against RTB and the
  real robot.
"""
