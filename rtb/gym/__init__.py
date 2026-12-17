"""Zero-glue Gymnasium & GIL-free multi-core VecEnv interface over RTB (`rtb.gym`).

Drop-in 3-line RL training & evaluation wrapper directly atop RTB's zero-Docker `step_locked` physics
and exact continuous `partial` progress / STL / milestone reward shaping:

    from rtb.gym import make_env, RTBVecEnv
    env = make_env("house@hall/0: go:kitchen", robot="turtlebot3", reward_mode="dense")
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())

Automatically inherits `gymnasium.Env` and uses `gymnasium.spaces.Box` when `gymnasium` is installed,
and provides a 100% API-compatible standalone `BoxSpace` when running with zero extra dependencies.
"""

from .env import BoxSpace, RTBEnv, RTBVecEnv, make_env

__all__ = ["BoxSpace", "RTBEnv", "RTBVecEnv", "make_env"]
