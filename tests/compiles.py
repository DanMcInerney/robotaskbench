"""How often a scene is compiled, and what a new process still has of the ones before it."""

from __future__ import annotations

from rtb.mujoco import model_cache


class Compiles:
    """The scenes compiled since it was made, in a process that has compiled none before."""

    def __init__(self, monkeypatch):
        self.count = 0
        assemble = model_cache.assemble

        def counted(*args):
            self.count += 1
            return assemble(*args)

        monkeypatch.setattr(model_cache, "assemble", counted)
        self.new_process()

    def new_process(self) -> None:
        model_cache._MEMORY.clear()
