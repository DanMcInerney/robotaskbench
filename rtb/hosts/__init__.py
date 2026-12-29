"""Makers' own onboard code, unmodified, with the world's side of it, and the machine it all runs on. This package
imports nothing.

`FROM_LOG` is the link a result names (`plant.host.link`) when a run is replayed from the onboard program's own log of
its hardware line (`Robot.replay_of`: PX4's) and not through a link.
"""

FROM_LOG = "bus log"
