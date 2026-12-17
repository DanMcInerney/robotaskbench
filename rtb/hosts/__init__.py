"""Makers' own onboard code, unmodified, with the world's side of it.

A robot with a computer of its own runs its makers' programs in a robot's container on the real-time host, on the wall's clock beside the world. `links.py` is the world's side
of a computer's devices (ttys, a USB CDC port, SPI and I2C nodes). `clock.py` is the clock owner of a firmware in the
loop: a `ClockGroup` steps it one tick at a time with the physics, paced to the wall over the wire. `firmware.py` is the
world's side of firmware built for the PC (a microcontroller's firmware as a native program, stepped one tick at a time
over shared memory: the Crazyflie's).

`FROM_LOG` is the link an onboard program's report names (the result's `plant.host.link`) when a run is replayed from
the program's own log of what crossed its hardware line (`Robot.replay_of`: the Crazyflie's fw.log) rather than through a
link: one name for every robot, so `rtb.testing.replay.differences` treats every such replay alike (the log was the
check: the Crazyflie's firmware must give the logged outputs bit for bit). It is LeKiwi's name, the first, kept so
records stay byte for byte as they were. It lives here because the Crazyflie's modules import this package, which
imports nothing.
"""

FROM_LOG = "bus log"
