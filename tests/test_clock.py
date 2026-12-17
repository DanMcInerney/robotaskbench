"""The clock owner's contract with a firmware (rtb/hosts/clock.py): a tick participant alone on its clock, as the
Crazyflie's is (rtb/robots/crazyflie/drone.py). The Crazyflie's firmware under the group is tested end to end by its
bench, its episodes and their replays (tests/test_crazyflie_firmware.py, tests/test_replay.py, tests/test_wire.py).
"""

import pytest

from rtb.hosts.clock import ClockGroup

pytestmark = pytest.mark.contract


class Alone:
    """A firmware with no link, as the Crazyflie's is (its radio is the world's): it logs each tick and sends `sends`."""

    name = "drone"

    def __init__(self, log, sends=None):
        self.log, self.sends = log, sends or {}

    def tick(self, t0_ns, t1_ns, rx):
        self.log.append(("tick", t0_ns, t1_ns, rx))
        return self.sends


def test_a_group_ticks_its_firmware_once_a_step_in_order_from_the_origin_a_kit_set():
    """Each tick runs over its step (t, t + step], and `rx` is empty: the group has no links. Firmware ticks in the order
    added; the steps count from the origin the kit set, else 0."""
    log = []
    group = ClockGroup(1000)
    group.add_tick(Alone(log))
    group.add_tick(Alone(log))
    group.set_origin(5000)
    group.start()
    for step in range(2):
        group.advance(step)
    assert log == [("tick", 5000, 6000, {}), ("tick", 5000, 6000, {}),
                   ("tick", 6000, 7000, {}), ("tick", 6000, 7000, {})]
    assert group.t0_ns == 5000 and group.step == 1
    plain = ClockGroup(1000)
    plain.start()
    assert plain.t0_ns == 0


def test_a_group_fails_loudly_on_a_step_out_of_turn_a_second_origin_and_a_send_it_cannot_carry():
    log = []
    group = ClockGroup(1000)
    group.add_tick(Alone(log))
    group.start()
    with pytest.raises(RuntimeError, match="physics step 1 asked of the clock, whose next step is 0"):
        group.advance(1)
    with pytest.raises(RuntimeError, match="ClockGroup.set_origin: refused while STARTED"):
        group.set_origin(7)
    sender = ClockGroup(1000)
    sender.add_tick(Alone([], {0: [(500, b"x")]}))
    sender.start()
    with pytest.raises(RuntimeError, match=r"drone sent on links \[0\], and the group has none"):
        sender.advance(0)


def test_pacing_counts_from_the_episode_once_a_kit_sets_it_after_the_boot():
    """The steps count from power-on; the episode's 0 is later, and set once. A firmware alone on its clock is paced at
    every step's start, before its tick."""
    log = []
    group = ClockGroup(1000)
    group.add_tick(Alone(log))
    group.start()
    group.pace(log.append)
    group.advance(0)
    group.set_episode(2000)
    group.advance(1)
    group.advance(2)
    assert log == [(0 - 0) / 1e9, ("tick", 0, 1000, {}), (1000 - 2000) / 1e9, ("tick", 1000, 2000, {}),
                   (2000 - 2000) / 1e9, ("tick", 2000, 3000, {})]
    with pytest.raises(RuntimeError, match="ClockGroup.set_episode: refused while EPISODE"):
        group.set_episode(3000)
    with pytest.raises(RuntimeError, match="ClockGroup.pace: refused while PACED"):
        group.pace(log.append)


class Halves(Alone):
    """A firmware whose tick has two halves, as the world's on the real-time host has."""

    def begin(self, t0_ns, t1_ns, rx):
        self.log.append(("begin", t0_ns, t1_ns, rx))

    def end(self):
        self.log.append(("end",))
        return {}


def test_a_step_asked_before_the_group_has_started_is_refused_and_ticks_nothing():
    """A step's ticks count from the steps' origin, which `start` (or `set_origin`) fixes: a step asked before it, whole
    (`advance`) or begun (`begin`), is refused by name, and no firmware is ticked over a step from an origin not set."""
    log = []
    for call in ("advance", "begin"):
        group = ClockGroup(1000)
        group.add_tick(Halves(log))
        with pytest.raises(RuntimeError, match=f"^ClockGroup.{call}: refused while NEW$"):
            getattr(group, call)(0)
    assert log == []


def test_a_step_in_two_halves_is_begun_once_and_finished_once_and_out_of_turn_is_refused_by_name():
    """A step begun (`begin`) is finished (`finish`) before the next is begun or taken whole (`advance`): either while
    one is begun, or a finish with none begun, is refused by name, and the firmware's tick is not touched."""
    log = []
    group = ClockGroup(1000)
    group.add_tick(Halves(log))
    group.start()
    with pytest.raises(RuntimeError, match="^ClockGroup.finish: refused while IDLE$"):
        group.finish()
    group.begin(0)
    for call in ("begin", "advance"):
        with pytest.raises(RuntimeError, match=f"^ClockGroup.{call}: refused while BEGUN$"):
            getattr(group, call)(1)
    group.finish()
    group.advance(1)
    assert log == [("begin", 0, 1000, {}), ("end",), ("tick", 1000, 2000, {})]
