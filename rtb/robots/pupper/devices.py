"""The Pupper v3's device side, in the devices process (rtb/hosts/realtime/devices.py):
the IMU hub the maker's `rt_bno055.cpp` talks to on `/dev/i2c-1`, answered on the wall's time from the tables (`layout`)
which the kit's plant side (rtb/robots/pupper/realtime.py) keeps up to date. A slow physics step makes what the hub
reports old, as a real hub's fusion is, and never makes its answer late.

**What it holds.** The hub (`rtb.kits.bno08x.Bno08x` through `I2cLink`) at `PUPPER_ADDRESS` on `PI5_I2C_1`, its queues bounded
against a login's flood, and nothing on any other node. The two SPI boards are mailboxes: the plant answers them
(rtb/hosts/realtime/mailbox.py), and no model here does.

**The hub ticks on the wall** (`tick`, at each pass of the host's loop): it queues each report as it falls due, sampled from
the newest truth the plant has written, which is the physics at the newest step. A report is so sampled when it is due and not
when the driver happens to read it, as a real hub's fusion runs on its own clock.

**The tables** (`layout`): `imu`, the plant's, the truth at the IMU's site (the chip's frame) at the newest step's start,
written once a step; and `hub`, the process's, the newest data of each report the hub has queued, which the kit's `senses` shows,
with the counts the kit's report gives (the input reports the queue lost, the writes the hub ignored). Nothing else is shared.

No module here imports anything of Linux at its top, nor MuJoCo, nor the kit: the kit imports it on any host.
"""

from __future__ import annotations

from collections import deque

from rtb.hosts.realtime.tables import DEVICES, PLANT, Layout, Sample, Tables, generator
from rtb.hosts.realtime.world import NEVER
from rtb.kits import bno08x

IMU, HUB = "imu", "hub"
# the truth: the site's orientation (w, x, y, z), its angular rate, its specific force (bno08x.Truth's fields)
IMU_FORMAT = "<10d"
REPORTS = (bno08x.ROTATION_VECTOR, bno08x.GAME_ROTATION_VECTOR, bno08x.GYROSCOPE, bno08x.ACCELEROMETER)  # the hub sample's, in order
# each report's newest data as its packet carries it (the rotation vector's has its accuracy behind), a bit for each that has
# reported (bit 0 the first of REPORTS), the input reports lost, the writes ignored
HUB_FORMAT = "<10s8s6s6sBII"
MAX_HUB_QUEUE = 256  # packets waiting to be read; the hub's own depth for input reports is well under it
MAX_HUB_IGNORED = 1000


def layout() -> Layout:
    return Layout(Sample(IMU, IMU_FORMAT, PLANT), Sample(HUB, HUB_FORMAT, DEVICES))


def reported(state: tuple) -> dict[int, bytes]:
    """The data of each report the hub has queued, by report ID, from the `hub` sample's `read()`."""
    *data, mask, _, _ = state
    return {rid: d for i, (rid, d) in enumerate(zip(REPORTS, data)) if mask >> i & 1}


class Hub(bno08x.Bno08x):
    """The hub, whose queues a login can't grow without end."""

    def __init__(self, sense, noise):
        super().__init__(sense, noise)
        self.ignored = deque(maxlen=MAX_HUB_IGNORED)

    def _queue(self, channel: int, cargo: bytes) -> None:
        if len(self.out) < MAX_HUB_QUEUE:
            super()._queue(channel, cargo)
        else:
            self.dropped += 1


class Devices:
    """The models the world answers for (rtb/hosts/realtime/world.py's `Models`): the hub on the Pi's I2C bus, and nothing on any
    other node."""

    def __init__(self, tables: Tables, noise: dict | None):
        self._imu, self._hub = tables.sample(IMU), tables.sample(HUB)
        self.hub = Hub(self._sense, None if noise is None else generator(noise))
        self.spi, self.serial = {}, {}
        self.i2c = {bno08x.PI5_I2C_1["path"]: {bno08x.PUPPER_ADDRESS: self.hub}}
        self._written: tuple | None = None  # what the `hub` sample holds

    def _sense(self, t_ns: int) -> bno08x.Truth:
        """The newest truth, whenever it is asked: the hub is ticked on the wall, so the newest step is the one it samples."""
        *orientation, wx, wy, wz, fx, fy, fz = self._imu.read()
        return bno08x.Truth(tuple(orientation), (wx, wy, wz), (fx, fy, fz))

    def tick(self, now_ns: int) -> int:
        """At each of the host's passes: the hub's reports due by `now_ns` queued; when the next is due, on the host's clock."""
        self.hub.advance(now_ns)
        state = (*(self.hub.newest.get(rid, b"") for rid in REPORTS), self.hub.dropped, len(self.hub.ignored))
        if state != self._written:
            mask = sum(1 << i for i, rid in enumerate(REPORTS) if rid in self.hub.newest)
            self._hub.write(*state[:4], mask, *state[4:])
            self._written = state
        due = self.hub.next_ns()
        return NEVER if due is None else due

    def asked(self, what: dict) -> dict:
        raise ValueError(f"the Pupper's devices are asked nothing: its kit reads the hub's sample, not {sorted(what)}")


def make(layout: Layout, tables: Tables, config: dict) -> Devices:
    """The devices process's models (devices.py), over its side of the tables. `config`, which the kit's `devices_config` gives:
    the hub's `noise`, the generator the kit spawned for it, as `tables.seed_of` describes it (no `noise`: the hub measures
    exactly)."""
    return Devices(tables, config.get("noise"))
