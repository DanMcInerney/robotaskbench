"""An imported robot's ROS 2 wire with a recorder in place of its node: what it publishes, as plain fields by topic."""

import queue
from collections import defaultdict
from types import SimpleNamespace

from rtb.bridges.imported_ros2_wire import ImportedRos2Wire


class Recorder:
    def __init__(self, host, name, sends, hears):
        self.senders, self.heard = {topic.path: topic for topic in sends}, {topic.path: topic for topic in hears}
        self.commands, self.sent, self.readers = queue.SimpleQueue(), defaultdict(list), set()

    def publish(self, path, fields):
        if path in self.senders:
            self.sent[path].append(fields)

    def listened(self, path):
        return path in self.readers

    def hear(self, path, message):
        for command in self.heard[path].commands(message):
            self.commands.put(command)

    def close(self):
        pass


def recorded() -> ImportedRos2Wire:
    wire = ImportedRos2Wire("localhost")
    wire.node_of = Recorder
    return wire


def episode(obs: dict, side: str = "robot", **more) -> SimpleNamespace:
    """As much of an episode as a wire reads: what `side` senses now."""
    return SimpleNamespace(sides={side: SimpleNamespace(obs=obs, **more)}, t=obs.get("t", 0.0))
