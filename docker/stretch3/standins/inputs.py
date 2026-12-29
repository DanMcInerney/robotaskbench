"""RTB's stand-in for the Python package `inputs`, as stretch_body's gamepad controller uses it: the gamepad's dongle is plugged
into the robot, as it ships, and nobody touches the gamepad."""

import threading


class UnpluggedError(RuntimeError):
    pass


class _Untouched:
    def read(self):
        """The gamepad's next events, which never come."""
        threading.Event().wait()


class DeviceManager:
    def __init__(self):
        self.gamepads = [_Untouched()]


class GamepadLED:
    pass


class SystemLED:
    pass
