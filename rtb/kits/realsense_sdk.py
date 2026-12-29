"""The `pyrealsense2` of the reBot B601's PC: RTB's stand-in for Intel's module, which needs a camera on USB. It has
what LeRobot 0.7.0's RealSense camera calls (`lerobot/cameras/realsense/camera_realsense.py`), after librealsense
2.56.5, for one D405. Anything else raises.

As with the real one, depth is in units of 0.1 mm, not the millimetres of LeRobot's documentation, colour comes from the
"Stereo Module", so LeRobot refuses manual exposure, and one program streams at a time. RTB's own: depth in steps of 1
mm, one lens for colour and depth, 640 x 480 only (a real D405's default is 848 x 480), and at a slower world's rate a
picture comes again, with its own timestamp.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import dataclass
from enum import Enum

import numpy as np

from .picture_ring import RAW_DEPTH, Ring, depth_part, raw_parts, read_lens

NAME, SERIAL, PRODUCT_ID = "Intel RealSense D405", "405000000001", "0B5B"  # the serial number is RTB's
WIDTH, HEIGHT = 640, 480
RATES = (30, 15, 5)  # the D405's at this size that the world can draw
DEPTH_UNIT_M = 0.0001
RING = "/run/rtb/camera/pictures"  # rtb/hosts/realtime's PICTURES
COLOR = raw_parts("wrist", WIDTH, HEIGHT)
WAIT_S, TRIES = 5.0, 3  # for a camera that isn't there (librealsense's pipeline.cpp, `unsafe_start`)

stream = Enum("stream", "depth color")
format = Enum("format", "z16 rgb8")
distortion = Enum("distortion", "none")
timestamp_domain = Enum("timestamp_domain", "global_time")
camera_info = Enum("camera_info", "name serial_number firmware_version physical_port product_id product_line "
                                  "usb_type_descriptor")


def _lacks(what: str) -> str:
    return (f"{what}: not in RTB's stand-in for pyrealsense2, which has what LeRobot's RealSense camera uses "
            f"({__file__} says what)")


def __getattr__(name: str):
    raise AttributeError(_lacks(f"pyrealsense2.{name}"))


class _Named:
    """Says by name what a part of the module lacks."""

    def __getattr__(self, name: str):
        raise AttributeError(_lacks(f"pyrealsense2.{type(self).__name__}.{name}"))


def _plugged_in() -> bool:
    """The ring is there before the PC's power-on, unless the case's camera is off."""
    return os.path.exists(RING)


def _depth_is_on() -> bool:
    return (read_lens(RING) or {}).get("depth") == RAW_DEPTH


@dataclass(frozen=True)
class intrinsics(_Named):
    width: int
    height: int
    ppx: float
    ppy: float
    fx: float
    fy: float
    model: distortion
    coeffs: list


@dataclass(frozen=True)
class video_stream_profile(_Named):
    _stream: stream
    _format: format
    _fps: int

    def stream_type(self):
        return self._stream

    def stream_name(self) -> str:
        return self._stream.name.capitalize()

    def format(self):
        return self._format

    def fps(self) -> int:
        return self._fps

    def width(self) -> int:
        return WIDTH

    def height(self) -> int:
        return HEIGHT

    def is_default(self) -> bool:
        return self._fps == RATES[0]

    def is_video_stream_profile(self) -> bool:
        return True

    def as_video_stream_profile(self) -> video_stream_profile:
        return self

    def get_intrinsics(self) -> intrinsics:
        lens = (read_lens(RING) or {}).get("camera_info")
        if lens is None or lens["distortion_model"] != "plumb_bob" or any(lens["d"]):
            raise RuntimeError(_lacks(f"the lens {lens}"))
        k = lens["k"]
        return intrinsics(WIDTH, HEIGHT, k[2], k[5], k[0], k[4], distortion.none, [0.0] * 5)


def _profiles() -> list[video_stream_profile]:
    kinds = [(stream.color, format.rgb8)] + [(stream.depth, format.z16)] * _depth_is_on()
    return [video_stream_profile(s, f, fps) for s, f in kinds for fps in RATES]


class depth_sensor(_Named):
    def get_info(self, info: camera_info) -> str:
        if info is not camera_info.name:
            raise RuntimeError(_lacks(f"the sensor's {info.name}"))
        return "Stereo Module"

    def get_stream_profiles(self) -> list[video_stream_profile]:
        return _profiles()

    def as_depth_sensor(self) -> depth_sensor:
        return self

    def get_depth_scale(self) -> float:
        return DEPTH_UNIT_M


class device(_Named):
    SIMULATED = "none (RTB's simulated D405)"
    INFO = {camera_info.name: NAME, camera_info.serial_number: SERIAL, camera_info.product_id: PRODUCT_ID,
            camera_info.product_line: "D400", camera_info.usb_type_descriptor: "3.2",
            camera_info.physical_port: SIMULATED, camera_info.firmware_version: SIMULATED}

    def get_info(self, info: camera_info) -> str:
        return self.INFO[info]

    def query_sensors(self) -> list[depth_sensor]:
        return [depth_sensor()]

    def first_depth_sensor(self) -> depth_sensor:
        return depth_sensor()

    def hardware_reset(self) -> None:
        print("pyrealsense2: hardware_reset did nothing: RTB's simulated D405 has no USB device to reset", file=sys.stderr,
              flush=True)


class context(_Named):
    def query_devices(self) -> list[device]:
        return [device()] if _plugged_in() else []


class video_frame(_Named):
    def __init__(self, picture: np.ndarray, number: int, taken_ms: float):
        self._picture, self._number, self._taken_ms = picture.copy(), number, taken_ms  # a program may draw on its own

    def get_data(self) -> np.ndarray:
        return self._picture

    def get_frame_number(self) -> int:
        return self._number

    def get_timestamp(self) -> float:
        """When the picture was taken: ms since 1970 on the PC's clock."""
        return self._taken_ms

    def get_frame_timestamp_domain(self) -> timestamp_domain:
        return timestamp_domain.global_time


class composite_frame(_Named):
    """A frame of each stream that is on, all of one instant."""

    def __init__(self, frames: dict[stream, video_frame]):
        self._frames = frames

    def get_color_frame(self) -> video_frame | None:
        return self._frames.get(stream.color)

    def get_depth_frame(self) -> video_frame | None:
        return self._frames.get(stream.depth)


class align(_Named):
    def __init__(self, align_to: stream):
        self._to = stream(align_to)

    def process(self, frames: composite_frame) -> composite_frame:
        return frames


class config(_Named):
    def __init__(self):
        self._serial: str | None = None
        self._asked: dict[stream, tuple] = {}

    def enable_device(self, serial: str) -> None:
        self._serial = serial

    def enable_stream(self, stream_type: stream, width: int = 0, height: int = 0, format: format | None = None,
                      framerate: int = 0) -> None:
        """0 or None: whatever it has."""
        self._asked[stream(stream_type)] = (width, height, format, framerate)

    def _resolved(self) -> list[video_stream_profile]:
        chosen = []
        for which, asked in self._asked.items():
            fits = [p for p in _profiles() if p.stream_type() is which
                    and all(want in (0, None, has) for want, has in
                            zip(asked, (p.width(), p.height(), p.format(), p.fps())))]
            if not fits:
                w, h, kind, fps = asked
                has = (f"{WIDTH} x {HEIGHT}, {', '.join(map(str, RATES))} frames a second, rgb8 colour and z16 depth"
                       if which is stream.color or _depth_is_on() else "no depth: it is off in this run")
                raise RuntimeError(f"Couldn't resolve requests: {which.name} {w} x {h} {getattr(kind, 'name', kind)} at "
                                   f"{fps}. RTB's D405 has {has}")
            chosen.append(fits[0])
        if not chosen or len({p.fps() for p in chosen}) > 1:
            raise RuntimeError(_lacks("a pipeline with no stream named, or with streams of two rates"))
        return chosen


class pipeline_profile(_Named):
    def __init__(self, profiles: list[video_stream_profile]):
        self._profiles = {p.stream_type(): p for p in profiles}

    def get_stream(self, stream_type: stream) -> video_stream_profile:
        if stream_type not in self._profiles:
            raise RuntimeError("Profile does not contain the requested stream")
        return self._profiles[stream_type]

    def get_device(self) -> device:
        return device()


class _Streaming:
    """A pipeline while it streams. It holds the camera for this program alone."""

    def __init__(self, asked: config):
        for tried in range(TRIES + 1):
            if _plugged_in() and asked._serial in (None, SERIAL):
                break
            if tried == TRIES:
                raise RuntimeError(f"No device connected with serial number {asked._serial}")
            time.sleep(WAIT_S)
        self.profile = pipeline_profile(asked._resolved())
        self.held = self._hold()
        depth = _depth_is_on()
        self.ring = Ring(RING, COLOR + ((depth_part(WIDTH, HEIGHT),) if depth else ()))
        self.newest: tuple[float, dict] | None = None  # when it was taken (ms since 1970), and each stream's picture
        self.period = 1_000_000_000 // next(iter(self.profile._profiles.values())).fps()
        self.began, self.taken = time.monotonic_ns(), 0  # the number of the last frame set given

    @staticmethod
    def _hold() -> int:
        import fcntl  # Linux's: RTB imports this module on any host

        fd = os.open(RING, os.O_RDONLY | os.O_CLOEXEC)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            raise RuntimeError("Device or resource busy: another program is streaming this camera") from None
        return fd

    def release(self) -> None:
        os.close(self.held)
        self.ring.close()

    def take(self, now: int) -> composite_frame | None:
        number = (now - self.began) // self.period
        if number <= self.taken:
            return None
        self.taken = number
        color, depth = np.empty((HEIGHT, WIDTH, 3), np.uint8), np.empty((HEIGHT, WIDTH), "<u2")
        got = self.ring.next(now, (color, depth)[:len(self.ring.parts)])
        if got is not None:
            taken_ms = (time.time_ns() - (time.monotonic_ns() - got.shown)) / 1e6
            self.newest = taken_ms, {stream.color: color, stream.depth: depth * np.uint16(round(0.001 / DEPTH_UNIT_M))}
        if self.newest is None:
            return None
        taken_ms, pictures = self.newest
        return composite_frame({s: video_frame(pictures[s], number, taken_ms) for s in self.profile._profiles})


class pipeline(_Named):
    """A stop ends another thread's wait."""

    def __init__(self):
        self._turn = threading.Condition()
        self._on: _Streaming | None = None

    def __del__(self):  # one dropped while it streams lets the camera go, as Intel's does
        if self._on is not None:
            self._on.release()

    def start(self, config: config) -> pipeline_profile:
        with self._turn:
            if self._on is not None:
                raise RuntimeError("start() cannot be called before stop()")
            self._on = _Streaming(config)
            return self._on.profile

    def stop(self) -> None:
        with self._turn:
            if self._on is None:
                raise RuntimeError("stop() cannot be called before start()")
            self._on.release()
            self._on = None
            self._turn.notify_all()

    def get_active_profile(self) -> pipeline_profile:
        with self._turn:
            if self._on is None:
                raise RuntimeError("get_active_profile() can only be called between a start() and a following stop()")
            return self._on.profile

    def try_wait_for_frames(self, timeout_ms: int = 5000) -> tuple[bool, composite_frame | None]:
        end = time.monotonic_ns() + int(timeout_ms * 1e6)
        with self._turn:
            on = self._on
            if on is None:
                raise RuntimeError("try_wait_for_frames cannot be called before start()")
            while self._on is on:
                now = time.monotonic_ns()
                frames = on.take(now)
                if frames is not None:
                    return True, frames
                if now >= end:
                    break
                due = on.began + (on.taken + 1) * on.period
                self._turn.wait(max(0, min(due, end) - now) / 1e9)
            return False, None

    def wait_for_frames(self, timeout_ms: int = 5000) -> composite_frame:
        got, frames = self.try_wait_for_frames(timeout_ms)
        if not got:
            raise RuntimeError(f"Frame didn't arrive within {timeout_ms}")
        return frames
