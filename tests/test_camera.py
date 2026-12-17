"""Camera frames, from a plant's observation to the agent as an image, over the real bridge (free; the fake plant's
synthetic camera).

The contract: `observe()` carries `camera: {t, format, width, height, data}`, with `data` the base64 of the encoded
image, once a frame exists. The bridge serves it (`{"op": "observe", "image": false}` drops `data`; a product whose
stream carries no capture time, LeKiwi's, loses `t` for the client but not for the record of the frames it saw) and
no file of an episode ever holds frame data. The first task's mention of the camera is checked in test_live_path.py, and
the prober with a camera in the observation in test_bridge.py.
"""

import base64
import json
import socket
import struct
import threading
import time
import zlib
from pathlib import Path

import numpy as np
import pytest

from rtb.core.bridge import serve_episode
from rtb.core.bridge_client import BridgeClient
from rtb.core.case import load_case
from rtb.fake.plant import KinematicPlant

FIX = Path(__file__).parent / "fixtures"
CAMERA = {"hz": 10, "width": 32, "height": 24}
PNG_B64 = "iVBOR"  # how every base64 PNG begins

realtime = pytest.mark.xdist_group("realtime")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _case(camera=CAMERA, limit_s: float = 20.0):
    """The fixture case without its people, and a camera if `camera` is given; after a close the world runs on for
    the shortest window the case allows (a hold of 0.5 s): what was served, not the claim, is tested."""
    case = load_case(FIX / "f01.yaml").model_copy(update={"movers": [], "limit_s": limit_s, "hold_s": 0.5})
    options = {} if camera is None else {"camera": camera}
    return case.model_copy(update={"robot": case.robot.model_copy(update={"options": options})})


def decode_png(data: bytes) -> np.ndarray:
    """The (height, width, 3) pixels of an 8-bit RGB PNG with unfiltered rows, after checking every chunk's CRC."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, header, idat, ended = 8, None, b"", False
    while pos < len(data) and not ended:
        size, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + size]
        (crc,) = struct.unpack(">I", data[pos + 8 + size:pos + 12 + size])
        assert crc == zlib.crc32(kind + body), kind
        header = body if kind == b"IHDR" else header
        idat += body if kind == b"IDAT" else b""
        ended = kind == b"IEND"
        pos += 12 + size
    assert ended and pos == len(data)
    w, h, *rest = struct.unpack(">IIBBBBB", header)
    assert rest == [8, 2, 0, 0, 0]  # 8-bit RGB, no interlace
    raw = zlib.decompress(idat)
    assert len(raw) == h * (1 + 3 * w)
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(h, 1 + 3 * w)
    assert not rows[:, 0].any()  # filter type 0 on every row
    return rows[:, 1:].reshape(h, w, 3)


def _frame_pixels(camera: dict) -> np.ndarray:
    pixels = decode_png(base64.b64decode(camera["data"], validate=True))
    assert pixels.shape == (camera["height"], camera["width"], 3)
    return pixels


# ------------------------------------------------------------------------------------------------- the bridge


def _serve(case, plant, out_dir=None):
    """Serve one episode in a thread; returns (client, the thread, the dict that receives the harness's result)."""
    endpoint = f"tcp://127.0.0.1:{_free_port()}"
    out = {}
    server = threading.Thread(target=lambda: out.update(serve_episode(plant, case, 0, endpoint=endpoint, linger_s=1.0,
                                                                      out_dir=out_dir)))
    server.start()
    return BridgeClient(endpoint), server, out


@realtime
def test_the_bridge_serves_a_decodable_frame_and_image_false_drops_only_the_data(tmp_path):
    client, server, out = _serve(_case(limit_s=6.0), KinematicPlant(), tmp_path)
    try:
        first = client.observe()  # the first request starts the clock; no frame exists yet
        assert "camera" not in first and set(first) == {"t", "pose", "active", "arrived"}
        assert client.status()["capabilities"] == ["base.planar", "camera.front"]
        assert client.command(verb="move_by_speed", yaw_rate=0.5, ttl_s=10.0)["ok"]
        time.sleep(0.8)
        full, bare = client.observe(), client.observe(image=False)
        saved = client.observe()["camera"]["data"]
    finally:
        client.close()
    server.join(timeout=10)

    cam = full["camera"]
    assert set(full) == {"t", "pose", "active", "arrived", "camera"}
    assert (cam["format"], cam["width"], cam["height"]) == ("png", 32, 24)
    assert 0.1 <= cam["t"] <= full["t"] and full["t"] - cam["t"] < 0.1 + 1e-6  # the latest frame, at the camera's rate
    assert cam["t"] * 10 == pytest.approx(round(cam["t"] * 10))
    _frame_pixels(cam)

    assert set(bare) == set(full)
    assert set(bare["camera"]) == {"t", "format", "width", "height"} and bare["camera"]["width"] == 32

    # frames are only served: nothing the episode wrote holds one
    files = {n: (tmp_path / "world" / n).read_text(encoding="utf-8")
             for n in ("result.json", "trace.jsonl", "commands.jsonl")}
    assert out["plant"]["camera_frames"] > 0
    for name, text in files.items():
        assert PNG_B64 not in text and cam["data"] not in text and saved not in text, name
        assert '"data"' not in text and '"camera"' not in text, name


class Unstamped(KinematicPlant):
    """A product whose frames carry no capture time (LeKiwi's JPEGs): its client's frames have no `t`."""

    def agent_obs(self, obs):
        cam = obs.get("camera")
        return obs if cam is None else {**obs, "camera": {k: v for k, v in cam.items() if k != "t"}}


@realtime
def test_an_unstamped_camera_reaches_the_client_without_t_and_the_harness_still_records_the_frames_it_saw(tmp_path):
    client, server, out = _serve(_case(limit_s=6.0), Unstamped(), tmp_path)
    try:
        client.observe()
        assert client.command(verb="move_by_speed", yaw_rate=0.5, ttl_s=10.0)["ok"]
        time.sleep(0.8)
        full, bare = client.observe(), client.observe(image=False)
    finally:
        client.close()
    server.join(timeout=10)
    assert set(full["camera"]) == {"format", "width", "height", "data"}
    assert set(bare["camera"]) == {"format", "width", "height"}
    _frame_pixels(full["camera"])
    seen = json.loads((tmp_path / "eyes" / "seen.json").read_text(encoding="utf-8"))
    assert seen and out["camera_frames_seen"] == len(seen) and all(0.1 <= t <= 6.0 for t in seen), seen


@realtime
def test_a_150_kb_frame_crosses_the_bridge_intact_and_keeps_the_world_moving():
    big = base64.b64encode(np.random.default_rng(1).bytes(110_000)).decode("ascii")  # a 640x480 JPEG is about this

    class BigFrame(KinematicPlant):
        def observe(self):
            return {**super().observe(), "camera": {"t": self.t, "format": "jpeg", "width": 640, "height": 480,
                                                    "data": big}}

    client, server, _ = _serve(_case(None, limit_s=6.0), BigFrame())
    try:
        assert client.command(verb="move_by_speed", vx=0.5, ttl_s=10.0)["ok"]
        waits = []
        for _ in range(5):
            started = time.perf_counter()
            obs = client.observe()
            waits.append(time.perf_counter() - started)
            assert obs["camera"]["data"] == big and obs["camera"]["format"] == "jpeg"
            time.sleep(0.1)
        bare = client.observe(image=False)
        assert "data" not in bare["camera"] and bare["camera"]["height"] == 480
        assert client.observe()["pose"][0] > 0.15  # the world kept moving while it served frames
    finally:
        client.close()
    server.join(timeout=10)
    assert max(waits) < 0.5, waits
