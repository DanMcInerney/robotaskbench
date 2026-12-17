"""Protocol wire-tap decoders & synchronized logger (`world/wire.jsonl`, Phase 6.1).

Decodes raw packet bytes or bridge frames across all 5 RTB wire families with zero external dependencies:
- `ros2_dds` (RTPS magic header `RTPS`, submessage count, GUID prefix)
- `zmq` (ZMTP greeting/frame length & JSON/command payload)
- `crtp` (Crazyflie 1-byte header: port, channel, link + payload)
- `mavlink` (MAVLink v1 `0xFE` & v2 `0xFD`: seq, sysid, compid, msgid, payload length)
- `webrtc` (STUN/DTLS/RTP/SCTP packet family detection)
"""

from __future__ import annotations

import enum
import json
import struct
from pathlib import Path
from typing import Any

from ..moves import no_move, refused
from .reader import read_jsonl

# Common MAVLink v1/v2 message ID names
MAVLINK_MSG_NAMES: dict[int, str] = {
    0: "HEARTBEAT",
    11: "SET_MODE",
    30: "ATTITUDE",
    32: "LOCAL_POSITION_NED",
    76: "COMMAND_LONG",
    84: "SET_POSITION_TARGET_LOCAL_NED",
    93: "HIL_ACTUATOR_CONTROLS",
    105: "HIGHRES_IMU",
    107: "HIL_SENSOR",
    115: "HIL_STATE_QUATERNION",
}

CRTP_PORTS: dict[int, str] = {
    0: "console",
    2: "param",
    3: "commander",
    4: "mem",
    5: "log",
    6: "localization",
    7: "commander_generic",
    8: "setpoint_hl",
    13: "platform",
    15: "link",
}


def decode_packet(protocol: str, raw: bytes) -> dict[str, Any]:
    """Decode a single raw protocol packet into a structured summary dict."""
    proto = protocol.lower()
    n = len(raw)

    if proto == "mavlink":
        if n >= 8 and raw[0] == 0xFE:  # MAVLink v1
            plen, seq, sysid, compid, msgid = struct.unpack_from("<BBBBB", raw, 1)
            return {
                "protocol": "mavlink",
                "version": 1,
                "seq": seq,
                "sysid": sysid,
                "compid": compid,
                "msgid": msgid,
                "msg": MAVLINK_MSG_NAMES.get(msgid, f"MSG_{msgid}"),
                "payload_len": plen,
                "bytes": n,
            }
        if n >= 12 and raw[0] == 0xFD:  # MAVLink v2
            plen = raw[1]
            seq, sysid, compid = raw[4], raw[5], raw[6]
            msgid = raw[7] | (raw[8] << 8) | (raw[9] << 16)
            return {
                "protocol": "mavlink",
                "version": 2,
                "seq": seq,
                "sysid": sysid,
                "compid": compid,
                "msgid": msgid,
                "msg": MAVLINK_MSG_NAMES.get(msgid, f"MSG_{msgid}"),
                "payload_len": plen,
                "bytes": n,
            }
        return {"protocol": "mavlink", "malformed": True, "bytes": n}

    if proto == "crtp":
        if n < 1:
            return {"protocol": "crtp", "malformed": True, "bytes": 0}
        hdr = raw[0]
        port = (hdr >> 4) & 0x0F
        ch = hdr & 0x03
        return {
            "protocol": "crtp",
            "port": port,
            "port_name": CRTP_PORTS.get(port, f"port_{port}"),
            "channel": ch,
            "payload_len": n - 1,
            "bytes": n,
        }

    if proto in ("ros2_dds", "dds", "rtps"):
        if n >= 20 and raw[:4] == b"RTPS":
            major, minor = raw[4], raw[5]
            vendor = f"{raw[6]:02x}.{raw[7]:02x}"
            guid = raw[8:20].hex()
            submsg = raw[20] if n > 20 else None
            return {
                "protocol": "ros2_dds",
                "rtps_version": f"{major}.{minor}",
                "vendor": vendor,
                "guid_prefix": guid,
                "first_submsg_id": submsg,
                "bytes": n,
            }
        return {"protocol": "ros2_dds", "malformed": True, "bytes": n}

    if proto == "zmq":
        if n >= 10 and raw[0] == 0xFF and raw[9] == 0x7F:
            return {"protocol": "zmq", "frame": "zmtp_greeting", "bytes": n}
        try:
            text = raw.decode("utf-8").strip()
            obj = json.loads(text)
            keys = sorted(obj.keys()) if isinstance(obj, dict) else []
            return {"protocol": "zmq", "frame": "json", "keys": keys[:8], "bytes": n}
        except (UnicodeDecodeError, json.JSONDecodeError):
            return {"protocol": "zmq", "frame": "binary", "bytes": n}

    if proto == "webrtc":
        if n >= 20 and raw[4:8] == b"\x21\x12\xa4\x42":  # STUN magic cookie
            msg_type = struct.unpack_from(">H", raw, 0)[0]
            return {"protocol": "webrtc", "layer": "stun", "msg_type": f"0x{msg_type:04x}", "bytes": n}
        if n >= 12 and (raw[0] & 0xC0) == 0x80:  # RTP v2 header
            pt = raw[1] & 0x7F
            seq = struct.unpack_from(">H", raw, 2)[0]
            return {"protocol": "webrtc", "layer": "rtp", "payload_type": pt, "seq": seq, "bytes": n}
        if n >= 13 and 20 <= raw[0] <= 63:
            return {"protocol": "webrtc", "layer": "dtls", "content_type": raw[0], "bytes": n}
        return {"protocol": "webrtc", "layer": "udp", "bytes": n}

    return {"protocol": proto, "bytes": n}


class _LogPhase(enum.Enum):
    OPEN = "open"
    CLOSED = "closed"


_LOG_NEXT = {_LogPhase.OPEN: frozenset({_LogPhase.CLOSED}), _LogPhase.CLOSED: frozenset()}


class WireTapLogger:
    """Appends decoded packet records into `world/wire.jsonl` and summarizes traffic for `rtb autopsy`."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")
        self._phase = _LogPhase.OPEN
        self.count = 0

    def record_raw(self, t: float, direction: str, protocol: str, raw: bytes, *, entity: str = "robot") -> dict[str, Any]:
        if self._phase is not _LogPhase.OPEN:
            raise refused("WireTapLogger", "record_raw", self._phase)
        dec = decode_packet(protocol, raw)
        entry = {"t": round(float(t), 4), "dir": direction, "entity": entity, **dec}
        self._fh.write(json.dumps(entry, separators=(",", ":")) + "\n")
        self._fh.flush()
        self.count += 1
        return entry

    def record_frame(self, t: float, direction: str, protocol: str, summary: dict[str, Any], *, entity: str = "robot") -> dict[str, Any]:
        if self._phase is not _LogPhase.OPEN:
            raise refused("WireTapLogger", "record_frame", self._phase)
        entry = {"t": round(float(t), 4), "dir": direction, "entity": entity, "protocol": protocol, **summary}
        self._fh.write(json.dumps(entry, separators=(",", ":")) + "\n")
        self._fh.flush()
        self.count += 1
        return entry

    def close(self) -> None:
        if self._phase is _LogPhase.CLOSED:
            return
        if _LogPhase.CLOSED not in _LOG_NEXT[self._phase]:
            raise no_move("WireTapLogger", self._phase, _LogPhase.CLOSED)
        self._phase = _LogPhase.CLOSED
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> WireTapLogger:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def summarize_wire_log(path: str | Path) -> dict[str, Any]:
    """Summarize a `world/wire.jsonl` wire-tap log for `rtb autopsy` and `rtb studio`."""
    p = Path(path)
    if not p.is_file():
        return {"packets": 0, "protocols": {}, "malformed": 0, "last_tx": None}
    rows = read_jsonl(p)
    by_proto: dict[str, int] = {}
    malformed = 0
    last_tx = None
    for r in rows:
        pr = str(r.get("protocol", "unknown"))
        by_proto[pr] = by_proto.get(pr, 0) + 1
        if r.get("malformed"):
            malformed += 1
        if r.get("dir") in ("tx", "to_robot", "out"):
            last_tx = r
    duration = (float(rows[-1]["t"]) - float(rows[0]["t"])) if len(rows) >= 2 else 0.0
    return {
        "packets": len(rows),
        "protocols": by_proto,
        "malformed": malformed,
        "duration_s": round(duration, 3),
        "rate_hz": round(len(rows) / max(duration, 1e-3), 2) if rows else 0.0,
        "last_tx": last_tx,
    }
