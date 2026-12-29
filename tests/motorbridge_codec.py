"""The program's end of Damiao's USB-CAN bridge (rtb/kits/damiao.py), as motorbridge encodes and decodes it."""

from __future__ import annotations

from rtb.kits.damiao import (FORWARD, KD_MAX, KP_MAX, RX_HEAD, RX_KIND, RX_TAIL, TX_HEAD, _RX, _TX, to_float, to_uint)


def encode_tx(can_id: int, data: bytes) -> bytes:
    """A CAN frame as motorbridge's `DmSerialBus::encode_tx` sends it."""
    return _TX.pack(TX_HEAD + bytes([FORWARD]), 1, 10, 0, can_id, 0, len(data), 0, 0,
                    bytes(data).ljust(8, b"\0"), 0)


def decode_rx(raw: bytes) -> tuple[int, bytes]:
    """(CAN id, data)."""
    head, kind, flags, can_id, data, tail = _RX.unpack(raw)
    if head != RX_HEAD or kind != RX_KIND or tail != RX_TAIL:
        raise ValueError(f"not a received frame: {raw.hex()}")
    return can_id, data[:flags & 0x3F]


def encode_mit(p: float, v: float, kp: float, kd: float, t: float, pmax: float, vmax: float, tmax: float) -> bytes:
    pu, vu = to_uint(p, -pmax, pmax, 16), to_uint(v, -vmax, vmax, 12)
    kpu, kdu, tu = to_uint(kp, 0.0, KP_MAX, 12), to_uint(kd, 0.0, KD_MAX, 12), to_uint(t, -tmax, tmax, 12)
    return bytes([pu >> 8, pu & 0xFF, vu >> 4, ((vu & 0xF) << 4) | (kpu >> 8), kpu & 0xFF, kdu >> 4,
                  ((kdu & 0xF) << 4) | (tu >> 8), tu & 0xFF])


def decode_feedback(data: bytes, pmax: float, vmax: float, tmax: float) -> tuple[int, int, float, float, float]:
    """protocol.rs's `decode_sensor_feedback`: (id's low bits, status, position, velocity, torque)."""
    pu = data[1] << 8 | data[2]
    vu = data[3] << 4 | data[4] >> 4
    tu = (data[4] & 0xF) << 8 | data[5]
    return (data[0] & 0x0F, data[0] >> 4, to_float(pu, -pmax, pmax, 16), to_float(vu, -vmax, vmax, 12),
            to_float(tu, -tmax, tmax, 12))
