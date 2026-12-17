"""Lossless non-interlaced PNGs from already filtered scanlines."""

import struct
import zlib


def _chunk(kind: bytes, body: bytes) -> bytes:
    checksum = zlib.crc32(body, zlib.crc32(kind))
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", checksum)


def png(width: int, height: int, rows, *, bits: int, colour: int, level: int = -1) -> bytes:
    """Each scanline starts with a PNG filter byte. Accept any contiguous buffer of bytes."""
    if width < 1 or height < 1:
        raise ValueError("PNG dimensions must be positive")
    header = struct.pack(">IIBBBBB", width, height, bits, colour, 0, 0, 0)
    return b"".join((b"\x89PNG\r\n\x1a\n", _chunk(b"IHDR", header),
                     _chunk(b"IDAT", zlib.compress(rows, level)), _chunk(b"IEND", b"")))
