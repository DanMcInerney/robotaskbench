"""An MCAP 0 reader written from the format's specification alone (mcap.dev/spec), not from RTB's writer, for the tests
of `rtb dev export` (tests/test_record.py): it reads a file's every record and checks what a reader relies on, raising
AssertionError on the first thing that is not as the specification has it.

Checked: the magic at both ends; the footer where the end says; every schema before a channel that names it and every
channel before a message on it; each chunk's records, sizes and CRC, each message's time within its chunk's span;
the summary's groups where the summary offsets say, of the records they say; the statistics' counts against the
messages, schemas, channels, chunks and metadata read; every chunk index at its chunk, every message index it names
at a message index of that channel, and each of that index's entries at a message of its channel and time in the
chunk; and each channel's sequence numbers from 0 in order.
"""

from __future__ import annotations

import json
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path

MAGIC = b"\x89MCAP0\r\n"
HEADER, FOOTER, SCHEMA, CHANNEL, MESSAGE, CHUNK, MESSAGE_INDEX = 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07
CHUNK_INDEX = 0x08
STATISTICS, METADATA, METADATA_INDEX, SUMMARY_OFFSET, DATA_END = 0x0B, 0x0C, 0x0D, 0x0E, 0x0F
FOOTER_BYTES = 1 + 8 + 20  # opcode, length, summary_start, summary_offset_start, summary_crc


def _string(b: bytes, i: int) -> tuple[str, int]:
    (n,) = struct.unpack_from("<I", b, i)
    return b[i + 4:i + 4 + n].decode("utf-8"), i + 4 + n


def _strings(b: bytes, i: int) -> tuple[dict[str, str], int]:
    (n,) = struct.unpack_from("<I", b, i)
    end, i, out = i + 4 + n, i + 4, {}
    while i < end:
        k, i = _string(b, i)
        out[k], i = _string(b, i)
    assert i == end, "a map's entries overrun its length"
    return out, end


def _chunk_records(b: bytes, at: int) -> bytes:
    """The records of the uncompressed chunk at `at`."""
    _compression, i = _string(b, at + 9 + 28)
    (n,) = struct.unpack_from("<Q", b, i)
    return b[i + 8:i + 8 + n]


def _records(b: bytes, i: int, end: int):
    while i < end:
        op, n = struct.unpack_from("<BQ", b, i)
        assert i + 9 + n <= end, f"a record at {i} overruns its section"
        yield i, op, b[i + 9:i + 9 + n]
        i += 9 + n
    assert i == end, "records overrun their section"


@dataclass
class Mcap:
    """What the file holds: each topic's schema name and its messages, (log time in ns, the decoded JSON), in order of
    time; each metadata record by name; and the channels' own metadata by topic."""

    schemas: dict[str, str] = field(default_factory=dict)  # topic: its schema's name
    messages: dict[str, list[tuple[int, object]]] = field(default_factory=dict)
    channel_metadata: dict[str, dict[str, str]] = field(default_factory=dict)
    metadata: dict[str, dict[str, str]] = field(default_factory=dict)


def read(path: Path) -> Mcap:
    b = Path(path).read_bytes()
    assert b[:8] == MAGIC and b[-8:] == MAGIC, "MCAP's magic at the start and the end"
    foot_at = len(b) - 8 - FOOTER_BYTES
    op, n = struct.unpack_from("<BQ", b, foot_at)
    assert (op, n) == (FOOTER, 20), "the footer just before the closing magic"
    summary_start, offsets_start, _crc = struct.unpack_from("<QQI", b, foot_at + 9)
    assert 8 < summary_start <= offsets_start <= foot_at, "the summary and its offsets before the footer"
    schemas: dict[int, str] = {}
    channels: dict[int, str] = {}
    out = Mcap()
    chunks, seqs, n_metadata = [], {}, 0
    data_end = False
    for at, op, body in _records(b, 8, summary_start):
        assert not data_end, "nothing after the data end record in the data section"
        if op == HEADER:
            _string(body, _string(body, 0)[1])
        elif op == SCHEMA:
            (sid,) = struct.unpack_from("<H", body, 0)
            name, i = _string(body, 2)
            encoding, i = _string(body, i)
            (size,) = struct.unpack_from("<I", body, i)
            assert encoding == "jsonschema" and isinstance(json.loads(body[i + 4:i + 4 + size]), dict), name
            schemas[sid] = name
        elif op == CHANNEL:
            cid, sid = struct.unpack_from("<HH", body, 0)
            topic, i = _string(body, 4)
            encoding, i = _string(body, i)
            meta, _ = _strings(body, i)
            assert sid in schemas, f"{topic}'s schema before it"
            assert encoding == "json", topic
            channels[cid] = topic
            out.schemas[topic], out.channel_metadata[topic], out.messages[topic] = schemas[sid], meta, []
        elif op == CHUNK:
            t0, t1, size, crc = struct.unpack_from("<QQQI", body, 0)
            compression, i = _string(body, 28)
            (records_n,) = struct.unpack_from("<Q", body, i)
            records = body[i + 8:i + 8 + records_n]
            assert compression == "" and len(records) == size, "an uncompressed chunk of the size it says"
            assert crc == 0 or zlib.crc32(records) == crc, "a chunk's CRC"
            chunks.append((at, len(body) + 9, t0, t1))
            for _, mop, m in _records(records, 0, len(records)):
                assert mop == MESSAGE, "a chunk of messages"
                cid, seq, log_t, _pub = struct.unpack_from("<HIQQ", m, 0)
                assert cid in channels, "a message's channel before it"
                assert t0 <= log_t <= t1, "a message within its chunk's span"
                assert seq == seqs.get(cid, 0), "each channel's sequence from 0, in order"
                seqs[cid] = seq + 1
                out.messages[channels[cid]].append((log_t, json.loads(m[22:])))
        elif op == METADATA:
            name, i = _string(body, 0)
            out.metadata[name], _ = _strings(body, i)
            n_metadata += 1
        elif op == DATA_END:
            data_end = True
    assert data_end, "the data section ends with its data end record"
    groups = {}
    for _, op, body in _records(b, offsets_start, foot_at):
        assert op == SUMMARY_OFFSET, "the summary offsets alone after the summary"
        group, start, length = struct.unpack_from("<BQQ", body, 0)
        assert summary_start <= start and start + length <= offsets_start, "a group within the summary"
        assert all(gop == group for _, gop, _ in _records(b, start, start + length)), "a group of one record kind"
        groups[group] = (start, start + length)
    assert set(groups) >= {SCHEMA, CHANNEL, STATISTICS, CHUNK_INDEX}, sorted(groups)
    [(_, _, stats)] = list(_records(b, *groups[STATISTICS]))
    count, n_schemas, n_channels, _att, n_meta, n_chunks, _t0, _t1 = struct.unpack_from("<QHIIIIQQ", stats, 0)
    assert (count, n_schemas, n_channels, n_meta, n_chunks) == (
        sum(map(len, out.messages.values())), len(schemas), len(channels), n_metadata, len(chunks)), "statistics"
    (size,) = struct.unpack_from("<I", stats, 42)
    per = dict(struct.unpack_from("<HQ", stats, 46 + 10 * k) for k in range(size // 10))
    assert per == {cid: len(out.messages[topic]) for cid, topic in channels.items()}, "each channel's count"
    for _, _, body in _records(b, *groups[CHUNK_INDEX]):
        t0, t1, chunk_at, chunk_len = struct.unpack_from("<QQQQ", body, 0)
        assert (chunk_at, chunk_len, t0, t1) in chunks, "a chunk index at its chunk"
        records = _chunk_records(b, chunk_at)
        (size,) = struct.unpack_from("<I", body, 32)
        for k in range(size // 10):
            cid, index_at = struct.unpack_from("<HQ", body, 36 + 10 * k)
            op, n = struct.unpack_from("<BQ", b, index_at)
            assert op == MESSAGE_INDEX, "a message index where its chunk index says"
            index_cid, pairs_n = struct.unpack_from("<HI", b, index_at + 9)
            assert index_cid == cid, "a message index of the channel its chunk index says"
            for j in range(pairs_n // 16):
                log_t, offset = struct.unpack_from("<QQ", b, index_at + 15 + 16 * j)
                mop, _n = struct.unpack_from("<BQ", records, offset)
                m_cid, _seq, m_t = struct.unpack_from("<HIQ", records, offset + 9)
                assert (mop, m_cid, m_t) == (MESSAGE, cid, log_t), "a message index's entry at its message"
    for topic in out.messages:
        out.messages[topic].sort(key=lambda m: m[0])
    return out
