"""The Microduck's camera, as `mediad --sim-camera` reads it: a unit in the robot's container, the standard library
only, so the robot's image holds none of RTB's world. It listens on loopback at `microduck.camera.PORT` and sends one
frame each 1/30 s of the wall: a little-endian u32 of the frame's length, then the frame, UYVY at 1280x720, the maker's
own format (rtb/robots/microduck/camera.py).

**The picture** is the newest in the ring in the camera's volume, already UYVY (rtb/kits/picture_ring.py, which lies
beside this file in the robot's image: its layout, its reader, and the camera's delay, of which this robot's sheet
states none). It's read with `pread`, never mapped, into a spare buffer, and kept only if it wasn't torn. Until the
first picture, and on a run with no camera, the frame is a still mid-grey: `webrtcsink` registers the robot as a producer only once it has a frame,
and with no producer a solver has no session, so no `control` channel and no robot. A camera that falls behind has its
newest picture sent again, as a stalled pipeline would.

It never waits on `mediad`: a frame is sent without blocking, and a frame not yet gone when the next is due is
finished first and the period it missed is skipped, as a camera that drops a frame does. A late wake skips the
periods it missed too, so the rate on the wall stays at 30 or under. A line a minute in its log says what it sent and
how old the pictures were when first sent.
"""

import os
import selectors
import socket
import struct
import sys
import time

if __package__:
    from rtb.kits.picture_ring import Ring, raw_parts
else:  # run as a file in the robot's image under `python3 -I`, which leaves the file's own folder off the path
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from picture_ring import Ring, raw_parts

WIDTH, HEIGHT, FPS = 1280, 720, 30  # microduck.camera's
PORT = 7901
PARTS = raw_parts("head", WIDTH, HEIGHT, 2)  # its PARTS
FRAME_BYTES = PARTS[0].room
PERIOD_NS = 1_000_000_000 // FPS
LENGTH = struct.pack("<I", FRAME_BYTES)
GREY = LENGTH + b"\x80" * FRAME_BYTES  # U, Y, V, Y all at 128: mid-grey
RING = "/run/rtb/camera/pictures"  # rtb/hosts/realtime's PICTURES, in the camera's volume


def serve(host: str = "127.0.0.1", port: int = PORT, ring_path: str = RING) -> None:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((host, port))
    listener.listen(1)
    listener.setblocking(False)
    sel = selectors.DefaultSelector()
    sel.register(listener, selectors.EVENT_READ)
    conn: socket.socket | None = None
    pending = memoryview(b"")
    frame, spare = bytearray(GREY), bytearray(GREY)  # the frame sent, and the next picture's buffer
    ring = Ring(ring_path, PARTS)
    due = time.monotonic_ns()
    sent = skipped = pictures = said = 0
    age_sum = age_max = 0

    def drop() -> None:
        nonlocal conn, pending
        if conn is not None:
            sel.unregister(conn)
            conn.close()
        conn, pending = None, memoryview(b"")

    while True:
        now = time.monotonic_ns()
        if now >= due:
            if conn is not None and pending:
                skipped += 1  # the last frame is still going: finish it, and this period has none
            else:
                got = ring.next(now, [memoryview(spare)[len(LENGTH):]])
                if got is not None:
                    frame, spare = spare, frame
                    pictures += 1
                    age = time.monotonic_ns() - got.shown
                    age_sum, age_max = age_sum + age, max(age_max, age)
                if conn is not None:
                    pending = memoryview(frame)
                    sent += 1
            due += PERIOD_NS * max(1, (now - due) // PERIOD_NS + 1)
        timeout = max(0.0, (due - time.monotonic_ns()) / 1e9)
        for key, events in sel.select(timeout):
            if key.fileobj is listener:
                try:
                    new, _ = listener.accept()
                except BlockingIOError:
                    continue
                drop()
                new.setblocking(False)
                conn = new
                sel.register(conn, selectors.EVENT_READ)
            elif key.fileobj is conn and events & selectors.EVENT_READ:
                try:
                    if not conn.recv(4096):
                        drop()
                except BlockingIOError:
                    pass
                except OSError:
                    drop()
        if conn is not None and pending:
            try:
                pending = pending[conn.send(pending):]
            except BlockingIOError:
                pass
            except OSError:
                drop()
            if conn is not None:
                sel.modify(conn, selectors.EVENT_READ | (selectors.EVENT_WRITE if pending else 0))
        if sent >= said + FPS * 60:  # a line a minute, for the unit's log
            said = sent
            mean = age_sum / pictures / 1e6 if pictures else 0.0
            print(f"feed: {sent} frames sent, {pictures} pictures, {skipped} periods skipped, {ring.torn} torn reads; "
                  f"pictures {mean:.1f} ms old at their first send on average, {age_max / 1e6:.1f} ms at most",
                  flush=True)


if __name__ == "__main__":
    serve(*(sys.argv[1:2] or ["127.0.0.1"]))
    os._exit(0)
