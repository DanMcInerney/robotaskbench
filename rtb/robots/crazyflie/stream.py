"""The WiFi camera deck's pictures on the drone's own address: RTB's own MJPEG stream, a stated deviation.

**Why it is RTB's.** The deck streams "MJPEG over WiFi" from its Qualcomm QCC748M (Bitcraze's announcement, November
2026), but Bitcraze has not published that stream's protocol, nor the module's firmware. So a sealed
agent, which sees only through the product's own links, would get no picture at all. The drone's wire serves the
deck's pictures here instead, on the drone's address beside its radio, in every case whose robot options do not turn
the stream off (`camera_stream: false`, rtb/robots/crazyflie/wire.py's `CAMERA_STREAM`) or switch the camera off
(`camera: false`). See `kits.wire.camera_stream`.

**The protocol** is the common MJPEG over HTTP, so a stock client reads it (OpenCV's `cv2.VideoCapture`, a browser):
- a client opens TCP to `PORT` and sends `GET /stream` (HTTP/1.0 or 1.1; its headers are read and ignored);
- the answer is `HTTP/1.0 200 OK` with `Content-Type: multipart/x-mixed-replace; boundary=frame`, then one part per
  picture: `--frame`, `Content-Type: image/jpeg`, `Content-Length`, a blank line, the JPEG and CRLF. Nothing else is
  sent: no time, no state, no header naming the server;
- each part is the newest picture when the client is ready for one, so a slow client misses pictures instead of
  falling behind;
- any other request is answered `404 Not Found` and closed, its place given back first;
- a stream serves MAX_CLIENTS connections at once and closes a further one unanswered, as a small module's server
  refuses one: each connection is a thread in the world, which a match's two sides share, so a client cannot hold
  more of them than that. A client that leaves gives its place back when its next picture cannot be sent.

**What it carries** is the camera's pictures as the plant's video link delivers them (`Robot.camera_feed`: drawn by
the camera's thread, rtb/render/camera.py, and served once `CAMERA_LATENCY_S` old), each the JPEG the trial records in
its camera's folder (rtb/record's `eyes/front/`), byte for byte. The kit puts each new one here as its firmware ticks
(rtb/robots/crazyflie/kit.py's `every_step`), and keeps a line for each in the robot's record (`robot/`, `STREAMED`:
the time it shows, and the world's time when it was put here).

**The end** (`cut`): no more pictures go out and no new client is taken, as for a drone out of the WiFi's range; the
connections stay open, silent, until the world closes.

One `Stream` serves one drone's camera, at that drone's address: a second drone has one of its own.
"""

from __future__ import annotations

import select
import socket
import threading

STREAMED = "camera_stream.jsonl"
PORT = 19860  # beside the radio's 19850, outside the ten ports cflib's UDP scan tries (19850-19859)
PATH = b"/stream"
HEAD_MAX = 8192  # the most of a request's head read before it is refused
BOUNDARY = b"frame"
OPEN = (b"HTTP/1.0 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=" + BOUNDARY + b"\r\n"
        b"Cache-Control: no-cache\r\n\r\n")
NOT_FOUND = b"HTTP/1.0 404 Not Found\r\nContent-Length: 0\r\n\r\n"
ACCEPT_LOOK_S = 0.2  # how often the accepting thread looks for the cut
MAX_CLIENTS = 16  # connections a stream serves at once (the module's text): a stock client opens one


def part(jpeg: bytes) -> bytes:
    """One picture as the stream sends it."""
    return (b"--" + BOUNDARY + b"\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode()
            + b"\r\n\r\n" + jpeg + b"\r\n")


class Stream:
    """The deck's stream at `host`:`port` (the module's text): `put` each new picture, `cut` at the episode's end,
    `close` to release the port."""

    def __init__(self, host: str, port: int = PORT):
        self.host, self.port = host, port
        self.sock = socket.create_server((host, port))
        self.cond = threading.Condition()
        self.picture: tuple[int, bytes] | None = None  # (its number, the JPEG): the newest
        self.is_cut = False
        self.clients: list[socket.socket] = []
        self.accepting = threading.Thread(target=self._accept, daemon=True)
        self.accepting.start()

    def put(self, jpeg: bytes) -> None:
        """A new picture: each client's next part. None once cut."""
        with self.cond:
            if self.is_cut:
                return
            self.picture = ((self.picture[0] + 1) if self.picture else 1, jpeg)
            self.cond.notify_all()

    def cut(self) -> None:
        """The episode is over: nothing more goes out, and no new client is taken."""
        with self.cond:
            self.is_cut = True
            self.cond.notify_all()

    def close(self) -> None:
        self.cut()
        self.accepting.join()
        self.sock.close()
        with self.cond:
            clients, self.clients = self.clients, []
        for c in clients:
            try:
                c.shutdown(socket.SHUT_RDWR)  # a client's thread blocked on it returns
            except OSError:
                pass
            c.close()

    def _accept(self) -> None:
        while not self.is_cut:
            if not select.select([self.sock], [], [], ACCEPT_LOOK_S)[0]:
                continue
            try:
                conn, _ = self.sock.accept()
            except OSError:
                continue
            with self.cond:
                taken = not self.is_cut and len(self.clients) < MAX_CLIENTS
                if taken:
                    self.clients.append(conn)
            if taken:
                threading.Thread(target=self._serve, args=(conn,), daemon=True).start()
            else:
                conn.close()

    def _serve(self, conn: socket.socket) -> None:
        """One client: its request, then the newest picture each time there is a new one, until the cut. A client that
        goes away, or is refused, ends only its own thread and gives its place back, a refused one before its answer:
        a client that has read the answer finds its place free. Until 2 December 2026 it was given back after, and a
        client that came straight back could find it still held and be refused. After the cut a connection stays
        open, silent, for `close`."""
        try:
            head = b""
            while b"\r\n\r\n" not in head and len(head) < HEAD_MAX:
                data = conn.recv(1024)
                if not data:
                    return
                head += data
            words = head.split(b"\r\n", 1)[0].split()
            if len(words) != 3 or words[0] != b"GET" or words[1] != PATH or not words[2].startswith(b"HTTP/1."):
                if self._leave(conn):  # else cut: silent, for `close`
                    try:
                        conn.sendall(NOT_FOUND)
                        conn.shutdown(socket.SHUT_RDWR)
                    finally:
                        conn.close()
                return
            conn.sendall(OPEN)
            sent = 0
            while True:
                with self.cond:
                    self.cond.wait_for(lambda: self.is_cut or (self.picture is not None and self.picture[0] > sent))
                    if self.is_cut:
                        return
                    sent, jpeg = self.picture
                conn.sendall(part(jpeg))
        except OSError:  # the client left, or the world closed its socket
            return
        finally:
            if self._leave(conn):
                conn.close()

    def _leave(self, conn: socket.socket) -> bool:
        """`conn`'s place given back, unless the stream is cut (its connection is `close`'s then) or it was already:
        whether it was given back now."""
        with self.cond:
            gone = not self.is_cut and conn in self.clients
            if gone:
                self.clients.remove(conn)
        return gone
