"""The Crazyflie's camera stream as a client meets it over TCP (rtb/robots/crazyflie/stream.py): how many connections
one stream serves at once. Each connection is a thread in the world, which a match's two sides share, so a client must
not be able to hold more of them than the stream's limit. No drone, no camera: the pictures here are bytes put by hand.

A match's streams, each on its own port with its own drone's pictures, are tests/test_versus_launcher.py's; the seal's
side is tests/test_seal.py's and tests/test_versus_seal.py's.
"""

import socket
import threading

import pytest

from rtb.robots.crazyflie import stream as crazyflie_stream
from rtb.robots.crazyflie.stream import OPEN, Stream, part

PICTURE = b"\xff\xd8 a picture \xff\xd9"


@pytest.fixture
def stream():
    s = Stream("127.0.0.1", 0)  # a port the system picks, read back from the socket
    s.port = s.sock.getsockname()[1]
    yield s
    s.close()


def _client(stream: Stream) -> socket.socket:
    c = socket.create_connection((stream.host, stream.port), timeout=5.0)
    c.sendall(b"GET /stream HTTP/1.0\r\n\r\n")
    return c


def _read(c: socket.socket, n: int) -> bytes:
    """`n` bytes from the client's connection, or what came before the server closed it."""
    got = b""
    while len(got) < n:
        data = c.recv(n - len(got))
        if not data:
            break
        got += data
    return got


def _refused(stream: Stream) -> bool:
    """Whether a new client gets no answer: the server's close, or its reset, since the request went unread."""
    try:
        with _client(stream) as c:
            return _read(c, 1) == b""
    except (ConnectionResetError, BrokenPipeError):
        return True


def _threads() -> int:
    return sum(t.name.startswith("Thread") and t.is_alive() for t in threading.enumerate())


def test_a_stream_serves_its_limit_of_clients_and_closes_a_further_one_unanswered(stream, monkeypatch):
    """With the limit at 3: three clients each get the stream's opening and the picture; a fourth and a fifth get
    nothing and are closed, and hold no thread in the world. When one of the three leaves, its place comes back once
    pictures it cannot be sent have gone out, and a new client is served."""
    monkeypatch.setattr(crazyflie_stream, "MAX_CLIENTS", 3)
    before = _threads()
    served = [_client(stream) for _ in range(3)]
    stream.put(PICTURE)
    for c in served:
        assert _read(c, len(OPEN) + len(part(PICTURE))) == OPEN + part(PICTURE)
    assert _threads() == before + 3
    for _ in range(2):
        assert _refused(stream), "a client past the limit is closed with no answer"
    assert _threads() == before + 3, "a refused client holds no thread"
    served.pop().close()
    for _ in range(50):  # the stream learns a client left when a picture cannot be sent to it
        stream.put(PICTURE)
        with stream.cond:
            if len(stream.clients) == 2:
                break
        threading.Event().wait(0.02)
    again = _client(stream)
    assert _read(again, len(OPEN)) == OPEN, "the place of the client that left is free"
    stream.put(PICTURE)
    assert _read(again, len(part(PICTURE))) == part(PICTURE)
    for c in (*served, again):
        c.close()


def test_a_client_refused_for_its_request_gives_its_place_back_before_its_answer(stream, monkeypatch):
    """With the limit at 2: a request for another path is answered 404 and closed, its place given back before the
    answer, so a client that has read it and comes straight back is served though each thread that answered is held
    past its answer (as a loaded machine may hold one): after ten of them two clients are still served. Until 2
    December 2026 the place came back after the answer, and the suite on a loaded machine once saw the third refused."""
    monkeypatch.setattr(crazyflie_stream, "MAX_CLIENTS", 2)
    shutdown = socket.socket.shutdown

    def held(sock, how):  # the thread that answered, held past its answer
        shutdown(sock, how)
        threading.Event().wait(0.5)

    monkeypatch.setattr(socket.socket, "shutdown", held)
    for _ in range(10):
        c = socket.create_connection((stream.host, stream.port), timeout=5.0)
        c.sendall(b"GET /other HTTP/1.0\r\n\r\n")
        assert _read(c, 64).startswith(b"HTTP/1.0 404 Not Found")
        c.close()
    served = [_client(stream) for _ in range(2)]
    stream.put(PICTURE)
    for c in served:
        assert _read(c, len(OPEN) + len(part(PICTURE))) == OPEN + part(PICTURE)
        c.close()
