"""The agents' logins that a box is lent, and what comes back of them."""

import base64
import io
import json
import tarfile
from pathlib import PurePosixPath

import pytest

from rtb.box import login
from rtb.box.solver import Solver


@pytest.fixture
def here(tmp_path, monkeypatch):
    """This machine's codex login."""
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setattr(login, "lock_path", lambda: tmp_path / "logins.lock")
    (tmp_path / "codex").mkdir()
    return tmp_path / "codex" / "auth.json"


def lent(given: bytes) -> login.Lent:
    return login.Lent("box", {"codex": ("/home/agent/.codex/auth.json", given)})


def expiring(at: int) -> bytes:
    """A codex login whose access token, a JWT, expires `at` that moment."""
    head, body = (base64.urlsafe_b64encode(json.dumps(said).encode()).decode().rstrip("=")
                  for said in ({"alg": "HS256", "typ": "JWT"}, {"sub": "u", "exp": at}))
    return json.dumps({"tokens": {"access_token": f"{head}.{body}.sig1234567890abcdef"}}).encode()


def test_a_login_is_one_rtb_knows_named_once_and_signed_in_on_the_machine_that_lends_it(here):
    """A bench file's check takes any that RTB knows: another machine may lend it."""
    for wrong, why in ((["gemini"], "no login 'gemini': the logins are codex, claude-code, antigravity"),
                       (["codex", "codex"], "each once")):
        with pytest.raises(ValueError, match=why):
            Solver.of({"name": "x", "logins": wrong}, here=False)
    codex = {"name": "x", "logins": ["codex"]}
    assert Solver.of(codex, here=False).logins == ["codex"]
    with pytest.raises(ValueError, match="solver x: not signed in on this machine: codex .no .*codex/auth.json"):
        Solver.of(codex)
    here.write_text("{}")
    assert Solver.of(codex).logins == ["codex"]


def test_a_lent_login_and_every_folder_it_is_in_are_the_box_users(tmp_path, monkeypatch):
    """A folder left to root is one the agent can't write its other files in."""
    monkeypatch.setattr(login.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(login, "lock_path", lambda: tmp_path / "logins.lock")
    monkeypatch.setattr(login, "_user", lambda box: (1000, 1001, PurePosixPath("/home/agent")))
    sent = []
    monkeypatch.setattr(login, "_docker", lambda *args, data: sent.append(data))
    mine = login.KINDS["antigravity"].here()
    mine.parent.mkdir(parents=True)
    mine.write_bytes(b"{}")
    file = f"home/agent/.gemini/antigravity-cli/{mine.name}"
    assert login.lend(["antigravity"], "box").given == {"antigravity": (f"/{file}", b"{}")}
    with tarfile.open(fileobj=io.BytesIO(sent[0])) as tar:
        assert [(m.name, m.uid, m.gid, m.mode) for m in tar] == [
            ("home/agent/.gemini", 1000, 1001, 0o700),
            ("home/agent/.gemini/antigravity-cli", 1000, 1001, 0o700), (file, 1000, 1001, 0o600)]


def test_what_is_scrubbed_of_a_login_is_each_token_it_held_and_no_other_text():
    """The longest first, and of a copy read back only what took a token's place."""
    access, refresh, account, refreshed = "a" * 40, "r" * 64, "acct-0123456789abcdef", "n" * 50
    held = {"auth_mode": "chatgpt", "last_refresh": "2026-12-01",
            "tokens": {"access_token": access, "refresh_token": refresh, "ids": [account, "short"]}}
    kept = lent(json.dumps(held).encode())
    assert kept.words() == [refresh, access, account]
    back = {"tokens": {**held["tokens"], "access_token": refreshed, "mine": "the report of my run, kept"},
            "notes": ["the first line of my report"]}
    kept.back["codex"] = [json.dumps(back).encode()]
    assert kept.words() == [refresh, refreshed, access, account]


def test_a_login_the_box_refreshed_is_given_back_unless_this_machine_signed_in_again(here, monkeypatch):
    given, first, second = (json.dumps({"t": c * 20}).encode() for c in "abc")
    here.write_bytes(given)
    copies = [given, first, first, second]  # the box's copy, as each read finds it
    monkeypatch.setattr(login, "_read_back", lambda box, inside: copies.pop(0))
    box = lent(given)
    back = "the box refreshed its codex login: given back to this machine"
    assert [login.give_back(box) for _ in range(4)] == [[], [back], [], [back]]
    assert here.read_bytes() == second and here.stat().st_mode & 0o777 == 0o600
    assert sorted(box.words()) == ["a" * 20, "b" * 20, "c" * 20]
    here.write_bytes(b'{"signed": "in again"}')
    copies[:] = [json.dumps({"t": "d" * 20}).encode()]
    assert login.give_back(box) == ["the box refreshed its codex login while this machine's changed too: this "
                                    "machine's is kept"]
    assert here.read_bytes() == b'{"signed": "in again"}'


def test_of_boxes_that_each_renewed_a_login_the_latest_expiry_is_kept(here, monkeypatch):
    now = 1_800_000_000
    here.write_bytes(expiring(now + 120))
    boxes = [lent(expiring(now + 120)) for _ in range(3)]
    for box, renewed_s, kept_s, said in zip(boxes, (1000, 2000, 500), (1000, 2000, 2000),
                                            ("given back", "newer expiry", "machine's is kept")):
        monkeypatch.setattr(login, "_read_back", lambda name, inside, s=renewed_s: expiring(now + s))
        assert said in login.give_back(box)[0]
        assert login.token_expiry(here.read_bytes()) == now + kept_s


def test_an_expiry_is_read_from_either_agents_login_and_from_nothing_else():
    claude = {"claudeAiOauth": {"accessToken": "a" * 40, "refreshToken": "r" * 40, "expiresAt": 1_800_000_000_000}}
    assert login.token_expiry(json.dumps(claude).encode()) == login.token_expiry(expiring(1_800_000_000)) == 1.8e9
    for odd in (b"", b"[]", b"\xff", b'{"tokens": null}', b'{"tokens": {"access_token": "a.b.c"}}',  # what a solver
                b'{"claudeAiOauth": 3}', b'{"claudeAiOauth": {"expiresAt": 1' + b"0" * 400 + b"}}"):  # may write there
        assert login.token_expiry(odd) is None, odd
