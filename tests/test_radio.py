"""Tests for Phase 3.3: world-shaped native RadioMedium, MuJoCo wall LOS raycasting,
`world/radio.jsonl` logging, and anti-collusion proxy egress allowlisting."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from rtb.box.network import (
    MODEL_API_HOSTS,
    REACH_ALLOW,
    REACH_CONFIG,
    WayOut,
    anti_collusion_files,
    is_host_allowed,
)
from rtb.core.agents import Agent
from rtb.core.case import Case
from rtb.core.radio import RadioMedium, RadioSpec
from rtb.core.runner import run_roster
from rtb.core.world import WorldMap
from rtb.fake.plant import KinematicPlant
from rtb.mujoco.plant import MujocoPlant


def test_radio_range_latency_bandwidth_and_seed_determinism():
    spec = RadioSpec(range_m=5.0, through_walls=True, latency_ms=100.0, kbps=100.0, loss=0.0)
    medium = RadioMedium(spec, seed=42, participants=("a", "b", "c"))
    pos = {
        "a": np.array([0.0, 0.0, 0.0]),
        "b": np.array([3.0, 0.0, 0.0]),   # in range
        "c": np.array([8.0, 0.0, 0.0]),   # out of range
    }

    ack = medium.send("a", {"msg": "hello"}, to="*", t=1.0, positions=pos)
    assert ack["ok"] is True
    assert ack["queued"] == 1
    assert ack["dropped"] == 1

    # Not delivered yet at t=1.05 (< 1.10 + tx_s)
    assert medium.deliver(1.05) == []
    assert medium.recv("b") == []

    # Delivered by t=1.15
    delivered = medium.deliver(1.15)
    assert len(delivered) == 1
    assert delivered[0]["from"] == "a"
    assert delivered[0]["to"] == "b"
    assert delivered[0]["payload"] == {"msg": "hello"}
    assert len(medium.recv("b")) == 1
    assert medium.recv("b") == []  # popped

    # Bandwidth cap enforced on tight budget
    tight = RadioMedium(RadioSpec(range_m=10.0, kbps=1.0, max_payload_bytes=512), seed=0, participants=("a", "b"))
    big = {"data": "x" * 400}
    r1 = tight.send("a", big, to="b", t=0.0, positions=pos)
    r2 = tight.send("a", big, to="b", t=0.0, positions=pos)
    assert r1["ok"] is True
    assert r2["ok"] is False and "bandwidth" in r2["reason"]

    # Stochastic loss is bit-identical across identical seeds
    def run_loss(seed: int) -> list[int]:
        m = RadioMedium(RadioSpec(range_m=10.0, loss=0.5, latency_ms=0.0), seed=seed, participants=("a", "b"))
        return [m.send("a", {"i": i}, to="b", t=i * 0.1, positions=pos)["queued"] for i in range(20)]

    seq1 = run_loss(7)
    seq2 = run_loss(7)
    assert seq1 == seq2
    assert 0 < sum(seq1) < 20


def test_mujoco_wall_occlusion_los_raycast():
    """Live MuJoCo raycast test in `house`: solid interior wall blocks radio when `through_walls=False`
    and passes when `through_walls=True`, while open-room line-of-sight passes cleanly."""
    case = Case.model_validate({
        "id": "p3-radio-walls",
        "engine": "mujoco",
        "world": "house",
        "say": "Wall occlusion radio test.",
        "category": ["go"],
        "seeds": {"dev": [0]},
        "limit_s": 10.0,
        "roster": [
            {
                "id": "cf_bed",
                "robot": "crazyflie",
                "spawn": "bedroom",
                "options": {"camera": False},
                "success": {"inside": {"entity": "cf_bed", "region": "kitchen"}},
            },
            {
                "id": "cf_study",
                "robot": "crazyflie",
                "spawn": "study",
                "options": {"camera": False},
                "success": {"inside": {"entity": "cf_study", "region": "kitchen"}},
            },
            {
                "id": "cf_hall",
                "robot": "crazyflie",
                "spawn": "hall",
                "options": {"camera": False},
                "success": {"inside": {"entity": "cf_hall", "region": "kitchen"}},
            },
            {
                "id": "cf_living",
                "robot": "crazyflie",
                "spawn": "living",
                "options": {"camera": False},
                "success": {"inside": {"entity": "cf_living", "region": "kitchen"}},
            },
        ],
    })

    plant = MujocoPlant(render=False)
    try:
        plant.build(case, seed=0)
        state = plant.truth()
        los_fn = plant.radio_los_fn()

        # Verify wall-separated pair (bedroom vs study) is occluded by interior walls
        bed_to_study = los_fn("cf_bed", "cf_study", state.pos["cf_bed"], state.pos["cf_study"])
        assert bed_to_study is False

        # Verify open-sightline pair (living + near neighbor 1.0 m away in same room) is clear
        p_liv = state.pos["cf_living"].copy()
        p_adj = p_liv + np.array([0.8, 0.0, 0.0])
        assert los_fn("cf_living", "cf_hall", p_liv, p_adj) is True

        # RadioMedium with through_walls=False drops wall-occluded packet
        blocked_radio = RadioMedium(
            RadioSpec(range_m=20.0, through_walls=False, latency_ms=0.0),
            seed=0,
            participants=("cf_bed", "cf_study"),
            los_fn=los_fn,
        )
        res_blocked = blocked_radio.send("cf_bed", {"ping": 1}, to="cf_study", t=0.0, positions=state.pos)
        assert res_blocked["queued"] == 0 and res_blocked["dropped"] == 1
        assert blocked_radio.summary()["dropped_wall_occluded"] == 1

        # RadioMedium with through_walls=True delivers same packet
        pass_radio = RadioMedium(
            RadioSpec(range_m=20.0, through_walls=True, latency_ms=0.0),
            seed=0,
            participants=("cf_bed", "cf_study"),
            los_fn=los_fn,
        )
        res_pass = pass_radio.send("cf_bed", {"ping": 1}, to="cf_study", t=0.0, positions=state.pos)
        assert res_pass["queued"] == 1 and res_pass["dropped"] == 0
    finally:
        plant.close()


class _ScoutRadioAgent(Agent):
    name = "scout_radio"

    def __init__(self, target_xy: tuple[float, float]):
        self.target_xy = target_xy
        self._sent = False

    def act(self, obs, state=None):
        if not self._sent:
            self._sent = True
            return [{"verb": "radio_send", "to": "runner", "payload": {"go": list(self.target_xy)}}]
        return []


class _RunnerRadioAgent(Agent):
    name = "runner_radio"

    def __init__(self):
        self._dispatched = False

    def act(self, obs, state=None):
        if not self._dispatched:
            for pkt in obs.get("radio") or ():
                if "go" in pkt.get("payload", {}):
                    self._dispatched = True
                    x, y = pkt["payload"]["go"]
                    return [{"verb": "move_to_point", "x": x, "y": y}]
        return []


def test_episode_radio_end_to_end_and_jsonl_log(tmp_path: Path):
    w = WorldMap.load("house")
    dining_xy = tuple(w.spot("dining")[:2])

    case = Case.model_validate({
        "id": "p3-radio-e2e",
        "engine": "fake",
        "world": "house",
        "say": "Scout radios dining coordinates to runner.",
        "category": ["go"],
        "seeds": {"dev": [0]},
        "limit_s": 20.0,
        "radio": {"range_m": 20.0, "through_walls": True, "latency_ms": 50.0, "kbps": 250.0},
        "roster": [
            {
                "id": "scout",
                "robot": "point",
                "spawn": "hall",
                "success": {"inside": {"entity": "scout", "region": "bedroom"}},
            },
            {
                "id": "runner",
                "robot": "point",
                "spawn": "living",
                "success": {"inside": {"entity": "runner", "region": "dining"}},
            },
        ],
    })

    out_dir = tmp_path / "radio_run"
    record = run_roster(
        KinematicPlant(max_speed=1.5),
        case,
        seed=0,
        agents={"scout": _ScoutRadioAgent(dining_xy), "runner": _RunnerRadioAgent()},
        out_dir=out_dir,
    )

    assert record["outcome"] == "runner"
    assert record["radio"]["sent"] == 1
    assert record["radio"]["delivered"] == 1

    rlog = out_dir / "world" / "radio.jsonl"
    assert rlog.is_file()
    events = [json.loads(line) for line in rlog.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [e["event"] for e in events] == ["queued", "delivered"]


def test_anti_collusion_proxy_egress_allowlist():
    way = WayOut.of(internet=True, anti_collusion=True, allow_hosts=["custom-llm.internal.example"])
    assert way.proxied is True
    assert way.anti_collusion is True
    assert "anti-collusion" in way.name
    assert way.block()["anti_collusion"] is True

    for host in MODEL_API_HOSTS:
        assert is_host_allowed(host, anti_collusion=True) is True
    assert is_host_allowed("custom-llm.internal.example", anti_collusion=True, extra_hosts=way.allow_hosts) is True
    assert is_host_allowed("pastebin.com", anti_collusion=True) is False
    assert is_host_allowed("collusion-relay.evil.org:443", anti_collusion=True) is False

    files = anti_collusion_files(way.reach, way.allow_hosts)
    conf = files[REACH_CONFIG]
    allow = files[REACH_ALLOW]
    assert "FilterDefaultDeny Yes" in conf
    assert "ConnectPort 443" in conf
    patterns = [re.compile(line) for line in allow.splitlines() if line.strip()]
    assert any(p.search("api.anthropic.com:443") for p in patterns)
    assert any(p.search("api.openai.com:443") for p in patterns)
    assert not any(p.search("pastebin.com:443") for p in patterns)
