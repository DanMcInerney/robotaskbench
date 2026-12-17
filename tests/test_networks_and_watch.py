"""Each network RTB makes has a /28 of RTB's own range (rtb/box/subnets.py, `trial.make_network`; the plan's A2, 29
November 2026), so a run of 40 trials has its networks where Docker's default pools held about 31 in all, and carries its
trial's labels, by which the machine's keeper removes it. Docker is stood in for here: the stand-in refuses a subnet
one of its networks has, as Docker does. (A look at Docker's disk for a trial is the keeper's now:
tests/test_keeper.py.)
"""

import ipaddress
import subprocess

import pytest

from rtb.hosts import docker_cli
from rtb.box import subnets
from rtb.trial import trial as seal


@pytest.fixture
def docker(monkeypatch):
    """A Docker that makes networks and refuses one whose subnet another of its networks has, with Docker's words."""
    made: dict[str, str | None] = {}

    def fake(*args, check=True, stderr=False, timeout=None):
        if args[:2] == ("network", "create"):
            name, subnet = args[-1], (args[args.index("--subnet") + 1] if "--subnet" in args else None)
            if subnet is not None and any(ipaddress.ip_network(subnet).overlaps(ipaddress.ip_network(s))
                                          for s in made.values() if s is not None):
                raise subprocess.CalledProcessError(1, args, "", "Error response from daemon: Pool overlaps with other "
                                                                 "one on this address space")
            made[name] = subnet
            return ""
        raise AssertionError(f"not stood in for: docker {' '.join(args)}")

    monkeypatch.setattr(docker_cli, "docker", fake)
    monkeypatch.setattr(subnets, "host_routes", lambda: [])
    monkeypatch.delenv("RTB_NETWORKS", raising=False)
    return made


def test_forty_networks_each_get_a_subnet_of_rtbs_range_and_none_of_dockers_pools(docker):
    for k in range(40):
        seal.make_network(f"rtb-net-{k}")
    subnets_made = [ipaddress.ip_network(s) for s in docker.values()]
    whole = ipaddress.ip_network(subnets.RANGE)
    assert len(set(subnets_made)) == 40 and all(s.prefixlen == subnets.PREFIX and s.subnet_of(whole)
                                                 for s in subnets_made)
    defaults = [ipaddress.ip_network(f"172.{b}.0.0/16") for b in range(17, 32)] + [ipaddress.ip_network("192.168.0.0/16")]
    assert not any(s.overlaps(pool) for s in subnets_made for pool in defaults)


def test_a_subnet_docker_has_is_passed_over_and_one_the_host_routes_is_never_tried(docker, monkeypatch):
    first = next(subnets.candidates("rtb-net-a"))
    docker["someone-elses"] = str(first)  # another network on Docker has it: the next is tried
    seal.make_network("rtb-net-a")
    assert docker["rtb-net-a"] != str(first) and ipaddress.ip_network(docker["rtb-net-a"]).subnet_of(
        ipaddress.ip_network(subnets.RANGE))
    monkeypatch.setattr(subnets, "host_routes", lambda: [first])  # a VPN's route over it: not even tried
    assert first not in list(subnets.candidates("rtb-net-a"))


def test_a_caller_s_own_subnet_is_kept_and_a_refusal_but_an_overlap_is_not_tried_again(docker, monkeypatch):
    seal.make_network("rtb-net-own", "--subnet", "10.200.0.0/24")
    assert docker["rtb-net-own"] == "10.200.0.0/24"
    calls = []

    def refuses(*args, **kw):
        calls.append(args)
        raise subprocess.CalledProcessError(1, args, "", "Error response from daemon: some other refusal")

    monkeypatch.setattr(docker_cli, "docker", refuses)
    with pytest.raises(seal.NetworkUnavailable, match="some other refusal"):
        seal.make_network("rtb-net-b")
    assert len(calls) == 1


def test_a_range_that_holds_no_network_is_refused_by_name(monkeypatch):
    for bad in ("not-a-range", "172.16.0.0/29", "fd00::/64"):
        monkeypatch.setenv("RTB_NETWORKS", bad)
        with pytest.raises(ValueError, match="RTB_NETWORKS"):
            subnets.rtb_range()
