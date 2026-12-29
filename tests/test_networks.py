"""A trial's networks (rtb/box/subnets.py, its `make_network`): each has a /28 of RTB's own range, so that many trials
don't use up Docker's default pools. And what a solver's fence lets through (rtb/box/network.py). Docker is stood in
for."""

import ipaddress
import subprocess

import pytest

from rtb.box import subnets
from rtb.box.network import PRIVATE, fence_rules, resolver_upstreams
from rtb.hosts import docker_cli


@pytest.fixture
def docker(monkeypatch):
    """A Docker that makes networks and refuses one whose subnet another of its networks has, with Docker's words."""
    made: dict[str, str | None] = {}

    def fake(*args, check=True, stderr=False, timeout=None):
        if args[:2] == ("network", "create"):
            name, subnet = args[-1], args[args.index("--subnet") + 1]
            if any(ipaddress.ip_network(subnet).overlaps(ipaddress.ip_network(s)) for s in made.values()):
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
        subnets.make_network(f"rtb-net-{k}")
    subnets_made = [ipaddress.ip_network(s) for s in docker.values()]
    whole = ipaddress.ip_network(subnets.RANGE)
    assert len(set(subnets_made)) == 40 and all(s.prefixlen == subnets.PREFIX and s.subnet_of(whole)
                                                 for s in subnets_made)
    defaults = [f"172.{b}.0.0/16" for b in range(17, 32)] + ["192.168.0.0/16"]
    assert not any(s.overlaps(ipaddress.ip_network(pool)) for s in subnets_made for pool in defaults)


def test_a_subnet_docker_has_is_passed_over_and_one_the_host_routes_is_never_tried(docker, monkeypatch):
    first = next(subnets.candidates("rtb-net-a"))
    docker["someone-elses"] = str(first)  # another network on Docker has it: the next is tried
    subnets.make_network("rtb-net-a")
    assert docker["rtb-net-a"] != str(first) and ipaddress.ip_network(docker["rtb-net-a"]).subnet_of(
        ipaddress.ip_network(subnets.RANGE))
    monkeypatch.setattr(subnets, "host_routes", lambda: [first])  # a VPN's route over it: not even tried
    assert first not in list(subnets.candidates("rtb-net-a"))


def test_a_refusal_but_an_overlap_is_not_tried_again(docker, monkeypatch):
    calls = []

    def refuses(*args, **kw):
        calls.append(args)
        raise subprocess.CalledProcessError(1, args, "", "Error response from daemon: some other refusal")

    monkeypatch.setattr(docker_cli, "docker", refuses)
    with pytest.raises(subnets.NetworkUnavailable, match="some other refusal"):
        subnets.make_network("rtb-net-b")
    assert len(calls) == 1


def test_a_range_that_holds_no_network_is_refused_by_name(monkeypatch):
    for bad in ("not-a-range", "172.16.0.0/29", "fd00::/64"):
        monkeypatch.setenv("RTB_NETWORKS", bad)
        with pytest.raises(ValueError, match="RTB_NETWORKS"):
            subnets.rtb_range()


def test_the_fence_lets_dns_through_to_the_plain_upstream_only_and_before_it_refuses_any_private_address():
    """Docker writes the upstreams of its resolver into the proxy's resolv.conf. One queried from the container (a plain
    address) may sit in a refused range. One marked `host(...)` is queried from the host, and an IPv6 one has no
    route."""
    resolv = ("nameserver 127.0.0.11\noptions ndots:0\n"
              "# ExtServers: [host(192.168.65.7) 192.168.65.254 2606:4700:4700::1111]\n")
    upstreams = resolver_upstreams(resolv)
    assert upstreams == ["192.168.65.254"]
    dns = [["-A", "OUTPUT", "-p", proto, "-d", "192.168.65.254", "--dport", "53", "-j", "ACCEPT"]
           for proto in ("udp", "tcp")]
    rules = fence_rules(upstreams)
    first = next(i for i, rule in enumerate(rules) if "REJECT" in rule)
    assert [rule for rule in rules if "--dport" in rule] == dns and all(rules.index(rule) < first for rule in dns)
    assert [rule[rule.index("-d") + 1] for rule in rules[first:]] == list(PRIVATE)
    with pytest.raises(ValueError, match="ExtServers"):
        resolver_upstreams("nameserver 10.0.0.1\n")
