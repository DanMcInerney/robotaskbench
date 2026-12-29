"""Fair chains drawn from the worlds' vocabularies (rtb/core/chains.py) by `rtb tasks --draw` and a bench file's
`chains:`. Fair is each task a block that the robot's reference has done in that world, in a chain the composer takes
and the robot can attempt on its product's own link. No trial runs here: whether a drawn chain's reference does it is
its gates' to say."""

import json
from pathlib import Path

import pytest

import rtb
from rtb.__main__ import main
from rtb.core import yamlfile
from rtb.core.case import load_case
from rtb.core.case_id import CaseId
from rtb.core.compose import chain_id
from rtb.core.pairs import attempt
from rtb.core.world import REPO

MANIFEST = yamlfile.load(REPO / "cases" / "shipped.yaml")


def drawn(capsys, n: int, *argv: str) -> list[str]:
    """`rtb tasks --draw N ARGV`'s chains."""
    assert main(["tasks", "--draw", str(n), *argv]) == 0
    return capsys.readouterr().out.splitlines()


def blocks_of(chain: str) -> list[str]:
    return [task.partition(":")[0].strip() for task in chain.partition(": ")[2].split(",")]


def test_rtb_tasks_draws_the_same_fair_chains_for_a_seed_in_every_world_each_one_composed_and_attemptable(capsys):
    """LeKiwi's are of the six blocks its cases ship with, and never a Follow, whose walker outpaces it. Two robots get
    the blocks both are known to do. The reBot B601-DM's are at each world's station alone, with no heading, where no
    robot of the floor can do them."""
    chains = drawn(capsys, 32, "--seed", "5")
    assert len(set(chains)) == 32 and drawn(capsys, 32, "--seed", "5") == chains
    assert drawn(capsys, 12, "--seed", "5") == chains[:12] != drawn(capsys, 12, "--seed", "6")
    seen = set()
    for chain in chains:
        case = load_case(chain)
        assert case.id == chain_id(chain) and not attempt(case, "lekiwi", sealed=True), chain
        for block in blocks_of(chain):
            assert "lekiwi" in MANIFEST[str(CaseId(case.world, (block,)))], (chain, block)
            seen.add((case.world, block))
    assert {world for world, _ in seen} == {"house", "office", "street", "depot"}
    assert {block for _, block in seen} == {"go", "find", "dock", "pickup", "push", "carry"}
    both = drawn(capsys, 10, "--world", "office", "--world", "street", "--robot", "turtlebot3", "--robot", "microduck")
    assert {b for chain in both for b in blocks_of(chain)} == {"go", "find", "dock", "cover"}
    assert all(chain.startswith(("office@", "street@")) for chain in both)
    stations = {"house": "dining_arm", "office": "desk_arm", "street": "cafe_arm", "depot": "shelf_arm"}
    arm = drawn(capsys, 12, "--robot", "b601")
    for chain in arm:
        world, _, rest = chain.partition("@")
        assert rest.startswith(f"{stations[world]}: ") and set(blocks_of(chain)) <= {"find", "pickup", "place"}, chain
        case = load_case(chain)
        assert not attempt(case, "b601", sealed=True) and attempt(case, "lekiwi", sealed=True), chain
    assert {chain.partition("@")[0] for chain in arm} == set(stations)
    assert {b for chain in arm for b in blocks_of(chain)} == {"find", "pickup", "place"}


def test_a_draw_that_cannot_be_made_is_refused_by_name_with_how_many_chains_it_gave(capsys):
    """LeKiwi has 160 lone Docks in the house: 20 start spots, 8 headings."""
    for argv, says in (("--world office --robot unitree_go2",
                        "world office: no block that unitree_go2 is known to do there"),
                       ("--world house --robot lekiwi --blocks dock --tasks 1 --draw 161",
                        "world house: 160 distinct chains of 1 to 1 tasks fair for lekiwi, not 161"),
                       ("--blocks go,fly", "no block fly"),
                       ("--world house --robot b601 --robot lekiwi", "b601 and lekiwi work in different settings "
                        "(b601 at a station; lekiwi on the floor), and a chain is in one")):
        assert main(["tasks", "--draw", "4", *argv.split()]) == 2, argv
        err = capsys.readouterr().err
        assert says in err and len(err.strip().splitlines()) == 1, err


def test_rtb_robots_says_where_each_robot_works_what_it_can_do_there_and_on_what_grounds(capsys):
    """A block is proven by the world's own case that lists the robot, and a variant of that case proves nothing: the
    house's Follow of a slow dog ships with LeKiwi, which has yet to follow a walker."""
    def verdicts(world: str) -> dict:
        assert main(["robots", "lekiwi", "b601", "--world", world, "--json"]) == 0
        return {(r, b): (v["verdict"], v["why"]) for r, row in json.loads(capsys.readouterr().out)[world].items()
                for b, v in row.items()}

    shown = verdicts("depot")
    assert {b for (r, b), (v, _) in shown.items() if r == "b601" and v == "proven"} == {"find", "pickup", "place"}
    assert shown["b601", "find"] == ("proven", "d1-find-b")
    assert shown["b601", "push"] == ("cannot", "push is done on the floor, and b601 works at a station")
    assert shown["lekiwi", "place"][0] == "unproven"
    assert shown["lekiwi", "pickup"] == ("proven", "d1-pickup")
    assert shown["lekiwi", "follow"][0] == "unproven" and shown["lekiwi", "cover"][0] == "cannot"
    house = verdicts("house")
    assert "lekiwi" in MANIFEST["h1-follow-d"] and house["lekiwi", "follow"][0] == "unproven"


def test_a_copy_of_a_shipped_map_proves_nothing_and_a_shipped_world_is_one_however_it_is_named(
        capsys, tmp_path, monkeypatch):
    """No reference has run in a copy of the house's map, so no chain is drawn there. `house` and `worlds/house.yaml`
    are one world."""
    monkeypatch.chdir(tmp_path)
    Path("hangar.yaml").write_text((REPO / "worlds" / "house.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    assert main(["robots", "lekiwi", "--world", "hangar.yaml", "--json"]) == 0
    row = json.loads(capsys.readouterr().out)["hangar.yaml"]["lekiwi"]
    assert row["go"]["verdict"] == "unproven" and "proven" not in {v["verdict"] for v in row.values()}
    assert main(["tasks", "--draw", "2", "--world", "hangar.yaml"]) == 2
    assert "no block that lekiwi is known to do there" in capsys.readouterr().err
    chains = drawn(capsys, 6, "--world", "house", "--seed", "3")
    assert drawn(capsys, 6, "--world", "worlds/house.yaml", "--seed", "3") == chains
    assert all(chain.startswith("house@") for chain in chains)
    assert main(["tasks", "--draw", "2", "--world", "house", "--world", "worlds/house.yaml"]) == 2
    assert "a world is asked for twice: house, worlds/house.yaml" in capsys.readouterr().err


def bench(*entries: dict, robots: tuple[str, ...] = ("lekiwi",)) -> dict:
    return {"name": "drawn", "robots": list(robots), "trials": list(entries)}


def test_a_bench_files_chains_are_those_rtb_tasks_draws_for_its_robots_each_a_trial_under_its_id(capsys, tmp_path):
    """Alike from a file and from Python. An entry gives a case, chains or a match, one of the three."""
    wanted = drawn(capsys, 3, "--world", "office", "--world", "depot", "--robot", "lekiwi", "--seed", "2")
    entry = {"chains": {"count": 3, "seed": 2, "worlds": ["office", "depot"]}, "seeds": [0, 1]}
    path = tmp_path / "drawn.yaml"
    path.write_text(json.dumps(bench(entry)), encoding="utf-8")  # JSON is YAML
    for given in (path, bench(entry)):
        trials = rtb.check(given).trials
        assert [(t.case, t.robot, t.seed) for t in trials] == [(c, "lekiwi", s) for c in wanted for s in (0, 1)]
        assert [t.id for t in trials] == [f"1-{chain_id(c)}-lekiwi-seed{s}" for c in wanted for s in (0, 1)]
    with pytest.raises(rtb.Refused, match="gives `case:` .*, `chains:` .* or `match:` .*, one of the three"):
        rtb.check(bench({"case": "h1-go", "chains": {"count": 2}}))
    with pytest.raises(rtb.Refused, match="chains are drawn for robots: give `robots`, the file's or the entry's"):
        rtb.check(bench({"chains": {"count": 2}}, robots=()))
    with pytest.raises(SystemExit):
        main(["tasks", "--seed", "2"])
    assert "--seed and --blocks are --draw's: give them with --draw N" in capsys.readouterr().err


def test_a_range_of_tasks_is_read_alike_on_the_command_line_and_in_a_bench_file(capsys, tmp_path):
    """And what is no range is refused in the same words by each."""
    for text, pair in (("2-3", [2, 3]), ("2", [2, 2])):
        path = tmp_path / "bench.yaml"
        path.write_text("name: b\nrobots: [lekiwi]\ntrials: [{chains: {count: 4, tasks: " + text +
                        ", worlds: [house], blocks: [go]}, seeds: [0]}]\n", encoding="utf-8")
        typed = bench({"chains": {"count": 4, "tasks": pair, "worlds": ["house"], "blocks": ["go"]}, "seeds": [0]})
        chains = drawn(capsys, 4, "--world", "house", "--tasks", text, "--blocks", "go")
        assert [t.case for t in rtb.check(path).trials] == [t.case for t in rtb.check(typed).trials] == chains
        assert all(pair[0] <= len(blocks_of(chain)) <= pair[1] for chain in chains)
        assert main(["tasks", "--tasks", text, "--json"]) == 0
        listed = json.loads(capsys.readouterr().out)
        assert listed and all(pair[0] <= len(case["tasks"]) <= pair[1] for case in listed)
    for bad in ("3-2", "0", 0, "2-", "1-2-3", (1, 2, 3), 2.5, None):
        with pytest.raises(rtb.Refused, match="of 1 or more, the fewest no more than the most: not "):
            rtb.check(bench({"chains": {"count": 4, "tasks": bad}}))
        if isinstance(bad, str):  # as the command line gives it
            for argv in (["tasks", "--tasks", bad], ["tasks", "--draw", "4", "--tasks", bad]):
                assert main(argv) == 2
                assert "of 1 or more, the fewest no more than the most: not " in capsys.readouterr().err
