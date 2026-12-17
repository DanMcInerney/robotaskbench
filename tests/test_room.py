"""Which of a recording's waiting runs starts next (rtb/testing/room.py, `rtb dev baseline`), played out on a machine
stood in for: runs of mixed needs all start, none is passed over for ever, and nothing is started into room the machine
does not have, but the first with nothing running, which waits at the keeper's door. And whose trial a world on the
host asks for. All of it is a contract: no stack, no Docker, no waiting."""

import random
from pathlib import Path

import pytest

from rtb.keeper import client
from rtb.testing import room
from rtb.testing.room import Need, choose

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.contract

KIT_CAPS = {"lekiwi": 2, "turtlebot3": 3, "pupper": 1}  # a stack here is (its kit, its CPUs)
CPUS = 20


class Machine:
    """A machine's room for a stack beside others: its kit's count, and the CPUs of them all, with what other
    programs use of them (`others`)."""

    def __init__(self):
        self.others = 0

    def holds(self, stack: tuple[str, int], beside: list[tuple[str, int]]) -> bool:
        kit, cpus = stack
        return (sum(each for _, each in beside) + cpus + self.others <= CPUS
                and not self.capped(stack, beside))

    def capped(self, stack: tuple[str, int], beside: list[tuple[str, int]]) -> bool:
        return sum(stack[0] == other for other, _ in beside) >= KIT_CAPS[stack[0]]


def play(needs: list[Need], at_once: int, machine: Machine, rng: random.Random, disturbed=False):
    """The whole plan run, a run ended at random each time nothing more starts: the order they started in, and what
    each start found running."""
    waiting, running, started = list(range(len(needs))), [], []
    while waiting or running:
        def up():
            return [needs[i].stack for i in running if needs[i].stack]

        def has_room(need, kept):
            return machine.holds(need.stack, up() + [k.stack for k in kept])

        if disturbed:
            machine.others = rng.choice([0, 0, 8, 16])
        while (i := choose([needs[w] for w in waiting], [needs[r] for r in running], at_once, has_room)) is not None:
            started.append((waiting[i], list(running)))
            running.append(waiting.pop(i))
            assert len(running) <= at_once
            *before, last = [needs[r].stack for r in running]
            assert not before or not last or machine.holds(last, [stack for stack in before if stack])
        assert running, "something waits, and nothing runs or starts"
        running.pop(rng.randrange(len(running)))
    return started


def _kinds() -> list[Need]:
    return [Need(("lekiwi", 5)), Need(("turtlebot3", 6)), Need(("pupper", 11)), Need()]


@pytest.mark.parametrize("seed", range(30))
def test_runs_of_mixed_needs_all_start_and_none_into_room_the_machine_has_not(seed):
    """Plans of every kind, in any order, ended in any order, beside other programs that come and go: every run starts
    once, and a stack is started only into room there is, but for one started with nothing running, which then waits
    at the keeper's door."""
    rng = random.Random(seed)
    needs = rng.choices(_kinds(), k=40)
    started = play(needs, rng.choice([1, 3, 40]), Machine(), rng, disturbed=seed % 2 == 1)
    assert sorted(i for i, _ in started) == list(range(40))


@pytest.mark.parametrize("seed", range(10))
def test_a_large_run_starts_once_those_before_it_ended_however_many_small_ones_follow_it(seed):
    """None of the small ones that come after it starts first, since each would take what it waits for; one that needs
    none of that does."""
    large, small = Need(("pupper", 18)), Need(("turtlebot3", 5))
    needs = [small, small, large, *[small] * 20, Need()]
    order = [i for i, _ in play(needs, 40, Machine(), random.Random(seed))]
    assert order[:2] == [0, 1] and order.index(2) < min(order.index(i) for i in range(3, 23))
    assert order.index(len(needs) - 1) < order.index(2)


def test_a_kind_at_its_kits_count_holds_no_other_kind_back():
    """Twelve LeKiwis come first, of which the machine takes two. Beside them start the TurtleBot3s it has room for,
    and every run in this process."""
    lekiwi, burger, plain = Need(("lekiwi", 3)), Need(("turtlebot3", 3)), Need()
    needs = [*[lekiwi] * 12, *[burger] * 6, *[plain] * 6]
    started = play(needs, 40, Machine(), random.Random(0))
    first_wave = [i for n, (i, found) in enumerate(started) if len(found) == n]  # before any had ended
    assert [sum(needs[i] is kind for i in first_wave) for kind in (lekiwi, burger, plain)] == [2, 3, 6]


def test_nothing_is_asked_of_the_machine_for_one_run_at_a_time_nor_twice_of_one_kind():
    asked = []

    def full(need, kept):
        asked.append((need, kept))
        return False

    lekiwi, burger = Need(("lekiwi", 3)), Need(("turtlebot3", 3))
    waiting = [lekiwi, *[burger] * 9, lekiwi]
    assert choose(waiting, [], 40, full) == 0 and choose(waiting, [lekiwi], 1, full) is None and not asked
    assert choose(waiting, [lekiwi], 40, full) is None
    assert asked == [(lekiwi, ()), (burger, (lekiwi,))]
    assert choose([], [lekiwi], 40, full) is None


# ------------------------------------------------------------------------------------------------- this machine's

def _started(need: Need, running: dict) -> int:
    """How many of forty runs of `need` start now beside `running`, each as `starts` says, one after another."""
    running, waiting = dict(running), [need] * 40
    while (i := room.starts(waiting, running, 40)) is not None:
        running[f"run {len(running) + 1}"] = waiting.pop(i)
    return 40 - len(waiting)


def test_a_recording_starts_as_many_as_the_keeper_has_room_for_and_counts_each_of_its_own_once(keeper_here,
                                                                                                  monkeypatch):
    """Forty runs of one kind: as many start together as the keeper would take one after another. A run that has
    started and not asked the keeper yet is counted beside those the keeper holds; one whose trial the keeper holds
    is counted once, by the word it asked with. On a machine with no memory to spare the first starts unasked, and
    waits at the keeper's door."""
    from rtb.hosts import gpus
    from rtb.hosts.realtime import lane
    from rtb.keeper.room import Use

    monkeypatch.setattr(gpus, "_FOUND", [])
    need = Need(stack=lane.ask("lekiwi"))
    keeper_here.kinds.add(need.stack.kind, Use(world_cpus=0.4, robot_cpus=0.1, memory_gb=1.8))  # as one was measured
    most = client.holds(need.stack)["count"]
    assert 2 < most < 40 and _started(need, {}) == most
    under_way = {"run 1": need, "run 2": need}  # two runs under way, neither at the keeper yet: counted beside it
    assert _started(need, under_way) == most - 2
    with client.asking_for("run 1"):
        line = client.TrialLine("0a0a0a0a", need.stack)  # run 1 has its room: the keeper holds it, by its word
    assert _started(need, under_way) == most - 2
    line.close()
    keeper_here.look(free_gb=1.0)  # a machine with no memory to spare
    assert _started(need, {}) == 1 and room.starts([need] * 40, under_way, 40) is None


def test_an_unsealed_worlds_process_is_told_whose_trial_it_asks_for(monkeypatch, tmp_path):
    """A real-time kit's stack is asked for in the world's own process there, so a recording would count it twice:
    once as its run's, which hasn't asked, and once as a trial of someone else's."""
    from rtb.testing import served as serve

    envs = []

    class Child:
        stdout = ()

        def __init__(self, argv, env, **kw):
            envs.append(env)

    monkeypatch.setattr(serve, "Child", Child)
    monkeypatch.delenv(client.ASKING_FOR, raising=False)
    with room.asking_for("this run"):
        serve.WorldServer(ROOT / "cases" / "h1-go.yaml", "turtlebot3", 0, "mujoco", tmp_path)
    serve.WorldServer(ROOT / "cases" / "h1-go.yaml", "turtlebot3", 0, "mujoco", tmp_path)
    assert [env.get(client.ASKING_FOR) for env in envs] == ["this run", None]
    monkeypatch.setenv(client.ASKING_FOR, envs[0][client.ASKING_FOR])  # as that process has it
    assert client.asking() == "this run"


def test_a_world_on_the_host_holds_its_trials_room_until_it_has_stopped(keeper_here, monkeypatch, tmp_path):
    """A robot with no container of its own has its world in a process on the host: its trial is asked for before
    that process starts, with nothing for the keeper to measure, and its room is let go as the world stops."""
    from rtb.testing import served as serve

    class Child:
        stdout = ()

        def __init__(self, argv, env, **kw):
            pass

        def poll(self):
            return 0

        def end(self):
            pass

    monkeypatch.setattr(serve, "Child", Child)
    world = serve.WorldServer(ROOT / "cases" / "h1-go.yaml", "crazyflie", 0, "mujoco", tmp_path)
    assert list(keeper_here.trials.values()) == ["Admitted"]
    world.stop()
    world.stop()  # asked again, as a recording's teardown does: nothing more to let go
    assert keeper_here.trials == {} and [only for _, only in keeper_here.removed] == [None]
