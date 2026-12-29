"""What helps a person or a coding agent write a case: a look at it, what stands in its way, what an arm reaches, what a
photo shows, and its place among the tasks once it is sound."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from casefiles import ROOT, desk_task, flat_task
from PIL import Image

from rtb.author.add import add_task
from rtb.author.audit import audit_case, audit_scene
from rtb.author.match import robots_like
from rtb.author.media import inspect_media
from rtb.author.reach import reach
from rtb.author.see import see
from rtb.core import pairs
from rtb.core.case import load_case
from rtb.core.proofs import proof_level_of
from rtb.exits import Refused
from rtb.places import Opening, PlaceDefinition, PolygonRoom, PropSpec, save_place_world

MISSIONS = {p.name[5:7]: load_case(p) for p in sorted((ROOT / "suites/standard/cases").glob("task-*.yaml"))}


# ----------------------------------------------------------------------------------------------- its place in the tasks
def test_a_new_task_is_proven_drawn_and_named_by_its_id(tmp_path, monkeypatch):
    added = add_task(desk_task(tmp_path / "mine", "b601"), root=tmp_path / "custom")
    assert added["ok"] and all(Path(added[k]).is_file() for k in ("case", "proof", "preview")), added
    assert proof_level_of(added["case"]) == "soundness"
    monkeypatch.setattr(pairs, "CUSTOM_CASES", tmp_path / "custom")
    assert pairs.file_of(added["id"]) == Path(added["case"])


def test_a_task_that_is_not_sound_leaves_the_one_of_its_name_as_it_was(tmp_path):
    root, mine = tmp_path / "custom", tmp_path / "mine"
    kept = Path(add_task(flat_task(mine), root=root)["case"])

    def files():
        return {p.name: p.read_bytes() for p in kept.parent.iterdir()}

    before = files()
    for name in ("my-go", "new"):
        assert not add_task(flat_task(mine, id=name, success={"after": {"seconds": 1}}), root=root)["ok"]
    assert [p.name for p in root.iterdir()] == ["my-go"] and files() == before
    assert add_task(flat_task(mine, limit_s=5), root=root)["ok"]
    assert load_case(kept).limit_s == 5 and proof_level_of(kept) == "soundness"


# --------------------------------------------------------------------------------------------------------- a look at it
def test_a_case_is_drawn_from_outside_and_as_its_robots_camera_sees_it(tmp_path):
    case = desk_task(tmp_path)
    for view, size in (("overhead", (160, 120)), ("sheet", (160, 120)), ("camera", (480, 640))):  # a camera's own size
        see(case, out_png=tmp_path / "look.png", view=view, width=160, height=120)
        with Image.open(tmp_path / "look.png") as picture:
            assert picture.size == size and np.asarray(picture, float).std() > 10, view
    with pytest.raises(Refused, match="nothing to draw"):
        see(flat_task(tmp_path), out_png=tmp_path / "none.png")


def test_the_robot_is_drawn_where_it_is_put(tmp_path):
    seen = see("h1-go", robot="holybro_x500", out_png=tmp_path / "up.png", view="iso", width=160, height=120,
               pose=(5.0, 5.0, 1.8, 30.0))
    assert seen["teleported"] and seen["entities"]["robot"] == pytest.approx([5.0, 5.0, 1.8], abs=0.05)


def test_a_look_prints_its_json_and_nothing_else(tmp_path):
    """In a process of its own, since a renderer may still write as Python ends."""
    out = subprocess.run([sys.executable, "-m", "rtb", "see", desk_task(tmp_path), "-o", tmp_path / "sheet.png",
                          "--view", "sheet", "--json"], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout)["ok"] and (tmp_path / "sheet.png").is_file()


# ------------------------------------------------------------------------------------------- photos, robots and an arm
def test_photos_and_videos_are_put_on_one_sheet_with_their_colours_by_number(tmp_path):
    photo, clip = tmp_path / "photo.png", tmp_path / "demo.gif"
    Image.fromarray(np.full((80, 120, 3), (40, 90, 110), dtype=np.uint8)).save(photo)
    frames = [Image.fromarray(np.full((60, 80, 3), (30 + i * 35, 80, 100), dtype=np.uint8)) for i in range(6)]
    frames[0].save(clip, save_all=True, append_images=frames[1:], duration=250, loop=0)
    (tmp_path / "notes.txt").write_text("not a picture")
    seen = inspect_media([tmp_path], tmp_path / "out", frames=3)
    video, still = seen["files"]
    assert Path(seen["sheet"]).is_file() and (still["width"], still["height"]) == (120, 80)
    assert still["colors"][0]["color"] == pytest.approx([40 / 255, 90 / 255, 110 / 255], abs=0.01)
    first, middle, last = (np.asarray(Image.open(f))[0, 0, 0] for f in video["frames"])
    assert first < middle < last and video["duration_s"] == pytest.approx(1.5, abs=0.1)
    with pytest.raises(Refused, match="no photo or video"):
        inspect_media([tmp_path / "notes.txt"], tmp_path / "out")


def test_robots_are_found_by_words_of_their_own_description():
    assert robots_like("b601 dm arm")[0]["robot"] == "b601"
    assert robots_like("unitree go2 quadruped")[0]["robot"] == "unitree_go2"
    found = [r["robot"] for r in robots_like("a small arm on wheels with a camera")]
    assert {"lekiwi", "stretch3"} <= set(found), "also by what it can do"
    assert "aloha" not in [r["robot"] for r in robots_like("a duck")], "and by whole words"
    assert {"template:boat", "menagerie:NAME", "lekiwi"} <= {r["robot"] for r in robots_like("something nobody makes")}


@pytest.mark.parametrize("arm, mount, yaw, near, far", [
    ("b601", (2.25, 1.90, 0.76), 90, (2.25, 2.22, 0.775), (2.25, 3.40, 0.775)),
    ("so101", (0.0, 0.0, 0.75), 30, (0.2, 0.1, 0.77), (0.6, 0.0, 0.8)),
    ("franka_fr3", (0.0, 0.0, 0.75), 0, (0.45, 0.0, 0.9), (1.2, 0.0, 0.9)),
    ("aloha", (2.0, 1.0, 0.75), 90, (2.0, 0.7, 0.8), (2.0, 2.6, 0.8))])
def test_a_bolted_arm_says_what_it_reaches(arm, mount, yaw, near, far):
    points = reach(arm, mount, yaw, {"near": near, "far": far})["points"]
    assert points["near"]["headings_deg"] and not points["far"]["headings_deg"]


def test_a_robot_that_drives_has_no_fixed_reach():
    with pytest.raises(Refused, match="no bolted arm"):
        reach("lekiwi", (0, 0, 0), 0, {"cup": (1, 0, 0)})


# ------------------------------------------------------------------------------------------------ what is wrong with it
def codes(case, *asked) -> list[str]:
    return [f["code"] for f in audit_case(case) if not asked or f["code"] in asked]


def test_a_delivery_that_a_throw_would_pass_and_a_lone_seed_are_warned_of(tmp_path):
    cup = {"name": "red_cup", "shape": "cup", "size": [0.08, 0.1], "mass": 0.1, "at": "living"}
    there = {"inside": {"entity": "red_cup", "region": "kitchen"}}
    asked = {"say": "Put the red cup into the kitchen.", "category": ["place"], "objects": [cup]}
    assert codes(load_case(flat_task(tmp_path, **asked, success=there))) == ["single_seed", "unheld_delivery"]
    held = flat_task(tmp_path, **asked, seeds={"dev": [0, 1]}, success={"held_for": {"seconds": 1.0, "check": there}})
    assert codes(load_case(held)) == []


def test_every_mission_says_the_distances_and_the_places_its_check_asks_for():
    """But one, whose words describe the alcove that its map calls `print`."""
    said = {n: codes(case, "unsaid_distance", "unsaid_region", "pays_for_leaving") for n, case in MISSIONS.items()}
    assert {n: found for n, found in said.items() if found} == {"08": ["unsaid_region"]}


FOUND, *REST = MISSIONS["07"].milestones
LEFT = FOUND.model_copy(update={"check": {"not": {"inside": {"entity": "robot", "region": "hall"}}}})


@pytest.mark.parametrize("mission, change, code, words", [
    ("35", {"say": "Track the red car for 20 seconds."}, "unsaid_distance", ["follows 24 m", "near 8 m"]),
    ("07", {"say": "Find the red cup, put it away and let go of it."}, "unsaid_region", ["kitchen"]),
    ("07", {"milestones": [LEFT, *REST]}, "pays_for_leaving", [LEFT.name])])
def test_what_a_solver_is_not_told_and_a_milestone_for_leaving_are_warned_of(mission, change, code, words):
    found = [f["detail"] for f in audit_case(MISSIONS[mission].model_copy(update=change)) if f["code"] == code]
    assert len(found) == len(words) and all(word in detail for word, detail in zip(words, found)), found


def audited(folder: Path, place: PlaceDefinition, **case) -> dict:
    save_place_world(place, folder / "world.yaml")
    (folder / "case.yaml").write_text(yaml.safe_dump({"id": "audited", "world": "./world.yaml", "limit_s": 60.0,
                                                      "seeds": {"dev": [0]}, **case}, sort_keys=False))
    return audit_scene(folder / "case.yaml")


@pytest.mark.parametrize("prop, wrong, fine", [
    (None, [], ["no way to living", "can't see tree"]),
    ({"pos": (2.4, 2.0, 0.0), "size": (0.5, 1.3, 1.0)}, ["no way to living", "can't see tree"], []),  # in the doorway
    ({"pos": (4.9, 2.0, 0.0), "size": (0.1, 3.9, 2.0)}, ["can't see tree"], ["no way to living"])],  # before the tree
    ids=["clear", "shut in", "hidden"])
def test_an_audit_says_where_a_robot_can_not_go_and_what_it_can_not_see(tmp_path, prop, wrong, fine):
    rooms = [PolygonRoom(name=name, vertices=[(x0, 0.0), (x1, 0.0), (x1, 4.0), (x0, 4.0)], height_m=2.6)
             for name, x0, x1 in (("hall", 0.0, 2.4), ("living", 2.4, 6.5))]
    place = PlaceDefinition(name="two_rooms", size=(8.0, 6.0), lighting_preset="daylight_room", rooms=rooms,
                            openings=[Opening(at=(2.4, 2.0), width_m=1.1, height_m=2.1)],
                            props=[PropSpec(name="screen", kind="box", **prop)] if prop else [],
                            spots={"start": (1.0, 2.0, 0.0), "tree": (5.7, 2.0, 0.0), "aloft": (4.5, 1.0, 1.5)})
    said = audited(tmp_path, place, say="Drive into the living room and frame the entire Christmas tree.",
                   category=["find"], robot={"name": "turtlebot3", "spawn": "start"}, objects=[
                       {"name": "tree", "shape": "christmas_tree", "size": [0.5, 1.0], "mass": 25.0, "at": "tree"},
                       {"name": "ball", "shape": "sphere", "size": [0.05], "mass": 0.1, "at": "aloft"}],
                   success={"all": [{"inside": {"entity": "robot", "region": "living"}},
                                    {"in_view": {"entity": "tree", "min_m": 1.2, "max_m": 4.2}}]})
    errors = " ".join(said["errors"])
    assert said["ok"] == (not wrong) and all(w in errors for w in wrong) and not any(f in errors for f in fine), said
    assert any(w.startswith("ball falls") for w in said["warnings"])
    assert prop or 1.3 < said["ways_m"]["robot"]["living"] < 3.0


YARD = PlaceDefinition(
    name="yard", size=(12.0, 12.0), outdoor=True, lighting_preset="outdoor_sun",
    props=[PropSpec(name="fence", kind="box", pos=(5.0, 6.0, 0.0), size=(0.3, 14.0, 0.8)),
           PropSpec(name="cab", kind="drawer_cabinet", pos=(3.5, 5.0, 0.0), size=(0.5, 0.4, 0.5))],
    spots={"pad": (2.0, 5.0, 0.0), "far_pad": (8.0, 5.0, 0.0), "beacon": (8.5, 5.0, 0.0)},
    regions={"goal": {"min": [7.0, 4.0, 0.0], "max": [9.0, 6.0, 3.0]}})


def test_an_audit_knows_what_flies_over_a_fence_and_whose_goal_is_behind_it(tmp_path):
    past = {"say": "Get past the fence to the goal.", "category": ["go"]}
    assert audited(tmp_path, YARD, **past, robot={"name": "holybro_x500", "spawn": "pad"},
                   success={"inside": {"entity": "robot", "region": "goal"}})["ok"]
    errors = audited(tmp_path, YARD, **past, objects=[
        {"name": "beacon", "shape": "cylinder", "size": [0.15, 0.3], "mass": 2.0, "at": "beacon"}],
        robots=[{"entity": side, "name": "turtlebot3", "spawn": spot}
                for side, spot in (("a", "pad"), ("b", "far_pad"))],
        match={"kind": "race", "decides": "first_success", "sides": {
            "a": {"success": {"inside": {"entity": "a", "region": "goal"}}},
            "b": {"success": {"near": {"a": "b", "b": "beacon", "d": 0.8}}}}})["errors"]
    assert [e for e in errors if e.startswith("b,")] == [] and any(e.startswith("a,") and "goal" in e for e in errors)


def test_an_audit_knows_how_far_a_drawer_opens_and_an_arm_reaches(tmp_path):
    drawer = audited(tmp_path, YARD, say="Open the drawer too far.", category=["go"],
                     robot={"name": "turtlebot3", "spawn": "pad"},
                     success={"joint_state": {"entity": "cab", "joint": "drawer", "min": 9.9}})
    assert any("never to what the goal asks" in e for e in drawer["errors"])
    desk = load_case(desk_task(tmp_path / "desk"))
    assert audit_scene(desk)["ok"]
    away = desk.model_copy(update={"objects": [o.model_copy(update={"offset": [2.0, 0.0]}) for o in desk.objects]})
    assert any("fingers down" in e for e in audit_scene(away)["errors"])
