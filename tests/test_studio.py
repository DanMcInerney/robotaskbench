"""`rtb studio` (rtb/record/studio.py): trials drawn on one page of its own."""

from __future__ import annotations

import re
import shutil
import subprocess

from rtb.__main__ import main
from rtb.exits import Exit
from rtb.record.studio import bundle, page
from rtb.trial.step_locked import run_step_locked


def test_two_trials_are_drawn_on_one_page_that_a_browser_can_run(tmp_path):
    trials = [tmp_path / "trial_a", tmp_path / "trial_b"]
    for trial, solver in zip(trials, ("auto", "still")):
        run_step_locked("house@hall/0: go:kitchen", robot="turtlebot3", solver=solver, out_dir=trial)
    scene = bundle(trials[0])["scene"]
    assert scene["regions"]["kitchen"]["goal"] and not scene["regions"]["hall"]["goal"] and scene["boxes"]

    html = page(*trials)
    assert "trial_a vs trial_b" in html
    if node := shutil.which("node"):
        script = tmp_path / "page.js"
        script.write_text(re.search(r"<script>(.*)</script>", html, re.S)[1], encoding="utf-8")
        checked = subprocess.run([node, "--check", str(script)], capture_output=True, text=True)
        assert checked.returncode == 0, checked.stderr
    assert main(["studio", str(trials[0]), "--html", str(tmp_path / "one.html")]) == Exit.PASSED  # serves nothing
    assert "trial_a" in (tmp_path / "one.html").read_text(encoding="utf-8")
