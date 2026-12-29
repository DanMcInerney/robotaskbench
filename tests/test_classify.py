"""What a finished trial's record says of it (rtb/trial/classify.py)."""

import pytest

from rtb.box.signals import inspect_line, summarize_upstream
from rtb.trial.classify import classify


@pytest.mark.parametrize("said, moved_t, void", [
    ("HTTP 429 rate_limit_exceeded", None, None), ("HTTP 429 rate_limit_exceeded", 4.2, None),
    ("HTTP 402: Payment Required", None, "upstream_quota_exhausted"),
    ("HTTP 429 insufficient_quota", None, "upstream_quota_exhausted"), ("HTTP 429 insufficient_quota", 4.2, None)])
def test_a_refused_call_voids_no_trial_and_a_spent_quota_one_whose_robot_never_moved(said, moved_t, void):
    """The word is the solver's alone, so after a move it would be a way out of any failure."""
    record = {"notes": [], "problems": [], "agent_exit": 1,
              "upstream": summarize_upstream([inspect_line(f"ERROR: {said}", source="stderr")])}
    classify(record, {"success": False, "first_motion_t": moved_t, "sim_time_s": 45.0, "client_connected": True}, "")
    assert record["result"].get("void", {}).get("failure") == void and record["valid"] is (void is None)
    assert any("upstream" in n for n in record["notes"]) is (void is None)
