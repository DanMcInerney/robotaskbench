"""Check successful runs against the published 95 points plus 5 for saved time."""

import pytest


def check_pass_score(result):
    """Use the recorded assignment times and budgets, including each leg of a chain."""
    assert result["success"]
    tasks = result.get("tasks") or [result]
    for task in tasks:
        assert task["success"] and task["score"]["progress"] == 1.0
        if task["success_basis"] == "claim":
            assert task["claim"]["verified"]
            end = task["claim"]["t"]
        elif task["success_basis"] == "limit":
            end = task.get("given_t", 0) + task["limit_s"]
        else:
            assert task["success_basis"] == "first_hold"
            end = task["time_to_success_s"]
        remaining = max(0, task["limit_s"] - (end - task.get("given_t", 0)))
        expected = 95 + 5 * remaining / task["limit_s"]
        assert 100 * task["score"]["value"] == pytest.approx(expected, abs=0.005001)
    assert result["score"]["progress"] == 1.0
    assert result["score"]["value"] == round(sum(t["score"]["value"] for t in tasks) / len(tasks), 4)
