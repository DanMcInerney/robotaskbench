"""The published score of a success, worked out again: 95 points, and 5 more for the time saved."""

import pytest


def check_pass_score(result):
    """From the times each task was given and done at. A chain's is its tasks' mean, and safety multiplies either."""
    assert result["success"]
    factor = result["safety"]["factor"] if "safety" in result else 1.0  # a chain's single task is told before safety
    tasks = result.get("tasks") or [{**result, "score": {**result["score"], "value": result["score"]["value"] / factor}}]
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
        assert 100 * task["score"]["value"] == pytest.approx(expected, abs=0.005001 / factor)
    assert result["score"]["progress"] == 1.0
    assert result["score"]["value"] == pytest.approx(factor * sum(t["score"]["value"] for t in tasks) / len(tasks), abs=1e-4)
