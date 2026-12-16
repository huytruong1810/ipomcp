"""Episodes with an IPF + RTS agent whose filter collapses, the unplayed tail of a panel, and the per-step progress
file (experiments.episodes, experiments.runner.valid_panel)."""

import json
import math

import pandas as pd
import pytest

from ipomdp.baselines.rts import RTSPlanner
from ipomdp.belief.finite_filter import UnsupportedObservation
from ipomdp.experiments import episodes
from ipomdp.experiments.episodes import run_episode
from ipomdp.experiments.runner import run_study, valid_panel
from ipomdp.experiments.study import AgentSpec, StudySpec

RTS = {"kind": "rts", "depth": 1, "observation_samples": 2}
EXACT = {"kind": "exact", "horizon": 2}


def study(steps, i=RTS, j=EXACT, trials=1):
    return StudySpec(
        name="collapse",
        domain="tiger",
        trials=trials,
        steps=steps,
        agents={
            "i": AgentSpec(level=1, planner=i, particles=8 if i["kind"] == "rts" else None),
            "j": AgentSpec(level=1, planner=j),
        },
    )


def _raise_after(calls, method):
    """Replace RTSPlanner.<method> so that it raises UnsupportedObservation on call number ``calls``."""
    original = getattr(RTSPlanner, method)
    count = {"n": 0}

    def patched(self, *args, **kwargs):
        count["n"] += 1
        if count["n"] == calls:
            raise UnsupportedObservation("no particle is consistent with the observation")
        return original(self, *args, **kwargs)

    return patched


def test_a_collapsed_update_keeps_the_played_step_and_ends_the_episode(monkeypatch):
    monkeypatch.setattr(RTSPlanner, "update_root", _raise_after(2, "update_root"))
    rows = run_episode(study(5), 0)
    statuses = [row["status"] for row in rows]
    assert len(rows) == 6
    played = [row for row in rows if row["status"] in ("Active", "Terminal")]
    if statuses[1] == "Terminal":
        pytest.skip("this trial ended at its first step")
    collapse_step = next(row["step"] for row in rows if row.get("collapsed"))
    assert rows[collapse_step]["status"] in ("Active", "Terminal")
    assert math.isfinite(rows[collapse_step]["cum_reward_i"])
    assert math.isnan(rows[collapse_step]["update_cpu_i"])
    for row in rows[collapse_step + 1:]:
        assert row["status"] == "Collapsed" and row["collapsed"] == "i"
        assert math.isnan(row["reward_i"]) and math.isnan(row["cum_reward_i"])
    assert played == rows[: collapse_step + 1]
    assert valid_panel(pd.DataFrame(rows), [0], 5)


def test_a_collapsed_decision_leaves_the_step_unplayed(monkeypatch):
    monkeypatch.setattr(RTSPlanner, "get_action", _raise_after(2, "get_action"))
    rows = run_episode(study(4), 0)
    if any(row["status"] == "Terminal" for row in rows[:2]):
        pytest.skip("this trial ended before its second decision")
    assert [row["status"] for row in rows] == ["Active", "Active", "Collapsed", "Collapsed", "Collapsed"]
    assert all(row["collapsed"] == "i" for row in rows[2:])
    assert valid_panel(pd.DataFrame(rows), [0], 4)


def test_only_an_rts_agent_collapse_is_caught(monkeypatch):
    def broken(self, *args, **kwargs):
        raise UnsupportedObservation("an exact agent's filter must never fail")

    exact = study(3, i=EXACT)
    first = run_episode(exact, 0)
    if first[1]["status"] == "Terminal":
        pytest.skip("this trial ended at its first step")
    builder = episodes.build_agents

    def build_with_broken_update(spec, seed):
        physics, planners = builder(spec, seed)
        planners["i"].update_root = broken.__get__(planners["i"])
        return physics, planners

    monkeypatch.setattr(episodes, "build_agents", build_with_broken_update)
    try:
        with pytest.raises(UnsupportedObservation):
            run_episode(exact, 0)
    finally:
        monkeypatch.undo()


def test_without_a_collapse_the_rts_episode_is_unchanged(tmp_path):
    plain = run_episode(study(3), 1)
    recorded = run_episode(study(3), 1, progress=tmp_path / "p.jsonl")
    assert _played(plain) == _played(recorded)
    assert all("collapsed" not in row for row in plain)


def test_the_progress_file_holds_every_row_in_order(tmp_path, monkeypatch):
    path = tmp_path / "p.jsonl"
    rows = run_episode(study(3), 2, progress=path)
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [line["step"] for line in lines] == [row["step"] for row in rows] == [0, 1, 2, 3]
    assert [line["status"] for line in lines] == [row["status"] for row in rows]


def test_run_study_writes_progress_and_accepts_a_collapsed_tail(tmp_path, monkeypatch):
    monkeypatch.setattr(RTSPlanner, "update_root", _raise_after(1, "update_root"))
    frame = run_study(study(3), tmp_path, workers=1)
    assert set(frame["status"]) <= {"Active", "Terminal", "Collapsed"}
    assert (tmp_path / "progress" / "000000.jsonl").is_file()


@pytest.mark.parametrize(
    "statuses, valid",
    [
        (["Active", "Active", "Window", "Window"], True),
        (["Active", "Collapsed", "Collapsed", "Collapsed"], True),
        (["Active", "Window", "Active", "Active"], False),
        (["Active", "Window", "Collapsed", "Collapsed"], False),
        (["Active", "Active", "Active", "Active"], True),
    ],
)
def test_the_unplayed_rows_are_one_tail_of_one_kind(statuses, valid):
    rows = []
    for step, status in enumerate(statuses):
        unplayed = status in ("Window", "Collapsed")
        value = math.nan if unplayed else float(step)
        rows.append(dict(trial=0, step=step, status=status, cum_reward_i=value, cum_reward_j=value))
    assert valid_panel(pd.DataFrame(rows), [0], 3) is valid


def test_a_finite_return_on_an_unplayed_row_is_refused():
    rows = [
        dict(trial=0, step=0, status="Active", cum_reward_i=0.0, cum_reward_j=0.0),
        dict(trial=0, step=1, status="Collapsed", cum_reward_i=1.0, cum_reward_j=math.nan),
    ]
    assert not valid_panel(pd.DataFrame(rows), [0], 1)


def _played(rows):
    keys = ("step", "status", "action_i", "action_j", "observation_i", "observation_j", "cum_reward_i")
    return [tuple(row.get(key) for key in keys) for row in rows]
