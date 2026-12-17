"""Online episodes of one arm against the exact level-1 opponent (experiments.online_episodes)."""

import json
import math

import pytest

from ipomdp.baselines.rts import RTSPlanner
from ipomdp.belief.finite_filter import InferenceBudgetExceeded, UnsupportedObservation
from ipomdp.experiments import online_episodes as oe
from ipomdp.experiments import reachable_decisions as rd
from ipomdp.reference.exact_agent import ExactIPOMDPPlanner

SEARCH = ["--planner", "mcts", "--budget", "200", "--modeled-exact", "--particles", "0"]
CERTIFIED = ["--planner", "mcts", "--budget", "200", "--modeled", "100", "--particles", "0", "--profile", "certified"]
RTS = ["--planner", "rts", "--budget", "2", "--particles", "64", "--particle-filter", "sampled", "--rts-published"]
PLAYED = ("step", "status", "action_i", "action_j", "observation_i", "reward_i", "cum_reward_i", "policy_i")


def played(rows):
    return [tuple(json.dumps(row.get(key), sort_keys=True) for key in PLAYED) for row in rows]


@pytest.mark.parametrize("flags", [SEARCH, CERTIFIED, RTS], ids=["modeled-exact", "certified", "rts"])
def test_the_first_decision_equals_the_decide_row(flags):
    problem = rd.reference("tiger-joint", 2, 3, 0, 0)
    args = rd.build_parser().parse_args(["decide", "--problem", "-", "--out", "-", *flags])
    row = rd.decide(problem, args.planner, args.budget, 0, args.modeled, args.particles, args.particle_filter,
                    args.intmcp_variant, args.modeled_exact, rts_published=args.rts_published,
                    certified=rd.certified_options(args), modeled_options=rd.modeled_options(args))
    arm = oe.Arm(rd.make_physics("tiger-joint"), 2, 3, flags, seed=0)
    policy, _ = arm.decide()
    assert {str(a): p for a, p in policy.items()} == row["policy"]


def test_an_episode_is_reproducible_and_padded_after_its_end():
    first = oe.run_episode("rc-cap3", 2, 5, 6, SEARCH, 0)
    again = oe.run_episode("rc-cap3", 2, 5, 6, SEARCH, 0)
    assert played(first) == played(again)
    assert [row["step"] for row in first] == list(range(7))
    ended = [row["step"] for row in first if row["status"] == "Terminal"]
    if ended:
        for row in first[ended[0] + 1:]:
            assert row["status"] == "Terminal" and row["reward_i"] == 0.0
            assert row["cum_reward_i"] == first[ended[0]]["cum_reward_i"]


def test_a_certified_arm_records_at_every_step_why_its_searches_ended():
    rows = oe.run_episode("tiger-joint", 2, 3, 3, CERTIFIED, 1)
    played_rows = [row for row in rows if "action_i" in row]
    assert played_rows and all(len(row["searches_i"]["root"]) == 1 for row in played_rows)
    assert {reason for row in played_rows for _, reason in row["searches_i"]["root"]} <= {"settled", "budget"}
    assert not any("searches_i" in row for row in oe.run_episode("tiger-joint", 2, 3, 2, SEARCH, 1))


def test_the_exact_solver_and_exact_beliefs_play_alike_on_tiger():
    exact = oe.run_episode("tiger-joint", 2, 3, 3, ["exact"], 1)
    searched = oe.run_episode("tiger-joint", 2, 3, 3, SEARCH, 1)
    assert [row.get("action_i") for row in exact] == [row.get("action_i") for row in searched]


def test_j_plays_its_exact_level_1_policy(monkeypatch):
    seen = []
    law = rd._exact_opponent_policy

    def logged(physics, level, horizon, unsupported=False):
        policy = law(physics, level, horizon, unsupported)

        def wrapped(steps):
            result = policy(steps)
            seen.append(result)
            return result

        return wrapped

    monkeypatch.setattr(rd, "_exact_opponent_policy", logged)
    rows = oe.run_episode("tiger-joint", 2, 3, 3, SEARCH, 2)
    for row, policy in zip([r for r in rows if "action_j" in r], seen):
        assert row["action_j"] in {str(a) for a, p in policy.items() if p > 0}


def test_a_collapsed_rts_filter_ends_the_episode_after_the_played_step(monkeypatch):
    def collapse(self, action, observation):
        raise UnsupportedObservation("no particle is consistent with the observation")

    monkeypatch.setattr(RTSPlanner, "update_root", collapse)
    rows = oe.run_episode("tiger-joint", 2, 3, 4, RTS, 0)
    assert [row["status"] for row in rows] == ["Active", "Active", "Collapsed", "Collapsed", "Collapsed"]
    assert rows[1]["collapsed"] == "update" and math.isfinite(rows[1]["cum_reward_i"])
    assert all(math.isnan(row["cum_reward_i"]) for row in rows[2:])


def test_the_exact_window_ends_the_exact_solver(monkeypatch):
    calls = {"n": 0}
    original = ExactIPOMDPPlanner.update_root

    def limited(self, action, observation):
        calls["n"] += 1
        if calls["n"] == 2:
            raise InferenceBudgetExceeded("over the enumeration budget")
        return original(self, action, observation)

    monkeypatch.setattr(ExactIPOMDPPlanner, "update_root", limited)
    rows = oe.run_episode("tiger-joint", 2, 3, 4, ["exact"], 0)
    assert [row["status"] for row in rows] == ["Active", "Active", "Active", "Window", "Window"]
    assert rows[2]["window"] == "update"


def test_a_failure_of_any_other_arm_is_raised(monkeypatch):
    def broken(self, action, observation):
        raise UnsupportedObservation("an exact belief must never fail")

    monkeypatch.setattr(ExactIPOMDPPlanner, "update_root", broken)
    with pytest.raises(UnsupportedObservation):
        oe.run_episode("tiger-joint", 2, 3, 3, ["exact"], 0)


def test_the_progress_file_holds_the_rows_as_played(tmp_path):
    path = tmp_path / "e.progress.jsonl"
    rows = oe.run_episode("tiger-joint", 2, 3, 3, SEARCH, 3, progress=path)
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [line["step"] for line in lines] == [row["step"] for row in rows]
    assert [line["cum_reward_i"] for line in lines] == [row["cum_reward_i"] for row in rows]


def test_pursuit_evasion_draws_its_start_pair_per_episode_and_plays_the_briefing_step():
    from ipomdp.domains.pursuit_evasion import CHASER_STARTS, RUNNER_STARTS

    pairs = {oe.pe_start_pair(e) for e in range(200)}
    assert pairs == {(r, c) for r in RUNNER_STARTS for c in CHASER_STARTS}
    assert oe.pe_start_pair(7) == oe.pe_start_pair(7)
    assert oe.episode_domain("pe", 7) == "pe-r{}-c{}".format(*oe.pe_start_pair(7))
    assert oe.episode_domain("rc-cap3", 7) == "rc-cap3"
    rows = oe.run_episode("pe", 2, 1, 2, RTS, 0)
    assert rows[0]["briefing"] is True and rows[0]["reward_i"] == 0.0
    assert rows[0]["domain"] == oe.episode_domain("pe", 0)


def test_an_arm_refuses_diagnostic_flags():
    with pytest.raises(ValueError):
        oe.Arm(rd.make_physics("tiger-joint"), 2, 3, SEARCH + ["--ladder", "10"], seed=0)
