"""What a certificate may claim when numbers are rounded, when equal beliefs are stored differently and when bounds close early.

Every game below was built to break one of these claims: a law of j that search calls resolved is the exact solution's
law; it is a function of j's belief, not of the order of its atoms or of the queries; a settled decision loses at most the
tie tolerance.
"""

import math
import random

import pytest

from ipomdp.belief.finite_belief import FiniteBelief, InteractiveState, MentalModel
from ipomdp.belief.frame import AgentFrame
from ipomdp.domains.tiger import JointTigerModel
from ipomdp.experiments.profile import modeled_options, own_options, switch_off
from ipomdp.experiments.reachable_decisions import _planner
from ipomdp.planning.policy import (
    TIE_TOLERANCE, greedy_policy, plausible_sets, rounding_allowance,
)
from ipomdp.planning.solver_types import SolverKey
from ipomdp.reference.best_response import BestResponseReference

GAMMA = 0.95


class Game(JointTigerModel):
    """A small game with state 0 at the start, state -1 at the end, and one observation unless a subclass says otherwise."""

    def initial_distribution(self):
        return ((0, 1.0),)

    def get_all_actions(self, agent_id):
        return [0, 1]

    def get_all_observations(self, agent_id):
        return [0, 1, 2, 3]

    def is_terminal(self, state):
        return state == -1

    def reward_bounds(self, agent_id):
        return (-1.0, 1.0)

    def observation_distribution(self, state, joint_action, agent_id):
        return ((0, 1.0),)

    def update_rollout_memory(self, *args):
        return None


def planner_for(game, level=2, horizon=2, budget=2, modeled=2, particles=0, off=(), compression="head-tail"):
    return _planner(game, "mcts", 0, budget, horizon, level, modeled, particles, "sampled",
                    certified=switch_off(own_options("certified"), off),
                    modeled_options=switch_off(modeled_options("certified", modeled), off, modeled=True),
                    compression=compression if particles else "stratified")


def exact_values(planner, model=None):
    reference = BestResponseReference(planner.pomdp_model, planner.solver_bank, GAMMA)
    return reference.q_values(model or planner.model(), planner.config.depth)


def solver_of_j(planner):
    return planner.solver_bank.get_solver(SolverKey("j", 1))


@pytest.mark.parametrize("seed", range(200))
def test_the_sets_bracket_the_reference_although_every_number_is_rounded(seed):
    """Gaps within a few roundings of the tie tolerance, where the last bit decides what the reference ties."""
    rng = random.Random(seed)
    rounding = rounding_allowance((-100.0, 10.0), GAMMA, 3)
    best = rng.choice([0.0, 0.3, 40.0, -70.0])
    tie = TIE_TOLERANCE * max(1.0, abs(best))
    true = {"best": best} | {a: best - tie + rng.uniform(-1, 1) * rounding / 2 for a in "ab"} | {"c": best - 3 * tie}

    def rounded(value):
        return value + rng.uniform(-1, 1) * rounding / 8

    bounds = {a: (value - 0.0, value + 0.0) for a, value in ((a, rounded(v)) for a, v in true.items())}
    certain, plausible = plausible_sets(bounds, rounding=rounding)
    reference = set(greedy_policy({a: rounded(v) for a, v in true.items()}, TIE_TOLERANCE))
    assert certain <= reference <= plausible
    assert {"a", "b"} & certain == set() and {"a", "b"} <= plausible  # too close to call, and said so


def test_the_allowance_leaves_ties_and_a_single_best_action_alone():
    rounding = rounding_allowance((-1000.0, 1000.0), GAMMA, 4)
    assert 0 < rounding < TIE_TOLERANCE
    tied = {"a": (0.25, 0.25), "b": (0.25 + 1e-13, 0.25 + 1e-13), "c": (-3.0, 0.2)}
    assert plausible_sets(tied, rounding=rounding) == ({"a", "b"}, {"a", "b"})
    # However large the allowance, an action whose rivals are far below it needs no comparison with itself.
    assert plausible_sets({"a": (5.0, 5.0), "b": (-3.0, 1.0)}, rounding=1.0) == ({"a"}, {"a"})
    # The ends of a closed interval may cross by a rounding, and by no more.
    crossed = {"a": (1.0 + 1e-15, 1.0), "b": (0.0, 0.5)}
    assert plausible_sets(crossed, rounding=rounding) == ({"a"}, {"a"})
    for bounds, allowance in ((crossed, 0.0), ({"a": (1.0, 0.5), "b": (2.0, 2.0)}, rounding)):
        with pytest.raises(ArithmeticError, match="above its upper end"):
            plausible_sets(bounds, rounding=allowance)


class Cancel(Game):
    """j's action 0 is worth 0.95 x 1e-8 / 4 more than action 1, a difference that large rewards of opposite sign hide."""

    large = 2.0**27

    def transition_distribution(self, state, joint_action):
        if state or joint_action["j"]:
            return ((-1, 1.0),)
        return ((1, 0.5), (2, 0.5))

    def reward_bounds(self, agent_id):
        return (-self.large, self.large) if agent_id == "j" else (-1.0, 1.0)

    def get_reward(self, state, joint_action, next_state, agent_id):
        if agent_id == "j":
            return ((0.0, 0.0), (self.large, 1e-8), (-self.large, 0.0))[state][joint_action["i"]]
        return 0.0 if state else (0.75 if joint_action["i"] else float(not joint_action["j"]))


class Boundary(Game):
    """j's two actions differ by the tie tolerance, up to the last bit of one of the two ways to add up action 0's value."""

    chance, wait = 0.021484375, 0.02041015525

    def transition_distribution(self, state, joint_action):
        if state or joint_action["j"]:
            return ((-1, 1.0),)
        return ((1, self.chance), (2, 1 - self.chance))

    def get_reward(self, state, joint_action, next_state, agent_id):
        if agent_id == "j":
            return float(state == 1) if state else self.wait * joint_action["j"]
        return 0.0 if state else (0.75 if joint_action["i"] else float(not joint_action["j"]))


@pytest.mark.parametrize("game", [Cancel(), Boundary()])
@pytest.mark.parametrize("off", [(), ("level0_law",), ("resolution",)])
def test_a_model_that_only_rounding_can_decide_is_unresolved(game, off):
    planner = planner_for(game, off=off)
    planner.policy_for(planner.model())
    bank, j = planner.solver_bank, solver_of_j(planner)
    resolved, delta = bank.policy_status(j.model())
    assert not resolved and delta >= 0.5
    assert bank.unresolved_levels == bank.charged_levels == {1}


class Order(Game):
    """Level 1's first action leads to four observations whose branches have equal gaps and different values."""

    def initial_distribution(self):
        return tuple(((0, group, side), 0.125) for group in range(4) for side in range(2))

    def transition_distribution(self, state, joint_action):
        step, group, side = state
        ends = step == 2 or step == 0 and joint_action["j"] == 1
        return ((-1 if ends else (step + 1, group, side), 1.0),)

    def observation_distribution(self, state, joint_action, agent_id):
        return ((state[1], 1.0),)

    def get_reward(self, state, joint_action, next_state, agent_id):
        (step, group, side), action = state, joint_action["j"]
        if agent_id == "i":
            return 0.0
        if step == 0:
            return 0.8 * GAMMA**2 * action
        if group < 2:
            return float(step == 2 and action == side)
        return 0.5 * (GAMMA * (1 - action) if step == 1 else action)


def test_a_modeled_law_depends_on_the_belief_and_not_on_the_order_of_its_atoms():
    laws, opened = [], []
    for first in (0, 1):
        bank = planner_for(Order(), horizon=3).solver_bank
        j = bank.get_solver(SolverKey("j", 1))
        model = j.model()
        mirrored = j.model(FiniteBelief(model.belief.mass[::-1]))
        assert model == mirrored and model.belief.mass != mirrored.belief.mass
        assert bank.continuation_law(model, 0) == bank._continuation_law(mirrored, 0)
        assert [o for o, _ in bank._continuation_law(mirrored, 0)] == [0, 1, 2, 3]
        for queried in ((model, mirrored), (mirrored, model))[first]:
            laws.append((bank.policy(queried), bank.policy_status(queried)))
            bank.clear_caches()
            j.policy_for(queried)
            opened.append((list(j.root.children[0]), j.scores.bounds))
    assert all(law == laws[0] for law in laws) and all(o == opened[0] for o in opened)


class Certain(Game):
    """Two actions of i tie within the tolerance; the third is ruled out before it is scored."""

    def get_all_actions(self, agent_id):
        return [0, 1, 2] if agent_id == "i" else [0, 1]

    def transition_distribution(self, state, joint_action):
        return ((1 if not state and joint_action["i"] == 2 else -1, 1.0),)

    def get_reward(self, state, joint_action, next_state, agent_id):
        if agent_id == "j":
            return float(not joint_action["j"])
        return 0.1 * joint_action["j"] if state else [0.0, -5e-10, -0.5][joint_action["i"]]


class Small(Game):
    """Values so small that the bounds close, within the search's closing tolerance, before they tell the actions apart."""

    def transition_distribution(self, state, joint_action):
        return ((-1 if state else 1 + joint_action["i"], 1.0),)

    def get_reward(self, state, joint_action, next_state, agent_id):
        if agent_id == "j":
            return float(1 - joint_action["j"])
        return 4e-9 * (state - 1) * (1 - joint_action["j"]) if state else -2e-9 * joint_action["i"]


def test_a_settled_decision_loses_the_tie_tolerance_and_a_closed_one_the_closing_tolerance():
    planner = planner_for(Certain(), horizon=3, budget=3)
    policy, values = planner.policy_for(planner.model()), exact_values(planner)
    assert planner.settled and not planner.scores.exact and policy == {0: 0.5, 1: 0.5}
    assert 0 < max(values.values()) - values[1] <= TIE_TOLERANCE

    planner = planner_for(Small(), horizon=3)
    (played,), values = planner.policy_for(planner.model()), exact_values(planner)
    assert planner._resolved(planner.root) and not planner.settled and not planner.scores.exact
    assert TIE_TOLERANCE < max(values.values()) - values[played] <= planner._epsilon


class Flat(Game):
    """j can stop for a small sure reward or enter a fair guess whose two small bonuses close within the tolerance."""

    def transition_distribution(self, state, joint_action):
        if state == 0 and joint_action["j"] == 1:
            return ((1, 0.5), (2, 0.5))
        return (({1: 3, 2: 4, 3: 5, 4: 5}.get(state, -1), 1.0),)

    def get_reward(self, state, joint_action, next_state, agent_id):
        action = joint_action["j"]
        if agent_id == "i":
            return 0.0 if state else (0.75 if joint_action["i"] else float(action))
        if state == 0:
            return 0.0 if action else GAMMA**2 * 4e-9
        if state in (1, 2):
            return 0.0
        if state == 5:
            return 4e-9 * (1 - action)
        return (0.25 if state - 3 == action else -0.25) + 4e-9 * action


@pytest.mark.parametrize("off", [(), ("resolution",)])
def test_a_closed_interval_with_a_width_is_not_an_exact_score(off):
    planner = planner_for(Flat(), horizon=4, off=off)
    planner.policy_for(planner.model())
    bank, j = planner.solver_bank, solver_of_j(planner)
    _, scores = j._search(j.model(), 2, bounds=True)
    lo, hi = scores.bounds[1]
    assert hi - lo > scores.rounding and not scores.exact
    assert not bank.policy_status(j.model())[0] and bank.unresolved_levels == {1}


class Cross(Game):
    """Compressing i's belief after the first step to its heavier state moves the value of both actions above their bounds."""

    def transition_distribution(self, state, joint_action):
        return ((-1, 1.0),) if state else ((1, 0.6), (2, 0.4))

    def get_reward(self, state, joint_action, next_state, agent_id):
        if agent_id == "j":
            return float(1 - joint_action["j"])
        return 1.0 - 0.1 * joint_action["j"] if state == 1 else 0.0


def test_the_last_step_is_projected_too():
    for horizon in (2, 3):
        planner = planner_for(Cross(), horizon=horizon, particles=1, off=("exact_tail",))
        policy = planner.policy_for(planner.model())
        assert policy == {0: 0.5, 1: 0.5}
        assert all(math.isclose(end, 0.57) for interval in planner.scores.bounds.values() for end in interval)


class Choice(Cross):
    """i can stop for 0.75, or enter one of two states that it cannot tell apart and that are worth 1 and 0."""

    def transition_distribution(self, state, joint_action):
        return ((-1, 1.0),) if joint_action["i"] and not state else super().transition_distribution(state, joint_action)

    def get_reward(self, state, joint_action, next_state, agent_id):
        if agent_id == "j":
            return float(1 - joint_action["j"])
        return float((state == 1) != bool(joint_action["j"])) if state else 0.75 * joint_action["i"]


def test_a_settled_decision_on_a_stratified_belief_can_lose():
    """Its intervals are those of the one atom that was kept, so the flag claims nothing about the belief itself."""
    for particles, played, value in ((0, {1: 1.0}, 0.57), (1, {0: 1.0}, 0.95)):
        planner = planner_for(Choice(), horizon=3, budget=10, modeled=10, particles=particles, compression="stratified")
        policy = planner.policy_for(planner.model())
        assert planner.settled and planner.solver_bank.unresolved_levels == set() and policy == played
        assert planner.scores.bounds == {0: (pytest.approx(value), pytest.approx(value)), 1: (0.75, 0.75)}


def test_a_known_law_is_used_for_its_own_game_only():
    class OneAction(Game):
        def get_all_actions(self, agent_id):
            return [0] if agent_id == "j" else [0, 1]

    planner = planner_for(Certain(), level=1, budget=3)
    stranger = InteractiveState(0, MentalModel(AgentFrame("j", 0, OneAction())))
    with pytest.raises(ValueError, match="declared physics"):
        planner.policy_for(planner.model(FiniteBelief(((stranger, 1.0),))))


def counted(searches):
    return {(row["level"], row["reason"]): (row["searches"], row["at_budget"]) for row in searches["modeled"]}


def test_every_search_records_why_it_ended():
    tiger = JointTigerModel(together_safe=40.0)
    for game, options, root, modeled in (
        (tiger, dict(horizon=3, budget=100, modeled=1600), "settled", {(1, "settled")}),
        (tiger, dict(horizon=3, budget=3, modeled=3), "budget", {(1, "budget")}),
        (Boundary(), {}, "settled", {(1, "rounding")}),  # decided but for the last bit: no budget changes that
        (Small(), dict(horizon=3), "closed", {(1, "settled")}),
    ):
        planner = planner_for(game, **options)
        planner.policy_for(planner.model())
        searches = planner.take_searches()
        (simulations, reason), = searches["root"]
        assert reason == root and simulations == planner.root.visit_count
        assert root != "budget" or simulations == planner.config.simulations
        assert set(counted(searches)) == modeled
        assert all(at_budget == number for (_, why), (number, at_budget) in counted(searches).items() if why == "budget")
        assert searches["solves"] == sum(number for number, _ in counted(searches).values())
        assert planner.take_searches() == dict(root=[], modeled=[], solves=0)  # each search is reported once


def test_a_model_left_open_by_the_models_below_it_is_not_counted_against_the_budget():
    """Some searches of level 1 run out of simulations; some of level 2 end by themselves and stay open for that reason alone."""
    planner = planner_for(JointTigerModel(together_safe=40.0), level=3, horizon=3, budget=100, modeled=10)
    planner.policy_for(planner.model())
    searches = planner.take_searches()
    rows = {(row["level"], row["reason"]): row for row in searches["modeled"]}
    assert {reason for level, reason in rows if level == 1} == {"settled", "budget"}
    assert rows[2, "inherited"]["largest"] < 10 and rows[2, "inherited"]["at_budget"] == 0
    assert len(searches["root"]) == 2  # the decision is searched again with level 1 charged


def test_a_narrow_interval_may_end_a_modeled_search_before_its_budget():
    from dataclasses import replace

    from ipomdp.planning.stopping import ModeledResolution

    planner = planner_for(JointTigerModel(together_safe=40.0), horizon=3, budget=10, modeled=1600)
    j = solver_of_j(planner)
    j.config = replace(j.config, modeled_resolution=ModeledResolution(pilot=3, rel_width=10.0))
    planner.policy_for(planner.model())
    assert "width" in {row["reason"] for row in planner.take_searches()["modeled"]}


def test_a_decision_after_forgetting_pays_for_all_of_its_work_and_changes_nothing():
    """The replay of a history leaves solutions in the stores; ``forget`` drops them, the tables of the bounds included."""
    def decide(forget, level=3, budget=100, modeled=10):
        planner = planner_for(JointTigerModel(together_safe=40.0), level=level, horizon=3, budget=budget, modeled=modeled)
        planner.update_root("OL", ("GL", "S"))
        bank, used = planner.solver_bank, planner.take_searches()["solves"]
        if forget:
            charges = bank.unresolved_levels, bank.charged_levels
            bank.forget()
            assert charges == (bank.unresolved_levels, bank.charged_levels)
            stores = (bank._cached_policy, bank.filter.update, bank.filter.advance, bank.continuation_law, bank.expected_rewards, bank.ordered_mass)
            assert not any(store.cache_info().currsize for store in stores)
            assert not any(table for bounds in bank._frontier_bounds.values() for table in (bounds._kernels, bounds._qbar, bounds._alpha))
        policy = planner.policy_for(planner.model())
        return policy, planner.scores, bank.unresolved_levels, used, planner.take_searches()

    for options in ({}, dict(level=2, modeled=400)):
        (*warm, used, after_replay), (*cold, _, from_nothing) = decide(False, **options), decide(True, **options)
        assert warm == cold and warm[1].bounds == cold[1].bounds
        assert used > 0 and from_nothing["solves"] > after_replay["solves"]
        assert from_nothing["root"] == after_replay["root"]


def test_a_ladder_counts_the_searches_it_gave_up():
    for level, trees in ((2, 1), (3, 2)):
        planner = planner_for(JointTigerModel(together_safe=40.0), level=level, horizon=3, budget=4, modeled=3)
        rows = planner.anytime_scores(planner.model(), [3, 4])
        assert [work["sims_run"] for *_, work in rows] == [3, 4]
        assert rows[-1][-1]["sims_total"] == 4 * trees
        searches = planner.take_searches()
        assert [simulations for simulations, _ in searches["root"]] == [4] * trees
        assert sum(row["searches"] for row in searches["modeled"]) == rows[-1][-1]["nested_solves"]
        assert planner.policy_for(planner.model()) and rows[-1][1] == planner.scores
