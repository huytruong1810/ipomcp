"""Plausible sets, deterministic resolution and the deviation bound (THEORY.md, "Bi-level soundness")."""

import random

import pytest

from ipomdp.belief.finite_belief import FiniteBelief, InteractiveState, MentalModel
from ipomdp.belief.frame import AgentFrame
from ipomdp.domains.tiger import TIGER_LEFT, TIGER_RIGHT, JointTigerModel
from ipomdp.experiments import profile, reachable_decisions
from ipomdp.experiments.bootstrapper import HierarchyBuilder
from ipomdp.planning.config import PlannerConfig
from ipomdp.planning.i_pomcp import IPOMCPPlanner
from ipomdp.planning.policy import TIE_TOLERANCE, greedy_policy, plausible_policy, plausible_sets
from ipomdp.planning.solver_bank import SolverBank
from ipomdp.planning.solver_types import SolverKey
from ipomdp.planning.stopping import ModeledResolution
from ipomdp.reference.best_response import BestResponseReference

GAMMA = 0.95


def exact_optimal(q):
    return set(greedy_policy(q, TIE_TOLERANCE))


@pytest.mark.parametrize("seed", range(200))
def test_certain_is_inside_the_optimal_set_which_is_inside_plausible(seed):
    rng = random.Random(seed)
    actions = "abcde"
    q = {a: rng.choice([rng.uniform(-50, 50), 10.0]) for a in actions}  # frequent exact ties at 10
    bounds = {}
    for a, value in q.items():
        lo = value - (0 if rng.random() < 0.3 else rng.uniform(0, 20))
        hi = value + (0 if rng.random() < 0.3 else rng.uniform(0, 20))
        bounds[a] = (lo, hi)
    certain, plausible = plausible_sets(bounds)
    optimal = exact_optimal(q)
    assert certain <= optimal <= plausible
    policy, resolved, delta = plausible_policy(bounds)
    assert set(policy) == plausible and 0 <= delta < 1
    if resolved:
        assert policy == greedy_policy(q, TIE_TOLERANCE) or set(policy) == optimal


def test_point_intervals_resolve_to_the_exact_law_ties_included():
    q = {"L": -1.0, "OL": 3.0, "OR": 3.0 + 1e-13}
    policy, resolved, delta = plausible_policy({a: (v, v) for a, v in q.items()})
    assert resolved and delta == 0 and set(policy) == {"OL", "OR"}


def j_planner(cap, pilot=10, **options):
    physics = JointTigerModel(together_safe=40.0)
    bank = SolverBank(seed=3)
    config = PlannerConfig(cap, 3, cap, gamma=GAMMA,
                           modeled_resolution=ModeledResolution(pilot=pilot), **options)
    planner = HierarchyBuilder(bank).build("j", 1, physics, "i", config=config, level_weights={0: 1.0})
    return planner, physics, bank


def j_model(physics, p):
    i0 = MentalModel(AgentFrame("i", 0, physics))
    return MentalModel(AgentFrame("j", 1, physics), FiniteBelief(
        ((InteractiveState(TIGER_LEFT, i0), p), (InteractiveState(TIGER_RIGHT, i0), 1 - p))))


PROFILE = dict(frontier_bounds="ifib", scoring="pw", exact_tail=True, prune=True, leaf_eval="bound",
               lazy_expansion=True, modeled_prediction="plausible")


@pytest.mark.parametrize("p", [0.02, 0.3, 0.5, 0.7, 0.98])
@pytest.mark.parametrize("options", [dict(modeled_prediction="plausible"), PROFILE])
def test_the_plausible_set_contains_the_exact_optimal_set_at_every_checkpoint(p, options, monkeypatch):
    planner, physics, bank = j_planner(640, **options)
    model = j_model(physics, p)
    exact = exact_optimal(BestResponseReference(physics, bank, GAMMA).q_values(model, 3))
    import ipomdp.planning.i_pomcp as module

    seen = []
    original = module.plausible_policy

    def spying(bounds, *tolerances):
        result = original(bounds, *tolerances)
        seen.append(set(result[0]))
        return result

    monkeypatch.setattr(module, "plausible_policy", spying)
    policy, resolved, delta = planner.modeled_solution(model)
    assert seen and all(exact <= plausible for plausible in seen)
    assert exact <= set(policy)
    if resolved:
        assert set(policy) == exact and delta == 0


@pytest.mark.parametrize("p", [0.02, 0.5, 0.98])
def test_a_resolved_policy_is_the_exact_policy(p):
    planner, physics, bank = j_planner(6400, pilot=50, **PROFILE)
    model = j_model(physics, p)
    policy, resolved, delta = planner.modeled_solution(model)
    assert resolved and delta == 0
    exact = BestResponseReference(physics, bank, GAMMA).q_values(model, 3)
    assert policy == pytest.approx(greedy_policy(exact, TIE_TOLERANCE))


def test_resolution_needs_no_pilot_trees(monkeypatch):
    planner, physics, bank = j_planner(320, **PROFILE)
    trees = []
    original = IPOMCPPlanner._tree

    def counting(self, model, simulations):
        trees.append(simulations)
        return original(self, model, simulations)

    monkeypatch.setattr(IPOMCPPlanner, "_tree", counting)
    planner.modeled_solution(j_model(physics, 0.3))
    assert trees == [320]  # one tree, seeded as the flat search of the cap


def test_the_bank_caches_policy_and_status_together():
    planner, physics, bank = j_planner(20, pilot=10)
    model = j_model(physics, 0.5)
    policy = bank.policy(model)
    resolved, delta = bank.policy_status(model)
    assert set(policy) and isinstance(resolved, bool) and 0 <= delta <= 1
    if not resolved:
        assert 1 in bank.unresolved_levels
    bank.clear_caches()
    if not resolved:
        assert 1 in bank.unresolved_levels  # never forgotten: forgetting would be unsound


@pytest.mark.slow
@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("modeled", [10, 40])
def test_unresolved_solves_widen_the_callers_intervals_and_stay_sound(seed, modeled):
    # Level-2 coordination tiger, searched level-1 opponents with a tiny cap: the widened
    # root intervals must contain the exact I-POMDP values.
    problem = reachable_decisions.reference("tiger-joint", 2, 3, seed, 1)
    row = reachable_decisions.decide(
        problem, "mcts", 60, 0, modeled=modeled,
        certified=dict(frontier_bounds="ifib", scoring="pw", exact_tail=True, prune=True,
                       leaf_eval="bound", lazy_expansion=True),
        modeled_options=dict(modeled_resolution=ModeledResolution(pilot=10), modeled_prediction="plausible"),
    )
    assert row["bounds_widened_contain_reference"]
    if row["model_certified"]:
        assert row["bounds_contain_reference"]


def test_a_level_one_solve_resolves_although_other_solves_did_not():
    # Level 1's opponents are level 0 at every history, so its deviation is 0 even when the bank
    # has recorded unresolved solves elsewhere (the bound used to charge W to unexpanded histories).
    planner, physics, bank = j_planner(6400, pilot=50, **PROFILE)
    bank.unresolved_levels.add(1)
    model = j_model(physics, 0.5)
    policy, resolved, delta = planner.modeled_solution(model)
    assert resolved and delta == 0
    exact = BestResponseReference(physics, bank, GAMMA).q_values(model, 3)
    assert policy == pytest.approx(greedy_policy(exact, TIE_TOLERANCE))


class _BlindToTheGrowl(JointTigerModel):
    """The coordination game in which i hears the same growl in every state, so that its belief stays where it was."""

    def observation_distribution(self, state, joint_action, agent_id):
        if agent_id == "i":
            return ((("GL", "S"), 1.0),)
        return super().observation_distribution(state, joint_action, agent_id)


def _level_three(physics, cap):
    """i at level 3 over j's level-2 and i's level-1 models, each searched with at most ``cap`` simulations."""
    return reachable_decisions._planner(
        physics, "mcts", 0, 10, 3, 3, cap, 0, "sampled", certified=profile.planner_options("certified"),
        modeled_options=profile.level_options("certified", cap))


def _j_at(planner, p):
    model = planner.solver_bank.get_solver(SolverKey("j", 2)).model()
    (x, _), (y, _) = model.belief.mass
    return MentalModel(model.frame, FiniteBelief(((x, p), (y, 1 - p))))


@pytest.mark.slow
@pytest.mark.parametrize("game, cap, unresolved, beliefs_of_j", [
    (_BlindToTheGrowl, 6, {2}, (0.5, 0.999)), (JointTigerModel, 3, {1, 2}, (0.5,))])
def test_a_modeled_solution_does_not_depend_on_the_order_of_the_queries(game, cap, unresolved, beliefs_of_j):
    # An unresolved solve used to widen every modeled solve that came after it, so two equal beliefs of i,
    # written in two orders, gave two decisions in the first game. A solve is now widened only for unresolved
    # levels below its own, and a decision that finds such a level is repeated with the level charged throughout.
    results = []
    for reverse in (False, True):
        planner = _level_three(game(together_safe=40.0), cap)
        rows = [(InteractiveState(s, _j_at(planner, p)), w / len(beliefs_of_j))
                for p in beliefs_of_j for s, w in ((TIGER_LEFT, 0.825), (TIGER_RIGHT, 0.175))]
        policy = planner.policy_for(planner.model(FiniteBelief(tuple(reversed(rows) if reverse else rows))))
        bank = planner.solver_bank
        assert bank.unresolved_levels == bank.charged_levels == unresolved
        solution = bank._cached_policy(_j_at(planner, 0.5))
        bank.clear_caches()
        assert bank._cached_policy(_j_at(planner, 0.5)) == solution  # nor on what the caches still hold
        results.append((policy, {a: planner.scores.bounds[a] for a in planner.actions}, solution))
    assert results[0] == results[1]


@pytest.mark.slow
def test_a_decision_is_repeated_only_for_levels_that_another_modeled_level_reads(monkeypatch):
    searches = []
    original = IPOMCPPlanner._search

    def counting(self, model, simulations, bounds=False):
        searches.append(self.key.level)
        return original(self, model, simulations, bounds)

    monkeypatch.setattr(IPOMCPPlanner, "_search", counting)
    planner = _level_three(JointTigerModel(together_safe=40.0), 3)
    for repeats in (2, 1):  # level 1 ends unresolved below the level-2 models; its charge then stays
        searches.clear()
        planner.policy_for(planner.model())
        assert planner.solver_bank.unresolved_levels == {1, 2} and searches.count(3) == repeats
    two = reachable_decisions._planner(
        JointTigerModel(together_safe=40.0), "mcts", 0, 60, 3, 2, 3, 0, "sampled",
        certified=profile.planner_options("certified"), modeled_options=profile.level_options("certified", 3))
    searches.clear()
    two.policy_for(two.model())
    assert two.solver_bank.unresolved_levels == {1} and searches.count(2) == 1  # level 1 reads only level 0
