"""Reachable-history decisions (experiments.reachable_decisions): problems, references and scored decisions."""

import json

import pytest

from ipomdp.belief.finite_belief import FiniteBelief, MentalModel
from ipomdp.domains.tiger import JointTigerModel
from ipomdp.experiments import profile, reachable_decisions as rd
from ipomdp.planning.config import PlannerConfig


def test_reference_history_is_reproducible_and_reachable():
    first = rd.reference("tiger-joint", 2, 2, seed=3, steps=2)
    again = rd.reference("tiger-joint", 2, 2, seed=3, steps=2)
    assert first["history"] == again["history"] and first["q"] == again["q"]
    assert len(first["history"]) == 2 and set(first["q"]) == {"L", "OL", "OR"}


def test_decide_scores_the_policy_against_the_stored_reference():
    problem = json.loads(json.dumps(rd.reference("tiger-joint", 2, 2, seed=1, steps=1)))
    row = rd.decide(problem, "mcts", 100, seed=0, modeled=100)
    assert row["loss"] == pytest.approx(0.0, abs=1e-9) and row["exact_root"]
    assert abs(sum(row["policy"].values()) - 1) < 1e-12


def test_uav_histories_never_end_the_episode():
    problem = rd.reference("uav", 2, 2, seed=5, steps=3)
    assert len(problem["history"]) == 3


def test_exact_modeled_levels_with_exact_beliefs_reproduce_the_exact_q():
    problem = json.loads(json.dumps(rd.reference("tiger-joint", 2, 2, seed=1, steps=2)))
    row = rd.decide(problem, "mcts", 100, seed=0, modeled_exact=True)
    assert row["modeled"] == "exact" and row["exact_root"]
    assert row["values"] == pytest.approx(problem["q"], abs=1e-9)


def test_exact_modeled_levels_are_an_i_pomcp_arm():
    problem = json.loads(json.dumps(rd.reference("tiger-joint", 2, 2, seed=1, steps=1)))
    with pytest.raises(ValueError):
        rd.decide(problem, "rts", 2, seed=0, modeled_exact=True)


def test_intmcp_with_the_exact_opponent_records_the_diagnostic():
    pytest.importorskip("intmcp", reason="third_party/i-ntmcp is not on the path")
    problem = json.loads(json.dumps(rd.reference("tiger-joint", 2, 2, seed=1, steps=1)))
    row = rd.decide(problem, "intmcp", 200, seed=0, intmcp_opponent="exact")
    assert row["intmcp_opponent"] == "exact" and row["loss"] >= -1e-9


def test_digest_only_matches_the_solved_problem():
    solved = rd.reference("tiger-joint", 2, 2, seed=3, steps=2)
    bare = rd.reference("tiger-joint", 2, 2, seed=3, steps=2, solve=False)
    assert "q" not in bare and bare["digest"] == solved["digest"]
    assert bare["history"] == solved["history"]


def test_certified_bounds_contain_the_exact_q_and_narrow_with_budget():
    problem = json.loads(json.dumps(rd.reference("tiger-joint", 2, 3, seed=1, steps=1)))
    rows = [rd.decide(problem, "mcts", budget, seed=0, modeled_exact=True) for budget in (10, 400)]
    assert all(row["bounds_contain_reference"] for row in rows)
    assert rows[1]["bound_width"] <= rows[0]["bound_width"]
    assert set(rows[0]["bounds"]) == set(problem["q"])


def test_a_budget_ladder_scores_prefixes_of_the_same_tree_and_ends_at_the_decision():
    problem = json.loads(json.dumps(rd.reference("tiger-joint", 2, 3, seed=1, steps=1)))
    plain = rd.decide(problem, "mcts", 400, seed=0, modeled_exact=True)
    row = rd.decide(problem, "mcts", 400, seed=0, modeled_exact=True, ladder=[10, 100])
    assert [stage["budget"] for stage in row["ladder"]] == [10, 100, 400]
    assert row["values"] == plain["values"] and row["bounds"] == plain["bounds"]
    assert row["ladder"][-1]["values"] == plain["values"] and row["ladder"][-1]["bounds"] == plain["bounds"]
    assert all(stage["bounds_contain_reference"] for stage in row["ladder"])


CERTIFIED_OPTIONS = dict(frontier_bounds="ifib", scoring="pw", exact_tail=True, prune=True, leaf_eval="bound",
                         lazy_expansion=True, selection="iemax")


@pytest.mark.slow
@pytest.mark.parametrize("extra", [{}, dict(outcome="gap", root_rule="open")])
def test_counting_work_changes_no_score_and_counts_from_a_cold_start(extra):
    problem = json.loads(json.dumps(rd.reference("tiger-joint", 2, 3, seed=1, steps=1)))
    options = CERTIFIED_OPTIONS | extra
    plain = rd.decide(problem, "mcts", 100, seed=0, modeled_exact=True, ladder=[10, 30], certified=options)
    counted = rd.decide(problem, "mcts", 100, seed=0, modeled_exact=True, ladder=[10, 30], certified=options,
                        count_work=True)
    assert counted["work_counted"] and "work_counted" not in plain
    for key in ("loss", "policy", "values", "bounds", "bounds_contain_reference"):
        assert counted[key] == plain[key]
    for cold, warm in zip(counted["ladder"], plain["ladder"]):
        for key in ("budget", "loss", "bounds", "sims_run", "pruned_root", "bounds_contain_reference"):
            assert cold[key] == warm[key]
        assert warm["updates"] == 0  # scored after a warm first search: nothing is counted
    assert counted["ladder"][-1]["updates"] > 0
    assert all(stage["bounds_contain_reference"] for stage in counted["ladder"])
    assert counted["loss"] == pytest.approx(0.0, abs=1e-9)


CERTIFIED = dict(certified=profile.own_options("certified"), modeled_options=profile.modeled_options("certified", 400))


def test_a_cold_decision_is_the_same_decision_at_its_full_cost():
    problem = json.loads(json.dumps(rd.reference("tiger-joint", 2, 3, seed=1, steps=1)))
    cost = {"cold", "cpu_seconds", "searches", "ladder"}
    for kind, budget, options in (("mcts", 100, CERTIFIED), ("mcts", 100, CERTIFIED | dict(ladder=[10], count_work=True)),
                                  ("mcts", 100, dict(modeled_exact=True)), ("rts", 2, dict(particles=20, rts_published=True))):
        warm, cold = (rd.decide(problem, kind, budget, seed=0, cold=cold, **({"modeled": 400} | options)) for cold in (False, True))
        assert cold["cold"] and "cold" not in warm
        assert {k: v for k, v in cold.items() if k not in cost} == {k: v for k, v in warm.items() if k not in cost}
        if "certified" in options:
            first = "ladder" if "ladder" in options else "decision"
            assert cold["searches"]["updates"] == warm["searches"]["updates"] and warm["searches"]["updates"]["solves"] > 0
            assert cold["searches"][first]["solves"] > warm["searches"][first]["solves"]
            for phase in cold["searches"].values():
                assert phase["solves"] == sum(row["searches"] for row in phase["modeled"])
        if "ladder" in options:
            assert cold["ladder"][-1]["nested_solves"] == cold["searches"]["ladder"]["solves"]
            assert cold["searches"]["decision"]["solves"] == 0  # the ladder came first and filled the stores again
    with pytest.raises(ValueError, match="stores no solutions"):
        rd.decide(problem, "intmcp", 10, seed=0, cold=True)
    again = json.loads(json.dumps(rd.reference("tiger-joint", 2, 3, seed=1, steps=1, cold=True)))
    assert again.pop("cold") and {**again, "reference_cpu_seconds": 0} == {**problem, "reference_cpu_seconds": 0}


def stores(x, path="planner", seen=None):
    """{path: entries} of every ``lru_cache`` and every growing table that is reached from a planner through its objects."""
    seen = set() if seen is None else seen
    if id(x) in seen:
        return {}
    seen.add(id(x))
    if hasattr(x, "cache_info"):
        return {path: x.cache_info().currsize} | stores(x.__wrapped__, path, seen)
    if hasattr(x, "__self__") and not isinstance(x, type) and type(x).__module__ == "builtins":
        return stores(x.__self__, path, seen)
    if isinstance(x, dict):
        found = {path: len(x)} if path.rsplit(".", 1)[-1] in {"_kernels", "_qbar", "_alpha", "_losses"} else {}
        for value in x.values():
            found |= stores(value, path + "[]", seen)
        return found
    if not type(x).__module__.startswith("ipomdp") or isinstance(x, (FiniteBelief, MentalModel)) or ".domains." in type(x).__module__:
        return {}
    found = {}
    for name, value in vars(x).items() if hasattr(x, "__dict__") else ():
        found |= stores(value, f"{path}.{name}", seen)
    return found


@pytest.mark.parametrize("kind, options", [("mcts", CERTIFIED), ("mcts", CERTIFIED | dict(particles=16)), ("mcts", CERTIFIED | dict(particles=16, compression="head-tail")),
                                           ("mcts", dict(modeled_exact=True)), ("rts", dict(particles=20, rts_published=True)), ("exact", {})])
def test_forgetting_leaves_no_store_filled(kind, options):
    physics = rd.make_physics("tiger-joint")
    if kind == "exact":
        planner = rd.build_exact_agent("i", "j", 2, physics, rd.nested_levels(2), 3, rd.GAMMA, seed=0)
    else:
        options = dict(particles=0, modeled_exact=False, rts_published=False, certified=None, modeled_options=None, compression="stratified") | options
        planner = rd._planner(physics, kind, 0, 100 if kind == "mcts" else 2, 3, 2, 400, options["particles"], "sampled", options["modeled_exact"], 1000, None, options["rts_published"],
                              options["certified"], options["modeled_options"], options["compression"])
    planner.update_root("L", ("GL", "S"))
    planner.policy_for(planner.model())
    filled = stores(planner)
    assert len(filled) >= 9 and sum(size > 0 for size in filled.values()) >= 6
    planner.solver_bank.forget()
    assert {path: size for path, size in stores(planner).items() if size} == {}


class Tagged(JointTigerModel):
    """i also reads a fixed number from 0 to 31, more values than a belief of 16 atoms can hold."""

    def initial_distribution(self):
        return tuple(((state, tag), p / 32) for state, p in super().initial_distribution() for tag in range(32))

    def get_all_observations(self, agent_id):
        return list(range(32)) if agent_id == "i" else super().get_all_observations(agent_id)

    def transition_distribution(self, state, joint_action):
        return tuple(((following, state[1]), p) for following, p in super().transition_distribution(state[0], joint_action))

    def observation_distribution(self, state, joint_action, agent_id):
        return ((state[1], 1.0),) if agent_id == "i" else super().observation_distribution(state[0], joint_action, agent_id)

    def get_reward(self, state, joint_action, next_state, agent_id):
        return super().get_reward(state[0], joint_action, next_state[0], agent_id)

    def update_rollout_memory(self, *args):
        return None

    def rollout_action(self, agent_id, memory, rng):
        return rng.choice(self.get_all_actions(agent_id))


def test_a_lost_belief_keeps_the_searches_that_ended_before_it(monkeypatch):
    monkeypatch.setattr(rd, "make_physics", lambda name: Tagged(together_safe=40.0))
    options = dict(certified=profile.own_options("certified"), modeled_options=profile.modeled_options("certified", 3))
    rows = [rd.decide(dict(domain="tagged", level=2, horizon=3, seed=0, steps=1, digest="", history=[["L", tag]]),
                      "mcts", 10, seed=0, modeled=3, particles=16, cold=True, **options) for tag in range(32)]
    lost = [row for row in rows if "failure" in row]
    assert lost and all(row["loss"] is None and row["failed_cpu_seconds"] >= 0 for row in lost)
    for row in lost:
        assert list(row["searches"]) == ["updates", "decision"][: 1 + (row["failed_in"] == "decision")]
        for phase, record in row["searches"].items():
            ended = sum(search["searches"] for search in record["modeled"])
            assert ended <= record["solves"] and (ended == record["solves"] or phase == row["failed_in"])
    # The replay solved a model of j, up to its budget, before the observation turned out to have no support.
    assert any(row["failed_in"] == "updates" and [m["reason"] for m in row["searches"]["updates"]["modeled"]] == ["budget"] for row in lost)
    plain = rd.decide(dict(domain="tagged", level=2, horizon=3, seed=0, steps=1, digest="", history=[["L", next(t for t, row in enumerate(rows) if "failure" in row)]]),
                      "mcts", 10, seed=0, modeled=3, particles=16)
    assert plain["failure"] and plain["failed_in"] in ("updates", "decision") and "searches" not in plain  # no searches without certificates


@pytest.mark.parametrize("phase", ["updates", "decision"])
def test_ipf_rts_records_where_and_after_how_long_it_lost_its_belief(monkeypatch, phase):
    """Every planner, not only ours: the phase that was running and its CPU (a gap found in review). With 16 particles for
    32 equally likely numbers, a real observation of a number that no particle holds is lost in the updates; a loss inside the search
    is made by the test, since the published filter rarely loses a simulated observation on so small a game."""
    from ipomdp.baselines.rts import RTSPlanner
    from ipomdp.belief.finite_filter import UnsupportedObservation

    monkeypatch.setattr(rd, "make_physics", lambda name: Tagged(together_safe=40.0))
    if phase == "decision":
        def lose(self, model, modeled=False):
            sum(i * i for i in range(200_000))  # some CPU in the phase
            raise UnsupportedObservation("a simulated observation that no particle explains")
        monkeypatch.setattr(RTSPlanner, "policy_for", lose)
    rows = [rd.decide(dict(domain="tagged", level=2, horizon=2, seed=0, steps=1, digest="", history=[["L", tag]]),
                      "rts", 2, seed=0, particles=16, rts_published=True, cold=True) for tag in range(32)]
    lost = [row for row in rows if row.get("failed_in") == phase]
    assert lost and all(row["loss"] is None and row["failure"] and "searches" not in row and row["failed_cpu_seconds"] >= 0 for row in lost)
    if phase == "decision":  # every row that got through its real update lost its belief in the search, after the CPU spent there
        assert all("failure" in row for row in rows) and all(row["failed_cpu_seconds"] > 0 for row in lost)
        assert any(row["failed_in"] == "updates" for row in rows)


def test_counting_work_needs_a_ladder():
    problem = json.loads(json.dumps(rd.reference("tiger-joint", 2, 2, seed=1, steps=1)))
    with pytest.raises(ValueError, match="needs a ladder"):
        rd.decide(problem, "mcts", 100, seed=0, modeled_exact=True, count_work=True)


def _profile_args(**changes):
    from types import SimpleNamespace

    base = dict(frontier_bounds="scalar", scoring="legacy", exact_tail=False, prune=False, selection=None,
                leaf_eval="rollout", lazy=False, outcome=None, root_rule=None, profile="certified",
                profile_off=None, modeled_exact=False, modeled=400, budget=1000, modeled_resolve=False,
                modeled_pilot=50, modeled_prediction="argmax")
    return SimpleNamespace(**(base | changes))


def test_the_certified_profile_is_the_gap_rule_and_switching_nothing_off_changes_nothing():
    from ipomdp.experiments.reachable_decisions import certified_options, modeled_options

    own, modeled = certified_options(_profile_args()), modeled_options(_profile_args())
    assert (own["outcome"], own["root_rule"], own["selection"], own["prune"]) == ("gap", "open", "iemax", True)
    assert (modeled["outcome"], modeled["root_rule"], modeled["modeled_prediction"]) == ("gap", "open", "plausible")
    assert certified_options(_profile_args(profile_off=[])) == own
    PlannerConfig(simulations=10, depth=3, modeled_simulations=10, **own)  # a valid planner


@pytest.mark.parametrize("off, changed", [
    (["exact_tail"], dict(exact_tail=False)),
    (["pw_scoring"], dict(scoring="legacy")),
    (["level0_law"], dict(frontier_bounds="ifib")),
    (["gap"], dict(outcome="sample", root_rule="upper")),
    (["gap", "prune"], dict(outcome="sample", root_rule="upper", prune=False)),
    (["gap", "bound_leaves"], dict(outcome="sample", root_rule="upper", leaf_eval="rollout", lazy_expansion=False)),
])
def test_each_profile_component_switches_off_alone_in_the_agent_and_every_modeled_level(off, changed):
    from ipomdp.experiments.reachable_decisions import certified_options, modeled_options

    base_own, base_modeled = certified_options(_profile_args()), modeled_options(_profile_args())
    own, modeled = certified_options(_profile_args(profile_off=off)), modeled_options(_profile_args(profile_off=off))
    assert own == base_own | changed
    assert modeled == base_modeled | changed
    PlannerConfig(simulations=10, depth=3, modeled_simulations=10, **own)


def test_switching_off_resolution_acts_on_modeled_levels_only():
    from ipomdp.experiments.reachable_decisions import certified_options, modeled_options

    assert certified_options(_profile_args(profile_off=["resolution"])) == certified_options(_profile_args())
    modeled = modeled_options(_profile_args(profile_off=["resolution"]))
    assert "modeled_resolution" not in modeled and modeled["modeled_prediction"] == "argmax"


@pytest.mark.parametrize("off", [["prune"], ["bound_leaves"]])
def test_components_the_gap_rule_needs_cannot_be_switched_off_while_it_runs(off):
    from ipomdp.experiments.reachable_decisions import certified_options

    with pytest.raises(ValueError, match="needs 'gap' off too"):
        certified_options(_profile_args(profile_off=off))


def test_decide_refuses_an_outcome_rule_stated_beside_the_profile():
    from ipomdp.experiments.reachable_decisions import certified_options

    with pytest.raises(ValueError, match="The profile sets the outcome"):
        certified_options(_profile_args(outcome="gap"))
    assert certified_options(_profile_args(profile=None, outcome="gap", root_rule="open", selection="iemax",
                                           prune=True, frontier_bounds="ifib"))["outcome"] == "gap"


def test_the_size_of_the_planners_stores_changes_nothing_but_the_work():
    from ipomdp.experiments.profile import planner_options

    problem = json.loads(json.dumps(rd.reference("tiger-joint", 2, 3, seed=1, steps=1)))
    rows = [rd.decide(problem, "mcts", 100, seed=0, modeled=100, certified=planner_options("certified", off=["level0_law"]),
                      planner_cache=size) for size in (4096, 2)]
    assert "planner_cache" not in rows[0] and rows[1].pop("planner_cache") == 2
    for row in rows:
        del row["cpu_seconds"]
    assert rows[0] == rows[1]
    with pytest.raises(ValueError, match="I-POMCP option"):
        rd.decide(problem, "rts", 2, seed=0, planner_cache=2)
