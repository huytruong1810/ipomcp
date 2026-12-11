"""The I-NTMCP baseline adapter: the authors' planner on this package's domains."""

import json

import pytest

pytest.importorskip("intmcp", reason="third_party/i-ntmcp is not on the path")

from ipomdp.baselines.intmcp import INTMCPAgent, POSGAdapter  # noqa: E402
from ipomdp.domains.tiger import LISTEN, OPEN_LEFT, OPEN_RIGHT, TigerModel  # noqa: E402
from ipomdp.domains.wumpus.model import WumpusModel  # noqa: E402


def test_adapter_presents_the_domain_in_its_own_order():
    physics = WumpusModel(3, 3, 1)
    model = POSGAdapter(physics, ("i", "j"), seed=0)
    for index, agent in enumerate(("i", "j")):
        assert [a.value for a in model.get_agent_action_space(index)] == physics.get_all_actions(
            agent
        )
    assert model.r_min <= min(physics.reward_bounds("i")[0], physics.reward_bounds("j")[0])
    assert len(model.state_space) == len(physics.initial_distribution())


def test_step_follows_the_kernels():
    physics = TigerModel()
    model = POSGAdapter(physics, ("i", "j"), seed=0)
    state = model.sample_initial_state()
    action = model.action_space[0]
    following, observation, rewards, done = model.step(state, action)
    joint = {"i": action.get_agent_action(0).value, "j": action.get_agent_action(1).value}
    for index, agent in enumerate(("i", "j")):
        o = observation.get_agent_obs(index).value
        assert physics.observation_probability(o, following.value, joint, agent) > 0
        assert rewards[index] == physics.get_reward(state.value, joint, following.value, agent)
    assert done == physics.is_terminal(following.value)


def test_one_step_search_listens_at_the_tiger_prior():
    agent = INTMCPAgent(TigerModel(), level=1, simulations=2000, horizon=1, gamma=0.95, seed=0)
    assert agent.search() == LISTEN
    # One step left: listening's value is its certain reward.
    assert agent.values[LISTEN] == pytest.approx(-1.0)
    assert set(agent.values) == {LISTEN, OPEN_LEFT, OPEN_RIGHT}


def test_searches_are_reproducible_from_the_seed():
    def run():
        agent = INTMCPAgent(TigerModel(), level=2, simulations=300, horizon=2, gamma=0.95, seed=4)
        agent.search()
        agent.update_root(LISTEN, ("GL", "S"))
        agent.search()
        return agent.values

    assert run() == run()


def test_invalid_use_is_refused():
    with pytest.raises(ValueError, match="level"):
        INTMCPAgent(TigerModel(), level=0, simulations=10, horizon=1, gamma=0.95, seed=0)
    agent = INTMCPAgent(TigerModel(), level=1, simulations=10, horizon=1, gamma=0.95, seed=0)
    with pytest.raises(RuntimeError, match="search first"):
        agent.update_root(LISTEN, ("GL", "S"))


@pytest.mark.slow
def test_tuned_variant_keeps_beliefs_consistent_with_deterministic_senses():
    physics = WumpusModel(3, 3, 1)
    agent = INTMCPAgent(
        physics, 1, simulations=2000, horizon=1, gamma=0.95, seed=17, variant="tuned"
    )
    agent.search()
    for action, observation in [("TurnLeft", ()), ("Forward", ("Breeze",))]:
        agent.update_root(action, observation)
        agent.search()
    assert agent.forced_shares == [0.0, 0.0]


def test_variants_are_validated():
    with pytest.raises(ValueError, match="variant"):
        INTMCPAgent(TigerModel(), 1, 10, 1, 0.95, 0, variant="other")


def _trees(tree):
    yield tree
    for nested in getattr(tree, "nested_trees", {}).values():
        yield from _trees(nested)


def test_the_rejection_variant_is_the_published_refill_with_the_tuned_budget():
    """No reinvigoration function in any tree (as published) and the tuned rejection budget (as tuned)."""
    kwargs = dict(physics=TigerModel(), level=2, simulations=300, horizon=2, gamma=0.95, seed=4)
    published, tuned, rejection = (INTMCPAgent(**kwargs, variant=v) for v in ("published", "tuned", "rejection"))
    for p, t, r in zip(_trees(published.tree), _trees(tuned.tree), _trees(rejection.tree)):
        assert r._reinvigorate_fn is None and p._reinvigorate_fn is None and t._reinvigorate_fn is not None
        assert r.SAMPLE_FAIL_LIMIT == t.SAMPLE_FAIL_LIMIT != p.SAMPLE_FAIL_LIMIT
    rejection.search()
    rejection.update_root(LISTEN, ("GL", "S"))
    rejection.search()
    assert set(rejection.values) == {LISTEN, OPEN_LEFT, OPEN_RIGHT}


def _uav_spec(variant="tuned", **i_options):
    from ipomdp.experiments.study import AgentSpec, StudySpec
    from ipomdp.experiments.suite import hierarchy_agent, ipomcp

    planner = {"kind": "intmcp", "simulations": 60, "depth": 2, "variant": variant}
    return StudySpec(
        name="uav-intmcp",
        domain="uav",
        trials=1,
        steps=3,
        agents={
            "i": AgentSpec(level=2, planner=planner, **i_options),
            "j": hierarchy_agent(1, ipomcp(30, 2), None, 16),
        },
    )


def test_an_intmcp_agent_plays_uav_episodes_reproducibly():
    from ipomdp.experiments.episodes import run_episode

    def play():
        return [
            {
                k: v
                for k, v in row.items()
                if not k.endswith(("_cpu_i", "_wall_i", "_cpu_j", "_wall_j", "rss_mb"))
            }
            for row in run_episode(_uav_spec(), 3)
        ]

    rows = play()
    assert rows == play()
    decisions = [row for row in rows[1:] if "forced_share_i" in row]
    assert decisions and all(0 <= row["forced_share_i"] <= 1 for row in decisions)
    assert decisions[0]["forced_share_i"] == 0.0  # the prior
    assert all(json.loads(row["action_values_i"]) for row in decisions)
    assert all(row["prediction_i"] == "null" for row in decisions)


def test_the_episode_planner_sees_only_its_own_steps():
    from ipomdp.baselines.intmcp import INTMCPPlanner
    from ipomdp.domains.uav import UAVModel
    from ipomdp.experiments.study import build_agents

    physics, planners = build_agents(_uav_spec(), 0)
    planner = planners["i"]
    assert isinstance(planner, INTMCPPlanner)
    # Agent index 0 of the adapter is the planner's own agent.
    assert planner.agent.model.agents == ("i", "j")
    assert isinstance(physics, UAVModel)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"modeled": "100"}, "modeled"),
        ({"particles": 64}, "particles"),
        ({"particle_filter": "sampled"}, "particle_filter"),
        ({"level_weights": {0: 0.5, 1: 0.5}}, "one opponent level"),
    ],
)
def test_intmcp_specs_outside_its_model_class_are_refused(options, message):
    with pytest.raises(ValueError, match=message):
        _uav_spec(**options)


def test_a_point_mass_on_the_level_below_is_accepted():
    _uav_spec(level_weights={1: 1.0})


def test_opponent_prediction_diagnostic_replaces_only_the_nested_sampler():
    calls = []

    def uniform(steps):
        calls.append(steps)
        return dict.fromkeys((LISTEN, OPEN_LEFT, OPEN_RIGHT), 1 / 3)

    for opponent in ("greedy", uniform):
        agent = INTMCPAgent(TigerModel(), level=2, simulations=200, horizon=2, gamma=0.95, seed=0,
                            opponent=opponent)
        assert agent.search() in (LISTEN, OPEN_LEFT, OPEN_RIGHT)
    assert calls and all(steps == () or isinstance(steps, tuple) for steps in calls)
    with pytest.raises(ValueError):
        INTMCPAgent(TigerModel(), level=1, simulations=10, horizon=1, gamma=0.95, seed=0,
                    opponent="greedy")
    with pytest.raises(ValueError):
        INTMCPAgent(TigerModel(), level=2, simulations=10, horizon=1, gamma=0.95, seed=0,
                    opponent="argmax")


def test_recording_predictions_changes_no_draw():
    from ipomdp.domains.tiger import JointTigerModel
    from ipomdp.experiments.reachable_decisions import _exact_opponent_policy

    physics = JointTigerModel(together_safe=40.0)
    plain = INTMCPAgent(physics, 2, 300, 2, 0.95, 5)
    plain_action = plain.search()
    exact = _exact_opponent_policy(physics, 2, 2)
    logged = INTMCPAgent(physics, 2, 300, 2, 0.95, 5, record_predictions=exact)
    assert logged.search() == plain_action and logged.values == plain.values
    summary = logged.prediction_summary()
    assert summary and all(0 <= s["tv"] <= 1 and 0 <= s["optimal_mass"] <= 1 for s in summary.values())


def test_a_recording_stride_changes_no_draw_and_records_fewer_queries():
    from ipomdp.domains.tiger import JointTigerModel
    from ipomdp.experiments.reachable_decisions import _exact_opponent_policy

    physics = JointTigerModel(together_safe=40.0)
    exact = _exact_opponent_policy(physics, 2, 2)
    # I-NTMCP draws from the process-global random module, seeded by each constructor: search first.
    full = INTMCPAgent(physics, 2, 300, 2, 0.95, 5, record_predictions=exact)
    full_action = full.search()
    strided = INTMCPAgent(physics, 2, 300, 2, 0.95, 5, record_predictions=exact, record_stride=7)
    assert strided.search() == full_action and full.values == strided.values
    total = sum(s["queries"] for s in full.prediction_summary().values())
    sampled = sum(s["queries"] for s in strided.prediction_summary().values())
    assert sampled == -(-total // 7)


def test_histories_the_exact_law_cannot_follow_are_counted_and_change_no_draw():
    from ipomdp.domains.tiger import JointTigerModel
    from ipomdp.experiments.reachable_decisions import _exact_opponent_policy

    physics = JointTigerModel(together_safe=40.0)
    exact = _exact_opponent_policy(physics, 2, 2)

    def partial(steps):
        """A stand-in for a law that gives every history of one step or more probability 0."""
        return None if steps else exact(steps)

    # I-NTMCP draws from the process-global random module, seeded by each constructor: search first.
    plain = INTMCPAgent(physics, 2, 300, 2, 0.95, 5)
    plain_action = plain.search()
    logged = INTMCPAgent(physics, 2, 300, 2, 0.95, 5, record_predictions=partial)
    assert logged.search() == plain_action and logged.values == plain.values
    summary = logged.prediction_summary()
    assert summary["deeper"]["unsupported"] > 0 and summary["deeper"]["queries"] == 0
    assert "unsupported" not in summary["root"] and summary["root"]["queries"] > 0
    full = INTMCPAgent(physics, 2, 300, 2, 0.95, 5, record_predictions=exact)
    full.search()
    assert all("unsupported" not in s for s in full.prediction_summary().values())
