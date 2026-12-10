"""Runner-Chaser: the kernels agree with the authors' RCModel on every state and joint action; the agents' ids can be
renamed without changing a default model's identity; the reachable-decision driver builds the runner's problem."""

import itertools

import pytest

from ipomdp.domains.runner_chaser import ACTIONS, CHASER, LAYOUTS, RUNNER, RunnerChaserModel


def _authors_modules():
    """The authors' RC modules; a test that needs them is skipped when third_party/i-ntmcp is not on the path."""
    model = pytest.importorskip("intmcp.envs.rc.model", reason="third_party/i-ntmcp is not on the path")
    from intmcp.envs.rc import action, obs, state

    return model, action, obs, state


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_kernels_match_rcmodel(layout):
    rc, rc_action, rc_obs, rc_state = _authors_modules()
    tokens = {rc_obs.OPPONENT: "X", rc_obs.WALL: "#", rc_obs.EMPTY: "0"}
    ours, theirs = RunnerChaserModel(layout), rc.RCModel(layout)
    grid = theirs.grid
    assert ours.start == (grid.init_runner_locs[0], grid.init_chaser_locs[0])
    assert (len(grid.init_runner_locs), len(grid.init_chaser_locs)) == (1, 1)
    assert ours.blocked == grid.block_locs and ours.safe == grid.safe_locs
    joint_actions = {
        (ACTIONS[j.get_agent_action(0).action_num], ACTIONS[j.get_agent_action(1).action_num]): j
        for j in rc_action.get_action_space(2)
    }
    assert len(joint_actions) == 16
    free = [loc for loc in range(grid.size) if loc not in grid.block_locs]
    for runner, chaser in itertools.product(free, free):
        state = (runner, chaser)
        source = rc_state.RCState(runner, chaser, grid)
        assert ours.is_terminal(state) == theirs.is_terminal(source)
        for (a_r, a_c), joint in joint_actions.items():
            action = {RUNNER: a_r, CHASER: a_c}
            ((following, p),) = ours.transition_distribution(state, action)
            assert p == 1.0
            expected = theirs._get_next_state(source, joint)
            assert following == (expected.runner_loc, expected.chaser_loc)
            observed = theirs._get_obs(expected)
            for k, agent in enumerate((RUNNER, CHASER)):
                ((obs, q),) = ours.observation_distribution(following, action, agent)
                assert q == 1.0
                assert obs == tuple(tokens[t] for t in observed[k].adj_obs)
                assert obs in ours.get_all_observations(agent)
                assert ours.get_reward(state, action, following, agent) == theirs._get_reward(expected)[k]
            assert ours.is_terminal(following) == theirs.is_terminal(expected)


def test_rewards_within_bounds():
    model = RunnerChaserModel("cap4")
    for agent in (RUNNER, CHASER):
        low, high = model.reward_bounds(agent)
        assert (low, high) == (-100.0, 100.0)


def test_default_ids_keep_the_identity():
    """canonical.physics_identity (the class and vars(model)) enters every belief digest and every seed derived from
    one. The ids are class attributes, stored on an instance only when they differ, so a model with the default ids,
    given or not, has the attributes and the identity it had before the ids existed; other ids enter the identity."""
    from ipomdp.belief import canonical

    for layout in sorted(LAYOUTS):
        base = RunnerChaserModel(layout)
        assert set(vars(base)) == {"layout", "height", "width", "blocked", "safe", "start"}
        assert (base.runner_id, base.chaser_id) == (RUNNER, CHASER)
        given = RunnerChaserModel(layout, runner_id=RUNNER, chaser_id=CHASER)
        assert vars(given) == vars(base)
        assert canonical.physics_identity(given) == canonical.physics_identity(base)
        named = RunnerChaserModel(layout, runner_id="i", chaser_id="j")
        assert (named.runner_id, named.chaser_id) == ("i", "j")
        assert canonical.physics_identity(named) != canonical.physics_identity(base)
    with pytest.raises(ValueError):
        RunnerChaserModel("cap3", runner_id="i", chaser_id="i")


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_named_ids_rename_the_kernels(layout):
    """With the runner "i" and the chaser "j" every kernel equals the default model's under r -> i, c -> j."""
    base = RunnerChaserModel(layout)
    named = RunnerChaserModel(layout, runner_id="i", chaser_id="j")
    rename = {RUNNER: "i", CHASER: "j"}
    assert named.initial_distribution() == base.initial_distribution()
    for agent in (RUNNER, CHASER):
        assert named.get_all_actions(rename[agent]) == base.get_all_actions(agent)
        assert named.get_all_observations(rename[agent]) == base.get_all_observations(agent)
        assert named.reward_bounds(rename[agent]) == base.reward_bounds(agent)
    free = [loc for loc in range(base.height * base.width) if loc not in base.blocked]
    for state in itertools.product(free, free):
        assert named.is_terminal(state) == base.is_terminal(state)
        for a_r, a_c in itertools.product(ACTIONS, ACTIONS):
            ours, theirs = {RUNNER: a_r, CHASER: a_c}, {"i": a_r, "j": a_c}
            assert named.transition_distribution(state, theirs) == base.transition_distribution(state, ours)
            ((following, _),) = base.transition_distribution(state, ours)
            for agent in (RUNNER, CHASER):
                assert (named.observation_distribution(following, theirs, rename[agent])
                        == base.observation_distribution(following, ours, agent))
                assert (named.get_reward(state, theirs, following, rename[agent])
                        == base.get_reward(state, ours, following, agent))


def test_driver_builds_the_runner_problem():
    """reachable_decisions.make_physics("rc-<layout>"): i is the runner and j the chaser, on the authors' layout."""
    from ipomdp.experiments import reachable_decisions as rd

    for layout in sorted(LAYOUTS):
        physics = rd.make_physics(f"rc-{layout}")
        assert isinstance(physics, RunnerChaserModel)
        assert (physics.layout, physics.runner_id, physics.chaser_id) == (layout, "i", "j")
    for bad in ("rc-", "rc-cap5", "rc-cap4-x", "rc", "runner-chaser"):
        with pytest.raises(ValueError):
            rd.make_physics(bad)


def test_histories_never_show_the_chaser():
    """In a history of the driver the runner never stands on a safe cell and each observation of i is the walls
    around its own cell: bordering the chaser is capture, which ends the episode, so before it ends neither agent
    observes the other (the Runner-Chaser study's ENDPOINTS, "What i observes")."""
    from ipomdp.experiments import reachable_decisions as rd

    class Uniform:
        def act(self, world):
            return world.choice(ACTIONS)

        def observe(self, action, observation):
            pass

    for layout in sorted(LAYOUTS):
        physics = rd.make_physics(f"rc-{layout}")
        drawn = 0
        for seed in range(50):
            try:
                steps = rd.history(physics, 3, seed, Uniform())
            except rd.HistoryEnded:
                continue
            drawn += 1
            cell = physics.start[0]
            for action, observation in steps:
                cell = physics._move(cell, action)
                assert cell not in physics.safe
                assert observation == physics._surroundings(cell, -2)
        assert drawn > 0


def test_draw_runs_on_the_smallest_layout():
    """The study's draw (the reference without its exact solve) runs end to end on cap3 with j as the exact model of
    the chaser, and its row carries the history, the belief's digest and its support."""
    from ipomdp.experiments import reachable_decisions as rd

    row = rd.reference("rc-cap3", 2, 5, 0, 1, solve=False)
    assert (row["domain"], row["level"], row["horizon"], row["steps"]) == ("rc-cap3", 2, 5, 1)
    assert len(row["history"]) == 1 and row["support"] >= 1 and row["digest"]
    assert "q" not in row
