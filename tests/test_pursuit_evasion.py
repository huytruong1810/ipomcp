"""Pursuit-Evasion as kernels agrees with the authors' PEModel on every reachable state and joint action.

Reachable states are enumerated by closure from the prior of each of the 12
pairs of start cells (every admissible goal), without continuing past a
terminal state. ``PEModel.step`` is the composition of ``_get_next_state``
with ``_get_obs``, ``_get_reward`` and ``is_terminal`` of the next state. The
test calls ``_get_next_state`` for every reachable state and joint action
and the other three once per distinct next state (they read nothing else), and
calls ``step`` itself on every 97th pair as a check of that composition. The
kernels do not read the start cells (only the prior does), so a state reached
from several pairs is compared once, with the model of the first pair that
reaches it. The whole file runs in about half a minute.
"""

import random

import pytest

from ipomdp.domains.pursuit_evasion import (
    ACTIONS,
    BLOCKED,
    CHASER,
    CHASER_STARTS,
    GOALS,
    HEIGHT,
    NORTH,
    RUNNER,
    RUNNER_STARTS,
    WIDTH,
    PursuitEvasionModel,
)

pe = pytest.importorskip("intmcp.envs.pe.model", reason="third_party/i-ntmcp is not on the path")
from intmcp.envs.pe import grid as pe_grid  # noqa: E402
from intmcp.envs.pe import state as pe_state  # noqa: E402

PAIRS = [(runner, chaser) for runner in RUNNER_STARTS for chaser in CHASER_STARTS]
DIRECTION = {name: number for number, name in enumerate(ACTIONS)}

# States reachable from each pair's prior, terminal states included and not continued.
REACHABLE = {
    (2, 26): 47966, (2, 35): 47969, (5, 26): 47966, (5, 35): 47969,
    (23, 26): 31815, (23, 35): 31817, (54, 26): 31946, (54, 35): 31946,
    (56, 26): 47957, (56, 35): 47960, (59, 26): 47960, (59, 35): 47960,
}


def _source(state, grid):
    runner, chaser, runner_dir, chaser_dir, goal = state
    return pe_state.PEState(runner, chaser, DIRECTION[runner_dir], DIRECTION[chaser_dir], goal, grid)


def _state(source):
    return (
        source.runner_loc,
        source.chaser_loc,
        ACTIONS[source.runner_dir],
        ACTIONS[source.chaser_dir],
        source.runner_goal_loc,
    )


def _observations(joint):
    runner, chaser = (joint.get_agent_obs(k) for k in (pe.PEModel.RUNNER_IDX, pe.PEModel.CHASER_IDX))
    return {
        RUNNER: (tuple(runner.walls), runner.seen, runner.heard, runner.goal),
        CHASER: (tuple(chaser.walls), chaser.seen, chaser.heard),
    }


def test_layout_matches_the_authors_grid():
    grid = pe_grid.load_grid("8by8")
    assert (grid.height, grid.width) == (HEIGHT, WIDTH)
    assert grid.block_locs == set(BLOCKED)
    assert tuple(grid.runner_start_locs) == RUNNER_STARTS
    assert tuple(grid.chaser_start_locs) == CHASER_STARTS
    assert {start: tuple(grid.get_runner_goal_locs(start)) for start in RUNNER_STARTS} == GOALS
    assert (pe.PEModel.RUNNER_IDX, pe.PEModel.CHASER_IDX) == (0, 1)
    assert pe_grid.DIR_STRS == list(ACTIONS)


def test_field_of_view_matches_get_fov():
    grid = pe_grid.load_grid("8by8")
    ours = PursuitEvasionModel(briefing=False)
    for loc in range(HEIGHT * WIDTH):
        for direction in ACTIONS:
            expected = pe_grid.get_fov(loc, DIRECTION[direction], grid)
            assert ours.field_of_view(loc, direction) == expected, (loc, direction)


@pytest.mark.parametrize("runner_start,chaser_start", PAIRS)
def test_prior_matches_the_initial_beliefs(runner_start, chaser_start):
    """Uniform over the authors' goals; the start observation differs between goals in its goal entry only."""
    ours, theirs = PursuitEvasionModel(runner_start, chaser_start, briefing=False), pe.PEModel("8by8")
    theirs._runner_start_loc, theirs._chaser_start_loc = runner_start, chaser_start
    goals = [
        goal
        for goal in theirs.grid.get_runner_goal_locs(runner_start)
        if goal not in (runner_start, chaser_start)
    ]
    assert list(ours.goals) == goals and len(set(goals)) == len(goals)
    prior = dict(ours.initial_distribution())
    assert set(prior) == {(runner_start, chaser_start, NORTH, NORTH, goal) for goal in goals}
    assert all(p == 1.0 / len(goals) for p in prior.values())
    # The authors draw the goal with ``random.choice``: 300 seeded draws cover the support.
    saved = random.getstate()
    try:
        random.seed(0)
        drawn = {_state(theirs.initial_belief.sample()) for _ in range(300)}
        chaser_obs = theirs.sample_initial_obs(_source(next(iter(prior)), theirs.grid)).get_agent_obs(1)
        believed = {_state(theirs.get_init_belief(1, chaser_obs).sample()) for _ in range(300)}
    finally:
        random.setstate(saved)
    assert drawn == set(prior) and believed == set(prior)
    common = set()
    for state in prior:
        assert not ours.is_terminal(state)
        source = _source(state, theirs.grid)
        observed = theirs.sample_initial_obs(source)
        runner_obs = observed.get_agent_obs(0)
        # The runner starts from a point mass on its goal, which initial_distribution does not express.
        assert _state(theirs.get_init_belief(0, runner_obs).sample()) == state
        first = _observations(observed)
        assert first == {k: ours.observation_distribution(state, None, k)[0][0] for k in (RUNNER, CHASER)}
        assert first[RUNNER][3] == state[4]
        common.add((first[RUNNER][:3], first[CHASER]))
    assert len(common) == 1


@pytest.mark.slow
def test_kernels_match_pemodel():
    theirs = pe.PEModel("8by8")
    grid = theirs.grid
    joint_actions = {
        (ACTIONS[j.get_agent_action(0).action_num], ACTIONS[j.get_agent_action(1).action_num]): j
        for j in theirs.action_space
    }
    assert len(joint_actions) == 16
    compared = set()  # states whose 16 successors were compared
    outcomes = {}  # next state -> the authors' (observations, rewards, termination)
    rewards_seen = {RUNNER: set(), CHASER: set()}
    observations_seen = {RUNNER: set(), CHASER: set()}
    steps = 0
    for pair in PAIRS:
        ours = PursuitEvasionModel(*pair, briefing=False)
        spaces = {k: set(ours.get_all_observations(k)) for k in (RUNNER, CHASER)}
        assert all(len(spaces[k]) == len(ours.get_all_observations(k)) for k in spaces)
        reachable = {state for state, _ in ours.initial_distribution()}
        frontier = list(reachable)
        while frontier:
            state = frontier.pop()
            terminal = ours.is_terminal(state)
            fresh = state not in compared
            if fresh:
                compared.add(state)
                source = _source(state, grid)
                assert terminal == theirs.is_terminal(source)
            for (a_r, a_c), joint in joint_actions.items():
                action = {RUNNER: a_r, CHASER: a_c}
                ((following, p),) = ours.transition_distribution(state, action)
                if fresh:
                    assert p == 1.0
                    expected = theirs._get_next_state(source, joint)
                    assert following == _state(expected)
                    if following not in outcomes:
                        observed, detected = theirs._get_obs(expected)
                        outcomes[following] = (
                            _observations(observed),
                            theirs._get_reward(expected, detected),
                            theirs.is_terminal(expected),
                        )
                    observations, rewards, done = outcomes[following]
                    for k, agent in enumerate((RUNNER, CHASER)):
                        ((obs, q),) = ours.observation_distribution(following, action, agent)
                        assert q == 1.0
                        assert obs == observations[agent]
                        assert obs in spaces[agent]
                        reward = ours.get_reward(state, action, following, agent)
                        assert reward == rewards[k]
                        rewards_seen[agent].add(reward)
                        observations_seen[agent].add(obs)
                    assert ours.is_terminal(following) == done
                    steps += 1
                    if steps % 97 == 0:
                        stepped, stepped_obs, stepped_rewards, stepped_done = theirs.step(source, joint)
                        assert (_state(stepped), _observations(stepped_obs)) == (following, observations)
                        assert (stepped_rewards, stepped_done) == (rewards, done)
                if not terminal and following not in reachable:
                    reachable.add(following)
                    frontier.append(following)
        assert len(reachable) == REACHABLE[pair]
    assert len(compared) == 95944 and steps == 16 * 95944
    for agent in (RUNNER, CHASER):
        low, high = PursuitEvasionModel(briefing=False).reward_bounds(agent)
        assert (low, high) == (-100.0, 100.0)
        assert rewards_seen[agent] == {-100.0, -1.0, 100.0}
    # Distinct observations over all pairs: 46 (walls, seen, heard) triples, times six goals for the runner.
    assert len(observations_seen[CHASER]) == 46 and len(observations_seen[RUNNER]) == 6 * 46


def test_start_cells_and_options_are_validated():
    with pytest.raises(ValueError):
        PursuitEvasionModel(runner_start=26, briefing=True)
    with pytest.raises(ValueError):
        PursuitEvasionModel(chaser_start=2, briefing=True)
    with pytest.raises(TypeError):
        PursuitEvasionModel()  # the briefing must be chosen
    with pytest.raises(TypeError):
        PursuitEvasionModel(briefing=1)
    with pytest.raises(ValueError):
        PursuitEvasionModel(briefing=True, runner_id="i", chaser_id="i")


@pytest.mark.parametrize("runner_start,chaser_start", PAIRS)
def test_briefing_gives_the_authors_initial_observations(runner_start, chaser_start):
    """From each briefing state every joint action leads to the start state, with reward 0, and the observations there
    are the authors' initial observations: the runner learns its goal before its first move."""
    ours = PursuitEvasionModel(runner_start, chaser_start, briefing=True)
    plain = PursuitEvasionModel(runner_start, chaser_start, briefing=False)
    theirs = pe.PEModel("8by8")
    prior = dict(ours.initial_distribution())
    assert set(prior) == {(runner_start, chaser_start, None, None, goal) for goal in ours.goals}
    assert all(p == 1.0 / len(ours.goals) for p in prior.values())
    for state in prior:
        assert ours.is_briefing(state) and not ours.is_terminal(state)
        start = (runner_start, chaser_start, NORTH, NORTH, state[4])
        assert start in dict(plain.initial_distribution())
        expected = _observations(theirs.sample_initial_obs(_source(start, theirs.grid)))
        for a_r in ACTIONS:
            for a_c in ACTIONS:
                action = {RUNNER: a_r, CHASER: a_c}
                assert ours.transition_distribution(state, action) == ((start, 1.0),)
                for agent in (RUNNER, CHASER):
                    assert ours.get_reward(state, action, start, agent) == 0.0
                    ((obs, q),) = ours.observation_distribution(start, action, agent)
                    assert q == 1.0 and obs == expected[agent]
        with pytest.raises(ValueError):
            ours.observation_distribution(state, None, RUNNER)
    # After the briefing the game is the plain one: same kernels on the start states.
    for state, _ in plain.initial_distribution():
        for a_r in ACTIONS:
            for a_c in ACTIONS:
                action = {RUNNER: a_r, CHASER: a_c}
                assert ours.transition_distribution(state, action) == plain.transition_distribution(state, action)


def test_agent_ids_rename_the_agents_only():
    named = PursuitEvasionModel(2, 26, briefing=True, runner_id="j", chaser_id="i")
    plain = PursuitEvasionModel(2, 26, briefing=True)
    rename = {"j": RUNNER, "i": CHASER}
    states = [s for s, _ in plain.initial_distribution()]
    frontier = list(states)
    seen = set(states)
    while frontier and len(seen) < 3000:
        state = frontier.pop()
        for a_r in ACTIONS:
            for a_c in ACTIONS:
                ((following, _),) = plain.transition_distribution(state, {RUNNER: a_r, CHASER: a_c})
                assert named.transition_distribution(state, {"j": a_r, "i": a_c}) == ((following, 1.0),)
                for agent in ("i", "j"):
                    assert named.get_reward(state, {"j": a_r, "i": a_c}, following, agent) == plain.get_reward(
                        state, {RUNNER: a_r, CHASER: a_c}, following, rename[agent])
                    assert named.observation_distribution(following, None, agent) == plain.observation_distribution(
                        following, None, rename[agent])
                if not plain.is_terminal(following) and following not in seen:
                    seen.add(following)
                    frontier.append(following)
    for agent in ("i", "j"):
        assert named.get_all_observations(agent) == plain.get_all_observations(rename[agent])


def test_identity_holds_the_configuration_only():
    """canonical.physics_identity encodes the class and vars(model) at every belief digest: the shared view and
    wall tables are not in it, equal configurations encode equally and every configuration option changes it."""
    from ipomdp.belief import canonical

    base = PursuitEvasionModel(2, 26, briefing=True)
    assert not {"_fov", "_walls", "_TABLES"} & set(vars(base))
    assert canonical.physics_identity(base) == canonical.physics_identity(PursuitEvasionModel(2, 26, briefing=True))
    others = (PursuitEvasionModel(5, 26, briefing=True), PursuitEvasionModel(2, 35, briefing=True),
              PursuitEvasionModel(2, 26, briefing=False),
              PursuitEvasionModel(2, 26, briefing=True, runner_id="j", chaser_id="i"))
    identities = {repr(canonical.physics_identity(m)) for m in (base, *others)}
    assert len(identities) == 1 + len(others)
    assert base._fov is others[0]._fov and base._walls is others[1]._walls


def test_driver_builds_the_chaser_problem():
    """reachable_decisions.make_physics("pe-r<runner>-c<chaser>"): i is the chaser, j the runner, with the briefing;
    a history's first step is the briefing, after which i holds the chaser's initial observation and the runner
    has observed its goal."""
    from ipomdp.experiments import reachable_decisions as rd

    physics = rd.make_physics("pe-r2-c26")
    assert isinstance(physics, PursuitEvasionModel)
    assert (physics.runner_start, physics.chaser_start, physics.briefing) == (2, 26, True)
    assert (physics.runner_id, physics.chaser_id) == ("j", "i")
    for bad in ("pe-2-26", "pe-r2", "pe-rx-c26", "pe-r2-c", "pe-r-c26", "pe-r26-c2", "pe-r2-c26-x"):
        with pytest.raises(ValueError):
            rd.make_physics(bad)

    class Uniform:
        def __init__(self):
            self.seen = []

        def act(self, world):
            return world.choice(ACTIONS)

        def observe(self, action, observation):
            self.seen.append(observation)

    plain = PursuitEvasionModel(2, 26, briefing=False)
    (start, _), *_ = plain.initial_distribution()
    ((expected, _),) = plain.observation_distribution(start, None, CHASER)
    for seed in range(5):
        runner = Uniform()
        steps = rd.history(physics, 3, seed, runner)
        assert len(steps) == 3 and steps[0][1] == expected
        assert runner.seen[0][3] in physics.goals and all(o[3] == runner.seen[0][3] for o in runner.seen)


def test_driver_builds_the_runner_problem():
    """reachable_decisions.make_physics("pe-runner-r<runner>-c<chaser>"): the same game with the roles exchanged, i
    the runner and j the chaser, with the briefing. A history's first step is the briefing, in which i observes its
    own goal (every later observation of i names the same goal) and after which j holds the chaser's initial
    observation. The chaser role's spelling is unchanged, and the runner role's problem has another physics identity
    (which enters every belief digest), so no runner-role digest equals a chaser-role digest."""
    from ipomdp.belief import canonical
    from ipomdp.experiments import reachable_decisions as rd

    physics = rd.make_physics("pe-runner-r2-c26")
    assert isinstance(physics, PursuitEvasionModel)
    assert (physics.runner_start, physics.chaser_start, physics.briefing) == (2, 26, True)
    assert (physics.runner_id, physics.chaser_id) == ("i", "j")
    chaser_role = rd.make_physics("pe-r2-c26")
    assert (chaser_role.runner_id, chaser_role.chaser_id) == ("j", "i")
    assert repr(canonical.physics_identity(physics)) != repr(canonical.physics_identity(chaser_role))
    for bad in ("pe-runner-2-26", "pe-runner-r2", "pe-runner-rx-c26", "pe-runner-r2-c", "pe-runner-r26-c2",
                "pe-runner-r2-c26-x", "pe-chaser-r2-c26", "pe-runner--r2-c26", "pe-runners-r2-c26"):
        with pytest.raises(ValueError):
            rd.make_physics(bad)

    class Uniform:
        def __init__(self):
            self.seen = []

        def act(self, world):
            return world.choice(ACTIONS)

        def observe(self, action, observation):
            self.seen.append(observation)

    plain = PursuitEvasionModel(2, 26, briefing=False)
    (start, _), *_ = plain.initial_distribution()
    ((expected, _),) = plain.observation_distribution(start, None, CHASER)
    goals = set()
    for seed in range(8):
        chaser = Uniform()
        steps = rd.history(physics, 3, seed, chaser)
        assert len(steps) == 3 and chaser.seen[0] == expected
        goal = steps[0][1][3]
        assert goal in physics.goals and all(observation[3] == goal for _, observation in steps)
        goals.add(goal)
    assert len(goals) > 1  # the goal is drawn from the prior, not fixed by the loader
