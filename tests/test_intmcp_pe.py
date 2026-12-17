"""I-NTMCP on Pursuit-Evasion on the authors' own model (baselines.intmcp_pe): the translation of a decision's
history, the replay cycle against the authors' episode loop, and the decision driver's option."""

import random

import pytest

pytest.importorskip("intmcp.envs.pe.model", reason="third_party/i-ntmcp is not on the path")

from intmcp.envs.pe.model import PEModel  # noqa: E402
from intmcp.envs.pe.obs import PEChaserObs  # noqa: E402
from intmcp.tree.nst import NestedSearchTree  # noqa: E402

from ipomdp.baselines import intmcp_pe  # noqa: E402
from ipomdp.domains.pursuit_evasion import (  # noqa: E402
    ACTIONS,
    CHASER_STARTS,
    RUNNER_STARTS,
    PursuitEvasionModel,
)
from ipomdp.experiments import reachable_decisions as rd  # noqa: E402

GAMMA = 0.95


def test_actions_and_observations_translate_to_the_authors_objects():
    """Each kernels' action becomes the authors' action of the same name, and each chaser observation their
    PEChaserObs with the same walls, seen and heard; the briefing's observation is their initial observation."""
    assert intmcp_pe.ACTIONS == ACTIONS
    for action in ACTIONS:
        theirs = intmcp_pe.chaser_action(action)
        assert str(theirs) == action and ACTIONS[theirs.action_num] == action
    ours = PursuitEvasionModel(2, 26, briefing=False, runner_id="j", chaser_id="i")
    for observation in ours.get_all_observations("i"):
        theirs = intmcp_pe.chaser_observation(observation)
        assert isinstance(theirs, PEChaserObs)
        assert (theirs.walls, theirs.seen, theirs.heard) == (tuple(observation[0]), observation[1], observation[2])
    for runner_start in RUNNER_STARTS:
        for chaser_start in CHASER_STARTS:
            physics = rd.make_physics(f"pe-r{runner_start}-c{chaser_start}")
            model = intmcp_pe.PursuitModel(runner_start, chaser_start)
            assert (model.runner_start_loc, model.chaser_start_loc) == (runner_start, chaser_start)
            for state, _ in physics.initial_distribution():
                joint = {"i": ACTIONS[0], "j": ACTIONS[0]}
                ((start, _),) = physics.transition_distribution(state, joint)
                ((observation, _),) = physics.observation_distribution(start, joint, "i")
                source = model.sample_initial_state()
                initial = model.sample_initial_obs(source).get_agent_obs(PEModel.CHASER_IDX)
                assert intmcp_pe.chaser_observation(observation) == initial


def test_start_cells_are_checked():
    with pytest.raises(ValueError):
        intmcp_pe.PursuitModel(26, 2)


def _episode(runner_start, chaser_start, seed, steps, make_ours, role="chaser", **options):
    """Plays ``steps`` decisions of i, the chaser (``role="chaser"``) or the runner (``role="runner"``), against a
    uniformly random j in the kernels (their own random stream), with i either the authors' tree stepped by their loop
    (``make_ours`` False) or the wrapper's cycle; returns the chosen actions and root values."""
    if role == "chaser":
        physics = PursuitEvasionModel(runner_start, chaser_start, briefing=True, runner_id="j", chaser_id="i")
        ego = PEModel.CHASER_IDX
    else:
        physics = PursuitEvasionModel(runner_start, chaser_start, briefing=True, runner_id="i", chaser_id="j")
        ego = PEModel.RUNNER_IDX
    world = random.Random(f"episode/{seed}")
    state = world.choices(*zip(*physics.initial_distribution()))[0]
    random.seed(seed)
    model = intmcp_pe.PursuitModel(runner_start, chaser_start)
    if make_ours:
        if role == "chaser":
            agent = intmcp_pe.INTMCPPursuitAgent(model, 2, 32, GAMMA, horizon=4, **options)
        else:
            agent = intmcp_pe.INTMCPPursuitAgent(model, 2, 32, GAMMA, horizon=4, ego=ego, **options)
        assert agent.search() is None and agent.values == {}
    else:
        rollouts = None
        if options.get("rollouts") == "published":
            rollouts = {0: (intmcp_pe.PESPPolicy, dict(intmcp_pe.PUBLISHED_ROLLOUT)), 1: (intmcp_pe.RandomPolicy, {})}
        kwargs = {"use_reinvigorate_fn": False} if options.get("variant", "rejection") == "rejection" else {}
        tree = NestedSearchTree.initialize(model=model, ego_agent=ego, gamma=GAMMA, nesting_level=1,
                                           num_sims=32, rollout_policies=rollouts, epsilon=GAMMA ** 2.5, **kwargs)
        if options.get("variant", "rejection") == "rejection":
            for nested in intmcp_pe._trees(tree):
                nested.SAMPLE_FAIL_LIMIT = agent_limit(32)
    chosen, values, action = [], [], ACTIONS[0]
    for step in range(steps + 1):
        joint = {"i": action, "j": world.choice(ACTIONS)}
        state = physics.sample_transition(state, joint, world)
        if physics.is_terminal(state):
            break
        observation = physics.sample_observation(state, joint, "i", world)
        if make_ours:
            agent.update_root(action, observation)
            action = agent.search()
            values.append(agent.values)
        else:
            mine = tree.step(intmcp_pe.TRANSLATE[ego](observation))
            action = ACTIONS[mine.action_num]
            root = tree.traverse(tree.history)
            values.append({ACTIONS[node.h.action_num]: node.v for node in root.children if node.n > 0})
        chosen.append(action)
    return chosen, values


def agent_limit(simulations):
    import math

    return math.ceil(intmcp_pe.TUNED_REJECTIONS * simulations * 17 / 16 / NestedSearchTree.SAMPLE_RETRY_LIMIT)


@pytest.mark.parametrize("variant", ["rejection", "published"])
@pytest.mark.parametrize("rollouts", ["random", "published"])
def test_the_cycle_is_the_authors_episode_loop(variant, rollouts):
    """With the same seed, the wrapper's search, update, search cycle chooses the same action with the same root
    values at every step as the authors' own NestedSearchTree.step loop, for both variants and both rollouts."""
    for seed in (0, 1):
        theirs = _episode(5, 35, seed, 4, False, variant=variant, rollouts=rollouts)
        ours = _episode(5, 35, seed, 4, True, variant=variant, rollouts=rollouts)
        assert len(theirs[0]) >= 2
        assert ours == theirs


@pytest.mark.parametrize("variant", ["rejection", "published"])
@pytest.mark.parametrize("rollouts", ["random", "published"])
def test_the_runners_cycle_is_the_authors_episode_loop(variant, rollouts):
    """The same for the runner role: the authors' agent 0 planning (under the published rollouts, PESPPolicy in its
    own search and the random policy in its nested chaser searches) against a uniformly random chaser."""
    for seed in (0, 1):
        theirs = _episode(5, 35, seed, 4, False, role="runner", variant=variant, rollouts=rollouts)
        ours = _episode(5, 35, seed, 4, True, role="runner", variant=variant, rollouts=rollouts)
        assert len(theirs[0]) >= 2
        assert ours == theirs


def test_runner_observations_translate_to_the_authors_objects():
    """Each runner observation becomes the authors' PERunnerObs with the same walls, seen, heard and goal, and in a
    runner-role problem (pe-runner-r<runner>-c<chaser>) the briefing's observation of i is the authors' initial
    observation of their runner at the start state with the same goal, for every pair and goal."""
    from intmcp.envs.pe import state as pe_state
    from intmcp.envs.pe.obs import PERunnerObs

    ours = PursuitEvasionModel(2, 26, briefing=False, runner_id="i", chaser_id="j")
    observations = ours.get_all_observations("i")
    assert {observation[3] for observation in observations} == set(ours.goals)
    for observation in observations:
        theirs = intmcp_pe.runner_observation(observation)
        assert isinstance(theirs, PERunnerObs)
        assert (theirs.walls, theirs.seen, theirs.heard, theirs.goal) == (tuple(observation[0]), *observation[1:])
    for runner_start in RUNNER_STARTS:
        for chaser_start in CHASER_STARTS:
            physics = rd.make_physics(f"pe-runner-r{runner_start}-c{chaser_start}")
            model = intmcp_pe.PursuitModel(runner_start, chaser_start)
            goals = set()
            for state, _ in physics.initial_distribution():
                joint = {"i": ACTIONS[0], "j": ACTIONS[0]}
                ((start, _),) = physics.transition_distribution(state, joint)
                ((observation, _),) = physics.observation_distribution(start, joint, "i")
                runner, chaser, runner_dir, chaser_dir, goal = start
                source = pe_state.PEState(runner, chaser, ACTIONS.index(runner_dir), ACTIONS.index(chaser_dir), goal,
                                          model.grid)
                initial = model.sample_initial_obs(source).get_agent_obs(PEModel.RUNNER_IDX)
                assert intmcp_pe.runner_observation(observation) == initial and initial.goal == goal
                goals.add(goal)
            assert goals == set(physics.goals)


def test_pursuit_agent_plays_either_role():
    """pursuit_agent plays the authors' chaser when i is the chaser and their runner when i is the runner, and
    refuses a problem without the briefing step; the agent refuses an index that is neither agent."""
    chaser = intmcp_pe.pursuit_agent(rd.make_physics("pe-r2-c26"), 2, 16, 3, GAMMA, 0)
    runner = intmcp_pe.pursuit_agent(rd.make_physics("pe-runner-r2-c26"), 2, 16, 3, GAMMA, 0)
    assert (chaser.ego, runner.ego) == (PEModel.CHASER_IDX, PEModel.RUNNER_IDX)
    assert (chaser.tree.ego_agent, runner.tree.ego_agent) == (PEModel.CHASER_IDX, PEModel.RUNNER_IDX)
    for physics in (PursuitEvasionModel(2, 26, briefing=False, runner_id="i", chaser_id="j"),
                    PursuitEvasionModel(2, 26, briefing=False, runner_id="j", chaser_id="i"),
                    PursuitEvasionModel(2, 26, briefing=True)):
        with pytest.raises(ValueError):
            intmcp_pe.pursuit_agent(physics, 2, 16, 3, GAMMA, 0)
    with pytest.raises(ValueError):
        intmcp_pe.INTMCPPursuitAgent(intmcp_pe.PursuitModel(2, 26), 2, 16, GAMMA, horizon=3, ego=2)


def test_options_are_checked():
    model = intmcp_pe.PursuitModel(2, 26)
    for bad in (dict(variant="tuned"), dict(rollouts="shortest"), dict(horizon=None), dict(epsilon=0.1)):
        options = dict(horizon=3) | bad
        with pytest.raises(ValueError):
            intmcp_pe.INTMCPPursuitAgent(model, 2, 16, GAMMA, **options)
    with pytest.raises(ValueError):
        intmcp_pe.INTMCPPursuitAgent(model, 0, 16, GAMMA, horizon=3)
    with pytest.raises(ValueError):
        intmcp_pe.pursuit_agent(rd.make_physics("uav"), 2, 16, 3, GAMMA, 0)
    agent = intmcp_pe.INTMCPPursuitAgent(model, 2, 16, GAMMA, horizon=3)
    observation = next(iter(PursuitEvasionModel(2, 26, briefing=False).get_all_observations("c")))
    agent.update_root(ACTIONS[0], observation)
    with pytest.raises(RuntimeError):
        agent.update_root(ACTIONS[0], observation)


@pytest.fixture(scope="module")
def problem():
    return rd.reference("pe-r23-c35", 2, 2, 0, 2)


def test_decide_runs_on_the_authors_model(problem):
    """The driver's option: the row records the model and the rollouts, scores the decision like any other, and the
    same seed gives the same decision and values; a kernels row carries neither field."""
    rows = [rd.decide(problem, "intmcp", 64, 3, variant="rejection", intmcp_model="authors",
                      intmcp_rollouts="published") for _ in range(2)]
    for row in rows:
        assert row["intmcp_model"] == "authors" and row["intmcp_rollouts"] == "published"
        assert row["intmcp_variant"] == "rejection" and row["loss"] >= -1e-9  # rounding, as in every scored row
        assert set(row["policy"]) <= set(ACTIONS) and set(row["values"]) <= set(ACTIONS)
    assert all(rows[0][k] == rows[1][k] for k in ("policy", "values", "loss", "forced_share"))
    plain = rd.decide(problem, "intmcp", 64, 3, variant="rejection", intmcp_model="authors")
    assert plain["intmcp_model"] == "authors" and "intmcp_rollouts" not in plain
    kernels = rd.decide(problem, "intmcp", 64, 3, variant="rejection")
    assert "intmcp_model" not in kernels and "intmcp_rollouts" not in kernels


def test_the_refill_control_runs_on_the_authors_model(monkeypatch):
    """Counting changes no number. After a single rejection the refill reaches its unchecked draws, and the matching refill
    leaves fewer particles that contradict the chaser's observations."""
    monkeypatch.setattr(intmcp_pe, "TUNED_REJECTIONS", 0.001)
    monkeypatch.setattr(intmcp_pe.NestedSearchTree, "SAMPLE_RETRY_LIMIT", 1)
    history = rd.reference("pe-r23-c35", 2, 2, 2, 4, solve=False)

    def decided(**refill):
        return rd.decide(history, "intmcp", 32, 3, variant="rejection", intmcp_model="authors",
                         intmcp_rollouts="published", **refill)

    plain, forced, matching = decided(), decided(intmcp_refill="forced"), decided(intmcp_refill="matching")
    assert all(plain[k] == forced[k] for k in ("policy", "values", "forced_share"))
    assert forced["intmcp_refill"]["levels"][0]["disagree"] > 0
    assert matching["forced_share"] < plain["forced_share"]
    with pytest.raises(ValueError, match="belongs to the rejection variant"):
        rd.decide(history, "intmcp", 16, 0, intmcp_model="authors", variant="published", intmcp_refill="matching")


def test_decide_checks_the_options(problem):
    with pytest.raises(ValueError):
        rd.decide(problem, "intmcp", 16, 0, variant="rejection", intmcp_rollouts="published")
    with pytest.raises(ValueError):
        rd.decide(problem, "intmcp", 16, 0, variant="rejection", intmcp_model="authors", intmcp_opponent="greedy")


@pytest.fixture(scope="module")
def runner_problem():
    return rd.reference("pe-runner-r23-c35", 2, 2, 0, 2)


def test_decide_runs_the_runner_on_the_authors_model(runner_problem, problem):
    """The driver's option on a runner-role problem: the row is scored like any other, the same seed gives the same
    decision and values, and the problem's digest differs from the chaser role's at the same pair and history
    length."""
    assert runner_problem["digest"] != problem["digest"]
    rows = [rd.decide(runner_problem, "intmcp", 64, 3, variant="rejection", intmcp_model="authors",
                      intmcp_rollouts="published") for _ in range(2)]
    for row in rows:
        assert row["intmcp_model"] == "authors" and row["intmcp_rollouts"] == "published"
        assert row["intmcp_variant"] == "rejection" and row["loss"] >= -1e-9
        assert set(row["policy"]) <= set(ACTIONS) and set(row["values"]) <= set(ACTIONS)
    assert all(rows[0][k] == rows[1][k] for k in ("policy", "values", "loss", "forced_share"))
