"""I-NTMCP on this package's domains: the authors' planner, unchanged, as a baseline.

Reference: J. Schwartz, R. Zhou and H. Kurniawati, "Online Planning for
Interactive-POMDPs using Nested Monte Carlo Tree Search", IROS 2022. Code:
github.com/RDLLab/i-ntmcp at commit 63deec3, vendored as the submodule
``third_party/i-ntmcp``; put that directory on ``PYTHONPATH`` to import this
module (``docs/RELATED_WORK.md`` explains why it is the modern baseline).

What is adapted, and what is not
--------------------------------
Only the domain is adapted: ``POSGAdapter`` presents a kernel-only domain
(``model.pomdp``) through I-NTMCP's ``POSGModel`` interface. The planner,
``NestedSearchTree``, runs as published, with the authors' defaults:
``uct_c`` = r_max - r_min, 1/16 extra particles per step and uniformly random
rollouts.

- **Reinvigoration: three variants.** I-NTMCP refills a belief after a real
  step to about M (1 + 1/16) particles by rejection sampling from the parent
  node. After 3,000 rejections it *force-fills* the rest with particles whose
  own observation contradicts the real one. With deterministic senses (Wumpus)
  and large M this can dominate the belief. The authors'
  domains supply a domain-specific reinvigoration function to keep this rare.
  - ``variant="published"``: the authors' code and defaults exactly, with no
    reinvigoration function.
  - ``variant="tuned"``, the strong baseline. A reinvigoration function from
    the kernels draws s' with probability proportional to
    T(s' | s, a) O_i(o_i | s', a) from the parent particle's state s, and the
    other agent's observation from its kernel. The rejection budget scales with
    the target (``TUNED_REJECTIONS`` per particle), so force-filling is rare.
    This uses our explicit kernels, more than I-NTMCP's generative-model
    contract, so it favours the baseline.
  - ``variant="rejection"``: the authors' refill (rejection sampling, no
    reinvigoration function) with the tuned variant's rejection budget. A
    rejected draw is one whose observation disagrees with the real one, so the
    refill keeps the likelihood of the agent's own observation, which the tuned
    repair does not weigh for the other agent's past action (register S8: on
    coordination tiger the repair keeps "the other agent opened a door" too
    likely).
  - ``refill`` is a control for what is left of the forced draws under the
    rejection variant, not a further baseline: ``control_refill``.

- **Dynamics.** ``step`` draws s' from the transition kernel and each agent's
  observation from its observation kernel independently given (s', a), the
  factorisation the exact filters use. Rewards are ``get_reward``; an episode
  ends at a terminal state. Neither agent observes anything before its first
  action, so the initial joint observation is I-NTMCP's null observation, and
  every agent's initial belief is the domain's common prior (I-NTMCP's model
  class: a common initial belief).
- **Levels.** I-NTMCP's level 0 is a POMDP planner facing a uniformly random
  opponent, where this package's level 0 *is* the uniformly random agent. Our
  level L is therefore their nesting level L - 1.
- **Horizon.** The H-step lookahead of this package's planners is set through
  I-NTMCP's public discount horizon: a search stops below depth
  ceil(log ε / log γ), so ε = γ^(H - 1.5) gives depth H - 1 at every nesting
  level. (Their ``step_limit`` would not: nested trees never advance their step
  count.)
- **Determinism.** I-NTMCP draws from the process-global ``random`` module, so
  ``INTMCPAgent`` seeds it, and the adapter's own draws use a seeded
  ``random.Random``. Agent action spaces are fixed lists in domain order; the
  library's default would build them from a set, whose order varies with hash
  randomisation.
"""

import math
import random
import time

import intmcp.model as M
from intmcp.tree.history_state import HistoryState
from intmcp.tree.nst import NestedSearchTree

from ipomdp.planning.planner import Planner


class _Wrapped:
    """A domain value presented as an I-NTMCP state, action or observation."""

    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def __hash__(self):
        return hash(self.value)

    def __eq__(self, other):
        return type(other) is type(self) and other.value == self.value

    def __str__(self):
        return str(self.value)

    __repr__ = __str__


class _State(_Wrapped, M.State):
    """``ended`` is set by the end diagnostic only (``POSGAdapter(end_diag=True)``): whether this particle's own
    trajectory has reached a terminal state, the current one included. It is kept out of equality and hashing,
    so no comparison and no draw depends on it."""

    __slots__ = ("ended",)


class _Action(_Wrapped, M.Action):
    __slots__ = ()


class _Observation(_Wrapped, M.Observation):
    __slots__ = ()


class _EpisodeEnded:
    """The end token: with ``POSGAdapter(end_token=True)``, the one observation of every agent at a step that ends
    the episode. A single object, equal only to itself, so no domain observation equals it."""

    __slots__ = ()

    def __repr__(self):
        return "ENDED"

    __str__ = __repr__


ENDED = _EpisodeEnded()


class POSGAdapter(M.POSGModel):
    """A two-agent kernel domain as an I-NTMCP POSG; agent index k is ``agents[k]``.

    ``end_token`` (an option, off by default; registered Dec 11 for a pilot on UAV): at a step whose next state ends
    the episode, each agent's observation is first sampled as without the option (the same draws), then replaced
    by the token ``ENDED``. A particle whose step ended the episode is then rejected by any real observation, so the
    planner, like every other planner here and the exact reference, conditions on "the episode continues". Without
    it the observation never shows an end on UAV, and particles past an end stay in the belief. The token joins each
    agent's observation space only when the option is on.

    ``end_diag`` (read-only): each state carries ``ended`` (see ``_State``), so that the share of the root's
    particles whose trajectory reached an end can be counted (``INTMCPAgent.root_flagged_shares``)."""

    def __init__(self, physics, agents, seed, reinvigorate=False, end_token=False, end_diag=False):
        super().__init__(num_agents=2)
        self._reinvigorates = reinvigorate
        self._end_token, self._end_diag = bool(end_token), bool(end_diag)
        if type(seed) is not int:
            raise TypeError("The adapter needs an explicit integer seed")
        self.physics, self.agents = physics, tuple(agents)
        self.rng = random.Random(seed)
        self.agent_action_spaces = [
            [_Action(a) for a in physics.get_all_actions(k)] for k in agents
        ]
        self.agent_obs_spaces = [
            [_Observation(o) for o in physics.get_all_observations(k)] + ([_Observation(ENDED)] if end_token else [])
            for k in agents
        ]
        # A sampler, as in the authors' own environments (``M.Belief.sample``
        # indexes its dict by position and fails).
        self._prior = M.InitialParticleBelief(self.sample_initial_state)
        lows, highs = zip(*(physics.reward_bounds(k) for k in agents))
        self._bounds = (min(lows), max(highs))
        # The state the latest ``step`` started from: I-NTMCP calls the
        # reinvigoration function right after stepping a parent particle, with
        # only the resulting state, so the exact conditional needs this.
        self._last_source = None
        self._last_state = None

    @property
    def state_space(self):
        return [_State(s) for s, _ in self.physics.initial_distribution()]

    @property
    def obs_space(self):
        return M.JointObservation.construct_joint_obs_space(self.agent_obs_spaces)

    @property
    def action_space(self):
        return M.JointAction.construct_joint_action_space(self.agent_action_spaces)

    @property
    def initial_belief(self):
        return self._prior

    @property
    def r_min(self):
        return self._bounds[0]

    @property
    def r_max(self):
        return self._bounds[1]

    def get_agent_action_space(self, agent_id):
        return self.agent_action_spaces[agent_id]

    def get_agent_obs_space(self, agent_id):
        return self.agent_obs_spaces[agent_id]

    def get_init_belief(self, agent_id, obs):
        return self._prior

    def sample_initial_state(self):
        return _State(self.physics.sample_initial_state(self.rng))

    def sample_initial_obs(self, state):
        return M.JointObservation.get_joint_null_obs(self.num_agents)

    @property
    def reinvigorate_fn(self):
        return self._reinvigorate if self._reinvigorates else None

    def _observation_weight(self, value, following, joint, observer):
        """O(value | s', a), with the end token when the option is on: an ended s' gives ENDED only."""
        if self._end_token:
            ended = self.physics.is_terminal(following)
            if value is ENDED:
                return 1.0 if ended else 0.0
            if ended:
                return 0.0
        return self.physics.observation_probability(value, following, joint, observer)

    def _state(self, following, parent):
        """The wrapped next state; with the end diagnostic, it inherits the parent's flag or sets its own."""
        wrapped = _State(following)
        if self._end_diag:
            wrapped.ended = getattr(parent, "ended", False) or self.physics.is_terminal(following)
        return wrapped

    def _reinvigorate(self, agent_id, state, action, obs):
        """A successor of the parent particle consistent with ``obs``: s' ~ T(s' | s, a) O(obs | s', a)."""
        joint = {k: action.get_agent_action(n).value for n, k in enumerate(self.agents)}
        observer = self.agents[agent_id]
        weighted = [
            (
                following,
                p * self._observation_weight(obs.value, following, joint, observer),
            )
            for following, p in self.physics.transition_distribution(self._last_source, joint)
        ]
        weighted = [(s, w) for s, w in weighted if w > 0]
        if not weighted:
            raise IndexError("No successor of this particle explains the observation")
        states, weights = zip(*weighted)
        following = self.rng.choices(states, weights=weights, k=1)[0]
        ended = self._end_token and self.physics.is_terminal(following)
        observations = tuple(
            obs
            if n == agent_id
            else self._ended_or(_Observation(self.physics.sample_observation(following, joint, k, self.rng)), ended)
            for n, k in enumerate(self.agents)
        )
        return self._state(following, self._last_state), M.JointObservation(observations)

    @staticmethod
    def _ended_or(observation, ended):
        return _Observation(ENDED) if ended else observation

    def step(self, state, action):
        self._last_source, self._last_state = state.value, state
        joint = {k: action.get_agent_action(n).value for n, k in enumerate(self.agents)}
        following = self.physics.sample_transition(state.value, joint, self.rng)
        observations = tuple(
            _Observation(self.physics.sample_observation(following, joint, k, self.rng))
            for k in self.agents
        )
        rewards = [self.physics.get_reward(state.value, joint, following, k) for k in self.agents]
        done = self.physics.is_terminal(following)
        if self._end_token and done:
            # Sampled first (the same draws as without the option), then replaced.
            observations = tuple(_Observation(ENDED) for _ in self.agents)
        return (
            self._state(following, state),
            M.JointObservation(observations),
            rewards,
            done,
        )

    def is_terminal(self, state):
        return self.physics.is_terminal(state.value)

    def get_outcome(self, state):
        return [None] * self.num_agents


TUNED_REJECTIONS = 50
"""The rejection budget of the tuned and rejection variants, per particle of a belief's refill target."""

VARIANTS = ("published", "tuned", "rejection")


REFILLS = ("forced", "matching")

REFILL_PROPOSALS = 1000
"""Repeated proposals of the matching refill per missing particle, pooled over one refill."""


class _RefillStreams:
    """The random streams of the repeated proposals: while entered, they stand in for the process-global stream
    and, where the model has one, for its own (``POSGAdapter.rng``)."""

    def __init__(self, model, seed):
        self.model = model
        self._global, self._model = random.Random(2**40 + seed).getstate(), random.Random(2**41 + seed)

    def __enter__(self):
        self._main = random.getstate()
        random.setstate(self._global)
        if hasattr(self.model, "rng"):
            self.model.rng, self._model = self._model, self.model.rng

    def __exit__(self, *error):
        self._global = random.getstate()
        random.setstate(self._main)
        if hasattr(self.model, "rng"):
            self.model.rng, self._model = self._model, self.model.rng


def control_refill(tree, mode, seed):
    """Control what happens in ``tree`` and the trees nested below it where the authors' refill stops rejecting.

    Once its budget of rejections is spent, the authors' refill completes a belief with draws that are not checked
    against the agent's own observation (``NestedSearchTree._rejection_sample`` with ``force_sample=True``). A draw is
    a parent particle, the other agent's action at that sampler's temperature and one simulator step.

    - ``"forced"`` keeps every such draw, as the authors' code does, and counts; the run is the same as without it.
    - ``"matching"`` accepts a draw if the agent's own observation agrees with its history and the state has not ended
      the episode. Otherwise it repeats the whole draw until one is accepted, at most ``REFILL_PROPOSALS`` times per
      missing particle, pooled over the refill. An accepted particle has the other agent's observation as sampled.
      When the budget is spent the authors' draw stays, and is counted: a lower level can hold a history that no
      particle of its parent explains, and the program has no belief without particles.

    Sizes, particles already there, the rejections before, search and reuse stay the authors'. Each missing particle's
    first draw is the authors' own, from the same random numbers, and the repetitions use streams of their own
    (``_RefillStreams``), so two runs that differ in the mode agree up to the first draw that contradicts its history.

    Returns one dict of counts per level of the package, from ``tree`` down, updated as the agent runs: ``refills``
    that reached the forced draws; particles ``missing`` there; first draws that ``disagree`` with the observation and
    that have ``ended`` the episode (one draw can do both), and those that do at least one of the two (``bad_first``);
    repeated ``proposals``; particles ``kept`` although they do either; and particles whose history was ``inherited``
    wrong from an earlier step, which neither mode looks at.
    """
    if mode not in REFILLS:
        raise ValueError(f"refill must be one of {REFILLS}")
    streams, counts = _RefillStreams(tree.model, seed), []
    for nested in _trees(tree):
        counts.append(dict(level=nested.nesting_level + 1, refills=0, missing=0, disagree=0, ended=0, bad_first=0,
                           proposals=0, kept=0, inherited=0))
        nested._rejection_sample = _controlled(nested, mode, streams, counts[-1])
    return counts


def _controlled(tree, mode, streams, count):
    """``tree._rejection_sample`` with its forced draws under control (``control_refill``)."""
    original, model, ego = tree._rejection_sample, tree.model, tree.ego_agent

    def draw(parent, action, observation):
        """(particle, whether its own observation disagrees, whether it ended) of one draw of the authors' sampler."""
        source = parent.belief.sample()
        joint_action = tree.get_joint_action(source, action, temperature=0.5)
        following, joint_observation, _, _ = model.step(source.state, joint_action)
        particle = HistoryState(following, source.history.extend(joint_action, joint_observation))
        return particle, joint_observation.get_agent_obs(ego) != observation, model.is_terminal(following)

    def sample(parent, child, history, num_samples, sample_fail_limit, force_sample=False):
        if not force_sample:
            return original(parent, child, history, num_samples, sample_fail_limit, force_sample)
        action, observation = history[-1]
        earlier = history[:-1]
        count["refills"] += 1
        count["missing"] += num_samples
        left = REFILL_PROPOSALS * num_samples
        for _ in range(num_samples):
            particle, disagrees, ended = draw(parent, action, observation)
            count["disagree"] += disagrees
            count["ended"] += ended
            count["bad_first"] += disagrees or ended
            if mode == "matching" and left and (disagrees or ended):
                authors = particle
                with streams:
                    while left and (disagrees or ended):
                        left -= 1
                        count["proposals"] += 1
                        particle, disagrees, ended = draw(parent, action, observation)
                if disagrees or ended:
                    particle = authors
            count["kept"] += disagrees or ended
            count["inherited"] += particle.history.get_agent_history(ego)[:-1] != earlier
            child.belief.add_particle(particle)

    return sample


class INTMCPAgent:
    """An I-NTMCP agent of this package's ``level`` (their nesting ``level - 1``) at the prior.

    ``search()`` runs one I-NTMCP search from the current history and returns
    the chosen action; ``update_root(action, observation)`` conditions on one
    real step. I-NTMCP builds the next step's beliefs from the particles its
    search leaves, so a history is replayed as search, update, search, ...
    ``values`` holds the root's action values after the last search, and
    ``search_cpu_seconds`` its process CPU. ``forced_shares`` records, per real
    update, the share of the new root belief whose own history contradicts the
    real one (force-filled particles). ``uct_c`` overrides the authors' default
    exploration constant, r_max - r_min (None keeps it), to match a published
    configuration.

    ``opponent`` is a diagnostic of where I-NTMCP's error comes from (R3, not
    the baseline): how the nested tree of the other agent predicts its action
    inside i's search. ``"search"`` (the default) is the authors' softmax over
    visit counts; ``"greedy"`` is the nested tree's best explored action; a
    callable maps the other agent's own history, as ((action, observation),
    ...) domain values, to {action: probability}, e.g. the exact model's policy.

    ``record_predictions`` (a callable of the same form, the exact law of the
    other agent) logs, without changing any draw, how the
    nested tree's prediction compares with that law at every query inside
    i's search, aggregated by lookahead depth ("root": the other agent's
    current history; "deeper": below it): see ``prediction_summary``. Where
    the law returns None (a history of probability 0 under it), the query is
    counted as unsupported and not compared.
    ``record_stride`` k records every k-th query only (a deterministic
    systematic subsample, so large budgets stay affordable; no random draw).

    ``refill`` (``REFILLS``; the rejection variant only) controls or counts the forced draws of the refill
    (``control_refill``, whose counts are in ``refill_counts``). None, the default, leaves the program alone.
    """

    def __init__(
        self,
        physics,
        level,
        simulations,
        horizon,
        gamma,
        seed,
        variant="published",
        agents=("i", "j"),
        uct_c=None,
        opponent="search",
        record_predictions=None,
        record_stride=1,
        end_token=False,
        end_diag=False,
        refill=None,
    ):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        if level < 1:
            raise ValueError("An I-NTMCP agent models its opponent: level must be at least 1")
        if horizon < 1:
            raise ValueError("horizon must be at least 1")
        random.seed(seed)
        self.model = POSGAdapter(physics, agents, seed, reinvigorate=variant == "tuned", end_token=end_token,
                                 end_diag=end_diag)
        self.end_diag = bool(end_diag)
        # With end_diag, per real update: the root's particle count and the share whose trajectory reached an end.
        self.root_particle_counts, self.root_flagged_shares = [], []
        self.tree = NestedSearchTree.initialize(
            model=self.model,
            ego_agent=0,
            gamma=gamma,
            nesting_level=level - 1,
            num_sims=simulations,
            epsilon=gamma ** (horizon - 1.5),
            uct_c=uct_c,
        )
        if variant in ("tuned", "rejection"):
            target = simulations * 17 / 16
            limit = math.ceil(TUNED_REJECTIONS * target / NestedSearchTree.SAMPLE_RETRY_LIMIT)
            for tree in _trees(self.tree):
                tree.SAMPLE_FAIL_LIMIT = limit
        if refill is not None and variant != "rejection":
            raise ValueError("The refill control belongs to the rejection variant")
        self.refill_counts = None if refill is None else control_refill(self.tree, refill, seed)
        if opponent != "search":
            if level < 2:
                raise ValueError("Only a level-2 or higher agent predicts an intentional opponent")
            _predict_by(self.tree.nested_trees[1], opponent)
        self.values, self.search_cpu_seconds, self.forced_shares = {}, 0.0, []
        self._started = False
        self._root_steps = 0
        self._log, self._unsupported = {}, {}
        if record_predictions is not None:
            if opponent != "search":
                raise ValueError("Predictions are recorded for the published softmax (opponent='search') only")
            if level < 2:
                raise ValueError("Only a level-2 or higher agent predicts an intentional opponent")
            if type(record_stride) is not int or record_stride < 1:
                raise ValueError("record_stride must be a positive integer")
            _record_by(self, self.tree.nested_trees[1], record_predictions, record_stride)

    def prediction_summary(self):
        """Per depth bucket: queries, mean total variation from the exact law, share of queried nodes
        whose most-visited action is not a highest-value one, share with no visits, and mean mass on
        the exact law's support (its optimal actions). Where some queried histories have probability 0
        under the exact law (it returned None), ``unsupported`` counts them; they are not compared, so
        they are not among ``queries``. The key is absent where there was none."""
        summary = {
            bucket: dict(queries=n, tv=tv / n, argmax_n_not_v=mismatch / n, unvisited=unvisited / n,
                         optimal_mass=mass / n)
            for bucket, (n, tv, mismatch, unvisited, mass) in sorted(self._log.items())
        }
        for bucket, count in sorted(self._unsupported.items()):
            summary.setdefault(bucket, dict(queries=0))["unsupported"] = count
        return summary

    def search(self):
        started = time.process_time()
        if self._started:
            action = self.tree.get_action()
        else:
            action = self.tree.step(M.Observation.get_null_obs())
            self._started = True
        self.search_cpu_seconds = time.process_time() - started
        root = self.tree.traverse(self.tree.history)
        self.values = {node.h.value: node.v for node in root.children if node.n > 0}
        return action.value

    def update_root(self, action, observation):
        if not self._started:
            raise RuntimeError("I-NTMCP updates from the particles of a search: search first")
        self.tree.update(_Action(action), _Observation(observation))
        self._root_steps += 1
        particles = self.tree.traverse(self.tree.history).belief.particles
        own = self.tree.history
        forced = sum(p.history.get_agent_history(0) != own for p in particles)
        self.forced_shares.append(forced / len(particles) if particles else 1.0)
        if self.end_diag:
            flagged = sum(getattr(p.state, "ended", False) for p in particles)
            self.root_particle_counts.append(len(particles))
            self.root_flagged_shares.append(flagged / len(particles) if particles else 0.0)


class INTMCPPlanner(Planner):
    """An ``INTMCPAgent`` behind the episode interface of ``experiments.episodes``.

    It holds no ``belief`` attribute, so episodes record no belief columns or
    prediction for it. ``get_detailed_stats`` reports the root action values of
    the last search and ``forced_share``, the share of force-filled particles in
    the belief that search started from (0 at the prior).
    """

    def __init__(self, agent):
        self.agent = agent

    def get_action(self, belief=None):
        return self.agent.search()

    def update_root(self, action, observation):
        self.agent.update_root(action, observation)

    def get_detailed_stats(self):
        shares = self.agent.forced_shares
        return {
            "action_values": {str(a): v for a, v in self.agent.values.items()},
            "forced_share": shares[-1] if shares else 0.0,
        }


def _predict_by(nested, opponent):
    """Replace how ``nested`` samples its action inside the parent's search (see ``INTMCPAgent``)."""
    if opponent == "greedy":
        def sample(history, deterministic=False, temperature=1.0):
            return NestedSearchTree.sample_action(nested, history, True)
    elif callable(opponent):
        def sample(history, deterministic=False, temperature=1.0):
            steps = tuple(
                (a.value, o.value) for a, o in history.history if isinstance(a, _Action)
            )
            actions, weights = zip(*opponent(steps).items())
            return _Action(random.choices(actions, weights=weights)[0])
    else:
        raise ValueError("opponent must be 'search', 'greedy' or a policy callable")
    nested.sample_action = sample


def _record_by(agent, nested, exact, stride=1):
    """Wrap ``nested.sample_action`` to log its law against ``exact`` (``INTMCPAgent.record_predictions``).

    The softmax is the published one (``NestedSearchTree.sample_action``), recomputed without random draws;
    the wrapped call then samples exactly as before, so recording changes nothing.
    """
    original, cache, counter = nested.sample_action, {}, [0]

    def law(node, temperature):
        actions = [a.value for a in nested.action_space]
        if node.n == 0 or len(node.children) == 0:
            return {a: 1.0 / len(actions) for a in actions}, True
        root_n = math.sqrt(node.n)
        weights = [math.exp(child.n**temperature / root_n) for child in node.children]
        total = sum(weights)
        return {child.h.value: w / total for child, w in zip(node.children, weights)}, False

    def sample(history, deterministic=False, temperature=1.0):
        counter[0] += 1
        if (counter[0] - 1) % stride:
            return original(history, deterministic, temperature)
        node = nested.traverse(history)
        steps = tuple((a.value, o.value) for a, o in history.history if isinstance(a, _Action))
        if steps not in cache:
            found = exact(steps)
            cache[steps] = None if found is None else dict(found)
        target = cache[steps]
        bucket = "root" if len(steps) <= agent._root_steps else "deeper"
        if target is None:
            # The exact law gives this history probability 0: counted, not compared.
            agent._unsupported[bucket] = agent._unsupported.get(bucket, 0) + 1
            return original(history, deterministic, temperature)
        predicted, unvisited = law(node, temperature)
        tv = 0.5 * math.fsum(abs(predicted.get(a, 0.0) - target.get(a, 0.0)) for a in set(predicted) | set(target))
        visited = [child for child in node.children if child.n > 0]
        mismatch = False
        if visited:
            top_n = max(child.n for child in visited)
            top_v = max(child.v for child in visited)
            mismatch = not ({c.h for c in visited if c.n == top_n} & {c.h for c in visited if c.v == top_v})
        mass = math.fsum(predicted.get(a, 0.0) for a in target if target[a] > 0)
        n, tv_sum, mismatches, unvisited_n, mass_sum = agent._log.get(bucket, (0, 0.0, 0, 0, 0.0))
        agent._log[bucket] = (n + 1, tv_sum + tv, mismatches + mismatch, unvisited_n + unvisited, mass_sum + mass)
        return original(history, deterministic, temperature)

    nested.sample_action = sample


def _trees(tree):
    """``tree`` and every tree nested below it."""
    yield tree
    for nested in tree.nested_trees.values():
        yield from _trees(nested)
