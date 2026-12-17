"""The solver bank: one agent's registry of nested models and their policies.

Responsibilities
----------------
A real agent and every model nested in its belief share one bank:

- **Registry.** One solver per (agent, level), so a modeled opponent's policy is
  computed by the solver declared for that level.
- **Physical prior.** The domain's exact prior, shared by every nesting level.
- **Policy cache.** A modeled policy is a pure function of the modeled agent's
  belief, because search randomness is seeded from the bank seed and the
  belief's canonical digest. Cached results are immutable values, so cache
  eviction changes cost only, never behaviour.
- **Interactive filter.** The belief update (exact, compressed, sampled or smoothed), parameterised
  by ``policy`` so that nested opponents act by their own modeled policies.
- **Expected rewards.** E[R | b, a] over the full joint belief, used by the
  planner at every tree history and at its exact last step.

Separate real agents use separate banks, so one agent's private models never
leak into the other's.
"""

import bisect
import gc
import itertools
import math
from functools import lru_cache, partial

from ipomdp.belief import canonical
from ipomdp.belief.compressed_filter import CompressedInteractiveFilter
from ipomdp.belief.finite_belief import MentalModel
from ipomdp.belief.finite_filter import FiniteInteractiveFilter, checked_distribution
from ipomdp.belief.frame import AgentFrame
from ipomdp.belief.particle_filter import (
    IPF_SMOOTHING,
    ParticleInteractiveFilter,
    PublishedParticleFilter,
)
from ipomdp.planning.frontier_bounds import FrontierBounds
from ipomdp.planning.solver_types import SolverKey

FILTERS = {
    "compressed": CompressedInteractiveFilter,
    "sampled": ParticleInteractiveFilter,
    "smoothed": partial(ParticleInteractiveFilter, smoothing=IPF_SMOOTHING),
    "published": PublishedParticleFilter,
    "published-smoothed": partial(PublishedParticleFilter, smoothing=IPF_SMOOTHING),
}


class SolverBank:
    def __init__(
        self,
        seed,
        *,
        particles=None,
        particle_filter="compressed",
        search_particles=None,
        max_branches=100_000,
        compression="stratified",
        cache_size=4096,
    ):
        """``seed`` determines all randomness of this bank's models.

        Belief representation, at every nesting level: exact enumeration
        (``FiniteInteractiveFilter``) when ``particles`` is None; otherwise at
        most ``particles`` atoms, by exact updates compressed to N atoms
        (``particle_filter="compressed"``, the planner's default) or by the
        sampled interactive particle filter (``"sampled"``, the
        IPF + RTS baseline's belief), or by that filter with likelihood
        smoothing ε = ``IPF_SMOOTHING`` (``"smoothed"``, the baseline with the
        standard zero-likelihood repair), or by the filter exactly as Doshi and
        Gmytrasiewicz (2009) publish it (``"published"``, ``"published-smoothed"``:
        exact bottom level, enumerated observations of the other agent).

        ``search_particles`` bounds the beliefs a search works on, separately
        from the beliefs maintained between real steps: every search starts
        from its root belief compressed to that many atoms, and its in-tree
        updates use the compressed filter. With exact real updates this keeps
        the agent's own belief exact, which matters with deterministic sensors
        (a compressed real belief can lose the true world), while search cost
        stays bounded. Tree observations are generated from atoms of the
        compressed root, so they always have positive evidence there.

        ``compression`` selects how the compressed filter bounds supports: ``"stratified"`` (default) or
        ``"head-tail"`` (heaviest atoms exact, the loss recorded; THEORY.md, "Compression slack"); it is forwarded to both
        filters and needs ``particle_filter="compressed"`` or ``search_particles``.

        ``max_branches`` guards exact real updates (``FiniteInteractiveFilter``);
        it only ever raises, so raising it changes no completed update.

        ``cache_size`` bounds the stores of exact posteriors and of chance laws
        (entries; memory against CPU, never a result). A search that returns to
        more histories than that recomputes their beliefs.
        """
        if type(seed) is not int:
            raise TypeError("A solver bank needs an explicit integer seed")
        if particle_filter not in FILTERS:
            raise ValueError(f"particle_filter must be one of {sorted(FILTERS)}")
        self._solvers = {}
        self._physical_priors = {}
        self.seed = seed
        if compression != "stratified" and particle_filter != "compressed":
            raise ValueError("Head-tail compression needs the compressed filter")
        options = {} if compression == "stratified" else {"compression": compression}
        self.filter = (
            FILTERS[particle_filter](self.policy, particles, seed, **options)
            if particles is not None
            else FiniteInteractiveFilter(self.policy, cache_size=cache_size, max_branches=max_branches)
        )
        self.search_filter = (
            CompressedInteractiveFilter(self.policy, search_particles, seed, **options)
            if search_particles is not None
            else self.filter
        )
        self._cached_policy = lru_cache(maxsize=32768)(self._evaluate_policy)
        # Canonical order makes random.choices intervals independent of how an
        # equal belief was built; see ipomdp.belief.canonical.
        self.ordered_mass = lru_cache(maxsize=16384)(canonical.canonical_mass)
        self._cumulative_mass = lru_cache(maxsize=16384)(self._cumulative)
        self.expected_rewards = lru_cache(maxsize=65536)(self._expected_rewards)
        self.continuation_law = lru_cache(maxsize=cache_size)(self._continuation_law)
        self._frontier_bounds, self._observation_orders = {}, {}
        # Groundedness in bi-level soundness (THEORY.md): the levels at which some modeled solve ended unresolved so far, the
        # levels among them that modeled solutions are charged for (``charge_unresolved``), and the levels of the solutions
        # that read those charges.
        self.unresolved_levels = set()
        self.charged_levels = frozenset()
        self._charge_readers = set()
        self._modeled_searches, self._modeled_solves = {}, 0

    # ------------------------------------------------------------------ #
    # Physical prior
    # ------------------------------------------------------------------ #

    def search_model(self, model):
        """The model a search starts from: ``model``, compressed for the search filter."""
        if self.search_filter is self.filter:
            return model
        return MentalModel(model.frame, self.search_filter.compress(model.belief))

    def draw(self, belief, rng):
        """One interactive state drawn from ``belief`` (canonical order, cached cumulative mass)."""
        atoms, cumulative = self._cumulative_mass(belief)
        return atoms[bisect.bisect_right(cumulative, rng.random() * cumulative[-1])]

    def _cumulative(self, belief):
        atoms, weights = zip(*self.ordered_mass(belief))
        return atoms, tuple(itertools.accumulate(weights))

    def physical_prior(self, physics):
        """The domain's exact prior, shared by every nesting level of this bank.

        Every model of a domain uses the same unconditional prior, so a nested
        model never rules out an observation merely because its prior differs;
        the prior never conditions on the true state.
        """
        key = canonical.digest(canonical.physics_identity(physics))
        if key not in self._physical_priors:
            self._physical_priors[key] = physics.initial_distribution()
        return self._physical_priors[key]

    # ------------------------------------------------------------------ #
    # Registry
    # ------------------------------------------------------------------ #

    def register_solver(self, key, solver):
        if key in self._solvers:
            raise ValueError(f"Solver already registered: {key}")
        self._solvers[key] = solver

    def replace_solver(self, key, solver):
        """Swap a registered solver before any policy has been computed (cached policies would go stale)."""
        if key not in self._solvers:
            raise KeyError(f"No solver registered: {key}")
        if self._cached_policy.cache_info().currsize:
            raise ValueError("Cannot replace a solver after policies were cached")
        self._solvers[key] = solver

    def has_solver(self, key):
        return key in self._solvers

    def get_solver(self, key):
        return self._solvers[key]

    def get_solver_for_frame(self, frame):
        solver = self.get_solver(SolverKey(frame.agent_id, frame.level))
        if frame.level and solver.pomdp_model is not frame.pomdp_model:
            raise ValueError("Frame physics differs from the registered solver")
        return solver

    # ------------------------------------------------------------------ #
    # Policies and integrals
    # ------------------------------------------------------------------ #

    def stream_seed(self, *labels):
        """Seed for a named random stream of this bank (for example an agent's actions)."""
        return canonical.digest([self.seed, *map(canonical.stable_value, labels)])

    def search_seed(self, model, settings):
        """Search randomness for one solve: equal problems get equal seeds."""
        return canonical.digest(
            [
                self.seed,
                canonical.stable_value(model.frame.agent_id),
                model.frame.level,
                canonical.belief_digest(model.belief),
                canonical.stable_value(settings),
            ]
        )

    def policy(self, model):
        """The modeled policy of an intentional mental model (cached, immutable)."""
        return dict(self._cached_policy(model)[0])

    def predicted_action(self, belief):
        """{str(action): probability} of the opponent's next action, as the holder of ``belief`` predicts it.

        sum over (s, m_j) of b(s, m_j) pi_j(a_j | m_j), with the same modeled policies the agent
        plans against. Compared with the opponent's actual action along the realized path, it
        measures whether predictions merge with play, the subjective-equilibrium criterion
        (Kalai & Lehrer 1993; Doshi & Gmytrasiewicz 2006). It lives here because it is a function
        of a belief and of this bank's models only: the episode loop records it and the exact
        replay recomputes it, and neither should import the other for it.
        """
        predicted = {}
        for atom, mass in belief.mass:
            for action, probability in self.filter.action_distribution(atom.opponent):
                predicted[str(action)] = predicted.get(str(action), 0.0) + mass * probability
        return predicted

    def policy_status(self, model):
        """(resolved, delta_hat) of the modeled solve at ``model`` (bi-level soundness, THEORY.md).

        Resolved solves predict the exact law; delta_hat bounds the total
        variation between the predicted and the exact law, when grounded.
        """
        _, resolved, delta = self._cached_policy(model)
        return resolved, delta

    def deviation(self, model):
        """delta_hat of an opponent model if it is grounded, else 1 (bi-level soundness, THEORY.md).

        Level 0 is known exactly (0). A model at level L is grounded when no
        level below L is charged, since its belief was formed with the laws of
        those levels (conservative: tracked per level).
        """
        if model.frame.level == 0:
            return 0.0
        _, delta = self.policy_status(model)
        return delta if self.grounded_level(model.frame.level) else 1.0

    def grounded_level(self, level):
        """True when no level below ``level`` is charged as unresolved."""
        return all(charged >= level for charged in self.charged_levels)

    def charge_unresolved(self):
        """Charge every level found unresolved; True if modeled solutions in use were computed without that charge.

        Whether a level has an unresolved solve is known only after the solves have run, and a solution above it
        depends on it (``deviation``). The charged levels are therefore fixed while a decision is computed, and a
        decision that finds a new unresolved level below a solution it used is computed again with that level
        charged (``charged``): a modeled solution then depends on its model and on the charged
        levels, never on the order of the queries. The solutions computed without the charge are dropped here.
        At level 2 nothing is ever repeated: a level-1 model faces level 0, whose law is exact.
        """
        new = self.unresolved_levels - self.charged_levels
        self.charged_levels = frozenset(self.unresolved_levels)
        if not any(reader > level for level in new for reader in self._charge_readers):
            return False
        self.clear_caches()
        return True

    def charged(self, compute):
        """``compute()``, repeated until every modeled solution it used was computed with every needed charge."""
        while True:
            result = compute()
            if not self.charge_unresolved():
                return result

    def count_search(self, level, reason, simulations, budget):
        """Count one modeled search that ran, by its level and by why it ended (``IPOMCPPlanner._stop_reason``)."""
        row = self._modeled_searches.setdefault((level, reason), dict(searches=0, simulations=0, largest=0, at_budget=0))
        row["searches"] += 1
        row["simulations"] += simulations
        row["largest"] = max(row["largest"], simulations)
        row["at_budget"] += simulations == budget

    def take_searches(self):
        """The modeled solutions since the last call. ``modeled``: the searches that ended, by level and reason: how many, their
        simulations (all, the largest) and how many used the whole budget. ``solves``: the solutions begun, counted apart;
        an error inside a search leaves it out of ``modeled`` alone."""
        counted, solves = self._modeled_searches, self._modeled_solves
        self._modeled_searches, self._modeled_solves = {}, 0
        return dict(modeled=[dict(level=level, reason=reason, **row) for (level, reason), row in sorted(counted.items())], solves=solves)

    def _evaluate_policy(self, model):
        """(policy items, resolved, delta_hat), cached together so eviction cannot separate them."""
        self._modeled_solves += 1
        solver = self.get_solver_for_frame(model.frame)
        solution = getattr(solver, "modeled_solution", None)
        if solution is None:
            policy = solver.policy_for(model, modeled=True)
            # Exact solvers play the exact law; any other solver claims nothing.
            resolved, delta = (True, 0.0) if getattr(solver, "exact_policies", False) else (False, 1.0)
        else:
            policy, resolved, delta = solution(model)
        if getattr(solver, "reads_charges", False):
            self._charge_readers.add(model.frame.level)
        if not resolved:
            self.unresolved_levels.add(model.frame.level)
        return tuple(policy.items()), resolved, delta

    def _expected_rewards(self, model):
        """E[R | b, a] for every action, integrated over the full joint belief.

        Sums over physical states, opponent models, the opponents' modeled
        action distributions and finite transitions. The planner uses it at
        every tree history in place of the sampled immediate reward: action
        selection never inspects the sampled hidden state, so the expected
        backup target is unchanged while the variance of rare penalties
        disappears. At the last decision these are the complete action values.
        """
        frame, physics = model.frame, model.frame.pomdp_model
        all_actions = physics.get_all_actions(frame.agent_id)
        terms = {a: [] for a in all_actions}
        for atom, mass in model.belief.mass:
            if physics.is_terminal(atom.state):
                continue
            other_id = atom.opponent.frame.agent_id
            for other_action, probability in self.filter.action_distribution(atom.opponent):
                for action in all_actions:
                    joint = {frame.agent_id: action, other_id: other_action}
                    for following, transition_mass in checked_distribution(
                        physics.transition_distribution(atom.state, joint), "Transition"
                    ):
                        terms[action].append(
                            mass
                            * probability
                            * transition_mass
                            * physics.get_reward(atom.state, joint, following, frame.agent_id)
                        )
        return tuple((action, math.fsum(terms[action])) for action in all_actions)

    def _continuation_law(self, model, action):
        """((o, P(o, alive | b, a)), ...) for every own observation of positive probability.

        The agent's own observation marginal after acting, restricted to
        nonterminal successors: the masses sum to the probability that the
        episode continues, and terminal mass is left out rather than
        renormalized away. It is the chance law that post-search scoring
        (``planning.chance_scoring``) integrates in place of the empirical
        observation counts. The opponents' private observations and updates
        are not enumerated, because the agent's own observation does not
        depend on them. The pairs come in the order of the domain's
        ``get_all_observations``: search takes the first of equally urgent
        branches, and two equal beliefs may list their atoms differently.
        """
        frame, physics = model.frame, model.frame.pomdp_model
        order = self._observation_order(physics, frame.agent_id)
        terms = {}
        for atom, mass in model.belief.mass:
            if physics.is_terminal(atom.state):
                continue
            other_id = atom.opponent.frame.agent_id
            for other_action, probability in self.filter.action_distribution(atom.opponent):
                joint = {frame.agent_id: action, other_id: other_action}
                for following, transition_mass in checked_distribution(
                    physics.transition_distribution(atom.state, joint), "Transition"
                ):
                    if physics.is_terminal(following):
                        continue
                    for observation, likelihood in checked_distribution(
                        physics.observation_distribution(following, joint, frame.agent_id),
                        "Observation",
                    ):
                        terms.setdefault(observation, []).append(
                            mass * probability * transition_mass * likelihood
                        )
        law = ((o, math.fsum(terms[o])) for o in sorted(terms, key=order.__getitem__))
        return tuple((o, p) for o, p in law if p > 0)

    def _observation_order(self, physics, agent_id):
        """{observation: position} in the domain's own list, built once per (physics, agent)."""
        key = (physics, agent_id)
        if key not in self._observation_orders:
            self._observation_orders[key] = {o: k for k, o in enumerate(physics.get_all_observations(agent_id))}
        return self._observation_orders[key]

    def frontier_bounds(self, model, gamma, depth, level0_law=False):
        """The shared ``FrontierBounds`` of ``model``'s agent (``planning.frontier_bounds``).

        One instance per (physics, agent, opponent, gamma, depth, ``level0_law``), so real
        decisions and modeled solves of the same agent share the state tables.
        ``level0_law``: average over the law of a level-0 opponent instead of bounding it.
        """
        physics, agent_id = model.frame.pomdp_model, model.frame.agent_id
        others = {atom.opponent.frame.agent_id for atom, _ in model.belief.mass}
        if len(others) != 1:
            raise ValueError("Frontier bounds need exactly one opponent agent")
        other_id = others.pop()
        key = (physics, agent_id, other_id, gamma, depth, level0_law)
        bounds = self._frontier_bounds.get(key)
        if bounds is None:
            law = None
            if level0_law:
                law = self.filter.action_distribution(MentalModel(AgentFrame(other_id, 0, physics)))
            bounds = FrontierBounds(physics, agent_id, other_id, gamma, depth, level0=law)
            self._frontier_bounds[key] = bounds
        return bounds

    def clear_caches(self):
        """Drop cached policies, posteriors and integrals (memory only, never results)."""
        self._cached_policy.cache_clear()
        # unresolved_levels is kept: forgetting an unresolved solve would be unsound.
        self.filter.clear_caches()
        self.search_filter.clear_caches()
        self.ordered_mass.cache_clear()
        self._cumulative_mass.cache_clear()
        canonical.belief_digest.cache_clear()
        self.expected_rewards.cache_clear()
        self.continuation_law.cache_clear()
        for bounds in self._frontier_bounds.values():
            bounds.clear_caches()
        gc.collect()

    def forget(self):
        """Drop everything computed so far: every store, the state tables of the bounds, and the values of exact solvers.

        What is left is what a decision starts from: the domain with its kernels, its prior and the order of its
        observations; the agents' beliefs; and the levels known to be unresolved, on which those beliefs may rest.
        Results never change; the next decision pays for all of its work.
        """
        for bounds in self._frontier_bounds.values():
            bounds.clear_tables()
        for solver in self._solvers.values():
            if hasattr(solver, "clear_caches"):
                solver.clear_caches()
        self.clear_caches()
