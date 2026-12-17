"""I-POMCP: root-sampling Monte Carlo tree search over interactive beliefs.

Algorithm (one decision)
------------------------
The agent's belief b is a finite joint distribution over physical states and
complete opponent models (``belief.finite_belief``). For each of N simulations:

1. Descend the tree of the agent's private histories. At history h with
   remaining horizon H, choose an action by horizon-bounded UCB
   (``exploration.HorizonBoundUCB``), draw an interactive state (s, m_j) from
   the agent's posterior b_h at h, then simulate one joint step: the opponent
   acts by its own modeled policy at m_j, the state transitions, both agents
   observe, and the opponent's private model advances by its own subjective
   update (``generative_model``).
3. At a new child, estimate its value by one rollout with the domain's
   information-respecting rollout policy.
4. Back up with the empirical chance-weighted Bellman operator
   (``node.POMCPNode.bellman_backup``).

After the simulations, the finished tree is rescored bottom-up with the exact
chance law P(o, alive | b_h, a) in place of the sampled observation frequencies
(``chance_scoring``). The rescored values decide; the search values are kept
beside them for diagnostics. Real decisions and modeled opponents use the same
rule, so an opponent is predicted to act as the planner itself would.

Two quantities are integrated exactly instead of sampled, because doing so was
what made the estimator converge against exact references:

- Immediate reward at every tree history: E[R | b_h, a], where b_h is the
  agent's exact posterior at private history h. The planner carries b_h down
  the tree with the same belief update used for real observations. b_h never
  receives the sampled hidden state or the opponent's actual action, so the
  integration adds no information the agent does not have.
- The last decision (H = 1): Q_1(b_h, a) = E[R | b_h, a], maximized after
  integrating, which is the exact finite-horizon boundary condition.

Sampling each step's state from b_h rather than carrying one root particle
down the tree has the same distribution when b_h is exact (given the history,
the carried particle is distributed as b_h). With bounded beliefs it is what
keeps the tree consistent: a carried particle can sit on an atom that
compression dropped from b_h, and under deterministic sensors its observation
then has zero probability under b_h. Drawing from b_h makes the sampled
observation distribution exactly P(o | b_h, a), the one the Bellman backup
integrates, so every tree observation has positive evidence.

Continuations below the root are still sampled. Search is therefore an
estimator of the exact finite-horizon I-POMDP value relative to the supplied
belief and the opponents' modeled policies; it is not an exact solver.

Reproducibility
---------------
Each solve draws from its own ``random.Random`` seeded by (bank seed, agent,
level, canonical belief digest, configuration). Equal problems therefore
receive equal searches regardless of query order, which makes modeled opponent
policies pure functions of their beliefs. Real actions are sampled from a
separate stream owned by the planner. Nothing touches the global ``random``.
"""

import math
import random
import time
from dataclasses import asdict

from ipomdp.belief.finite_belief import MentalModel
from ipomdp.belief.finite_filter import FiniteInteractiveFilter
from ipomdp.belief.frame import AgentFrame
from ipomdp.planning.chance_scoring import deviation_bound, exact_two_step, score_tree, tighten
from ipomdp.planning.config import SCORING_FIELDS, PlannerConfig
from ipomdp.planning.exploration import PUCT_TEMPERATURE, SELECTORS
from ipomdp.planning.generative_model import InteractiveGenerativeModel
from ipomdp.planning.node import CertifiedState, POMCPNode
from ipomdp.planning.planner import Planner
from ipomdp.planning.policy import (
    TIE_TOLERANCE,
    decision_policy,
    plausible_policy,
    plausible_sets,
    rounding_allowance,
    sample_policy,
    scored_policy,
)


class IPOMCPPlanner(Planner):
    def __init__(self, solver_key, pomdp_model, solver_bank, config: PlannerConfig):
        self.key, self.pomdp_model, self.solver_bank = solver_key, pomdp_model, solver_bank
        self.config = config
        self.actions = list(pomdp_model.get_all_actions(solver_key.agent_id))
        self.exploration = SELECTORS[config.selection].for_agent(
            pomdp_model, solver_key.agent_id, config.exploration
        )
        self._frontier_bounds = None
        # What rounding can explain: between two actions in a set test, and, with exact beliefs, between
        # two intervals of one value (chance_scoring.tighten; compressed beliefs can differ by more).
        self._rounding = rounding_allowance(
            pomdp_model.reward_bounds(solver_key.agent_id), config.gamma, config.depth
        )
        exact_beliefs = type(solver_bank.search_filter) is FiniteInteractiveFilter
        self._gap = self._rounding if exact_beliefs else math.inf
        # One absolute tolerance per search under a gap-directed outcome rule (_tolerance); None otherwise.
        self._epsilon = None
        if config.outcome != "sample":
            self._epsilon = 1e-9 * self.exploration.return_width(config.depth, config.gamma)
        self.gen_model = InteractiveGenerativeModel(solver_bank)
        # Stream for sampling this agent's real actions from its greedy policy.
        self.rng = random.Random(solver_bank.stream_seed("actions", str(solver_key)))
        self.root = POMCPNode()
        # Last real decision: search Q, and the rescored values it was taken on.
        self.search_values = {}
        self.recommendation_values = {}
        self.scores = None
        # Whether its certified intervals settled the decision (policy.decision_policy).
        self.settled = None
        # (simulations, reason) of every search of a real decision since the last take_searches().
        self._root_searches = []
        self.belief = None
        self.initial_belief = None

    @property
    def reads_charges(self):
        """True when this planner's modeled solutions depend on the charged levels (``SolverBank.charge_unresolved``)."""
        return self.config.modeled_resolution is not None

    # ------------------------------------------------------------------ #
    # Beliefs
    # ------------------------------------------------------------------ #

    def set_initial_belief(self, belief):
        self.model(belief)  # validates nesting
        self.belief = self.initial_belief = belief

    def model(self, belief=None):
        frame = AgentFrame(self.key.agent_id, self.key.level, self.pomdp_model)
        return MentalModel(frame, self.belief if belief is None else belief)

    def update_root(self, action, observation):
        """Condition a continuing episode on the agent's own action and observation.

        The bank's caches are kept. Modeled policies and belief updates are pure
        functions of their arguments, so results computed at earlier steps stay
        valid; nested models whose beliefs recur (common after resets) are not
        solved again. Measured on L3 Tiger with 64 particles, this cut CPU per
        decision by about a quarter with identical decisions. Memory is bounded
        by the caches' LRU sizes.
        """
        self.belief = self.solver_bank.charged(
            lambda: self.solver_bank.filter.update(self.model(), action, observation, terminal=False)
        ).belief
        self.root = POMCPNode()
        self.search_values = {}
        self.recommendation_values = {}
        self.scores = self.settled = None

    # ------------------------------------------------------------------ #
    # Decisions
    # ------------------------------------------------------------------ #

    def get_action(self, belief=None):
        return sample_policy(self.policy_for(self.model(belief)), self.rng)

    def policy_for(self, model, modeled=False):
        """The decision at ``model``'s belief (``policy.decision_policy``); ``modeled``: the policy of ``modeled_solution``."""
        if modeled:
            return self.modeled_solution(model)[0]
        if any(self.pomdp_model.is_terminal(atom.state) for atom, _ in model.belief.mass):
            raise ValueError("Condition on public continuation before requesting a policy")

        def search():
            node, scores = self._search(model, self.config.simulations, bounds=True)
            self._count_root(node, scores)
            return node, scores

        node, scores = self.solver_bank.charged(search)
        self.root = node
        self.search_values = dict(node.action_values)
        self.recommendation_values = dict(scores.values)
        self.scores = scores
        policy, self.settled = decision_policy(scores)
        return policy

    def modeled_solution(self, model):
        """(policy, resolved, delta_hat) of this planner as a modeled agent at ``model`` (bi-level soundness, THEORY.md).

        Without ``modeled_resolution``: the greedy policy of a flat search of
        the cap. With it: one tree grown until its widened intervals resolve
        (``_resolved_search``); the prediction is uniform over the plausible
        actions (``"plausible"``) or the greedy policy (``"argmax"``). A greedy
        policy counts as resolved only if intervals settle the optimal actions
        and it plays all of them; a flat search without intervals needs exact
        scores for that.
        """
        if any(self.pomdp_model.is_terminal(atom.state) for atom, _ in model.belief.mass):
            raise ValueError("Condition on public continuation before requesting a policy")
        rule = self.config.modeled_resolution
        if rule is not None:
            scores, plausible, resolved, delta = self._resolved_search(model, rule)
            if self.config.modeled_prediction == "plausible":
                return plausible, resolved, delta
        else:
            _, scores = self._search(model, self.config.modeled_simulations)
            bounds, resolved = scores.bounds, False
            if bounds is None and scores.exact:
                bounds = {a: (value, value) for a, value in scores.values.items()}
            if bounds is not None:
                plausible, resolved, _ = plausible_policy(bounds, rounding=self._rounding)
        policy = scored_policy(scores)
        exact_law = resolved and set(policy) == set(plausible)
        return policy, exact_law, 0.0 if exact_law else 1.0

    def _resolved_search(self, model, rule):
        """(scores, plausible law, resolved, delta_hat) of one tree grown by ``rule`` (``stopping.ModeledResolution``).

        The tree is seeded as the flat search of the cap, so a solve that
        never resolves returns that search's scores. Intervals are widened by
        the deviation bound before the sets are formed.
        """
        cap, config = self.config.modeled_simulations, self.config
        tree = self._tree(model, cap)
        width = self.exploration.return_width(config.depth, config.gamma)
        for simulations in rule.checkpoints(cap):
            scores = tree.grow(simulations, bounds=True)
            deviation = deviation_bound(
                tree.root, tree.model, config.depth, self.solver_bank, self._history_successor,
                config.gamma,
            )
            widened = {
                a: (scores.bounds[a][0] - deviation[a], scores.bounds[a][1] + deviation[a])
                for a in self.actions
            }
            plausible, resolved, delta = plausible_policy(widened, rule.tie, self._rounding)
            m_lo = max(lo for lo, _ in widened.values())
            m_hi = max(hi for _, hi in widened.values())
            narrow = rule.rel_width > 0 and (m_hi - m_lo) / width <= rule.rel_width
            if resolved or narrow or simulations == cap:
                reason = self._stop_reason(tree.root, cap, resolved, scores.bounds, widened, rule.tie)
                self.solver_bank.count_search(self.key.level, reason, tree.root.visit_count, cap)
                return scores, plausible, resolved, delta

    def anytime_scores(self, model, checkpoints):
        """Certified chance scores of the root search at each checkpoint, one tree grown through them.

        The tree is seeded as the flat search of ``config.simulations``, so the
        stage at that budget equals ``policy_for``'s scores; earlier stages are
        its prefixes. Returns [(simulations, scores, cpu_seconds, work)], CPU
        cumulative; ``work`` counts the simulations actually run (certified
        search stops once the root is resolved), the root actions pruned, and
        the belief updates and nested policy solves computed since the search
        started (cache misses). If the search has to be repeated because a
        modeled level turned out unresolved (``SolverBank.charged``), the rows
        are those of the last tree, at every stage with the levels charged that
        the whole ladder found unresolved. ``sims_run`` counts that tree's
        simulations; ``sims_total``, the CPU and the other counts include the
        searches that were given up.
        """
        if max(checkpoints) != self.config.simulations:
            raise ValueError("The last checkpoint must be the configured budget")
        bank = self.solver_bank

        def misses():
            return bank.search_filter.advance.cache_info().misses, bank._cached_policy.cache_info().misses

        started, (updates0, solves0), given_up = time.process_time(), misses(), 0

        def stages():
            nonlocal updates0, solves0, given_up
            tree, rows = self._tree(model, self.config.simulations), []
            for simulations in sorted(checkpoints):
                scores = tree.grow(simulations, bounds=True)
                cpu = time.process_time() - started
                cert = tree.root.cert
                updates, solves = misses()
                work = dict(
                    sims_run=tree.simulations_run,
                    sims_total=given_up + tree.simulations_run,
                    pruned_root=sorted(map(str, cert.pruned)) if cert is not None else [],
                    updates=updates - updates0,
                    nested_solves=solves - solves0,
                )
                rows.append((simulations, scores, cpu, work))
            self._count_root(tree.root, scores)
            # A repeat starts from cleared caches, whose counters start again at 0.
            updates0, solves0 = updates0 - updates, solves0 - solves
            given_up += tree.simulations_run
            return rows

        return bank.charged(stages)

    def take_searches(self):
        """Why the searches since the last call ended: ``root``, [simulations, reason] of every search of a real decision
        (more than one when a level was charged meanwhile), and the counts of ``SolverBank.take_searches``."""
        root, self._root_searches = self._root_searches, []
        return dict(root=[list(search) for search in root], **self.solver_bank.take_searches())

    def _count_root(self, node, scores):
        _, settled = decision_policy(scores)
        reason = self._stop_reason(node, self.config.simulations, settled, scores.bounds, scores.bounds)
        self._root_searches.append((node.visit_count, reason))

    def _stop_reason(self, node, budget, settled, bounds, widened, tie=TIE_TOLERANCE):
        """Why the search with root ``node`` ended (THEORY.md, "Why a search ended"): the first label that applies.

        ``bounds`` are its scored intervals and ``widened`` the same with the deviation bound. ``"settled"``: the certain
        and the plausible set agree. Work is left: ``"budget"`` if every simulation was used, ``"width"`` if the caller
        asked for a narrow interval only. The search ended by itself and the sets differ: ``"rounding"`` if they agree
        without the rounding allowance, ``"inherited"`` if they agree without the deviation bound as well, ``"closed"``
        if the closing tolerance leaves a tie open.
        """
        if settled:
            return "settled"
        if not self._resolved(node):
            return "budget" if node.visit_count == budget else "width"
        for reason, intervals in (("rounding", widened), ("inherited", bounds)):
            certain, plausible = plausible_sets({a: (min(ends), max(ends)) for a, ends in intervals.items()}, tie)
            if certain == plausible:
                return reason
        return "closed"

    # ------------------------------------------------------------------ #
    # Search
    # ------------------------------------------------------------------ #

    def _search(self, model, simulations, bounds=False):
        """One seeded search of ``simulations`` from ``model``; returns (tree, scores).

        ``bounds`` adds certified intervals to the scores (``chance_scoring``);
        real decisions request them, modeled solves do not need them.
        """
        tree = self._tree(model, simulations)
        return tree.root, tree.grow(simulations, bounds)

    def _tree(self, model, simulations):
        """An empty search tree at ``model``, seeded as a search of ``simulations``.

        The seed keys on ``seed_config``'s view of the configuration, so a tree
        grown in stages (a resolution's, an anytime ladder's) is a prefix of the
        flat search of its cap.
        """
        config = seed_config(self.config)
        settings = {"planner": "I-POMCP", "config": config, "simulations": simulations}
        model = self.solver_bank.search_model(model)
        return _GrowingSearch(
            self, model, random.Random(self.solver_bank.search_seed(model, settings))
        )

    def _simulate(self, node, depth, memory, history_model, rng):
        """One descent; returns the sampled-continuation Q estimate at ``node``."""
        remaining = self.config.depth - depth
        if remaining == 1:
            # Boundary history: solved by integration, not by sampled visits, so
            # it stores values without inventing per-action simulation counts.
            if not node.action_values:
                node.action_values.update(self._leaf_values(history_model))
            node.visit_count += 1
            return max(node.action_values.values())
        action = self.exploration.select_action(
            node, self.actions, remaining, self.config.gamma, rng
        )
        particle = self.solver_bank.draw(history_model.belief, rng)
        following, joint, _, terminal = self.gen_model.tree_step(
            particle, action, self.key.agent_id, self.pomdp_model, rng
        )
        if terminal:
            continuation = 0.0
        else:
            observation = self.pomdp_model.sample_observation(
                following.state, joint, self.key.agent_id, rng
            )
            next_memory = self.pomdp_model.update_rollout_memory(
                memory, action, observation, self.key.agent_id
            )
            next_model = self._history_successor(history_model, action, observation)
            child = node.get_child(action, observation)
            if child is None:
                child = node.create_child(action, observation)
                continuation = self._rollout(depth + 1, next_memory, next_model, rng)
                child.rollout_value = continuation
            else:
                continuation = self._simulate(child, depth + 1, next_memory, next_model, rng)
            counts = node.continuation_counts.setdefault(action, {})
            counts[observation] = counts.get(observation, 0) + 1
        immediate = dict(self.solver_bank.expected_rewards(history_model))[action]
        node.action_counts[action] = node.action_counts.get(action, 0) + 1
        q = node.bellman_backup(action, immediate, self.config.gamma)
        node.visit_count += 1
        return q

    def _rollout(self, depth, memory, history_model, rng):
        """Sampled return of the domain rollout policy, with the exact last step.

        Rollout rewards stay sampled: integrating them would require the exact
        posterior at every rollout history, which is the cost the tree already
        pays. Opponent private models still advance at every rollout step,
        because freezing them would change the opponent's dynamics.
        """
        if self.config.depth - depth == 1:
            return max(self._leaf_values(history_model).values())
        action = self.pomdp_model.rollout_action(self.key.agent_id, memory, rng)
        particle = self.solver_bank.draw(history_model.belief, rng)
        following, joint, reward, terminal = self.gen_model.tree_step(
            particle, action, self.key.agent_id, self.pomdp_model, rng
        )
        if terminal:
            return reward
        observation = self.pomdp_model.sample_observation(
            following.state, joint, self.key.agent_id, rng
        )
        next_memory = self.pomdp_model.update_rollout_memory(
            memory, action, observation, self.key.agent_id
        )
        next_model = self._history_successor(history_model, action, observation)
        return reward + self.config.gamma * self._rollout(depth + 1, next_memory, next_model, rng)

    # ------------------------------------------------------------------ #
    # Certified search (THEORY.md, "Certified search"; off unless a certified field is set)
    # ------------------------------------------------------------------ #

    def _bounds_for(self, model):
        """This agent's shared ``FrontierBounds`` (one table per agent, physics and horizon)."""
        if self._frontier_bounds is None:
            self._frontier_bounds = self.solver_bank.frontier_bounds(
                model, self.config.gamma, self.config.depth, level0_law=self.config.level0_law
            )
        return self._frontier_bounds

    def _simulate_certified(self, node, depth, memory, history_model, rng):
        """One descent of certified search; returns the backed-up Q estimate at ``node``.

        Every history keeps bounds on its value from its own belief (expanded)
        or from its parent's (frontier). Frontiers are valued by a point of
        their bound interval (``leaf_eval="bound"``) or by a rollout clipped
        into it; histories with two steps to go are solved exactly
        (``exact_tail``); bounds are recomputed bottom-up along the descent and
        only tighten; actions whose upper bound falls below the history's
        lower bound are never selected again (``prune``).
        """
        config = self.config
        remaining = config.depth - depth
        if node.cert is None or not node.cert.expanded:
            self._expand(node, history_model, remaining)
        cert = node.cert
        # Below the root only the value matters, so a solved history stops. At the root the decision
        # does: an action tied at the upper bound with a loose lower bound keeps it unresolved although
        # the value is exact, so search continues until the plausible and certain sets agree.
        if cert.solved and (depth > 0 or self._resolved(node)):
            node.visit_count += 1
            return cert.lo
        live = [action for action in self.actions if action not in cert.pruned]
        if config.outcome != "sample":
            return self._directed_step(node, depth, memory, history_model, rng, live)
        action = self.exploration.select_action(node, live, remaining, config.gamma, rng)
        particle = self.solver_bank.draw(history_model.belief, rng)
        following, joint, _, terminal = self.gen_model.tree_step(
            particle, action, self.key.agent_id, self.pomdp_model, rng, advance_opponent=False
        )
        if terminal:
            continuation = 0.0
        else:
            observation = self.pomdp_model.sample_observation(
                following.state, joint, self.key.agent_id, rng
            )
            next_memory = self.pomdp_model.update_rollout_memory(
                memory, action, observation, self.key.agent_id
            )
            child = node.get_child(action, observation)
            if child is None:
                child = node.create_child(action, observation)
                probability = cert.law[action][observation]
                child.cert = CertifiedState(
                    cert.branch_lo[action][observation] / probability,
                    cert.branch_hi[action][observation] / probability,
                )
                if config.leaf_eval == "bound":
                    if not config.lazy_expansion:
                        next_model = self._history_successor(history_model, action, observation)
                        self._expand(child, next_model, remaining - 1)
                    continuation = child.cert.lo
                else:
                    next_model = self._history_successor(history_model, action, observation)
                    continuation = self._rollout(depth + 1, next_memory, next_model, rng)
                    continuation = min(max(continuation, child.cert.lo), child.cert.hi)
                child.cert.estimate = continuation
                child.rollout_value = continuation
            else:
                next_model = self._history_successor(history_model, action, observation)
                continuation = self._simulate_certified(
                    child, depth + 1, next_memory, next_model, rng
                )
            counts = node.continuation_counts.setdefault(action, {})
            counts[observation] = counts.get(observation, 0) + 1
        immediate = dict(self.solver_bank.expected_rewards(history_model))[action]
        node.action_counts[action] = node.action_counts.get(action, 0) + 1
        node.bellman_backup(action, immediate, config.gamma)
        node.visit_count += 1
        self._refresh(node, history_model, action)
        return node.action_values[action]

    def _directed_step(self, node, depth, memory, history_model, rng, live):
        """The rest of one descent under a gap-directed outcome rule (``config.outcome``).

        The next observation is the open branch of the selected action with the
        largest probability-weighted gap between its bounds (``"gap"``).
        The first history on the path that is not yet expanded is expanded and
        the descent ends, so a simulation expands at most one history and the
        next one chooses again from the root with the new bounds. The action
        value kept at each history is the expectation over every branch under
        its exact probability (a branch without a history counts at the lower
        end of its interval), since visit counts no longer follow the chance
        law.
        """
        config, cert = self.config, node.cert
        remaining = config.depth - depth
        action = self._directed_action(cert, live, depth)
        weights = {}
        for observation, probability in cert.law[action].items():
            child = node.get_child(action, observation)
            if child is None:
                gap = cert.branch_hi[action][observation] - cert.branch_lo[action][observation]
            elif child.cert.solved:
                continue
            else:
                gap = probability * (child.cert.hi - child.cert.lo)
            if gap > 0.0:
                weights[observation] = gap
        if weights:
            observation = max(weights, key=weights.get)
            child = node.get_child(action, observation)
            if child is None:
                child = node.create_child(action, observation)
                probability = cert.law[action][observation]
                child.cert = CertifiedState(
                    cert.branch_lo[action][observation] / probability,
                    cert.branch_hi[action][observation] / probability,
                )
            next_model = self._history_successor(history_model, action, observation)
            if not child.cert.expanded:
                self._expand(child, next_model, remaining - 1)
                child.visit_count += 1
                child.cert.estimate = child.rollout_value = child.cert.lo
            else:
                next_memory = self.pomdp_model.update_rollout_memory(
                    memory, action, observation, self.key.agent_id
                )
                self._simulate_certified(child, depth + 1, next_memory, next_model, rng)
            counts = node.continuation_counts.setdefault(action, {})
            counts[observation] = counts.get(observation, 0) + 1
        node.action_counts[action] = node.action_counts.get(action, 0) + 1
        node.visit_count += 1
        terms = []
        for observation, probability in cert.law[action].items():
            child = node.get_child(action, observation)
            if child is None:
                terms.append(cert.branch_lo[action][observation])
            else:
                terms.append(probability * child.value_estimate())
        reward = dict(self.solver_bank.expected_rewards(history_model))[action]
        node.action_values[action] = reward + config.gamma * math.fsum(terms)
        self._refresh(node, history_model, action)
        return node.action_values[action]

    def _tolerance(self, x):
        """How far apart two bounds may be and still count as equal.

        The sampled outcome rule keeps the outward rounding slack relative to
        the value at hand. The gap-directed rule uses one absolute tolerance
        per search, 1e-9 times the return range of the planning horizon, so
        that a history whose children are all closed is closed itself whatever
        the magnitudes of their values (a relative slack does not compose).
        """
        return _slack(x) if self._epsilon is None else self._epsilon

    def _directed_action(self, cert, live, depth):
        """The action a gap-directed descent refines: the largest upper bound, widest interval first.

        At the root the choice is among the actions that may still be optimal
        and whose own interval is open (``root_rule="open"``): while the
        decision is unresolved such an action exists, and refining any other
        cannot resolve it. Ties are broken by interval width, then by the order
        of the actions.
        """
        def width(action):
            return cert.q_hi[action] - cert.q_lo[action]

        candidates = live
        if depth == 0:
            # Pruning under a gap rule removes only actions that are not plausible (_prune), so the
            # plausible actions are all unpruned; the set is formed from the stop test's own sets.
            _, plausible = plausible_sets(
                {a: (cert.q_lo[a], cert.q_hi[a]) for a in self.actions}, rounding=self._rounding
            )
            contenders = [a for a in self.actions if a in plausible]
            unsettled = [a for a in contenders if width(a) > self._tolerance(cert.q_hi[a])]
            if unsettled:
                candidates = unsettled
        best = max(cert.q_hi[a] for a in candidates)
        return max((a for a in candidates if cert.q_hi[a] == best), key=width)

    def _expand(self, node, model, remaining):
        """Give ``node`` its own bounds (and, with two steps to go and ``exact_tail``, its exact value)."""
        bank, config = self.solver_bank, self.config
        nb = self._bounds_for(model).node_bounds(model, remaining, bank)
        cert = node.cert
        if cert is None:
            cert = node.cert = CertifiedState(None, None)
        cert.expanded = True
        cert.q_lo, cert.q_hi = dict(nb.q_lo), dict(nb.q_hi)
        cert.branch_lo, cert.branch_hi = nb.branch_lo, nb.branch_hi
        if remaining == 1:
            # Boundary history: exact, as on the legacy path.
            if not node.action_values:
                node.action_values.update(self._leaf_values(model))
            value = max(node.action_values.values())
            self._tighten(cert, value, value)
            cert.solved = True
            return
        cert.law = {action: dict(bank.continuation_law(model, action)) for action in self.actions}
        if config.prune:
            self._prune(cert)
        if remaining == 2 and config.exact_tail:
            if config.level0_law and all(cert.q_lo[a] == cert.q_hi[a] for a in self.actions if a not in cert.pruned):
                self._close(node)  # every opponent is at level 0: the bounds are the exact values already
            else:
                self._exact_tail(node, model)
            return
        self._close(node)
        if config.selection != "ucb" and config.outcome == "sample":
            # The prior is read only by IEMax.select_action, whose tie-break is PUCT's score. The
            # gap-directed rule chooses by _directed_action and never calls select_action, so under
            # it the softmax would be work without a reader. No random draw is involved either way.
            width = self.exploration.return_width(remaining, config.gamma)
            live = [a for a in self.actions if a not in cert.pruned]
            top = max(cert.q_hi[a] for a in live)
            weights = {
                a: math.exp((cert.q_hi[a] - top) / (PUCT_TEMPERATURE * width)) for a in live
            }
            total = math.fsum(weights.values())
            cert.prior = {a: w / total for a, w in weights.items()}

    def _exact_tail(self, node, model):
        """Solve a two-steps-to-go history: exact Q^2 for every action not ruled out by its bounds."""
        cert, gamma = node.cert, self.config.gamma
        for action in self.actions:
            if action in cert.pruned:
                continue
            value = exact_two_step(
                model, action, self.solver_bank, self._history_successor, gamma
            )
            cert.q_lo[action] = cert.q_hi[action] = value
            node.action_values[action] = value
        value = max(cert.q_lo[a] for a in self.actions if a not in cert.pruned)
        self._tighten(cert, value, value)
        cert.solved = True

    def _refresh(self, node, model, action):
        """Recompute Q bounds of ``action`` from its children; keep the tighter; prune; clip."""
        cert, gamma = node.cert, self.config.gamma
        reward = dict(self.solver_bank.expected_rewards(model))[action]
        lows, highs = [], []
        for observation, probability in cert.law[action].items():
            child = node.get_child(action, observation)
            if child is not None and child.cert is not None:
                lows.append(probability * child.cert.lo)
                highs.append(probability * child.cert.hi)
            else:
                lows.append(cert.branch_lo[action][observation])
                highs.append(cert.branch_hi[action][observation])
        cert.q_lo[action], cert.q_hi[action] = tighten(
            (cert.q_lo[action], cert.q_hi[action]),
            (reward + gamma * math.fsum(lows), reward + gamma * math.fsum(highs)),
            self._gap,
        )
        if self.config.prune:
            self._prune(cert)
        self._close(node)
        for evaluated, value in node.action_values.items():
            node.action_values[evaluated] = min(
                max(value, cert.q_lo[evaluated]), cert.q_hi[evaluated]
            )

    def _prune(self, cert):
        if self._epsilon is not None:
            # Gap-directed rules: an action is removed only when the stop test no longer counts it as
            # possibly optimal. A tighter rule could remove an action the stop test still waits for,
            # which would then never be refined.
            _, plausible = plausible_sets(
                {a: (cert.q_lo[a], cert.q_hi[a]) for a in cert.q_hi}, rounding=self._rounding
            )
            cert.pruned.update(a for a in cert.q_hi if a not in plausible)
            return
        best = max(cert.q_lo.values())
        for action, upper in cert.q_hi.items():
            if upper < best - _slack(best) - self._rounding:
                cert.pruned.add(action)

    def _close(self, node):
        """Node bounds from action bounds (intersected with the inherited ones); mark solved.

        A solved history may never have been searched (its bounds can close at
        expansion, e.g. an action that ends the episode with the largest
        possible reward), so every action whose own bounds have closed records
        that exact value; the best action's always have, so scoring and the
        parent's backup always see the history's value.
        """
        cert = node.cert
        self._tighten(cert, max(cert.q_lo.values()), max(cert.q_hi.values()))
        if cert.hi - cert.lo <= self._tolerance(cert.hi):
            cert.solved = True
            for action, upper in cert.q_hi.items():
                if action not in node.action_values and upper - cert.q_lo[action] <= self._tolerance(upper):
                    node.action_values[action] = cert.q_lo[action]

    def _tighten(self, cert, lo, hi):
        """Put [lo, hi], computed from the history's own belief, inside the interval it has from its parent's belief."""
        cert.lo, cert.hi = (lo, hi) if cert.lo is None else tighten((cert.lo, cert.hi), (lo, hi), self._gap)

    def _resolved(self, node, tie=TIE_TOLERANCE):
        """True when bounds settle which root actions are optimal (within ``tie``)."""
        cert = node.cert
        if cert is None or not cert.expanded:
            return False
        if self._epsilon is None:
            closed = all(cert.q_lo[a] == cert.q_hi[a] for a in self.actions if a not in cert.pruned)
        else:
            closed = all(cert.q_hi[a] - cert.q_lo[a] <= self._epsilon for a in self.actions if a not in cert.pruned)
        if cert.solved and closed:
            return True
        # The same sets as a modeled solve's resolution (policy.plausible_sets), so search never
        # stops while the solve's own rule still calls the decision unresolved.
        certain, plausible = plausible_sets(
            {a: (cert.q_lo[a], cert.q_hi[a]) for a in self.actions}, tie, self._rounding
        )
        return certain == plausible

    # ------------------------------------------------------------------ #
    # Exact pieces
    # ------------------------------------------------------------------ #

    def _history_successor(self, model, action, observation):
        """The agent's exact posterior after its own action and observation."""
        return self.solver_bank.search_filter.advance(model, action, observation, terminal=False)

    def _leaf_values(self, model):
        """Q_1(b, a) = E[R | b, a] over the full joint belief; maximize afterwards."""
        return dict(self.solver_bank.expected_rewards(model))

    @staticmethod
    def _physical_marginal(model):
        """Physical marginal of the belief: the initial memory of the rollout policy."""
        marginal = {}
        for atom, mass in model.belief.mass:
            marginal[atom.state] = marginal.get(atom.state, 0.0) + mass
        return marginal

    def get_detailed_stats(self):
        return {
            "key": str(self.key),
            "simulations": self.config.simulations,
            "modeled_simulations": self.config.modeled_simulations,
            "belief_size": len(self.belief.mass),
            "root_visit_count": self.root.visit_count,
            "search_values": {str(a): q for a, q in self.search_values.items()},
            "action_values": {str(a): q for a, q in self.recommendation_values.items()},
            "action_counts": {str(a): c for a, c in self.root.action_counts.items()},
            "scores_exact": self.scores.exact if self.scores else None,
            "fallback_actions": self.scores.fallback_actions if self.scores else None,
            "frontiers": self.scores.frontiers if self.scores else None,
            "bounds": ({str(a): b for a, b in self.scores.bounds.items()} if self.scores else None),
        }


class _GrowingSearch:
    """One search tree that grows in stages and is chance-scored at each stage.

    Growing a tree from n to m simulations continues the same random stream,
    so the tree at m equals a search of m simulations with this seed.
    """

    def __init__(self, planner, model, rng):
        self.planner, self.model, self.rng = planner, model, rng
        self.root = POMCPNode()
        self.memory = planner._physical_marginal(model)
        self.simulations = 0
        self.simulations_run = 0

    def grow(self, simulations, bounds=False):
        """Run simulations until the tree has ``simulations``; return its chance scores."""
        if simulations < len(self.planner.actions):
            raise ValueError("Search budget must evaluate every action")
        if simulations < self.simulations:
            raise ValueError("A search tree cannot shrink")
        planner = self.planner
        config = planner.config
        if config.certified_search:
            for _ in range(simulations - self.simulations):
                if config.prune and planner._resolved(self.root):
                    break
                planner._simulate_certified(self.root, 0, self.memory, self.model, self.rng)
                self.simulations_run += 1
        else:
            for _ in range(simulations - self.simulations):
                planner._simulate(self.root, 0, self.memory, self.model, self.rng)
            self.simulations_run = simulations
        self.simulations = simulations
        # Probability-weighted scoring clips into certified intervals, so it always needs them.
        bounds = bounds or config.scoring == "pw"
        frontier = None
        if bounds and config.frontier_bounds != "scalar":
            frontier = planner.solver_bank.frontier_bounds(
                self.model, config.gamma, config.depth, level0_law=config.level0_law
            )
        return score_tree(
            self.root,
            self.model,
            config.depth,
            planner.solver_bank,
            planner._history_successor,
            config.gamma,
            bounds,
            frontier=frontier,
            scoring=config.scoring,
        )


def _slack(x):
    """Outward rounding slack of every comparison that prunes or certifies (THEORY.md, "Tolerances")."""
    return 1e-9 * max(1.0, abs(x))


def seed_config(config):
    """The configuration as it enters the search seed: every field but the scoring-only ones.

    The scoring-only fields (``config.SCORING_FIELDS``) read a finished tree, so
    scoring variants search the same tree; every other field can change the
    search, so it enters the seed.
    """
    return {k: v for k, v in asdict(config).items() if k not in SCORING_FIELDS}
