"""I-NTMCP on Pursuit-Evasion, on the authors' own domain model.

Reference: J. Schwartz, R. Zhou and H. Kurniawati, "Online Planning for
Interactive-POMDPs using Nested Monte Carlo Tree Search", IROS 2022. Code:
github.com/RDLLab/i-ntmcp at commit 63deec3, vendored as the submodule
``third_party/i-ntmcp``; put that directory on ``PYTHONPATH`` to import this
module.

Why the authors' model
----------------------
The published Pursuit-Evasion configuration (``iros_paper/pe/pe_exp_num_sims.yaml``)
rolls out the runner's nested searches with the authors' shortest-path policy
``PESPPolicy``. That policy asserts that its model is the authors' ``PEModel``
and reads their observation objects, so it cannot run on this package's kernels
through ``intmcp.POSGAdapter``. ``INTMCPPursuitAgent`` runs the authors' planner
on their own model, which equals ``domains.pursuit_evasion`` on every reachable
state and joint action (``tests/test_pursuit_evasion.py``). Only a decision's
history is translated:

- The briefing, the first step of the kernels' history, in which the runner
  learns its goal, becomes the authors' initial observation. The kernels'
  briefing leads every joint action to the start state, and the observations
  there are the authors' initial ones. Its action has no effect and is dropped.
- Every later step of the chaser becomes their ``PEAction`` (N, S, E, W are 0
  to 3, the order of the kernels' ``ACTIONS``) and ``PEChaserObs`` (walls, seen,
  heard).

The replay is ``INTMCPAgent``'s cycle, which is the authors' episode loop
(``NestedSearchTree.step``): their initial update and a search after the
briefing, then ``update`` and ``get_action`` at every later step. The authors
build their policies without a step limit, so the tree's step counter limits no
search. Before the briefing the chaser has nothing to decide: ``search()``
returns None there and runs no simulation.

Options
-------
- ``rollouts="random"``: the planner's default, uniformly random rollouts, as
  on every other domain. ``rollouts="published"``: ``PESPPolicy`` (r_hi 90,
  r_lo -138) for the runner's nested searches and the random policy for the
  chaser's own, as the published configuration's loader builds them
  (``intmcp.run.exp._load_rollout_policies``).
- ``variant="rejection"``: the paper's configuration, the authors' refill
  without a reinvigoration function (their own switch ``use_reinvigorate_fn``)
  and with ``intmcp.TUNED_REJECTIONS`` rejections per particle of the refill
  target, as ``INTMCPAgent``'s variant of that name. ``variant="published"``:
  the authors' reinvigoration function and their rejection budget.
- The horizon sets the authors' discount horizon as in ``INTMCPAgent``
  (epsilon = gamma^(H - 1.5), depth H - 1 at every nesting level); ``epsilon``
  gives theirs directly instead (the fidelity check runs their 0.1).
"""

import math
import random
import time

from intmcp.envs.pe.action import ACTION_STRS, PEAction
from intmcp.envs.pe.model import PEModel
from intmcp.envs.pe.obs import PEChaserObs
from intmcp.envs.pe.policies import PESPPolicy
from intmcp.policy.random_policy import RandomPolicy
from intmcp.tree.nst import NestedSearchTree

from ipomdp.baselines.intmcp import TUNED_REJECTIONS, _trees

ACTIONS = tuple(ACTION_STRS)
"""The kernels' action names ("N", "S", "E", "W") in the authors' numbering 0 to 3: ``domains.pursuit_evasion.ACTIONS``
(tests/test_intmcp_pe.py checks that they are equal; baselines do not import domains)."""

PUBLISHED_ROLLOUT = {"r_hi": 90, "r_lo": -138}
"""``PESPPolicy``'s arguments in the published configuration (``pe_exp_num_sims.yaml``)."""

ROLLOUTS = ("random", "published")
VARIANTS = ("rejection", "published")
CHASER = PEModel.CHASER_IDX


class PursuitModel(PEModel):
    """The authors' ``PEModel`` on their "8by8" grid with the start cells of one pair fixed.

    Their model draws both start cells at construction and at every ``reset``; the planner reads them
    (``get_init_belief``, ``PESPPolicy``) but never resets the model, so a decision's pair holds throughout.
    """

    def __init__(self, runner_start, chaser_start):
        super().__init__("8by8")
        if runner_start not in self.grid.runner_start_locs or chaser_start not in self.grid.chaser_start_locs:
            raise ValueError(f"({runner_start}, {chaser_start}) is not a pair of the authors' start cells")
        self._runner_start_loc = runner_start
        self._chaser_start_loc = chaser_start


def chaser_observation(observation):
    """The kernels' chaser observation (walls, seen, heard) as the authors' ``PEChaserObs``."""
    walls, seen, heard = observation
    return PEChaserObs(tuple(walls), seen, heard)


def chaser_action(action):
    """The kernels' action ("N", "S", "E" or "W") as the authors' ``PEAction``."""
    return PEAction(ACTIONS.index(action))


class INTMCPPursuitAgent:
    """I-NTMCP's chaser of this package's ``level`` (their nesting ``level - 1``) on an authors' PE model.

    The interface is ``intmcp.INTMCPAgent``'s: ``search()`` returns the chosen action as a kernels' value,
    ``update_root(action, observation)`` takes the kernels' values, ``values`` holds the root's action values after
    the last search, ``search_cpu_seconds`` its process CPU and ``forced_shares`` the share of each new root belief
    whose own history contradicts the real one. ``model`` is the authors' model to plan on: a ``PursuitModel`` for a
    decision (``pursuit_agent``), or their own instance in the fidelity check, where it is also the environment.
    The caller seeds the process-global ``random`` that I-NTMCP draws from.
    """

    def __init__(self, model, level, simulations, gamma, horizon=None, epsilon=None, variant="rejection",
                 rollouts="random", uct_c=None, **tree_kwargs):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        if rollouts not in ROLLOUTS:
            raise ValueError(f"rollouts must be one of {ROLLOUTS}")
        if level < 1:
            raise ValueError("An I-NTMCP agent models its opponent: level must be at least 1")
        if (horizon is None) == (epsilon is None):
            raise ValueError("Give the horizon or the authors' epsilon, not both")
        if horizon is not None and horizon < 1:
            raise ValueError("horizon must be at least 1")
        rollout_policies = None
        if rollouts == "published":
            rollout_policies = {
                PEModel.RUNNER_IDX: (PESPPolicy, dict(PUBLISHED_ROLLOUT)),
                PEModel.CHASER_IDX: (RandomPolicy, {}),
            }
        if variant == "rejection":
            tree_kwargs["use_reinvigorate_fn"] = False
        self.model = model
        self.tree = NestedSearchTree.initialize(
            model=model,
            ego_agent=CHASER,
            gamma=gamma,
            nesting_level=level - 1,
            num_sims=simulations,
            rollout_policies=rollout_policies,
            uct_c=uct_c,
            epsilon=gamma ** (horizon - 1.5) if epsilon is None else epsilon,
            **tree_kwargs,
        )
        if variant == "rejection":
            target = simulations * 17 / 16
            limit = math.ceil(TUNED_REJECTIONS * target / NestedSearchTree.SAMPLE_RETRY_LIMIT)
            for tree in _trees(self.tree):
                tree.SAMPLE_FAIL_LIMIT = limit
        self._clear()

    def reset(self):
        """Start a new episode, as the authors' episode loop resets its policies (the fidelity check); a decision
        uses one fresh agent and no reset."""
        self.tree.reset()
        self._clear()

    def _clear(self):
        self.values, self.search_cpu_seconds, self.forced_shares = {}, 0.0, []
        self._initial = None
        self._started = False

    def search(self):
        if self._initial is None:
            self.values, self.search_cpu_seconds = {}, 0.0
            return None
        started = time.process_time()
        if self._started:
            action = self.tree.get_action()
        else:
            action = self.tree.step(self._initial)
            self._started = True
        self.search_cpu_seconds = time.process_time() - started
        root = self.tree.traverse(self.tree.history)
        self.values = {ACTIONS[node.h.action_num]: node.v for node in root.children if node.n > 0}
        return ACTIONS[action.action_num]

    def update_root(self, action, observation):
        obs = chaser_observation(observation)
        if self._initial is None:
            self._initial = obs  # the briefing: the authors' initial observation; its action is dropped
            return
        if not self._started:
            raise RuntimeError("I-NTMCP updates from the particles of a search: search first")
        self.tree.update(chaser_action(action), obs)
        particles = self.tree.traverse(self.tree.history).belief.particles
        own = self.tree.history
        forced = sum(p.history.get_agent_history(CHASER) != own for p in particles)
        self.forced_shares.append(forced / len(particles) if particles else 1.0)


def pursuit_agent(physics, level, simulations, horizon, gamma, seed, variant="rejection", rollouts="random",
                  uct_c=None):
    """The I-NTMCP chaser for a decision of ``domains.pursuit_evasion`` (with the briefing step, i the chaser), on
    the authors' model at the same start cells. Seeds the process-global ``random`` before the model and the tree
    are built (the authors' code draws from it and from nothing else)."""
    if not (getattr(physics, "briefing", False) and getattr(physics, "chaser_id", None) == "i"):
        raise ValueError("I-NTMCP on the authors' model plays the chaser i of a problem with the briefing step")
    random.seed(seed)
    model = PursuitModel(physics.runner_start, physics.chaser_start)
    return INTMCPPursuitAgent(model, level, simulations, gamma, horizon=horizon, variant=variant,
                              rollouts=rollouts, uct_c=uct_c)
