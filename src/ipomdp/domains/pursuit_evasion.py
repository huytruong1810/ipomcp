"""Pursuit-Evasion (Schwartz, Zhou & Kurniawati, IROS 2022), as kernels, for the I-NTMCP fidelity check.

This is the authors' second test domain (``intmcp.envs.pe.PEModel`` on the
grid ``"8by8"`` in ``third_party/i-ntmcp``), restated as finite kernels so that
their planner can run on it through ``baselines.intmcp.POSGAdapter`` and be
compared with their own runner. Every rule below follows ``PEModel`` and
``intmcp.envs.pe.grid``; ``tests/test_pursuit_evasion.py`` checks the layout,
the admissible goals, the field of view of every cell and direction, and next
states, observations, rewards and termination against them for every reachable
state and joint action.

Agents: the runner ``r`` and the chaser ``c`` on an 8 x 8 grid with blocked
cells. Locations are cell indices ``row * width + col``. The layout (``#``
blocked; 0, 1, 2, 7, 8, 9 the runner's possible start and goal cells; 5, 6 the
chaser's possible start cells)::

      9 #8 #
    # #    #
    # ## # 7
      6   #
    # #5# #
       #
    #    #2
    0 #1###

State: (runner location, chaser location, runner direction, chaser direction,
runner goal). The goal never changes. A model is built for one pair of start
cells (``PEModel`` draws the pair at each reset and both agents know it). The
prior is uniform over the goals admissible for the runner's start cell (the
runner's end cells on the opposite side of the map, less the two start cells),
with both agents at their start cells facing north.

Actions (each agent): N, S, E, W. The agent turns to face that direction
whether or not it moves. A move off the grid or into a blocked cell leaves the
agent in place. The chaser moves first; if it lands on the runner's current
cell, the runner does not move (it still turns).

Observations, from the state after the joint move:
- chaser: (walls, seen, heard);
- runner: (walls, seen, heard, goal).
``walls`` is four booleans (N, S, E, W): the adjacent cell is off the grid or
blocked. ``seen``: the opponent stands in the agent's field of view. ``heard``:
the opponent is within Manhattan distance 2 (through blocked cells, as in
``PEModel``). ``goal`` is the runner's goal cell, repeated in every one of its
observations.

Field of view (``grid.get_fov``), restated as written: starting from the
agent's own cell, a seen cell shows the free cell ahead of it; if there is one
and the seen cell lies at distance d = 1 or d = 3, 6, ... from the agent
(larger of the row and column offsets), the view also widens to the free cell
ahead of each free side cell. Facing north or south, the side cells are the one
towards the west for cells in or west of the agent's column and the one towards
the east for cells in or east of it (both in the agent's own column). Facing
east or west, the authors' code takes one side cell only: the row above for
cells in or above the agent's row, otherwise the row below, so a cell in the
agent's own row widens the view upwards only (downwards only in row 0). That
asymmetry is kept. A blocked or missing cell ahead stops the view from that
cell, the widening included.

Rewards, from the state after the joint move: the runner gets -100 when it
shares the chaser's cell or stands in the chaser's field of view, otherwise
+100 when it stands on its goal, otherwise -1. The chaser gets the negatives
of the first two and -1 otherwise. Capture is tested first, so a runner seen on
its goal cell has lost. Either event ends the episode.

Left out:
- ``PEModel``'s reinvigoration function, outcome labels and the shortest-path
  rollout policy (``PESPPolicy``): they belong to the planner's configuration
  and the authors' runner, not to the game.
- The draw of the start cells at each reset: one model is one pair, so an
  experiment over the authors' episode distribution averages the 12 pairs.

The initial observation (``briefing``, a required choice). ``PEModel`` gives
each agent an observation of the start state before the first action. Its
walls, seen and heard entries are the same for every goal, so they carry no
information; its goal entry tells the runner its goal (``PEModel.get_init_belief``
starts the runner from a point mass on the true goal and the chaser from the
uniform prior). Every nesting level here shares one prior (the solver bank's
common physical prior), so the runner's knowledge is given by a step:
with ``briefing=True`` the prior is uniform over briefing states
``(runner start, chaser start, None, None, goal)``, from which every joint
action leads, with probability 1 and reward 0, to the start state with both
agents facing north, and the observations of that start state are exactly the
authors' initial observations. After this step the runner's belief is a point
mass on its goal, and every runner model inside the chaser's belief is
conditioned on the goal of its own state by the nested update, as in the
authors' game. A planning horizon counts from the history after the briefing.
With ``briefing=False`` the prior is uniform over the start states, the runner
would choose its first move without knowing its goal, and only the kernels are
the authors'; the kernel tests use it.

Agent names: ``runner_id`` and ``chaser_id`` (default ``"r"`` and ``"c"``), so
that either agent can be the planning agent ``"i"`` of the experiment drivers.
"""

from typing import List, Tuple

from ipomdp.model.pomdp import AgentID, POMDPModel

RUNNER = "r"
CHASER = "c"
NORTH, SOUTH, EAST, WEST = "N", "S", "E", "W"
ACTIONS = (NORTH, SOUTH, EAST, WEST)
_AHEAD = {NORTH: (-1, 0), SOUTH: (1, 0), EAST: (0, 1), WEST: (0, -1)}

R_GOAL, R_CAPTURE, R_STEP = 100.0, -100.0, -1.0
HEARING_DISTANCE = 2
FOV_WIDENING_INTERVAL = 3

# The authors' "8by8" layout (``intmcp.envs.pe.grid.get_pe8_grid``).
HEIGHT, WIDTH = 8, 8
BLOCKED = (4, 7, 8, 10, 15, 16, 18, 19, 21, 30, 32, 34, 36, 38, 43, 48, 53, 58, 60, 61, 62)
RUNNER_STARTS = (2, 5, 23, 54, 56, 59)
CHASER_STARTS = (26, 35)
# Runner start cell -> its possible goal cells, in the authors' order.
GOALS = {
    2: (56, 59, 54),
    5: (56, 59, 54),
    23: (56, 59),
    54: (5, 2),
    56: (23, 5, 2),
    59: (23, 5, 2),
}


class PursuitEvasionModel(POMDPModel):
    def __init__(self, runner_start=RUNNER_STARTS[0], chaser_start=CHASER_STARTS[0], *, briefing,
                 runner_id=RUNNER, chaser_id=CHASER):
        if type(briefing) is not bool:
            raise TypeError("briefing must be True or False (see the module docstring)")
        if runner_id == chaser_id:
            raise ValueError("The runner and the chaser need distinct agent ids")
        self.briefing, self.runner_id, self.chaser_id = briefing, runner_id, chaser_id
        if runner_start not in RUNNER_STARTS:
            raise ValueError(f"runner_start must be one of {RUNNER_STARTS}")
        if chaser_start not in CHASER_STARTS:
            raise ValueError(f"chaser_start must be one of {CHASER_STARTS}")
        self.height, self.width = HEIGHT, WIDTH
        self.blocked = frozenset(BLOCKED)
        self.runner_start, self.chaser_start = runner_start, chaser_start
        self.goals = tuple(
            goal for goal in GOALS[runner_start] if goal not in (runner_start, chaser_start)
        )
        if PursuitEvasionModel._TABLES is None:
            PursuitEvasionModel._TABLES = (
                {
                    (loc, direction): self._field_of_view(loc, direction)
                    for loc in range(HEIGHT * WIDTH)
                    for direction in ACTIONS
                },
                {loc: self._adjacent_walls(loc) for loc in range(HEIGHT * WIDTH)},
            )

    # The field-of-view and wall tables depend only on the fixed layout, so every model shares one copy, held by
    # the class rather than the instance: a model's identity (``canonical.physics_identity``: the class and
    # ``vars(model)``, encoded at every belief digest) then holds only its configuration and stays cheap.
    _TABLES = None

    @property
    def _fov(self):
        return PursuitEvasionModel._TABLES[0]

    @property
    def _walls(self):
        return PursuitEvasionModel._TABLES[1]

    def initial_distribution(self):
        p = 1.0 / len(self.goals)
        facing = None if self.briefing else NORTH
        return tuple(
            ((self.runner_start, self.chaser_start, facing, facing, goal), p) for goal in self.goals
        )

    @staticmethod
    def is_briefing(state):
        """True for a briefing state (before the start; directions not yet set)."""
        return state[2] is None

    # ------------------------------------------------------------------ #
    # Grid rules
    # ------------------------------------------------------------------ #

    def _move(self, loc, action):
        row, col = divmod(loc, self.width)
        if action == NORTH:
            row = max(0, row - 1)
        elif action == SOUTH:
            row = min(self.height - 1, row + 1)
        elif action == EAST:
            col = min(self.width - 1, col + 1)
        else:
            col = max(0, col - 1)
        following = row * self.width + col
        return loc if following in self.blocked else following

    def _adjacent_walls(self, loc):
        """(N, S, E, W): the adjacent cell is off the grid or blocked (``PEModel._get_wall_obs``)."""
        w, h = self.width, self.height
        cells = (
            loc - w if loc >= w else -1,
            loc + w if loc < (h - 1) * w else -1,
            loc + 1 if loc % w < w - 1 else -1,
            loc - 1 if loc % w > 0 else -1,
        )
        return tuple(cell == -1 or cell in self.blocked for cell in cells)

    def _ahead(self, cell, direction):
        """The free in-grid cell one step from ``cell`` in ``direction``, or None (``_get_fov_successor``)."""
        row, col = cell[0] + _AHEAD[direction][0], cell[1] + _AHEAD[direction][1]
        if not (0 <= row < self.height and 0 <= col < self.width):
            return None
        if row * self.width + col in self.blocked:
            return None
        return (row, col)

    def _fov_successors(self, ego, direction, cell):
        """The cells that ``cell`` adds to the view of an agent at ``ego`` (``_get_fov_successors``)."""
        ahead = self._ahead(cell, direction)
        if ahead is None:
            return []
        successors = [ahead]
        distance = max(abs(ego[0] - cell[0]), abs(ego[1] - cell[1]))
        if not (distance == 1 or (distance > 1 and distance % FOV_WIDENING_INTERVAL == 0)):
            return successors
        row, col = cell
        sides = []
        if direction in (NORTH, SOUTH):
            if 0 < col <= ego[1]:
                sides.append((row, col - 1))
            if ego[1] <= col < self.width - 1:
                sides.append((row, col + 1))
        else:
            # One side only, as in the authors' code (an ``elif``).
            if 0 < row <= ego[0]:
                sides.append((row - 1, col))
            elif ego[0] <= row < self.height - 1:
                sides.append((row + 1, col))
        for side in sides:
            if side[0] * self.width + side[1] in self.blocked:
                continue
            beyond = self._ahead(side, direction)
            if beyond is not None:
                successors.append(beyond)
        return successors

    def _field_of_view(self, loc, direction):
        """The cells seen from ``loc`` facing ``direction``, ``loc`` included (``grid.get_fov``)."""
        ego = divmod(loc, self.width)
        visited, frontier = {ego}, [ego]
        while frontier:
            cell = frontier.pop()
            for following in self._fov_successors(ego, direction, cell):
                if following not in visited:
                    visited.add(following)
                    frontier.append(following)
        return frozenset(row * self.width + col for row, col in visited)

    def field_of_view(self, loc, direction):
        return self._fov[(loc, direction)]

    def _heard(self, loc, opponent):
        w = self.width
        return abs(loc // w - opponent // w) + abs(loc % w - opponent % w) <= HEARING_DISTANCE

    # ------------------------------------------------------------------ #
    # Kernels
    # ------------------------------------------------------------------ #

    def transition_distribution(self, state, joint_action):
        runner, chaser, _, _, goal = state
        if self.is_briefing(state):
            return (((runner, chaser, NORTH, NORTH, goal), 1.0),)
        a_r, a_c = joint_action[self.runner_id], joint_action[self.chaser_id]
        chaser_next = self._move(chaser, a_c)
        runner_next = runner if chaser_next == runner else self._move(runner, a_r)
        return (((runner_next, chaser_next, a_r, a_c, goal), 1.0),)

    def observation_distribution(self, state, joint_action, agent_id):
        runner, chaser, runner_dir, chaser_dir, goal = state
        if self.is_briefing(state):
            raise ValueError("A briefing state is never the result of a step and has no observation")
        if agent_id == self.runner_id:
            seen = chaser in self._fov[(runner, runner_dir)]
            return (((self._walls[runner], seen, self._heard(runner, chaser), goal), 1.0),)
        seen = runner in self._fov[(chaser, chaser_dir)]
        return (((self._walls[chaser], seen, self._heard(chaser, runner)), 1.0),)

    def _outcome(self, state):
        """-1 if the runner is caught or seen, +1 if it is on its goal, 0 otherwise (PEModel's order of checks)."""
        runner, chaser, _, chaser_dir, goal = state
        if self.is_briefing(state):
            return 0
        if runner == chaser or runner in self._fov[(chaser, chaser_dir)]:
            return -1
        if runner == goal:
            return 1
        return 0

    def get_reward(self, state, joint_action, next_state, agent_id):
        if self.is_briefing(state):
            return 0.0
        outcome = self._outcome(next_state)
        if outcome == 0:
            return R_STEP
        runner_reward = R_GOAL if outcome == 1 else R_CAPTURE
        return runner_reward if agent_id == self.runner_id else -runner_reward

    def reward_bounds(self, agent_id: AgentID) -> Tuple[float, float]:
        return (R_CAPTURE, R_GOAL)

    def is_terminal(self, state) -> bool:
        return self._outcome(state) != 0

    def get_all_actions(self, agent_id: AgentID) -> List[str]:
        return list(ACTIONS)

    def get_all_observations(self, agent_id: AgentID):
        """Every wall pattern of a free cell with every seen and heard flag (and, for the runner, every goal)."""
        walls = sorted({self._walls[loc] for loc in range(self.height * self.width) if loc not in self.blocked})
        flags = (False, True)
        if agent_id == self.runner_id:
            return [(w, seen, heard, goal) for w in walls for seen in flags for heard in flags for goal in self.goals]
        return [(w, seen, heard) for w in walls for seen in flags for heard in flags]
