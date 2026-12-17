"""Episodes of one arm against the exact level-1 opponent, on any domain of ``reachable_decisions``.

Agent i is the arm, built exactly as ``reachable_decisions decide`` builds it from the same flags (``--arm``, the
decide flags of a compute study's arm, or ``exact`` for the exact solver). The real opponent j plays its exact
policy: the exact model of j that i's own exact reference holds (j at level ``level - 1``, the same lookahead), as
``reachable_decisions`` gives it (``_exact_opponent_policy``), applied to j's own history; its ties are broken by the
episode's stream for j. One live agent per episode: decide, step, update the root, as an online agent plays. Nothing
is replayed.

Streams: the world (initial state and transitions), each agent's sensor, j's ties, i's ties and i's planner seed
derive from the episode number only, so arms pair by episode (aligned while their actions agree).

Rows: step 0 is the start (on Pursuit-Evasion, the briefing step, which is played with each agent's first action:
it changes nothing but the agents' knowledge and is not a decision); steps 1 to ``steps`` are i's decisions. Each
row holds both actions, i's observation, i's reward and cumulative reward, the CPU seconds of i's decision and of
its update, and i's policy. After the episode ends (``is_terminal``) rows are padded with zero rewards and the
carried sum, status "Terminal". The exact solver plays inside its window: a decision or update that exceeds the
enumeration budget (``InferenceBudgetExceeded``) leaves every later row "Window" with NaN reward. An IPF + RTS agent
whose filter has no particle consistent with an observation (``UnsupportedObservation``) cannot decide again: the
played step is kept and every later row is "Collapsed" with NaN reward; no fallback policy replaces it. Any other
agent's failure is raised.

Each row is appended to ``<out>.progress.jsonl`` as soon as its step is played (flushed), so a run stopped by a
limit keeps its completed prefix; the finished episode is written to ``out`` atomically.
"""

import argparse
import json
import math
import os
import random
import shlex
import time
from pathlib import Path

from ipomdp.belief.finite_filter import InferenceBudgetExceeded, UnsupportedObservation
from ipomdp.experiments import reachable_decisions as rd
from ipomdp.infra.resources import process_rss_mb
from ipomdp.planning.policy import greedy_policy

GAMMA = rd.GAMMA


def pe_start_pair(episode):
    """The episode's Pursuit-Evasion start pair, drawn uniformly from the authors' 12 by the episode's own stream."""
    from ipomdp.domains.pursuit_evasion import CHASER_STARTS, RUNNER_STARTS

    pairs = [(r, c) for r in RUNNER_STARTS for c in CHASER_STARTS]
    return random.Random(f"episode/{episode}/start").choice(pairs)


def episode_domain(domain, episode):
    """``pe`` (the chaser i, its start pair drawn per episode) becomes ``pe-r<runner>-c<chaser>``; others unchanged."""
    if domain == "pe":
        runner, chaser = pe_start_pair(episode)
        return f"pe-r{runner}-c{chaser}"
    return domain


class Arm:
    """i's live agent: ``decide()`` gives (policy, CPU seconds); ``update(action, observation)`` gives CPU seconds."""

    counts_searches = False

    def __init__(self, physics, level, horizon, flags, seed):
        self.kind = "exact" if flags == ["exact"] else None
        if self.kind == "exact":
            self.agent = rd.build_exact_agent("i", "j", level, physics, rd.nested_levels(level), horizon, GAMMA,
                                              seed=seed)
            return
        args = rd.build_parser().parse_args(["decide", "--problem", "-", "--out", "-", *flags])
        if args.ladder or args.count_work or args.cold or args.intmcp_record or args.intmcp_end_diag or args.intmcp_refill:
            raise ValueError("An episode arm takes no ladder, work count, cold start, record or diagnostic")
        self.kind = args.planner
        self.flags = flags
        if args.planner == "intmcp":
            self.agent = self._intmcp(physics, level, horizon, args, seed)
            return
        defaults = rd.PlannerConfig(1, 1, 1)
        certified = {k: v for k, v in rd.certified_options(args).items() if getattr(defaults, k) != v}
        modeled = {k: v for k, v in rd.modeled_options(args).items() if getattr(defaults, k) != v}
        self.agent = rd._planner(physics, args.planner, seed, args.budget, horizon, level,
                                 args.modeled or args.budget, args.particles, args.particle_filter,
                                 args.modeled_exact, args.reference_cache, None, args.rts_published, certified,
                                 modeled, args.compression, args.planner_cache)
        self.counts_searches = args.planner == "mcts" and bool(certified or modeled)

    @staticmethod
    def _intmcp(physics, level, horizon, args, seed):
        if args.intmcp_opponent != "search":
            raise ValueError("An episode's I-NTMCP arm runs its own opponent search")
        if args.intmcp_model == "authors":
            from ipomdp.baselines.intmcp_pe import pursuit_agent

            return pursuit_agent(physics, level, args.budget, horizon, GAMMA, seed, variant=args.intmcp_variant,
                                 rollouts=args.intmcp_rollouts, uct_c=args.intmcp_uct_c)
        from ipomdp.baselines.intmcp import INTMCPAgent

        return INTMCPAgent(physics, level, args.budget, horizon, GAMMA, seed, variant=args.intmcp_variant,
                           uct_c=args.intmcp_uct_c, end_token=args.intmcp_end_token)

    def decide(self):
        started = time.process_time()
        if self.kind == "intmcp":
            self.agent.search()
            policy = greedy_policy(self.agent.values)
        else:
            policy = self.agent.policy_for(self.agent.model())
        return policy, time.process_time() - started

    def update(self, action, observation):
        started = time.process_time()
        self.agent.update_root(action, observation)
        return time.process_time() - started

    def searches(self):
        """Why the searches since the last call ended (``IPOMCPPlanner.take_searches``); nothing for the other planners."""
        return dict(searches_i=self.agent.take_searches()) if self.counts_searches else {}


def run_episode(domain, level, horizon, steps, flags, episode, progress=None):
    """One episode's rows (see the module docstring)."""
    name = episode_domain(domain, episode)
    physics = rd.make_physics(name)
    world = random.Random(f"episode/{episode}/world")
    sensor = {a: random.Random(f"episode/{episode}/sensor/{a}") for a in ("i", "j")}
    ties = {a: random.Random(f"episode/{episode}/ties/{a}") for a in ("i", "j")}
    opponent = rd._exact_opponent_policy(physics, level, horizon)
    arm = Arm(physics, level, horizon, flags, seed=episode)
    out = _Rows(progress)
    state = world.choices(*zip(*physics.initial_distribution()))[0]
    total, j_history = 0.0, []
    start = dict(step=0, status="Active", domain=name, cum_reward_i=0.0, reward_i=0.0, rss_mb=process_rss_mb())
    if getattr(physics, "briefing", False):
        joint = {a: physics.get_all_actions(a)[0] for a in ("i", "j")}
        state = physics.sample_transition(_briefing(physics, state), joint, world)
        seen = {a: physics.sample_observation(state, joint, a, sensor[a]) for a in ("i", "j")}
        start |= dict(briefing=True, update_cpu_i=arm.update(joint["i"], seen["i"])) | arm.searches()
        j_history.append((joint["j"], seen["j"]))
    out.append(start)
    terminal = physics.is_terminal(state)
    for step in range(1, steps + 1):
        if terminal:
            out.append(dict(step=step, status="Terminal", cum_reward_i=total, reward_i=0.0))
            continue
        try:
            policy, decision_cpu = arm.decide()
        except (InferenceBudgetExceeded, UnsupportedObservation) as error:
            _unplayed(out, step, steps, _status(arm, error))
            break
        joint = {"i": _sample(policy, ties["i"]), "j": _sample(opponent(tuple(j_history)), ties["j"])}
        following = physics.sample_transition(state, joint, world)
        reward = physics.get_reward(state, joint, following, "i")
        total += reward
        terminal = physics.is_terminal(following)
        row = dict(step=step, status="Terminal" if terminal else "Active", action_i=str(joint["i"]),
                   action_j=str(joint["j"]), reward_i=reward, cum_reward_i=total, decision_cpu_i=decision_cpu,
                   policy_i={str(a): p for a, p in policy.items()})
        ended = None
        if not terminal:
            seen = {a: physics.sample_observation(following, joint, a, sensor[a]) for a in ("i", "j")}
            row["observation_i"] = str(seen["i"])
            j_history.append((joint["j"], seen["j"]))
            try:
                row["update_cpu_i"] = arm.update(joint["i"], seen["i"])
            except (InferenceBudgetExceeded, UnsupportedObservation) as error:
                ended = _status(arm, error)
                row[ended.lower()] = "update"
        row |= arm.searches() | dict(rss_mb=process_rss_mb())
        out.append(row)
        state = following
        if ended is not None:
            _unplayed(out, step + 1, steps, ended)
            break
    return list(out)


def _briefing(physics, state):
    if not physics.is_briefing(state):
        raise ValueError("A Pursuit-Evasion episode starts from a briefing state")
    return state


def _status(arm, error):
    """The unplayed status an arm's failure gives, or the error raised again when it is not an expected end."""
    if isinstance(error, InferenceBudgetExceeded) and arm.kind == "exact":
        return "Window"
    if isinstance(error, UnsupportedObservation) and arm.kind == "rts":
        return "Collapsed"
    raise error


def _unplayed(out, first, steps, status):
    for step in range(first, steps + 1):
        out.append(dict(step=step, status=status, reward_i=math.nan, cum_reward_i=math.nan))


def _sample(policy, rng):
    actions = sorted(policy, key=str)
    return rng.choices(actions, weights=[policy[a] for a in actions], k=1)[0]


class _Rows(list):
    """Rows, each also appended to a JSON-lines file as soon as it is played (flushed per row)."""

    def __init__(self, path):
        super().__init__()
        self.path = path
        if path is not None:
            Path(path).write_text("")

    def append(self, row):
        super().append(row)
        if self.path is not None:
            with open(self.path, "a") as stream:
                stream.write(json.dumps(row, default=str) + "\n")
                stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--domain", required=True, help="a reachable_decisions domain, or pe (start pair drawn)")
    parser.add_argument("--level", type=int, required=True)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--arm", required=True, help="the arm's decide flags, quoted, or exact")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        return
    flags = shlex.split(args.arm)
    started = time.process_time()
    rows = run_episode(args.domain, args.level, args.horizon, args.steps, flags, args.episode,
                       progress=args.out.with_name(args.out.name + ".progress.jsonl"))
    record = dict(domain=args.domain, level=args.level, horizon=args.horizon, steps=args.steps,
                  episode=args.episode, arm=args.arm, rows=rows, total_cpu_seconds=time.process_time() - started)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_name(f".{args.out.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(record, default=str))
    temporary.replace(args.out)


if __name__ == "__main__":
    main()
