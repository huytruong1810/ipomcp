"""Text that `ipomcp dump domain NAME [STATES]` must reproduce byte for byte: one domain's complete model.

    port/check.sh domain NAME [STATES]        NAME as in the problem files: uav, wumpus3, tiger-joint, rc-cap3, pe-r2-c26, ...

States are numbered in the order in which a breadth-first search from the initial distribution meets them (i's actions, then j's, then
the transition's own order); a terminal state is not expanded. With STATES, only that many states are expanded.
"""
import sys
from collections import deque

from ipomdp.belief import canonical
from ipomdp.belief.frame import AgentFrame
from ipomdp.experiments.reachable_decisions import make_physics


def text(value):
    return canonical._compact(canonical.stable_value(value))


def law(pairs):
    return " ".join(f"{text(v)}:{p.hex()}" for v, p in pairs)


def main(name, limit):
    physics = make_physics(name)
    print("domain", name)
    for agent in ("i", "j"):
        print("actions", agent, *physics.get_all_actions(agent))
        print("observations", agent, *map(text, physics.get_all_observations(agent)))
        print("reward_bounds", agent, *(float(x).hex() for x in physics.reward_bounds(agent)))
    for agent, level in (("i", 1), ("j", 0), ("j", 1), ("j", 2)):
        loose, compact = canonical._frame_encodings(AgentFrame(agent, level, physics))
        print("frame_loose", loose)
        print("frame_compact", compact)
    index, queue = {}, deque()

    def number(state):
        if state not in index:
            index[state] = len(index)
            queue.append(state)
            print("state", index[state], int(physics.is_terminal(state)), text(state), "key", canonical.state_key(state))
        return index[state]

    initial = [(number(s), p) for s, p in physics.initial_distribution()]
    print("initial", " ".join(f"{k}:{p.hex()}" for k, p in initial))
    expanded = 0
    while queue and expanded < limit:
        state = queue.popleft()
        if physics.is_terminal(state):
            continue
        expanded += 1
        for a in physics.get_all_actions("i"):
            for b in physics.get_all_actions("j"):
                joint = {"i": a, "j": b}
                for following, p in physics.transition_distribution(state, joint):
                    k = number(following)
                    rewards = " ".join(float(physics.get_reward(state, joint, following, agent)).hex() for agent in ("i", "j"))
                    print("step", index[state], a, b, k, p.hex(), rewards, "|", law(physics.observation_distribution(following, joint, "i")),
                          "|", law(physics.observation_distribution(following, joint, "j")))
    print("states", len(index), "expanded", expanded)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else sys.maxsize)
