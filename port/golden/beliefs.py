"""Text that `ipomcp dump beliefs NAME LEVEL SEED STEPS` must reproduce byte for byte: canonical text, digests, filters, compression.

No solver is involved: every modeled agent of level 1 or more plays its first and its last action with probability 1/2 each. i starts at
the point prior of the problem files (j one level below, and so on down to the random level 0) and plays a random history.
"""
import random
import sys

from ipomdp.belief import canonical
from ipomdp.belief.compressed_filter import CompressedInteractiveFilter
from ipomdp.belief.finite_belief import FiniteBelief, InteractiveState, MentalModel
from ipomdp.belief.finite_filter import FiniteInteractiveFilter, UnsupportedObservation
from ipomdp.belief.frame import AgentFrame
from ipomdp.experiments.reachable_decisions import make_physics


def policy(model):
    actions = model.frame.pomdp_model.get_all_actions(model.frame.agent_id)
    return {actions[0]: 0.5, actions[-1]: 0.5}


def point_prior(physics, agent, level):
    if level == 0:
        return MentalModel(AgentFrame(agent, 0, physics))
    other = point_prior(physics, "j" if agent == "i" else "i", level - 1)
    rows = tuple((InteractiveState(s, other), p) for s, p in physics.initial_distribution())
    return MentalModel(AgentFrame(agent, level, physics), FiniteBelief(rows))


def show(label, belief):
    ordered = canonical.canonical_mass(belief)
    place = {atom: k for k, (atom, _) in enumerate(ordered)}
    print(label, "atoms", len(belief.mass), "digest", canonical.belief_digest(belief))
    print("  built in the order", *[place[atom] for atom, _ in belief.mass[:40]])
    for atom, mass in ordered[:40]:
        print(" ", canonical.atom_sort_key((atom, mass))[:60], mass.hex(),
              "-" if atom.opponent.belief is None else canonical.belief_digest(atom.opponent.belief))


def main(name, level, seed, steps):
    physics = make_physics(name)
    filters = [("exact", FiniteInteractiveFilter(policy, max_branches=1_000_000))]
    filters += [(f"N={n}", CompressedInteractiveFilter(policy, n, seed=3)) for n in (4, 64)]
    for label, rule in filters:
        rng = random.Random(f"beliefs/{seed}")
        model = point_prior(physics, "i", level)
        if label != "exact":
            model = MentalModel(model.frame, rule.compress(model.belief, "initial"))
        show(f"{label} step 0", model.belief)
        for step in range(1, steps + 1):
            # The next pair: a drawn atom of the belief, i and j at random, one sampled transition, i's sampled observation.
            rows = canonical.canonical_mass(model.belief)
            atom = rows[rng.choices(range(len(rows)), weights=[m for _, m in rows])[0]][0]
            joint = {k: rng.choice(physics.get_all_actions(k)) for k in ("i", "j")}
            following = physics.sample_transition(atom.state, joint, rng)
            if physics.is_terminal(following):
                print("ended at step", step)
                break
            observation = physics.sample_observation(following, joint, "i", rng)
            try:
                posterior = rule.update(model, joint["i"], observation, terminal=False)
            except UnsupportedObservation as error:
                print("unsupported:", error)
                break
            model = MentalModel(model.frame, posterior.belief)
            print("action", joint["i"], "observation", canonical._compact(canonical.stable_value(observation)), "evidence", posterior.evidence.hex())
            show(f"{label} step {step}", model.belief)


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:5]))
