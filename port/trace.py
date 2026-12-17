"""Runs one Python decision or reference and writes what happened inside, one event per line, to find where the port first departs.

    port/trace.sh draws|solves GATE N [LIMIT]        runs this and the port, and shows the first difference

Writes FOLDER/python.txt (the events) and FOLDER/where.txt (for the same line number, the Python call stack). The port prints the same
events to standard error when it is built with `--features trace` (rust/src/trace.rs).

draws (I-NTMCP, IPF + RTS, compression): one line per call of a random stream
    <stream> random <value>
    <stream> choice <n> <index>
    <stream> choices <n> <total weight, or - without weights> <index> <index> ...
  A stream's name is the first 12 characters of its seed, with one ' added for each earlier stream with the same seed. Streams are
  created in Python's order, so in I-NTMCP `0` is the module-level stream and `0'` the domain adapter's.

solves (exact solver, our planner): floats as float.hex(), actions in the agent's order
    q <agent> <level> <steps> <digest of the belief> <value per action>                          each exact solve of 2 or more steps
    expand <steps> <digest> <lower bound per action> | <upper bound per action>                  each history that a search opens
    grow <agent> <level> <digest> <simulations run> <lower per action> | <upper per action>      each stage of a search
    policy <agent> <level> <digest> <action:probability> ... <resolved 0 or 1> <delta>           each solve of a modeled agent
"""
import random
import sys
from collections import Counter
from pathlib import Path

mode, folder, rest = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
split = rest.index("--")
limit = int(rest[rest.index("--limit") + 1])
argv = rest[split + 1:]
folder.mkdir(parents=True, exist_ok=True)
events, where = (folder / "python.txt").open("w"), (folder / "where.txt").open("w")
count = 0


class Enough(Exception):
    pass


def emit(line):
    global count
    count += 1
    frame, stack = sys._getframe(2), []
    while frame and len(stack) < 4:
        name = frame.f_code.co_filename
        if "/ipomdp/" in name or "/intmcp/" in name:
            stack.append(f"{name.split('/src/')[-1].split('/i-ntmcp/')[-1]}:{frame.f_lineno} {frame.f_code.co_name}")
        frame = frame.f_back
    events.write(line + "\n")
    where.write(" < ".join(stack) + "\n")
    if count >= limit:
        raise Enough


def floats(values):
    return " ".join(float(v).hex() for v in values)


if mode == "draws":
    Base, seen = random.Random, Counter()

    class Random(Base):
        _randbelow = Base._randbelow_with_getrandbits  # a subclass with its own random() would otherwise draw differently

        def __init__(self, seed=None):
            self._inside = False
            super().__init__(seed)
            self.name = str(seed)[:12].replace(" ", "_") + "'" * seen[str(seed)]
            seen[str(seed)] += 1

        def random(self):
            x = super().random()
            if not self._inside:
                emit(f"{self.name} random {x.hex()}")
            return x

        def choice(self, seq):
            self._inside = True
            k = super().choice(range(len(seq)))
            self._inside = False
            emit(f"{self.name} choice {len(seq)} {k}")
            return seq[k]

        def choices(self, population, weights=None, *, cum_weights=None, k=1):
            self._inside = True
            picked = super().choices(range(len(population)), weights=weights, cum_weights=cum_weights, k=k)
            self._inside = False
            total = "-"
            if weights is not None:
                total = 0.0
                for w in weights:
                    total += w
                total = total.hex()
            elif cum_weights is not None:
                total = (cum_weights[-1] + 0.0).hex()
            emit(f"{self.name} choices {len(population)} {total} {' '.join(map(str, picked))}")
            return [population[i] for i in picked]

        def _refuse(self, *args, **kwargs):
            raise NotImplementedError("a random function that rng.rs does not have; add it there and here")

        shuffle = sample = randint = randrange = uniform = gauss = triangular = betavariate = _refuse

    random.Random = Random

    def seed_module(a=None):
        stream = Random(a)
        for name in ("random", "choice", "choices", "shuffle", "sample", "randint", "randrange", "uniform", "gauss", "getrandbits"):
            setattr(random, name, getattr(stream, name))

    random.seed = seed_module

from ipomdp.belief import canonical  # noqa: E402
from ipomdp.experiments import reachable_decisions  # noqa: E402
from ipomdp.planning import i_pomcp  # noqa: E402
from ipomdp.planning.solver_bank import SolverBank  # noqa: E402
from ipomdp.reference.best_response import BestResponseReference  # noqa: E402

if mode == "solves":
    exact, expand, grow, evaluate = (BestResponseReference._q, i_pomcp.IPOMCPPlanner._expand, i_pomcp._GrowingSearch.grow,
                                     SolverBank._evaluate_policy)

    def agent(model):
        return f"{model.frame.agent_id} {model.frame.level}"

    def traced_q(self, model, horizon):
        values = exact(self, model, horizon)
        if horizon > 1:
            emit(f"q {agent(model)} {horizon} {canonical.belief_digest(model.belief)} {floats(values)}")
        return values

    def traced_expand(self, node, model, remaining):
        expand(self, node, model, remaining)
        cert = node.cert
        emit(f"expand {remaining} {canonical.belief_digest(model.belief)} {floats(cert.q_lo[a] for a in self.actions)} | "
             f"{floats(cert.q_hi[a] for a in self.actions)}")

    def traced_grow(self, simulations, bounds=False):
        scores = grow(self, simulations, bounds)
        cert, actions = self.root.cert, self.planner.actions
        emit(f"grow {agent(self.model)} {canonical.belief_digest(self.model.belief)} {self.simulations_run} "
             f"{floats(cert.q_lo[a] for a in actions)} | {floats(cert.q_hi[a] for a in actions)}")
        return scores

    def traced_policy(self, model):
        policy, resolved, delta = evaluate(self, model)
        emit(f"policy {agent(model)} {canonical.belief_digest(model.belief)} " + " ".join(f"{a}:{float(p).hex()}" for a, p in policy)
             + f" {int(resolved)} {float(delta).hex()}")
        return policy, resolved, delta

    BestResponseReference._q, i_pomcp.IPOMCPPlanner._expand = traced_q, traced_expand
    i_pomcp._GrowingSearch.grow, SolverBank._evaluate_policy = traced_grow, traced_policy

sys.argv = ["reachable_decisions", *argv, "--out", str(folder / "python.json")]
(folder / "python.json").unlink(missing_ok=True)
try:
    reachable_decisions.main()
except Enough:
    pass
events.close()
where.close()
print(count, "events")
