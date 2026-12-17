"""Text that `ipomcp dump primitives` must reproduce byte for byte: random streams, sums, powers, float text.

The inputs come from the random streams themselves, so the Rust side generates the same cases.
"""
import math
import random


def number(rng):
    """One test float: ordinary, tiny, negative, very large or very small, zero, or a simple fraction."""
    kind, x = rng.choice(range(6)), rng.random()
    if kind == 0:
        return x
    if kind == 1:
        return x * 1e-17
    if kind == 2:
        return -x
    if kind == 3:
        return x * 2.0 ** (rng.choice(range(1200)) - 600)
    if kind == 4:
        return 0.0
    return 1.0 / (1.0 + rng.choice(range(50)))


out = []
for seed in ("", "a", "episode/3/world", "reachable/script/17", "0" * 64, "f" * 64, "é", 0, 1, 12345, 2**31, 2**32, 2**40 + 7, -5):
    rng = random.Random(seed)
    out.append(f"seed {seed if isinstance(seed, int) else repr(seed).replace(chr(39), chr(34))}")
    out.append("random " + " ".join(rng.random().hex() for _ in range(5)))
    out.append("bits " + " ".join(str(rng.getrandbits(k)) for k in range(1, 33)))
    out.append("choice " + " ".join(str(rng.choice(range(n))) for n in range(1, 80)))
    for n in (1, 2, 3, 5, 40):
        weights = [rng.random() for _ in range(n)]
        out.append(f"choices {n} " + " ".join(map(str, rng.choices(range(n), weights=weights, k=12))))
        out.append(f"uniform {n} " + " ".join(map(str, rng.choices(range(n), k=12))))
        cumulative = [(k + 1) / n for k in range(n)]
        out.append(f"cumulative {n} " + " ".join(map(str, rng.choices(range(n), cum_weights=cumulative, k=12))))
    for _ in range(700):  # past the 624 words of the state
        rng.random()
    out.append("later " + rng.random().hex())
for case in range(20000):
    rng = random.Random(f"sum/{case}")
    values = [number(rng) for _ in range(rng.choice(range(40)))]
    out.append(f"sum {case} {len(values)} {float(sum(values)).hex()} {math.fsum(values).hex()}")
for case in range(20000):
    rng = random.Random(f"math/{case}")
    x, y, n = rng.random(), rng.random(), rng.choice(range(100000))
    out.append(f"math {case} {(0.95 ** (n % 60)).hex()} {(n ** y).hex()} {(n ** 0.5).hex()} {math.exp(20 * x - 10).hex()} "
               f"{math.log(x + 1e-9).hex()} {math.sqrt(n).hex()} {round(n * x / 7.0 * 2) / 2} {round(n / 2)}")
print("\n".join(out))
