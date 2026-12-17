"""Executable specification of the Python primitives that the port must reproduce bit for bit.

Every function here uses only integer arithmetic, float +, -, *, /, abs and comparisons, so it can be translated line by line. `python primitives.py`
compares each with CPython 3.12's own (random, sum, math.fsum, float.hex) on generated cases and prints the number of cases.

Where Python hides something:
- built-in sum() of floats is Neumaier's compensated sum since Python 3.12 (Python/bltinmodule.c, builtin_sum_impl). `+=` and
  itertools.accumulate are plain additions.
- math.fsum is the correctly rounded sum (Modules/mathmodule.c).
- random.Random(str) seeds with the integer of the bytes of s followed by SHA-512(s), big-endian (Lib/random.py, seed, version 2).
- random.choices uses bisect_right on plainly accumulated weights; random.choice rejects getrandbits(bit_length) until it is below n.
"""
import hashlib
import math


# ---------------------------------------------------------------- sums

def py_sum(values, start=0):
    """Built-in sum(values) for a sequence of floats (and ints). With start 0 an int total runs until the first float."""
    total, i, n = start, 0, len(values)
    while i < n and isinstance(total, int):
        total = total + values[i]  # int + int, or int + float = float
        i += 1
    if isinstance(total, int):
        return total
    result, c = total, 0.0
    while i < n:
        x = values[i]
        i += 1
        if isinstance(x, int):
            result += float(x)  # a plain addition, no compensation
            continue
        t = result + x
        if abs(result) >= abs(x):
            c += (result - t) + x
        else:
            c += (x - t) + result
        result = t
    if c != 0.0 and math.isfinite(c):
        result += c
    return result


def fsum(values):
    """math.fsum for finite inputs: Shewchuk's exact partials, then one correct rounding (half to even)."""
    partials = []
    for x in values:
        kept = 0
        for j in range(len(partials)):
            y = partials[j]
            if abs(x) < abs(y):
                x, y = y, x
            hi = x + y
            lo = y - (hi - x)
            if lo != 0.0:
                partials[kept] = lo
                kept += 1
            x = hi
        del partials[kept:]
        if x != 0.0:
            partials.append(x)
    n = len(partials)
    hi, lo = 0.0, 0.0
    if n > 0:
        n -= 1
        hi = partials[n]
        while n > 0:
            x = hi
            n -= 1
            y = partials[n]
            hi = x + y
            yr = hi - x
            lo = y - yr
            if lo != 0.0:
                break
        # Half-even rounding across several partials.
        if n > 0 and ((lo < 0.0 and partials[n - 1] < 0.0) or (lo > 0.0 and partials[n - 1] > 0.0)):
            y = lo * 2.0
            x = hi + y
            yr = x - hi
            if y == yr:
                hi = x
    return hi  # an empty sum and a sum of zeros (of either sign) give 0.0


def float_hex(x):
    """float.hex() for finite x, from the 64 bits."""
    bits = int.from_bytes(__import__("struct").pack(">d", x))
    sign = "-" if bits >> 63 else ""
    exponent, fraction = (bits >> 52) & 0x7FF, bits & ((1 << 52) - 1)
    if exponent == 0:
        if fraction == 0:
            return sign + "0x0.0p+0"
        return f"{sign}0x0.{fraction:013x}p-1022"
    e = exponent - 1023
    return f"{sign}0x1.{fraction:013x}p{'+' if e >= 0 else '-'}{abs(e)}"


# ---------------------------------------------------------------- random

class Random:
    """random.Random: MT19937 with CPython's seeding, random, getrandbits, choice and choices."""

    N, M = 624, 397

    def __init__(self, seed):
        if isinstance(seed, str):
            data = seed.encode()
            seed = int.from_bytes(data + hashlib.sha512(data).digest())  # big-endian
        seed = abs(seed)
        key = []
        while seed:
            key.append(seed & 0xFFFFFFFF)  # least significant word first
            seed >>= 32
        self._init_by_array(key or [0])

    def _init_genrand(self, s):
        mt = [s & 0xFFFFFFFF]
        for i in range(1, self.N):
            mt.append((1812433253 * (mt[i - 1] ^ (mt[i - 1] >> 30)) + i) & 0xFFFFFFFF)
        self.mt, self.index = mt, self.N

    def _init_by_array(self, key):
        self._init_genrand(19650218)
        mt, N, i, j = self.mt, self.N, 1, 0
        for _ in range(max(N, len(key))):
            mt[i] = ((mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1664525)) + key[j] + j) & 0xFFFFFFFF
            i, j = i + 1, j + 1
            if i >= N:
                mt[0], i = mt[N - 1], 1
            if j >= len(key):
                j = 0
        for _ in range(N - 1):
            mt[i] = ((mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1566083941)) - i) & 0xFFFFFFFF
            i += 1
            if i >= N:
                mt[0], i = mt[N - 1], 1
        mt[0] = 0x80000000

    def genrand(self):
        """One 32-bit output."""
        if self.index >= self.N:
            mt, N, M = self.mt, self.N, self.M
            for k in range(N):
                y = (mt[k] & 0x80000000) | (mt[(k + 1) % N] & 0x7FFFFFFF)
                mt[k] = mt[(k + M) % N] ^ (y >> 1) ^ (0x9908B0DF if y & 1 else 0)
            self.index = 0
        y = self.mt[self.index]
        self.index += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        return y ^ (y >> 18)

    def random(self):
        a, b = self.genrand() >> 5, self.genrand() >> 6
        return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0)

    def getrandbits(self, k):
        """k bits, 1 <= k <= 32 (no larger k is used)."""
        return self.genrand() >> (32 - k)

    def choice_index(self, n):
        """The index that random.choice picks in a sequence of length n."""
        k = n.bit_length()
        r = self.getrandbits(k)
        while r >= n:
            r = self.getrandbits(k)
        return r

    def choices_index(self, weights, k=1):
        """The k indices that random.choices(population, weights=weights, k=k) picks."""
        cumulative, total = [], None
        for w in weights:
            total = w if total is None else total + w
            cumulative.append(total)
        total = cumulative[-1] + 0.0
        hi = len(weights) - 1
        return [bisect_right(cumulative, self.random() * total, 0, hi) for _ in range(k)]

    def choices_index_uniform(self, n, k=1):
        """The k indices that random.choices(population, k=k) picks without weights."""
        return [math.floor(self.random() * float(n)) for _ in range(k)]


def bisect_right(a, x, lo, hi):
    while lo < hi:
        mid = (lo + hi) // 2
        if x < a[mid]:
            hi = mid
        else:
            lo = mid + 1
    return lo


if __name__ == "__main__":
    import random

    cases = 0
    source = random.Random(1)

    def number():
        kind = source.randrange(6)
        x = source.random()
        return (x, x * 1e-17, -x, x * 10 ** source.randrange(-300, 300), 0.0, 1 / (1 + source.randrange(50)))[kind]

    for _ in range(40_000):
        values = [number() for _ in range(source.randrange(0, 40))]
        assert fsum(values).hex() == math.fsum(values).hex(), values
        assert float(py_sum(values)).hex() == float(sum(values)).hex(), values
        mixed = [source.randrange(5) if source.random() < 0.2 else v for v in values]
        assert float(py_sum(mixed)).hex() == float(sum(mixed)).hex(), mixed
        for v in values:
            assert float_hex(v) == v.hex(), v
        cases += 3 + len(values)
    for i in range(400):
        seed = (f"episode/{i}/world", hashlib.sha256(str(i).encode()).hexdigest(), i, 0, i << 40)[i % 5]
        mine, theirs = Random(seed), random.Random(seed)
        for _ in range(200):
            n = source.randrange(1, 70)
            weights = [source.random() for _ in range(n)]
            assert mine.random() == theirs.random()
            assert mine.choice_index(n) == theirs.choice(range(n))
            assert mine.choices_index(weights, 3) == theirs.choices(range(n), weights=weights, k=3)
            assert mine.choices_index_uniform(n, 2) == theirs.choices(range(n), k=2)
            assert mine.getrandbits(1 + n % 32) == theirs.getrandbits(1 + n % 32)
            cases += 5
    print(f"{cases} cases equal CPython's")
