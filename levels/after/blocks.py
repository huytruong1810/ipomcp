"""Reads the files of the levels experiment strictly (annex 3, sections 2 and 3). A saved number is read as a double and used as an exact fraction. Standard library only."""
import json, math, os
from fractions import Fraction as F

PLANNERS = ('full', 'one', 'one or noise', 'zero', 'noise', 'random')
WEIGHTS = {'1': F(1), '3/4': F(3, 4), '1/2': F(1, 2), '9/29': F(9, 29), '1/4': F(1, 4), '0': F(0)}
BLOCKS = {'base': tuple(WEIGHTS), 'variation': ('9/29',)}
DOMAINS = ('tiger', 'uav', 'pe')
RETURNS, PROBABILITIES = F('0.000001'), F('0.000000001')
FIELDS = {'problem', 'horizon', 'variation', 'planner', 'w', 'by_type', 'mean', 'ties', 'lost', 'rescue', 'value'}
SIZES = {'by_type': 3, 'ties': 2, 'lost': 2}


class Bad(Exception):
    """Something that does not pass. The text names no return."""


def once(pairs):
    out = dict(pairs)
    if len(out) != len(pairs): raise Bad('a field is there twice')
    return out


def no_constant(name): raise Bad('a number that is not finite')


def parse(text):
    try: return json.loads(text, object_pairs_hook=once, parse_constant=no_constant)
    except ValueError: raise Bad('a line that is no JSON') from None


def number(x):
    if type(x) not in (int, float): raise Bad('a number of another type')
    x = float(x)
    if not math.isfinite(x): raise Bad('a number that is not finite')
    return F(x)


def types(w):
    """The true weights of noise, level 0 and level 1."""
    w = WEIGHTS[w]
    return 2 * (1 - w) / 5, 3 * (1 - w) / 5, w


def line(text, problem, horizon, variation):
    x = parse(text)
    if type(x) is not dict or set(x) != FIELDS: raise Bad('other fields')
    if type(x['horizon']) is not int or type(x['variation']) is not bool or (x['problem'], x['horizon'], x['variation']) != (problem, horizon, variation): raise Bad('a line of another block')
    if type(x['planner']) is not str or type(x['w']) is not str: raise Bad('a key of another type')
    for name, n in SIZES.items():
        if type(x[name]) is not list or len(x[name]) != n: raise Bad('a list of another length')
        x[name] = [number(v) for v in x[name]]
    for name in ('mean', 'rescue'): x[name] = number(x[name])
    if (x['value'] is None) != (x['planner'] == 'random'): raise Bad('null in the wrong place')
    if x['value'] is not None: x['value'] = number(x['value'])
    return x


def check(rows, block):
    """Checks 2 to 9 of annex 3, section 3, from the saved numbers alone."""
    near = lambda a, b, by=RETURNS: abs(a - b) <= by

    def hold(ok, n, key):
        if not ok: raise Bad(f'check {n} at {key}')
    for key, x in rows.items():
        planner, w = key; noise, zero, one = types(w); by = x['by_type']; own = None
        if planner == 'full': own = x['mean']
        elif planner == 'one': own = by[2]
        elif planner == 'zero': own = by[1]
        elif planner == 'noise': own = by[0]
        elif planner == 'one or noise': v = one / (one + noise); own = (1 - v) * by[0] + v * by[2]
        hold(own is None or near(x['value'], own), 2, key)
        hold(near(x['mean'], noise * by[0] + zero * by[1] + one * by[2]), 3, key)
        hold(all(v <= rows['full', w]['value'] + RETURNS for v in (x['mean'], *x['ties'], x['rescue'])), 4, key)
        hold(x['ties'][0] - RETURNS <= x['mean'] <= x['ties'][1] + RETURNS, 5, key)
        hold(planner != 'random' or all(near(t, x['mean']) for t in x['ties']), 5, key)
        first = rows[planner, BLOCKS[block][0]]
        hold(planner not in ('one', 'zero', 'noise', 'random') or all(map(near, by, first['by_type'])), 7, key)
        hold(planner in ('one', 'zero') or x['lost'][0] == 0, 8, key)
        hold((w != '0' and block == 'base') or x['lost'][1] == 0, 8, key)
        hold(all(-PROBABILITIES <= p <= 1 + PROBABILITIES for p in x['lost']), 1, key)
        hold(x['rescue'] >= x['mean'] - RETURNS and (x['lost'][0] > 0 or near(x['rescue'], x['mean'])), 9, key)
    if block == 'base':
        for a, b, w in (('one', 'full', '1'), ('one or noise', 'full', '1'), ('one or noise', 'noise', '0')):
            p, q = rows[a, w], rows[b, w]
            hold(all(d <= by for d, by in differences(p, q)), 6, (a, w))


def differences(p, q):
    """(difference, allowance) for each number of two lines; null only with null."""
    for name in ('by_type', 'ties', 'lost'):
        for a, b in zip(p[name], q[name]): yield abs(a - b), PROBABILITIES if name == 'lost' else RETURNS
    for name in ('mean', 'rescue', 'value'):
        if p[name] is None or q[name] is None:
            if p[name] is not q[name]: yield F(1), F(0)
        else: yield abs(p[name] - q[name]), RETURNS


def block(folder, problem, horizon, name):
    """The lines of one finished block, (planner, w) -> line; None if there is no such file."""
    path = os.path.join(folder, f'{problem}.{name}.jsonl')
    if not os.path.exists(path): return None
    rows = {}
    try:
        with open(path, encoding='ascii') as f: text = f.read()
        if not text.endswith('\n'): raise Bad('the last line is cut')
        for t in text[:-1].split('\n'):
            x = line(t, problem, horizon, name == 'variation'); key = x['planner'], x['w']
            if key in rows: raise Bad(f'the key {key} is there twice')
            rows[key] = x
        if set(rows) != {(p, w) for p in PLANNERS for w in BLOCKS[name]}: raise Bad('a key is missing or does not belong here')
        check(rows, name)
    except Bad as e: raise Bad(f'{problem}, {name}: {e}') from None
    return rows


def added(folder, problem, horizon, name):
    """What a rescue adds, summed up directly where agent 0 gets lost, for the keys in which it can get lost."""
    out = {}
    with open(os.path.join(folder, f'{problem}.{name}.added'), encoding='ascii') as f:
        for t in f:
            x = parse(t)
            if (x['problem'], x['horizon'], x['variation']) != (problem, horizon, name == 'variation') or (x['planner'], x['w']) in out: raise Bad(f'{problem}, {name}: the file of the improvements')
            out[x['planner'], x['w']] = number(x['lost']), number(x['added'])
    return out


def problems(path):
    with open(path, encoding='ascii') as f: out = [parse(t) for t in f]
    if len({x['id'] for x in out}) != len(out): raise Bad('a problem is there twice')
    return out


def stops(folder, horizon):
    """(problem, block) -> the limit that stopped its last attempt, from attempts.jsonl. An attempt that ended otherwise without a block is no recorded stop."""
    out = {}; path = os.path.join(folder, 'attempts.jsonl')
    if not os.path.exists(path): return out
    with open(path, encoding='ascii') as f:
        for t in f:
            x = parse(t)
            if x['horizon'] != horizon: raise Bad('an attempt with another horizon')
            key = x['problem'], x['block']; out.pop(key, None)
            if not x['ended'] and x['limit'] in ('memory', 'terms'): out[key] = x['limit']
    return out


def state(folder, ids, horizon, name):
    """(blocks by problem, stops by problem). A block that is missing without a recorded stop does not pass."""
    got, gone, noted = {}, {}, stops(folder, horizon)
    for i in ids:
        rows = block(folder, i, horizon, name)
        if rows is not None: got[i] = rows
        elif (i, name) in noted: gone[i] = noted[i, name]
        else: raise Bad(f'{i}, {name}: missing without a recorded stop')
    return got, gone
