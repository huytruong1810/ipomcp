"""paper_numbers.py PROBLEMS OUT DOMAIN:H:FOLDER[:novariation] ...   the numbers of the paper (annex 3, section 5) from the final blocks of the first program. Reviewer.
All sums, quotients and comparisons are made with exact fractions of the saved doubles; a number becomes a double when it is written. OUT is one new JSON file in the form that both authors use (item 077).
OUT.direct holds what only this program has: the rescue per lost game summed up directly, by domain, set, w and row. Prints counts only."""
import json, math, sys
from fractions import Fraction as F
from blocks import BLOCKS, PLANNERS, RETURNS, Bad, added, problems, state

ALL = 48
TIES = F(6, 10 ** 7)


def largest_difference(domain, h):
    """B of section 7."""
    s = sum(F(19, 20) ** t for t in range(h))
    return {'tiger': 140 * s, 'uav': 50 + 5 * s, 'pe': 100 + s}[domain]


def root(x):
    """The square root of a fraction as the nearest double, up to one unit in the last place."""
    if x == 0: return 0.0
    k = max(0, 140 - (x.numerator.bit_length() - x.denominator.bit_length())) // 2 * 2
    return float(F(math.isqrt((x.numerator << k) // x.denominator), 1 << (k // 2)))


def standard_error(domain, losses):
    if domain != 'pe':
        mean = sum(losses) / ALL
        return root(sum((x - mean) ** 2 for x in losses) / (47 * 48))
    s = F(0)
    for k in range(12):
        four = losses[4 * k:4 * k + 4]; mean = sum(four) / 4
        s += sum((x - mean) ** 2 for x in four) / 3 / 4
    return root(s / 144)


def one_w(domain, horizon, ids, blocks, direct, w, same):
    """All numbers for one w over the problems `ids`, in the order of the draw."""
    n = len(ids); mean = lambda f: sum((f(blocks[i]) for i in ids), F(0)) / n
    row = lambda p: (lambda b: b[p, w])
    out = {'problems': n, 'rows': {}}
    for p in PLANNERS:
        x = row(p); lost = mean(lambda b: x(b)['lost'][0]); more = mean(lambda b: x(b)['rescue'] - x(b)['mean'])
        summed = sum((direct[i].get((p, w), (0, F(0)))[1] for i in ids), F(0)) / n
        for i in ids:
            if (blocks[i][p, w]['lost'][0] > 0) != ((p, w) in direct[i]) or direct[i].get((p, w), (0, 0))[0] != max(blocks[i][p, w]['lost'][0], 0): raise Bad(f'{i}: the file of the improvements does not belong to the block')
        out['rows'][p] = {'return': mean(lambda b: x(b)['mean']), 'by type': [mean(lambda b: x(b)['by_type'][k]) for k in range(3)],
                          'ties': [mean(lambda b: x(b)['ties'][k]) for k in range(2)], 'lost': [lost, mean(lambda b: x(b)['lost'][1])], 'rescue adds': more,
                          'rescue adds per lost game': more / lost if lost > 0 else None}
        if lost > 0: out['rows'][p]['direct'] = summed / lost
    full, one, rand = row('full'), row('one'), row('random'); losses = [full(blocks[i])['mean'] - one(blocks[i])['mean'] for i in ids]
    for i, x in zip(ids, losses):
        if x < -RETURNS: raise Bad(f'{i}: a loss below zero at w = {w}; a fault of a program')
        if full(blocks[i])['mean'] - rand(blocks[i])['mean'] < -RETURNS: raise Bad(f'{i}: full belief below random at w = {w}; a fault of a program')
    loss = sum(losses) / n; gain = mean(lambda b: full(b)['mean'] - rand(b)['mean']); held = {p: out['rows'][p]['return'] for p in ('one', 'zero', 'noise')}; best = max(held.values())
    out.update({'loss': loss, 'loss from ties': [mean(lambda b: full(b)['mean'] - one(b)['ties'][1]), mean(lambda b: full(b)['mean'] - one(b)['ties'][0])],
                'standard error': standard_error(domain, losses) if n == ALL else None, 'problems with a loss': sum(x > RETURNS for x in losses),
                'unresolved in sign': sum(abs(x) <= RETURNS for x in losses), 'same policy by construction': same, 'gain': gain, 'percentage': 100 * loss / gain if gain > RETURNS else None,
                'one level for the domain': best, 'its names': [p for p, x in held.items() if best - x <= RETURNS],
                'one level for each problem': mean(lambda b: max(b[p, w]['mean'] for p in held)), 'bounds': None})
    if n < ALL:
        m, a = ALL - n, sum(losses); out['bounds'] = [(a - m * TIES) / ALL - RETURNS, (a + m * largest_difference(domain, horizon)) / ALL + RETURNS]
    return out


def domain_numbers(name, horizon, folder, ids, variation=True):
    base, gone = state(folder, ids, horizon, 'base'); direct = {i: added(folder, i, horizon, 'base') for i in base}; have = [i for i in ids if i in base]
    if len(ids) != ALL: raise Bad(f'{name}: {len(ids)} problems, not {ALL}')
    if len(gone) > 4: raise Bad(f'{name}: {len(gone)} base blocks are missing; the horizon has to go down')
    pairs = lambda some: [sum(ids[4 * k + j] in some for j in range(4)) for k in range(12)] if name == 'pe' else None
    out = {'horizon': horizon, 'problems': len(have), 'pairs': pairs(have), 'missing': [i for i in ids if i in gone], 'w': {w: one_w(name, horizon, have, base, direct, w, w == '1') for w in BLOCKS['base']}, 'variation': None}
    if variation:
        new, gone_2 = state(folder, ids, horizon, 'variation'); both = [i for i in have if i in new]; w = '9/29'
        if both:
            direct_2 = {i: added(folder, i, horizon, 'variation') for i in both}
            out['variation'] = {'problems': len(both), 'pairs': pairs(both), 'missing': [i for i in ids if i not in both], 'with': one_w(name, horizon, both, new, direct_2, w, False), 'without, same problems': one_w(name, horizon, both, base, direct, w, False)}
    return out


def plain(x):
    if isinstance(x, F): return float(x)
    if isinstance(x, dict): return {k: plain(v) for k, v in x.items()}
    return [plain(v) for v in x] if isinstance(x, list) else x


def apart(numbers):
    """Takes the directly summed rescue out of the numbers of one w: row -> number."""
    return {p: row.pop('direct') for p, row in numbers['rows'].items() if 'direct' in row}


def main(path, out, *folders):
    every = problems(path); got = {}
    for f in folders:
        name, horizon, folder, *no = f.split(':')
        try: got[name] = domain_numbers(name, int(horizon), folder, [x['id'] for x in every if x['domain'] == name], not no)
        except Bad as e: print(f'STOPS: {e}'); return 1
    direct = {k: {'w': {w: apart(x) for w, x in d['w'].items()}, 'variation': d['variation'] and {s: apart(d['variation'][s]) for s in ('with', 'without, same problems')}} for k, d in got.items()}
    with open(out + '.direct', 'x') as f: json.dump(plain(direct), f, indent=1, sort_keys=True); f.write('\n')
    with open(out, 'x') as f: json.dump(plain(got), f, indent=1, sort_keys=True); f.write('\n')
    print('; '.join(f"{k}: {v['problems']} problems, variation {v['variation'] and v['variation']['problems']}" for k, v in got.items())); return 0


if __name__ == '__main__': sys.exit(main(*sys.argv[1:]))
