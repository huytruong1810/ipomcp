"""Tests of the driver, the comparing program and the program for the numbers, on invented lines and with a stand-in for the planner. No game is played here."""
import contextlib, io, json, math, os, random, shutil, statistics, sys, tempfile
import blocks, compare, drive, paper_numbers, same_numbers

T = tempfile.mkdtemp(); done = 0; W = {'1': 1.0, '3/4': .75, '1/2': .5, '9/29': 9 / 29, '1/4': .25, '0': 0.0}; ORDER = blocks.PLANNERS


def say(ok, what):
    global done; done += 1
    if not ok: print('WRONG', what); sys.exit(1)


def quiet(f, *a):
    """(what it returns, or the text it ends with; what it prints)"""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try: r = f(*a)
        except SystemExit as e: r = e.code
    return r, out.getvalue()


def invented(rng, name, h, variation):
    """Lines that pass every check, with random returns."""
    kind = {'random': [rng.uniform(-9, -5) for _ in range(3)], 'noise': [rng.uniform(2, 3), rng.uniform(0, 1), rng.uniform(-3, 0)], 'zero': [rng.uniform(0, 1), rng.uniform(2, 3), rng.uniform(-3, 0)], 'one': [rng.uniform(-3, 0), rng.uniform(-3, 0), rng.uniform(2, 3)]}
    mixed = [2.0, rng.uniform(-1, 1), 2.0]; out = []; p1, p2 = rng.uniform(0, .5), rng.uniform(0, .5)
    for p in ORDER:
        for w in (['9/29'] if variation else W):
            v = W[w]; t = [2 * (1 - v) / 5, 3 * (1 - v) / 5, v]
            by = kind.get(p) or {'1': kind['one'], '0': kind['noise']}.get(w, mixed)
            if p == 'full': by = kind['one'] if w == '1' else [max(kind[q][k] for q in ('noise', 'zero', 'one')) for k in range(3)]
            mean = sum(a * b for a, b in zip(t, by)); lost = [0.0, 0.0]; more = 0.0; ties = [mean, mean]; value = None
            if p in ('one', 'zero') and w != '1': lost[0] = p1; more = rng.uniform(0, 1e-3)
            if w != '0' and not variation: lost[1] = p2 if p not in ('full', 'one or noise') or w not in ('1',) else p2
            if p == 'one' and w != '1': ties = [mean - rng.uniform(0, 1e-3), mean + rng.uniform(0, 1e-3)]
            if p == 'full': value = mean
            elif p != 'random': q = v / (v + 2 * (1 - v) / 5); value = {'one': by[2], 'zero': by[1], 'noise': by[0]}.get(p, (1 - q) * by[0] + q * by[2])
            out.append({'problem': name, 'horizon': h, 'variation': variation, 'planner': p, 'w': w, 'by_type': by, 'mean': mean, 'ties': ties, 'lost': lost, 'rescue': mean + more, 'value': value})
    return out


def save(folder, name, block, lines):
    with open(f'{folder}/{name}.{block}.jsonl', 'w') as f: f.writelines(json.dumps(x) + '\n' for x in lines)
    with open(f'{folder}/{name}.{block}.added', 'w') as f: f.writelines(json.dumps({**{k: x[k] for k in ('problem', 'horizon', 'variation', 'planner', 'w')}, 'lost': x['lost'][0], 'added': x['rescue'] - x['mean']}) + '\n' for x in lines if x['lost'][0] > 0)


def world(seed):
    folder = f'{T}/w{seed}'; os.makedirs(folder); rng = random.Random(seed); data = {}; every = []
    for d in blocks.DOMAINS:
        os.makedirs(f'{folder}/{d}')
        for i in range(48):
            n = f'{d}-{i:02d}'; every.append({'id': n, 'domain': d, 'second': i % 4 == 0})
            for b in blocks.BLOCKS: data[n, b] = invented(rng, n, 3, b == 'variation'); save(f'{folder}/{d}', n, b, data[n, b])
    with open(f'{folder}/problems', 'w') as f: f.writelines(json.dumps(x) + '\n' for x in every)
    return folder, data


def close(a, b): return a is None and b is None or abs(a - b) <= 1e-9 * max(1, abs(a), abs(b))


def by_hand(domain, ids, data, block, w, more_missing):
    """The formulas again, in doubles and with another library."""
    x = {i: {l['planner']: l for l in data[i, block] if l['w'] == w} for i in ids}; av = lambda f: statistics.fmean(f(x[i]) for i in ids)
    loss = [x[i]['full']['mean'] - x[i]['one']['mean'] for i in ids]; gain = av(lambda r: r['full']['mean'] - r['random']['mean']); held = {p: av(lambda r: r[p]['mean']) for p in ('one', 'zero', 'noise')}
    if more_missing: se = None
    elif domain == 'pe': se = math.sqrt(sum(statistics.variance(loss[k:k + 4]) / 4 for k in range(0, 48, 4))) / 12
    else: se = statistics.stdev(loss) / math.sqrt(48)
    b = {'tiger': 399.35, 'uav': 64.2625, 'pe': 102.8525}[domain]; m = more_missing
    return {'loss': statistics.fmean(loss), 'gain': gain, 'standard error': se, 'percentage': 100 * statistics.fmean(loss) / gain, 'one level for the domain': max(held.values()), 'one level for each problem': av(lambda r: max(r[p]['mean'] for p in held)),
            'bounds': [(sum(loss) - m * 6e-7) / 48 - 1e-6, (sum(loss) + m * b) / 48 + 1e-6] if m else None, 'loss from ties': [av(lambda r: r['full']['mean'] - r['one']['ties'][1]), av(lambda r: r['full']['mean'] - r['one']['ties'][0])],
            'problems with a loss': sum(v > 1e-6 for v in loss), 'names': [p for p in held if held[p] >= max(held.values()) - 1e-6],
            'rescue': (lambda l: av(lambda r: r['one']['rescue'] - r['one']['mean']) / l if l else None)(av(lambda r: r['one']['lost'][0]))}


def numbers(folder, out, domains=blocks.DOMAINS):
    r, text = quiet(paper_numbers.main, f'{folder}/problems', out, *[f'{d}:3:{folder}/{d}' for d in domains]); return r, text, json.load(open(out)) if r == 0 else None


def hold(got, right, what):
    for k in ('loss', 'gain', 'standard error', 'percentage', 'one level for the domain', 'one level for each problem'): say(close(got[k], right[k]), f'{what}: {k}')
    for k in ('bounds', 'loss from ties'): say(right[k] is None and got[k] is None or all(map(close, got[k], right[k])), f'{what}: {k}')
    say(got['problems with a loss'] == right['problems with a loss'] and got['its names'] == right['names'], f'{what}: counts'); say(right['rescue'] is None and got['rows']['one']['rescue adds per lost game'] is None or abs(got['rows']['one']['rescue adds per lost game'] - right['rescue']) < 1e-9, f'{what}: rescue')


def gone(folder, d, i, block, limit='memory'):
    for e in ('jsonl', 'added'): os.remove(f'{folder}/{d}/{i}.{block}.{e}')
    if limit:
        with open(f'{folder}/{d}/attempts.jsonl', 'a') as f: f.write(json.dumps({'problem': i, 'horizon': 3, 'block': block, 'ended': False, 'limit': limit}) + '\n')


# the numbers
folder, data = world(1); r, text, got = numbers(folder, f'{T}/n1'); say(r == 0, f'numbers: {text}')
for d in blocks.DOMAINS:
    ids = [f'{d}-{i:02d}' for i in range(48)]
    for w in W: hold(got[d]['w'][w], by_hand(d, ids, data, 'base', w, 0), f'{d} {w}')
    hold(got[d]['variation']['with'], by_hand(d, ids, data, 'variation', '9/29', 0), f'{d} variation')
say(got['tiger']['w']['1']['loss'] == 0 and got['tiger']['w']['1']['same policy by construction'] is True and got['tiger']['w']['1']['unresolved in sign'] == 48, 'w = 1')
for i in ('uav-03', 'uav-40'): gone(folder, 'uav', i, 'base'); gone(folder, 'uav', i, 'variation')
gone(folder, 'uav', 'uav-07', 'variation'); gone(folder, 'pe', 'pe-05', 'base'); gone(folder, 'pe', 'pe-05', 'variation')
r, text, got = numbers(folder, f'{T}/n2'); say(r == 0, f'numbers with missing blocks: {text}')
ids = [f'uav-{i:02d}' for i in range(48) if i not in (3, 40)]; fewer = [i for i in ids if i != 'uav-07']
hold(got['uav']['w']['1/2'], by_hand('uav', ids, data, 'base', '1/2', 2), 'two missing'); hold(got['uav']['variation']['with'], by_hand('uav', fewer, data, 'variation', '9/29', 3), 'variation, three missing'); hold(got['uav']['variation']['without, same problems'], by_hand('uav', fewer, data, 'base', '9/29', 3), 'base numbers of the variation')
hold(got['pe']['w']['0'], by_hand('pe', [f'pe-{i:02d}' for i in range(48) if i != 5], data, 'base', '0', 1), 'pe, one missing'); say(got['pe']['pairs'] == [4, 3] + [4] * 10 and got['uav']['pairs'] is None and got['uav']['missing'] == ['uav-03', 'uav-40'] and got['uav']['variation']['missing'] == ['uav-03', 'uav-07', 'uav-40'], 'pairs and missing')
d = json.load(open(f'{T}/n2.direct')); say(set(d) == set(got) and all(set(d[k]['w'][w]) == {p for p in ORDER if got[k]['w'][w]['rows'][p]['rescue adds per lost game'] is not None} for k in got for w in W) and close(d['uav']['w']['1/2']['one'], got['uav']['w']['1/2']['rows']['one']['rescue adds per lost game']) and 'direct' not in json.dumps(got), 'the direct sums')
say(quiet(same_numbers.main, f'{T}/n1', f'{T}/n1')[0] is False, 'the same numbers'); say(quiet(same_numbers.main, f'{T}/n1', f'{T}/n2')[0] is True, 'other numbers')
x = json.load(open(f'{T}/n1')); x['pe']['w']['0']['loss'] += 2e-9; json.dump(x, open(f'{T}/n3', 'w')); r, text = quiet(same_numbers.main, f'{T}/n1', f'{T}/n3'); say(r and ' 1 differ' in text, 'a number that is off by 2e-9')
say(numbers(folder, f'{T}/n4', ())[0] == 0 and paper_numbers.root(blocks.F(1, 4)) == .5 and paper_numbers.root(blocks.F(2)) == math.sqrt(2) and close(paper_numbers.root(blocks.F(1, 10 ** 30)) * 1e15, 1), 'the root')

# faults in the lines: (what, change of the lines of tiger-00, base block, where it has to be noticed)
def at(lines, p, w): return next(x for x in lines if x['planner'] == p and x['w'] == w)
def change(p, w, k, f):
    def do(lines): at(lines, p, w)[k] = f(at(lines, p, w)[k])
    return do
FAULTS = [('value of full', change('full', '1/2', 'value', lambda v: v + 2e-6), 'check 2'), ('value of one or noise', change('one or noise', '1/2', 'value', lambda v: v - 2e-6), 'check 2'), ('mean of random', change('random', '1/4', 'mean', lambda v: v + 2e-6), 'check'),
          ('ceiling', change('noise', '1/2', 'rescue', lambda v: v + 50), 'check 4'), ('ties on one side', change('one', '1/2', 'ties', lambda v: [v[1] + 1e-5, v[1] + 2e-5]), 'check 5'), ('ties of random', change('random', '1/2', 'ties', lambda v: [v[0] - 1e-5, v[1]]), 'check 5'),
          ('one at w = 1', change('one', '1', 'lost', lambda v: [v[0], v[1] + 1e-6]), 'check 6'), ('by_type changes with w', change('zero', '1/4', 'by_type', lambda v: [v[0], v[1], v[2] + 2e-6]), 'check'), ('full gets lost', change('full', '1/2', 'lost', lambda v: [1e-300, v[1]]), 'check 8'),
          ('j lost at w = 0', change('zero', '0', 'lost', lambda v: [v[0], 1e-300]), 'check 8'), ('rescue below mean', change('one', '1/2', 'rescue', lambda v: v - 1), 'check 9'), ('null', change('one', '1/2', 'value', lambda v: None), 'null'), ('number for random', change('random', '1/2', 'value', lambda v: 0.0), 'null'),
          ('text as a number', change('one', '1/2', 'mean', str), 'type'), ('true as a number', change('one', '1/2', 'mean', lambda v: True), 'type'), ('two types only', change('one', '1/2', 'by_type', lambda v: v[:2]), 'length'), ('not finite', change('one', '1/2', 'mean', lambda v: math.nan), 'finite'),
          ('another horizon', change('one', '1/2', 'horizon', lambda v: 2), 'another block'), ('line twice', lambda l: l.append(l[-1]), 'twice'), ('line missing', lambda l: l.pop(), 'missing'), ('one line replaced by another', lambda l: l.__setitem__(3, l[4]), 'twice'),
          ('field missing', lambda l: l[2].pop('rescue'), 'fields'), ('field added', lambda l: l[2].__setitem__('note', 1), 'fields'), ('loss below zero', lambda l: None, '')]
folder, data = world(2)
for what, do, where in FAULTS[:-1]:
    lines = json.loads(json.dumps(data['tiger-00', 'base'])); do(lines); save_ok = [x if 'lost' in x and 'rescue' in x and isinstance(x['mean'], float) else {**x, 'lost': [0, 0]} for x in lines]
    with open(f'{folder}/tiger/tiger-00.base.jsonl', 'w') as f: f.writelines(json.dumps(x) + '\n' for x in lines)
    r, text, _ = numbers(folder, f'{T}/f', ('tiger',)); say(r == 1 and where in text, f'{what} is not noticed by {where}: {text}')
    r, text = quiet(compare.main, 'final', f'{folder}/problems', f'{T}/c0', f'tiger:3:{folder}/tiger:{folder}/tiger'); say(r == 1 and where in text, f'{what}, comparing')
p = f'{folder}/tiger/tiger-00.base.jsonl'; save(f'{folder}/tiger', 'tiger-00', 'base', data['tiger-00', 'base']); good = open(p).read()
for what, text_ in (('field twice', good.replace('"mean":', '"mean": 1.0, "mean":', 1)), ('cut', good[:-1]), ('no JSON', good.replace('{', '', 1)), ('empty line', good + '\n')):
    open(p, 'w').write(text_); say(numbers(folder, f'{T}/f', ('tiger',))[0] == 1, f'{what} is not noticed')
open(p, 'w').write(good); say(numbers(folder, f'{T}/n5', ('tiger',))[0] == 0, 'the healthy file')
lines = json.loads(json.dumps(data['tiger-00', 'base']))
for x in lines:
    if x['planner'] == 'one' and x['lost'][0]: x['lost'][0] *= .5
with open(p, 'w') as f: f.writelines(json.dumps(x) + '\n' for x in lines)
say('improvements' in numbers(folder, f'{T}/f', ('tiger',))[1], 'improvements of another run'); open(p, 'w').write(good)
b = blocks.block(f'{folder}/tiger', 'tiger-00', 3, 'base'); b['full', '1/2']['mean'] -= 50
try: paper_numbers.one_w('tiger', 3, ['tiger-00'], {'tiger-00': b}, {'tiger-00': blocks.added(f'{folder}/tiger', 'tiger-00', 3, 'base')}, '1/2', False); say(False, 'a loss below zero')
except blocks.Bad as e: say('below zero' in str(e), 'a loss below zero')

# comparing
shutil.copytree(folder, f'{T}/second'); two = f'{T}/second'; args = lambda kind, out: (compare.main, kind, f'{folder}/problems', f'{T}/{out}', *[f'{d}:3:{folder}/{d}:{two}/{d}' for d in blocks.DOMAINS])
r, text = quiet(*args('final', 'c1')); say(r == 0 and text.count('12 of 12') == 3 and text.count('504 lines, 4956 numbers, 0 differ') == 3, text)
shift = json.loads(json.dumps(data['uav-04', 'base'])); at(shift, 'one', '1/2')['ties'][0] -= 2e-6; save(f'{two}/uav', 'uav-04', 'base', shift); r, text = quiet(*args('final', 'c2'))
say(r == 1 and '1 differ' in text and '11 of 12' in text and [json.loads(t) for t in open(f'{T}/c2/differ.jsonl')] == [{'problem': 'uav-04', 'horizon': 3, 'block': 'base', 'planner': 'one', 'w': '1/2', 'numbers': 1}], 'a difference of 2e-6')
at(shift, 'one', '1/2')['ties'][0] += 1.5e-6; save(f'{two}/uav', 'uav-04', 'base', shift); say(quiet(*args('final', 'c3'))[0] == 0, 'a difference of 5e-7 passes'); save(f'{two}/uav', 'uav-04', 'base', data['uav-04', 'base'])
gone(two, 'uav', 'uav-08', 'variation', None); r, text = quiet(*args('final', 'c4')); say(r == 1 and 'without a recorded stop' in text, 'missing without a stop')
gone(two, 'uav', 'uav-12', 'variation'); open(f'{two}/uav/attempts.jsonl', 'a').write(json.dumps({'problem': 'uav-08', 'horizon': 3, 'block': 'variation', 'ended': False, 'limit': None}) + '\n'); say(quiet(*args('final', 'c5'))[0] == 1, 'an attempt that ended by itself is no stop')
open(f'{two}/uav/attempts.jsonl', 'a').write(json.dumps({'problem': 'uav-08', 'horizon': 3, 'block': 'variation', 'ended': False, 'limit': 'memory'}) + '\n'); r, text = quiet(*args('final', 'c6')); say(r == 0 and 'variation 10;' in text, 'two stops')
for i in ('uav-00', 'uav-04', 'uav-16', 'uav-20', 'uav-24'): gone(two, 'uav', i, 'base'); gone(two, 'uav', i, 'variation')
r, text = quiet(*args('final', 'c7')); say(r == 0 and "'base': False" in text, 'fewer than eight'); say(json.load(open(f'{T}/c7/summary.json'))[1]['enough'] == {'base': False, 'variation': False}, 'fewer than eight, file')

gone(two, 'pe', 'pe-04', 'base'); r, text = quiet(*args('final', 'c8')); say(r == 0 and json.load(open(f'{T}/c8/summary.json'))[2]['problems'] == {'base': 11, 'variation': 11}, 'a variation without its base block is not counted')

# the driver, with a stand-in that is told by a file how each attempt ends
stand_in = f'{T}/stand_in.py'
open(stand_in, 'w').write(f'''import json, sys, os, shutil
_, _, kind, path, name, h, folder, run, attempt = sys.argv
plan = json.load(open({T!r} + '/plan')); how = plan.get(f'{{name}} {{h}} {{attempt}}', 'ends'); open({T!r} + '/calls', 'a').write(f'{{name}} {{h}} {{attempt}} {{how}}\\n')
if how == 'dies': sys.exit(1)
ended = {{'ends': ['base', 'variation'], 'differs': ['base', 'variation'], 'variation stops': ['base']}}.get(how, [])
for b in ended:
    for l in open({T!r} + f'/made/{{name}}.{{b}}'):
        x = json.loads(l); x['horizon'] = int(h)
        open(f'{{folder}}/{{name}}.{{b}}.jsonl', 'a').write(json.dumps(x) + ('  ' if how == 'differs' else '') + '\\n')
    for e in ('added', 'flags'): open(f'{{folder}}/{{name}}.{{b}}.{{e}}', 'w')
with open(f'{{folder}}/attempts.jsonl', 'a') as f:
    for b in ('base', 'variation'): f.write(json.dumps({{'problem': name, 'horizon': int(h), 'block': b, 'run': run, 'attempt': int(attempt), 'ended': b in ended, 'limit': None if b in ended or how == 'fault' else how if how == 'terms' else 'memory', 'reason': 'exit 1' if how == 'fault' else None}}) + '\\n')
''')
os.makedirs(f'{T}/made'); rng = random.Random(3)
for i in range(48):
    for b in blocks.BLOCKS: open(f'{T}/made/tiger-{i:02d}.{b}', 'w').writelines(json.dumps(x) + '\n' for x in invented(rng, f'tiger-{i:02d}', 3, b == 'variation'))
for k, n in (('pilot', 12), ('final', 48)): open(f'{T}/{k}', 'w').writelines(json.dumps({'id': f'tiger-{i:02d}', 'domain': 'tiger'}) + '\n' for i in range(n))


def drives(kind, root, plan, h=3, alone=False):
    os.environ['ALONE'] = str(int(alone))
    json.dump(plan, open(f'{T}/plan', 'w')); open(f'{T}/calls', 'w').close()
    r, text = quiet(lambda: drive.main(stand_in, kind, f'{T}/{kind}', f'{T}/{root}', 'tiger', h, prefix=(sys.executable, '-B'))); return r, text, open(f'{T}/calls').read().splitlines()


r, text, calls = drives('pilot', 'r1', {}); say(r == 0 and len(calls) == 12 and 'H 3: 12 problems, base blocks 12, variations 12, stopped by a limit 0' in text, 'trial'); say(drives('pilot', 'r1', {})[2] == [], 'a second start does nothing again')
r, text, calls = drives('pilot', 'r2', {'tiger-05 3 1': 'memory', 'tiger-02 2 1': 'variation stops'}); say(r == 0 and len(calls) == 6 + 3 + 12 and calls[-1].startswith('tiger-11 1') and 'H 1: 12 problems' in text, 'the horizon goes down after one stop, also of the variation'); r, text, calls = drives('pilot', 'r2', {}); say(calls == [] and 'H 1: 12' in text, 'the record of the stop holds')
r, text, calls = drives('pilot', 'r3', {f'tiger-00 {h} 1': 'terms' for h in (1, 2, 3)}); say(r == 1 and len(calls) == 3 and 'no horizon' in text, 'no horizon left')
plan = {'tiger-05 3 1': 'memory', 'tiger-06 3 1': 'terms', 'tiger-07 3 1': 'memory', 'tiger-07 3 2': 'memory', 'tiger-08 3 1': 'variation stops'}
r, text, calls = drives('final', 'r4', plan); say(r == 2 and len(calls) == 48 and 'to be repeated alone 3' in text, f'final, first pass: {text}'); say(drives('final', 'r4', plan)[2] == [], 'no repeat unless alone')
r, text, calls = drives('final', 'r4', plan, alone=True); say(r == 0 and calls == ['tiger-05 3 2 ends', 'tiger-07 3 2 memory', 'tiger-08 3 2 ends'] and 'base blocks 46, variations 46, stopped by a limit 2' in text, f'final: {text}'); say(drives('final', 'r4', plan, alone=True)[2] == [], 'one repeat only')
say(drives('final', 'r4', {})[2] == [], 'final, second start')
say(drives('final', 'r5', {f'tiger-{i:02d} 3 1': 'terms' for i in range(4)})[0] == 0 and drives('final', 'r6', {f'tiger-{i:02d} 3 1': 'terms' for i in range(5)})[0] == 1, 'four and five missing')
plan = {'tiger-01 3 1': 'variation stops', 'tiger-01 3 2': 'differs'}; drives('final', 'r7', plan); r, text, calls = drives('final', 'r7', plan, alone=True); say('differs' in str(r) and len(calls) == 1, 'a repeated block that differs')
r, text, calls = drives('final', 'r8', {'tiger-01 3 1': 'fault'}); say('fault' in str(r) and len(calls) == 2, 'a fault stops everything'); r, text, calls = drives('final', 'r8', {}); say(r == 0 and len(calls) == 47 and 'stopped by a limit 0' in text, 'an interrupted attempt is made again'); r, text, calls = drives('final', 'r9', {'tiger-01 3 1': 'dies'}); say('no record' in str(r) and len(calls) == 2, 'no record')
say(oct(os.stat(f'{T}/r4').st_mode)[-3:] == '700', 'closed folder')
shutil.rmtree(T); print(f'{done} tests, 0 wrong; {len(FAULTS) - 1 + 6} planted faults noticed')
