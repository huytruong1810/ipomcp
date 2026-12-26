"""compare.py KIND PROBLEMS OUT DOMAIN:H:FIRST:SECOND ...   holds the blocks of the two programs against each other (annex 3, section 4; rules, section 7).
KIND is pilot, final or made. FIRST and SECOND are the folders of the two programs for this domain and horizon. OUT is a new folder: summary.json (counts only) and differ.jsonl (keys only).
Prints counts, never a number of a line. Ends with 0 only if everything passes."""
import json, os, sys
from blocks import BLOCKS, Bad, differences, problems, state


def domain(kind, every, name, horizon, first, second, differ):
    ids = [x['id'] for x in every if x['domain'] == name]; both = [x['id'] for x in every if x['domain'] == name and (kind != 'final' or x['second'])]
    out = {'domain': name, 'horizon': horizon, 'wanted': len(both), 'lines': 0, 'numbers': 0, 'differ': 0, 'stopped': {}}; agree = {}
    for block in BLOCKS:
        mine, gone = state(first, ids, horizon, block); theirs, gone_2 = state(second, both, horizon, block); agree[block] = []
        for who, g in (('first', gone), ('second', gone_2)): out['stopped'][f'{who}, {block}'] = g
        for i in both:
            if i not in mine or i not in theirs: continue
            wrong = 0
            for key, line in mine[i].items():
                pairs = list(differences(line, theirs[i][key])); bad = sum(d > by for d, by in pairs)
                out['lines'] += 1; out['numbers'] += len(pairs); out['differ'] += bad; wrong += bad
                if bad: differ.append({'problem': i, 'horizon': horizon, 'block': block, 'planner': key[0], 'w': key[1], 'numbers': bad})
            if not wrong: agree[block].append(i)
    base = agree['base']; variation = [i for i in agree['variation'] if i in base]; out['problems'] = {'base': len(base), 'variation': len(variation)}
    if kind == 'final': out['enough'] = {'base': len(base) >= 8, 'variation': len(variation) >= 8}
    else: out['enough'] = {'base': len(base) == len(both), 'variation': len(variation) == len(both)}
    return out


def main(kind, path, out, *folders):
    if kind not in ('pilot', 'final', 'made'): sys.exit('KIND is pilot, final or made')
    every = problems(path); differ, all_ = [], []
    for f in folders:
        name, horizon, first, second = f.split(':')
        try: all_.append(domain(kind, every, name, int(horizon), first, second, differ))
        except Bad as e: print(f'{name}: DOES NOT PASS, {e}'); return 1
    os.makedirs(out)
    with open(os.path.join(out, 'summary.json'), 'x') as f: json.dump(all_, f, indent=1)
    with open(os.path.join(out, 'differ.jsonl'), 'x') as f: f.writelines(json.dumps(d) + '\n' for d in differ)
    for d in all_:
        n = {k: len(v) for k, v in d['stopped'].items() if v}
        print(f"{d['domain']} H {d['horizon']}: {d['problems']['base']} of {d['wanted']} problems compared and equal, variation {d['problems']['variation']}; {d['lines']} lines, {d['numbers']} numbers, {d['differ']} differ; stopped {n or 'none'}; enough {d['enough']}")
    if differ: return 1
    return 0 if kind == 'final' or all(all(d['enough'].values()) for d in all_) else 1


if __name__ == '__main__': sys.exit(main(*sys.argv[1:]))
