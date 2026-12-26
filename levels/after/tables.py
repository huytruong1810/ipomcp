"""tables.py NUMBERS COMPARED OUT   tables (LaTeX), one sentence per domain, and the figure of the levels experiment.
NUMBERS is the file of paper_numbers.py after both authors' numbers agreed, NUMBERS.direct lies beside it; COMPARED is summary.json of compare.py for the final runs. OUT is a new folder.
A domain or variation with fewer than eight compared problems is left out and named. Nothing is worked out here except the last rounding. Needs matplotlib."""
import json, os, sys
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal as D

NAMES = {'tiger': 'Coordination tiger', 'uav': 'UAV reconnaissance', 'pe': 'Pursuit-Evasion'}
ROWS = {'full': 'full belief', 'one': 'level 1 only', 'one or noise': 'level 1 or noise', 'zero': 'level 0 only', 'noise': 'noise only', 'random': 'random'}
LONG = {'one or noise': 'level 1 or noise, conditioned prior'}
SHOWN = {'1': '1', '3/4': '0.75', '1/2': '0.5', '9/29': '0.31', '1/4': '0.25', '0': '0'}
STYLE = {'full': ('#191919', '-', 'o', 2.0), 'one': ('#257de0', '--', 's', 1.5), 'one or noise': ('#c2410c', '-.', '^', 1.5), 'zero': ('#00b894', (0, (5, 1)), 'D', 1.5), 'noise': ('#8c1f6b', (0, (3, 1, 1, 1)), 'v', 1.5), 'random': ('#666666', ':', 'x', 1.2)}
DIGITS = 3
EPS = '10^{-6}'


def r(x, digits=DIGITS):
    """Rounded to the digits shown. What is not zero but would look like it is written as smaller than the last digit."""
    if x is None: return 'not defined'
    s = f'{x:.{digits}f}'
    if float(s) == 0 and x != 0: return f'${"-" if x < 0 else ""}{abs(x):.1e}'.replace('e-0', r'\cdot 10^{-').replace('e-', r'\cdot 10^{-') + '}$'
    return f'${s}$'


def outward(pair, digits=DIGITS):
    q = D(1).scaleb(-digits); return f'$[{D(pair[0]).quantize(q, ROUND_FLOOR)}, {D(pair[1]).quantize(q, ROUND_CEILING)}]$'


def span(pair): return f'{r(pair[0])} to {r(pair[1])}'


def steady(x, direct):
    """The rescue per lost game: only digits in which the difference of the returns and the direct sum agree."""
    if x is None: return 'not defined'
    for digits in range(DIGITS, -1, -1):
        if f'{x:.{digits}f}' == f'{direct:.{digits}f}': return f'${x:.{digits}f}$' + ('' if digits == DIGITS else '*')
    return f'unresolved'


def table(columns, head, rows): return '\\begin{tabular}{' + columns + '}\n\\hline\n' + ' & '.join(head) + ' \\\\\n\\hline\n' + ''.join(x if x == '\\hline\n' else ' & '.join(x) + ' \\\\\n' for x in rows) + '\\hline\n\\end{tabular}\n'


def error(x): return r(x['standard error']) if x['standard error'] is not None else 'none'


def limits(d, stopped, block): return ', '.join(f"{i} (limit of {stopped[f'first, {block}'][i]})" if i in stopped[f'first, {block}'] else i for i in d['missing'])


def loss_row(first, x):
    if x['same policy by construction']: return [*first, str(x['problems']), 'same policy', '', '', '', '', r(x['gain']), '']
    return [*first, str(x['problems']), r(x['loss']), span(x['loss from ties']), error(x), str(x['problems with a loss']), str(x['unresolved in sign']), r(x['gain']), r(x['percentage'], 2)]


LOSS = ['problems', 'mean loss', 'from ties', 'standard error', f'loss above ${EPS}$', 'unresolved in sign', 'gain over random', 'loss in \\% of the gain']


def sentence(name, d, compared):
    out = f"{NAMES[name]} ($H = {d['horizon']}$): "
    for w in ('1/2', '9/29'):
        x = d['w'][w]; out += f"at $w = {SHOWN[w]}$ a belief that holds level 1 only loses {r(x['loss'])} units of reward on average ({span(x['loss from ties'])} from ties" + (f', standard error {error(x)}' if x['standard error'] is not None else '') + '); '
    out = out[:-2] + f". {compared['problems']['base']} of {compared['wanted']} problems were compared with a second program."
    if d['problems'] < 48:
        out += f" These numbers describe the {d['problems']} of 48 problems that ended; missing: " + limits(d, compared['stopped'], 'base') + '. The mean loss of all 48 lies in ' + ' and '.join(f"{outward(d['w'][w]['bounds'])} at $w = {SHOWN[w]}$" for w in ('1/2', '9/29')) + '.'
        if d['pairs']: out += f" Problems per pair of start cells: {', '.join(map(str, d['pairs']))}."
    return out + '\n'


def figure(got, path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'pdf.fonttype': 42, 'axes.edgecolor': '#666666', 'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.labelcolor': '#191919'})
    fig, axes = plt.subplots(1, len(got), figsize=(2.35 * len(got), 2.35), squeeze=False, layout='constrained')
    for ax, (name, d) in zip(axes[0], got.items()):
        ws = [eval_w(w) for w in SHOWN]
        for p, (color, line, mark, width) in STYLE.items(): ax.plot(ws, [d['w'][w]['rows'][p]['return'] for w in SHOWN], color=color, linestyle=line, marker=mark, linewidth=width, markersize=4, label=ROWS[p], zorder=3 if p == 'full' else 2, clip_on=False)
        ax.set_title(f"{NAMES[name]}, $H = {d['horizon']}$" + (f", {d['problems']} of 48" if d['problems'] < 48 else ''), fontsize=8, color='#191919'); ax.set_xlim(1, 0); ax.set_xticks(ws, ['1', '0.75', '0.5', '0.31', '0.25', '0'], fontsize=7)
        labels = ax.get_xticklabels(); labels[3].set_ha('right'); labels[4].set_ha('left')
        ax.set_xlabel('probability $w$ that $j$ is at level 1'); ax.grid(axis='y', color='#e7e7e7', linewidth=.6); ax.set_axisbelow(True); [ax.spines[s].set_visible(False) for s in ('top', 'right')]
    axes[0][0].set_ylabel('expected return'); h, l = axes[0][0].get_legend_handles_labels(); fig.legend(h, l, loc='outside lower center', ncols=6 if len(got) > 2 else 3, frameon=False, fontsize=7.5, handlelength=2.8, columnspacing=1.2); fig.savefig(path, dpi=200)


def eval_w(w): a, _, b = w.partition('/'); return int(a) / int(b or 1)


def main(numbers, compared, out):
    got = json.load(open(numbers)); direct = json.load(open(numbers + '.direct')); seen = {x['domain']: x for x in json.load(open(compared))}; left = []
    for name in list(got):
        if name not in seen or seen[name]['horizon'] != got[name]['horizon'] or seen[name]['differ']: sys.exit(f'{name}: not compared, at another horizon, or with differences')
        if not seen[name]['enough']['base']: left.append(f'{NAMES[name]}: fewer than eight problems compared'); del got[name]
        elif got[name]['variation'] and not seen[name]['enough']['variation']: left.append(f'{NAMES[name]}, variation: fewer than eight problems compared'); got[name]['variation'] = None
    got = {k: got[k] for k in NAMES if k in got}; os.makedirs(out); write = lambda name, text: open(os.path.join(out, name), 'x').write(text)
    write('sentences.tex', ''.join(sentence(k, d, seen[k]) + '\n' for k, d in got.items()) + ''.join(f'% left out: {x}\n' for x in left))
    write('loss.tex', table('llrrrrrrrr', ['', '$w$', *LOSS], [row for k, d in got.items() for row in [*(loss_row([NAMES[k] if w == '1' else '', SHOWN[w]], d['w'][w]) for w in SHOWN), '\\hline\n']][:-1]))
    write('hindsight.tex', table('llrlr', ['', '$w$', 'best level for the domain', 'which', 'best level for each problem'], [[NAMES[k] if w == '1' else '', SHOWN[w], r(d['w'][w]['one level for the domain']), ', '.join(ROWS[p] for p in d['w'][w]['its names']), r(d['w'][w]['one level for each problem'])] for k, d in got.items() for w in SHOWN]))
    head = ['belief', '$w$', 'return', 'from ties', 'against noise', 'level 0', 'level 1', 'agent 0 lost', '$j$ lost', 'a rescue adds', 'per game lost']
    row = lambda p, w, x, more: [LONG.get(p, ROWS[p]) if w in ('1', None) else '', SHOWN[w or '9/29'], r(x['return']), span(x['ties']), *map(r, x['by type']), *map(r, x['lost']), r(x['rescue adds']), steady(x['rescue adds per lost game'], more.get(p))]
    for k, d in got.items():
        write(f'rows_{k}.tex', table('llrrrrrrrrr', head, [row(p, w, d['w'][w]['rows'][p], direct[k]['w'][w]) for p in ROWS for w in SHOWN]))
        if d['variation']:
            v = d['variation']; write(f'variation_{k}.tex', table('lrrrrrrrr', ['', *LOSS], [loss_row([t], v[f]) for t, f in (('with the variation', 'with'), ('without, same problems', 'without, same problems'))]) + '\n' + table('llrrrrrrrrr', head, [row(p, None, v['with']['rows'][p], direct[k]['variation']['with']) for p in ROWS]) + (f"% bounds for all 48: {outward(v['with']['bounds'])}; missing: {limits(v, seen[k]['stopped'], 'variation')}\n" if v['with']['bounds'] else ''))
    if got: figure(got, os.path.join(out, 'levels.pdf')); figure(got, os.path.join(out, 'levels.png'))
    print(f'{len(got)} domains, {len(os.listdir(out))} files; left out: {left or "nothing"}'); return 0


if __name__ == '__main__': sys.exit(main(*sys.argv[1:]))
