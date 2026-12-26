"""try_tables.py OUT   tables and figure from invented lines, with two missing problems, to look at. No game is played."""
import json, sys, types
source = open('test_after.py').read().split('# the numbers\n')[0]; t = types.ModuleType('t'); exec(source, t.__dict__)
import tables
folder, data = t.world(7); same = lambda n: t.quiet(t.compare.main, 'final', f'{folder}/problems', f'{t.T}/{n}', *[f'{d}:3:{folder}/{d}:{folder}/{d}' for d in t.blocks.DOMAINS])
for b in t.blocks.BLOCKS: t.gone(folder, 'pe', 'pe-05', b)
assert t.numbers(folder, f'{t.T}/n')[0] == 0 and same('c')[0] == 0; sys.exit(tables.main(f'{t.T}/n', f'{t.T}/c/summary.json', sys.argv[1]))
