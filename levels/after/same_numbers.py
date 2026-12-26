"""same_numbers.py ONE TWO   the numbers of the two authors: names and counts equal, all other numbers equal to 0.000000001. Prints places and counts, no number."""
import json, sys
from blocks import PROBABILITIES, no_constant, once
from fractions import Fraction as F


def walk(a, b, at=''):
    if type(a) is dict and type(b) is dict:
        for k in sorted(set(a) | set(b)):
            if k in a and k in b: yield from walk(a[k], b[k], f'{at}/{k}')
            else: yield f'{at}/{k}', False
    elif type(a) is list and type(b) is list and len(a) == len(b):
        for k, (x, y) in enumerate(zip(a, b)): yield from walk(x, y, f'{at}/{k}')
    elif type(a) is float or type(b) is float: yield at, type(a) in (int, float) and type(b) in (int, float) and abs(F(a) - F(b)) <= PROBABILITIES
    else: yield at, type(a) is type(b) and a == b


def main(one, two):
    a, b = (json.load(open(p), object_pairs_hook=once, parse_constant=no_constant) for p in (one, two)); all_ = list(walk(a, b)); wrong = [at for at, ok in all_ if not ok]
    print(f'{len(all_)} entries, {len(wrong)} differ'); [print('  ' + at) for at in wrong[:40]]; return bool(wrong)


if __name__ == '__main__': sys.exit(main(*sys.argv[1:]))
